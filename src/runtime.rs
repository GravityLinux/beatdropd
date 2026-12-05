// SPDX-License-Identifier: GPL-2.0-or-later
//! Live Linux real-time ALSA audio + zero-UAPI watchdog runtime for `beatdropd`.
//!
//! Architecture:
//! - Zero C library dependencies (`libc` + standard Linux `<uapi/sound/asound.h>` ioctls only).
//! - Fail-closed hardware ownership: locks ALSA `"Speaker Volume Unlock"` (`0xdec1be16` strict
//!   50 ms hard-IRQ watchdog) before opening the speaker PCM (`8-20 ms` short ring).
//! - Auto-mutes hardware amps (`ELEM_WRITE(0)`) during idle silence (`> 500 ms` below `-100 dBFS`)
//!   to drop shared SDZ / save power, and wakes cleanly on audio activity.
//! - Renews the kernel watchdog on every audio period (`~5.33 ms` << `50 ms` deadline).
//! - Offloads `thermal_state.json` `fsync()` persistence and `/run/beatdropd/control.sock`
//!   volume (`mvsc`) / telemetry queries onto non-RT threads so the RT audio loop never blocks
//!   on disk or socket I/O.

#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use thiserror::Error;
use tracing::{error, info, warn};

use crate::config::DeviceConfig;
use crate::dsp::SpeakerPipeline;
use crate::lease::{
    DEFAULT_MAX_RING_MS, DEFAULT_WATCHDOG_MS, DriverGainTarget, LeaseError, LeaseParams,
    SpeakerLease,
};
use crate::thermal::ThermalSnapshot;

/// Default persistent thermal state path (matches systemd `StateDirectory=beatdropd`).
pub const DEFAULT_STATE_PATH: &str = "/var/lib/beatdropd/thermal_state.json";
/// Default Unix control socket for live volume (`mvsc`) & telemetry queries.
pub const DEFAULT_CONTROL_SOCKET: &str = "/run/beatdropd/control.sock";
/// Default RT period length (256 frames @ 48 kHz = 5.33 ms, << 50 ms watchdog).
pub const DEFAULT_PERIOD_FRAMES: usize = 256;
/// Default ring buffer periods (3 x 256 = 768 frames = 16.0 ms, inside 8..20 ms kernel bound).
pub const DEFAULT_RING_PERIODS: usize = 3;
/// Default silence duration before auto-muting hardware amplifiers (ms).
/// Kept at 3 s so short pauses, video seeks, and track switches do not
/// power-cycle the speaker amplifiers.
pub const DEFAULT_IDLE_MUTE_MS: u64 = 3000;
/// Silent pre-roll periods written immediately after `output.prepare()` so the
/// ALSA ring reaches `start_threshold` and TDM clocks lock on pure zeros before
/// live audio starts.
pub const ARM_SETTLE_PERIODS: usize = DEFAULT_RING_PERIODS;
/// Duration of the raised-cosine fade-in ramp applied after arming amplifiers (ms).
const FADE_IN_MS: f64 = 10.0;
/// Minimum cooldown after hardware-mute before re-arming amplifiers (rate-limits mute/unmute spam).
const MUTE_REARM_COOLDOWN: Duration = Duration::from_millis(100);
/// Silence peak threshold (-100 dBFS) for idle auto-mute.
const IDLE_SILENCE_PEAK: f32 = 1e-5;
/// Kernel fault bitmask matching `APPLE_SPKR_FAULT_FATAL_MASK` in `speaker_safety.h`:
/// AMP_HW (1<<1) | DMA_STALL (1<<2) | PANIC (1<<3) | MUTE_ERR (1<<5).
pub const FATAL_FAULT_MASK: u32 = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5);

#[derive(Debug, Clone)]
pub struct RuntimeOptions {
    pub state_path: PathBuf,
    pub control_dev: Option<PathBuf>,
    pub playback_pcm: Option<PathBuf>,
    pub sense_pcm: Option<PathBuf>,
    pub input_pcm: Option<PathBuf>,
    pub audio_socket: PathBuf,
    pub control_socket: Option<PathBuf>,
    pub initial_mvsc: f64,
    pub period_frames: usize,
    pub periods: usize,
    pub idle_mute_ms: u64,
    pub wait_card_secs: u64,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            state_path: PathBuf::from(DEFAULT_STATE_PATH),
            control_dev: None,
            playback_pcm: None,
            sense_pcm: None,
            input_pcm: None,
            audio_socket: PathBuf::from(crate::ipc::DEFAULT_AUDIO_SOCKET),
            control_socket: Some(PathBuf::from(DEFAULT_CONTROL_SOCKET)),
            initial_mvsc: 1.0,
            period_frames: DEFAULT_PERIOD_FRAMES,
            periods: DEFAULT_RING_PERIODS,
            idle_mute_ms: DEFAULT_IDLE_MUTE_MS,
            wait_card_secs: 30,
        }
    }
}

#[derive(Debug, Error)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub enum RuntimeError {
    #[error("lease error: {0}")]
    Lease(#[from] LeaseError),
    #[error("fatal kernel speaker protection fault latched (mask=0x{0:02x}); failing closed")]
    FatalHardwareFault(u32),
    #[error("ALSA PCM error ({op}): {source}")]
    Pcm {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("required ALSA device not found: {0}")]
    DeviceNotFound(String),
    #[error("failed to persist thermal safety state at {path}: {source}")]
    ThermalPersist {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("PCM stream xrun/underrun")]
    Xrun,
    #[error("PCM stream suspended")]
    Suspended,
}

/// Abstract stereo input stream feeding `beatdropd` (ALSA loopback capture or test source).
pub trait AudioInputSource: Send {
    /// Fill `left` and `right` (`len == period_frames`). Return `Ok(false)` on clean EOF.
    fn read_stereo(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<bool, RuntimeError>;
    /// Notify the input source when the hardware output PCM is actively armed/running.
    fn set_armed(&mut self, _armed: bool) {}
}

/// Abstract multi-channel protected speaker output sink (Linux ALSA PCM or test sink).
pub trait SpeakerOutputSink: Send {
    fn prepare(&mut self) -> Result<(), RuntimeError>;
    fn drop_stream(&mut self) -> Result<(), RuntimeError>;
    fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), RuntimeError>;
}

/// Optional V/I sense capture source for closed-loop thermal tracking.
pub trait ViSenseSource: Send {
    /// Prepare & start capture before playback arms (no-op for mock sources).
    fn ensure_started(&mut self) {}
    /// Stop capture when playback drops so shared MCA clocks restart cleanly.
    fn drop_stream(&mut self) {}
    /// Capture one period of per-driver `(V, I)` arrays (`v_bufs[ch]`, `i_bufs[ch]`).
    /// Returns `Ok(true)` if valid synchronized data was captured, `Ok(false)` to fall back
    /// conservatively to open-loop thermal tracking for this period.
    fn read_vi(
        &mut self,
        v_bufs: &mut [Vec<f32>],
        i_bufs: &mut [Vec<f32>],
        frames: usize,
    ) -> Result<bool, RuntimeError>;
}

/// Convert planar `f32` `[-1.0, 1.0]` samples into interleaved `S32_LE` (Q1.31 full scale).
pub fn pack_planar_to_s32(channels: &[&[f32]], out: &mut [i32]) {
    let n_ch = channels.len();
    if n_ch == 0 {
        return;
    }
    let frames = channels[0].len();
    debug_assert_eq!(out.len(), frames * n_ch);
    const SCALE: f64 = 2_147_483_647.0;
    for f in 0..frames {
        let base = f * n_ch;
        for c in 0..n_ch {
            let s = channels[c][f];
            let clamped = if s.is_finite() {
                (s as f64).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            out[base + c] = (clamped * SCALE).round() as i32;
        }
    }
}

/// Convert planar `f32` `[-1.0, 1.0]` samples into interleaved `S24_LE` (signed 24-bit in low 3 bytes of i32).
pub fn pack_planar_to_s24_lsb32(channels: &[&[f32]], out: &mut [i32]) {
    let n_ch = channels.len();
    if n_ch == 0 {
        return;
    }
    let frames = channels[0].len();
    debug_assert_eq!(out.len(), frames * n_ch);
    const SCALE: f64 = 8_388_607.0;
    for f in 0..frames {
        let base = f * n_ch;
        for c in 0..n_ch {
            let s = channels[c][f];
            let clamped = if s.is_finite() {
                (s as f64).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let v = (clamped * SCALE).round() as i32;
            out[base + c] = v.clamp(-8_388_608, 8_388_607);
        }
    }
}

/// De-interleave stereo `f32` samples into planar `(left, right)`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn unpack_interleaved_f32_stereo(src: &[f32], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len().min(right.len()).min(src.len() / 2);
    for f in 0..frames {
        let l = src[f * 2];
        let r = src[f * 2 + 1];
        left[f] = if l.is_finite() { l } else { 0.0 };
        right[f] = if r.is_finite() { r } else { 0.0 };
    }
}

/// De-interleave stereo `S32_LE` samples into normalized planar `f32` `[-1.0, 1.0]`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn unpack_interleaved_s32_stereo(src: &[i32], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len().min(right.len()).min(src.len() / 2);
    const INV: f32 = 1.0 / 2_147_483_648.0;
    for f in 0..frames {
        left[f] = (src[f * 2] as f32) * INV;
        right[f] = (src[f * 2 + 1] as f32) * INV;
    }
}

/// De-interleave stereo `S16_LE` samples into normalized planar `f32` `[-1.0, 1.0]`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn unpack_interleaved_s16_stereo(src: &[i16], left: &mut [f32], right: &mut [f32]) {
    let frames = left.len().min(right.len()).min(src.len() / 2);
    const INV: f32 = 1.0 / 32_768.0;
    for f in 0..frames {
        left[f] = (src[f * 2] as f32) * INV;
        right[f] = (src[f * 2 + 1] as f32) * INV;
    }
}

/// Parse a live control command (`mvsc <0..1>` or `{"mvsc": 0.75}`).
pub fn parse_mvsc_command(line: &str) -> Option<f64> {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("mvsc ") {
        let v: f64 = rest.trim().parse().ok()?;
        if v.is_finite() {
            return Some(v.clamp(0.0, 1.0));
        }
    }
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(v) = val.get("mvsc").and_then(|x| x.as_f64()) {
                if v.is_finite() {
                    return Some(v.clamp(0.0, 1.0));
                }
            }
        }
    }
    None
}

/// Generic real-time audio processing & watchdog loop (runs on Linux ALSA or deterministic tests).
pub fn run_rt_loop<L, I, O, S>(
    cfg: &DeviceConfig,
    pipeline: &mut SpeakerPipeline,
    lease: &mut L,
    input: &mut I,
    output: &mut O,
    mut sense: Option<&mut S>,
    opts: &RuntimeOptions,
    shutdown: Arc<AtomicBool>,
    mvsc_bits: Arc<AtomicU64>,
    client_muted: Arc<AtomicBool>,
) -> Result<(), RuntimeError>
where
    L: SpeakerLease,
    I: AudioInputSource,
    O: SpeakerOutputSink,
    S: ViSenseSource,
{
    let n_out = cfg.output_channels;
    let period = opts.period_frames.max(64);
    let sample_rate = cfg.sample_rate_hz.max(8000);
    let period_ms = ((period as f64) * 1000.0 / (sample_rate as f64)).max(1.0);
    let idle_periods_limit = ((opts.idle_mute_ms as f64) / period_ms).ceil().max(1.0) as u64;

    let lease_params = LeaseParams {
        timeout_ms: DEFAULT_WATCHDOG_MS,
        max_ring_ms: DEFAULT_MAX_RING_MS,
    };

    // Background non-RT thermal persistence writer (zero fsync blocking on RT audio thread).
    let state_path_bg = opts.state_path.clone();
    let persist_failed = Arc::new(AtomicBool::new(false));
    let persist_failed_bg = Arc::clone(&persist_failed);
    let (snap_tx, snap_rx) = mpsc::sync_channel::<ThermalSnapshot>(1);
    let persist_handle = thread::spawn(move || {
        while let Ok(snap) = snap_rx.recv() {
            if let Err(e) = save_snapshot_atomic(&state_path_bg, &snap) {
                error!(error = %e, path = %state_path_bg.display(), "failed to persist thermal snapshot; flagging fail-closed");
                persist_failed_bg.store(true, Ordering::Release);
            }
        }
    });

    let mut in_l = vec![0.0_f32; period];
    let mut in_r = vec![0.0_f32; period];
    let zero_period = vec![0.0_f32; period];
    let mut out_planar: Vec<Vec<f32>> = (0..n_out).map(|_| vec![0.0_f32; period]).collect();
    let mut vi_v: Vec<Vec<f32>> = (0..n_out).map(|_| vec![0.0_f32; period]).collect();
    let mut vi_i: Vec<Vec<f32>> = (0..n_out).map(|_| vec![0.0_f32; period]).collect();

    let mut armed = false;
    let mut mixer_initialized = false;
    let fade_in_len = (((sample_rate as f64) * FADE_IN_MS) / 1000.0).round() as usize;
    let mut fade_in_pos: usize = fade_in_len;
    let wants_sense = sense.is_some();
    let gain_targets = DriverGainTarget::from_config(cfg);
    let mut silent_periods: u64 = 0;
    let period_dur = Duration::from_secs_f64((period as f64) / (sample_rate as f64));
    let mut last_muted_tick = Instant::now();
    let mut last_mute_at: Option<Instant> = None;
    let mut next_idle_deadline = Instant::now();
    let mut last_persist = Instant::now();
    let mut last_hw_check = Instant::now();
    let mut loop_result: Result<(), RuntimeError> = Ok(());

    // Fail-closed: ensure hardware starts muted before entering loop.
    let _ = lease.mute();

    while !shutdown.load(Ordering::Relaxed) {
        if persist_failed.load(Ordering::Acquire) {
            error!("background thermal persistence failed; muting and failing closed");
            loop_result = Err(RuntimeError::ThermalPersist {
                path: opts.state_path.clone(),
                source: std::io::Error::new(
                    std::io::ErrorKind::Other,
                    "periodic thermal snapshot write failed",
                ),
            });
            break;
        }

        let got_audio = match input.read_stereo(&mut in_l, &mut in_r) {
            Ok(true) => true,
            Ok(false) => break,
            Err(RuntimeError::Xrun) => {
                in_l.fill(0.0);
                in_r.fill(0.0);
                true
            }
            Err(e) => {
                loop_result = Err(e);
                break;
            }
        };
        if !got_audio {
            break;
        }

        let mut peak = 0.0_f32;
        for &s in in_l.iter().chain(in_r.iter()) {
            let a = s.abs();
            if a.is_finite() && a > peak {
                peak = a;
            }
        }
        if peak < IDLE_SILENCE_PEAK {
            silent_periods = silent_periods.saturating_add(1);
        } else {
            silent_periods = 0;
        }

        let mvsc = f64::from_bits(mvsc_bits.load(Ordering::Relaxed)).clamp(0.0, 1.0);
        let explicitly_muted = client_muted.load(Ordering::Relaxed);
        let in_rearm_cooldown = !armed
            && last_mute_at
                .map(|t| t.elapsed() < MUTE_REARM_COOLDOWN)
                .unwrap_or(false);

        // Idle, desktop-mute, or re-arm cooldown auto-cutoff: drop PCM & hardware-mute amps
        // immediately on desktop mute or after prolonged silence. Thermal/rail cooldown advances
        // strictly by CLOCK_MONOTONIC elapsed time (never faster than real time even under IPC floods).
        if explicitly_muted || silent_periods >= idle_periods_limit || in_rearm_cooldown {
            if armed {
                if explicitly_muted {
                    // Ramp down smoothly over 1 period + 1 silent tail before dropping PCM so
                    // hitting desktop mute mid-waveform does not click/pop.
                    let mut out_slices: Vec<&mut [f32]> =
                        out_planar.iter_mut().map(|v| v.as_mut_slice()).collect();
                    pipeline.process_block(&zero_period, &zero_period, &mut out_slices, mvsc, None);
                    for ch in &mut out_planar {
                        for (i, sample) in ch.iter_mut().enumerate() {
                            let gain = 0.5
                                * (1.0
                                    + (std::f64::consts::PI * (i as f64) / (period as f64))
                                        .cos()) as f32;
                            *sample *= gain;
                        }
                    }
                    let fade_slices: Vec<&[f32]> =
                        out_planar.iter().map(|v| v.as_slice()).collect();
                    let _ = output.write_planar(&fade_slices);
                    let zero_slices: Vec<&[f32]> =
                        (0..n_out).map(|_| zero_period.as_slice()).collect();
                    let _ = output.write_planar(&zero_slices);
                }
                if let Some(src) = sense.as_deref_mut() {
                    src.drop_stream();
                }
                let _ = output.drop_stream();
                let _ = lease.mute();
                armed = false;
                input.set_armed(false);
                fade_in_pos = fade_in_len;
                last_mute_at = Some(Instant::now());
                last_muted_tick = Instant::now();
                next_idle_deadline = last_muted_tick + period_dur;
                info!(explicitly_muted, "hardware-muted speakers");
            }
            let now = Instant::now();
            if now < next_idle_deadline {
                thread::sleep(next_idle_deadline.saturating_duration_since(now));
            }
            let after = Instant::now();
            let real_dt_s = after.saturating_duration_since(last_muted_tick).as_secs_f64();
            last_muted_tick = after;
            next_idle_deadline = if after > next_idle_deadline + period_dur * 2 {
                after + period_dur
            } else {
                next_idle_deadline + period_dur
            };
            pipeline.safety_mut().cooldown_idle(real_dt_s);
        } else {
            last_muted_tick = Instant::now();
            next_idle_deadline = last_muted_tick + period_dur;
            if !armed {
                if let Err(e) = check_fatal_faults(lease) {
                    loop_result = Err(e);
                    break;
                }
                // H5 fail-closed: synchronously commit a dirty (clean_shutdown=false) snapshot
                // BEFORE unmuting hardware so a crash can never restore a stale clean snapshot.
                let now_s = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let dirty_snap = pipeline.safety().snapshot_with_clean(now_s, false);
                if let Err(source) = save_snapshot_atomic(&opts.state_path, &dirty_snap) {
                    error!(
                        error = %source,
                        path = %opts.state_path.display(),
                        "refusing to unmute speakers because dirty thermal snapshot write failed"
                    );
                    loop_result = Err(RuntimeError::ThermalPersist {
                        path: opts.state_path.clone(),
                        source,
                    });
                    break;
                }
                if let Err(e) = lease.unmute(lease_params) {
                    if let Err(fe) = check_fatal_faults(lease) {
                        loop_result = Err(fe);
                        break;
                    }
                    loop_result = Err(RuntimeError::Lease(e));
                    break;
                }
                if !mixer_initialized {
                    if let Ok(n) = lease.init_speaker_mixer(wants_sense) {
                        info!(controls = n, wants_sense, "initialized hardware speaker mixer controls");
                    }
                    mixer_initialized = true;
                }
                match lease.verify_amp_gain(&gain_targets) {
                    Ok(Some(hw_vfs)) => {
                        pipeline.safety_mut().set_per_driver_hw_volts_full_scale(&hw_vfs);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let _ = lease.mute();
                        loop_result = Err(RuntimeError::Lease(e));
                        break;
                    }
                }
                if let Err(e) = output.prepare() {
                    let _ = lease.mute();
                    loop_result = Err(e);
                    break;
                }
                if let Some(src) = sense.as_deref_mut() {
                    src.ensure_started();
                }
                // Pre-fill the playback ring with silence so TRIGGER_START locks TDM clocks
                // and settles the amplifier output stages on pure zeros before audio starts.
                let zero_slices: Vec<&[f32]> =
                    (0..n_out).map(|_| zero_period.as_slice()).collect();
                for _ in 0..ARM_SETTLE_PERIODS {
                    if let Err(e) = output.write_planar(&zero_slices) {
                        if let Some(src) = sense.as_deref_mut() {
                            src.drop_stream();
                        }
                        let _ = output.drop_stream();
                        let _ = lease.mute();
                        loop_result = Err(e);
                        break;
                    }
                }
                if loop_result.is_err() {
                    break;
                }
                armed = true;
                input.set_armed(true);
                fade_in_pos = 0;
                last_persist = Instant::now();
                last_hw_check = Instant::now();
                info!("audio active; armed 50 ms hard-IRQ watchdog and unmuted speakers");
            }

            // Periodic in-stream hardware safety audit (fatal fault status + amp gain readback).
            if last_hw_check.elapsed() >= Duration::from_millis(500) {
                last_hw_check = Instant::now();
                if let Err(e) = check_fatal_faults(lease) {
                    if let Some(src) = sense.as_deref_mut() {
                        src.drop_stream();
                    }
                    let _ = output.drop_stream();
                    let _ = lease.mute();
                    loop_result = Err(e);
                    break;
                }
                match lease.verify_amp_gain(&gain_targets) {
                    Ok(Some(hw_vfs)) => {
                        pipeline.safety_mut().set_per_driver_hw_volts_full_scale(&hw_vfs);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        if let Some(src) = sense.as_deref_mut() {
                            src.drop_stream();
                        }
                        let _ = output.drop_stream();
                        let _ = lease.mute();
                        loop_result = Err(RuntimeError::Lease(e));
                        break;
                    }
                }
            }

            let has_vi = match sense.as_deref_mut() {
                Some(src) => src.read_vi(&mut vi_v, &mut vi_i, period).unwrap_or(false),
                None => false,
            };

            {
                let mut out_slices: Vec<&mut [f32]> =
                    out_planar.iter_mut().map(|v| v.as_mut_slice()).collect();
                if has_vi {
                    let vi_refs: Vec<Option<(&[f32], &[f32])>> = (0..n_out)
                        .map(|c| Some((vi_v[c].as_slice(), vi_i[c].as_slice())))
                        .collect();
                    pipeline.process_block(&in_l, &in_r, &mut out_slices, mvsc, Some(&vi_refs));
                } else {
                    pipeline.process_block(&in_l, &in_r, &mut out_slices, mvsc, None);
                }
            }

            if fade_in_pos < fade_in_len && fade_in_len > 0 {
                for ch in &mut out_planar {
                    for (i, sample) in ch.iter_mut().enumerate() {
                        let k = fade_in_pos + i;
                        if k < fade_in_len {
                            let gain = 0.5
                                * (1.0
                                    - (std::f64::consts::PI * (k as f64) / (fade_in_len as f64))
                                        .cos()) as f32;
                            *sample *= gain;
                        }
                    }
                }
                fade_in_pos = (fade_in_pos + period).min(fade_in_len);
            }

            let ro_slices: Vec<&[f32]> = out_planar.iter().map(|v| v.as_slice()).collect();
            match output.write_planar(&ro_slices) {
                Ok(()) => {}
                Err(RuntimeError::Xrun | RuntimeError::Suspended) => {
                    warn!("speaker PCM XRUN/suspend; muting and verifying lease before recovery");
                    if let Some(src) = sense.as_deref_mut() {
                        src.drop_stream();
                    }
                    let _ = output.drop_stream();
                    let _ = lease.mute();
                    armed = false;
                    input.set_armed(false);
                    fade_in_pos = fade_in_len;
                    last_mute_at = Some(Instant::now());
                    if let Err(fe) = check_fatal_faults(lease) {
                        loop_result = Err(fe);
                        break;
                    }
                    continue;
                }
                Err(e) => {
                    if let Some(src) = sense.as_deref_mut() {
                        src.drop_stream();
                    }
                    let _ = output.drop_stream();
                    let _ = lease.mute();
                    loop_result = Err(e);
                    break;
                }
            }

            if let Err(e) = lease.renew() {
                if let Some(src) = sense.as_deref_mut() {
                    src.drop_stream();
                }
                let _ = output.drop_stream();
                let _ = lease.mute();
                armed = false;
                input.set_armed(false);
                fade_in_pos = fade_in_len;
                last_mute_at = Some(Instant::now());
                if let Err(fe) = check_fatal_faults(lease) {
                    loop_result = Err(fe);
                    break;
                }
                if matches!(e, LeaseError::Expired) {
                    warn!("watchdog expired (transient/suspend); will re-arm on next active period");
                    continue;
                }
                loop_result = Err(RuntimeError::Lease(e));
                break;
            }
        }

        if armed && last_persist.elapsed() >= Duration::from_millis(500) {
            last_persist = Instant::now();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let _ = snap_tx.try_send(pipeline.safety().snapshot_with_clean(now, false));
        }
    }

    // Fail-closed teardown: always stop PCM and mute hardware before flushing thermal state.
    if let Some(src) = sense.as_deref_mut() {
        src.drop_stream();
    }
    let _ = output.drop_stream();
    let _ = lease.mute();
    drop(snap_tx);
    let _ = persist_handle.join();
    if loop_result.is_ok() {
        if let Err(e) = pipeline.safety().save_state_file(&opts.state_path) {
            warn!(error = %e, path = %opts.state_path.display(), "failed final clean thermal state save");
        }
    } else {
        // Error exit: never mark clean_shutdown=true so the next start enforces warm-start floor.
        let now_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let dirty = pipeline.safety().snapshot_with_clean(now_s, false);
        let _ = save_snapshot_atomic(&opts.state_path, &dirty);
    }

    loop_result
}

fn check_fatal_faults<L: SpeakerLease>(lease: &L) -> Result<(), RuntimeError> {
    let st = lease.status().map_err(RuntimeError::Lease)?;
    if (st.fault_flags & FATAL_FAULT_MASK) != 0 {
        error!(fault_flags = format_args!("0x{:02x}", st.fault_flags), "fatal speaker fault latched");
        return Err(RuntimeError::FatalHardwareFault(st.fault_flags));
    }
    Ok(())
}

fn save_snapshot_atomic(path: &Path, snap: &ThermalSnapshot) -> std::io::Result<()> {
    use std::fs::{self, File};
    use std::io::Write;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_vec_pretty(snap)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = path.with_extension("json.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&json)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    if let Some(parent) = path.parent() {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-dependency Linux `<uapi/sound/asound.h>` ALSA PCM & Control Runtime
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub mod linux_rt {
    use std::fs::{File, OpenOptions};
    use std::io::{BufRead, BufReader, Write};
    use std::mem::size_of;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;

    use tracing::{info, warn};

    use super::{
        AudioInputSource, RuntimeError, RuntimeOptions, SpeakerOutputSink, ViSenseSource,
        pack_planar_to_s24_lsb32, pack_planar_to_s32, parse_mvsc_command, run_rt_loop,
        unpack_interleaved_f32_stereo, unpack_interleaved_s16_stereo,
        unpack_interleaved_s32_stereo,
    };
    use crate::config::{DeviceConfig, SenseMode};
    use crate::dsp::SpeakerPipeline;
    use crate::lease::{LeaseError, LeaseParams, SpeakerLease};
    use crate::lease::linux::LinuxAlsaLease;

    // Standard Linux ioctl encoding (`include/uapi/asm-generic/ioctl.h`).
    const IOC_NONE: libc::c_ulong = 0;
    const IOC_WRITE: libc::c_ulong = 1;
    const IOC_READ: libc::c_ulong = 2;
    const IOC_READWRITE: libc::c_ulong = IOC_READ | IOC_WRITE;

    const fn ioc(dir: libc::c_ulong, ty: u8, nr: libc::c_ulong, size: usize) -> libc::c_ulong {
        (dir << 30) | ((size as libc::c_ulong) << 16) | ((ty as libc::c_ulong) << 8) | nr
    }

    // ALSA control discovery ioctls ('U')
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlCardInfo {
        card: libc::c_int,
        pad: libc::c_int,
        id: [u8; 16],
        driver: [u8; 16],
        name: [u8; 32],
        longname: [u8; 80],
        reserved_: [u8; 16],
        mixername: [u8; 80],
        components: [u8; 128],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmInfoUapi {
        device: u32,
        subdevice: u32,
        stream: libc::c_int,
        card: libc::c_int,
        id: [u8; 64],
        name: [u8; 80],
        subname: [u8; 32],
        dev_class: libc::c_int,
        dev_subclass: libc::c_int,
        subdevices_count: u32,
        subdevices_avail: u32,
        pad1: [u8; 16],
        reserved: [u8; 64],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndMask {
        bits: [u32; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndInterval {
        min: u32,
        max: u32,
        flags: u32, // openmin:1, openmax:1, integer:1, empty:1
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmHwParams {
        flags: u32,
        masks: [SndMask; 3],
        mres: [SndMask; 5],
        intervals: [SndInterval; 12],
        ires: [SndInterval; 9],
        rmask: u32,
        cmask: u32,
        info: u32,
        msbits: u32,
        rate_num: u32,
        rate_den: u32,
        fifo_size: libc::c_ulong,
        sync: [u8; 16],
        reserved: [u8; 48],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmSwParams {
        tstamp_mode: libc::c_int,
        period_step: u32,
        sleep_min: u32,
        avail_min: libc::c_ulong,
        xfer_align: libc::c_ulong,
        start_threshold: libc::c_ulong,
        stop_threshold: libc::c_ulong,
        silence_threshold: libc::c_ulong,
        silence_size: libc::c_ulong,
        boundary: libc::c_ulong,
        proto: u32,
        tstamp_type: u32,
        reserved: [u8; 56],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndXferi {
        result: libc::c_long,
        buf: *mut libc::c_void,
        frames: libc::c_ulong,
    }

    // Compile-time verification against Linux LP64 `<uapi/sound/asound.h>` sizes.
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(size_of::<SndPcmInfoUapi>() == 288);
        assert!(size_of::<SndPcmHwParams>() == 608);
        assert!(size_of::<SndPcmSwParams>() == 136);
        assert!(size_of::<SndXferi>() == 24);
    };

    const SNDRV_CTL_IOCTL_CARD_INFO: libc::c_ulong =
        ioc(IOC_READ, b'U', 0x01, size_of::<SndCtlCardInfo>());
    const SNDRV_CTL_IOCTL_PCM_NEXT_DEVICE: libc::c_ulong =
        ioc(IOC_READ, b'U', 0x30, size_of::<libc::c_int>());
    const SNDRV_CTL_IOCTL_PCM_INFO: libc::c_ulong =
        ioc(IOC_READWRITE, b'U', 0x31, size_of::<SndPcmInfoUapi>());

    const SNDRV_PCM_IOCTL_HW_PARAMS: libc::c_ulong =
        ioc(IOC_READWRITE, b'A', 0x11, size_of::<SndPcmHwParams>());
    const SNDRV_PCM_IOCTL_SW_PARAMS: libc::c_ulong =
        ioc(IOC_READWRITE, b'A', 0x13, size_of::<SndPcmSwParams>());
    const SNDRV_PCM_IOCTL_PREPARE: libc::c_ulong = ioc(IOC_NONE, b'A', 0x40, 0);
    const SNDRV_PCM_IOCTL_START: libc::c_ulong = ioc(IOC_NONE, b'A', 0x42, 0);
    const SNDRV_PCM_IOCTL_DROP: libc::c_ulong = ioc(IOC_NONE, b'A', 0x43, 0);
    const SNDRV_PCM_IOCTL_WRITEI_FRAMES: libc::c_ulong =
        ioc(IOC_WRITE, b'A', 0x50, size_of::<SndXferi>());
    const SNDRV_PCM_IOCTL_READI_FRAMES: libc::c_ulong =
        ioc(IOC_READ, b'A', 0x51, size_of::<SndXferi>());

    const SNDRV_PCM_STREAM_PLAYBACK: libc::c_int = 0;
    const SNDRV_PCM_STREAM_CAPTURE: libc::c_int = 1;

    const SNDRV_PCM_ACCESS_RW_INTERLEAVED: u32 = 3;
    const SNDRV_PCM_FORMAT_S16_LE: u32 = 2;
    const SNDRV_PCM_FORMAT_S24_LE: u32 = 6;
    const SNDRV_PCM_FORMAT_S32_LE: u32 = 10;
    const SNDRV_PCM_FORMAT_FLOAT_LE: u32 = 14;
    const SNDRV_PCM_SUBFORMAT_STD: u32 = 0;

    // Interval indices relative to SNDRV_PCM_HW_PARAM_FIRST_INTERVAL (8)
    const INT_CHANNELS: usize = 10 - 8;
    const INT_RATE: usize = 11 - 8;
    const INT_PERIOD_SIZE: usize = 13 - 8;
    const INT_PERIODS: usize = 15 - 8;
    const INT_BUFFER_SIZE: usize = 17 - 8;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum SampleFmt {
        FloatLe,
        S32Le,
        S24Le,
        S16Le,
    }

    impl SampleFmt {
        fn alsa_id(self) -> u32 {
            match self {
                Self::FloatLe => SNDRV_PCM_FORMAT_FLOAT_LE,
                Self::S32Le => SNDRV_PCM_FORMAT_S32_LE,
                Self::S24Le => SNDRV_PCM_FORMAT_S24_LE,
                Self::S16Le => SNDRV_PCM_FORMAT_S16_LE,
            }
        }
    }

    fn cstr_bytes(buf: &[u8]) -> String {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).to_string()
    }

    fn hw_params_any() -> SndPcmHwParams {
        let mut p: SndPcmHwParams = unsafe { std::mem::zeroed() };
        for m in &mut p.masks {
            m.bits = [!0u32; 8];
        }
        for iv in &mut p.intervals {
            iv.min = 0;
            iv.max = u32::MAX;
            iv.flags = 0;
        }
        p.rmask = !0u32;
        p
    }

    fn mask_set_single(m: &mut SndMask, val: u32) {
        m.bits = [0; 8];
        let idx = (val / 32) as usize;
        if idx < 8 {
            m.bits[idx] = 1u32 << (val % 32);
        }
    }

    fn interval_set_single(iv: &mut SndInterval, val: u32) {
        iv.min = val;
        iv.max = val;
        iv.flags = 1 << 2; // integer = 1
    }

    fn interval_set_range(iv: &mut SndInterval, min: u32, max: u32) {
        iv.min = min;
        iv.max = max;
        iv.flags = 1 << 2; // integer = 1
    }

    struct RawAlsaPcm {
        file: File,
        fmt: SampleFmt,
        channels: usize,
        period_frames: usize,
        buffer_frames: usize,
    }

    impl RawAlsaPcm {
        fn open(
            path: &Path,
            channels: usize,
            rate: u32,
            period_frames: usize,
            periods: usize,
            formats: &[SampleFmt],
            nonblock: bool,
        ) -> Result<Self, RuntimeError> {
            use std::os::unix::fs::OpenOptionsExt;
            let mut opts = OpenOptions::new();
            opts.read(true).write(true);
            if nonblock {
                opts.custom_flags(libc::O_NONBLOCK);
            }
            let file = opts.open(path).map_err(|source| RuntimeError::Pcm {
                op: "open",
                source,
            })?;

            let mut last_err = None;
            for &fmt in formats {
                let mut hw = hw_params_any();
                mask_set_single(&mut hw.masks[0], SNDRV_PCM_ACCESS_RW_INTERLEAVED);
                mask_set_single(&mut hw.masks[1], fmt.alsa_id());
                mask_set_single(&mut hw.masks[2], SNDRV_PCM_SUBFORMAT_STD);
                interval_set_single(&mut hw.intervals[INT_CHANNELS], channels as u32);
                interval_set_single(&mut hw.intervals[INT_RATE], rate);
                let target_period = period_frames.max(64) as u32;
                let target_periods = periods.max(3) as u32;
                let min_buf = target_period.saturating_mul(target_periods);
                let max_buf = target_period.saturating_mul(target_periods + 2);
                interval_set_range(
                    &mut hw.intervals[INT_PERIOD_SIZE],
                    target_period,
                    (target_period * 2).max(target_period),
                );
                interval_set_range(&mut hw.intervals[INT_PERIODS], target_periods, target_periods + 2);
                interval_set_range(&mut hw.intervals[INT_BUFFER_SIZE], min_buf, max_buf);

                let mut ret = unsafe {
                    libc::ioctl(
                        file.as_raw_fd(),
                        SNDRV_PCM_IOCTL_HW_PARAMS as _,
                        &mut hw as *mut _,
                    )
                };
                if ret != 0 {
                    // Fallback to wider interval for drivers with tighter ring caps.
                    hw = hw_params_any();
                    mask_set_single(&mut hw.masks[0], SNDRV_PCM_ACCESS_RW_INTERLEAVED);
                    mask_set_single(&mut hw.masks[1], fmt.alsa_id());
                    mask_set_single(&mut hw.masks[2], SNDRV_PCM_SUBFORMAT_STD);
                    interval_set_single(&mut hw.intervals[INT_CHANNELS], channels as u32);
                    interval_set_single(&mut hw.intervals[INT_RATE], rate);
                    interval_set_range(
                        &mut hw.intervals[INT_PERIOD_SIZE],
                        (period_frames / 2).max(64) as u32,
                        (period_frames * 2) as u32,
                    );
                    interval_set_range(&mut hw.intervals[INT_PERIODS], 2, (periods.max(2) + 2) as u32);
                    interval_set_range(
                        &mut hw.intervals[INT_BUFFER_SIZE],
                        (period_frames * 2) as u32,
                        (period_frames * periods.max(2) + period_frames) as u32,
                    );
                    ret = unsafe {
                        libc::ioctl(
                            file.as_raw_fd(),
                            SNDRV_PCM_IOCTL_HW_PARAMS as _,
                            &mut hw as *mut _,
                        )
                    };
                }
                if ret == 0 {
                    let act_period = hw.intervals[INT_PERIOD_SIZE].min.max(64) as usize;
                    let act_buf = hw.intervals[INT_BUFFER_SIZE]
                        .min
                        .max((act_period * 2) as u32) as usize;

                    let mut sw: SndPcmSwParams = unsafe { std::mem::zeroed() };
                    sw.tstamp_mode = 1;
                    sw.period_step = 1;
                    sw.avail_min = act_period as libc::c_ulong;
                    let is_capture = nonblock || path.to_string_lossy().ends_with('c');
                    // Playback prefills the ring before TRIGGER_START so sleeping AOP PWRD RPCs
                    // (~5-8 ms on T8140/T8142) cannot starve DMA on the first descriptor.
                    // Capture MUST use start_threshold=1 so 1-period reads auto-start
                    // instead of remaining stuck in SNDRV_PCM_STATE_PREPARED (H4).
                    sw.start_threshold = if is_capture {
                        1
                    } else {
                        act_buf as libc::c_ulong
                    };
                    // Strict kernel invariant: stop_threshold <= buffer_size.
                    sw.stop_threshold = act_buf as libc::c_ulong;
                    sw.boundary = (act_buf as libc::c_ulong) << 16;

                    let sret = unsafe {
                        libc::ioctl(
                            file.as_raw_fd(),
                            SNDRV_PCM_IOCTL_SW_PARAMS as _,
                            &mut sw as *mut _,
                        )
                    };
                    if sret < 0 {
                        return Err(RuntimeError::Pcm {
                            op: "SW_PARAMS",
                            source: std::io::Error::last_os_error(),
                        });
                    }
                    return Ok(Self {
                        file,
                        fmt,
                        channels,
                        period_frames: act_period,
                        buffer_frames: act_buf,
                    });
                }
                last_err = Some(std::io::Error::last_os_error());
            }

            Err(RuntimeError::Pcm {
                op: "HW_PARAMS",
                source: last_err.unwrap_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "no supported format")
                }),
            })
        }

        fn prepare(&self) -> Result<(), RuntimeError> {
            let ret = unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_PREPARE as _) };
            if ret < 0 {
                return Err(RuntimeError::Pcm {
                    op: "PREPARE",
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(())
        }

        fn start(&self) -> Result<(), RuntimeError> {
            let ret = unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_START as _) };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                // EBADFD is expected if stream is already RUNNING.
                if err.raw_os_error() != Some(libc::EBADFD) {
                    return Err(RuntimeError::Pcm {
                        op: "START",
                        source: err,
                    });
                }
            }
            Ok(())
        }

        fn drop_stream(&self) -> Result<(), RuntimeError> {
            let ret = unsafe { libc::ioctl(self.file.as_raw_fd(), SNDRV_PCM_IOCTL_DROP as _) };
            if ret < 0 {
                return Err(RuntimeError::Pcm {
                    op: "DROP",
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(())
        }

        fn writei(&self, ptr: *const u8, frames: usize) -> Result<usize, RuntimeError> {
            let mut xfer = SndXferi {
                result: 0,
                buf: ptr as *mut libc::c_void,
                frames: frames as libc::c_ulong,
            };
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_PCM_IOCTL_WRITEI_FRAMES as _,
                    &mut xfer as *mut _,
                )
            };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                return match err.raw_os_error() {
                    Some(libc::EPIPE) => Err(RuntimeError::Xrun),
                    Some(libc::ESTRPIPE) => Err(RuntimeError::Suspended),
                    _ => Err(RuntimeError::Pcm {
                        op: "WRITEI",
                        source: err,
                    }),
                };
            }
            Ok(xfer.result.max(0) as usize)
        }

        fn readi(&self, ptr: *mut u8, frames: usize) -> Result<usize, RuntimeError> {
            let mut xfer = SndXferi {
                result: 0,
                buf: ptr as *mut libc::c_void,
                frames: frames as libc::c_ulong,
            };
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_PCM_IOCTL_READI_FRAMES as _,
                    &mut xfer as *mut _,
                )
            };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                return match err.raw_os_error() {
                    Some(libc::EPIPE) => Err(RuntimeError::Xrun),
                    Some(libc::ESTRPIPE) => Err(RuntimeError::Suspended),
                    _ => Err(RuntimeError::Pcm {
                        op: "READI",
                        source: err,
                    }),
                };
            }
            Ok(xfer.result.max(0) as usize)
        }
    }

    struct AlsaSpeakerOutput {
        pcm: RawAlsaPcm,
        i32_buf: Vec<i32>,
    }

    impl SpeakerOutputSink for AlsaSpeakerOutput {
        fn prepare(&mut self) -> Result<(), RuntimeError> {
            self.pcm.prepare()
        }

        fn drop_stream(&mut self) -> Result<(), RuntimeError> {
            self.pcm.drop_stream()
        }

        fn write_planar(&mut self, channels: &[&[f32]]) -> Result<(), RuntimeError> {
            let frames = channels.first().map(|c| c.len()).unwrap_or(0);
            let total = frames * self.pcm.channels;
            if self.i32_buf.len() < total {
                self.i32_buf.resize(total, 0);
            }
            match self.pcm.fmt {
                SampleFmt::S24Le => pack_planar_to_s24_lsb32(channels, &mut self.i32_buf[..total]),
                _ => pack_planar_to_s32(channels, &mut self.i32_buf[..total]),
            }
            let mut written = 0usize;
            while written < frames {
                let byte_off = written * self.pcm.channels * size_of::<i32>();
                let ptr = unsafe { (self.i32_buf.as_ptr() as *const u8).add(byte_off) };
                let n = self.pcm.writei(ptr, frames - written)?;
                if n == 0 {
                    break;
                }
                written += n;
            }
            Ok(())
        }
    }

    struct AlsaLoopbackInput {
        pcm: RawAlsaPcm,
        f32_buf: Vec<f32>,
        i32_buf: Vec<i32>,
        i16_buf: Vec<i16>,
    }

    impl AudioInputSource for AlsaLoopbackInput {
        fn read_stereo(
            &mut self,
            left: &mut [f32],
            right: &mut [f32],
        ) -> Result<bool, RuntimeError> {
            let frames = left.len().min(right.len());
            let mut read = 0usize;
            while read < frames {
                let rem = frames - read;
                let res = match self.pcm.fmt {
                    SampleFmt::FloatLe => {
                        let ptr = unsafe {
                            (self.f32_buf.as_mut_ptr() as *mut u8).add(read * 2 * size_of::<f32>())
                        };
                        self.pcm.readi(ptr, rem)
                    }
                    SampleFmt::S32Le | SampleFmt::S24Le => {
                        let ptr = unsafe {
                            (self.i32_buf.as_mut_ptr() as *mut u8).add(read * 2 * size_of::<i32>())
                        };
                        self.pcm.readi(ptr, rem)
                    }
                    SampleFmt::S16Le => {
                        let ptr = unsafe {
                            (self.i16_buf.as_mut_ptr() as *mut u8).add(read * 2 * size_of::<i16>())
                        };
                        self.pcm.readi(ptr, rem)
                    }
                };
                match res {
                    Ok(0) => break,
                    Ok(n) => read += n,
                    Err(RuntimeError::Xrun) => {
                        let _ = self.pcm.prepare();
                        left[read..frames].fill(0.0);
                        right[read..frames].fill(0.0);
                        return Ok(true);
                    }
                    Err(RuntimeError::Suspended) => {
                        let _ = self.pcm.prepare();
                        left.fill(0.0);
                        right.fill(0.0);
                        return Ok(true);
                    }
                    Err(e) => return Err(e),
                }
            }
            match self.pcm.fmt {
                SampleFmt::FloatLe => unpack_interleaved_f32_stereo(&self.f32_buf[..frames * 2], left, right),
                SampleFmt::S32Le | SampleFmt::S24Le => {
                    unpack_interleaved_s32_stereo(&self.i32_buf[..frames * 2], left, right)
                }
                SampleFmt::S16Le => unpack_interleaved_s16_stereo(&self.i16_buf[..frames * 2], left, right),
            }
            Ok(true)
        }
    }

    struct SenseChannelMap {
        v_slot: usize,
        i_slot: usize,
        v_scale: f32,
        i_scale: f32,
    }

    struct AlsaSenseInput {
        pcm: RawAlsaPcm,
        raw_i16: Vec<i16>,
        raw_i32: Vec<i32>,
        channels: Vec<SenseChannelMap>,
    }

    impl ViSenseSource for AlsaSenseInput {
        fn ensure_started(&mut self) {
            let _ = self.pcm.prepare();
            let _ = self.pcm.start();
        }

        fn drop_stream(&mut self) {
            let _ = self.pcm.drop_stream();
        }

        fn read_vi(
            &mut self,
            v_bufs: &mut [Vec<f32>],
            i_bufs: &mut [Vec<f32>],
            frames: usize,
        ) -> Result<bool, RuntimeError> {
            let n_ch = self.pcm.channels;
            let n_drv = self.channels.len().min(v_bufs.len()).min(i_bufs.len());
            if n_drv == 0 {
                return Ok(false);
            }
            match self.pcm.fmt {
                SampleFmt::S16Le => {
                    let needed = frames * n_ch;
                    if self.raw_i16.len() < needed {
                        self.raw_i16.resize(needed, 0);
                    }
                    match self.pcm.readi(self.raw_i16.as_mut_ptr() as *mut u8, frames) {
                        Ok(n) if n == frames => {
                            for f in 0..frames {
                                let base = f * n_ch;
                                for (d, map) in self.channels.iter().take(n_drv).enumerate() {
                                    if map.v_slot < n_ch && map.i_slot < n_ch {
                                        v_bufs[d][f] = (self.raw_i16[base + map.v_slot] as f32)
                                            * map.v_scale;
                                        i_bufs[d][f] = (self.raw_i16[base + map.i_slot] as f32)
                                            * map.i_scale;
                                    } else {
                                        v_bufs[d][f] = 0.0;
                                        i_bufs[d][f] = 0.0;
                                    }
                                }
                            }
                            Ok(true)
                        }
                        Err(RuntimeError::Xrun | RuntimeError::Suspended) => {
                            let _ = self.pcm.prepare();
                            let _ = self.pcm.start();
                            Ok(false)
                        }
                        _ => Ok(false),
                    }
                }
                _ => {
                    let needed = frames * n_ch;
                    if self.raw_i32.len() < needed {
                        self.raw_i32.resize(needed, 0);
                    }
                    match self.pcm.readi(self.raw_i32.as_mut_ptr() as *mut u8, frames) {
                        Ok(n) if n == frames => {
                            let scale = 1.0 / 65_536.0;
                            for f in 0..frames {
                                let base = f * n_ch;
                                for (d, map) in self.channels.iter().take(n_drv).enumerate() {
                                    if map.v_slot < n_ch && map.i_slot < n_ch {
                                        v_bufs[d][f] = (self.raw_i32[base + map.v_slot] as f32)
                                            * scale
                                            * map.v_scale;
                                        i_bufs[d][f] = (self.raw_i32[base + map.i_slot] as f32)
                                            * scale
                                            * map.i_scale;
                                    } else {
                                        v_bufs[d][f] = 0.0;
                                        i_bufs[d][f] = 0.0;
                                    }
                                }
                            }
                            Ok(true)
                        }
                        Err(RuntimeError::Xrun | RuntimeError::Suspended) => {
                            let _ = self.pcm.prepare();
                            let _ = self.pcm.start();
                            Ok(false)
                        }
                        _ => Ok(false),
                    }
                }
            }
        }
    }

    fn discover_pcm_on_card(
        ctl_path: &Path,
        stream: libc::c_int,
        prefer: &[&str],
        avoid: &[&str],
    ) -> Option<PathBuf> {
        let ctl = OpenOptions::new().read(true).write(true).open(ctl_path).ok()?;
        let mut cinfo: SndCtlCardInfo = unsafe { std::mem::zeroed() };
        if unsafe { libc::ioctl(ctl.as_raw_fd(), SNDRV_CTL_IOCTL_CARD_INFO as _, &mut cinfo) } < 0 {
            return None;
        }
        let card_num = cinfo.card;
        let mut dev: libc::c_int = -1;
        let mut best: Option<(usize, PathBuf)> = None;
        let mut fallback: Option<PathBuf> = None;
        let suffix = if stream == SNDRV_PCM_STREAM_PLAYBACK { 'p' } else { 'c' };

        loop {
            if unsafe {
                libc::ioctl(
                    ctl.as_raw_fd(),
                    SNDRV_CTL_IOCTL_PCM_NEXT_DEVICE as _,
                    &mut dev,
                )
            } < 0
                || dev < 0
            {
                break;
            }
            let mut pinfo: SndPcmInfoUapi = unsafe { std::mem::zeroed() };
            pinfo.device = dev as u32;
            pinfo.subdevice = 0;
            pinfo.stream = stream;
            if unsafe {
                libc::ioctl(ctl.as_raw_fd(), SNDRV_CTL_IOCTL_PCM_INFO as _, &mut pinfo)
            } < 0
            {
                continue;
            }
            let name = format!("{} {}", cstr_bytes(&pinfo.id), cstr_bytes(&pinfo.name))
                .to_ascii_lowercase();
            if avoid.iter().any(|bad| name.contains(bad)) {
                continue;
            }
            let path = PathBuf::from(format!("/dev/snd/pcmC{card_num}D{dev}{suffix}"));
            if let Some(rank) = prefer.iter().position(|good| name.contains(good)) {
                if best.as_ref().is_none_or(|(best_rank, _)| rank < *best_rank) {
                    best = Some((rank, path));
                }
            } else if fallback.is_none() {
                fallback = Some(path);
            }
        }
        best.map(|(_, path)| path).or(fallback)
    }

    fn spawn_control_socket(
        sock_path: PathBuf,
        mvsc_bits: Arc<AtomicU64>,
        shutdown: Arc<AtomicBool>,
    ) {
        thread::spawn(move || {
            if let Some(parent) = sock_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::remove_file(&sock_path);
            let Ok(listener) = UnixListener::bind(&sock_path) else {
                warn!(path = %sock_path.display(), "could not bind control socket");
                return;
            };
            let _ = listener.set_nonblocking(true);
            while !shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let reader = BufReader::new(match stream.try_clone() {
                            Ok(s) => s,
                            Err(_) => continue,
                        });
                        for line in reader.lines().map_while(Result::ok) {
                            if let Some(v) = parse_mvsc_command(&line) {
                                mvsc_bits.store(v.to_bits(), Ordering::Relaxed);
                                let _ = writeln!(stream, "{{\"ok\":true,\"mvsc\":{v:.4}}}");
                            } else if line.trim() == "status" {
                                let cur = f64::from_bits(mvsc_bits.load(Ordering::Relaxed));
                                let _ = writeln!(stream, "{{\"ok\":true,\"mvsc\":{cur:.4}}}");
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        let mut pfd = libc::pollfd {
                            fd: listener.as_raw_fd(),
                            events: libc::POLLIN,
                            revents: 0,
                        };
                        unsafe {
                            let _ = libc::poll(&mut pfd, 1, 500);
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = std::fs::remove_file(&sock_path);
        });
    }

    static SHUTDOWN_FLAG: AtomicBool = AtomicBool::new(false);

    extern "C" fn handle_signal(_sig: libc::c_int) {
        SHUTDOWN_FLAG.store(true, Ordering::SeqCst);
    }

    /// Pin the current process/thread to efficiency (lowest-capacity) cores on
    /// heterogeneous SoCs (e.g. CPUs 1-4 on M4 Max, 0-3 on M1-M3/M4 Air/Neo).
    /// Respects any pre-existing CPU affinity mask and is a no-op on homogeneous CPUs.
    pub fn pin_to_efficiency_cores() {
        let mut orig: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut orig) } != 0 {
            return;
        }

        let mut caps: Vec<(usize, u32)> = Vec::new();
        for cpu in 0..128usize {
            if !unsafe { libc::CPU_ISSET(cpu, &orig) } {
                continue;
            }
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(cap) = text.trim().parse::<u32>() {
                    if cap > 0 {
                        caps.push((cpu, cap));
                    }
                }
            }
        }
        if caps.len() < 2 {
            return;
        }
        let min_cap = caps.iter().map(|&(_, c)| c).min().unwrap_or(0);
        let max_cap = caps.iter().map(|&(_, c)| c).max().unwrap_or(0);
        if min_cap >= max_cap {
            return;
        }

        let mut ecores: Vec<usize> = Vec::new();
        let mut target: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for (cpu, cap) in caps {
            if cap == min_cap {
                unsafe { libc::CPU_SET(cpu, &mut target) };
                ecores.push(cpu);
            }
        }
        if ecores.is_empty() {
            return;
        }
        if unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &target) } == 0 {
            info!(
                cpus = ?ecores,
                capacity = min_cap,
                "pinned beatdropd to efficiency cores"
            );
        } else {
            warn!("failed to pin beatdropd to efficiency cores");
        }
    }

    /// Lower per-task RT `uclamp_min` so `SCHED_FIFO` audio wakes do not force
    /// `schedutil` to boost the CPU cluster to maximum frequency.
    pub fn set_rt_uclamp_min(util_min: u32) {
        #[repr(C)]
        struct SchedAttr {
            size: u32,
            sched_policy: u32,
            sched_flags: u64,
            sched_nice: i32,
            sched_priority: u32,
            sched_runtime: u64,
            sched_deadline: u64,
            sched_period: u64,
            sched_util_min: u32,
            sched_util_max: u32,
        }
        const SCHED_FLAG_KEEP_POLICY: u64 = 0x08;
        const SCHED_FLAG_KEEP_PARAMS: u64 = 0x10;
        const SCHED_FLAG_UTIL_CLAMP_MIN: u64 = 0x20;

        let attr = SchedAttr {
            size: size_of::<SchedAttr>() as u32,
            sched_policy: 0,
            sched_flags: SCHED_FLAG_KEEP_POLICY
                | SCHED_FLAG_KEEP_PARAMS
                | SCHED_FLAG_UTIL_CLAMP_MIN,
            sched_nice: 0,
            sched_priority: 0,
            sched_runtime: 0,
            sched_deadline: 0,
            sched_period: 0,
            sched_util_min: util_min.min(1024),
            sched_util_max: 1024,
        };
        let rc = unsafe {
            libc::syscall(
                libc::SYS_sched_setattr,
                0 as libc::pid_t,
                &attr as *const SchedAttr,
                0u32,
            )
        };
        if rc == 0 {
            info!(util_min = attr.sched_util_min, "set RT uclamp_min");
        } else {
            warn!(
                errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
                "sched_setattr(uclamp_min) unavailable; continuing with kernel default"
            );
        }
    }

    /// Entry point for live Linux speaker protection & real-time audio processing.
    pub fn run_linux_daemon(
        cfg: &DeviceConfig,
        pipeline: &mut SpeakerPipeline,
        opts: &RuntimeOptions,
    ) -> Result<(), RuntimeError> {
        // 0. Pin daemon (and all threads it spawns) to efficiency cores before RT setup.
        pin_to_efficiency_cores();

        // 1. Lock pages in RAM & request SCHED_FIFO priority (best-effort warn if unprivileged).
        unsafe {
            if libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) != 0 {
                warn!("mlockall failed (continuing without locked memory)");
            }
            let param = libc::sched_param { sched_priority: 70 };
            if libc::sched_setscheduler(0, libc::SCHED_FIFO, &param) != 0 {
                warn!("SCHED_FIFO unavailable (continuing at default scheduler priority)");
            }
            libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
            libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
        }
        set_rt_uclamp_min(0);

        // 2. Restore persisted thermal state (or conservatively assume warm start).
        match pipeline.safety_mut().load_state_file(&opts.state_path) {
            Ok(true) => info!(path = %opts.state_path.display(), "restored persisted thermal state"),
            Ok(false) => info!("no prior thermal state file; initialized conservative warm start"),
            Err(e) => warn!(error = %e, "thermal state unreadable; initialized conservative warm start"),
        }

        // 3. Acquire exclusive ALSA `"Speaker Volume Unlock"` lock (waiting for deferred probe).
        let wait_deadline =
            std::time::Instant::now() + std::time::Duration::from_secs(opts.wait_card_secs);
        let (mut lease, ctl_path) = loop {
            if SHUTDOWN_FLAG.load(Ordering::Relaxed) {
                return Ok(());
            }
            let found = match &opts.control_dev {
                Some(p) => LinuxAlsaLease::open(p).ok().map(|l| (l, p.clone())),
                None => {
                    let mut res = None;
                    for card in 0..32u32 {
                        let p = PathBuf::from(format!("/dev/snd/controlC{card}"));
                        if !p.exists() {
                            continue;
                        }
                        if let Ok(l) = LinuxAlsaLease::open(&p) {
                            res = Some((l, p));
                            break;
                        }
                    }
                    res
                }
            };
            if let Some(pair) = found {
                break pair;
            }
            if std::time::Instant::now() >= wait_deadline {
                return Err(RuntimeError::DeviceNotFound(
                    "ALSA card with 'Speaker Volume Unlock'".into(),
                ));
            }
            thread::sleep(std::time::Duration::from_millis(250));
        };

        // 3b. Verify hardware TDM slot order against config before ever opening PCM or unmuting (#4 / H3).
        //     Fail closed if the kernel control is missing, unreadable, or mismatched.
        let hw_slots = lease.speaker_channel_map()?.ok_or_else(|| {
            RuntimeError::Lease(LeaseError::HardwareMismatch(
                "kernel did not expose Speaker Channel Map".to_string(),
            ))
        })?;
        crate::lease::verify_speaker_channel_map(cfg, &hw_slots)
            .map_err(|msg| RuntimeError::Lease(LeaseError::HardwareMismatch(msg)))?;
        info!(channels = ?hw_slots, "verified kernel Speaker Channel Map against config");

        // 3c. Configure speaker mixer routing (e.g. Speaker Playback Mux -> Secondary on MCA/M4 Air)
        //     and enter strict SAFETY_LEASE mode BEFORE opening playback PCM (#13), then
        //     immediately mute hardware fail-closed so fe_startup binds this process cleanly.
        let wants_sense_pre = cfg
            .safety
            .drivers
            .iter()
            .any(|d| d.amp.sense_mode == crate::config::SenseMode::ClosedLoop);
        if let Ok(n) = lease.init_speaker_mixer(wants_sense_pre) {
            info!(
                controls = n,
                wants_sense = wants_sense_pre,
                "pre-configured speaker mixer before entering strict safety lease"
            );
        }
        lease.unmute(LeaseParams::default())?;
        lease.mute()?;

        // 4. Open speaker playback PCM on the same card (strictly inside 8..20 ms ring).
        //    Prefer "speaker"/"aop" (J616/J700/M5) and "secondary" (M4 Air J713 / M1-M3 MCA
        //    dedicated speaker FE, leaving "primary" free for the headphone jack).
        let playback_path = opts
            .playback_pcm
            .clone()
            .or_else(|| {
                discover_pcm_on_card(
                    &ctl_path,
                    SNDRV_PCM_STREAM_PLAYBACK,
                    &["speaker", "aop", "secondary", "primary"],
                    &["headphone", "hdmi", "dp"],
                )
            })
            .ok_or_else(|| {
                RuntimeError::DeviceNotFound("speaker playback PCM on Apple audio card".into())
            })?;

        let out_pcm = RawAlsaPcm::open(
            &playback_path,
            cfg.output_channels,
            cfg.sample_rate_hz,
            opts.period_frames,
            opts.periods,
            &[SampleFmt::S32Le, SampleFmt::S24Le],
            false,
        )?;
        info!(
            pcm = %playback_path.display(),
            fmt = ?out_pcm.fmt,
            period = out_pcm.period_frames,
            buffer = out_pcm.buffer_frames,
            "opened protected speaker playback PCM"
        );
        let pf = out_pcm.period_frames;
        let mut output = AlsaSpeakerOutput {
            i32_buf: vec![0; pf * cfg.output_channels],
            pcm: out_pcm,
        };

        // 5. Optional V/I sense capture PCM for closed-loop boards (16-slot TDM first, fallback 2*N).
        let wants_sense = cfg
            .safety
            .drivers
            .iter()
            .any(|d| d.amp.sense_mode == SenseMode::ClosedLoop);
        let mut sense_opt = if wants_sense {
            let sense_path = opts.sense_pcm.clone().or_else(|| {
                discover_pcm_on_card(
                    &ctl_path,
                    SNDRV_PCM_STREAM_CAPTURE,
                    &["sense"],
                    &["mic", "headset"],
                )
            });
            sense_path.and_then(|sp| {
                let opened = RawAlsaPcm::open(
                    &sp,
                    16,
                    cfg.sample_rate_hz,
                    pf,
                    opts.periods.max(3),
                    &[SampleFmt::S16Le, SampleFmt::S32Le],
                    true,
                )
                .or_else(|_| {
                    RawAlsaPcm::open(
                        &sp,
                        cfg.output_channels * 2,
                        cfg.sample_rate_hz,
                        pf,
                        opts.periods.max(3),
                        &[SampleFmt::S16Le, SampleFmt::S32Le],
                        true,
                    )
                });
                match opened {
                    Ok(pcm) => {
                        let _ = pcm.prepare();
                        let _ = pcm.start();
                        info!(pcm = %sp.display(), ch = pcm.channels, "opened and started closed-loop V/I sense PCM");
                        let channels: Vec<SenseChannelMap> = cfg
                            .safety
                            .drivers
                            .iter()
                            .enumerate()
                            .map(|(i, d)| {
                                let (v_slot, i_slot) = d.amp.sense_slots(i);
                                SenseChannelMap {
                                    v_slot,
                                    i_slot,
                                    v_scale: d.amp.sense_v_scale(),
                                    i_scale: d.amp.sense_i_scale(),
                                }
                            })
                            .collect();
                        let n_ch = pcm.channels;
                        Some(AlsaSenseInput {
                            raw_i16: vec![0; pf * n_ch],
                            raw_i32: vec![0; pf * n_ch],
                            channels,
                            pcm,
                        })
                    }
                    Err(e) => {
                        warn!(error = %e, "V/I sense PCM unavailable; running conservative open-loop");
                        None
                    }
                }
            })
        } else {
            None
        };

        // 6. Spawn non-RT control socket listener & shutdown poller.
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_sig = Arc::clone(&shutdown);
        thread::spawn(move || {
            while !shutdown_sig.load(Ordering::Relaxed) {
                if SHUTDOWN_FLAG.load(Ordering::Relaxed) {
                    shutdown_sig.store(true, Ordering::Relaxed);
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(250));
            }
        });

        let mvsc_bits = Arc::new(AtomicU64::new(opts.initial_mvsc.clamp(0.0, 1.0).to_bits()));
        let client_muted = Arc::new(AtomicBool::new(false));
        if let Some(sock) = &opts.control_socket {
            spawn_control_socket(sock.clone(), Arc::clone(&mvsc_bits), Arc::clone(&shutdown));
        }

        let mut rt_opts = opts.clone();
        rt_opts.period_frames = pf;

        // 7. Run RT loop fed by PipeWire sink IPC socket (default) or explicit --input-pcm override.
        if let Some(input_path) = &opts.input_pcm {
            let in_pcm = RawAlsaPcm::open(
                input_path,
                2,
                cfg.sample_rate_hz,
                pf,
                opts.periods.max(3),
                &[SampleFmt::FloatLe, SampleFmt::S32Le, SampleFmt::S16Le],
                false,
            )?;
            in_pcm.prepare()?;
            info!(pcm = %input_path.display(), fmt = ?in_pcm.fmt, "opened explicit stereo ALSA input PCM");
            let mut input = AlsaLoopbackInput {
                f32_buf: vec![0.0; pf * 2],
                i32_buf: vec![0; pf * 2],
                i16_buf: vec![0; pf * 2],
                pcm: in_pcm,
            };
            run_rt_loop(
                cfg,
                pipeline,
                &mut lease,
                &mut input,
                &mut output,
                sense_opt.as_mut(),
                &rt_opts,
                shutdown,
                mvsc_bits,
                client_muted,
            )
        } else {
            let mut input = crate::ipc::UnixAudioServer::bind(
                &opts.audio_socket,
                cfg.sample_rate_hz,
                pf,
                Arc::clone(&mvsc_bits),
                Arc::clone(&client_muted),
            )
            .map_err(|source| RuntimeError::Pcm {
                op: "audio_socket_bind",
                source,
            })?;
            run_rt_loop(
                cfg,
                pipeline,
                &mut lease,
                &mut input,
                &mut output,
                sense_opt.as_mut(),
                &rt_opts,
                shutdown,
                mvsc_bits,
                client_muted,
            )
        }
    }
}
