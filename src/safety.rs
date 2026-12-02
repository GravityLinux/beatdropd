// SPDX-License-Identifier: GPL-2.0-or-later
//! Unified real-time inline speaker protection engine (Stage 10 safety core).
//!
//! Zero heap allocations during steady-state RT processing. Mirrors Apple's
//! `AULoudspeakerManagerV2` architecture while enforcing strict physical safety
//! invariants under overlapping failure modes:
//! - Multiband displacement limiting (2-stage minimum-phase dynamic low-shelf)
//!   + lookahead post-shelf broadband excursion backup (`<= 1.02x X_max` at all freqs)
//! - Multiband cone-velocity limiting (2-section flat-top minimum-phase resonance notch)
//!   + lookahead post-notch broadband velocity backup (`<= 1.05x V_max` at all freqs)
//! - Sample-peak limiting with pilot-tone headroom reservation (`amplitude_limit - pilot_headroom`)
//! - Optional 4-timescale Class-D boost-rail power limiting (`ControlPower`, broadband all-ch linked,
//!   unbounded emergency cut on sustained 1s/60s rail overload)
//! - 2-node Foster RC thermal limiting (lookahead-synchronized outgoing-buffer power prediction,
//!   broadband `thermal_link_group` linked, instant hard ceiling clamp below `hard_limit_c`,
//!   configurable slow cooldown release, fsync'd boot-id/monotonic restart persistence)

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::{ConfigError, DriverSafetySpec, PowerRailSpec, SafetyConfig};
use crate::excursion::ExcursionModel;
use crate::thermal::{DriverThermalState, ThermalModel, ThermalSnapshot, ThermalTelemetry};

/// Maximum supported speaker channels (enforced in `SafetyEngine::new` and `DeviceConfig::validate`).
pub const MAX_SAFETY_CHANNELS: usize = 64;
/// Maximum internal sub-block size so lookahead thermal/power prediction stays tightly coupled
/// and steady-state RT processing never heap-allocates.
const MAX_RT_SUBBLOCK: usize = 256;

/// Per-driver live telemetry snapshot.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ChannelTelemetry {
    pub name: String,
    pub thermal: ThermalTelemetry,
    pub thermal_gain: f64,
    pub power_gain: f64,
    pub fast_gain: f64,
    pub vel_band_gain: f64,
    pub disp_band_gain: f64,
    pub peak_excursion_ratio: f64,
    pub peak_velocity_ratio: f64,
}

#[derive(Debug, Clone, Copy)]
struct Filter2 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Filter2 {
    /// Unit-peak-gain 2nd-order bandpass (`H(j*w0) = 1.0 + 0j`):
    /// `y = x - (1 - g) * bp(x)` is an exact minimum-phase peaking notch (bit-exact identity at g=1).
    fn unit_bandpass(f0_hz: f64, q: f64, sr_hz: f64) -> Self {
        let f = f0_hz.clamp(20.0, 0.45 * sr_hz);
        let w0 = 2.0 * PI * f / sr_hz;
        let alpha = w0.sin() / (2.0 * q.max(0.25));
        let c = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 1st-order low-pass (`H(0) = 1`, `H(inf) = 0`):
    /// `y = x - (1 - g) * lp(x)` is an exact minimum-phase low-shelf (bit-exact identity at g=1).
    fn first_order_lp(fc_hz: f64, sr_hz: f64) -> Self {
        let f = fc_hz.clamp(20.0, 0.45 * sr_hz);
        let k = (PI * f / sr_hz).tan();
        let norm = 1.0 / (1.0 + k);
        Self {
            b0: k * norm,
            b1: k * norm,
            b2: 0.0,
            a1: (k - 1.0) * norm,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        let z1 = self.b1 * x - self.a1 * y + self.z2;
        let z2 = self.b2 * x - self.a2 * y;
        self.z1 = if z1.abs() < 1e-24 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-24 { 0.0 } else { z2 };
        if y.abs() < 1e-24 { 0.0 } else { y }
    }
}

#[derive(Debug)]
struct PowerRailLimiter {
    enabled: bool,
    time_scales_s: [f64; 4],
    hard_limits_w: [f64; 4],
    min_soft_gain: f64,
    ema_w: [f64; 4],
    gain: f64,
    attack_coeff_block_ref: f64,
    release_coeff_block_ref: f64,
}

impl PowerRailLimiter {
    fn new(spec: Option<&PowerRailSpec>) -> Self {
        match spec {
            Some(s) if s.enabled => Self {
                enabled: true,
                time_scales_s: [
                    s.time_scales_s[0].max(1e-4),
                    s.time_scales_s[1].max(1e-4),
                    s.time_scales_s[2].max(1e-4),
                    s.time_scales_s[3].max(1e-4),
                ],
                hard_limits_w: s.hard_limits_w,
                min_soft_gain: 10.0_f64.powf(-s.max_attenuation_db.abs() / 20.0),
                ema_w: [0.0; 4],
                gain: 1.0,
                attack_coeff_block_ref: 0.010,  // 10 ms attack
                release_coeff_block_ref: 0.500, // 500 ms release
            },
            _ => Self {
                enabled: false,
                time_scales_s: [0.001, 0.1, 1.0, 60.0],
                hard_limits_w: [1e6; 4],
                min_soft_gain: 1.0,
                ema_w: [0.0; 4],
                gain: 1.0,
                attack_coeff_block_ref: 0.010,
                release_coeff_block_ref: 0.500,
            },
        }
    }

    fn target_gain(&self, proposed_total_power_w: f64, dt_s: f64) -> f64 {
        if !self.enabled || proposed_total_power_w <= 1e-9 {
            return 1.0;
        }
        let mut g_req = 1.0_f64;
        for k in 0..4 {
            let lim = self.hard_limits_w[k];
            if lim <= 0.0 {
                continue;
            }
            let a = (-dt_s / self.time_scales_s[k]).exp();
            let pred_w = a * self.ema_w[k] + (1.0 - a) * proposed_total_power_w;
            if pred_w > lim {
                let p_allow = ((lim - a * self.ema_w[k]).max(0.0)) / (1.0 - a).max(1e-9);
                let p_eff = p_allow.min(lim);
                let mut gk = (p_eff / proposed_total_power_w).max(0.0).sqrt();
                // H6 fix: keep max_attenuation_db soft cap on transient windows (k=0,1),
                // but allow unrestricted emergency rail protection on sustained windows (k=2,3)
                // so a 2.5 W boost rail cannot be overloaded continuously at 6-12 W.
                if k < 2 {
                    gk = gk.max(self.min_soft_gain);
                }
                if gk < g_req {
                    g_req = gk;
                }
            }
        }
        g_req.clamp(0.0, 1.0)
    }

    fn update(&mut self, actual_total_power_w: f64, dt_s: f64) {
        if !self.enabled || dt_s <= 0.0 {
            return;
        }
        for k in 0..4 {
            let a = (-dt_s / self.time_scales_s[k]).exp();
            self.ema_w[k] = a * self.ema_w[k] + (1.0 - a) * actual_total_power_w;
        }
    }
}

/// O(1) amortized sliding-window minimum deque (pre-allocated, zero RT allocation).
#[derive(Debug)]
struct MinDeque {
    buf: Vec<(u64, f64)>,
    head: usize,
    len: usize,
    cap: usize,
    window: u64,
}

impl MinDeque {
    fn new(window: usize) -> Self {
        let win = window.max(1);
        let cap = win + 1;
        Self {
            buf: vec![(0, 1.0); cap],
            head: 0,
            len: 0,
            cap,
            window: win as u64,
        }
    }

    #[inline]
    fn push(&mut self, idx: u64, val: f64) -> f64 {
        while self.len > 0 && idx.saturating_sub(self.buf[self.head].0) >= self.window {
            self.head += 1;
            if self.head == self.cap {
                self.head = 0;
            }
            self.len -= 1;
        }
        while self.len > 0 {
            let mut back = self.head + self.len - 1;
            if back >= self.cap {
                back -= self.cap;
            }
            if self.buf[back].1 >= val {
                self.len -= 1;
            } else {
                break;
            }
        }
        let mut tail = self.head + self.len;
        if tail >= self.cap {
            tail -= self.cap;
        }
        self.buf[tail] = (idx, val);
        self.len += 1;
        self.buf[self.head].1
    }
}

#[derive(Debug)]
struct DriverChannel {
    name: String,
    fast_link_group: Option<u8>,
    thermal_link_group: Option<u8>,
    effective_amp_limit: f64,
    control_displacement: bool,
    control_velocity: bool,
    control_sample_peak: bool,
    vel_min_band_gain: f64,
    slow_release_s: f64,
    thermal: ThermalModel,
    excursion: ExcursionModel,
    // Lookahead post-multiband preview filters + kinematics checker (C10 / H6 fix)
    la_disp_lp1: Filter2,
    la_disp_lp2: Filter2,
    la_vel_bp: Filter2,
    la_post_excursion: ExcursionModel,
    // Audio-path post-filter real-time feedback safety kinematics guard (H9 fix)
    audio_post_excursion: ExcursionModel,
    // Audio-path multiband filters (single wide velocity notch: no 2x serial stacking)
    vel_bp: Filter2,
    disp_lp1: Filter2,
    disp_lp2: Filter2,
    delay_buf: Vec<f32>,
    fast_min: MinDeque,
    disp_min: MinDeque,
    vel_min: MinDeque,
    write_pos: usize,
    sample_idx: u64,
    fast_gain: f64,
    disp_gain: f64,
    vel_gain: f64,
    thermal_gain: f64,
    emit_scratch: Vec<f32>,
    out_scratch: Vec<f32>,
    last_peak_excursion_ratio: f64,
    last_peak_velocity_ratio: f64,
}

impl DriverChannel {
    fn new(spec: &DriverSafetySpec, sample_rate_hz: u32, lookahead_samples: usize) -> Self {
        let delay_len = lookahead_samples.max(1);
        let sr = sample_rate_hz as f64;
        let thermal = ThermalModel::new(spec, sample_rate_hz);
        let excursion = ExcursionModel::new(spec, sample_rate_hz);
        let la_post_excursion = ExcursionModel::new(spec, sample_rate_hz);
        let audio_post_excursion = ExcursionModel::new(spec, sample_rate_hz);

        let f_lo = spec.mechanical.velocity_band_hz[0].max(40.0);
        let f_hi = spec.mechanical.velocity_band_hz[1].max(f_lo * 1.25);
        let f0_phys = (spec.mechanical.kms_n_per_m / spec.mechanical.mms_kg).sqrt() / (2.0 * PI);
        let f_vel_center = if (f_lo..=f_hi).contains(&f0_phys) {
            f0_phys
        } else {
            (f_lo * f_hi).sqrt()
        };
        let q_vel = (f_vel_center / (f_hi - f_lo).max(120.0)).clamp(0.65, 1.35);
        let f_disp = spec.mechanical.displacement_band_hz.clamp(60.0, 600.0);

        let eff_amp = (spec.mechanical.amplitude_limit - spec.mechanical.pilot_headroom.max(0.0))
            .max(0.01);
        let vel_min_band_gain =
            10.0_f64.powf(-spec.mechanical.max_velocity_attenuation_db.abs() / 20.0);
        let slow_release_s = thermal.slow_release_s().max(0.1);

        let vel_bp = Filter2::unit_bandpass(f_vel_center, q_vel, sr);
        let disp_lp1 = Filter2::first_order_lp(f_disp, sr);
        let disp_lp2 = Filter2::first_order_lp(f_disp, sr);

        Self {
            name: spec.name.clone(),
            fast_link_group: spec.link_group,
            thermal_link_group: spec.thermal_link_group,
            effective_amp_limit: eff_amp,
            control_displacement: spec.mechanical.control_displacement,
            control_velocity: spec.mechanical.control_velocity
                && spec.mechanical.velocity_limit_m_s > 0.0,
            control_sample_peak: spec.mechanical.control_sample_peak,
            vel_min_band_gain,
            slow_release_s,
            thermal,
            excursion,
            la_disp_lp1: disp_lp1,
            la_disp_lp2: disp_lp2,
            la_vel_bp: vel_bp,
            la_post_excursion,
            audio_post_excursion,
            vel_bp,
            disp_lp1,
            disp_lp2,
            delay_buf: vec![0.0; delay_len],
            // H8 fix: sample written at idx=0 exits at idx=delay_len, so window must be delay_len+1.
            fast_min: MinDeque::new(delay_len + 1),
            disp_min: MinDeque::new(delay_len + 1),
            vel_min: MinDeque::new(delay_len + 1),
            write_pos: 0,
            sample_idx: 0,
            fast_gain: 1.0,
            disp_gain: 1.0,
            vel_gain: 1.0,
            thermal_gain: 1.0,
            emit_scratch: Vec::with_capacity(MAX_RT_SUBBLOCK),
            out_scratch: Vec::with_capacity(MAX_RT_SUBBLOCK),
            last_peak_excursion_ratio: 0.0,
            last_peak_velocity_ratio: 0.0,
        }
    }

    /// Fill `emit_scratch` with the exact `n_frames` samples that will exit `delay_buf`
    /// during this sub-block (from `delay_buf` circularly, plus overflow from `incoming`).
    fn populate_emit_scratch(&mut self, incoming: &[f32]) {
        let n = incoming.len();
        let dlen = self.delay_buf.len();
        self.emit_scratch.clear();
        for i in 0..n {
            let s = if i < dlen {
                self.delay_buf[(self.write_pos + i) % dlen]
            } else {
                let raw = incoming[i - dlen];
                if raw.is_finite() { raw } else { 0.0 }
            };
            self.emit_scratch.push(s);
        }
    }
}

/// Real-time multi-channel speaker protection processor.
#[derive(Debug)]
pub struct SafetyEngine {
    sample_rate_hz: u32,
    lookahead_samples: usize,
    fast_attack_coeff: f64,
    fast_release_coeff: f64,
    disp_release_coeff: f64,
    vel_attack_coeff: f64,
    vel_release_coeff: f64,
    power_rail: PowerRailLimiter,
    channels: Vec<DriverChannel>,
    group_min_gain: [f64; MAX_SAFETY_CHANNELS],
}

impl SafetyEngine {
    pub fn new(config: &SafetyConfig, sample_rate_hz: u32) -> Result<Self, ConfigError> {
        if config.drivers.is_empty() || config.drivers.len() > MAX_SAFETY_CHANNELS {
            return Err(ConfigError::InvalidParam {
                field: "safety.drivers".to_string(),
                detail: format!(
                    "must contain 1..={MAX_SAFETY_CHANNELS} drivers, got {}",
                    config.drivers.len()
                ),
            });
        }
        for d in &config.drivers {
            d.validate()?;
        }

        let sr = sample_rate_hz as f64;
        let coeff = |ms: f64| -> f64 {
            if ms <= 0.0 {
                0.0
            } else {
                (-1.0 / (sr * ms * 1e-3)).exp()
            }
        };

        let channels = config
            .drivers
            .iter()
            .map(|d| DriverChannel::new(d, sample_rate_hz, config.lookahead_samples))
            .collect();

        Ok(Self {
            sample_rate_hz,
            lookahead_samples: config.lookahead_samples.max(1),
            fast_attack_coeff: coeff(config.fast_attack_ms),
            fast_release_coeff: coeff(config.fast_release_ms),
            disp_release_coeff: coeff(50.0), // macOS DisplacementReleaseTime = 50 ms
            vel_attack_coeff: coeff(3.33),   // macOS Velocity AttackTime = 3.33 ms
            vel_release_coeff: coeff(350.0), // macOS VelocityReleaseTime ~35 dB/s
            power_rail: PowerRailLimiter::new(config.power_rail.as_ref()),
            channels,
            group_min_gain: [1.0; MAX_SAFETY_CHANNELS],
        })
    }

    #[allow(dead_code)]
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    #[allow(dead_code)]
    pub fn latency_samples(&self) -> usize {
        self.lookahead_samples
    }

    /// Assume a conservatively warm speaker state across all drivers (used when thermal state
    /// persistence file is missing, corrupt, or untrusted after an unclean reboot).
    #[allow(dead_code)]
    pub fn assume_warm_start(&mut self) {
        for ch in &mut self.channels {
            ch.thermal.assume_warm_start();
        }
    }

    /// Process planar driver buffers in-place (`audio[ch][frame]`).
    /// Internally chunks into `<= MAX_RT_SUBBLOCK` frames so zero heap allocations occur
    /// in RT context and thermal/power predictions stay tightly synchronized with `delay_buf`.
    pub fn process_planar(
        &mut self,
        audio: &mut [&mut [f32]],
        vi_sense: Option<&[Option<(&[f32], &[f32])>]>,
    ) {
        let n_ch = self.channels.len();
        assert_eq!(audio.len(), n_ch, "channel count mismatch");
        let total_frames = if n_ch == 0 { 0 } else { audio[0].len() };
        if total_frames == 0 {
            return;
        }
        for buf in audio.iter() {
            assert_eq!(
                buf.len(),
                total_frames,
                "planar channel frame length mismatch"
            );
        }

        let mut offset = 0;
        while offset < total_frames {
            let n_frames = (total_frames - offset).min(MAX_RT_SUBBLOCK);
            self.process_subblock(audio, vi_sense, offset, n_frames);
            offset += n_frames;
        }
    }

    fn process_subblock(
        &mut self,
        audio: &mut [&mut [f32]],
        vi_sense: Option<&[Option<(&[f32], &[f32])>]>,
        offset: usize,
        n_frames: usize,
    ) {
        for ch in &mut self.channels {
            ch.out_scratch.clear();
            ch.last_peak_excursion_ratio = 0.0;
            ch.last_peak_velocity_ratio = 0.0;
        }

        // 1. C11 fix: predict thermal & power-rail load over the EXACT samples exiting
        //    `delay_buf` during this sub-block (taking max with incoming block power for strict
        //    conservatism so lookahead-synchronized square waves can never breach hard_limit_c).
        let dt_s = (n_frames as f64) / (self.sample_rate_hz as f64);
        let mut target_th_gains = [1.0_f64; MAX_SAFETY_CHANNELS];
        let mut group_th_min = [1.0_f64; MAX_SAFETY_CHANNELS];
        let mut total_proposed_w = 0.0_f64;

        for (c, ch) in self.channels.iter_mut().enumerate() {
            let incoming = &audio[c][offset..offset + n_frames];
            ch.populate_emit_scratch(incoming);
            let use_bemf = ch.thermal.use_back_emf_power();
            let p_emit = ch.excursion.predict_block_power_w(&ch.emit_scratch, use_bemf);
            let p_inc = ch.excursion.predict_block_power_w(incoming, use_bemf);
            let p_pred = p_emit.max(p_inc);
            total_proposed_w += p_pred;

            let g_th = ch.thermal.target_gain(p_pred, dt_s);
            target_th_gains[c] = g_th;
            if let Some(grp) = ch.thermal_link_group {
                let gi = (grp as usize) % group_th_min.len();
                if g_th < group_th_min[gi] {
                    group_th_min[gi] = g_th;
                }
            }
        }
        for (c, ch) in self.channels.iter().enumerate() {
            if let Some(grp) = ch.thermal_link_group {
                target_th_gains[c] = group_th_min[(grp as usize) % group_th_min.len()];
            }
        }

        let target_pwr_gain = self.power_rail.target_gain(total_proposed_w, dt_s);
        let pwr_tau = if target_pwr_gain < self.power_rail.gain {
            self.power_rail.attack_coeff_block_ref
        } else {
            self.power_rail.release_coeff_block_ref
        };
        let pwr_sample_coeff = (-1.0 / ((self.sample_rate_hz as f64) * pwr_tau)).exp();

        // 1b. Precompute per-subblock thermal cooldown targets using Apple's exact slew-capped
        //     exponential release curve (Exp A3: dg_dB/dt = min(|g_dB| / (T_rel / ln(100)), 20 / T_rel)).
        //     Downward thermal attack remains sample-by-sample with instant C11 clamp and NO 12 dB cap.
        let mut th_release_end = [1.0_f64; MAX_SAFETY_CHANNELS];
        let mut th_release_start = [1.0_f64; MAX_SAFETY_CHANNELS];
        let mut th_releasing = [false; MAX_SAFETY_CHANNELS];
        let ln_100 = 100.0_f64.ln();
        for (c, ch) in self.channels.iter().enumerate() {
            let t_target = target_th_gains[c];
            if t_target > ch.thermal_gain {
                th_releasing[c] = true;
                th_release_start[c] = ch.thermal_gain;
                let g_cur = ch.thermal_gain.max(1e-6);
                let g_db = 20.0 * g_cur.log10(); // <= 0.0
                let t_rel = ch.slow_release_s.max(0.1);
                let tau_db = t_rel / ln_100;
                let rate_db_per_s = ((-g_db) / tau_db).min(20.0 / t_rel);
                let next_db = (g_db + rate_db_per_s * dt_s).min(0.0);
                th_release_end[c] = 10.0_f64.powf(next_db / 20.0).min(t_target).clamp(0.0, 1.0);
            }
        }
        let inv_n_frames = 1.0 / (n_frames.max(1) as f64);

        // 2. Sample-by-sample lookahead multiband displacement/velocity + hard broadband
        //    post-filter safety backup + sample-peak + synchronized thermal/power limiting.
        let delay_len = self.lookahead_samples;
        let mut group_disp_min = [1.0_f64; MAX_SAFETY_CHANNELS];
        let mut group_vel_min = [1.0_f64; MAX_SAFETY_CHANNELS];

        for i in 0..n_frames {
            self.group_min_gain.fill(1.0);
            group_disp_min.fill(1.0);
            group_vel_min.fill(1.0);

            self.power_rail.gain =
                pwr_sample_coeff * self.power_rail.gain + (1.0 - pwr_sample_coeff) * target_pwr_gain;
            if target_pwr_gain < self.power_rail.gain {
                self.power_rail.gain = self.power_rail.gain.min(target_pwr_gain);
            }
            let g_pwr = self.power_rail.gain;
            let g_pwr_pred = g_pwr.max(target_pwr_gain);
            let frac = ((i + 1) as f64) * inv_n_frames;

            let mut sample_broadband_gain = [1.0_f64; MAX_SAFETY_CHANNELS];
            let mut sample_disp_gain = [1.0_f64; MAX_SAFETY_CHANNELS];
            let mut sample_vel_gain = [1.0_f64; MAX_SAFETY_CHANNELS];
            let mut delayed = [0.0_f32; MAX_SAFETY_CHANNELS];

            for (c, ch) in self.channels.iter_mut().enumerate() {
                let raw = audio[c][offset + i];
                let x_in = if raw.is_finite() { raw } else { 0.0 };

                // Update thermal gain first so mechanical limiters see the post-thermal/rail
                // drive (Apple min() precedence: no double-cutting thermal into velocity/disp).
                // C8/C11 fix: downward thermal attack is unconditionally instant whenever
                // target_gain() requests attenuation so a fast tweeter surge from below
                // soft_limit_c can never overshoot hard_limit_c in a single sub-block.
                let t_target = target_th_gains[c];
                if th_releasing[c] {
                    ch.thermal_gain =
                        th_release_start[c] + (th_release_end[c] - th_release_start[c]) * frac;
                } else {
                    ch.thermal_gain = self.fast_attack_coeff * ch.thermal_gain
                        + (1.0 - self.fast_attack_coeff) * t_target;
                    if t_target < ch.thermal_gain {
                        ch.thermal_gain = ch.thermal_gain.min(t_target);
                    }
                }

                let g_slow = (ch.thermal_gain * g_pwr).clamp(0.0, 1.0);
                // Conservative slow gain for mechanical lookahead (accounts for power-rail release).
                let g_slow_pred = (ch.thermal_gain * g_pwr_pred).clamp(0.0, 1.0);

                // Linear TS biquad runs on unscaled x_in; scale output ratios by g_slow_pred.
                let (raw_ex_ratio, raw_vel_ratio) = ch.excursion.step_normalized_kinematics(x_in);
                let ex_ratio = raw_ex_ratio * g_slow_pred;
                let vel_ratio = raw_vel_ratio * g_slow_pred;
                if ex_ratio > ch.last_peak_excursion_ratio {
                    ch.last_peak_excursion_ratio = ex_ratio;
                }
                if vel_ratio > ch.last_peak_velocity_ratio {
                    ch.last_peak_velocity_ratio = vel_ratio;
                }

                let g_disp_req = if ch.control_displacement && ex_ratio > 1.0 {
                    1.0 / ex_ratio
                } else {
                    1.0
                };
                let g_vel_req = if ch.control_velocity && vel_ratio > 1.0 {
                    (1.0 / vel_ratio).max(ch.vel_min_band_gain)
                } else {
                    1.0
                };

                // C10 & H6 fix: preview the multiband-filtered signal already scaled by g_slow_pred
                // using the exact smoothed band gains applied in the audio path, and verify
                // post-filter excursion/velocity. Any off-band or extreme overload slipping past
                // the multiband shelf/notch triggers an instant broadband hard backup!
                let mut preview = (x_in as f64) * g_slow_pred;
                if ch.control_displacement {
                    let lp1 = ch.la_disp_lp1.step(preview);
                    let sg = ch.disp_gain.sqrt();
                    let s1 = preview - (1.0 - sg) * lp1;
                    let lp2 = ch.la_disp_lp2.step(s1);
                    preview = s1 - (1.0 - sg) * lp2;
                }
                if ch.control_velocity {
                    let bp = ch.la_vel_bp.step(preview);
                    preview -= (1.0 - ch.vel_gain) * bp;
                }
                let (post_ex_ratio, post_vel_ratio) =
                    ch.la_post_excursion.step_normalized_kinematics(preview as f32);

                // Always run broadband excursion and velocity backup guards even when the
                // multiband displacement/velocity shelves are disabled (`control_displacement=false`).
                // (`post_vel_ratio` is 0.0 when `velocity_limit_m_s == 0.0`.)
                let g_ex_backup = if post_ex_ratio > 0.98 {
                    (0.95 / post_ex_ratio).min(1.0)
                } else {
                    1.0
                };
                let g_vel_backup = if post_vel_ratio > 0.98 {
                    (0.95 / post_vel_ratio).min(1.0)
                } else {
                    1.0
                };

                let g_pk_req = if ch.control_sample_peak {
                    let pk_ratio = ((x_in.abs() as f64) * g_slow_pred) / ch.effective_amp_limit;
                    if pk_ratio > 1.0 {
                        1.0 / pk_ratio
                    } else {
                        1.0
                    }
                } else {
                    1.0
                };

                let pos = ch.write_pos;
                delayed[c] = ch.delay_buf[pos];
                ch.delay_buf[pos] = x_in;
                ch.write_pos = (pos + 1) % delay_len;

                let idx = ch.sample_idx;
                ch.sample_idx += 1;
                let win_fast = ch
                    .fast_min
                    .push(idx, g_pk_req.min(g_ex_backup).min(g_vel_backup));
                let fc = if win_fast < ch.fast_gain {
                    self.fast_attack_coeff
                } else {
                    self.fast_release_coeff
                };
                ch.fast_gain = fc * ch.fast_gain + (1.0 - fc) * win_fast;
                if win_fast < ch.fast_gain {
                    ch.fast_gain = ch.fast_gain.min(win_fast);
                }

                let win_disp = ch.disp_min.push(idx, g_disp_req);
                let dc = if win_disp < ch.disp_gain {
                    self.fast_attack_coeff
                } else {
                    self.disp_release_coeff
                };
                ch.disp_gain = dc * ch.disp_gain + (1.0 - dc) * win_disp;
                if win_disp < ch.disp_gain {
                    ch.disp_gain = ch.disp_gain.min(win_disp);
                }

                let win_vel = ch.vel_min.push(idx, g_vel_req);
                let vc = if win_vel < ch.vel_gain {
                    self.vel_attack_coeff
                } else {
                    self.vel_release_coeff
                };
                ch.vel_gain = vc * ch.vel_gain + (1.0 - vc) * win_vel;
                // C10 fix: instant downward attack ceiling on velocity gain too.
                if win_vel < ch.vel_gain {
                    ch.vel_gain = ch.vel_gain.min(win_vel);
                }

                let g_bb = (ch.fast_gain * g_slow).clamp(0.0, 1.0);
                sample_broadband_gain[c] = g_bb;
                sample_disp_gain[c] = ch.disp_gain.clamp(0.0, 1.0);
                sample_vel_gain[c] = ch.vel_gain.clamp(0.0, 1.0);
                if let Some(grp) = ch.fast_link_group {
                    let gi = (grp as usize) % self.group_min_gain.len();
                    if g_bb < self.group_min_gain[gi] {
                        self.group_min_gain[gi] = g_bb;
                    }
                    if sample_disp_gain[c] < group_disp_min[gi] {
                        group_disp_min[gi] = sample_disp_gain[c];
                    }
                    if sample_vel_gain[c] < group_vel_min[gi] {
                        group_vel_min[gi] = sample_vel_gain[c];
                    }
                }
            }

            for (c, ch) in self.channels.iter_mut().enumerate() {
                let mut sig = delayed[c] as f64;
                let (g_disp, g_vel, g_bb) = match ch.fast_link_group {
                    Some(grp) => {
                        let gi = (grp as usize) % self.group_min_gain.len();
                        (group_disp_min[gi], group_vel_min[gi], self.group_min_gain[gi])
                    }
                    None => (
                        sample_disp_gain[c],
                        sample_vel_gain[c],
                        sample_broadband_gain[c],
                    ),
                };

                if ch.control_displacement {
                    let lp1 = ch.disp_lp1.step(sig);
                    let sg = g_disp.sqrt();
                    let s1 = sig - (1.0 - sg) * lp1;
                    let lp2 = ch.disp_lp2.step(s1);
                    sig = s1 - (1.0 - sg) * lp2;
                }

                if ch.control_velocity {
                    let bp = ch.vel_bp.step(sig);
                    sig -= (1.0 - g_vel) * bp;
                }

                let mut y_f64 = sig * g_bb;
                // H9 fix: real-time post-filter audio-path kinematics guard catches any
                // shelf-shoulder release mismatch or excursions when multiband shelf is off.
                {
                    let (ax, av) = ch.audio_post_excursion.peek_normalized_kinematics(y_f64 as f32);
                    let mut g_fb = 1.0_f64;
                    if ax > 0.98 {
                        g_fb = g_fb.min(0.95 / ax);
                    }
                    if av > 0.98 {
                        g_fb = g_fb.min(0.95 / av);
                    }
                    if g_fb < 1.0 {
                        y_f64 *= g_fb;
                        ch.fast_gain = ch.fast_gain.min(g_fb);
                    }
                }
                let y = y_f64 as f32;
                let lim = ch.effective_amp_limit as f32;
                let y_safe = if y.is_finite() {
                    if ch.control_sample_peak {
                        y.clamp(-lim, lim)
                    } else {
                        y
                    }
                } else {
                    0.0
                };
                let _ = ch.audio_post_excursion.step_normalized_kinematics(y_safe);
                audio[c][offset + i] = y_safe;
                ch.out_scratch.push(y_safe);
            }
        }

        // 3. Advance thermal models & 4-timescale power rail using actual post-limiter output.
        let mut actual_total_w = 0.0_f64;
        for (c, ch) in self.channels.iter_mut().enumerate() {
            let p_post = ch
                .excursion
                .consume_post_block_power_w(&ch.out_scratch, ch.thermal.use_back_emf_power());
            actual_total_w += p_post;
            let mut sum_sq = 0.0_f64;
            for &s in &ch.out_scratch {
                let x = if s.is_finite() { s as f64 } else { 0.0 };
                sum_sq += x * x;
            }
            let cmd_v_rms = if ch.out_scratch.is_empty() {
                0.0
            } else {
                (sum_sq / (ch.out_scratch.len() as f64)).sqrt() * ch.thermal.volts_full_scale()
            };
            let vi = vi_sense
                .and_then(|slice| slice.get(c).copied().flatten())
                .map(|(v, i)| (&v[offset..offset + n_frames], &i[offset..offset + n_frames]));
            ch.thermal
                .update_block_with_power_and_vcmd(dt_s, p_post, Some(cmd_v_rms), vi);
            // Exp A1 + C7 fix: closed-loop SysID updates live R_dc(T) into TS biquads;
            // on V/I dropout or open-loop fallback, immediately reset back to conservative cold R_dc.
            let telem = ch.thermal.telemetry();
            if !telem.vi_fallback_active {
                if let Some(r_live) = telem.last_measured_r_ohms {
                    ch.excursion.update_closed_loop_rdc(r_live);
                    ch.la_post_excursion.update_closed_loop_rdc(r_live);
                    ch.audio_post_excursion.update_closed_loop_rdc(r_live);
                }
            } else {
                ch.excursion.reset_cold_rdc();
                ch.la_post_excursion.reset_cold_rdc();
                ch.audio_post_excursion.reset_cold_rdc();
            }
        }
        self.power_rail.update(actual_total_w, dt_s);
    }

    /// Advance thermal and power-rail cooldown during muted/idle periods by an explicit
    /// monotonic wall-clock `dt_s` (never faster than real time, even under IPC packet floods).
    pub fn cooldown_idle(&mut self, dt_s: f64) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let dt = dt_s.min(1.0);
        for ch in &mut self.channels {
            ch.thermal.update_block_with_power(dt, 0.0, None);
            ch.excursion.reset_cold_rdc();
            ch.la_post_excursion.reset_cold_rdc();
            ch.audio_post_excursion.reset_cold_rdc();
        }
        self.power_rail.update(0.0, dt);
    }

    #[allow(dead_code)]
    pub fn telemetry(&self) -> Vec<ChannelTelemetry> {
        self.channels
            .iter()
            .map(|ch| ChannelTelemetry {
                name: ch.name.clone(),
                thermal: ch.thermal.telemetry(),
                thermal_gain: ch.thermal_gain,
                power_gain: self.power_rail.gain,
                fast_gain: ch.fast_gain,
                vel_band_gain: ch.vel_gain,
                disp_band_gain: ch.disp_gain,
                peak_excursion_ratio: ch.last_peak_excursion_ratio,
                peak_velocity_ratio: ch.last_peak_velocity_ratio,
            })
            .collect()
    }

    pub fn snapshot(&self, now_unix_s: u64) -> ThermalSnapshot {
        self.snapshot_with_clean(now_unix_s, false)
    }

    pub fn snapshot_with_clean(&self, now_unix_s: u64, clean_shutdown: bool) -> ThermalSnapshot {
        let (boot_id, saved_boottime_s) = current_boot_id_and_boottime();
        ThermalSnapshot {
            version: 2,
            saved_unix_s: now_unix_s,
            boot_id,
            saved_boottime_s,
            clean_shutdown,
            drivers: self
                .channels
                .iter()
                .map(|ch| (ch.name.clone(), ch.thermal.state()))
                .collect(),
        }
    }

    #[allow(dead_code)]
    pub fn restore_snapshot(&mut self, snapshot: &ThermalSnapshot, now_unix_s: u64) {
        let (cur_boot_id, cur_boottime_s) = current_boot_id_and_boottime();
        // H10 / C12 fix: prefer Linux kernel boot_id + monotonic CLOCK_BOOTTIME so NTP
        // wall-clock jumps (even +5 min) can NEVER wipe hot coil/magnet thermal state!
        let elapsed_s = match (
            &snapshot.boot_id,
            snapshot.saved_boottime_s,
            &cur_boot_id,
            cur_boottime_s,
        ) {
            (Some(saved_id), Some(saved_bt), Some(cur_id), Some(cur_bt)) => {
                if saved_id != cur_id {
                    // System rebooted: wall clock across reboot is untrusted -> warm start!
                    self.assume_warm_start();
                    return;
                }
                if cur_bt >= saved_bt {
                    (cur_bt - saved_bt) as f64
                } else {
                    0.0
                }
            }
            (Some(saved_id), _, Some(cur_id), _) if saved_id != cur_id => {
                self.assume_warm_start();
                return;
            }
            _ => {
                // Non-Linux / unit-test wall-clock fallback (strictly bounded).
                if now_unix_s < snapshot.saved_unix_s {
                    0.0
                } else {
                    let delta = now_unix_s - snapshot.saved_unix_s;
                    if delta > 86_400 {
                        0.0
                    } else {
                        delta as f64
                    }
                }
            }
        };
        let map: HashMap<&str, DriverThermalState> = snapshot
            .drivers
            .iter()
            .map(|(k, v)| (k.as_str(), *v))
            .collect();
        for ch in &mut self.channels {
            if let Some(&saved) = map.get(ch.name.as_str()) {
                ch.thermal.restore_state(saved, elapsed_s);
                if !snapshot.clean_shutdown {
                    ch.thermal.floor_at_warm_start();
                }
            } else {
                ch.thermal.assume_warm_start();
            }
        }
    }

    /// Atomically persist thermal state with `fsync()` on both temp file and parent directory (C12).
    #[allow(dead_code)]
    pub fn save_state_file(&self, path: &Path) -> std::io::Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let snap = self.snapshot_with_clean(now, true);
        let json = serde_json::to_vec_pretty(&snap)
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

    /// Load thermal state file; if missing or corrupt, conservatively assume a warm reboot (C12).
    #[allow(dead_code)]
    pub fn load_state_file(&mut self, path: &Path) -> std::io::Result<bool> {
        if !path.exists() {
            self.assume_warm_start();
            return Ok(false);
        }
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                self.assume_warm_start();
                return Err(e);
            }
        };
        let snap: ThermalSnapshot = match serde_json::from_slice(&bytes) {
            Ok(s) => s,
            Err(e) => {
                self.assume_warm_start();
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, e));
            }
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.restore_snapshot(&snap, now);
        Ok(true)
    }
}

fn current_boot_id_and_boottime() -> (Option<String>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let boot_id = fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let bt = unsafe {
            if libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut ts) == 0 && ts.tv_sec >= 0 {
                Some(ts.tv_sec as u64)
            } else {
                None
            }
        };
        (boot_id, bt)
    }
    #[cfg(not(target_os = "linux"))]
    {
        (None, None)
    }
}
