// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact 10-stage speaker DSP pipeline mirroring macOS's exact signal flow:
//!
//! ```text
//! Stereo In (L, R) + mvsc ∈ [0, 1]
//!   ├── NFP           Non-finite (NaN/Inf) input sanitization
//!   ├── Stage 01: Norm           — Lookahead broadband L/R-linked loudness normalizer (2ch)
//!   ├── Stage 02: VirtBass       — Analytical LR dry crossover + 6:1 multirate odd-harmonic wet path (2ch)
//!   ├── Stage 03: Tone1          — Static HPF + dynamic peaking EQ (2ch)
//!   ├── Stage 04: XTC            — Symmetric 2x2 640-pt overlap-save crosstalk cancellation FIR (2ch)
//!   ├── Stage 05: Tone2(mvsc)    — Volume-morphed loudness contour + dynamic EQ (2ch)
//!   ├── Stage 06: VolumeTaper    — Exact piecewise-linear dB volume curve(mvsc) + 20 Hz 3-tier smoother (2ch)
//!   ├── Stage 07: Comp           — Hierarchical 4-band LR4 stereo-linked compressor + ovs + sat (2ch)
//!   ├── Stage 08: Tone3          — 2ch -> Nch crossover + per-driver EQ + phase flip (Nch)
//!   ├── Stage 09: ControlFreak   — Per-band lookahead limiter + 4x TP + DeEsser + 2x OS + odd cubic shaper (Nch)
//!   └── Stage 10: LSM            — 3-tier resonance compensator + deterministic SafetyEngine (Nch)
//!         ↓
//! Protected N-channel driver output (e.g. LW, RW, LT, RT)
//! ```

mod aux_stages;
mod cfrk;
mod comp;
mod lsm_res;
mod norm;
mod tone;
mod virtbass;
mod volt;
mod xtc;

use crate::config::{ConfigError, DeviceConfig, DspStageConfig};
use crate::safety::{ChannelTelemetry, SafetyEngine};
use crate::thermal::ThermalSnapshot;

use self::aux_stages::{
    StageBuzz, StageDelay, StageGain, StageLowFlow, StageMatrix, StageRoute, StageVarEq,
};
use self::cfrk::Stage09ControlFreak;
use self::comp::Stage07Comp;
use self::lsm_res::Stage10ResonanceComp;
use self::norm::Stage01Norm;
use self::tone::ToneBank;
use self::virtbass::Stage02VirtBass;
use self::volt::Stage06VolumeTaper;
use self::xtc::Stage04Xtc;

const MAX_BLOCK_FRAMES: usize = 2048;

#[inline]
fn lin_to_db(lin: f64) -> f64 {
    20.0 * lin.max(1e-12).log10()
}

#[derive(Debug)]
enum GenericStage {
    Route(StageRoute),
    Norm(Stage01Norm),
    VirtBass(Stage02VirtBass),
    ToneBank(ToneBank),
    Xtc(Stage04Xtc),
    VarEq(StageVarEq),
    VolumeTaper(Stage06VolumeTaper),
    MbComp(Stage07Comp),
    ControlFreak(Stage09ControlFreak),
    Matrix(StageMatrix),
    Delay(StageDelay),
    Gain(StageGain),
    Buzz(StageBuzz),
    LowFlow(StageLowFlow),
    LsmResonators(Vec<Stage10ResonanceComp>),
}

/// Complete N-channel clean-room speaker DSP + safety pipeline.
#[derive(Debug)]
pub struct SpeakerPipeline {
    input_channels: usize,
    output_channels: usize,
    protection_enabled: bool,
    buf_a: Vec<Vec<f32>>,
    buf_b: Vec<Vec<f32>>,
    stages: Vec<GenericStage>,
    stage10_safety: SafetyEngine,
}

impl SpeakerPipeline {
    pub fn new(cfg: &DeviceConfig) -> Result<Self, ConfigError> {
        let sr = cfg.sample_rate_hz as f64;
        let in_ch = cfg.input_channels;
        let out_ch = cfg.output_channels;

        let mut stages = Vec::with_capacity(cfg.dsp.stages.len());
        let mut cur_ch = in_ch;
        let mut max_ch = in_ch.max(out_ch);

        for st in &cfg.dsp.stages {
            let gs = match st {
                DspStageConfig::Route(c) => {
                    cur_ch = c.outputs.len();
                    max_ch = max_ch.max(cur_ch);
                    GenericStage::Route(StageRoute::new(c))
                }
                DspStageConfig::Norm(c) => GenericStage::Norm(Stage01Norm::new(c, cur_ch, sr)),
                DspStageConfig::VirtBass(c) => {
                    GenericStage::VirtBass(Stage02VirtBass::new(c, cur_ch, sr))
                }
                DspStageConfig::ToneBank(c) => {
                    GenericStage::ToneBank(ToneBank::new(c, cur_ch, sr))
                }
                DspStageConfig::Xtc(c) => GenericStage::Xtc(Stage04Xtc::new(c, sr)),
                DspStageConfig::VarEq(c) => GenericStage::VarEq(StageVarEq::new(c, cur_ch, sr)),
                DspStageConfig::VolumeTaper(c) => {
                    GenericStage::VolumeTaper(Stage06VolumeTaper::new(c, cur_ch, sr))
                }
                DspStageConfig::MbComp(c) => GenericStage::MbComp(Stage07Comp::new(c, cur_ch, sr)),
                DspStageConfig::ControlFreak(c) => {
                    GenericStage::ControlFreak(Stage09ControlFreak::new(c, cur_ch, sr))
                }
                DspStageConfig::Matrix(c) => {
                    cur_ch = c.matrix.len();
                    max_ch = max_ch.max(cur_ch);
                    GenericStage::Matrix(StageMatrix::new(c))
                }
                DspStageConfig::Delay(c) => GenericStage::Delay(StageDelay::new(c, cur_ch)),
                DspStageConfig::Gain(c) => GenericStage::Gain(StageGain::new(c)),
                DspStageConfig::Buzz(c) => GenericStage::Buzz(StageBuzz::new(c, cur_ch)),
                DspStageConfig::LowFlow(c) => GenericStage::LowFlow(StageLowFlow::new(c, cur_ch)),
                DspStageConfig::LsmResonators { configs } => GenericStage::LsmResonators(
                    configs
                        .iter()
                        .map(|rc| Stage10ResonanceComp::new(rc, cur_ch))
                        .collect(),
                ),
            };
            stages.push(gs);
        }

        Ok(Self {
            input_channels: in_ch,
            output_channels: out_ch,
            protection_enabled: true,
            buf_a: (0..max_ch.max(2))
                .map(|_| vec![0.0; MAX_BLOCK_FRAMES])
                .collect(),
            buf_b: (0..max_ch.max(2))
                .map(|_| vec![0.0; MAX_BLOCK_FRAMES])
                .collect(),
            stages,
            stage10_safety: SafetyEngine::new(&cfg.safety, cfg.sample_rate_hz)?,
        })
    }

    /// Enable or disable Stage 10b thermal/excursion protection (ONLY for offline `--render` DSP parity).
    pub fn set_protection_enabled(&mut self, enabled: bool) {
        self.protection_enabled = enabled;
    }

    /// Process one block of stereo input (`in_l`, `in_r`) through all stages into
    /// `out_drivers` (`out_channels` planar slices of length `in_l.len()`).
    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        vi_sense: Option<&[Option<(&[f32], &[f32])>]>,
    ) {
        self.process_block_with_taps(in_l, in_r, out_drivers, mvsc, vi_sense, None);
    }

    /// Same as `process_block`, optionally emitting per-stage audio buffers to `tap`
    /// (`tap(stage_name, planar_slices)`) for stage-by-stage parity verification against macOS.
    pub fn process_block_with_taps(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        vi_sense: Option<&[Option<(&[f32], &[f32])>]>,
        mut tap: Option<&mut dyn FnMut(&'static str, &[&[f32]])>,
    ) {
        let n = in_l.len();
        assert_eq!(in_r.len(), n);
        assert_eq!(out_drivers.len(), self.output_channels);
        if n == 0 {
            return;
        }
        // Sanitize mvsc before any stage uses it (f64::NAN.clamp returns NaN).
        let mvsc = if mvsc.is_finite() {
            mvsc.clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Chunk large blocks into <= 2048-frame sub-blocks so steady-state RT never heap-allocates.
        const MAX_CHUNK: usize = MAX_BLOCK_FRAMES;
        if n > MAX_CHUNK {
            let mut off = 0;
            while off < n {
                let len = (n - off).min(MAX_CHUNK);
                let mut sub_out: Vec<&mut [f32]> = out_drivers
                    .iter_mut()
                    .map(|ch| &mut ch[off..off + len])
                    .collect();
                let sub_vi_storage: Option<Vec<Option<(&[f32], &[f32])>>> = vi_sense.map(|sl| {
                    sl.iter()
                        .map(|opt| opt.map(|(v, i)| (&v[off..off + len], &i[off..off + len])))
                        .collect()
                });
                let sub_tap: Option<&mut dyn FnMut(&'static str, &[&[f32]])> =
                    match tap.as_deref_mut() {
                        Some(cb) => Some(cb),
                        None => None,
                    };
                self.process_chunk_with_taps(
                    &in_l[off..off + len],
                    &in_r[off..off + len],
                    &mut sub_out,
                    mvsc,
                    sub_vi_storage.as_deref(),
                    sub_tap,
                );
                off += len;
            }
            return;
        }
        self.process_chunk_with_taps(in_l, in_r, out_drivers, mvsc, vi_sense, tap);
    }

    fn process_chunk_with_taps(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_drivers: &mut [&mut [f32]],
        mvsc: f64,
        vi_sense: Option<&[Option<(&[f32], &[f32])>]>,
        mut tap: Option<&mut dyn FnMut(&'static str, &[&[f32]])>,
    ) {
        let n = in_l.len();
        for b in &mut self.buf_a {
            if b.len() < n {
                b.resize(n, 0.0);
            }
        }
        for b in &mut self.buf_b {
            if b.len() < n {
                b.resize(n, 0.0);
            }
        }

        // NFP: Non-Finite Protection (sanitize NaN/Inf at pipeline entry)
        {
            let (first, rest) = self.buf_a.split_at_mut(1);
            let l = &mut first[0][..n];
            for i in 0..n {
                l[i] = if in_l[i].is_finite() { in_l[i] } else { 0.0 };
            }
            if !rest.is_empty() {
                let r = &mut rest[0][..n];
                for i in 0..n {
                    r[i] = if in_r[i].is_finite() { in_r[i] } else { 0.0 };
                }
            }
            for extra in rest.iter_mut().skip(1) {
                extra[..n].fill(0.0);
            }
        }

        let mut active_is_a = true;
        let mut cur_ch = self.input_channels;
        let mut taper_db: Option<f64> = None;
        let mut tone_idx = 0usize;
        let num_stages = self.stages.len();

        for idx in 0..num_stages {
            let next_is_cfrk = idx + 1 < num_stages
                && matches!(self.stages[idx + 1], GenericStage::ControlFreak(_));
            match &mut self.stages[idx] {
                GenericStage::Route(r) => {
                    let (src_v, dst_v) = if active_is_a {
                        (&self.buf_a, &mut self.buf_b)
                    } else {
                        (&self.buf_b, &mut self.buf_a)
                    };
                    let mut src_refs: [&[f32]; 32] = [&[][..]; 32];
                    for (d, s) in src_refs[..cur_ch].iter_mut().zip(src_v[..cur_ch].iter()) {
                        *d = &s[..n];
                    }
                    let next_ch = r.outputs.len();
                    let mut dst_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                    for (d, s) in dst_refs[..next_ch]
                        .iter_mut()
                        .zip(dst_v[..next_ch].iter_mut())
                    {
                        *d = &mut s[..n];
                    }
                    cur_ch = r.process(&src_refs[..cur_ch], &mut dst_refs[..next_ch]);
                    active_is_a = !active_is_a;
                }
                GenericStage::Matrix(m) => {
                    let (src_v, dst_v) = if active_is_a {
                        (&self.buf_a, &mut self.buf_b)
                    } else {
                        (&self.buf_b, &mut self.buf_a)
                    };
                    let mut src_refs: [&[f32]; 32] = [&[][..]; 32];
                    for (d, s) in src_refs[..cur_ch].iter_mut().zip(src_v[..cur_ch].iter()) {
                        *d = &s[..n];
                    }
                    let next_ch = m.matrix.len();
                    let mut dst_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                    for (d, s) in dst_refs[..next_ch]
                        .iter_mut()
                        .zip(dst_v[..next_ch].iter_mut())
                    {
                        *d = &mut s[..n];
                    }
                    cur_ch = m.process(&src_refs[..cur_ch], &mut dst_refs[..next_ch]);
                    active_is_a = !active_is_a;
                }
                in_place => {
                    let cur_v = if active_is_a {
                        &mut self.buf_a
                    } else {
                        &mut self.buf_b
                    };
                    let mut ch_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                    for (d, s) in ch_refs[..cur_ch]
                        .iter_mut()
                        .zip(cur_v[..cur_ch].iter_mut())
                    {
                        *d = &mut s[..n];
                    }
                    let sl = &mut ch_refs[..cur_ch];
                    let tap_label: Option<&'static str> = match in_place {
                        GenericStage::Norm(s) => {
                            s.process(sl);
                            Some("01_Norm")
                        }
                        GenericStage::VirtBass(s) => {
                            s.process(sl);
                            Some("02_VirtBass")
                        }
                        GenericStage::ToneBank(s) => {
                            s.process(sl, mvsc, taper_db);
                            tone_idx += 1;
                            match tone_idx {
                                1 => Some("03_Tone1"),
                                2 => Some("05_Tone2"),
                                3 => Some("08_Tone3"),
                                _ => None,
                            }
                        }
                        GenericStage::Xtc(s) => {
                            s.process_planar(sl);
                            Some("04_XTC")
                        }
                        GenericStage::VarEq(s) => {
                            s.process(sl, mvsc);
                            None
                        }
                        GenericStage::VolumeTaper(s) => {
                            taper_db = Some(s.process(sl, mvsc));
                            Some("06_AUVolumeTaper")
                        }
                        GenericStage::MbComp(s) => {
                            s.process(sl, taper_db);
                            Some("07_Comp")
                        }
                        GenericStage::ControlFreak(s) => {
                            s.process(sl);
                            if next_is_cfrk {
                                None
                            } else {
                                Some("09_ControlFreak")
                            }
                        }
                        GenericStage::Delay(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::Gain(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::Buzz(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::LowFlow(s) => {
                            s.process(sl);
                            None
                        }
                        GenericStage::LsmResonators(list) => {
                            let apply_delay = !self.protection_enabled;
                            for res in list.iter_mut() {
                                res.process(sl, apply_delay);
                            }
                            None
                        }
                        GenericStage::Route(_) | GenericStage::Matrix(_) => unreachable!(),
                    };
                    if let (Some(label), Some(cb)) = (tap_label, tap.as_deref_mut()) {
                        let mut ro_refs: [&[f32]; 32] = [&[][..]; 32];
                        for (d, s) in ro_refs[..cur_ch].iter_mut().zip(sl.iter()) {
                            *d = &s[..];
                        }
                        cb(label, &ro_refs[..cur_ch]);
                    }
                }
            }
        }

        let final_v = if active_is_a {
            &self.buf_a
        } else {
            &self.buf_b
        };
        for (c, dst) in out_drivers.iter_mut().enumerate() {
            dst.copy_from_slice(&final_v[c][..n]);
        }

        // Stage 10b: deterministic thermal + Thiele-Small excursion safety engine
        if self.protection_enabled {
            self.stage10_safety.process_planar(out_drivers, vi_sense);
        }
        if let Some(cb) = tap.as_deref_mut() {
            let refs: Vec<&[f32]> = out_drivers.iter().map(|v| &v[..]).collect();
            cb("10_LSM", &refs);
        }
    }

    #[allow(dead_code)]
    pub fn safety(&self) -> &SafetyEngine {
        &self.stage10_safety
    }

    #[allow(dead_code)]
    pub fn safety_mut(&mut self) -> &mut SafetyEngine {
        &mut self.stage10_safety
    }

    #[allow(dead_code)]
    pub fn telemetry(&self) -> Vec<ChannelTelemetry> {
        self.stage10_safety.telemetry()
    }

    #[allow(dead_code)]
    pub fn snapshot(&self, now_unix_s: u64) -> ThermalSnapshot {
        self.stage10_safety.snapshot(now_unix_s)
    }
}

#[allow(dead_code)]
pub fn gain_to_db(lin: f64) -> f64 {
    lin_to_db(lin)
}
