// SPDX-License-Identifier: GPL-2.0-or-later
//! Auxiliary `.dspg` stages used by fleet MacBook/iMac/Studio configs:
//! `VarEq`, `Route`, `Matrix`, `Delay`, `Gain`, `Buzz`, `LowFlow`.

use std::f64::consts::PI;

use crate::config::{
    BuzzConfig, DelayConfig, GainConfig, LowFlowConfig, MatrixConfig, RouteConfig, RouteTap,
    VarEqBandConfig, VarEqBankConfig, VarEqConfig, VarEqFilterType,
};

#[inline]
fn db_to_lin(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[derive(Debug, Clone, Copy)]
struct AuxBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl AuxBiquad {
    fn from_coeffs(b: [f64; 3], a: [f64; 3]) -> Self {
        let a0 = if a[0].abs() > 1e-15 { a[0] } else { 1.0 };
        Self {
            b0: b[0] / a0,
            b1: b[1] / a0,
            b2: b[2] / a0,
            a1: a[1] / a0,
            a2: a[2] / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn set_coeffs(&mut self, b: [f64; 3], a: [f64; 3]) {
        let a0 = if a[0].abs() > 1e-15 { a[0] } else { 1.0 };
        self.b0 = b[0] / a0;
        self.b1 = b[1] / a0;
        self.b2 = b[2] / a0;
        self.a1 = a[1] / a0;
        self.a2 = a[2] / a0;
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let xin = if x.is_finite() { x } else { 0.0 };
        let y = self.b0 * xin + self.z1;
        let z1 = self.b1 * xin - self.a1 * y + self.z2;
        let z2 = self.b2 * xin - self.a2 * y;
        self.z1 = if z1.abs() < 1e-24 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-24 { 0.0 } else { z2 };
        if y.abs() < 1e-24 { 0.0 } else { y }
    }
}

#[derive(Debug, Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    pub fn new(delay: usize) -> Self {
        Self {
            buf: vec![0.0; delay],
            pos: 0,
        }
    }

    #[inline]
    pub fn step(&mut self, x: f32) -> f32 {
        if self.buf.is_empty() {
            return x;
        }
        let y = self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos = (self.pos + 1) % self.buf.len();
        y
    }
}

#[inline]
fn aunband_q(bw_oct: f64) -> f64 {
    1.0 / (2.0 * (0.5 * std::f64::consts::LN_2 * bw_oct.max(0.05)).sinh())
}

fn rbj_peaking_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.05));
    let c = w0.cos();
    (
        [1.0 + alpha * a_lin, -2.0 * c, 1.0 - alpha * a_lin],
        [1.0 + alpha / a_lin, -2.0 * c, 1.0 - alpha / a_lin],
    )
}

fn rbj_lowshelf_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
    (
        [
            a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * c + two_sqrt_a_alpha),
            2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * c),
            a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * c - two_sqrt_a_alpha),
        ],
        [
            (a_lin + 1.0) + (a_lin - 1.0) * c + two_sqrt_a_alpha,
            -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * c),
            (a_lin + 1.0) + (a_lin - 1.0) * c - two_sqrt_a_alpha,
        ],
    )
}

fn rbj_highshelf_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
    (
        [
            a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * c + two_sqrt_a_alpha),
            -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * c),
            a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * c - two_sqrt_a_alpha),
        ],
        [
            (a_lin + 1.0) - (a_lin - 1.0) * c + two_sqrt_a_alpha,
            2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * c),
            (a_lin + 1.0) - (a_lin - 1.0) * c - two_sqrt_a_alpha,
        ],
    )
}

fn resonant_hp2_coeffs(f0: f64, q: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let w0 = 2.0 * PI * f / sr;
    let c = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    (
        [(1.0 + c) * 0.5, -(1.0 + c), (1.0 + c) * 0.5],
        [1.0 + alpha, -2.0 * c, 1.0 - alpha],
    )
}

fn resonant_lp2_coeffs(f0: f64, q: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let w0 = 2.0 * PI * f / sr;
    let c = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    (
        [(1.0 - c) * 0.5, 1.0 - c, (1.0 - c) * 0.5],
        [1.0 + alpha, -2.0 * c, 1.0 - alpha],
    )
}

fn rbj_bandpass_coeffs(f0: f64, q: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    ([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * c, 1.0 - alpha])
}

fn rbj_bandstop_coeffs(f0: f64, q: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    ([1.0, -2.0 * c, 1.0], [1.0 + alpha, -2.0 * c, 1.0 - alpha])
}

fn butter2_coeffs(fc: f64, highpass: bool, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = fc.clamp(5.0, 0.495 * sr);
    let k = (PI * f / sr).tan();
    let k2 = k * k;
    let alpha_p = std::f64::consts::SQRT_2;
    let norm = 1.0 / (1.0 + alpha_p * k + k2);
    let b = if highpass {
        [norm, -2.0 * norm, norm]
    } else {
        [k2 * norm, 2.0 * k2 * norm, k2 * norm]
    };
    let a = [1.0, 2.0 * (k2 - 1.0) * norm, (1.0 - alpha_p * k + k2) * norm];
    (b, a)
}

#[derive(Debug)]
pub struct StageVarEq {
    pre_gain: f64,
    knots: Vec<f64>,
    banks: Vec<VarEqBankConfig>,
    sr: f64,
    global_gain: f64,
    active_count: usize,
    slots: Vec<Vec<(bool, AuxBiquad)>>,
    last_mvsc: Option<f64>,
}

impl StageVarEq {
    pub fn new(cfg: &VarEqConfig, n_ch: usize, sr: f64) -> Self {
        let mut knots = cfg.breakpoints.clone();
        if knots.len() + 1 == cfg.banks.len() {
            knots.push(1.0);
        }
        while knots.len() < cfg.banks.len() {
            knots.push(1.0);
        }
        knots.truncate(cfg.banks.len());

        let id_bq = AuxBiquad::from_coeffs([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let mut st = Self {
            pre_gain: db_to_lin(cfg.pre_gain_db),
            knots,
            banks: cfg.banks.clone(),
            sr,
            global_gain: 1.0,
            active_count: 0,
            slots: vec![vec![(false, id_bq); 16]; n_ch.max(1)],
            last_mvsc: None,
        };
        st.update_for_mvsc(1.0);
        st
    }

    fn is_gain_filter(ft: VarEqFilterType) -> bool {
        matches!(
            ft,
            VarEqFilterType::Parametric
                | VarEqFilterType::LowShelf
                | VarEqFilterType::HighShelf
                | VarEqFilterType::ResonantLowShelf
                | VarEqFilterType::ResonantHighShelf
        )
    }

    fn coeffs_for_band(b: &VarEqBandConfig, sr: f64) -> ([f64; 3], [f64; 3]) {
        let fc = b.freq_hz.clamp(10.0, 0.49 * sr);
        let q_bw = aunband_q(b.bandwidth_oct);
        match b.filter_type {
            VarEqFilterType::Parametric => rbj_peaking_coeffs(fc, q_bw, b.gain_db, sr),
            VarEqFilterType::LowPass => butter2_coeffs(fc, false, sr),
            VarEqFilterType::HighPass => butter2_coeffs(fc, true, sr),
            VarEqFilterType::ResonantLowPass => resonant_lp2_coeffs(fc, q_bw, sr),
            VarEqFilterType::ResonantHighPass => resonant_hp2_coeffs(fc, q_bw, sr),
            VarEqFilterType::BandPass => rbj_bandpass_coeffs(fc, q_bw, sr),
            VarEqFilterType::BandStop => rbj_bandstop_coeffs(fc, q_bw, sr),
            VarEqFilterType::LowShelf => {
                rbj_lowshelf_coeffs(fc, std::f64::consts::FRAC_1_SQRT_2, b.gain_db, sr)
            }
            VarEqFilterType::HighShelf => {
                rbj_highshelf_coeffs(fc, std::f64::consts::FRAC_1_SQRT_2, b.gain_db, sr)
            }
            VarEqFilterType::ResonantLowShelf => rbj_lowshelf_coeffs(fc, q_bw, b.gain_db, sr),
            VarEqFilterType::ResonantHighShelf => rbj_highshelf_coeffs(fc, q_bw, b.gain_db, sr),
        }
    }

    fn update_for_mvsc(&mut self, mvsc: f64) {
        if self.banks.is_empty() {
            return;
        }
        let v = mvsc.clamp(0.0, 1.0);
        if let Some(prev) = self.last_mvsc {
            if (v - prev).abs() < 1e-4 {
                return;
            }
        }
        self.last_mvsc = Some(v);

        let mut coeffs: [([f64; 3], [f64; 3]); 16] = [([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]); 16];
        let mut count = 0usize;
        let gg_db: f64;

        let mut push_band = |band: &VarEqBandConfig, cnt: &mut usize| {
            if *cnt >= 16 {
                return;
            }
            if Self::is_gain_filter(band.filter_type) && band.gain_db.abs() <= 1e-6 {
                return;
            }
            coeffs[*cnt] = Self::coeffs_for_band(band, self.sr);
            *cnt += 1;
        };

        if self.banks.len() == 1 || v <= self.knots[0] {
            gg_db = self.banks[0].global_gain_db;
            for b in &self.banks[0].bands {
                push_band(b, &mut count);
            }
        } else if v >= *self.knots.last().unwrap() {
            let last = self.banks.last().unwrap();
            gg_db = last.global_gain_db;
            for b in &last.bands {
                push_band(b, &mut count);
            }
        } else {
            let mut idx = 0usize;
            for i in 0..(self.banks.len() - 1) {
                if v <= self.knots[i + 1] {
                    idx = i;
                    break;
                }
            }
            let span = (self.knots[idx + 1] - self.knots[idx]).max(1e-9);
            let t = ((v - self.knots[idx]) / span).clamp(0.0, 1.0);
            let b0 = &self.banks[idx];
            let b1 = &self.banks[idx + 1];
            gg_db = (1.0 - t) * b0.global_gain_db + t * b1.global_gain_db;

            let max_b = b0.bands.len().max(b1.bands.len());
            for bi in 0..max_b {
                match (b0.bands.get(bi), b1.bands.get(bi)) {
                    (Some(x0), Some(x1)) if x0.filter_type == x1.filter_type => {
                        let f0 = x0.freq_hz.max(1.0);
                        let f1 = x1.freq_hz.max(1.0);
                        let interp = VarEqBandConfig {
                            filter_type: x0.filter_type,
                            freq_hz: f0 * (f1 / f0).powf(t),
                            gain_db: (1.0 - t) * x0.gain_db + t * x1.gain_db,
                            bandwidth_oct: (1.0 - t) * x0.bandwidth_oct + t * x1.bandwidth_oct,
                        };
                        push_band(&interp, &mut count);
                    }
                    (Some(x0), Some(x1)) => {
                        if Self::is_gain_filter(x0.filter_type) {
                            let mut s0 = x0.clone();
                            s0.gain_db *= 1.0 - t;
                            push_band(&s0, &mut count);
                        } else if (1.0 - t) >= 0.5 {
                            push_band(x0, &mut count);
                        }
                        if Self::is_gain_filter(x1.filter_type) {
                            let mut s1 = x1.clone();
                            s1.gain_db *= t;
                            push_band(&s1, &mut count);
                        } else if t >= 0.5 {
                            push_band(x1, &mut count);
                        }
                    }
                    (Some(x0), None) => {
                        if Self::is_gain_filter(x0.filter_type) {
                            let mut s0 = x0.clone();
                            s0.gain_db *= 1.0 - t;
                            push_band(&s0, &mut count);
                        } else if (1.0 - t) >= 0.5 {
                            push_band(x0, &mut count);
                        }
                    }
                    (None, Some(x1)) => {
                        if Self::is_gain_filter(x1.filter_type) {
                            let mut s1 = x1.clone();
                            s1.gain_db *= t;
                            push_band(&s1, &mut count);
                        } else if t >= 0.5 {
                            push_band(x1, &mut count);
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        self.global_gain = db_to_lin(gg_db);
        self.active_count = count;
        for ch_slots in &mut self.slots {
            for s in 0..16 {
                let (was_on, bq) = &mut ch_slots[s];
                if s < count {
                    if !*was_on {
                        bq.z1 = 0.0;
                        bq.z2 = 0.0;
                        *was_on = true;
                    }
                    bq.set_coeffs(coeffs[s].0, coeffs[s].1);
                } else {
                    *was_on = false;
                }
            }
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]], mvsc: f64) {
        self.update_for_mvsc(mvsc);
        let gain = (self.pre_gain * self.global_gain) as f32;
        for (c, ch) in channels.iter_mut().enumerate() {
            if (gain - 1.0).abs() > 1e-6 {
                for s in ch.iter_mut() {
                    *s *= gain;
                }
            }
            if c < self.slots.len() {
                for (on, bq) in self.slots[c][..self.active_count].iter_mut() {
                    if *on {
                        for s in ch.iter_mut() {
                            *s = bq.step(*s as f64) as f32;
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct StageRoute {
    pub outputs: Vec<Vec<RouteTap>>,
}

impl StageRoute {
    pub fn new(cfg: &RouteConfig) -> Self {
        Self {
            outputs: cfg.outputs.clone(),
        }
    }

    pub fn process(&self, src: &[&[f32]], dst: &mut [&mut [f32]]) -> usize {
        let out_ch = self.outputs.len().min(dst.len());
        if out_ch == 0 {
            return 0;
        }
        let n = dst[0].len();
        for (oc, taps) in self.outputs[..out_ch].iter().enumerate() {
            dst[oc][..n].fill(0.0);
            for tap in taps {
                if tap.src < src.len() {
                    let g = tap.gain as f32;
                    let sch = src[tap.src];
                    if g == 1.0 && taps.len() == 1 {
                        dst[oc][..n].copy_from_slice(&sch[..n]);
                    } else {
                        for i in 0..n {
                            dst[oc][i] += sch[i] * g;
                        }
                    }
                }
            }
        }
        out_ch
    }
}

#[derive(Debug)]
pub struct StageMatrix {
    pub matrix: Vec<Vec<f64>>,
}

impl StageMatrix {
    pub fn new(cfg: &MatrixConfig) -> Self {
        Self {
            matrix: cfg.matrix.clone(),
        }
    }

    pub fn process(&self, src: &[&[f32]], dst: &mut [&mut [f32]]) -> usize {
        let out_ch = self.matrix.len().min(dst.len());
        if out_ch == 0 {
            return 0;
        }
        let n = dst[0].len();
        for (r, row) in self.matrix[..out_ch].iter().enumerate() {
            for i in 0..n {
                let mut acc = 0.0_f64;
                for (c, &w) in row.iter().enumerate() {
                    if c < src.len() {
                        acc += (src[c][i] as f64) * w;
                    }
                }
                dst[r][i] = acc as f32;
            }
        }
        out_ch
    }
}

#[derive(Debug)]
pub struct StageDelay {
    channel_mask: u32,
    delays: Vec<DelayLine>,
}

impl StageDelay {
    pub fn new(cfg: &DelayConfig, n_ch: usize) -> Self {
        let mask = cfg.channel_mask.unwrap_or(u32::MAX);
        let active_cnt = (0..n_ch).filter(|c| (mask & (1 << c)) != 0).count();
        let per_bit = active_cnt > 0 && cfg.delays_samples.len() == active_cnt;
        let mut ord = 0usize;
        let delays = (0..n_ch)
            .map(|c| {
                if (mask & (1 << c)) == 0 {
                    DelayLine::new(0)
                } else {
                    let d = if per_bit {
                        let v = cfg.delays_samples[ord];
                        ord += 1;
                        v
                    } else {
                        cfg.delays_samples.get(c).copied().unwrap_or(0)
                    };
                    DelayLine::new(d)
                }
            })
            .collect();
        Self {
            channel_mask: mask,
            delays,
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        for (c, ch) in channels.iter_mut().enumerate() {
            if (self.channel_mask & (1 << c)) != 0 && c < self.delays.len() {
                let dl = &mut self.delays[c];
                for s in ch.iter_mut() {
                    *s = dl.step(*s);
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct StageGain {
    channel_mask: u32,
    gain_lin: f32,
}

impl StageGain {
    pub fn new(cfg: &GainConfig) -> Self {
        Self {
            channel_mask: cfg.channel_mask,
            gain_lin: db_to_lin(cfg.gain_db) as f32,
        }
    }

    pub fn process(&self, channels: &mut [&mut [f32]]) {
        if (self.gain_lin - 1.0).abs() <= 1e-6 {
            return;
        }
        for (c, ch) in channels.iter_mut().enumerate() {
            if (self.channel_mask & (1 << c)) != 0 {
                for s in ch.iter_mut() {
                    *s *= self.gain_lin;
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct StageBuzz {
    channel_mask: u32,
    delays: Vec<DelayLine>,
}

impl StageBuzz {
    pub fn new(cfg: &BuzzConfig, n_ch: usize) -> Self {
        Self {
            channel_mask: cfg.channel_mask,
            delays: (0..n_ch)
                .map(|_| DelayLine::new(cfg.delay_samples))
                .collect(),
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        for (c, ch) in channels.iter_mut().enumerate() {
            if (self.channel_mask & (1 << c)) != 0 && c < self.delays.len() {
                let dl = &mut self.delays[c];
                for s in ch.iter_mut() {
                    *s = dl.step(*s);
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct StageLowFlow {
    channel_mask: u32,
    delays: Vec<DelayLine>,
}

impl StageLowFlow {
    pub fn new(cfg: &LowFlowConfig, n_ch: usize) -> Self {
        Self {
            channel_mask: cfg.channel_mask,
            delays: (0..n_ch)
                .map(|_| DelayLine::new(cfg.delay_samples))
                .collect(),
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        for (c, ch) in channels.iter_mut().enumerate() {
            if (self.channel_mask & (1 << c)) != 0 && c < self.delays.len() {
                let dl = &mut self.delays[c];
                for s in ch.iter_mut() {
                    *s = dl.step(*s);
                }
            }
        }
    }
}
