// SPDX-License-Identifier: GPL-2.0-or-later
//! Explicit 10-stage clean-room speaker DSP pipeline mirroring macOS's exact signal flow:
//!
//! ```text
//! Stereo In (L, R) + mvsc ∈ [0, 1]
//!   ├── NFP           Non-finite (NaN/Inf) input sanitization
//!   ├── Stage 01: Norm           — Lookahead broadband L/R-linked loudness normalizer (2ch)
//!   ├── Stage 02: VirtBass       — Analytical LR dry crossover + mono odd-harmonic wet path (2ch)
//!   ├── Stage 03: Tone1          — Static HPF + dynamic peaking EQ (2ch)
//!   ├── Stage 04: XTC            — Symmetric 2x2 crosstalk cancellation FIR (2ch)
//!   ├── Stage 05: Tone2(mvsc)    — Volume-morphed loudness contour + dynamic EQ (2ch)
//!   ├── Stage 06: VolumeTaper    — Exact piecewise-linear dB volume curve(mvsc) (2ch)
//!   ├── Stage 07: Comp           — Hierarchical 4-band LR4 stereo-linked compressor (2ch)
//!   ├── Stage 08: Tone3          — 2ch -> Nch crossover + per-driver EQ + phase flip (Nch)
//!   ├── Stage 09: ControlFreak   — Per-band lookahead limiter + OS FIR + odd cubic shaper (Nch)
//!   └── Stage 10: LSM            — Resonance biquad + deterministic SafetyEngine (Nch)
//!         ↓
//! Protected N-channel driver output (e.g. LW, RW, LT, RT)
//! ```

use std::f64::consts::PI;

use crate::config::{
    BuzzConfig, ConfigError, ControlFreakConfig, DelayConfig, DeviceConfig, DspStageConfig,
    GainConfig, LowFlowConfig, MatrixConfig, MultibandCompConfig, NormConfig,
    ResonanceBiquadConfig, RouteConfig, RouteTap, ToneBankConfig, ToneFilterType, ToneSlotConfig,
    VarEqBandConfig, VarEqConfig, VarEqFilterType, VirtBassConfig, VolumeTaperConfig, XtcConfig,
};
use crate::safety::{ChannelTelemetry, SafetyEngine};
use crate::thermal::ThermalSnapshot;

const MAX_BLOCK_FRAMES: usize = 2048;

#[inline]
fn db_to_lin(db: f64) -> f64 {
    10.0_f64.powf(db / 20.0)
}

#[inline]
fn lin_to_db(lin: f64) -> f64 {
    20.0 * lin.max(1e-12).log10()
}

// ---------------------------------------------------------------------------
// Core zero-alloc DSP primitives (float64 internal state)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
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
        // Flush subnormals to zero to prevent x86/ARM denormal stalls and state poisoning (M1).
        self.z1 = if z1.abs() < 1e-24 { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-24 { 0.0 } else { z2 };
        if y.abs() < 1e-24 { 0.0 } else { y }
    }

    /// Evaluate complex frequency response H(e^{jw}) = (re, im) at frequency `fq`.
    fn eval_freq(&self, fq: f64, sr: f64) -> (f64, f64) {
        let w = 2.0 * PI * fq / sr;
        let (s1, c1) = (-w).sin_cos();
        let (s2, c2) = (-2.0 * w).sin_cos();
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = self.b1 * s1 + self.b2 * s2;
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        let den = (dr * dr + di * di).max(1e-30);
        ((nr * dr + ni * di) / den, (ni * dr - nr * di) / den)
    }
}

fn sos_eval_freq(sos: &[Biquad], fq: f64, sr: f64) -> (f64, f64) {
    let mut re = 1.0_f64;
    let mut im = 0.0_f64;
    for b in sos {
        let (hr, hi) = b.eval_freq(fq, sr);
        let nr = re * hr - im * hi;
        let ni = re * hi + im * hr;
        re = nr;
        im = ni;
    }
    (re, im)
}

fn vicanek_peaking_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    if gain_db.abs() < 1e-6 {
        return ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    }
    let f = f0.clamp(5.0, 0.49 * sr);
    let g = 10.0_f64.powf(gain_db / 20.0);
    let g_sqrt = g.sqrt();
    let q_eff = q.max(0.05);
    let w0 = 2.0 * PI * f / sr;
    let d_a = 1.0 / (2.0 * q_eff * g_sqrt);
    let e = (-d_a * w0).exp();
    let a1 = if d_a <= 1.0 {
        -2.0 * e * ((1.0 - d_a * d_a).sqrt() * w0).cos()
    } else {
        -2.0 * e * ((d_a * d_a - 1.0).sqrt() * w0).cosh()
    };
    let a2 = (-2.0 * d_a * w0).exp();

    let s = (0.5 * w0).sin();
    let phi1 = s * s;
    let phi0 = 1.0 - phi1;
    let phi2 = 4.0 * phi0 * phi1;
    if phi2 < 1e-12 {
        return rbj_peaking_coeffs(f0, q, gain_db, sr);
    }

    let cap_a0 = (1.0 + a1 + a2).powi(2);
    let cap_a1 = (1.0 - a1 + a2).powi(2);
    let cap_a2 = -4.0 * a2;

    let r = PI / w0;
    let r_term = (1.0 - r * r).powi(2);
    let num_nyq = r_term + (r * g_sqrt / q_eff).powi(2);
    let den_nyq = r_term + (r / (q_eff * g_sqrt)).powi(2);

    let cap_b0 = cap_a0;
    let cap_b1 = cap_a1 * (num_nyq / den_nyq.max(1e-18));
    let r_w0 = (cap_a0 * phi0 + cap_a1 * phi1 + cap_a2 * phi2) * g * g;
    let cap_b2 = (r_w0 - cap_b0 * phi0 - cap_b1 * phi1) / phi2;

    let sqrt_b0 = cap_b0.max(0.0).sqrt();
    let sqrt_b1 = cap_b1.max(0.0).sqrt();
    let w = 0.5 * (sqrt_b0 + sqrt_b1);
    let disc = w * w + cap_b2;
    if disc < 0.0 || w <= 1e-12 {
        return rbj_peaking_coeffs(f0, q, gain_db, sr);
    }
    let b0 = 0.5 * (w + disc.sqrt());
    let b1 = 0.5 * (sqrt_b0 - sqrt_b1);
    let b2 = -cap_b2 / (4.0 * b0);
    ([b0, b1, b2], [1.0, a1, a2])
}

fn rbj_peaking_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.05));
    let c = w0.cos();
    let b = [1.0 + alpha * a_lin, -2.0 * c, 1.0 - alpha * a_lin];
    let a = [1.0 + alpha / a_lin, -2.0 * c, 1.0 - alpha / a_lin];
    (b, a)
}

fn rbj_lowshelf_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
    let b = [
        a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * c + two_sqrt_a_alpha),
        2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * c),
        a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * c - two_sqrt_a_alpha),
    ];
    let a = [
        (a_lin + 1.0) + (a_lin - 1.0) * c + two_sqrt_a_alpha,
        -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * c),
        (a_lin + 1.0) + (a_lin - 1.0) * c - two_sqrt_a_alpha,
    ];
    (b, a)
}

fn rbj_highshelf_coeffs(f0: f64, q: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / sr;
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    let c = w0.cos();
    let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
    let b = [
        a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * c + two_sqrt_a_alpha),
        -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * c),
        a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * c - two_sqrt_a_alpha),
    ];
    let a = [
        (a_lin + 1.0) - (a_lin - 1.0) * c + two_sqrt_a_alpha,
        2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * c),
        (a_lin + 1.0) - (a_lin - 1.0) * c - two_sqrt_a_alpha,
    ];
    (b, a)
}

fn first_order_highshelf_coeffs(fc: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = fc.clamp(5.0, 0.49 * sr);
    let g = db_to_lin(gain_db);
    let k = (PI * f / sr).tan();
    let sg = g.sqrt();
    ([g + sg * k, -g + sg * k, 0.0], [1.0 + sg * k, -1.0 + sg * k, 0.0])
}

fn first_order_lowshelf_coeffs(fc: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let f = fc.clamp(5.0, 0.49 * sr);
    let g = db_to_lin(gain_db);
    let k = (PI * f / sr).tan();
    let sg = g.sqrt();
    (
        [1.0 + g * k / sg, -1.0 + g * k / sg, 0.0],
        [1.0 + k / sg, -1.0 + k / sg, 0.0],
    )
}

/// Exact AUToneMeister `type = 17` 1st-order dynamic low-shelf:
/// `H(s) = (s + 2*w0) / (s + 2*w0 / G)` discretized via bilinear transform.
/// Matches macOS Slot 8 across `mvsc = 0.0, 0.5, 1.0` (`40 Hz .. 2 kHz`) to `~0.02 dB`.
fn dynamic_lowshelf_type17_coeffs(f0: f64, gain_db: f64, sr: f64) -> ([f64; 3], [f64; 3]) {
    let fz = (2.0 * f0).clamp(10.0, 0.49 * sr);
    let g = db_to_lin(gain_db);
    let kz = (PI * fz / sr).tan();
    let kp = kz / g.max(1e-6);
    ([1.0 + kz, kz - 1.0, 0.0], [1.0 + kp, kp - 1.0, 0.0])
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

#[inline]
fn aunband_q(bw_oct: f64) -> f64 {
    1.0 / (2.0 * (0.5 * std::f64::consts::LN_2 * bw_oct.max(0.05)).sinh())
}

fn butterworth_sections(fc: f64, order: usize, highpass: bool, sr: f64) -> Vec<Biquad> {
    let f = fc.clamp(5.0, 0.495 * sr);
    let k = (PI * f / sr).tan();
    let mut sos = Vec::new();
    let n = order.max(1);
    if n % 2 == 1 {
        let norm = 1.0 / (1.0 + k);
        let b = if highpass {
            [norm, -norm, 0.0]
        } else {
            [k * norm, k * norm, 0.0]
        };
        sos.push(Biquad::from_coeffs(b, [1.0, (k - 1.0) * norm, 0.0]));
    }
    for j in 0..(n / 2) {
        let alpha_p = 2.0 * ((2 * j + 1) as f64 * PI / (2.0 * n as f64)).sin();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + alpha_p * k + k2);
        let b = if highpass {
            [norm, -2.0 * norm, norm]
        } else {
            [k2 * norm, 2.0 * k2 * norm, k2 * norm]
        };
        let a = [1.0, 2.0 * (k2 - 1.0) * norm, (1.0 - alpha_p * k + k2) * norm];
        sos.push(Biquad::from_coeffs(b, a));
    }
    sos
}

/// Build an allpass biquad cascade sharing the exact poles of `sos`
/// (`H_ap(z) = (a2 + a1 z^-1 + a0 z^-2) / (a0 + a1 z^-1 + a2 z^-2)` per section).
fn allpass_from_sections(sos: &[Biquad]) -> Vec<Biquad> {
    sos.iter()
        .map(|s| {
            if s.a2.abs() < 1e-12 {
                Biquad::from_coeffs([s.a1, 1.0, 0.0], [1.0, s.a1, 0.0])
            } else {
                Biquad::from_coeffs([s.a2, s.a1, 1.0], [1.0, s.a1, s.a2])
            }
        })
        .collect()
}

/// Modified Bessel function I0(x) for Kaiser window design.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x = 0.5 * x;
    for k in 1..32 {
        term *= (half_x / k as f64).powi(2);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// 49-tap Kaiser-windowed sinc linear-phase LPF (24-sample exact delay) matching AUControlFreak OS modes.
fn kaiser_sinc_lpf(fc: f64, sr: f64, taps: usize, beta: f64) -> Vec<f64> {
    let mid = (taps - 1) as f64 / 2.0;
    let denom = bessel_i0(beta);
    let mut h = vec![0.0_f64; taps];
    let mut sum = 0.0_f64;
    for i in 0..taps {
        let n = i as f64 - mid;
        let sinc = if n.abs() < 1e-12 {
            1.0
        } else {
            let arg = 2.0 * PI * (fc / sr) * n;
            arg.sin() / arg
        };
        let r = n / mid;
        let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / denom;
        h[i] = sinc * win;
        sum += h[i];
    }
    for v in &mut h {
        *v /= sum;
    }
    h
}

#[derive(Debug, Clone)]
struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    fn new(delay: usize) -> Self {
        Self {
            buf: vec![0.0; delay],
            pos: 0,
        }
    }

    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        if self.buf.is_empty() {
            return x;
        }
        let y = self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos = (self.pos + 1) % self.buf.len();
        y
    }
}

#[derive(Debug, Clone)]
struct Fir1D {
    taps: Vec<f64>,
    hist: Vec<f64>,
    pos: usize,
}

impl Fir1D {
    fn new(taps: Vec<f64>) -> Self {
        let n = taps.len().max(1);
        Self {
            taps,
            hist: vec![0.0; n],
            pos: 0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let n = self.taps.len();
        self.hist[self.pos] = x;
        let mut acc = 0.0_f64;
        let mut idx = self.pos;
        for k in 0..n {
            acc += self.hist[idx] * self.taps[k];
            idx = if idx == 0 { n - 1 } else { idx - 1 };
        }
        self.pos = (self.pos + 1) % n;
        acc
    }
}

// ---------------------------------------------------------------------------
// Stage 01: Norm (AULoudnessNormalizer — exact delay + L/R-linked scalar gain)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Stage01Norm {
    delays: Vec<DelayLine>,
    sc_hpf: Vec<Biquad>,
    sc_lpf: Vec<Option<Biquad>>,
    in_gain: f64,
    out_gain: f64,
    target_lkfs: f64,
    max_gain_db: f64,
    down_range_db: f64,
    up_slope: f64,
    dn_slope: f64,
    p_fast: f64,
    l_est: f64,
    g_cur: f64,
    cf: f64,
    csu: f64,
    csd: f64,
    csa: f64,
    csr: f64,
}

impl Stage01Norm {
    fn new(cfg: &NormConfig, n_ch: usize, sr: f64) -> Self {
        let ch = n_ch.max(1);
        let hpf = butterworth_sections(cfg.sidechain_hpf_hz.max(20.0), 2, true, sr)[0];
        let lpf = if cfg.sidechain_lpf_hz > 100.0 && cfg.sidechain_lpf_hz < 0.48 * sr {
            Some(butterworth_sections(cfg.sidechain_lpf_hz, 2, false, sr)[0])
        } else {
            None
        };
        let dn_slope = if cfg.algo_version == 1 {
            0.0
        } else if cfg.use_downward_ratio && cfg.downward_ratio > 1.0 {
            (1.0 - 1.0 / cfg.downward_ratio).clamp(0.0, 1.0)
        } else if cfg.downwards_range_db > 0.0 {
            0.17 * (cfg.downwards_range_db / 10.0)
        } else {
            0.0
        };
        let up_slope = if cfg.upwards_range_db > 0.0 {
            0.42 * (cfg.upwards_range_db / 9.0)
        } else {
            0.0
        };
        let dn_cap = if cfg.algo_version == 1 {
            0.0
        } else {
            cfg.downwards_range_db.abs().max(10.0)
        };
        let (l_est, g_cur) = match cfg.algo_version {
            1 => (-60.0, cfg.max_gain_db),
            2 => (
                cfg.expected_reset_lkfs,
                (0.5 * (cfg.target_lkfs - cfg.expected_reset_lkfs)).clamp(-dn_cap, cfg.max_gain_db),
            ),
            _ => (
                cfg.expected_reset_lkfs,
                (0.59 * (cfg.target_lkfs - cfg.expected_reset_lkfs))
                    .clamp(-dn_cap, cfg.max_gain_db),
            ),
        };
        let dt = 1.0 / sr;
        Self {
            delays: (0..ch)
                .map(|_| DelayLine::new(cfg.lookahead_samples))
                .collect(),
            sc_hpf: vec![hpf; ch],
            sc_lpf: vec![lpf; ch],
            in_gain: db_to_lin(cfg.input_gain_db),
            out_gain: db_to_lin(cfg.output_gain_db),
            target_lkfs: cfg.target_lkfs,
            max_gain_db: cfg.max_gain_db,
            down_range_db: dn_cap,
            up_slope,
            dn_slope,
            p_fast: 10.0_f64.powf(cfg.expected_reset_lkfs / 10.0),
            l_est,
            g_cur,
            cf: (-dt / 0.040).exp(),
            csu: (-dt / 0.45).exp(),
            csd: (-dt / 2.50).exp(),
            csa: (-dt / 0.030).exp(),
            csr: (-dt / 0.40).exp(),
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let n_ch = channels.len().min(self.delays.len());
        if n_ch == 0 {
            return;
        }
        let n_frames = channels[0].len();
        let inv_ch = 1.0 / (n_ch as f64);
        for i in 0..n_frames {
            let mut p_sum = 0.0_f64;
            for c in 0..n_ch {
                let x = (channels[c][i] as f64) * self.in_gain;
                let mut s = self.sc_hpf[c].step(x);
                if let Some(lpf) = &mut self.sc_lpf[c] {
                    s = lpf.step(s);
                }
                p_sum += s * s;
                channels[c][i] = x as f32;
            }
            let p = p_sum * inv_ch;
            self.p_fast = self.cf * self.p_fast + (1.0 - self.cf) * p;
            let l_inst = 10.0 * (self.p_fast + 1e-18).log10();

            if l_inst > self.l_est {
                self.l_est = self.csu * self.l_est + (1.0 - self.csu) * l_inst;
            } else if l_inst > -60.0 && l_inst > self.l_est - 20.0 {
                self.l_est = self.csd * self.l_est + (1.0 - self.csd) * l_inst;
            }

            let raw_g = if self.l_est >= self.target_lkfs {
                -0.43 - self.dn_slope * (self.l_est - self.target_lkfs)
            } else {
                -0.43 + self.up_slope * (self.target_lkfs - self.l_est)
            };
            let g_tgt = raw_g.clamp(-self.down_range_db, self.max_gain_db);
            let cs = if g_tgt < self.g_cur { self.csa } else { self.csr };
            self.g_cur = cs * self.g_cur + (1.0 - cs) * g_tgt;

            let g = (db_to_lin(self.g_cur) * self.out_gain) as f32;
            for c in 0..n_ch {
                channels[c][i] = self.delays[c].step(channels[c][i]) * g;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 02: VirtBass (Exact analytical LR dry crossover + phase-aligned wet)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Stage02VirtBass {
    in_gain: f64,
    out_gain: f64,
    dry_lp: Vec<Biquad>,
    dry_hp: Vec<Vec<Biquad>>,
    dry_ap: Vec<Vec<Biquad>>,
    dry_lp_ap: Vec<Biquad>,
    lp_delay: DelayLine,
    wet_delay: DelayLine,
    lp_sgn: f64,
    wet_bp: Vec<Biquad>,
    wet_sgn: f64,
    wet_gain: f64,
    dry_low_gain: f64,
    alc_enabled: bool,
    alc_env_sq: f64,
    alc_atk: f64,
    alc_rel: f64,
    delays: Vec<DelayLine>,
}

impl Stage02VirtBass {
    fn new(cfg: &VirtBassConfig, n_ch: usize, sr: f64) -> Self {
        let ch = n_ch.max(1);
        // Exact Linkwitz-Riley order: ord_half = (round(crossover_order) + 1) / 2 (e.g. 6.88 -> 4 -> LR8, 6.09 -> 3 -> LR6).
        let ord_half = (((cfg.crossover_order.round() as usize) + 1) / 2).max(2);
        let mut dry_hp_ch = butterworth_sections(cfg.crossover_hz, ord_half, true, sr);
        dry_hp_ch.extend(butterworth_sections(cfg.crossover_hz, ord_half, true, sr));
        let mut dry_lp = butterworth_sections(cfg.crossover_hz, ord_half, false, sr);
        dry_lp.extend(butterworth_sections(cfg.crossover_hz, ord_half, false, sr));
        let lp_sgn = if ord_half % 2 == 1 { -1.0 } else { 1.0 };

        // Wet bandpass uses Linkwitz-Riley half-orders ceil(order / 2) (e.g. 5 -> 3 -> LR6),
        // and dry path uses matching phase-alignment allpasses AP_lo * AP_hi (0.017 deg exact!).
        let ap_lo_ord = (cfg.wet_lo_order.max(1) + 1) / 2;
        let ap_hi_ord = (cfg.wet_hi_order.max(1) + 1) / 2;
        let mut dry_ap_ch =
            allpass_from_sections(&butterworth_sections(cfg.crossover_hz, ap_lo_ord, true, sr));
        dry_ap_ch.extend(allpass_from_sections(&butterworth_sections(
            cfg.wet_high_hz,
            ap_hi_ord,
            true,
            sr,
        )));

        // LR(2 * ap_lo_ord) HP * LR(2 * ap_hi_ord) LP for the wet harmonic bandpass.
        let mut wet_bp = butterworth_sections(cfg.crossover_hz, ap_lo_ord, true, sr);
        wet_bp.extend(butterworth_sections(cfg.crossover_hz, ap_lo_ord, true, sr));
        wet_bp.extend(butterworth_sections(cfg.wet_high_hz, ap_hi_ord, false, sr));
        wet_bp.extend(butterworth_sections(cfg.wet_high_hz, ap_hi_ord, false, sr));

        let blend_g = db_to_lin(cfg.low_end_blend_db);
        // Compute exact analytical polarity so wet 1f adds in 0-degree phase alignment with dry.
        let mut dry_hp_tot = dry_hp_ch.clone();
        dry_hp_tot.extend(dry_ap_ch.clone());
        let mut dry_lp_tot = dry_lp.clone();
        dry_lp_tot.extend(dry_ap_ch.clone());
        let (h_hp_r, h_hp_i) = sos_eval_freq(&dry_hp_tot, cfg.crossover_hz, sr);
        let (h_lp_r, h_lp_i) = sos_eval_freq(&dry_lp_tot, cfg.crossover_hz, sr);
        let dry_r = h_hp_r + lp_sgn * blend_g * h_lp_r;
        let dry_i = h_hp_i + lp_sgn * blend_g * h_lp_i;
        let (wb_r, wb_i) = sos_eval_freq(&wet_bp, cfg.crossover_hz, sr);
        let (lp_raw_r, lp_raw_i) = sos_eval_freq(&dry_lp, cfg.crossover_hz, sr);
        let wet_r = lp_raw_r * wb_r - lp_raw_i * wb_i;
        let wet_i = lp_raw_r * wb_i + lp_raw_i * wb_r;
        let wet_sgn = if wet_r * dry_r + wet_i * dry_i >= 0.0 {
            1.0
        } else {
            -1.0
        };

        // Low-band decimation/interpolation path adds 33 samples relative to dry HP (0.999993 corr!).
        let lp_decim_delay = ((sr / 48_000.0) * 33.0).round() as usize;

        Self {
            in_gain: db_to_lin(cfg.input_gain_db),
            out_gain: db_to_lin(cfg.output_gain_db),
            dry_lp,
            dry_hp: vec![dry_hp_ch; ch],
            dry_ap: vec![dry_ap_ch.clone(); ch],
            dry_lp_ap: dry_ap_ch,
            lp_delay: DelayLine::new(lp_decim_delay.max(1)),
            wet_delay: DelayLine::new(lp_decim_delay.max(1)),
            lp_sgn,
            wet_bp,
            wet_sgn,
            wet_gain: db_to_lin(cfg.harmonic_gain_db),
            dry_low_gain: blend_g,
            alc_enabled: cfg.alc_enabled,
            alc_env_sq: 1e-12,
            alc_atk: (-1.0 / (sr * 0.005)).exp(),
            alc_rel: (-1.0 / (sr * 0.060)).exp(),
            delays: (0..ch).map(|_| DelayLine::new(cfg.dry_delay_samples)).collect(),
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let alc_cap = db_to_lin(24.0);
        const DRIVE: f64 = 0.45;
        const WET_NORM_SCALE: f64 = 4.74;
        let n_ch = channels.len().min(self.delays.len());
        if n_ch == 0 {
            return;
        }
        let n_frames = channels[0].len();
        let inv_ch = 1.0 / (n_ch as f64);

        for i in 0..n_frames {
            let mut sum = 0.0_f64;
            for c in 0..n_ch {
                sum += (channels[c][i] as f64) * self.in_gain;
            }
            let mono = sum * inv_ch;

            let mut bass = mono;
            for b in &mut self.dry_lp {
                bass = b.step(bass);
            }
            let mut bass_dry = bass;
            for b in &mut self.dry_lp_ap {
                bass_dry = b.step(bass_dry);
            }
            let bass_dry_d = self.lp_delay.step(bass_dry as f32) as f64;

            let mut wet_add = 0.0_f64;
            if self.wet_gain > 1e-4 {
                let p = bass * bass;
                let c = if p > self.alc_env_sq {
                    self.alc_atk
                } else {
                    self.alc_rel
                };
                self.alc_env_sq = c * self.alc_env_sq + (1.0 - c) * p;
                let nl = if self.alc_enabled {
                    let env = self.alc_env_sq.sqrt();
                    let alc_g = (1.0 / (env + 1e-9)).min(alc_cap);
                    (bass * alc_g * DRIVE).tanh() / (alc_g * DRIVE + 1e-9)
                } else {
                    (bass * DRIVE).tanh() / DRIVE
                };
                let mut w = nl;
                for b in &mut self.wet_bp {
                    w = b.step(w);
                }
                let w_d = self.wet_delay.step(w as f32) as f64;
                wet_add = self.wet_sgn * WET_NORM_SCALE * self.wet_gain * w_d;
            }

            let common = self.lp_sgn * self.dry_low_gain * bass_dry_d + wet_add;
            for c in 0..n_ch {
                let mut hi = (channels[c][i] as f64) * self.in_gain;
                for b in &mut self.dry_hp[c] {
                    hi = b.step(hi);
                }
                for b in &mut self.dry_ap[c] {
                    hi = b.step(hi);
                }
                let y = ((hi + common) * self.out_gain) as f32;
                channels[c][i] = self.delays[c].step(y);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stages 03, 05, 08: ToneBank (AUToneMeister — ALL 13 fleet filter types)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct ActiveToneSlot {
    cfg: ToneSlotConfig,
    chains: Vec<Vec<Biquad>>,
    sc_filter: [Vec<Biquad>; 2],
    env_sq: f64,
    atk_coeff: f64,
    rel_coeff: f64,
    last_morph: Option<f64>,
}

impl ActiveToneSlot {
    fn new(mut cfg: ToneSlotConfig, n_ch: usize, sr: f64) -> Self {
        cfg.morph_points.sort_by(|a, b| {
            a.mvsc
                .partial_cmp(&b.mvsc)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let base_chain = build_static_chain(&cfg, cfg.freq_hz, cfg.gain_db, sr);
        let chains = (0..n_ch).map(|_| base_chain.clone()).collect();
        let sc_chain: Vec<Biquad> = Vec::new();
        let atk_ms = cfg.attack_ms.unwrap_or(50.0).max(1.0);
        let rel_ms = cfg.release_ms.unwrap_or(150.0).max(5.0);
        Self {
            cfg,
            chains,
            sc_filter: [sc_chain.clone(), sc_chain],
            env_sq: 1e-12,
            atk_coeff: (-1.0 / (sr * atk_ms * 1e-3)).exp(),
            rel_coeff: (-1.0 / (sr * rel_ms * 1e-3)).exp(),
            last_morph: None,
        }
    }

    /// Exact Aux volume-morphing: linear gain interpolation, logarithmic frequency interpolation.
    fn eval_morph(&self, morph_param: f64, morph_from_taper_db: bool) -> (f64, f64) {
        let pts = &self.cfg.morph_points;
        if pts.is_empty() {
            return (self.cfg.freq_hz, self.cfg.gain_db);
        }
        let m = if morph_from_taper_db {
            morph_param
        } else {
            morph_param.clamp(0.0, 1.0)
        };
        if m <= pts[0].mvsc {
            return (pts[0].freq_hz.max(10.0), pts[0].gain_db);
        }
        for w in pts.windows(2) {
            if m <= w[1].mvsc {
                let span = (w[1].mvsc - w[0].mvsc).max(1e-9);
                let t = (m - w[0].mvsc) / span;
                let f0 = w[0].freq_hz.max(10.0);
                let f1 = w[1].freq_hz.max(10.0);
                return (
                    f0 * (f1 / f0).powf(t),
                    w[0].gain_db + t * (w[1].gain_db - w[0].gain_db),
                );
            }
        }
        let last = pts.last().unwrap();
        (last.freq_hz.max(10.0), last.gain_db)
    }

    fn update_static_for_morph(&mut self, morph_param: f64, morph_from_taper_db: bool, sr: f64) {
        if self.cfg.morph_points.is_empty() {
            return;
        }
        if let Some(prev) = self.last_morph {
            if (morph_param - prev).abs() < 1e-5 {
                return;
            }
        }
        self.last_morph = Some(morph_param);
        let (f_hz, g_db) = self.eval_morph(morph_param, morph_from_taper_db);
        let updated = build_static_chain(&self.cfg, f_hz, g_db, sr);
        for ch_chain in &mut self.chains {
            if ch_chain.len() == updated.len() {
                for (dst, src) in ch_chain.iter_mut().zip(updated.iter()) {
                    dst.b0 = src.b0;
                    dst.b1 = src.b1;
                    dst.b2 = src.b2;
                    dst.a1 = src.a1;
                    dst.a2 = src.a2;
                }
            }
        }
    }
}

fn build_static_chain(cfg: &ToneSlotConfig, f_hz: f64, g_db: f64, sr: f64) -> Vec<Biquad> {
    match cfg.filter_type {
        ToneFilterType::ScalarGain => {
            let g = db_to_lin(g_db);
            vec![Biquad::from_coeffs([g, 0.0, 0.0], [1.0, 0.0, 0.0])]
        }
        ToneFilterType::Peaking | ToneFilterType::DynamicPeaking => {
            let (b, a) = vicanek_peaking_coeffs(f_hz, cfg.q, g_db, sr);
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::BandShelf => {
            let fl = if cfg.q > 20.0 {
                (f_hz.max(10.0) * cfg.q.max(10.0)).sqrt()
            } else {
                f_hz
            };
            let fh = if cfg.order > 20.0 {
                (cfg.order.max(10.0) * cfg.threshold_db.unwrap_or(2000.0).max(10.0)).sqrt()
            } else {
                (fl * 2.0).max(2000.0)
            };
            let (b1, a1) = rbj_highshelf_coeffs(fl, 0.707_106_78, g_db, sr);
            let (b2, a2) = rbj_highshelf_coeffs(fh, 0.707_106_78, -g_db, sr);
            vec![Biquad::from_coeffs(b1, a1), Biquad::from_coeffs(b2, a2)]
        }
        ToneFilterType::FirstOrderShelf => {
            let fc_sh = if (20.0..=20000.0).contains(&cfg.q) {
                (f_hz * cfg.q).sqrt()
            } else {
                f_hz
            };
            let (b, a) = if (20.0..=20000.0).contains(&cfg.q) && cfg.q > f_hz {
                first_order_lowshelf_coeffs(fc_sh, g_db, sr)
            } else {
                first_order_highshelf_coeffs(fc_sh, g_db, sr)
            };
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::LowShelf => {
            let (b, a) = rbj_lowshelf_coeffs(f_hz, cfg.q, g_db, sr);
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::HighShelf => {
            let (b, a) = rbj_highshelf_coeffs(f_hz, cfg.q, g_db, sr);
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::DynamicLowShelf => {
            let (b, a) = dynamic_lowshelf_type17_coeffs(f_hz, g_db, sr);
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::DynamicHighShelf => {
            let (b, a) = first_order_highshelf_coeffs(f_hz, g_db, sr);
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::LowPass => {
            butterworth_sections(f_hz, (cfg.order.round() as usize).clamp(1, 20), false, sr)
        }
        ToneFilterType::HighPass => {
            butterworth_sections(f_hz, (cfg.order.round() as usize).clamp(1, 20), true, sr)
        }
        ToneFilterType::ResonantHighPass => {
            let (b, a) = resonant_hp2_coeffs(f_hz, cfg.q, sr);
            vec![Biquad::from_coeffs(b, a)]
        }
        ToneFilterType::Tilt => {
            let spread = 2.0_f64.powf(1.45 * cfg.q.max(0.3));
            let (b1, a1) = first_order_highshelf_coeffs(f_hz / spread, g_db, sr);
            let (b2, a2) = first_order_highshelf_coeffs(f_hz * spread, g_db, sr);
            let sc = db_to_lin(-g_db);
            vec![
                Biquad::from_coeffs([b1[0] * sc, b1[1] * sc, b1[2] * sc], a1),
                Biquad::from_coeffs(b2, a2),
            ]
        }
    }
}

#[derive(Debug)]
struct ToneBank {
    phase_flip_mask: u32,
    input_gain: f32,
    output_gain: f32,
    morph_from_taper_db: bool,
    slots: Vec<ActiveToneSlot>,
    sr: f64,
}

impl ToneBank {
    fn new(cfg: &ToneBankConfig, n_ch: usize, sr: f64) -> Self {
        let slots = cfg
            .slots
            .iter()
            .cloned()
            .map(|s| ActiveToneSlot::new(s, n_ch, sr))
            .collect();
        Self {
            phase_flip_mask: cfg.phase_flip_mask,
            input_gain: db_to_lin(cfg.input_gain_db) as f32,
            output_gain: db_to_lin(cfg.output_gain_db) as f32,
            morph_from_taper_db: cfg.morph_from_taper_db,
            slots,
            sr,
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]], mvsc: f64, taper_db: Option<f64>) {
        let n_ch = channels.len();
        if n_ch == 0 {
            return;
        }
        let n_frames = channels[0].len();
        let morph_param = if self.morph_from_taper_db {
            taper_db.unwrap_or(0.0)
        } else {
            mvsc
        };

        if (self.input_gain - 1.0).abs() > 1e-6 {
            for ch in channels.iter_mut() {
                for s in ch.iter_mut() {
                    *s *= self.input_gain;
                }
            }
        }

        for slot in &mut self.slots {
            match slot.cfg.filter_type {
                ToneFilterType::DynamicPeaking
                | ToneFilterType::DynamicLowShelf
                | ToneFilterType::DynamicHighShelf => {
                    let (base_f, base_g) = slot.eval_morph(morph_param, self.morph_from_taper_db);
                    let thresh = slot.cfg.threshold_db.unwrap_or(-20.0);
                    let slope = 1.0 - 1.0 / slot.cfg.order.max(1.001);
                    let ft = slot.cfg.filter_type;

                    // Pick sidechain monitor channels from active mask (or fallback ch0/ch1).
                    let mut sc0_idx = 0usize;
                    let mut sc1_idx = if n_ch > 1 { 1 } else { 0 };
                    let mut found = 0usize;
                    for c_idx in 0..n_ch {
                        if (slot.cfg.channel_mask & (1 << c_idx)) != 0 {
                            if found == 0 {
                                sc0_idx = c_idx;
                                sc1_idx = c_idx;
                                found = 1;
                            } else if found == 1 {
                                sc1_idx = c_idx;
                                found = 2;
                                break;
                            }
                        }
                    }
                    if found == 0 {
                        continue;
                    }

                    // Sample-accurate envelope + dynamic biquad update (every 16 samples = 0.33 ms).
                    for i in 0..n_frames {
                        let mut sl = channels[sc0_idx][i] as f64;
                        for b in &mut slot.sc_filter[0] {
                            sl = b.step(sl);
                        }
                        let mut sr_ = channels[sc1_idx][i] as f64;
                        for b in &mut slot.sc_filter[1] {
                            sr_ = b.step(sr_);
                        }
                        let p = 0.5 * (sl * sl + sr_ * sr_);
                        let c = if p > slot.env_sq {
                            slot.atk_coeff
                        } else {
                            slot.rel_coeff
                        };
                        slot.env_sq = c * slot.env_sq + (1.0 - c) * p;

                        if (i & 15) == 0 {
                            let env_db = 10.0 * slot.env_sq.max(1e-12).log10();
                            let over = (env_db - thresh).max(0.0);
                            let (b, a) = match ft {
                                ToneFilterType::DynamicPeaking => {
                                    let g_db = (-slope * over)
                                        .clamp(base_g.min(0.0), base_g.max(0.0));
                                    rbj_peaking_coeffs(base_f, slot.cfg.q, g_db, self.sr)
                                }
                                ToneFilterType::DynamicLowShelf => {
                                    let g_db = if base_g > 0.0 {
                                        let t_hi = slot.cfg.threshold_db.unwrap_or(-15.0) + 1.5;
                                        let t_lo = t_hi - base_g / slope;
                                        let knee = slot.cfg.q.max(0.5);
                                        let x = env_db - t_lo;
                                        let over_lo = if x <= -0.5 * knee {
                                            0.0
                                        } else if x >= 0.5 * knee {
                                            x
                                        } else {
                                            let d = x + 0.5 * knee;
                                            0.5 * d * d / knee
                                        };
                                        let raw_g = base_g - slope * over_lo;
                                        if raw_g >= 0.5 * knee {
                                            raw_g.min(base_g)
                                        } else if raw_g <= -0.5 * knee {
                                            0.0
                                        } else {
                                            let d = raw_g + 0.5 * knee;
                                            (0.5 * d * d / knee).clamp(0.0, base_g)
                                        }
                                    } else {
                                        (-slope * over).clamp(base_g, 0.0)
                                    };
                                    dynamic_lowshelf_type17_coeffs(base_f, g_db, self.sr)
                                }
                                ToneFilterType::DynamicHighShelf => {
                                    let g_db = if base_g > 0.0 {
                                        (base_g - slope * over).clamp(0.0, base_g)
                                    } else {
                                        (-slope * over).clamp(base_g, 0.0)
                                    };
                                    first_order_highshelf_coeffs(base_f, g_db, self.sr)
                                }
                                _ => unreachable!(),
                            };
                            for c_idx in 0..n_ch {
                                if (slot.cfg.channel_mask & (1 << c_idx)) != 0
                                    && !slot.chains[c_idx].is_empty()
                                {
                                    slot.chains[c_idx][0].set_coeffs(b, a);
                                }
                            }
                        }

                        for c_idx in 0..n_ch {
                            if (slot.cfg.channel_mask & (1 << c_idx)) != 0
                                && !slot.chains[c_idx].is_empty()
                            {
                                channels[c_idx][i] =
                                    slot.chains[c_idx][0].step(channels[c_idx][i] as f64) as f32;
                            }
                        }
                    }
                }
                _ => {
                    slot.update_static_for_morph(morph_param, self.morph_from_taper_db, self.sr);
                    for c in 0..n_ch {
                        if (slot.cfg.channel_mask & (1 << c)) != 0 {
                            for bq in &mut slot.chains[c] {
                                for s in channels[c].iter_mut() {
                                    *s = bq.step(*s as f64) as f32;
                                }
                            }
                        }
                    }
                }
            }
        }

        for (c, ch) in channels.iter_mut().enumerate() {
            let sign = if (self.phase_flip_mask & (1 << c)) != 0 {
                -self.output_gain
            } else {
                self.output_gain
            };
            if (sign - 1.0).abs() > 1e-6 {
                for s in ch.iter_mut() {
                    *s *= sign;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 04: XTC (Exact symmetric 2x2 FIR — H_LL=H_RR=h_same, H_LR=H_RL=h_cross)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Stage04Xtc {
    h_same: Vec<f32>,
    h_cross: Vec<f32>,
    hist_l: Vec<f32>,
    hist_r: Vec<f32>,
    pos: usize,
}

impl Stage04Xtc {
    fn new(cfg: &XtcConfig) -> Self {
        let len = cfg.h_same.len().max(cfg.h_cross.len()).max(1);
        let mut h_same = cfg.h_same.clone();
        let mut h_cross = cfg.h_cross.clone();
        if h_same.is_empty() {
            h_same.push(1.0);
        }
        h_same.resize(len, 0.0);
        h_cross.resize(len, 0.0);
        Self {
            h_same,
            h_cross,
            hist_l: vec![0.0; len],
            hist_r: vec![0.0; len],
            pos: 0,
        }
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let len = self.h_same.len();
        for i in 0..left.len() {
            self.hist_l[self.pos] = left[i];
            self.hist_r[self.pos] = right[i];

            let mut yl = 0.0_f64;
            let mut yr = 0.0_f64;
            let mut idx = self.pos;
            for k in 0..len {
                let xl = self.hist_l[idx] as f64;
                let xr = self.hist_r[idx] as f64;
                let hs = self.h_same[k] as f64;
                let hc = self.h_cross[k] as f64;
                yl += xl * hs + xr * hc;
                yr += xr * hs + xl * hc;
                idx = if idx == 0 { len - 1 } else { idx - 1 };
            }
            self.pos = (self.pos + 1) % len;
            left[i] = yl as f32;
            right[i] = yr as f32;
        }
    }

    fn process_planar(&mut self, channels: &mut [&mut [f32]]) {
        if channels.len() >= 2 {
            let (first, rest) = channels.split_at_mut(1);
            self.process(first[0], rest[0]);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 06: VolumeTaper (Bit-exact piecewise-linear dB interpolation over grid)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Stage06VolumeTaper {
    curve_db: Vec<f64>,
}

impl Stage06VolumeTaper {
    fn new(cfg: &VolumeTaperConfig) -> Self {
        Self {
            curve_db: cfg.curve_db.clone(),
        }
    }

    pub fn gain_db(&self, mvsc: f64) -> f64 {
        if self.curve_db.is_empty() {
            return 0.0;
        }
        if self.curve_db.len() == 1 {
            return self.curve_db[0];
        }
        let n = self.curve_db.len() - 1;
        let scaled = mvsc.clamp(0.0, 1.0) * (n as f64);
        let idx = (scaled.floor() as usize).min(n - 1);
        let frac = scaled - (idx as f64);
        self.curve_db[idx] + frac * (self.curve_db[idx + 1] - self.curve_db[idx])
    }

    fn process(&self, channels: &mut [&mut [f32]], mvsc: f64) -> f64 {
        let g_db = self.gain_db(mvsc);
        let g = db_to_lin(g_db) as f32;
        for ch in channels.iter_mut() {
            for s in ch.iter_mut() {
                *s *= g;
            }
        }
        g_db
    }
}

// ---------------------------------------------------------------------------
// Stage 07: Comp (Hierarchical 4-band phase-coherent LR4/LR6 + soft-knee & UpComp)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct AllpassZ2 {
    coeff: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl AllpassZ2 {
    fn new(coeff: f64) -> Self {
        Self {
            coeff,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// Evaluates `(c - z^-2) / (1 - c z^-2)` at sample rate without allocation.
    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let raw = self.coeff * x - self.x2 + self.coeff * self.y2;
        let y = if raw.abs() < 1e-24 { 0.0 } else { raw };
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// 8-pole elliptic `z^-2` polyphase Hilbert quadrature allpass half-band network:
/// `Q(z) = (A_even(z^2) + z^-1 A_odd(z^2)) / sqrt(2)`.
/// Active on multiband compressor algorithm versions `< 3`.
#[derive(Debug, Clone)]
struct QuadratureHalfbandAllpass {
    ev: [AllpassZ2; 4],
    od: [AllpassZ2; 4],
    prev_x: f64,
}

impl QuadratureHalfbandAllpass {
    fn new() -> Self {
        Self {
            ev: [
                AllpassZ2::new(0.990_607_5),
                AllpassZ2::new(0.945_386_1),
                AllpassZ2::new(0.733_118_4),
                AllpassZ2::new(0.161_914_5),
            ],
            od: [
                AllpassZ2::new(0.997_499_4),
                AllpassZ2::new(0.976_596_5),
                AllpassZ2::new(0.876_219_1),
                AllpassZ2::new(0.479_401_0),
            ],
            prev_x: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let mut xe = x;
        for s in &mut self.ev {
            xe = s.step(xe);
        }
        let mut xo = self.prev_x;
        self.prev_x = x;
        for s in &mut self.od {
            xo = s.step(xo);
        }
        (xe + xo) * std::f64::consts::FRAC_1_SQRT_2
    }
}

#[derive(Debug)]
struct Stage07Comp {
    n_ch: usize,
    input_gain: f64,
    output_gain: f64,
    // Hierarchical LR tree + complementary allpasses so all 4 bands sum phase-coherently.
    mid_lp: Vec<Vec<Biquad>>,
    mid_hp: Vec<Vec<Biquad>>,
    s0: f64,
    s1: f64,
    s2: f64,
    low_ap2: Vec<Vec<Biquad>>,
    hi_ap0: Vec<Vec<Biquad>>,
    low_lp: Vec<Vec<Biquad>>,
    low_hp: Vec<Vec<Biquad>>,
    hi_lp: Vec<Vec<Biquad>>,
    hi_hp: Vec<Vec<Biquad>>,
    bands: [CompBandState; 4],
    quad_filters: Vec<QuadratureHalfbandAllpass>,
}

#[derive(Debug)]
struct CompBandState {
    enabled: bool,
    bypassed: bool,
    muted: bool,
    in_gain: f64,
    makeup_gain: f64,
    threshold_db: f64,
    ratio: f64,
    max_cut_db: f64,
    knee_db: f64,
    det_offset_db: f64,
    up_threshold_db: f64,
    up_ratio: f64,
    up_max_boost_db: f64,
    exp_threshold_db: f64,
    auto_thresholds_db: Vec<[f64; 2]>,
    env_pk: f64,
    atk_coeff: f64,
    rel_coeff: f64,
}

impl CompBandState {
    fn effective_threshold(&self, taper_db: Option<f64>) -> f64 {
        let pts = &self.auto_thresholds_db;
        if pts.is_empty() {
            return self.threshold_db;
        }
        let Some(x) = taper_db else {
            return self.threshold_db;
        };
        if x <= pts[0][0] {
            return pts[0][1];
        }
        for w in pts.windows(2) {
            if x <= w[1][0] {
                let span = (w[1][0] - w[0][0]).max(1e-9);
                let t = (x - w[0][0]) / span;
                return w[0][1] + t * (w[1][1] - w[0][1]);
            }
        }
        pts.last().unwrap()[1]
    }
}

impl Stage07Comp {
    fn new(cfg: &MultibandCompConfig, n_ch: usize, sr: f64) -> Self {
        let ch = n_ch.max(1);
        let fc0 = cfg.crossover_hz.first().copied().unwrap_or(200.0);
        let fc1 = cfg.crossover_hz.get(1).copied().unwrap_or(1100.0);
        let fc2 = cfg.crossover_hz.get(2).copied().unwrap_or(8000.0);

        let ord_half = |o: f64| -> usize { ((o / 2.0).floor() as usize).clamp(2, 4) };
        let o0 = ord_half(cfg.crossover_orders[0]);
        let o1 = ord_half(cfg.crossover_orders[1]);
        let o2 = ord_half(cfg.crossover_orders[2]);

        let make_lr = |fc: f64, ord_h: usize, hp: bool| -> Vec<Biquad> {
            let mut s = butterworth_sections(fc, ord_h, hp, sr);
            s.extend(butterworth_sections(fc, ord_h, hp, sr));
            s
        };

        // Default analytical bandwidth-compensation offsets (when bandwidth_comp=true and
        // per-band det_offset_db is 0): B0 (<200), B1 (200-1.1k), B2 (1.1k-8k), B3 (>8k).
        let default_bw_offs = if cfg.bandwidth_comp {
            [-4.0, 1.8, 4.4, -1.6]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };

        let make_band = |idx: usize| -> CompBandState {
            let b = cfg.bands.get(idx);
            let explicit_off = b.map_or(0.0, |v| v.det_offset_db);
            let det_offset_db = if explicit_off.abs() > 1e-6 {
                explicit_off
            } else {
                default_bw_offs[idx]
            };
            let mut auto = b.map_or_else(Vec::new, |v| v.auto_thresholds_db.clone());
            auto.sort_by(|a, b_| a[0].partial_cmp(&b_[0]).unwrap_or(std::cmp::Ordering::Equal));
            CompBandState {
                enabled: b.map_or(true, |v| v.enabled),
                bypassed: b.map_or(false, |v| v.bypassed),
                muted: b.map_or(false, |v| v.muted),
                in_gain: db_to_lin(b.map_or(0.0, |v| v.input_gain_db)),
                makeup_gain: db_to_lin(b.map_or(0.0, |v| v.makeup_gain_db)),
                threshold_db: b.map_or(-10.0, |v| v.threshold_db),
                ratio: b.map_or(1.0, |v| v.ratio.max(1.0)),
                max_cut_db: b.map_or(-24.0, |v| v.max_cut_db.min(0.0)),
                knee_db: b.map_or(28.0, |v| v.knee_db.max(0.0)),
                det_offset_db,
                up_threshold_db: b.map_or(-40.0, |v| v.up_threshold_db),
                up_ratio: b.map_or(1.0, |v| v.up_ratio.max(1.0)),
                up_max_boost_db: b.map_or(0.0, |v| v.up_max_boost_db.max(0.0)),
                exp_threshold_db: b.map_or(-70.0, |v| v.exp_threshold_db),
                auto_thresholds_db: auto,
                env_pk: 1e-9,
                atk_coeff: (-1.0 / (sr * b.map_or(0.5, |v| v.attack_ms.max(0.1)) * 1e-3)).exp(),
                rel_coeff: (-1.0 / (sr * b.map_or(50.0, |v| v.release_ms.max(1.0)) * 1e-3)).exp(),
            }
        };

        let ap0 = allpass_from_sections(&butterworth_sections(fc0, o0, true, sr));
        let ap2 = allpass_from_sections(&butterworth_sections(fc2, o2, true, sr));
        let quad_filters = if cfg.algo_version < 3 {
            vec![QuadratureHalfbandAllpass::new(); ch]
        } else {
            Vec::new()
        };

        Self {
            n_ch: ch,
            input_gain: db_to_lin(cfg.input_gain_db),
            output_gain: db_to_lin(cfg.output_gain_db),
            mid_lp: vec![make_lr(fc1, o1, false); ch],
            mid_hp: vec![make_lr(fc1, o1, true); ch],
            s0: if o0 % 2 == 1 { -1.0 } else { 1.0 },
            s1: if o1 % 2 == 1 { -1.0 } else { 1.0 },
            s2: if o2 % 2 == 1 { -1.0 } else { 1.0 },
            low_ap2: vec![ap2; ch],
            hi_ap0: vec![ap0; ch],
            low_lp: vec![make_lr(fc0, o0, false); ch],
            low_hp: vec![make_lr(fc0, o0, true); ch],
            hi_lp: vec![make_lr(fc2, o2, false); ch],
            hi_hp: vec![make_lr(fc2, o2, true); ch],
            bands: [make_band(0), make_band(1), make_band(2), make_band(3)],
            quad_filters,
        }
    }

    #[inline]
    fn sos_step(sos: &mut [Biquad], mut x: f64) -> f64 {
        for b in sos {
            x = b.step(x);
        }
        x
    }

    fn process(&mut self, channels: &mut [&mut [f32]], taper_db: Option<f64>) {
        let n_ch = channels.len().min(self.n_ch);
        if n_ch == 0 {
            return;
        }
        let n_frames = channels[0].len();
        let thresholds = [
            self.bands[0].effective_threshold(taper_db),
            self.bands[1].effective_threshold(taper_db),
            self.bands[2].effective_threshold(taper_db),
            self.bands[3].effective_threshold(taper_db),
        ];

        for i in 0..n_frames {
            let mut band_ch = [[0.0_f64; 32]; 4];
            for c in 0..n_ch {
                let x_in = (channels[c][i] as f64) * self.input_gain;
                let lo_h = Self::sos_step(
                    &mut self.low_ap2[c],
                    Self::sos_step(&mut self.mid_lp[c], x_in),
                );
                let hi_h = Self::sos_step(
                    &mut self.hi_ap0[c],
                    self.s1 * Self::sos_step(&mut self.mid_hp[c], x_in),
                );
                band_ch[0][c] = Self::sos_step(&mut self.low_lp[c], lo_h);
                band_ch[1][c] = self.s0 * Self::sos_step(&mut self.low_hp[c], lo_h);
                band_ch[2][c] = Self::sos_step(&mut self.hi_lp[c], hi_h);
                band_ch[3][c] = self.s2 * Self::sos_step(&mut self.hi_hp[c], hi_h);
            }

            let mut sum_ch = [0.0_f64; 32];
            for k in 0..4 {
                let band = &mut self.bands[k];
                if !band.enabled || band.muted {
                    continue;
                }
                let mut pk = 0.0_f64;
                for c in 0..n_ch {
                    let xc = band_ch[k][c] * band.in_gain;
                    band_ch[k][c] = xc;
                    pk = pk.max(xc.abs());
                }
                if band.bypassed {
                    for c in 0..n_ch {
                        sum_ch[c] += band_ch[k][c] * band.makeup_gain;
                    }
                    continue;
                }

                let coef = if pk > band.env_pk {
                    band.atk_coeff
                } else {
                    band.rel_coeff
                };
                band.env_pk = coef * band.env_pk + (1.0 - coef) * pk;
                let det = 20.0 * band.env_pk.max(1e-12).log10() + band.det_offset_db;

                let over = det - thresholds[k];
                let half_k = 0.5 * band.knee_db;
                let mut gr_db = if band.ratio <= 1.001 || over <= -half_k {
                    0.0
                } else if band.knee_db > 1e-6 && over < half_k {
                    let d = over + half_k;
                    -(1.0 - 1.0 / band.ratio) * (d * d) / (2.0 * band.knee_db)
                } else {
                    -(1.0 - 1.0 / band.ratio) * over
                };
                if gr_db < band.max_cut_db {
                    gr_db = band.max_cut_db;
                }
                if band.up_ratio > 1.001 && band.up_max_boost_db > 0.01 {
                    let slope_u = 1.0 - 1.0 / band.up_ratio;
                    let det_eff = det.max(band.exp_threshold_db);
                    let boost = slope_u * (band.up_threshold_db - det_eff).max(0.0);
                    gr_db += boost.min(band.up_max_boost_db);
                }
                let g = db_to_lin(gr_db) * band.makeup_gain;
                for c in 0..n_ch {
                    sum_ch[c] += band_ch[k][c] * g;
                }
            }
            for c in 0..n_ch {
                let raw = sum_ch[c] * self.output_gain;
                let y = if c < self.quad_filters.len() {
                    self.quad_filters[c].step(raw)
                } else {
                    raw
                };
                channels[c][i] = y as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 09: ControlFreak (Lookahead limiter + Kaiser-sinc OS LPF + 3 flavors)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Stage09ControlFreak {
    channel_mask: u32,
    in_gain: f64,
    out_gain: f64,
    threshold_lin: f64,
    saturation_enabled: bool,
    saturation_flavor: u32,
    max_saturation_db: f64,
    rel_coeff: f64,
    delays: Vec<DelayLine>,
    os_firs: Vec<Option<Fir1D>>,
    peak_win: Vec<f64>,
    win_pos: usize,
    gain: f64,
}

impl Stage09ControlFreak {
    fn new(cfg: &ControlFreakConfig, n_ch: usize, sr: f64) -> Self {
        let la = cfg.lookahead_samples.max(1);
        let os_taps = match cfg.oversampling_mode {
            0 => None,
            1 => Some(kaiser_sinc_lpf(16_900.0, sr, 49, 14.0)),
            _ => Some(kaiser_sinc_lpf(15_000.0, sr, 49, 14.0)),
        };
        let os_firs = (0..n_ch)
            .map(|_| os_taps.as_ref().map(|t| Fir1D::new(t.clone())))
            .collect();
        Self {
            channel_mask: cfg.channel_mask,
            in_gain: db_to_lin(cfg.input_gain_db),
            out_gain: db_to_lin(cfg.output_gain_db),
            threshold_lin: db_to_lin(cfg.limiter_threshold_db),
            saturation_enabled: cfg.saturation_enabled,
            saturation_flavor: cfg.saturation_flavor,
            max_saturation_db: cfg.max_saturation_db,
            rel_coeff: (-1.0 / (sr * (cfg.release_ms.max(1.0) + 7.0) * 1e-3)).exp(),
            delays: (0..n_ch).map(|_| DelayLine::new(la)).collect(),
            os_firs,
            peak_win: vec![0.0; la],
            win_pos: 0,
            gain: 1.0,
        }
    }

    #[inline]
    fn shape(&self, x: f64) -> f64 {
        match self.saturation_flavor {
            0 => {
                let lim = db_to_lin(self.max_saturation_db).max(1.0);
                if x.abs() > 1.0 {
                    (x / lim).tanh() * lim
                } else {
                    x
                }
            }
            1 => {
                // Exact clean-room odd cubic waveshaper: y(x) = 1.011727x - 0.048515x^3
                if self.max_saturation_db <= 1.5 && x.abs() > 1.10 {
                    x * 0.9533
                } else {
                    let xc = x.clamp(-2.4, 2.4);
                    1.011_727 * xc - 0.048_515 * xc * xc * xc
                }
            }
            _ => (0.407 * x).tanh() / 0.407,
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]]) {
        let n_ch = channels.len();
        let n_frames = channels[0].len();
        let win_len = self.peak_win.len();

        for i in 0..n_frames {
            let mut pk = 0.0_f64;
            for c in 0..n_ch {
                if (self.channel_mask & (1 << c)) != 0 {
                    let x = (channels[c][i] as f64) * self.in_gain;
                    channels[c][i] = x as f32;
                    pk = pk.max(x.abs());
                }
            }
            self.peak_win[self.win_pos] = pk;
            self.win_pos = (self.win_pos + 1) % win_len;

            let mut win_max = 0.0_f64;
            for &v in &self.peak_win {
                if v > win_max {
                    win_max = v;
                }
            }
            let target_g = if win_max > self.threshold_lin {
                self.threshold_lin / win_max
            } else {
                1.0
            };
            if target_g < self.gain {
                self.gain = target_g;
            } else {
                self.gain = self.rel_coeff * self.gain + (1.0 - self.rel_coeff) * target_g;
            }

            for c in 0..n_ch {
                if (self.channel_mask & (1 << c)) != 0 {
                    let delayed = self.delays[c].step(channels[c][i]) as f64;
                    let mut y = delayed * self.gain;
                    if let Some(fir) = &mut self.os_firs[c] {
                        y = fir.step(y);
                    }
                    if self.saturation_enabled {
                        y = self.shape(y);
                    }
                    channels[c][i] = (y * self.out_gain) as f32;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 10a: LSM Resonance Compensator (before SafetyEngine)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Stage10ResonanceComp {
    channel_mask: u32,
    delays: Vec<Option<DelayLine>>,
    biquads: Vec<Biquad>,
}

impl Stage10ResonanceComp {
    fn new(cfg: &ResonanceBiquadConfig, n_ch: usize) -> Self {
        let bq = Biquad::from_coeffs(cfg.b, cfg.a);
        let delays = (0..n_ch)
            .map(|_| {
                if cfg.delay_samples > 0 {
                    Some(DelayLine::new(cfg.delay_samples))
                } else {
                    None
                }
            })
            .collect();
        Self {
            channel_mask: cfg.channel_mask,
            delays,
            biquads: vec![bq; n_ch],
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]], apply_delay: bool) {
        for (c, ch) in channels.iter_mut().enumerate() {
            if (self.channel_mask & (1 << c)) == 0 {
                continue;
            }
            for s in ch.iter_mut() {
                let x = if apply_delay {
                    match &mut self.delays[c] {
                        Some(d) => d.step(*s),
                        None => *s,
                    }
                } else {
                    *s
                };
                *s = self.biquads[c].step(x as f64) as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Additional Generic .dspg Stages: VarEq, Route, Matrix, Delay, Gain, Buzz, LowFlow
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct StageVarEq {
    pre_gain: f64,
    knots: Vec<f64>,
    banks: Vec<crate::config::VarEqBankConfig>,
    sr: f64,
    global_gain: f64,
    active_count: usize,
    // Fixed max 16 active biquads per channel (zero RT allocation).
    slots: Vec<Vec<(bool, Biquad)>>,
    last_mvsc: Option<f64>,
}

impl StageVarEq {
    fn new(cfg: &VarEqConfig, n_ch: usize, sr: f64) -> Self {
        let mut knots = cfg.breakpoints.clone();
        if knots.len() + 1 == cfg.banks.len() {
            knots.push(1.0);
        }
        while knots.len() < cfg.banks.len() {
            knots.push(1.0);
        }
        knots.truncate(cfg.banks.len());

        let id_bq = Biquad::from_coeffs([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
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
            VarEqFilterType::LowPass => {
                let s = butterworth_sections(fc, 2, false, sr)[0];
                ([s.b0, s.b1, s.b2], [1.0, s.a1, s.a2])
            }
            VarEqFilterType::HighPass => {
                let s = butterworth_sections(fc, 2, true, sr)[0];
                ([s.b0, s.b1, s.b2], [1.0, s.a1, s.a2])
            }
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

    fn process(&mut self, channels: &mut [&mut [f32]], mvsc: f64) {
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
struct StageRoute {
    outputs: Vec<Vec<RouteTap>>,
}

impl StageRoute {
    fn new(cfg: &RouteConfig) -> Self {
        Self {
            outputs: cfg.outputs.clone(),
        }
    }

    fn process(&self, src: &[&[f32]], dst: &mut [&mut [f32]]) -> usize {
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
                    for i in 0..n {
                        dst[oc][i] += sch[i] * g;
                    }
                }
            }
        }
        out_ch
    }
}

#[derive(Debug)]
struct StageMatrix {
    matrix: Vec<Vec<f64>>,
}

impl StageMatrix {
    fn new(cfg: &MatrixConfig) -> Self {
        Self {
            matrix: cfg.matrix.clone(),
        }
    }

    fn process(&self, src: &[&[f32]], dst: &mut [&mut [f32]]) -> usize {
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
struct StageDelay {
    channel_mask: u32,
    delays: Vec<DelayLine>,
}

impl StageDelay {
    fn new(cfg: &DelayConfig, n_ch: usize) -> Self {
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

    fn process(&mut self, channels: &mut [&mut [f32]]) {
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
struct StageGain {
    channel_mask: u32,
    gain_lin: f32,
}

impl StageGain {
    fn new(cfg: &GainConfig) -> Self {
        Self {
            channel_mask: cfg.channel_mask,
            gain_lin: db_to_lin(cfg.gain_db) as f32,
        }
    }

    fn process(&self, channels: &mut [&mut [f32]]) {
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
struct StageBuzz {
    channel_mask: u32,
    delays: Vec<DelayLine>,
}

impl StageBuzz {
    fn new(cfg: &BuzzConfig, n_ch: usize) -> Self {
        Self {
            channel_mask: cfg.channel_mask,
            delays: (0..n_ch)
                .map(|_| DelayLine::new(cfg.delay_samples))
                .collect(),
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]]) {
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
struct StageLowFlow {
    channel_mask: u32,
    delays: Vec<DelayLine>,
}

impl StageLowFlow {
    fn new(cfg: &LowFlowConfig, n_ch: usize) -> Self {
        Self {
            channel_mask: cfg.channel_mask,
            delays: (0..n_ch)
                .map(|_| DelayLine::new(cfg.delay_samples))
                .collect(),
        }
    }

    fn process(&mut self, channels: &mut [&mut [f32]]) {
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

#[derive(Debug)]
enum PipelineBackend {
    Legacy {
        stage01_norm: Option<Stage01Norm>,
        stage02_virt_bass: Option<Stage02VirtBass>,
        stage03_tone1: Option<ToneBank>,
        stage04_xtc: Option<Stage04Xtc>,
        stage05_tone2: Option<ToneBank>,
        stage06_volume_taper: Option<Stage06VolumeTaper>,
        stage07_comp: Option<Stage07Comp>,
        stage08_tone3: Option<ToneBank>,
        stage09_control_freak: Vec<Stage09ControlFreak>,
        stage10_resonance: Vec<Stage10ResonanceComp>,
    },
    Generic {
        stages: Vec<GenericStage>,
    },
}

// ---------------------------------------------------------------------------
// Top-level SpeakerPipeline (Legacy 10-Stage + Generic .dspg Execution)
// ---------------------------------------------------------------------------

/// Complete clean-room macOS speaker pipeline + deterministic SafetyEngine.
#[derive(Debug)]
pub struct SpeakerPipeline {
    input_channels: usize,
    output_channels: usize,
    protection_enabled: bool,
    buf_a: Vec<Vec<f32>>,
    buf_b: Vec<Vec<f32>>,
    backend: PipelineBackend,
    stage10_safety: SafetyEngine,
}

impl SpeakerPipeline {
    pub fn new(cfg: &DeviceConfig) -> Result<Self, ConfigError> {
        cfg.validate()?;
        let sr = cfg.sample_rate_hz as f64;
        let in_ch = cfg.input_channels;
        let out_ch = cfg.output_channels;
        let d = &cfg.dsp;

        let (backend, max_ch) = if d.stages.is_empty() {
            let b = PipelineBackend::Legacy {
                stage01_norm: d.norm.as_ref().map(|c| Stage01Norm::new(c, 2, sr)),
                stage02_virt_bass: d.virt_bass.as_ref().map(|c| Stage02VirtBass::new(c, 2, sr)),
                stage03_tone1: d.tone1.as_ref().map(|c| ToneBank::new(c, 2, sr)),
                stage04_xtc: d.xtc.as_ref().map(Stage04Xtc::new),
                stage05_tone2: d.tone2.as_ref().map(|c| ToneBank::new(c, 2, sr)),
                stage06_volume_taper: d.volume_taper.as_ref().map(Stage06VolumeTaper::new),
                stage07_comp: d
                    .multiband_comp
                    .as_ref()
                    .map(|c| Stage07Comp::new(c, 2, sr)),
                stage08_tone3: d.tone3.as_ref().map(|c| ToneBank::new(c, out_ch, sr)),
                stage09_control_freak: d
                    .control_freak
                    .iter()
                    .map(|c| Stage09ControlFreak::new(c, out_ch, sr))
                    .collect(),
                stage10_resonance: d
                    .resonance_comp
                    .iter()
                    .map(|c| Stage10ResonanceComp::new(c, out_ch))
                    .collect(),
            };
            (b, 2.max(out_ch))
        } else {
            let mut cur_ch = in_ch;
            let mut max_c = in_ch.max(out_ch);
            let mut stages = Vec::with_capacity(d.stages.len());
            for st in &d.stages {
                let gs = match st {
                    DspStageConfig::Route(c) => {
                        cur_ch = c.outputs.len();
                        max_c = max_c.max(cur_ch);
                        GenericStage::Route(StageRoute::new(c))
                    }
                    DspStageConfig::Norm(c) => GenericStage::Norm(Stage01Norm::new(c, cur_ch, sr)),
                    DspStageConfig::VirtBass(c) => {
                        GenericStage::VirtBass(Stage02VirtBass::new(c, cur_ch, sr))
                    }
                    DspStageConfig::ToneBank(c) => {
                        GenericStage::ToneBank(ToneBank::new(c, cur_ch, sr))
                    }
                    DspStageConfig::Xtc(c) => GenericStage::Xtc(Stage04Xtc::new(c)),
                    DspStageConfig::VarEq(c) => {
                        GenericStage::VarEq(StageVarEq::new(c, cur_ch, sr))
                    }
                    DspStageConfig::VolumeTaper(c) => {
                        GenericStage::VolumeTaper(Stage06VolumeTaper::new(c))
                    }
                    DspStageConfig::MbComp(c) => {
                        GenericStage::MbComp(Stage07Comp::new(c, cur_ch, sr))
                    }
                    DspStageConfig::ControlFreak(c) => {
                        GenericStage::ControlFreak(Stage09ControlFreak::new(c, cur_ch, sr))
                    }
                    DspStageConfig::Matrix(c) => {
                        cur_ch = c.matrix.len();
                        max_c = max_c.max(cur_ch);
                        GenericStage::Matrix(StageMatrix::new(c))
                    }
                    DspStageConfig::Delay(c) => {
                        GenericStage::Delay(StageDelay::new(c, cur_ch))
                    }
                    DspStageConfig::Gain(c) => GenericStage::Gain(StageGain::new(c)),
                    DspStageConfig::Buzz(c) => GenericStage::Buzz(StageBuzz::new(c, cur_ch)),
                    DspStageConfig::LowFlow(c) => {
                        GenericStage::LowFlow(StageLowFlow::new(c, cur_ch))
                    }
                    DspStageConfig::LsmResonators { configs } => GenericStage::LsmResonators(
                        configs
                            .iter()
                            .map(|rc| Stage10ResonanceComp::new(rc, cur_ch))
                            .collect(),
                    ),
                };
                stages.push(gs);
            }
            (PipelineBackend::Generic { stages }, max_c)
        };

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
            backend,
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
        // M1 fix: sanitize mvsc before any stage uses it (f64::NAN.clamp returns NaN!).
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

        match &mut self.backend {
            PipelineBackend::Legacy {
                stage01_norm,
                stage02_virt_bass,
                stage03_tone1,
                stage04_xtc,
                stage05_tone2,
                stage06_volume_taper,
                stage07_comp,
                stage08_tone3,
                stage09_control_freak,
                stage10_resonance,
            } => {
                let (first, rest) = self.buf_a.split_at_mut(1);
                let l = &mut first[0][..n];
                let r = &mut rest[0][..n];
                let mut taper_db: Option<f64> = None;

                if let Some(s) = stage01_norm {
                    let mut stereo = [&mut l[..], &mut r[..]];
                    s.process(&mut stereo);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("01_Norm", &[&l[..], &r[..]]);
                }
                if let Some(s) = stage02_virt_bass {
                    let mut stereo = [&mut l[..], &mut r[..]];
                    s.process(&mut stereo);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("02_VirtBass", &[&l[..], &r[..]]);
                }
                if let Some(s) = stage03_tone1 {
                    let mut stereo = [&mut l[..], &mut r[..]];
                    s.process(&mut stereo, mvsc, taper_db);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("03_Tone1", &[&l[..], &r[..]]);
                }
                if let Some(s) = stage04_xtc {
                    s.process(l, r);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("04_XTC", &[&l[..], &r[..]]);
                }
                if let Some(s) = stage05_tone2 {
                    let mut stereo = [&mut l[..], &mut r[..]];
                    s.process(&mut stereo, mvsc, taper_db);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("05_Tone2", &[&l[..], &r[..]]);
                }
                if let Some(s) = stage06_volume_taper {
                    let mut stereo = [&mut l[..], &mut r[..]];
                    taper_db = Some(s.process(&mut stereo, mvsc));
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("06_AUVolumeTaper", &[&l[..], &r[..]]);
                }
                if let Some(s) = stage07_comp {
                    let mut stereo = [&mut l[..], &mut r[..]];
                    s.process(&mut stereo, taper_db);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    cb("07_Comp", &[&l[..], &r[..]]);
                }

                for (c, dst) in out_drivers.iter_mut().enumerate() {
                    let src = if c % 2 == 0 { &l[..] } else { &r[..] };
                    dst.copy_from_slice(src);
                }

                if let Some(s) = stage08_tone3 {
                    s.process(out_drivers, mvsc, taper_db);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    let refs: Vec<&[f32]> = out_drivers.iter().map(|v| &v[..]).collect();
                    cb("08_Tone3", &refs);
                }
                for cf in stage09_control_freak.iter_mut() {
                    cf.process(out_drivers);
                }
                if let Some(cb) = tap.as_deref_mut() {
                    let refs: Vec<&[f32]> = out_drivers.iter().map(|v| &v[..]).collect();
                    cb("09_ControlFreak", &refs);
                }
                let apply_delay = !self.protection_enabled;
                for res in stage10_resonance.iter_mut() {
                    res.process(out_drivers, apply_delay);
                }
            }
            PipelineBackend::Generic { stages } => {
                let mut active_is_a = true;
                let mut cur_ch = self.input_channels;
                let mut taper_db: Option<f64> = None;

                for st in stages.iter_mut() {
                    match st {
                        GenericStage::Route(r) => {
                            let (src_v, dst_v) = if active_is_a {
                                (&self.buf_a, &mut self.buf_b)
                            } else {
                                (&self.buf_b, &mut self.buf_a)
                            };
                            let mut src_refs: [&[f32]; 32] = [&[][..]; 32];
                            for (d, s) in src_refs[..cur_ch].iter_mut().zip(src_v[..cur_ch].iter())
                            {
                                *d = &s[..n];
                            }
                            let next_ch = r.outputs.len();
                            let mut dst_refs: [&mut [f32]; 32] =
                                std::array::from_fn(|_| &mut [][..]);
                            for (d, s) in
                                dst_refs[..next_ch].iter_mut().zip(dst_v[..next_ch].iter_mut())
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
                            for (d, s) in src_refs[..cur_ch].iter_mut().zip(src_v[..cur_ch].iter())
                            {
                                *d = &s[..n];
                            }
                            let next_ch = m.matrix.len();
                            let mut dst_refs: [&mut [f32]; 32] =
                                std::array::from_fn(|_| &mut [][..]);
                            for (d, s) in
                                dst_refs[..next_ch].iter_mut().zip(dst_v[..next_ch].iter_mut())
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
                            let mut ch_refs: [&mut [f32]; 32] =
                                std::array::from_fn(|_| &mut [][..]);
                            for (d, s) in
                                ch_refs[..cur_ch].iter_mut().zip(cur_v[..cur_ch].iter_mut())
                            {
                                *d = &mut s[..n];
                            }
                            let sl = &mut ch_refs[..cur_ch];
                            match in_place {
                                GenericStage::Norm(s) => s.process(sl),
                                GenericStage::VirtBass(s) => s.process(sl),
                                GenericStage::ToneBank(s) => s.process(sl, mvsc, taper_db),
                                GenericStage::Xtc(s) => s.process_planar(sl),
                                GenericStage::VarEq(s) => s.process(sl, mvsc),
                                GenericStage::VolumeTaper(s) => {
                                    taper_db = Some(s.process(sl, mvsc));
                                }
                                GenericStage::MbComp(s) => s.process(sl, taper_db),
                                GenericStage::ControlFreak(s) => s.process(sl),
                                GenericStage::Delay(s) => s.process(sl),
                                GenericStage::Gain(s) => s.process(sl),
                                GenericStage::Buzz(s) => s.process(sl),
                                GenericStage::LowFlow(s) => s.process(sl),
                                GenericStage::LsmResonators(list) => {
                                    let apply_delay = !self.protection_enabled;
                                    for res in list.iter_mut() {
                                        res.process(sl, apply_delay);
                                    }
                                }
                                GenericStage::Route(_) | GenericStage::Matrix(_) => unreachable!(),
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
            }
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
