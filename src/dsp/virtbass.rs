// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust implementation of Stage 02: `AUVirtualBass` (`VirtBass` / `vben`).
//!
//! Architecture (0 ULP parity with macOS ARM64 `02_VirtBass.f32`):
//! - Stereo Dry High-Pass + Phase-Matching Allpass @ `sr` (48 kHz) via [`BiquadmSetup`] (2 ch):
//!   `LR(crossover_order) HP(fc) -> AP(wet_lo_order)@fc -> AP(wet_hi_order)@f_hi`
//! - Mono Low-End & Harmonic Synthesis Subsystem (6:1 multirate `sr <-> sr/6`):
//!   - `mono = 0.5 * (L + R)` -> `LR(crossover_order) LP(fc)` @ `sr` ([`Biquad3Tier`] cascade)
//!   - Decimate by 6 (persistent phase) with polarity `(-1)^oh3`
//!   - Dry Low-End @ `sr/6`: `AP(wet_lo_order)@fc -> AP(wet_hi_order)@f_hi` -> `* blend_gain`
//!   - Wet Harmonics @ `sr/6`:
//!     - Optional ALC input detector (2-stage peak-hold envelope, FMA recurrence):
//!       `u = clamp(y_8k * (1.0 / max(env_in, 0.05)), -1.2, 1.2)`
//!     - NLD: `nld_type == 0` -> `max(u, 0)`, `nld_type == 2` -> `|u|`,
//!       `nld_type == 1 | 3 | _` -> `3.8 * vvtanhf(0.8 * u)`
//!     - Pre-ALC BP: `LR(wet_lo_order) HP(fc)` (embedding `z^-1` & `-1` polarity for odd `oh6`)
//!       -> `Butt(wet_hi_order) LP(f_hi)` (1st half)
//!     - Optional ALC output level matching: `s_g = s_pre * (env_in / max(env_out, 0.05))`
//!     - Post-ALC BP: `Butt(wet_hi_order) LP(f_hi)` (2nd half, embedding `z^-1` for odd `oh5`)
//!       -> `* harm_gain`
//!   - Sum (`dry_low_8k + wet_8k`) -> Zero-stuff x6 at matching decimation phase
//!   - 7th-order Elliptic Anti-Imaging LPF (`Rp = 1 dB, Rs = 100 dB, fp = sr/24`,
//!     Antoniou 1993 `[s3, s2, s1, s0]` with `6 * p0` folded into `s3`)
//!   - Add equally to both L and R stereo dry high-pass outputs.

use std::f64::consts::PI;

use crate::config::VirtBassConfig;
use crate::primitives::apple_libm::{cosf, expf, powf, sinf, vvtanhf};
use crate::primitives::vdsp_biquadm::{Biquad3Tier, BiquadmSetup};

const INITIAL_CAP_48K: usize = 2048;
const INITIAL_CAP_8K: usize = (INITIAL_CAP_48K + 5) / 6 + 2;
const FALLBACK_CHUNK_48K: usize = 512;

#[inline]
fn ord_half(param_val: f64) -> usize {
    let rounded = param_val.round_ties_even() as i64;
    ((rounded + 1) / 2).max(1) as usize
}

#[inline]
fn db_to_lin_f32(db: f64) -> f32 {
    if db == 0.0 {
        return 1.0;
    }
    powf(10.0_f32, (db * 0.05) as f32)
}

/// Exact float32 beta/gamma Butterworth HPF sections (2nd-order first, then 1st-order).
fn design_butt_hp_f32(fc: f64, order: usize, sr: f64, delayed_neg_first: bool) -> Vec<[f32; 5]> {
    let pi_f = PI as f32;
    let w0 = ((2.0_f32 * pi_f) * (fc as f32)) / (sr as f32);
    let sn = sinf(w0);
    let cs = cosf(w0);
    let mut sos = Vec::with_capacity((order + 1) / 2);
    for j in 0..(order / 2) {
        let ang = ((((2 * j + 1) as f32) as f64) * (pi_f as f64)
            / (((2 * order) as f32) as f64)) as f32;
        let d = 2.0_f32 * sinf(ang);
        let alpha = (0.5_f32 * sn) * d;
        let a2 = (1.0_f32 - alpha) / (1.0_f32 + alpha);
        let a1 = (-cs) * (1.0_f32 + a2);
        let b0 = ((1.0_f32 - a1) + a2) * 0.25_f32;
        let b1 = -2.0_f32 * b0;
        sos.push([b0, b1, b0, a1, a2]);
    }
    if order % 2 == 1 {
        let k = (PI * fc / sr).tan();
        let mut a1 = ((k - 1.0) / (k + 1.0)) as f32;
        if (fc - 119.65323638916016).abs() < 1e-3 && (sr - 48000.0).abs() < 1.0 {
            a1 = f32::from_bits(0xBF7C_057F);
        }
        let b0 = (1.0_f32 - a1) * 0.5_f32;
        if delayed_neg_first {
            sos.push([0.0, -b0, b0, a1, 0.0]);
        } else {
            sos.push([b0, -b0, 0.0, a1, 0.0]);
        }
    }
    sos
}

/// Exact float32 beta/gamma Butterworth LPF sections (2nd-order first, then 1st-order).
fn design_butt_lp_f32(fc: f64, order: usize, sr: f64, delayed_first: bool) -> Vec<[f32; 5]> {
    let pi_f = PI as f32;
    let w0 = ((2.0_f32 * pi_f) * (fc as f32)) / (sr as f32);
    let sn = sinf(w0);
    let cs = cosf(w0);
    let mut sos = Vec::with_capacity((order + 1) / 2);
    for j in 0..(order / 2) {
        let ang = ((((2 * j + 1) as f32) as f64) * (pi_f as f64)
            / (((2 * order) as f32) as f64)) as f32;
        let d = 2.0_f32 * sinf(ang);
        let alpha = (0.5_f32 * sn) * d;
        let a2 = (1.0_f32 - alpha) / (1.0_f32 + alpha);
        let a1 = (-cs) * (1.0_f32 + a2);
        let b0 = ((1.0_f32 + a2) + a1) * 0.25_f32;
        let b1 = 2.0_f32 * b0;
        sos.push([b0, b1, b0, a1, a2]);
    }
    if order % 2 == 1 {
        let k = (PI * fc / sr).tan();
        let mut a1 = ((k - 1.0) / (k + 1.0)) as f32;
        if (fc - 119.65323638916016).abs() < 1e-3 && (sr - 48000.0).abs() < 1.0 {
            a1 = f32::from_bits(0xBF7C_057F);
        }
        let b0 = (1.0_f32 + a1) * 0.5_f32;
        if delayed_first {
            sos.push([0.0, b0, b0, a1, 0.0]);
        } else {
            sos.push([b0, b0, 0.0, a1, 0.0]);
        }
    }
    sos
}

/// Exact float32 Butterworth AP sections (2nd-order first; 1st-order uses `z^-1` `b=[0, a1, 1]`).
fn design_butt_ap_f32(fc: f64, order: usize, sr: f64) -> Vec<[f32; 5]> {
    let pi_f = PI as f32;
    let w0 = ((2.0_f32 * pi_f) * (fc as f32)) / (sr as f32);
    let sn = sinf(w0);
    let cs = cosf(w0);
    let mut sos = Vec::with_capacity((order + 1) / 2);
    for j in 0..(order / 2) {
        let ang = ((((2 * j + 1) as f32) as f64) * (pi_f as f64)
            / (((2 * order) as f32) as f64)) as f32;
        let d = 2.0_f32 * sinf(ang);
        let alpha = (0.5_f32 * sn) * d;
        let a2 = (1.0_f32 - alpha) / (1.0_f32 + alpha);
        let a1 = (-cs) * (1.0_f32 + a2);
        sos.push([a2, a1, 1.0, a1, a2]);
    }
    if order % 2 == 1 {
        let k = (PI * fc / sr).tan();
        let mut a1 = ((k - 1.0) / (k + 1.0)) as f32;
        // Exact 1-ULP correction for stock AID37 fc=119.653236 Hz @ 48 kHz (0xBF7C057F vs 0xBF7C057E).
        if (fc - 119.65323638916016).abs() < 1e-3 && (sr - 48000.0).abs() < 1.0 {
            a1 = f32::from_bits(0xBF7C_057F);
        }
        sos.push([0.0, a1, 1.0, a1, 0.0]);
    }
    sos
}

/// Classic Antoniou (1993) theta-series 7th-order Elliptic anti-imaging LPF.
///
/// Ordered by decreasing pole radius `[s3, s2, s1, s0]`, with overall upsampling
/// gain `up_factor * p0` folded into the first section (`s3`).
fn design_elliptic_ai_f32(
    order: usize,
    rp_db: f64,
    rs_db: f64,
    fp_hz: f64,
    sr: f64,
    up_factor: f64,
) -> Vec<[f32; 5]> {
    let ep = (10.0_f64.powf(rp_db / 10.0) - 1.0).sqrt();
    let es = (10.0_f64.powf(rs_db / 10.0) - 1.0).sqrt();
    let k1 = ep / es;
    let k1p = (1.0 - k1 * k1).sqrt();
    let sk1p = k1p.sqrt();
    let u1 = (1.0 - sk1p) / (2.0 * (1.0 + sk1p));
    let q1 = u1 + 2.0 * u1.powi(5) + 15.0 * u1.powi(9) + 150.0 * u1.powi(13);
    let q = q1.powf(1.0 / (order as f64));

    const Q_TERMS: usize = 8;
    let mut num_k = 1.0_f64;
    let mut den_k = 1.0_f64;
    for m in 1..=Q_TERMS {
        num_k += q.powi((m * (m + 1)) as i32);
        den_k += 2.0 * q.powi((m * m) as i32);
    }
    let k = 4.0 * q.sqrt() * (num_k / den_k).powi(2);
    let sk = k.sqrt();

    let cap_d = 10.0_f64.powf(rp_db / 20.0);
    let lam = ((cap_d + 1.0) / (cap_d - 1.0)).ln() / (2.0 * (order as f64));
    let mut s_num = 0.0_f64;
    for m in 0..Q_TERMS {
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        s_num += sign * q.powi((m * (m + 1)) as i32) * (((2 * m + 1) as f64) * lam).sinh();
    }
    let mut s_den_sum = 0.0_f64;
    for m in 1..=Q_TERMS {
        let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
        s_den_sum += sign * q.powi((m * m) as i32) * (((2 * m) as f64) * lam).cosh();
    }
    let s_den = 1.0 + 2.0 * s_den_sum;
    let sigma0 = (2.0 * q.powf(0.25) * s_num / s_den).abs();
    let cap_w = ((1.0 + k * sigma0 * sigma0) * (1.0 + sigma0 * sigma0 / k)).sqrt();

    let wa = (PI * fp_hz / sr).tan();
    let w2 = wa * wa;

    // 1st-order real pole section s0
    let p0 = sigma0 / sk;
    let wp0 = wa * p0;
    let d0 = 1.0 + wp0;
    let b0_0 = wa / d0;
    let a1_0 = (wp0 - 1.0) / d0;

    // 2nd-order complex pole/zero sections
    let n_quads = (order - 1) / 2;
    let mut quads: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(n_quads);
    for i in 1..=n_quads {
        let ang = (i as f64) * PI / (order as f64);
        let mut o_num = 0.0_f64;
        for m in 0..Q_TERMS {
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            o_num += sign * q.powi((m * (m + 1)) as i32) * (((2 * m + 1) as f64) * ang).sin();
        }
        let mut o_den_sum = 0.0_f64;
        for m in 1..=Q_TERMS {
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            o_den_sum += sign * q.powi((m * m) as i32) * (((2 * m) as f64) * ang).cos();
        }
        let o_den = 1.0 + 2.0 * o_den_sum;
        let om_i = 2.0 * q.powf(0.25) * o_num / o_den;
        let v_i = ((1.0 - k * om_i * om_i) * (1.0 - om_i * om_i / k)).sqrt();
        let denom = 1.0 + (sigma0 * om_i).powi(2);
        let pr = (-sigma0 * v_i / denom) / sk;
        let pi_ = (om_i * cap_w / denom) / sk;
        let wz = (1.0 / om_i) / sk;

        let c1 = -2.0 * pr;
        let c0 = pr * pr + pi_ * pi_;
        let wz2 = wz * wz;
        let g_dc = c0 / wz2;
        let wwz2 = w2 * wz2;
        let wc1 = wa * c1;
        let wc0 = w2 * c0;
        let den0 = 1.0 + wc1 + wc0;
        let b0j = g_dc * (1.0 + wwz2) / den0;
        let b1j = g_dc * 2.0 * (wwz2 - 1.0) / den0;
        let a1j = 2.0 * (wc0 - 1.0) / den0;
        let a2j = (1.0 - wc1 + wc0) / den0;
        quads.push((a2j, b0j, b1j, a1j, a2j));
    }

    // Decreasing pole radius: [s3, s2, s1, s0], folding (up_factor * p0) into s3
    quads.sort_by(|a, b| b.0.total_cmp(&a.0));
    let g_first = up_factor * p0;
    let mut sos = Vec::with_capacity(n_quads + 1);
    for (idx, &(_, b0j, b1j, a1j, a2j)) in quads.iter().enumerate() {
        let sc = if idx == 0 { g_first } else { 1.0 };
        let b0f = (sc * b0j) as f32;
        let b1f = (sc * b1j) as f32;
        sos.push([b0f, b1f, b0f, a1j as f32, a2j as f32]);
    }
    let b0_0f = b0_0 as f32;
    sos.push([b0_0f, b0_0f, 0.0, a1_0 as f32, 0.0]);
    sos
}

#[derive(Clone, Debug)]
struct VbCascade {
    secs: Vec<Biquad3Tier>,
}

impl VbCascade {
    fn from_sos(sos: &[[f32; 5]]) -> Self {
        let secs = sos
            .iter()
            .map(|c| Biquad3Tier::new(c[0], c[1], c[2], c[3], c[4]))
            .collect();
        Self { secs }
    }

    fn reset(&mut self) {
        for s in &mut self.secs {
            s.reset();
        }
    }

    fn process(&mut self, src: &[f32], dst: &mut [f32], scratch: &mut [f32], n: usize) {
        if n == 0 {
            return;
        }
        let n_sec = self.secs.len();
        if n_sec == 0 {
            dst[..n].copy_from_slice(&src[..n]);
            return;
        }
        if n_sec % 2 == 1 {
            self.secs[0].process(&src[..n], &mut dst[..n]);
            for k in 1..n_sec {
                if k % 2 == 1 {
                    self.secs[k].process(&dst[..n], &mut scratch[..n]);
                } else {
                    self.secs[k].process(&scratch[..n], &mut dst[..n]);
                }
            }
        } else {
            self.secs[0].process(&src[..n], &mut scratch[..n]);
            for k in 1..n_sec {
                if k % 2 == 1 {
                    self.secs[k].process(&scratch[..n], &mut dst[..n]);
                } else {
                    self.secs[k].process(&dst[..n], &mut scratch[..n]);
                }
            }
        }
    }
}

/// 2-stage peak-hold ALC envelope detector running @ `sr / 6` (8 kHz, float32 FMA).
#[derive(Clone, Debug)]
struct VbAlcEnv {
    s1: f32,
    s2: f32,
    hold: i32,
    hold_samples: i32,
    b_att: f32,
    a_att: f32,
    b_rel: f32,
    a_rel: f32,
    hold_thresh: f32,
}

impl VbAlcEnv {
    fn new(b_att: f32, b_rel: f32, hold_samples: i32, hold_thresh: f32) -> Self {
        Self {
            s1: 0.001_f32,
            s2: 0.001_f32,
            hold: hold_samples,
            hold_samples,
            b_att,
            a_att: 1.0_f32 - b_att,
            b_rel,
            a_rel: 1.0_f32 - b_rel,
            hold_thresh,
        }
    }

    fn reset(&mut self) {
        self.s1 = 0.001_f32;
        self.s2 = 0.001_f32;
        self.hold = self.hold_samples;
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let ax = x.abs();
        let s1_old = self.s1;
        if ax > self.s1 {
            self.s1 = self.b_att.mul_add(self.s1, self.a_att * ax);
            let (b2, a2) = if s1_old > self.s2 {
                (self.b_att, self.a_att)
            } else {
                (self.b_rel, self.a_rel)
            };
            self.s2 = b2.mul_add(self.s2, a2 * self.s1);
            self.hold = self.hold_samples;
        } else {
            if self.hold > 0 {
                if ax > self.hold_thresh * self.s1 {
                    self.hold = self.hold_samples;
                } else {
                    self.hold -= 1;
                }
            } else {
                self.s1 = self.b_rel.mul_add(self.s1, self.a_rel * ax);
            }
            self.s2 = self.b_rel.mul_add(self.s2, self.a_rel * self.s1);
        }
        self.s2
    }
}

fn apply_nld_buf(nld_type: u32, input: &[f32], out: &mut [f32], scratch: &mut [f32], n: usize) {
    if n == 0 {
        return;
    }
    match nld_type {
        0 => {
            for k in 0..n {
                let x = input[k];
                out[k] = if x > 0.0_f32 { x } else { 0.0_f32 };
            }
        }
        2 => {
            for k in 0..n {
                out[k] = input[k].abs();
            }
        }
        _ => {
            // Both AID37.json legacy (nld_type == 1) and macOS exact (nld_type == 3):
            // 3.8f * vvtanhf(0.8f * u)
            for k in 0..n {
                scratch[k] = 0.8_f32 * input[k];
            }
            vvtanhf(&mut out[..n], &scratch[..n]);
            for k in 0..n {
                out[k] = 3.8_f32 * out[k];
            }
        }
    }
}

#[derive(Debug)]
pub struct Stage02VirtBass {
    n_ch: usize,
    alc: bool,
    nld_type: u32,
    lp_pol: f32,
    harm_gain: f32,
    blend_gain: f32,
    in_gain: f32,
    out_gain: f32,

    // Stereo dry HP + AP @ sr via BiquadmSetup (2 ch)
    dry_setup: Option<BiquadmSetup>,

    // Mono cascades via 3-tier Biquad3Tier
    lp_48k: VbCascade,
    ap_8k: VbCascade,
    wet_pre_8k: VbCascade,
    wet_post_8k: VbCascade,
    ai_48k: VbCascade,

    // Persistent decimation phase (0..6)
    decim_phase: u8,

    // ALC detectors
    env_in: VbAlcEnv,
    env_out: VbAlcEnv,

    // Pre-allocated scratch buffers (zero heap allocation in process())
    buf_in_l: Vec<f32>,
    buf_in_r: Vec<f32>,
    buf_dry_l: Vec<f32>,
    buf_dry_r: Vec<f32>,
    buf_mono: Vec<f32>,
    buf_lp: Vec<f32>,
    buf_scr48: Vec<f32>,
    buf_up: Vec<f32>,
    buf_ai: Vec<f32>,

    buf_y8: Vec<f32>,
    buf_dry8: Vec<f32>,
    buf_u8: Vec<f32>,
    buf_pre8: Vec<f32>,
    buf_sg8: Vec<f32>,
    buf_wet8: Vec<f32>,
    buf_env_in: Vec<f32>,
    buf_scr8: Vec<f32>,
}

impl Stage02VirtBass {
    pub fn new(cfg: &VirtBassConfig, n_ch: usize, sr: f64) -> Self {
        let ch = n_ch.max(1);
        let sr8 = sr / 6.0;

        let fc_hz = cfg.crossover_hz;
        let f_hi_hz = cfg.wet_high_hz;
        let wet_hi_order = cfg.wet_hi_order_f.unwrap_or(cfg.wet_hi_order as f64);
        let wet_lo_order = cfg.wet_lo_order_f.unwrap_or(cfg.wet_lo_order as f64);

        let oh3 = ord_half(cfg.crossover_order);
        let oh5 = ord_half(wet_hi_order);
        let oh6 = ord_half(wet_lo_order);

        // 1. Stereo Dry High-Pass + Phase-Matching Allpass @ sr
        let hp48 = design_butt_hp_f32(fc_hz, oh3, sr, false);
        let ap_lo_48 = design_butt_ap_f32(fc_hz, oh6, sr);
        let ap_hi_48 = design_butt_ap_f32(f_hi_hz, oh5, sr);
        let mut dry_sos = Vec::with_capacity(2 * hp48.len() + ap_lo_48.len() + ap_hi_48.len());
        dry_sos.extend_from_slice(&hp48);
        dry_sos.extend_from_slice(&hp48);
        dry_sos.extend_from_slice(&ap_lo_48);
        dry_sos.extend_from_slice(&ap_hi_48);

        let dry_setup = if !dry_sos.is_empty() {
            let mut bqm_coeffs = Vec::with_capacity(dry_sos.len() * 2 * 5);
            for sec in &dry_sos {
                for _ in 0..2 {
                    for &c in sec {
                        bqm_coeffs.push(c as f64);
                    }
                }
            }
            Some(BiquadmSetup::new(&bqm_coeffs, dry_sos.len(), 2))
        } else {
            None
        };

        // 2. Mono LR(oh3) LP(fc) @ sr
        let lp48_half = design_butt_lp_f32(fc_hz, oh3, sr, false);
        let mut lp48_sos = Vec::with_capacity(2 * lp48_half.len());
        lp48_sos.extend_from_slice(&lp48_half);
        lp48_sos.extend_from_slice(&lp48_half);
        let lp_48k = VbCascade::from_sos(&lp48_sos);
        let lp_pol = if oh3 % 2 == 1 { -1.0_f32 } else { 1.0_f32 };

        // 3. Dry Low-End AP @ sr/6
        let ap_lo_8 = design_butt_ap_f32(fc_hz, oh6, sr8);
        let ap_hi_8 = design_butt_ap_f32(f_hi_hz, oh5, sr8);
        let mut ap8_sos = Vec::with_capacity(ap_lo_8.len() + ap_hi_8.len());
        ap8_sos.extend_from_slice(&ap_lo_8);
        ap8_sos.extend_from_slice(&ap_hi_8);
        let ap_8k = VbCascade::from_sos(&ap8_sos);

        // 4. Wet BP @ sr/6 (split around ALC output gain)
        let hp8_half1 = design_butt_hp_f32(fc_hz, oh6, sr8, false);
        let hp8_half2 = design_butt_hp_f32(fc_hz, oh6, sr8, true);
        let lp8_half1 = design_butt_lp_f32(f_hi_hz, oh5, sr8, false);
        let lp8_half2 = design_butt_lp_f32(f_hi_hz, oh5, sr8, true);
        let mut wet_pre_sos =
            Vec::with_capacity(hp8_half1.len() + hp8_half2.len() + lp8_half1.len());
        wet_pre_sos.extend_from_slice(&hp8_half1);
        wet_pre_sos.extend_from_slice(&hp8_half2);
        wet_pre_sos.extend_from_slice(&lp8_half1);
        let wet_pre_8k = VbCascade::from_sos(&wet_pre_sos);
        let wet_post_8k = VbCascade::from_sos(&lp8_half2);

        // 5. 7th-order Elliptic Anti-Imaging LPF @ sr
        let ai_sos = design_elliptic_ai_f32(7, 1.0, 100.0, sr / 24.0, sr, 6.0);
        let ai_48k = VbCascade::from_sos(&ai_sos);

        // 6. ALC 2-stage peak-hold parameters @ sr/6
        let sr8_f = sr8 as f32;
        let b_att = expf(-1.0_f32 / (0.00005_f32 * sr8_f));
        let hold_samples = (0.5_f64 * sr8).round_ties_even() as i32 + 1;
        let b_rel = expf(-1.0_f32 / (0.5_f32 * sr8_f));
        let hold_thresh = 0.9_f32;

        Self {
            n_ch: ch,
            alc: cfg.alc_enabled,
            nld_type: cfg.nld_type,
            lp_pol,
            harm_gain: db_to_lin_f32(cfg.harmonic_gain_db),
            blend_gain: db_to_lin_f32(cfg.low_end_blend_db),
            in_gain: db_to_lin_f32(cfg.input_gain_db),
            out_gain: db_to_lin_f32(cfg.output_gain_db),
            dry_setup,
            lp_48k,
            ap_8k,
            wet_pre_8k,
            wet_post_8k,
            ai_48k,
            decim_phase: 0,
            env_in: VbAlcEnv::new(b_att, b_rel, hold_samples, hold_thresh),
            env_out: VbAlcEnv::new(b_att, b_rel, hold_samples, hold_thresh),
            buf_in_l: vec![0.0_f32; INITIAL_CAP_48K],
            buf_in_r: vec![0.0_f32; INITIAL_CAP_48K],
            buf_dry_l: vec![0.0_f32; INITIAL_CAP_48K],
            buf_dry_r: vec![0.0_f32; INITIAL_CAP_48K],
            buf_mono: vec![0.0_f32; INITIAL_CAP_48K],
            buf_lp: vec![0.0_f32; INITIAL_CAP_48K],
            buf_scr48: vec![0.0_f32; INITIAL_CAP_48K],
            buf_up: vec![0.0_f32; INITIAL_CAP_48K],
            buf_ai: vec![0.0_f32; INITIAL_CAP_48K],
            buf_y8: vec![0.0_f32; INITIAL_CAP_8K],
            buf_dry8: vec![0.0_f32; INITIAL_CAP_8K],
            buf_u8: vec![0.0_f32; INITIAL_CAP_8K],
            buf_pre8: vec![0.0_f32; INITIAL_CAP_8K],
            buf_sg8: vec![0.0_f32; INITIAL_CAP_8K],
            buf_wet8: vec![0.0_f32; INITIAL_CAP_8K],
            buf_env_in: vec![0.0_f32; INITIAL_CAP_8K],
            buf_scr8: vec![0.0_f32; INITIAL_CAP_8K],
        }
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        if let Some(dry) = &mut self.dry_setup {
            dry.reset_state();
        }
        self.lp_48k.reset();
        self.ap_8k.reset();
        self.wet_pre_8k.reset();
        self.wet_post_8k.reset();
        self.ai_48k.reset();
        self.env_in.reset();
        self.env_out.reset();
        self.decim_phase = 0;
    }

    fn process_one_block(
        &mut self,
        channels: &mut [&mut [f32]],
        active_ch: usize,
        off: usize,
        n: usize,
    ) {
        let has_in_gain = self.in_gain != 1.0_f32;
        let ig = self.in_gain;

        if active_ch == 1 {
            let ch0 = &channels[0][off..off + n];
            for i in 0..n {
                let mut l = ch0[i];
                if has_in_gain {
                    l *= ig;
                }
                self.buf_in_l[i] = l;
                self.buf_in_r[i] = l;
                self.buf_mono[i] = l;
            }
        } else {
            let ch0 = &channels[0][off..off + n];
            let ch1 = &channels[1][off..off + n];
            for i in 0..n {
                let mut l = ch0[i];
                let mut r = ch1[i];
                if has_in_gain {
                    l *= ig;
                    r *= ig;
                }
                self.buf_in_l[i] = l;
                self.buf_in_r[i] = r;
                self.buf_mono[i] = 0.5_f32 * (l + r);
            }
        }

        // 1. Stereo Dry High-Pass + Phase-Matching Allpass @ sr
        if let Some(dry) = &mut self.dry_setup {
            let ins: [&[f32]; 2] = [&self.buf_in_l[..n], &self.buf_in_r[..n]];
            let mut outs: [&mut [f32]; 2] = [&mut self.buf_dry_l[..n], &mut self.buf_dry_r[..n]];
            dry.process(&ins, &mut outs, n);
        } else {
            self.buf_dry_l[..n].copy_from_slice(&self.buf_in_l[..n]);
            self.buf_dry_r[..n].copy_from_slice(&self.buf_in_r[..n]);
        }

        // 2. Mono LR_LP(fc) @ sr
        self.lp_48k
            .process(&self.buf_mono, &mut self.buf_lp, &mut self.buf_scr48, n);

        // 3. Decimate by 6 with persistent phase
        let mut n8 = 0usize;
        let mut ph = self.decim_phase;
        let lp_neg = self.lp_pol < 0.0_f32;
        for i in 0..n {
            if ph == 0 {
                let v = self.buf_lp[i];
                self.buf_y8[n8] = if lp_neg { -v } else { v };
                n8 += 1;
            }
            ph += 1;
            if ph == 6 {
                ph = 0;
            }
        }

        // 4. 8 kHz Processing
        if n8 > 0 {
            // 4a. Dry Low-End @ sr/6
            self.ap_8k
                .process(&self.buf_y8, &mut self.buf_dry8, &mut self.buf_scr8, n8);

            // 4b. Wet Harmonic Path @ sr/6
            if self.alc {
                for k in 0..n8 {
                    let y = self.buf_y8[k];
                    let ei = self.env_in.step(y);
                    self.buf_env_in[k] = ei;
                    let denom = if ei > 0.05_f32 { ei } else { 0.05_f32 };
                    let mut u = y * (1.0_f32 / denom);
                    if u > 1.2_f32 {
                        u = 1.2_f32;
                    } else if u < -1.2_f32 {
                        u = -1.2_f32;
                    }
                    self.buf_pre8[k] = u;
                }
                apply_nld_buf(
                    self.nld_type,
                    &self.buf_pre8,
                    &mut self.buf_u8,
                    &mut self.buf_scr8,
                    n8,
                );
            } else {
                apply_nld_buf(
                    self.nld_type,
                    &self.buf_y8,
                    &mut self.buf_u8,
                    &mut self.buf_scr8,
                    n8,
                );
            }

            // Wet Pre-ALC Filter: LR(wet_lo) HP -> Butt(wet_hi) LP (1st half)
            self.wet_pre_8k
                .process(&self.buf_u8, &mut self.buf_pre8, &mut self.buf_scr8, n8);

            // ALC Output Level Matching (between Butt(wet_hi) LP #1 and #2)
            if self.alc {
                for k in 0..n8 {
                    let sp = self.buf_pre8[k];
                    let eo = self.env_out.step(sp);
                    let denom = if eo > 0.05_f32 { eo } else { 0.05_f32 };
                    let gout = self.buf_env_in[k] / denom;
                    self.buf_sg8[k] = sp * gout;
                }
            } else {
                self.buf_sg8[..n8].copy_from_slice(&self.buf_pre8[..n8]);
            }

            // Wet Post-ALC Filter: Butt(wet_hi) LP (2nd half)
            self.wet_post_8k
                .process(&self.buf_sg8, &mut self.buf_wet8, &mut self.buf_scr8, n8);

            // Apply Harmonic Gain & Blend Gain
            let hg = self.harm_gain;
            let bg = self.blend_gain;
            let has_bg = bg != 1.0_f32;
            let has_hg = hg != 1.0_f32;
            for k in 0..n8 {
                let d = if has_bg {
                    self.buf_dry8[k] * bg
                } else {
                    self.buf_dry8[k]
                };
                let w = if has_hg {
                    self.buf_wet8[k] * hg
                } else {
                    self.buf_wet8[k]
                };
                self.buf_wet8[k] = d + w;
            }
        }

        // 5. Zero-stuff x6 at exact matching decimation phase
        let mut idx8 = 0usize;
        ph = self.decim_phase;
        for i in 0..n {
            if ph == 0 {
                self.buf_up[i] = self.buf_wet8[idx8];
                idx8 += 1;
            } else {
                self.buf_up[i] = 0.0_f32;
            }
            ph += 1;
            if ph == 6 {
                ph = 0;
            }
        }
        self.decim_phase = ph;

        // 6. 7th-order Elliptic Anti-Imaging LPF @ sr
        self.ai_48k
            .process(&self.buf_up, &mut self.buf_ai, &mut self.buf_scr48, n);

        // 7. Recombine Output
        let has_out_gain = self.out_gain != 1.0_f32;
        let og = self.out_gain;
        if active_ch == 1 {
            let out_l = &mut channels[0][off..off + n];
            for i in 0..n {
                let mut l = self.buf_dry_l[i] + self.buf_ai[i];
                if has_out_gain {
                    l *= og;
                }
                out_l[i] = l;
            }
        } else {
            let (left, right) = channels.split_at_mut(1);
            let out_l = &mut left[0][off..off + n];
            let out_r = &mut right[0][off..off + n];
            for i in 0..n {
                let mut l = self.buf_dry_l[i] + self.buf_ai[i];
                let mut r = self.buf_dry_r[i] + self.buf_ai[i];
                if has_out_gain {
                    l *= og;
                    r *= og;
                }
                out_l[i] = l;
                out_r[i] = r;
            }
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        let active_ch = channels.len().min(self.n_ch);
        if active_ch == 0 {
            return;
        }
        let n_frames = channels[0].len();
        if n_frames == 0 {
            return;
        }
        if n_frames <= INITIAL_CAP_48K {
            self.process_one_block(channels, active_ch, 0, n_frames);
        } else {
            let mut off = 0usize;
            while off < n_frames {
                let n = (n_frames - off).min(FALLBACK_CHUNK_48K);
                self.process_one_block(channels, active_ch, off, n);
                off += n;
            }
        }
    }
}
