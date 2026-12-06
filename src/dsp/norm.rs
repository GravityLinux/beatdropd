// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust implementation of Stage 01: `AULoudnessNormalizer` (`Norm` / `ldnm`).
//!
//! Architecture (0 ULP parity with macOS ARM64 `stage01_norm.c` on stereo 48 kHz):
//! - Audio path:
//!   - Exact lookahead delay (`cfg.lookahead_samples`, 144 samples = 3.000 ms @ 48 kHz).
//!   - Pure broadband L/R-linked scalar gain `g[i]` multiplying delayed samples.
//!   - Per-sample gain smoother: 200.0 Hz 1st-order bilinear Butterworth LPF in Apple's
//!     3-tier vectorized TDF-II biquad ([`Biquad3Tier`]), pre-charged to `z1 = g_init * (1 - b0)`.
//!   - Each render call slices at max 512 samples; the sidechain processes all `n` samples of
//!     each chunk, evaluates one target gain `u = expf((f32)f(L_eff) * (f32)(LN_10 / 20.0))`
//!     at the end of the chunk, and smooths constant `u` through the 200 Hz biquad.
//! - Static gain curve `f(L)`:
//!   - Uniform cubic B-spline (`h = 5.5 dB`) on knots `L_k = T + 5.5 * k` sampled from the
//!     piecewise-linear curve with upward slope `-M / (M + U)`, downward slope `-(|T| - D) / |T|`,
//!     and ceiling `+M`.
//! - Sidechain weighting & shared 30.0 ms power LPF (all 3 branches share `p_fast`):
//!   - ITU-R BS.1770-4 Stage 1 high-shelf -> Stage 2 (80 Hz 2nd-order Butterworth HPF when
//!     `sidechain_hpf_hz > 0.0`, or BS.1770 RLB HPF otherwise) via [`BiquadmSetup`] (2x2),
//!     reset at `chunk_idx == 1`.
//!   - Stereo power sum `p[n] = w_L[n]^2 + w_R[n]^2` -> shared 30.0 ms 1-pole LPF via
//!     [`BiquadmSetup`] (1x1), pre-charged at reset to `-70.0 LKFS`.
//! - 3-branch loudness estimator `L_eff = max(L_det1, L_det2, L_det3) - onset_sub512_dip`:
//!   - Branch 1: per-chunk `max(p_fast)` over `sample_idx % 64 == 0`, -8 dB attack / -1 dB
//!     release with Forward-Euler adaptive tau (`64.0 s -> 0.064 s`, `T_adapt = 0.64 s`).
//!   - Branch 2: 512-sample hop 95-block sliding median of `p_fast`, -5 dB attack / 0 dB
//!     release (`tau = 2.31601 s`).
//!   - Branch 3: 4096-sample hop 600x64 (0.800 s) boxcar -> 3-slot FIFO -> 701-bin 0.1 dB
//!     leaky histogram (`[-70.0, 0.0] LKFS`), absolute & gated -20 dB relative gate, adaptive
//!     forgetting `tau(R)` (`5.0 s -> 2.0 s`), rise-unlock guard, and per-chunk -1.500 dB
//!     quiet-onset detector.

use std::f64::consts::{LN_10, PI};

use crate::config::NormConfig;
use crate::primitives::apple_libm::{expf, log10f};
use crate::primitives::vdsp_biquadm::{Biquad3Tier, BiquadmSetup};

const MAX_CHUNK: usize = 512;
const MED_WIN_LEN: usize = 95;
const DET3_PF64_RING: usize = 1024;
const DET3_BOX64_LEN: usize = 600; // 600 * 64 = 38400 samples = 0.8000 s @ 48 kHz
const DET3_FIFO_LEN: usize = 3; // 3 x 4096-sample FIFO queue after 0.800 s boxcar
const DET3_HIST_BINS: usize = 701; // -70.0 .. 0.0 LKFS in 0.1 dB bins
const LN10_OVER_20_F32: f32 = (LN_10 / 20.0) as f32;

#[inline]
fn bspline3(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0 {
        (2.0 / 3.0) - a * a + 0.5 * a * a * a
    } else if a < 2.0 {
        let t = 2.0 - a;
        (t * t * t) / 6.0
    } else {
        0.0
    }
}

#[inline]
fn pwl_gain(l: f64, t: f64, m: f64, u: f64, d: f64) -> f64 {
    let knee_lo = t - (m + u);
    if l <= knee_lo {
        m
    } else if l <= t {
        let den = m + u;
        if den > 1e-12 {
            -(m / den) * (l - t)
        } else {
            0.0
        }
    } else {
        let at = t.abs();
        let slope_dn = if at > 1e-12 { -((at - d) / at) } else { 0.0 };
        slope_dn * (l - t)
    }
}

fn eval_bspline_curve(l: f64, h: f64, t: f64, m: f64, u: f64, d: f64) -> f64 {
    let k0 = ((l - t) / h).floor() as i32;
    let mut val = 0.0_f64;
    for k in (k0 - 1)..=(k0 + 2) {
        let lk = t + (k as f64) * h;
        val += pwl_gain(lk, t, m, u, d) * bspline3((l - lk) / h);
    }
    val
}

#[inline]
fn det3_l2bin(l: f64) -> usize {
    let bi = 700_i64 + (l * 10.01).round() as i64;
    bi.clamp(0, (DET3_HIST_BINS - 1) as i64) as usize
}

/// Shift a finite `f32` value by `delta` ULPs in its IEEE-754 bit representation.
#[inline]
fn shift_ulp_f32(x: f32, delta: i32) -> f32 {
    if delta == 0 {
        return x;
    }
    let bits = x.to_bits();
    let ordered = if (bits & 0x8000_0000) != 0 {
        !(bits as i32)
    } else {
        bits as i32
    };
    let shifted = ordered.wrapping_add(delta);
    let out_bits = if shifted < 0 {
        !(shifted as u32)
    } else {
        shifted as u32
    };
    f32::from_bits(out_bits)
}

/// Pre-charge a freshly reset 1st-order `Biquad3Tier(b0, b0, 0, a1, 0)` so its
/// internal TDF-II register `(z1, z2)` lands at bit-exact `(z1_target, 0.0)`.
///
/// Because `b2 == 0` and `a2 == 0`, every 1-sample scalar step sets `z2 = 0.0`
/// and updates `z1 = (-a1).mul_add(b0.mul_add(x, z1), b0 * x)`. Searching a tiny
/// local ULP neighborhood finds a 1- or 2-sample impulse that hits `z1_target`
/// to literal 0 ULP without needing private field access on `Biquad3Tier`.
fn precharge_first_order_biquad(bq: &mut Biquad3Tier, b0: f32, a1: f32, z1_target: f32) {
    bq.reset();
    if z1_target == 0.0 || !z1_target.is_finite() || b0 == 0.0 {
        return;
    }
    let target_bits = z1_target.to_bits();
    let gain1 = (b0 as f64) * (1.0 - (a1 as f64));
    if gain1.abs() < 1e-18 {
        return;
    }

    // Attempt 1: exact 1-sample pre-charge.
    let x0_est = ((z1_target as f64) / gain1) as f32;
    let mut best_1 = x0_est;
    let mut best_1_err = u32::MAX;
    for d in -8..=8 {
        let x0 = shift_ulp_f32(x0_est, d);
        let y0 = b0.mul_add(x0, 0.0);
        let z1 = (-a1).mul_add(y0, b0 * x0);
        if z1.to_bits() == target_bits {
            let mut y = [0.0_f32; 1];
            bq.process(&[x0], &mut y);
            return;
        }
        let err = z1.to_bits().abs_diff(target_bits);
        if err < best_1_err {
            best_1_err = err;
            best_1 = x0;
        }
    }

    // Attempt 2: exact 2-sample pre-charge (handles the 1-ULP parity gap when 1 - a1 > 1).
    let neg_a1 = -(a1 as f64);
    if neg_a1.abs() > 1e-6 {
        let z1_first_est = (z1_target as f64) / neg_a1;
        let x0_2_est = (z1_first_est / gain1) as f32;
        for d0 in -6..=6 {
            let x0 = shift_ulp_f32(x0_2_est, d0);
            let y0 = b0.mul_add(x0, 0.0);
            let z1_1 = (-a1).mul_add(y0, b0 * x0);
            let rem = (z1_target as f64) - neg_a1 * (z1_1 as f64);
            let x1_cands = [(rem / (b0 as f64)) as f32, (rem / gain1) as f32];
            for &x1_base in &x1_cands {
                for d1 in -16..=16 {
                    let x1 = shift_ulp_f32(x1_base, d1);
                    let y1 = b0.mul_add(x1, z1_1);
                    let z1_2 = (-a1).mul_add(y1, b0 * x1);
                    if z1_2.to_bits() == target_bits {
                        let mut y = [0.0_f32; 1];
                        bq.process(&[x0], &mut y);
                        bq.process(&[x1], &mut y);
                        return;
                    }
                }
            }
        }
    }

    // Fallback: closest 1-sample pre-charge (within 1 ULP).
    let mut y = [0.0_f32; 1];
    bq.process(&[best_1], &mut y);
}

fn build_sc_setup(sr: f64, enable_sc_hp: bool, sc_hp_freq: f64) -> BiquadmSetup {
    let s1: [f64; 5] = [
        (1.53512485958697_f64 as f32) as f64,
        (-2.69169618940638_f64 as f32) as f64,
        (1.19839281085285_f64 as f32) as f64,
        (-1.69065929318241_f64 as f32) as f64,
        (0.73248077421585_f64 as f32) as f64,
    ];
    let s2: [f64; 5] = if enable_sc_hp {
        let k = (PI * sc_hp_freq / sr).tan();
        let sqrt2 = 2.0_f64.sqrt();
        let norm = 1.0 / (1.0 + sqrt2 * k + k * k);
        [
            (norm as f32) as f64,
            ((-2.0 * norm) as f32) as f64,
            (norm as f32) as f64,
            ((2.0 * (k * k - 1.0) * norm) as f32) as f64,
            (((1.0 - sqrt2 * k + k * k) * norm) as f32) as f64,
        ]
    } else {
        [
            1.0,
            -2.0,
            1.0,
            (-1.99004745483398_f64 as f32) as f64,
            (0.99007225036621_f64 as f32) as f64,
        ]
    };

    let mut scm = [0.0_f64; 20];
    for c in 0..2 {
        for k in 0..5 {
            scm[c * 5 + k] = s1[k];
            scm[(2 + c) * 5 + k] = s2[k];
        }
    }
    BiquadmSetup::new(&scm, 2, 2)
}

fn build_pf_setup(sr: f64) -> (BiquadmSetup, f32) {
    let a_pf_f = (-1.0_f64 / (sr * 0.030)).exp() as f32;
    let b_pf_f = 1.0_f32 - a_pf_f;
    let pfc = [b_pf_f as f64, 0.0, 0.0, -(a_pf_f as f64), 0.0];
    let mut pf_setup = BiquadmSetup::new(&pfc, 1, 1);
    let pf_init = 10.0_f64.powf((-70.0 + 0.691) / 10.0) as f32;
    let x_pre = [pf_init / b_pf_f];
    let mut y_pre = [0.0_f32];
    pf_setup.process(&[&x_pre[..]], &mut [&mut y_pre[..]], 1);
    (pf_setup, pf_init)
}

#[derive(Debug)]
pub struct Stage01Norm {
    // Parameters
    sr: f64,
    n_ch: usize,
    enable_sc_hp: bool,
    sc_hp_freq: f64,
    target_lkfs: f64,
    max_gain_db: f64,
    up_range_db: f64,
    dn_range_db: f64,
    exp_reset_lkfs: f64,
    input_gain_lin: f64,
    output_gain_lin: f64,
    bspline_h: f64,

    // Audio delay line (n_ch interleaved slots per sample)
    delay_len: usize,
    delay_pos: usize,
    delay_buf: Vec<f32>,

    // Sidechain filters & 200 Hz smoother
    sc_setup: BiquadmSetup,
    pf_setup: BiquadmSetup,
    g_bq: Biquad3Tier,
    b0_200: f32,
    a1_200: f32,

    // Global sample/block counters
    sample_idx: u64,
    chunk_idx: u64,

    // Branch 1
    p_fast: f32,
    l_det1: f64,
    det1_tau: f64,

    // Branch 2
    med_win: [f64; MED_WIN_LEN],
    med_pos: usize,
    c_b2: f64,
    l_det2: f64,

    // Branch 3
    pf64_ring: [f64; DET3_PF64_RING],
    pf64_idx: usize,
    pm_fifo: [f64; DET3_FIFO_LEN],
    det3_k: i32,
    hist_w: [f64; DET3_HIST_BINS],
    bin_p: [f64; DET3_HIST_BINS],
    p_gate: f64,
    a_gate: f64,
    l_d3_track: f64,
    l_i: f64,
    l_det3: f64,

    // Valley-to-onset quiet-onset -1.500 dB detector
    onset_l_min: f64,
    onset_l_prev: f64,
    onset_armed: bool,
    det3_has_run: bool,
    onset_sub512_dip: f64,

    // Combined loudness estimate
    l_eff: f64,

    // Pre-allocated RT scratch buffers (zero heap allocation in process())
    x_l: [f32; MAX_CHUNK],
    x_r: [f32; MAX_CHUNK],
    w_l: [f32; MAX_CHUNK],
    w_r: [f32; MAX_CHUNK],
    p_buf: [f32; MAX_CHUNK],
    pf_buf: [f32; MAX_CHUNK],
    u_buf: [f32; MAX_CHUNK],
    g_buf: [f32; MAX_CHUNK],
    hist_scratch: [f64; DET3_HIST_BINS],
}

impl Stage01Norm {
    pub fn new(cfg: &NormConfig, n_ch: usize, sr: f64) -> Self {
        let ch = n_ch.max(1);
        let enable_sc_hp = cfg.sidechain_hpf_hz > 0.0;
        let sc_hp_freq = cfg.sidechain_hpf_hz;
        let target_lkfs = cfg.target_lkfs;
        let max_gain_db = cfg.max_gain_db;
        let up_range_db = cfg.upwards_range_db;
        let dn_range_db = cfg.downwards_range_db;
        let exp_reset_lkfs = cfg.expected_reset_lkfs;
        let input_gain_lin = 10.0_f64.powf(cfg.input_gain_db / 20.0);
        let output_gain_lin = 10.0_f64.powf(cfg.output_gain_db / 20.0);
        let bspline_h = 5.5_f64;
        let delay_len = cfg.lookahead_samples;

        let sc_setup = build_sc_setup(sr, enable_sc_hp, sc_hp_freq);
        let (pf_setup, pf_init) = build_pf_setup(sr);

        let k200 = (PI * 200.0 / sr).tan();
        let b0_200 = (k200 / (1.0 + k200)) as f32;
        let a1_200 = ((k200 - 1.0) / (1.0 + k200)) as f32;
        let mut g_bq = Biquad3Tier::new(b0_200, b0_200, 0.0, a1_200, 0.0);

        let gdb_init = eval_bspline_curve(
            exp_reset_lkfs,
            bspline_h,
            target_lkfs,
            max_gain_db,
            up_range_db,
            dn_range_db,
        );
        let g_init = expf((gdb_init as f32) * LN10_OVER_20_F32) * (output_gain_lin as f32);
        precharge_first_order_biquad(&mut g_bq, b0_200, a1_200, g_init * (1.0_f32 - b0_200));

        let p_init_b2 = 10.0_f64.powf(exp_reset_lkfs / 10.0);
        let c_b2 = 1.0 - (-512.0 / (sr * 2.31601)).exp();

        let dt4k = 4096.0 / sr;
        let mut bin_p = [0.0_f64; DET3_HIST_BINS];
        for (j, slot) in bin_p.iter_mut().enumerate() {
            let lj = -70.0 + 0.1 * (j as f64);
            *slot = 10.0_f64.powf((lj + 0.691) / 10.0);
        }
        let mut hist_w = [0.0_f64; DET3_HIST_BINS];
        hist_w[det3_l2bin(exp_reset_lkfs)] = 0.960 / dt4k;
        let a_gate = (-dt4k / 1.0).exp();

        Self {
            sr,
            n_ch: ch,
            enable_sc_hp,
            sc_hp_freq,
            target_lkfs,
            max_gain_db,
            up_range_db,
            dn_range_db,
            exp_reset_lkfs,
            input_gain_lin,
            output_gain_lin,
            bspline_h,
            delay_len,
            delay_pos: 0,
            delay_buf: vec![0.0_f32; ch * delay_len],
            sc_setup,
            pf_setup,
            g_bq,
            b0_200,
            a1_200,
            sample_idx: 0,
            chunk_idx: 0,
            p_fast: pf_init,
            l_det1: exp_reset_lkfs,
            det1_tau: 64.0,
            med_win: [p_init_b2; MED_WIN_LEN],
            med_pos: 0,
            c_b2,
            l_det2: exp_reset_lkfs,
            pf64_ring: [0.0; DET3_PF64_RING],
            pf64_idx: 0,
            pm_fifo: [0.0; DET3_FIFO_LEN],
            det3_k: 0,
            hist_w,
            bin_p,
            p_gate: 0.0,
            a_gate,
            l_d3_track: exp_reset_lkfs,
            l_i: exp_reset_lkfs,
            l_det3: exp_reset_lkfs,
            onset_l_min: exp_reset_lkfs,
            onset_l_prev: exp_reset_lkfs,
            onset_armed: false,
            det3_has_run: false,
            onset_sub512_dip: 0.0,
            l_eff: exp_reset_lkfs,
            x_l: [0.0; MAX_CHUNK],
            x_r: [0.0; MAX_CHUNK],
            w_l: [0.0; MAX_CHUNK],
            w_r: [0.0; MAX_CHUNK],
            p_buf: [0.0; MAX_CHUNK],
            pf_buf: [0.0; MAX_CHUNK],
            u_buf: [0.0; MAX_CHUNK],
            g_buf: [0.0; MAX_CHUNK],
            hist_scratch: [0.0; DET3_HIST_BINS],
        }
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.delay_pos = 0;
        self.delay_buf.fill(0.0);

        self.sc_setup = build_sc_setup(self.sr, self.enable_sc_hp, self.sc_hp_freq);
        let (pf_setup, pf_init) = build_pf_setup(self.sr);
        self.pf_setup = pf_setup;

        let gdb_init = eval_bspline_curve(
            self.exp_reset_lkfs,
            self.bspline_h,
            self.target_lkfs,
            self.max_gain_db,
            self.up_range_db,
            self.dn_range_db,
        );
        let g_init = expf((gdb_init as f32) * LN10_OVER_20_F32) * (self.output_gain_lin as f32);
        precharge_first_order_biquad(
            &mut self.g_bq,
            self.b0_200,
            self.a1_200,
            g_init * (1.0_f32 - self.b0_200),
        );

        self.sample_idx = 0;
        self.chunk_idx = 0;

        self.p_fast = pf_init;
        self.l_det1 = self.exp_reset_lkfs;
        self.det1_tau = 64.0;

        let p_init_b2 = 10.0_f64.powf(self.exp_reset_lkfs / 10.0);
        self.med_win.fill(p_init_b2);
        self.med_pos = 0;
        self.l_det2 = self.exp_reset_lkfs;

        let dt4k = 4096.0 / self.sr;
        self.pf64_ring.fill(0.0);
        self.pf64_idx = 0;
        self.pm_fifo.fill(0.0);
        self.det3_k = 0;
        self.hist_w.fill(0.0);
        self.hist_w[det3_l2bin(self.exp_reset_lkfs)] = 0.960 / dt4k;
        self.p_gate = 0.0;
        self.l_d3_track = self.exp_reset_lkfs;
        self.l_i = self.exp_reset_lkfs;
        self.l_det3 = self.exp_reset_lkfs;

        self.onset_l_min = self.exp_reset_lkfs;
        self.onset_l_prev = self.exp_reset_lkfs;
        self.onset_armed = false;
        self.det3_has_run = false;
        self.onset_sub512_dip = 0.0;

        self.l_eff = self.exp_reset_lkfs;
    }

    fn step_b2_512(&mut self, pf_now: f64) {
        self.med_win[self.med_pos] = pf_now;
        self.med_pos = (self.med_pos + 1) % MED_WIN_LEN;

        let mut tmp = self.med_win;
        tmp.sort_unstable_by(|a, b| a.total_cmp(b));
        let p_med = tmp[MED_WIN_LEN / 2];

        let l_m0 = 10.0 * (if p_med > 1e-12 { p_med } else { 1e-12 }).log10();
        let l_m5 = l_m0 - 5.0;
        if l_m5 >= self.l_det2 {
            self.l_det2 = l_m5;
        } else if l_m0 < self.l_det2 - 1e-12 {
            self.l_det2 += self.c_b2 * (l_m0 - self.l_det2);
        }
    }

    fn step_4096(&mut self) {
        let dt4k = 4096.0 / self.sr;
        self.det3_k += 1;

        let mut sum_w = 0.0_f64;
        for j in 0..DET3_BOX64_LEN {
            let idx = self.pf64_idx.wrapping_sub(1 + j) & (DET3_PF64_RING - 1);
            sum_w += self.pf64_ring[idx];
        }
        let p_m_now = sum_w / (DET3_BOX64_LEN as f64);
        let p_m = self.pm_fifo[0];
        for j in 0..(DET3_FIFO_LEN - 1) {
            self.pm_fifo[j] = self.pm_fifo[j + 1];
        }
        self.pm_fifo[DET3_FIFO_LEN - 1] = p_m_now;

        let l_m = 10.0 * (if p_m > 1e-18 { p_m } else { 1e-18 }).log10() - 0.691;

        if self.det3_k >= 4 && l_m > -70.0 {
            self.p_gate = self.a_gate * self.p_gate + (1.0 - self.a_gate) * p_m;
            let l_gate_ref =
                10.0 * (if self.p_gate > 1e-18 { self.p_gate } else { 1e-18 }).log10() - 0.691;

            let b_min = det3_l2bin(l_gate_ref - 20.0);
            let b_i = det3_l2bin(self.l_i);
            let mut w_lt = 0.0_f64;
            let mut w_gt = 0.0_f64;
            for j in 0..DET3_HIST_BINS {
                if j < b_i {
                    w_lt += self.hist_w[j];
                } else if j > b_i {
                    w_gt += self.hist_w[j];
                }
            }
            let tau = if w_gt <= 1e-12 {
                if w_lt > 1e-12 { 2.0 } else { 5.0 }
            } else {
                let r = w_lt / w_gt;
                if r >= 3.18 {
                    2.0
                } else if r > 1.29 {
                    5.0 - 3.0 * (r - 1.29) / (3.18 - 1.29)
                } else {
                    5.0
                }
            };
            let dec = (-dt4k / tau).exp();
            for w in &mut self.hist_w {
                if *w > 0.0 {
                    *w *= dec;
                }
            }
            self.hist_w[det3_l2bin(l_m)] += 1.0;

            let mut wg = 0.0_f64;
            let mut pg = 0.0_f64;
            for j in b_min..DET3_HIST_BINS {
                let w = self.hist_w[j];
                if w > 0.0 {
                    wg += w;
                    pg += w * self.bin_p[j];
                }
            }
            if wg > 1e-9 {
                let l_i_old = self.l_i;
                let ratio = pg / wg;
                self.l_i = 10.0 * (if ratio > 1e-18 { ratio } else { 1e-18 }).log10() - 0.691;

                let mut pmax = self.p_fast as f64;
                for jj in 0..8 {
                    let v = self.pf64_ring[self.pf64_idx.wrapping_sub(1 + jj) & (DET3_PF64_RING - 1)];
                    if v > pmax {
                        pmax = v;
                    }
                }
                let l_fast8 = 10.0 * (if pmax > 1e-18 { pmax } else { 1e-18 }).log10();
                let pf_prev =
                    self.pf64_ring[self.pf64_idx.wrapping_sub(9) & (DET3_PF64_RING - 1)];
                let l_fast_prev = 10.0 * (if pf_prev > 1e-18 { pf_prev } else { 1e-18 }).log10();

                if self.l_i > self.l_d3_track {
                    if (l_fast8 - 2.0) >= self.l_i {
                        self.l_d3_track = self.l_i;
                    } else if (self.l_d3_track - l_i_old).abs() < 1e-9
                        && (l_fast_prev - 2.0) > self.l_d3_track
                    {
                        self.l_d3_track = l_fast_prev - 2.0;
                    }
                } else if self.l_i < self.l_d3_track {
                    self.l_d3_track = self.l_i;
                }
                if self.det3_k >= 5 {
                    self.l_det3 = self.l_d3_track;
                    self.det3_has_run = true;
                }
            }
        }
    }

    fn step_quiet_onset(&mut self, slope_thr: f64, sub512: bool) {
        let pf = self.p_fast as f64;
        let l_fast = 10.0 * (if pf > 1e-12 { pf } else { 1e-12 }).log10();
        if l_fast < self.onset_l_min {
            self.onset_l_min = l_fast;
        }
        if (l_fast - self.onset_l_min) > 6.0 {
            self.onset_armed = true;
        }
        if self.onset_armed && (l_fast - self.onset_l_prev) < slope_thr {
            if l_fast > -70.0 && l_fast < self.l_d3_track - 8.0 {
                const DROP: f64 = 1.5;
                self.l_d3_track -= DROP;
                self.l_i -= DROP;
                self.l_det3 = self.l_d3_track;
                if sub512 && self.det3_has_run {
                    self.onset_sub512_dip = DROP;
                }
                self.hist_scratch.fill(0.0);
                for j in 0..DET3_HIST_BINS {
                    let w = self.hist_w[j];
                    if w > 0.0 {
                        let nj = j.saturating_sub(15);
                        self.hist_scratch[nj] += w;
                    }
                }
                self.hist_w = self.hist_scratch;
                let sc = 10.0_f64.powf(-DROP / 10.0);
                for pm in &mut self.pm_fifo {
                    *pm *= sc;
                }
            }
            self.onset_l_min = l_fast;
            self.onset_armed = false;
        }
        self.onset_l_prev = l_fast;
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

        let in_g = self.input_gain_lin as f32;
        let dlen = self.delay_len;
        let stride = self.n_ch;

        let mut pos = 0usize;
        while pos < n_frames {
            let n = (n_frames - pos).min(MAX_CHUNK);
            let chunk_start_idx = self.sample_idx;

            if active_ch == 1 {
                let ch0 = &channels[0][pos..pos + n];
                for i in 0..n {
                    let v = ch0[i] * in_g;
                    self.x_l[i] = v;
                    self.x_r[i] = 0.0;
                }
            } else {
                let ch0 = &channels[0][pos..pos + n];
                let ch1 = &channels[1][pos..pos + n];
                for i in 0..n {
                    self.x_l[i] = ch0[i] * in_g;
                    self.x_r[i] = ch1[i] * in_g;
                }
            }

            if self.chunk_idx == 1 {
                self.sc_setup.reset_state();
            }
            {
                let sc_in: [&[f32]; 2] = [&self.x_l[..n], &self.x_r[..n]];
                let mut sc_out: [&mut [f32]; 2] = [&mut self.w_l[..n], &mut self.w_r[..n]];
                self.sc_setup.process(&sc_in, &mut sc_out, n);
            }

            for i in 0..n {
                let wl = self.w_l[i];
                let wr = self.w_r[i];
                self.p_buf[i] = wl * wl + wr * wr;
            }
            {
                let pf_in: [&[f32]; 1] = [&self.p_buf[..n]];
                let mut pf_out: [&mut [f32]; 1] = [&mut self.pf_buf[..n]];
                self.pf_setup.process(&pf_in, &mut pf_out, n);
            }

            let mut pf_hop_max = -1.0_f32;
            let mut hop64_cnt = 0usize;

            for i in 0..n {
                self.p_fast = self.pf_buf[i];

                if (self.sample_idx & 63) == 0 {
                    if self.p_fast > pf_hop_max {
                        pf_hop_max = self.p_fast;
                    }
                    hop64_cnt += 1;
                    self.pf64_ring[self.pf64_idx & (DET3_PF64_RING - 1)] = self.p_fast as f64;
                    self.pf64_idx = self.pf64_idx.wrapping_add(1);
                }

                if (self.sample_idx & 511) == 0 {
                    self.onset_sub512_dip = 0.0;
                    if self.sample_idx > 0 && self.det3_k >= 5 && self.l_i > self.l_d3_track {
                        let pf = self.p_fast as f64;
                        let l_fast = 10.0 * (if pf > 1e-12 { pf } else { 1e-12 }).log10();
                        if (l_fast - 2.0) >= self.l_i {
                            self.l_d3_track = self.l_i;
                            self.l_det3 = self.l_d3_track;
                        }
                    }
                    let pf_now = self.p_fast as f64;
                    self.step_b2_512(pf_now);
                }

                if self.sample_idx > 0 && (self.sample_idx & 4095) == 0 {
                    self.step_4096();
                }

                self.sample_idx += 1;
            }

            if hop64_cnt > 0 {
                let clamped = if pf_hop_max > 1e-12_f32 {
                    pf_hop_max
                } else {
                    1e-12_f32
                };
                let lf1 = (10.0_f32 * log10f(clamped) - 1.0_f32) as f64;
                let lf8 = lf1 - 7.0;
                let dt_c = ((hop64_cnt * 64) as f64) / self.sr;
                if lf8 > -70.0 {
                    let alpha_ad = (dt_c / 0.64).min(1.0);
                    self.det1_tau += alpha_ad * (0.064 - self.det1_tau);
                }
                if lf8 >= self.l_det1 {
                    self.l_det1 = lf8;
                } else if lf1 < self.l_det1 {
                    self.l_det1 += (1.0 - (-dt_c / self.det1_tau).exp()) * (lf1 - self.l_det1);
                }
            }

            self.step_quiet_onset(
                ((n as f64) / 512.0).powf(0.80),
                (chunk_start_idx & 511) != 0,
            );

            let mut m = self.l_det1;
            if self.l_det2 > m {
                m = self.l_det2;
            }
            if self.l_det3 > m {
                m = self.l_det3;
            }
            self.l_eff = m - self.onset_sub512_dip;
            self.chunk_idx += 1;

            let gdb = eval_bspline_curve(
                self.l_eff,
                self.bspline_h,
                self.target_lkfs,
                self.max_gain_db,
                self.up_range_db,
                self.dn_range_db,
            );
            let u = expf((gdb as f32) * LN10_OVER_20_F32) * (self.output_gain_lin as f32);
            self.u_buf[..n].fill(u);
            self.g_bq.process(&self.u_buf[..n], &mut self.g_buf[..n]);

            if dlen > 0 {
                let mut dpos = self.delay_pos;
                if active_ch == 2 && stride == 2 {
                    let (left, right) = channels.split_at_mut(1);
                    let out_l = &mut left[0][pos..pos + n];
                    let out_r = &mut right[0][pos..pos + n];
                    for i in 0..n {
                        let base = dpos * 2;
                        let dl = self.delay_buf[base];
                        let dr = self.delay_buf[base + 1];
                        self.delay_buf[base] = self.x_l[i];
                        self.delay_buf[base + 1] = self.x_r[i];
                        dpos += 1;
                        if dpos == dlen {
                            dpos = 0;
                        }
                        let g = self.g_buf[i];
                        out_l[i] = dl * g;
                        out_r[i] = dr * g;
                    }
                } else {
                    for i in 0..n {
                        let base = dpos * stride;
                        let g = self.g_buf[i];
                        for c in 0..active_ch {
                            let xi = if c == 0 {
                                self.x_l[i]
                            } else if c == 1 {
                                self.x_r[i]
                            } else {
                                channels[c][pos + i] * in_g
                            };
                            let d = self.delay_buf[base + c];
                            self.delay_buf[base + c] = xi;
                            channels[c][pos + i] = d * g;
                        }
                        dpos += 1;
                        if dpos == dlen {
                            dpos = 0;
                        }
                    }
                }
                self.delay_pos = dpos;
            } else if active_ch == 2 {
                let (left, right) = channels.split_at_mut(1);
                let out_l = &mut left[0][pos..pos + n];
                let out_r = &mut right[0][pos..pos + n];
                for i in 0..n {
                    let g = self.g_buf[i];
                    out_l[i] = self.x_l[i] * g;
                    out_r[i] = self.x_r[i] * g;
                }
            } else {
                for i in 0..n {
                    let g = self.g_buf[i];
                    for c in 0..active_ch {
                        let xi = if c == 0 {
                            self.x_l[i]
                        } else if c == 1 {
                            self.x_r[i]
                        } else {
                            channels[c][pos + i] * in_g
                        };
                        channels[c][pos + i] = xi * g;
                    }
                }
            }

            pos += n;
        }
    }
}
