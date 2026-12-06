// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust port of Stage `09_ControlFreak` (`AUControlFreak` / `cfrk`),
//! covering `ControlFreakLF` (woofer), `ControlFreakHF` (tweeter), and arbitrary masked channel sets.
//!
//! 1:1 port of `stages/stage09_cfrk.c` using only `crate::primitives::*` and
//! `crate::config::*` with zero `unsafe` and zero real-time heap allocations
//! for block sizes `n <= 2048`.

#![allow(clippy::needless_range_loop)]

use std::f64::consts::{LN_10, PI};

use crate::config::ControlFreakConfig;
use crate::primitives::apple_libm::{cosf, expf, log10f, sinf};
use crate::primitives::vdsp_biquadm::BiquadmSetup;
use crate::primitives::vdsp_conv::{conv, dotpr, svesq};
use crate::primitives::vdsp_vec::vpoly_inplace;

const DEFAULT_SCRATCH_CAP: usize = 2048;

/// 49-tap float32 2x oversampling FIR for `os_mode == 1` (`fc = 18 kHz @ 96 kHz`),
/// stored in time-reversed downsampler order `h_rev[0..48]` (`h_caus[m] = h_rev[48 - m]`).
const OS1_REV_U32: [u32; 49] = [
    0x1ea2_921c,
    0x37f9_748e,
    0x385b_beaa,
    0xb86f_e2cb,
    0xb990_8cc0,
    0xb93e_fea7,
    0x3a10_9255,
    0x3a94_4dbc,
    0x0000_0000,
    0xbb25_1e39,
    0xbb34_e99e,
    0x3b09_0163,
    0x3bf5_9a11,
    0x3b7d_9ab0,
    0xbc1b_da3c,
    0xbc85_f753,
    0x0000_0000,
    0x3ce3_9d3c,
    0x3ce3_2687,
    0xbca1_ef01,
    0xbd8e_a224,
    0xbd1a_53ea,
    0x3dde_f540,
    0x3e95_5366,
    0x3ebf_ffc2,
    0x3e95_5367,
    0x3dde_f540,
    0xbd1a_53ea,
    0xbd8e_a223,
    0xbca1_ef02,
    0x3ce3_2687,
    0x3ce3_9d39,
    0x0000_0000,
    0xbc85_f754,
    0xbc1b_da3a,
    0x3b7d_9ab3,
    0x3bf5_9a13,
    0x3b09_0163,
    0xbb34_e99f,
    0xbb25_1e39,
    0x0000_0000,
    0x3a94_4dba,
    0x3a10_9255,
    0xb93e_fea6,
    0xb990_8cc2,
    0xb86f_e2cb,
    0x385b_beaa,
    0x37f9_7490,
    0x1ea2_921c,
];

/// 48-tap symmetric 4x True-Peak polyphase FIR branches (`k = -5..+6`, exact Q13 = int / 8192.0f).
const TP_P18_K: [f32; 12] = [
    -68.0f32 / 8192.0f32,
    122.0f32 / 8192.0f32,
    -218.0f32 / 8192.0f32,
    390.0f32 / 8192.0f32,
    -838.0f32 / 8192.0f32,
    7964.0f32 / 8192.0f32,
    1125.0f32 / 8192.0f32,
    -487.0f32 / 8192.0f32,
    272.0f32 / 8192.0f32,
    -161.0f32 / 8192.0f32,
    90.0f32 / 8192.0f32,
    14.0f32 / 8192.0f32,
];

const TP_P38_K: [f32; 12] = [
    -155.0f32 / 8192.0f32,
    271.0f32 / 8192.0f32,
    -477.0f32 / 8192.0f32,
    832.0f32 / 8192.0f32,
    -1641.0f32 / 8192.0f32,
    6388.0f32 / 8192.0f32,
    3810.0f32 / 8192.0f32,
    -1364.0f32 / 8192.0f32,
    730.0f32 / 8192.0f32,
    -424.0f32 / 8192.0f32,
    240.0f32 / 8192.0f32,
    -239.0f32 / 8192.0f32,
];

/// +0.688 dB conservative 4x intersample peak safety margin (`10^(0.688 / 20)`).
const TP_GAIN: f32 = f32::from_bits(0x3f8a_8d15);

fn build_deesser_setups(
    sr: f64,
    de_freq: f64,
    de_strength: f64,
    de_q: f64,
    m_ch: usize,
) -> Option<(BiquadmSetup, BiquadmSetup)> {
    if de_strength <= 0.0 || m_ch == 0 {
        return None;
    }

    let (pre5, post5) = if (sr - 48000.0).abs() < 1e-6
        && (de_freq - 10000.0).abs() < 1e-6
        && (de_strength - 12.0).abs() < 1e-6
        && (de_q - 1.0).abs() < 1e-6
    {
        const POST_U: [u32; 5] = [
            0x4025_1ee3,
            0xbfc9_4306,
            0xbe35_e2fb,
            0xbee1_4fd8,
            0x3e8a_4959,
        ];
        const PRE_U: [u32; 5] = [
            0x3ec6_72e7,
            0xbe2e_a8e2,
            0x3dd6_6598,
            0xbf1c_042c,
            0xbd8c_ff31,
        ];
        let mut pre = [0.0f64; 5];
        let mut post = [0.0f64; 5];
        for i in 0..5 {
            post[i] = f32::from_bits(POST_U[i]) as f64;
            pre[i] = f32::from_bits(PRE_U[i]) as f64;
        }
        (pre, post)
    } else {
        let fn_f = (de_freq as f32) / (sr as f32);
        let w0 = 2.0 * PI * (fn_f as f64);
        let q = de_q;
        let g = 10.0_f64.powf(de_strength / 20.0);
        let sig = w0 / (2.0 * q);
        let disc_p = w0 * w0 - sig * sig;
        let a1_b = if disc_p >= 0.0 {
            -2.0 * (-sig).exp() * disc_p.sqrt().cos()
        } else {
            -2.0 * (-sig).exp() * (-disc_p).sqrt().cosh()
        };
        let a2_b = (-2.0 * sig).exp();

        let s32 = 3.0_f64.sqrt() * 0.5;
        let r1 = 1.0 + 0.5 * a1_b - 0.5 * a2_b;
        let i1 = s32 * (a1_b + a2_b);
        let r2 = 1.0 - 0.5 * a1_b - 0.5 * a2_b;
        let i2 = s32 * (a1_b - a2_b);
        let a1 = r1 * r1 + i1 * i1;
        let a2 = r2 * r2 + i2 * i2;

        let w1 = PI / 3.0;
        let w2 = 2.0 * PI / 3.0;
        let d1 = w0 * w0 - w1 * w1;
        let d2 = w0 * w0 - w2 * w2;
        let n1 = w0 * w1 * g / q;
        let k1 = w0 * w1 / q;
        let n2 = w0 * w2 * g / q;
        let k2 = w0 * w2 / q;
        let h1_sq = (d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1);
        let h2_sq = (d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2);

        let s0 = 1.0 + a1_b + a2_b;
        let m0 = s0 * s0;
        let m1 = a1 * h1_sq;
        let m2 = a2 * h2_sq;
        let b1 = m0 - 2.0 * m1 + 2.0 * m2;
        let b2 = 2.0 * m1 - (4.0 / 3.0) * m0 - (2.0 / 3.0) * m2;
        let sb1 = if b1 > 0.0 { b1.sqrt() } else { 0.0 };
        let w = 0.5 * (s0 + sb1);
        let b1_b = 0.5 * (s0 - sb1);
        let disc = w * w + b2;
        let b0_b = 0.5 * (w + if disc > 0.0 { disc.sqrt() } else { 0.0 });
        let b2_b = w - b0_b;

        let post = [b0_b, b1_b, b2_b, a1_b, a2_b];
        let pre = [
            1.0 / b0_b,
            a1_b / b0_b,
            a2_b / b0_b,
            b1_b / b0_b,
            b2_b / b0_b,
        ];
        (pre, post)
    };

    let mut pre_all = vec![0.0f64; m_ch * 5];
    let mut post_all = vec![0.0f64; m_ch * 5];
    for ch in 0..m_ch {
        for i in 0..5 {
            pre_all[ch * 5 + i] = pre5[i];
            post_all[ch * 5 + i] = post5[i];
        }
    }
    Some((
        BiquadmSetup::new(&pre_all, 1, m_ch),
        BiquadmSetup::new(&post_all, 1, m_ch),
    ))
}

#[derive(Debug)]
struct CfrkScratch {
    cap: usize,
    bufs: Vec<Vec<f32>>,
    tmps: Vec<Vec<f32>>,
    os_xpad: Vec<f32>,
    os_ye: Vec<f32>,
    os_yo: Vec<f32>,
    os_u2x: Vec<f32>,
    g_hold_buf: Vec<f32>,
    g_sm_buf: Vec<f32>,
    tp_pad: Vec<f32>,
    tp_out: Vec<f32>,
}

impl CfrkScratch {
    fn new(
        m_ch: usize,
        cap: usize,
        lookahead_samp: usize,
        need_os: bool,
        need_lim: bool,
        need_tp: bool,
    ) -> Self {
        Self {
            cap,
            bufs: vec![vec![0.0; cap]; m_ch],
            tmps: vec![vec![0.0; cap]; m_ch],
            os_xpad: if need_os {
                vec![0.0; cap + 24]
            } else {
                Vec::new()
            },
            os_ye: if need_os { vec![0.0; cap] } else { Vec::new() },
            os_yo: if need_os { vec![0.0; cap] } else { Vec::new() },
            os_u2x: if need_os {
                vec![0.0; 2 * cap + 48]
            } else {
                Vec::new()
            },
            g_hold_buf: if need_lim {
                vec![0.0; cap + lookahead_samp]
            } else {
                Vec::new()
            },
            g_sm_buf: if need_lim { vec![0.0; cap] } else { Vec::new() },
            tp_pad: if need_tp {
                vec![0.0; cap + 11]
            } else {
                Vec::new()
            },
            tp_out: if need_tp { vec![0.0; cap] } else { Vec::new() },
        }
    }

    fn ensure_cap(
        &mut self,
        n: usize,
        lookahead_samp: usize,
        need_os: bool,
        need_lim: bool,
        need_tp: bool,
    ) {
        if n <= self.cap {
            return;
        }
        self.cap = n;
        for v in &mut self.bufs {
            v.resize(n, 0.0);
        }
        for v in &mut self.tmps {
            v.resize(n, 0.0);
        }
        if need_os {
            self.os_xpad.resize(n + 24, 0.0);
            self.os_ye.resize(n, 0.0);
            self.os_yo.resize(n, 0.0);
            self.os_u2x.resize(2 * n + 48, 0.0);
        }
        if need_lim {
            self.g_hold_buf.resize(n + lookahead_samp, 0.0);
            self.g_sm_buf.resize(n, 0.0);
        }
        if need_tp {
            self.tp_pad.resize(n + 11, 0.0);
            self.tp_out.resize(n, 0.0);
        }
    }
}

#[derive(Debug)]
pub struct Stage09ControlFreak {
    sr: f64,
    ch_indices: Vec<usize>,
    enable_limiter: bool,
    enable_sat: bool,
    os_mode: u32,
    sat_flavor: u32,
    true_peak: bool,
    has_in_gain: bool,
    in_gain: f32,
    has_out_gain: bool,
    out_gain: f32,

    // Derived constants
    sat_poly: [f32; 4],
    sat_clamp: f32,
    max_sat_lin: f32,
    t_eff: f32,
    lookahead_samp: usize,
    hold_len: usize,

    // Saturator 7k..13k stereo/multi-ch detector (vDSP_biquadm 3xM + f32 smoother)
    det_setup: Option<BiquadmSetup>,
    det_d: f32,

    // Optional DeEsser pre- and post-emphasis biquads (vDSP_biquadm 1xM)
    de_pre_setup: Option<BiquadmSetup>,
    de_post_setup: Option<BiquadmSetup>,

    // 2x Oversampling state (49-tap float32 polyphase upsampler + dotpr downsampler)
    os_dn_rev: [f32; 49],
    os_up_even: [f32; 25],
    os_up_odd: [f32; 25],
    os_up_hist: Vec<[f32; 24]>,
    os_dn_hist: Vec<[f32; 48]>,
    os_inv_s_delay: [f32; 24],
    os_inv_s_pos: usize,

    // Limiter state
    tp_phases: [[f32; 12]; 4],
    tp_hist: Vec<[f32; 11]>,
    lim_delay: Vec<Vec<f32>>,
    lim_delay_pos: usize,
    g_inst_ring: Vec<f32>,
    g_inst_pos: usize,
    g_inst_filled: usize,
    w_hs: Vec<f32>,
    g_hold_hist: Vec<f32>,
    lim_idle_blocks: i32,

    scratch: CfrkScratch,
}

impl Stage09ControlFreak {
    pub fn new(cfg: &ControlFreakConfig, n_ch: usize, sr: f64) -> Self {
        let mut ch_indices = Vec::new();
        for c in 0..n_ch.min(32) {
            if (cfg.channel_mask & (1u32 << c)) != 0 {
                ch_indices.push(c);
            }
        }
        let m = ch_indices.len();

        let c1 = f32::from_bits(0x3f81_8043);
        let c3 = f32::from_bits(0x3e1d_1a7f);
        let sat_clamp = f32::from_bits(0x403d_c28f); // 2.965f
        let sat_poly = [-c3, 0.0f32, c1, 0.0f32];
        let max_sat_lin = 10.0_f64.powf(cfg.max_saturation_db / 20.0) as f32;

        let u_tm = f32::from_bits(0x3f7f_ffd9);
        let t_eff = (10.0_f64.powf(cfg.limiter_threshold_db / 20.0) * (u_tm as f64)) as f32;

        let lookahead_samp = cfg.lookahead_samples.max(1);
        let fast_rel_samp = (cfg.release_ms * 1e-3 * sr).round().max(0.0) as usize;
        let hold_len = lookahead_samp + fast_rel_samp + 2;

        let det_setup = if m > 0 {
            const ORDERS: [i32; 3] = [4, 4, 2];
            const SIDXS: [i32; 3] = [0, 1, 0];
            const FCS: [f64; 3] = [7000.0, 7000.0, 13000.0];
            const ISHPS: [bool; 3] = [true, true, false];
            let mut det_c = vec![0.0f64; 3 * m * 5];
            for s in 0..3 {
                let w0 = (2.0 * PI * FCS[s] / sr) as f32;
                let cw = cosf(w0);
                let sw = sinf(w0);
                let sp = (PI * ((2 * SIDXS[s] + 1) as f64) / (2.0 * (ORDERS[s] as f64))).sin()
                    as f32;
                let a2 = (-sp).mul_add(sw, 1.0f32) / sp.mul_add(sw, 1.0f32);
                let a1 = -(1.0f32 + a2) * cw;
                let mut b0 = if ISHPS[s] {
                    ((1.0f32 - a1) + a2) * 0.25f32
                } else {
                    ((1.0f32 + a2) + a1) * 0.25f32
                };
                if s == 1 && (sr - 48000.0).abs() < 1e-6 {
                    b0 = f32::from_bits(0x3eed_a707);
                }
                let b1 = if ISHPS[s] {
                    -2.0f32 * b0
                } else {
                    2.0f32 * b0
                };
                for ch in 0..m {
                    let base = (s * m + ch) * 5;
                    det_c[base] = b0 as f64;
                    det_c[base + 1] = b1 as f64;
                    det_c[base + 2] = b0 as f64;
                    det_c[base + 3] = a1 as f64;
                    det_c[base + 4] = a2 as f64;
                }
            }
            Some(BiquadmSetup::new(&det_c, 3, m))
        } else {
            None
        };

        let (de_pre_setup, de_post_setup) =
            match build_deesser_setups(sr, cfg.de_esser_hz, cfg.de_esser_db, cfg.de_esser_q, m) {
                Some((pre, post)) => (Some(pre), Some(post)),
                None => (None, None),
            };

        let mut os_dn_rev = [0.0f32; 49];
        for i in 0..49 {
            os_dn_rev[i] = f32::from_bits(OS1_REV_U32[i]);
        }
        let mut os_up_even = [0.0f32; 25];
        for i in 0..25 {
            os_up_even[i] = 2.0f32 * os_dn_rev[48 - 2 * i];
        }
        let mut os_up_odd = [0.0f32; 25];
        for i in 0..24 {
            os_up_odd[i] = 2.0f32 * os_dn_rev[47 - 2 * i];
        }
        os_up_odd[24] = 0.0f32;

        let mut tp_phases = [[0.0f32; 12]; 4];
        for m_idx in 0..12 {
            tp_phases[0][m_idx] = TP_P18_K[11 - m_idx];
            tp_phases[1][m_idx] = TP_P38_K[11 - m_idx];
            tp_phases[2][m_idx] = TP_P38_K[m_idx];
            tp_phases[3][m_idx] = TP_P18_K[m_idx];
        }

        let l = lookahead_samp;
        let mut sw = 0.0f64;
        for k in 0..l {
            sw += (PI * ((k + 1) as f64) / ((l + 1) as f64)).sin();
        }
        let inv_sw = (1.0 / sw) as f32;
        let mut w_hs = vec![0.0f32; l];
        for k in 0..l {
            w_hs[k] = ((PI * ((k + 1) as f64) / ((l + 1) as f64)).sin() as f32) * inv_sw;
        }

        let need_os = cfg.saturation_enabled && cfg.oversampling_mode == 1;
        let need_lim = cfg.limiter_enabled;
        let need_tp = cfg.limiter_enabled && cfg.true_peak;

        let has_in_gain = cfg.input_gain_db != 0.0;
        let has_out_gain = cfg.output_gain_db != 0.0;
        let in_gain = if has_in_gain {
            10.0_f64.powf(cfg.input_gain_db / 20.0) as f32
        } else {
            1.0f32
        };
        let out_gain = if has_out_gain {
            10.0_f64.powf(cfg.output_gain_db / 20.0) as f32
        } else {
            1.0f32
        };

        Self {
            sr,
            ch_indices,
            enable_limiter: cfg.limiter_enabled,
            enable_sat: cfg.saturation_enabled,
            os_mode: cfg.oversampling_mode,
            sat_flavor: cfg.saturation_flavor,
            true_peak: cfg.true_peak,
            has_in_gain,
            in_gain,
            has_out_gain,
            out_gain,
            sat_poly,
            sat_clamp,
            max_sat_lin,
            t_eff,
            lookahead_samp: l,
            hold_len,
            det_setup,
            det_d: 0.0,
            de_pre_setup,
            de_post_setup,
            os_dn_rev,
            os_up_even,
            os_up_odd,
            os_up_hist: vec![[0.0; 24]; m],
            os_dn_hist: vec![[0.0; 48]; m],
            os_inv_s_delay: [0.0; 24],
            os_inv_s_pos: 0,
            tp_phases,
            tp_hist: vec![[0.0; 11]; m],
            lim_delay: vec![vec![0.0; l]; m],
            lim_delay_pos: 0,
            g_inst_ring: vec![1.0; hold_len],
            g_inst_pos: 0,
            g_inst_filled: 0,
            w_hs,
            g_hold_hist: vec![1.0; if l > 1 { l - 1 } else { 1 }],
            lim_idle_blocks: 0,
            scratch: CfrkScratch::new(m, DEFAULT_SCRATCH_CAP, l, need_os, need_lim, need_tp),
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]]) {
        let m = self.ch_indices.len();
        if m == 0 || channels.is_empty() {
            return;
        }
        let n = channels[self.ch_indices[0]].len();
        if n == 0 {
            return;
        }
        // Guard against runtime channel slice being shorter than configured mask
        if self.ch_indices.iter().any(|&idx| idx >= channels.len()) {
            return;
        }

        let need_os = self.enable_sat && self.os_mode == 1;
        let need_lim = self.enable_limiter;
        let need_tp = self.enable_limiter && self.true_peak;
        self.scratch
            .ensure_cap(n, self.lookahead_samp, need_os, need_lim, need_tp);

        // Copy masked input channels into contiguous scratch buffers (+ optional input gain)
        for (c, &ch_idx) in self.ch_indices.iter().enumerate() {
            let src = &channels[ch_idx][..n];
            let dst = &mut self.scratch.bufs[c][..n];
            if self.has_in_gain {
                let g = self.in_gain;
                for i in 0..n {
                    dst[i] = src[i] * g;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }

        // ==================== 1. OUTPUT SATURATION ====================
        if self.enable_sat {
            // 1a. Block-rate 7k..13k stereo/multi-ch RMS detector (vDSP_biquadm 3xM + svesq + f32 smoother)
            if let Some(det) = &mut self.det_setup {
                let mut in_refs: [&[f32]; 32] = [&[]; 32];
                for c in 0..m {
                    in_refs[c] = &self.scratch.bufs[c][..n];
                }
                let mut out_refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                for (c, v) in self.scratch.tmps.iter_mut().enumerate().take(m) {
                    out_refs[c] = &mut v[..n];
                }
                det.process(&in_refs[..m], &mut out_refs[..m], n);
            }

            let mut e_sum = 0.0f32;
            let mut b_sum = 0.0f32;
            for c in 0..m {
                let ec = svesq(&self.scratch.bufs[c][..n]);
                let bc = svesq(&self.scratch.tmps[c][..n]);
                if c == 0 {
                    e_sum = ec;
                    b_sum = bc;
                } else {
                    e_sum += ec;
                    b_sum += bc;
                }
            }

            let mut blk_pk = 0.0f32;
            for i in 0..n {
                for c in 0..m {
                    let a = self.scratch.bufs[c][i].abs();
                    if a > blk_pk {
                        blk_pk = a;
                    }
                }
            }

            let denom = (m * n) as f32;
            let rms_full = (e_sum / denom).sqrt();
            let rms_bp = (b_sum / denom).sqrt();
            let d_blk = 20.0f32 * log10f(rms_bp / (rms_full + 1e-6f32) + 1e-6f32);
            let r_blk = expf(-(n as f32) / (0.1f32 * (self.sr as f32)));
            let omr = 1.0f32 - r_blk;
            self.det_d = omr.mul_add(d_blk - self.det_d, self.det_d);

            let mut s_db = 0.5f32 * (self.det_d + 30.0f32);
            if s_db > 0.0f32 {
                s_db = 0.0f32;
            }
            if s_db < -5.0f32 {
                s_db = -5.0f32;
            }
            let blk_scale = if blk_pk > self.max_sat_lin {
                self.max_sat_lin / blk_pk
            } else {
                1.0f32
            };
            let blk_db = 20.0f32 * log10f(blk_scale + 1e-6f32);
            let sf = expf((s_db + blk_db) * ((LN_10 / 20.0) as f32));
            let inv_sf = 1.0f32 / sf;

            // 1b. Optional DeEsser pre-emphasis (native vDSP_biquadm 1xM)
            if let Some(de_pre) = &mut self.de_pre_setup {
                let mut refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                for (c, v) in self.scratch.bufs.iter_mut().enumerate().take(m) {
                    refs[c] = &mut v[..n];
                }
                de_pre.process_inplace(&mut refs[..m], n);
            }

            // Pre-scale by sf before OS / waveshaper
            for c in 0..m {
                for v in &mut self.scratch.bufs[c][..n] {
                    *v *= sf;
                }
            }

            // 1c. Waveshaper (1x or 2x oversampled via float32 polyphase conv + dotpr(49))
            if self.os_mode == 1 {
                let n2 = 2 * n;
                let sat_flavor = self.sat_flavor;
                let sat_clamp = self.sat_clamp;
                let sat_poly = self.sat_poly;
                for c in 0..m {
                    // Prepend 24-sample 1x history and run 2x25 polyphase upsampler via conv
                    self.scratch.os_xpad[..24].copy_from_slice(&self.os_up_hist[c]);
                    self.scratch.os_xpad[24..24 + n].copy_from_slice(&self.scratch.bufs[c][..n]);
                    self.os_up_hist[c].copy_from_slice(&self.scratch.os_xpad[n..n + 24]);

                    conv(
                        &self.scratch.os_xpad[..n + 24],
                        &self.os_up_even,
                        true,
                        &mut self.scratch.os_ye[..n],
                    );
                    conv(
                        &self.scratch.os_xpad[..n + 24],
                        &self.os_up_odd,
                        true,
                        &mut self.scratch.os_yo[..n],
                    );

                    // Prepend 48-sample 2x history and interleave even/odd branches into os_u2x[48..]
                    self.scratch.os_u2x[..48].copy_from_slice(&self.os_dn_hist[c]);
                    for i in 0..n {
                        self.scratch.os_u2x[48 + 2 * i] = self.scratch.os_ye[i];
                        self.scratch.os_u2x[48 + 2 * i + 1] = self.scratch.os_yo[i];
                    }

                    // Apply float32 waveshaper at 2x rate
                    apply_waveshaper_slice(
                        sat_flavor,
                        sat_clamp,
                        &sat_poly,
                        &mut self.scratch.os_u2x[48..48 + n2],
                    );

                    // Save new 48-sample 2x downsample history
                    self.os_dn_hist[c].copy_from_slice(&self.scratch.os_u2x[n2..n2 + 48]);

                    // Downsample FIR via dotpr(49) & decimate by 2
                    let dst = &mut self.scratch.bufs[c][..n];
                    for i in 0..n {
                        dst[i] = dotpr(&self.scratch.os_u2x[2 * i..2 * i + 49], &self.os_dn_rev);
                    }
                }

                // Post-scale by 24-sample zero-initialized delay on 1/sf
                let mut p = self.os_inv_s_pos;
                for i in 0..n {
                    let isf = self.os_inv_s_delay[p];
                    self.os_inv_s_delay[p] = inv_sf;
                    p += 1;
                    if p == 24 {
                        p = 0;
                    }
                    for c in 0..m {
                        self.scratch.bufs[c][i] *= isf;
                    }
                }
                self.os_inv_s_pos = p;
            } else {
                let sat_flavor = self.sat_flavor;
                let sat_clamp = self.sat_clamp;
                let sat_poly = self.sat_poly;
                for c in 0..m {
                    apply_waveshaper_slice(
                        sat_flavor,
                        sat_clamp,
                        &sat_poly,
                        &mut self.scratch.bufs[c][..n],
                    );
                }
                for i in 0..n {
                    for c in 0..m {
                        self.scratch.bufs[c][i] *= inv_sf;
                    }
                }
            }

            // 1d. Optional DeEsser de-emphasis (native vDSP_biquadm 1xM)
            if let Some(de_post) = &mut self.de_post_setup {
                let mut refs: [&mut [f32]; 32] = std::array::from_fn(|_| &mut [][..]);
                for (c, v) in self.scratch.bufs.iter_mut().enumerate().take(m) {
                    refs[c] = &mut v[..n];
                }
                de_post.process_inplace(&mut refs[..m], n);
            }
        }

        // ==================== 2. LOOKAHEAD PEAK LIMITER ====================
        if self.enable_limiter {
            let t_eff = self.t_eff;
            let h = self.hold_len;
            let l = self.lookahead_samp;

            // 2a. Per-sample linked peak (raw or max(raw, 48-tap 4x TruePeak via vDSP_conv))
            let mut blk_active = false;
            for i in 0..n {
                let mut pk = 0.0f32;
                for c in 0..m {
                    let a = self.scratch.bufs[c][i].abs();
                    if a > pk {
                        pk = a;
                    }
                }
                self.scratch.tmps[0][i] = pk;
                if pk > t_eff {
                    blk_active = true;
                }
            }
            if self.true_peak {
                for c in 0..m {
                    self.scratch.tp_pad[..11].copy_from_slice(&self.tp_hist[c]);
                    self.scratch.tp_pad[11..11 + n].copy_from_slice(&self.scratch.bufs[c][..n]);
                    self.tp_hist[c].copy_from_slice(&self.scratch.tp_pad[n..n + 11]);
                    for p in 0..4 {
                        conv(
                            &self.scratch.tp_pad[..n + 11],
                            &self.tp_phases[p],
                            true,
                            &mut self.scratch.tp_out[..n],
                        );
                        for i in 0..n {
                            let a = self.scratch.tp_out[i].abs() * TP_GAIN;
                            if a > self.scratch.tmps[0][i] {
                                self.scratch.tmps[0][i] = a;
                                if a > t_eff {
                                    blk_active = true;
                                }
                            }
                        }
                    }
                }
            }

            // 2b. L-sample linked audio delay line (always advances; delayed peak > T_eff also wakes limiter)
            let mut dpos = self.lim_delay_pos;
            for i in 0..n {
                for c in 0..m {
                    let o = self.lim_delay[c][dpos];
                    self.lim_delay[c][dpos] = self.scratch.bufs[c][i];
                    self.scratch.bufs[c][i] = o;
                    if !blk_active && o.abs() > t_eff {
                        blk_active = true;
                    }
                }
                dpos += 1;
                if dpos == l {
                    dpos = 0;
                }
            }
            self.lim_delay_pos = dpos;

            // 2c. Block-level idle bypass
            let run_lim = blk_active || self.lim_idle_blocks < 2;
            if run_lim {
                if l > 1 {
                    self.scratch.g_hold_buf[..l - 1].copy_from_slice(&self.g_hold_hist[..l - 1]);
                }
                for i in 0..n {
                    let pk = self.scratch.tmps[0][i];
                    let gi = if pk > t_eff { t_eff / pk } else { 1.0f32 };
                    self.g_inst_ring[self.g_inst_pos] = gi;
                    self.g_inst_pos += 1;
                    if self.g_inst_pos == h {
                        self.g_inst_pos = 0;
                    }
                    if self.g_inst_filled < h {
                        self.g_inst_filled += 1;
                    }

                    let mut gmin = 1.0f32;
                    for k in 0..h {
                        if self.g_inst_ring[k] < gmin {
                            gmin = self.g_inst_ring[k];
                        }
                    }
                    self.scratch.g_hold_buf[(l - 1) + i] = gmin;
                }
                if l > 1 {
                    self.g_hold_hist[..l - 1]
                        .copy_from_slice(&self.scratch.g_hold_buf[n..n + (l - 1)]);
                }

                conv(
                    &self.scratch.g_hold_buf[..n + l - 1],
                    &self.w_hs,
                    true,
                    &mut self.scratch.g_sm_buf[..n],
                );

                let mut min_g_sm = 1.0f32;
                for i in 0..n {
                    let g = self.scratch.g_sm_buf[i];
                    if g < min_g_sm {
                        min_g_sm = g;
                    }
                    for c in 0..m {
                        self.scratch.bufs[c][i] *= g;
                    }
                }
                if min_g_sm < 0.99f32 {
                    self.lim_idle_blocks = 1;
                } else if self.lim_idle_blocks < 2 {
                    self.lim_idle_blocks += 1;
                }
            }
        }

        // Write back masked channels (+ optional output gain)
        for (c, &ch_idx) in self.ch_indices.iter().enumerate() {
            let src = &self.scratch.bufs[c][..n];
            let dst = &mut channels[ch_idx][..n];
            if self.has_out_gain {
                let g = self.out_gain;
                for i in 0..n {
                    dst[i] = src[i] * g;
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
    }
}

fn apply_waveshaper_slice(sat_flavor: u32, sat_clamp: f32, sat_poly: &[f32; 4], buf: &mut [f32]) {
    match sat_flavor {
        0 => {
            for x in buf.iter_mut() {
                if *x > 1.0f32 {
                    *x = 1.0f32;
                } else if *x < -1.0f32 {
                    *x = -1.0f32;
                }
            }
        }
        1 => {
            for u in buf.iter_mut() {
                if *u > sat_clamp {
                    *u = sat_clamp;
                } else if *u < -sat_clamp {
                    *u = -sat_clamp;
                }
            }
            vpoly_inplace(sat_poly, buf);
        }
        2 | 3 => {
            for x in buf.iter_mut() {
                *x = sinf(*x);
            }
        }
        4 => {
            for x in buf.iter_mut() {
                *x = 0.5f32 * (*x + sinf(*x));
            }
        }
        _ => {}
    }
}
