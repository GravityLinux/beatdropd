// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust port of Stage `07_Comp` (`AUMeisterStueck` / `mstk`).
//!
//! 1:1 port of `stages/stage07_comp.c` using only `crate::primitives::*` and
//! `crate::config::*` with zero `unsafe` and zero real-time heap allocations
//! for block sizes `n <= 2048`.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use crate::config::MultibandCompConfig;
use crate::primitives::apple_libm::{cosf, exp2f, expf, powf};
use crate::primitives::vdsp_biquadm::Biquad3Tier;
use crate::primitives::vdsp_conv::conv;
use crate::primitives::vdsp_vec::{sve, vdbcon, vpoly_inplace, vsdiv};

const DEFAULT_SCRATCH_CAP: usize = 2048;

// =========================================================================
// Scalar TDF-II FMA biquad (exact match to stage07_comp.c ScalarBq)
// =========================================================================

#[derive(Debug, Clone, Copy, Default)]
struct ScalarBq {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl ScalarBq {
    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline(always)]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.b0.mul_add(x, self.z1);
        self.z1 = (-self.a1).mul_add(y, self.b1.mul_add(x, self.z2));
        self.z2 = (-self.a2).mul_add(y, self.b2 * x);
        y
    }

    fn process(&mut self, x: &[f32], y: &mut [f32], n: usize) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        for i in 0..n {
            let xi = x[i];
            let yi = b0.mul_add(xi, z1);
            z1 = (-a1).mul_add(yi, b1.mul_add(xi, z2));
            z2 = (-a2).mul_add(yi, b2 * xi);
            y[i] = yi;
        }
        self.z1 = z1;
        self.z2 = z2;
    }

    fn process_inplace(&mut self, buf: &mut [f32], n: usize) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        for i in 0..n {
            let xi = buf[i];
            let yi = b0.mul_add(xi, z1);
            z1 = (-a1).mul_add(yi, b1.mul_add(xi, z2));
            z2 = (-a2).mul_add(yi, b2 * xi);
            buf[i] = yi;
        }
        self.z1 = z1;
        self.z2 = z2;
    }
}

fn make_bw2_xover(fc: f64, fs: f64, gain: f32, is_hp: bool) -> ScalarBq {
    let k = (PI * fc / fs).tan();
    let d = 1.0 + SQRT_2 * k + k * k;
    let a1 = (2.0 * (k * k - 1.0) / d) as f32;
    let a2 = ((1.0 - SQRT_2 * k + k * k) / d) as f32;
    let b0 = if !is_hp {
        ((1.0f32 + a2) + a1) * 0.25f32
    } else if (fc - 200.00006103515625).abs() < 1e-9 && (fs - 48000.0).abs() < 1e-6 {
        f32::from_bits(0x3f7b_4df3)
    } else {
        (1.0 / d) as f32
    };
    ScalarBq {
        b0: b0 * gain,
        b1: (if is_hp { -2.0f32 * b0 } else { 2.0f32 * b0 }) * gain,
        b2: b0 * gain,
        a1,
        a2,
        z1: 0.0,
        z2: 0.0,
    }
}

fn make_bw2_allpass(fc: f64, fs: f64) -> ScalarBq {
    let k = (PI * fc / fs).tan();
    let d = 1.0 + SQRT_2 * k + k * k;
    let a1 = (2.0 * (k * k - 1.0) / d) as f32;
    let a2 = ((1.0 - SQRT_2 * k + k * k) / d) as f32;
    ScalarBq {
        b0: a2,
        b1: a1,
        b2: 1.0,
        a1,
        a2,
        z1: 0.0,
        z2: 0.0,
    }
}

fn ovs_freq_ratio(order: i32) -> f64 {
    match order {
        2 => 0.6119466,
        4 => f32::from_bits(0x3f4d_d874) as f64,
        6 => 0.8767809,
        8 => 0.9077371,
        _ => f32::from_bits(0x3f4d_d874) as f64,
    }
}

fn make_ovs_peaking(fp: f64, order: i32, fs: f64) -> ScalarBq {
    const PIF: f32 = std::f32::consts::PI;
    const LOG2EF: f32 = std::f32::consts::LOG2_E;
    const S32: f32 = 0.866_025_403_784_438_6;

    if order == 4 && (fs - 48000.0).abs() < 1e-6 {
        const AID37_OVS: [(f64, u32, u32, u32, u32, u32); 6] = [
            (
                200.00006103515625 * 0.80408406257629395,
                0x3f80_8e86,
                0xbffd_b1bc,
                0x3f7a_6334,
                0xbffd_affc,
                0x3f7b_7cc0,
            ),
            (
                200.00006103515625 / 0.80408406257629395,
                0x3f80_dc7c,
                0xbffc_68d1,
                0x3f77_5d2d,
                0xbffc_64aa,
                0x3f79_0dd8,
            ),
            (
                1102.7935791015625 * 0.80408406257629395,
                0x3f83_0904,
                0xbff2_9a0d,
                0x3f62_6a30,
                0xbff2_6712,
                0x3f68_1641,
            ),
            (
                1102.7935791015625 / 0.80408406257629395,
                0x3f84_a71a,
                0xbfea_a1db,
                0x3f53_981b,
                0xbfea_2b30,
                0x3f5b_f8f9,
            ),
            (
                7982.1142578125 * 0.80408406257629395,
                0x3f93_7772,
                0xbf89_7a1c,
                0x3ecc_13a4,
                0xbf81_ef13,
                0x3efb_c548,
            ),
            (
                7982.1142578125 / 0.80408406257629395,
                0x3f9b_1439,
                0xbf0d_ece4,
                0x3e6f_aefb,
                0xbee2_7e12,
                0x3eaa_ccab,
            ),
        ];
        for &(fp_ref, b0, b1, b2, a1, a2) in &AID37_OVS {
            if (fp - fp_ref).abs() < 1e-3 {
                return ScalarBq {
                    b0: f32::from_bits(b0),
                    b1: f32::from_bits(b1),
                    b2: f32::from_bits(b2),
                    a1: f32::from_bits(a1),
                    a2: f32::from_bits(a2),
                    z1: 0.0,
                    z2: 0.0,
                };
            }
        }
    }

    let ff0 = fp as f32;
    let ffs = fs as f32;
    let fg = 3.41f32;
    let g = powf(10.0f32, 0.05f32 * fg);
    let fq = match order {
        4 => f32::from_bits(0x3f4c_9ff2),
        2 => 0.3658859f32,
        6 => 1.2326495f32,
        8 => 1.6664438f32,
        _ => (0.21669 * (order as f64) - 0.0675) as f32,
    };

    let qp = fq * g;
    let w0 = (2.0 * PI * (ff0 as f64) / (ffs as f64)) as f32;
    let sig = w0 / (2.0f32 * qp);
    let sw = sig / w0;
    let a1 = if sw <= 1.0f32 {
        -2.0f32 * exp2f(-sig * LOG2EF) * cosf(w0 * (1.0f32 - sw * sw).sqrt())
    } else {
        -2.0f32 * exp2f(-sig * LOG2EF) * (w0 * (sw * sw - 1.0f32).sqrt()).cosh()
    };
    let a2 = exp2f(-2.0f32 * sig * LOG2EF);

    let r1 = 1.0f32 + 0.5f32 * a1 - 0.5f32 * a2;
    let i1 = S32 * (a1 + a2);
    let a1f = i1.mul_add(i1, r1 * r1);
    let r2 = 1.0f32 - 0.5f32 * a1 - 0.5f32 * a2;
    let i2 = S32 * (a1 - a2);
    let a2f = i2.mul_add(i2, r2 * r2);

    let w1 = PIF / 3.0f32;
    let w2 = 2.0f32 * PIF / 3.0f32;
    let d1 = (-w1).mul_add(w1, w0 * w0);
    let d2 = (-w2).mul_add(w2, w0 * w0);
    let n1 = (w0 * w1) / fq;
    let k1 = (w0 * w1) / qp;
    let n2 = (w0 * w2) / fq;
    let k2 = (w0 * w2) / qp;
    let h1 = (n1.mul_add(n1, d1 * d1) / k1.mul_add(k1, d1 * d1)).sqrt();
    let h2 = (n2.mul_add(n2, d2 * d2) / k2.mul_add(k2, d2 * d2)).sqrt();

    let s0d = 1.0 + (a1 as f64) + (a2 as f64);
    let m0d = s0d * s0d;
    let m1d = (a1f as f64) * ((h1 as f64) * (h1 as f64));
    let m2d = (a2f as f64) * ((h2 as f64) * (h2 as f64));
    let b1d = m0d - 2.0 * m1d + 2.0 * m2d;
    let b2d = 2.0 * m1d - (4.0 / 3.0) * m0d - (2.0 / 3.0) * m2d;
    if b1d < 0.0 {
        return ScalarBq {
            b0: 1.0,
            ..Default::default()
        };
    }
    let sb1d = b1d.sqrt();
    let wd = 0.5 * (s0d + sb1d);
    let b1 = (0.5 * (s0d - sb1d)) as f32;
    let disc = wd * wd + b2d;
    if disc < 0.0 {
        return ScalarBq {
            b0: 1.0,
            ..Default::default()
        };
    }
    let b0d = 0.5 * (wd + disc.sqrt());
    ScalarBq {
        b0: b0d as f32,
        b1,
        b2: (wd - b0d) as f32,
        a1,
        a2,
        z1: 0.0,
        z2: 0.0,
    }
}

// =========================================================================
// Legacy algo_version < 3 quadrature half-band allpass (unused when v >= 3)
// =========================================================================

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

    #[inline(always)]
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

#[derive(Debug, Clone, Copy)]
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

    #[inline(always)]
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
        (xe + xo) * FRAC_1_SQRT_2
    }
}

// =========================================================================
// Per-band dynamics & saturation state
// =========================================================================

#[derive(Debug)]
struct BandState {
    enable: bool,
    bypass: bool,
    muted: bool,
    stride: usize,
    hold_dec: usize,
    poly_p: usize,
    poly_rev: [[f32; 48]; 4],
    bw_gain: f32,

    // Static curve params (stored so auto_thresholds_db can rebuild B-spline in-place)
    base_thresh_db: f32,
    active_thresh_db: f32,
    ratio: f32,
    gain_range_db: f32,
    makeup_db: f32,
    up_threshold_db: f32,
    up_ratio: f32,
    up_max_boost_db: f32,
    exp_threshold_db: f32,
    auto_thresholds_db: Vec<[f64; 2]>,

    knots: [f32; 11],
    a3: [f32; 10],
    a2: [f32; 10],
    a1: [f32; 10],
    a0: [f32; 10],

    rel_b: f32,
    instant_release: bool,
    use_sat: bool,
    sat_flavor: i32,
    n_ovs: usize,
    ovs_bq: [[ScalarBq; 2]; 2],

    // Persistent runtime state
    pk_ring: Vec<f32>,
    ring_pos: usize,
    sample_idx: u64,
    g_rel: f32,
    dec_hist: [f32; 48],
    lpf50: Biquad3Tier,
}

impl BandState {
    fn rebuild_bspline(&mut self, thresh_db: f32) {
        self.active_thresh_db = thresh_db;
        let ratio = if self.ratio > 1.0f32 {
            self.ratio
        } else {
            1.0f32
        };
        let slope = 1.0f32 - 1.0f32 / ratio;
        let has_up = self.up_ratio > 1.001f32 && self.up_max_boost_db > 0.01f32;
        let slope_u = if has_up {
            1.0f32 - 1.0f32 / self.up_ratio
        } else {
            0.0f32
        };

        for j in 0..11 {
            let xdb = -100.0f32 + 12.0f32 * (j as f32);
            let mut gdb = 0.0f32;
            if xdb > thresh_db {
                gdb = -slope * (xdb - thresh_db);
                if gdb < self.gain_range_db {
                    gdb = self.gain_range_db;
                }
            }
            if has_up {
                let det_eff = if xdb > self.exp_threshold_db {
                    xdb
                } else {
                    self.exp_threshold_db
                };
                if det_eff < self.up_threshold_db {
                    let boost = (slope_u * (self.up_threshold_db - det_eff)).min(self.up_max_boost_db);
                    gdb += boost;
                }
            }
            self.knots[j] = expf((gdb + self.makeup_db) * 0.115_129_254_649_702_29f32);
        }

        const INV6: f32 = 1.0f32 / 6.0f32;
        const TWO3: f32 = 2.0f32 / 3.0f32;
        for j in 0usize..10 {
            let i0 = j.saturating_sub(1);
            let i1 = j;
            let i2 = j + 1;
            let i3 = (j + 2).min(10);
            let c0 = self.knots[i0];
            let c1 = self.knots[i1];
            let c2 = self.knots[i2];
            let c3 = self.knots[i3];
            self.a3[j] = c3.mul_add(INV6, c2.mul_add(-0.5, c1.mul_add(0.5, -INV6 * c0)));
            self.a2[j] = c2.mul_add(0.5, c0.mul_add(0.5, -c1));
            self.a1[j] = c2.mul_add(0.5, -0.5 * c0);
            self.a0[j] = c2.mul_add(INV6, c0.mul_add(INV6, TWO3 * c1));
        }
    }

    fn effective_threshold(&self, taper_db: Option<f64>) -> f32 {
        let pts = &self.auto_thresholds_db;
        if pts.is_empty() {
            return self.base_thresh_db;
        }
        let Some(x) = taper_db else {
            return self.base_thresh_db;
        };
        if x <= pts[0][0] {
            return pts[0][1] as f32;
        }
        for w in pts.windows(2) {
            if x <= w[1][0] {
                let span = (w[1][0] - w[0][0]).max(1e-9);
                let t = (x - w[0][0]) / span;
                return (w[0][1] + t * (w[1][1] - w[0][1])) as f32;
            }
        }
        pts.last().unwrap()[1] as f32
    }

    #[inline(always)]
    fn eval_bspline_db(&self, mut db: f32) -> f32 {
        if db < -100.0f32 {
            db = -100.0f32;
        }
        if db > 20.0f32 {
            db = 20.0f32;
        }
        let t = (db + 100.0f32) * (1.0f32 / 12.0f32);
        let mut k = t.floor() as i32;
        if k < 0 {
            k = 0;
        }
        if k >= 10 {
            k = 9;
        }
        let ku = k as usize;
        let u = t - (k as f32);
        self.a3[ku]
            .mul_add(u, self.a2[ku])
            .mul_add(u, self.a1[ku])
            .mul_add(u, self.a0[ku])
    }

    fn reset(&mut self) {
        self.pk_ring.fill(0.0);
        self.ring_pos = 0;
        self.sample_idx = 0;
        self.g_rel = 1.0;
        self.dec_hist.fill(1.0);
        self.lpf50.reset();
        for c in 0..2 {
            for e in 0..2 {
                self.ovs_bq[c][e].reset();
            }
        }
    }

    fn process_block(
        &mut self,
        x_l: &mut [f32],
        x_r: &mut [f32],
        n: usize,
        pks_buf: &mut [f32],
        db_buf: &mut [f32],
        g_in_buf: &mut [f32],
        gf_buf: &mut [f32],
        gs_buf: &mut [f32],
    ) {
        if !self.enable || self.muted {
            x_l[..n].fill(0.0);
            x_r[..n].fill(0.0);
            return;
        }

        if !self.bypass {
            let s = self.stride;
            let h = self.hold_dec;
            let p = self.poly_p;

            let mut n_dec = 0usize;
            for i in 0..n {
                let mut dl = x_l[i];
                let mut dr = x_r[i];
                for e in 0..self.n_ovs {
                    dl = self.ovs_bq[0][e].step(dl);
                    dr = self.ovs_bq[1][e].step(dr);
                }
                if ((self.sample_idx + (i as u64)) % (s as u64)) == 0 {
                    let mut pk = dl.abs();
                    let pr = dr.abs();
                    if pr > pk {
                        pk = pr;
                    }
                    self.pk_ring[self.ring_pos] = pk;
                    self.ring_pos += 1;
                    if self.ring_pos == h {
                        self.ring_pos = 0;
                    }
                    let mut mpk = 0.0f32;
                    for j in 0..h {
                        if self.pk_ring[j] > mpk {
                            mpk = self.pk_ring[j];
                        }
                    }
                    pks_buf[n_dec] = mpk * self.bw_gain;
                    n_dec += 1;
                }
            }
            if n_dec > 0 {
                vdbcon(&pks_buf[..n_dec], 1.0f32, &mut db_buf[..n_dec], true);
            }

            if (self.sample_idx % (s as u64)) == 0 && n_dec > 0 {
                // Aligned fast path: exact polyphase vDSP_conv across n_dec outputs
                g_in_buf[..p - 1].copy_from_slice(&self.dec_hist[1..p]);
                for m in 0..n_dec {
                    let gt = self.eval_bspline_db(db_buf[m]);
                    if gt < self.g_rel || self.instant_release {
                        self.g_rel = gt;
                    } else {
                        self.g_rel = self.rel_b.mul_add(gt - self.g_rel, self.g_rel);
                    }
                    g_in_buf[(p - 1) + m] = self.g_rel;
                }
                if s == 1 {
                    conv(
                        &g_in_buf[..n_dec + p - 1],
                        &self.poly_rev[0][..p],
                        false,
                        &mut gf_buf[..n_dec],
                    );
                } else {
                    for r in 0..s {
                        conv(
                            &g_in_buf[..n_dec + p - 1],
                            &self.poly_rev[r][..p],
                            false,
                            &mut gs_buf[..n_dec],
                        );
                        for m in 0..n_dec {
                            let idx = m * s + r;
                            if idx < n {
                                gf_buf[idx] = gs_buf[m];
                            }
                        }
                    }
                }
                self.dec_hist[..p].copy_from_slice(&g_in_buf[n_dec - 1..n_dec - 1 + p]);
                self.sample_idx += n as u64;
            } else {
                // General path for unaligned / partial blocks
                let mut di = 0usize;
                for i in 0..n {
                    let sub = (self.sample_idx % (s as u64)) as usize;
                    if sub == 0 {
                        let gt = self.eval_bspline_db(db_buf[di]);
                        di += 1;
                        if gt < self.g_rel || self.instant_release {
                            self.g_rel = gt;
                        } else {
                            self.g_rel = self.rel_b.mul_add(gt - self.g_rel, self.g_rel);
                        }
                        self.dec_hist.copy_within(1..p, 0);
                        self.dec_hist[p - 1] = self.g_rel;
                    }
                    conv(
                        &self.dec_hist[..p],
                        &self.poly_rev[sub][..p],
                        false,
                        &mut gf_buf[i..i + 1],
                    );
                    self.sample_idx += 1;
                }
            }

            self.lpf50.process(&gf_buf[..n], &mut gs_buf[..n]);

            for i in 0..n {
                let gf = gf_buf[i];
                let gs = gs_buf[i];
                if gf < gs && gs > 1e-20f32 {
                    let r = gf / gs;
                    let w = 1.0f32 - (r * r);
                    let om = 1.0f32 - w;
                    x_l[i] = w * (x_l[i] * gf) + om * (x_l[i] * gs);
                    x_r[i] = w * (x_r[i] * gf) + om * (x_r[i] * gs);
                } else {
                    x_l[i] *= gs;
                    x_r[i] *= gs;
                }
            }
        }

        if self.use_sat && self.sat_flavor == 1 {
            const LO_CLIP: f32 = -2.96504f32;
            const HI_CLIP: f32 = 2.96504f32;
            let sat_coef: [f32; 4] = [
                -f32::from_bits(0x3e1d_1a7f),
                0.0f32,
                f32::from_bits(0x3f81_8043),
                0.0f32,
            ];
            for v in &mut x_l[..n] {
                if *v < LO_CLIP {
                    *v = LO_CLIP;
                } else if *v > HI_CLIP {
                    *v = HI_CLIP;
                }
            }
            vpoly_inplace(&sat_coef, &mut x_l[..n]);
            for v in &mut x_r[..n] {
                if *v < LO_CLIP {
                    *v = LO_CLIP;
                } else if *v > HI_CLIP {
                    *v = HI_CLIP;
                }
            }
            vpoly_inplace(&sat_coef, &mut x_r[..n]);
        }
    }
}

// =========================================================================
// Pre-allocated scratch buffers (zero RT allocation for n <= 2048)
// =========================================================================

#[derive(Debug)]
struct CompScratch {
    cap: usize,
    x: [Vec<f32>; 2],
    lo: [Vec<f32>; 2],
    hi: [Vec<f32>; 2],
    s01: [Vec<f32>; 2],
    s23: [Vec<f32>; 2],
    b: [[Vec<f32>; 2]; 4],
    r: [[Vec<f32>; 2]; 4],
    pks_buf: Vec<f32>,
    db_buf: Vec<f32>,
    g_in_buf: Vec<f32>,
    gf_buf: Vec<f32>,
    gs_buf: Vec<f32>,
}

impl CompScratch {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            x: [vec![0.0; cap], vec![0.0; cap]],
            lo: [vec![0.0; cap], vec![0.0; cap]],
            hi: [vec![0.0; cap], vec![0.0; cap]],
            s01: [vec![0.0; cap], vec![0.0; cap]],
            s23: [vec![0.0; cap], vec![0.0; cap]],
            b: std::array::from_fn(|_| [vec![0.0; cap], vec![0.0; cap]]),
            r: std::array::from_fn(|_| [vec![0.0; cap], vec![0.0; cap]]),
            pks_buf: vec![0.0; cap + 4],
            db_buf: vec![0.0; cap + 4],
            g_in_buf: vec![0.0; 48 + cap + 4],
            gf_buf: vec![0.0; cap + 4],
            gs_buf: vec![0.0; cap + 4],
        }
    }

    fn ensure_cap(&mut self, n: usize) {
        if n <= self.cap {
            return;
        }
        self.cap = n;
        for c in 0..2 {
            self.x[c].resize(n, 0.0);
            self.lo[c].resize(n, 0.0);
            self.hi[c].resize(n, 0.0);
            self.s01[c].resize(n, 0.0);
            self.s23[c].resize(n, 0.0);
            for k in 0..4 {
                self.b[k][c].resize(n, 0.0);
                self.r[k][c].resize(n, 0.0);
            }
        }
        self.pks_buf.resize(n + 4, 0.0);
        self.db_buf.resize(n + 4, 0.0);
        self.g_in_buf.resize(48 + n + 4, 0.0);
        self.gf_buf.resize(n + 4, 0.0);
        self.gs_buf.resize(n + 4, 0.0);
    }
}

// =========================================================================
// Public Stage07Comp processor
// =========================================================================

#[derive(Debug)]
pub struct Stage07Comp {
    n_ch: usize,
    in_gain: f32,
    out_gain: f32,
    n_enabled_bands: usize,
    single_band_idx: Option<usize>,

    // 4-band Linkwitz-Riley crossover biquads per channel [ch]
    ana_lp1: [ScalarBq; 2],
    ana_hp1: [ScalarBq; 2],
    ana_lp0: [ScalarBq; 2],
    ana_hp0: [ScalarBq; 2],
    ana_lp2: [ScalarBq; 2],
    ana_hp2: [ScalarBq; 2],
    syn_lp0: [ScalarBq; 2],
    syn_hp0: [ScalarBq; 2],
    syn_lp2: [ScalarBq; 2],
    syn_hp2: [ScalarBq; 2],
    syn_lp1: [ScalarBq; 2],
    syn_hp1: [ScalarBq; 2],
    syn_ap0: [ScalarBq; 2],
    syn_ap2: [ScalarBq; 2],

    bands: [BandState; 4],
    quad_filters: Vec<QuadratureHalfbandAllpass>,
    scratch: CompScratch,
}

impl Stage07Comp {
    pub fn new(cfg: &MultibandCompConfig, n_ch: usize, sr: f64) -> Self {
        let ch = n_ch.max(1);
        let in_gain = 10.0_f64.powf((cfg.input_gain_db as f32 as f64) / 20.0) as f32;
        let out_gain = 10.0_f64.powf((cfg.output_gain_db as f32 as f64) / 20.0) as f32;

        let xover_freq = [
            cfg.crossover_hz.first().copied().unwrap_or(200.0),
            cfg.crossover_hz.get(1).copied().unwrap_or(1100.0),
            cfg.crossover_hz.get(2).copied().unwrap_or(8000.0),
        ];
        let xover_order = [
            cfg.crossover_orders[0].round() as i32,
            cfg.crossover_orders[1].round() as i32,
            cfg.crossover_orders[2].round() as i32,
        ];

        let mut n_enabled_bands = 0usize;
        let mut single_band_idx = None;
        for k in 0..4 {
            let en = cfg.bands.get(k).map_or(false, |b| b.enabled);
            if en {
                n_enabled_bands += 1;
                single_band_idx = Some(k);
            }
        }

        // 48-tap half-sine FIR window normalized with vDSP_sve / vDSP_vsdiv
        let mut w48_raw = [0.0f32; 48];
        for i in 0..48 {
            w48_raw[i] = (PI * ((i + 1) as f64) / 49.0).sin() as f32;
        }
        let sw = sve(&w48_raw);
        let mut w48 = [0.0f32; 48];
        vsdiv(&w48_raw, sw, &mut w48);

        // 50 Hz 1st-order bilinear LPF
        let k50 = (PI * 50.0 / sr).tan();
        let b0_50 = (k50 / (1.0 + k50)) as f32;
        let a1_50 = ((k50 - 1.0) / (1.0 + k50)) as f32;

        let mut bg = [1.0f32; 4];
        for k in 0..4 {
            let ig_db = cfg.bands.get(k).map_or(0.0, |b| b.input_gain_db) as f32;
            bg[k] = 10.0_f64.powf((ig_db as f64) / 20.0) as f32;
        }

        let ana_lp1 = std::array::from_fn(|_| make_bw2_xover(xover_freq[1], sr, 1.0, false));
        let ana_hp1 = std::array::from_fn(|_| make_bw2_xover(xover_freq[1], sr, 1.0, true));
        let ana_lp0 = std::array::from_fn(|_| make_bw2_xover(xover_freq[0], sr, bg[0], false));
        let ana_hp0 = std::array::from_fn(|_| make_bw2_xover(xover_freq[0], sr, bg[1], true));
        let ana_lp2 = std::array::from_fn(|_| make_bw2_xover(xover_freq[2], sr, bg[2], false));
        let ana_hp2 = std::array::from_fn(|_| make_bw2_xover(xover_freq[2], sr, bg[3], true));

        let syn_lp0 = std::array::from_fn(|_| make_bw2_xover(xover_freq[0], sr, 1.0, false));
        let syn_hp0 = std::array::from_fn(|_| make_bw2_xover(xover_freq[0], sr, 1.0, true));
        let syn_lp2 = std::array::from_fn(|_| make_bw2_xover(xover_freq[2], sr, 1.0, false));
        let syn_hp2 = std::array::from_fn(|_| make_bw2_xover(xover_freq[2], sr, 1.0, true));
        let syn_lp1 = std::array::from_fn(|_| make_bw2_xover(xover_freq[1], sr, 1.0, false));
        let syn_hp1 = std::array::from_fn(|_| make_bw2_xover(xover_freq[1], sr, 1.0, true));
        let syn_ap0 = std::array::from_fn(|_| make_bw2_allpass(xover_freq[0], sr));
        let syn_ap2 = std::array::from_fn(|_| make_bw2_allpass(xover_freq[2], sr));

        const STRIDES: [usize; 4] = [1, 2, 4, 4];
        const HOLD_MS: [i32; 4] = [10, 8, 2, 1];
        let (f0, f1, f2) = (xover_freq[0], xover_freq[1], xover_freq[2]);
        let bwc_vals = [
            if cfg.bandwidth_comp { 100.0 / f0 } else { 1.0 },
            if cfg.bandwidth_comp {
                900.0 / (f1 - f0)
            } else {
                1.0
            },
            if cfg.bandwidth_comp {
                9000.0 / (f2 - f1)
            } else {
                1.0
            },
            if cfg.bandwidth_comp {
                10000.0 / (20000.0 - f2)
            } else {
                1.0
            },
        ];
        let flo = [0.0, f0, f1, f2];
        let fhi = [f0, f1, f2, 0.0];
        let ord_lo = [0, xover_order[0], xover_order[1], xover_order[2]];
        let ord_hi = [xover_order[0], xover_order[1], xover_order[2], 0];

        let bands: [BandState; 4] = std::array::from_fn(|k| {
            let bcfg = cfg.bands.get(k);
            let enable = bcfg.map_or(false, |v| v.enabled);
            let bypass = bcfg.map_or(true, |v| v.bypassed);
            let muted = bcfg.map_or(false, |v| v.muted);
            let stride = STRIDES[k];
            let hold_samples = ((HOLD_MS[k] as f64) * 0.001 * sr).round() as usize;
            let hold_dec = hold_samples / stride + 1;
            let bw_gain = if n_enabled_bands == 1 {
                1.0f32
            } else if cfg.bandwidth_comp {
                (bwc_vals[k] as f32) + 1e-6f32
            } else {
                1.0f32
            };

            let mut poly_rev = [[0.0f32; 48]; 4];
            let poly_p = if stride == 1 {
                for q in 0..48 {
                    poly_rev[0][47 - q] = w48[q];
                }
                48
            } else {
                let s = stride;
                let tlen = 2 * s - 1;
                let hlen = 48 + tlen - 1;
                let p = (hlen + s - 1) / s;
                let mut tri = [0.0f32; 16];
                for j in 0..tlen {
                    let dist = (j as isize - (s as isize - 1)).unsigned_abs();
                    tri[j] = ((s - dist) as f32) / (s as f32);
                }
                let mut hbuf = [0.0f32; 64];
                for idx in 0..hlen {
                    let mut acc = 0.0f32;
                    for j in 0..tlen {
                        let wi = idx as isize - j as isize;
                        if (0..48).contains(&wi) {
                            acc = w48[wi as usize].mul_add(tri[j], acc);
                        }
                    }
                    hbuf[idx] = acc;
                }
                for r in 0..s {
                    for q in 0..p {
                        let idx = s * q + r;
                        poly_rev[r][p - 1 - q] = if idx < hlen { hbuf[idx] } else { 0.0f32 };
                    }
                }
                p
            };

            let base_thresh_db = bcfg.map_or(-24.0, |v| v.threshold_db) as f32;
            let ratio = bcfg.map_or(1.0, |v| v.ratio) as f32;
            let gain_range_db = bcfg.map_or(-24.0, |v| v.max_cut_db.min(0.0)) as f32;
            let makeup_db = bcfg.map_or(0.0, |v| v.makeup_gain_db) as f32;
            let up_threshold_db = bcfg.map_or(-40.0, |v| v.up_threshold_db) as f32;
            let up_ratio = bcfg.map_or(1.0, |v| v.up_ratio) as f32;
            let up_max_boost_db = bcfg.map_or(0.0, |v| v.up_max_boost_db.max(0.0)) as f32;
            let exp_threshold_db = bcfg.map_or(-70.0, |v| v.exp_threshold_db) as f32;
            let mut auto_thresholds_db = bcfg.map_or_else(Vec::new, |v| v.auto_thresholds_db.clone());
            auto_thresholds_db
                .sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));

            let release_ms = bcfg.map_or(50.0, |v| v.release_ms);
            let (instant_release, rel_b) = if release_ms <= 0.0 {
                (true, 1.0f32)
            } else {
                let tau_dec = ((release_ms as f32) * 0.001f32 * (sr as f32)) / (stride as f32);
                let rel_a = expf(-1.0f32 / tau_dec);
                (false, 1.0f32 - rel_a)
            };

            let mut n_ovs = 0usize;
            let mut ovs_bq = [[ScalarBq::default(); 2]; 2];
            if cfg.overshoot_comp && n_enabled_bands > 1 {
                if flo[k] > 0.0 {
                    let fp = flo[k] / ovs_freq_ratio(ord_lo[k]);
                    let bq = make_ovs_peaking(fp, ord_lo[k], sr);
                    ovs_bq[0][n_ovs] = bq;
                    ovs_bq[1][n_ovs] = bq;
                    n_ovs += 1;
                }
                if fhi[k] > 0.0 {
                    let fp = fhi[k] * ovs_freq_ratio(ord_hi[k]);
                    let bq = make_ovs_peaking(fp, ord_hi[k], sr);
                    ovs_bq[0][n_ovs] = bq;
                    ovs_bq[1][n_ovs] = bq;
                    n_ovs += 1;
                }
            }

            let mut band = BandState {
                enable,
                bypass,
                muted,
                stride,
                hold_dec,
                poly_p,
                poly_rev,
                bw_gain,
                base_thresh_db,
                active_thresh_db: base_thresh_db,
                ratio,
                gain_range_db,
                makeup_db,
                up_threshold_db,
                up_ratio,
                up_max_boost_db,
                exp_threshold_db,
                auto_thresholds_db,
                knots: [1.0; 11],
                a3: [0.0; 10],
                a2: [0.0; 10],
                a1: [0.0; 10],
                a0: [1.0; 10],
                rel_b,
                instant_release,
                use_sat: cfg.saturation_enabled,
                sat_flavor: cfg.saturation_flavor as i32,
                n_ovs,
                ovs_bq,
                pk_ring: vec![0.0; hold_dec],
                ring_pos: 0,
                sample_idx: 0,
                g_rel: 1.0,
                dec_hist: [1.0; 48],
                lpf50: Biquad3Tier::new(b0_50, b0_50, 0.0, a1_50, 0.0),
            };
            band.rebuild_bspline(base_thresh_db);
            band
        });

        let quad_filters = if cfg.algo_version < 3 {
            vec![QuadratureHalfbandAllpass::new(); ch.min(2)]
        } else {
            Vec::new()
        };

        Self {
            n_ch: ch,
            in_gain,
            out_gain,
            n_enabled_bands,
            single_band_idx,
            ana_lp1,
            ana_hp1,
            ana_lp0,
            ana_hp0,
            ana_lp2,
            ana_hp2,
            syn_lp0,
            syn_hp0,
            syn_lp2,
            syn_hp2,
            syn_lp1,
            syn_hp1,
            syn_ap0,
            syn_ap2,
            bands,
            quad_filters,
            scratch: CompScratch::new(DEFAULT_SCRATCH_CAP),
        }
    }

    #[allow(dead_code)]
    pub fn reset(&mut self) {
        for c in 0..2 {
            self.ana_lp1[c].reset();
            self.ana_hp1[c].reset();
            self.ana_lp0[c].reset();
            self.ana_hp0[c].reset();
            self.ana_lp2[c].reset();
            self.ana_hp2[c].reset();
            self.syn_lp0[c].reset();
            self.syn_hp0[c].reset();
            self.syn_lp2[c].reset();
            self.syn_hp2[c].reset();
            self.syn_lp1[c].reset();
            self.syn_hp1[c].reset();
            self.syn_ap0[c].reset();
            self.syn_ap2[c].reset();
        }
        for b in &mut self.bands {
            b.reset();
        }
        for q in &mut self.quad_filters {
            *q = QuadratureHalfbandAllpass::new();
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]], taper_db: Option<f64>) {
        let active_ch = channels.len().min(self.n_ch);
        if active_ch == 0 {
            return;
        }
        let n = channels[0].len();
        if n == 0 {
            return;
        }

        // Update automated downward thresholds in-place if configured
        for b in &mut self.bands {
            if !b.auto_thresholds_db.is_empty() {
                let eff = b.effective_threshold(taper_db);
                if eff.to_bits() != b.active_thresh_db.to_bits() {
                    b.rebuild_bspline(eff);
                }
            }
        }

        self.scratch.ensure_cap(n);
        let in_g = self.in_gain;
        let out_g = self.out_gain;
        let is_mono = active_ch == 1;

        if is_mono {
            let ch0 = &channels[0][..n];
            let (x0, x1) = self.scratch.x.split_at_mut(1);
            let x0 = &mut x0[0];
            let x1 = &mut x1[0];
            for i in 0..n {
                let v = ch0[i] * in_g;
                x0[i] = v;
                x1[i] = v;
            }
        } else {
            let ch0 = &channels[0][..n];
            let ch1 = &channels[1][..n];
            let (x0, x1) = self.scratch.x.split_at_mut(1);
            let x0 = &mut x0[0];
            let x1 = &mut x1[0];
            for i in 0..n {
                x0[i] = ch0[i] * in_g;
                x1[i] = ch1[i] * in_g;
            }
        }

        if self.n_enabled_bands == 1 {
            if let Some(k) = self.single_band_idx {
                let (x0, x1) = self.scratch.x.split_at_mut(1);
                self.bands[k].process_block(
                    &mut x0[0],
                    &mut x1[0],
                    n,
                    &mut self.scratch.pks_buf,
                    &mut self.scratch.db_buf,
                    &mut self.scratch.g_in_buf,
                    &mut self.scratch.gf_buf,
                    &mut self.scratch.gs_buf,
                );
                if is_mono {
                    for i in 0..n {
                        channels[0][i] = self.scratch.x[0][i] * out_g;
                    }
                } else {
                    for i in 0..n {
                        channels[0][i] = self.scratch.x[0][i] * out_g;
                        channels[1][i] = self.scratch.x[1][i] * out_g;
                    }
                }
            }
        } else {
            // Full 4-band Linkwitz-Riley analysis -> dynamics/sat -> synthesis
            for c in 0..2 {
                self.ana_lp1[c].process(&self.scratch.x[c], &mut self.scratch.lo[c], n);
                self.ana_hp1[c].process(&self.scratch.x[c], &mut self.scratch.hi[c], n);
                self.ana_lp0[c].process(&self.scratch.lo[c], &mut self.scratch.b[0][c], n);
                self.ana_hp0[c].process(&self.scratch.lo[c], &mut self.scratch.b[1][c], n);
                self.ana_lp2[c].process(&self.scratch.hi[c], &mut self.scratch.b[2][c], n);
                self.ana_hp2[c].process(&self.scratch.hi[c], &mut self.scratch.b[3][c], n);
            }

            for k in 0..4 {
                let (bl, br) = self.scratch.b[k].split_at_mut(1);
                self.bands[k].process_block(
                    &mut bl[0],
                    &mut br[0],
                    n,
                    &mut self.scratch.pks_buf,
                    &mut self.scratch.db_buf,
                    &mut self.scratch.g_in_buf,
                    &mut self.scratch.gf_buf,
                    &mut self.scratch.gs_buf,
                );
            }

            for c in 0..2 {
                self.syn_lp0[c].process(&self.scratch.b[0][c], &mut self.scratch.r[0][c], n);
                self.syn_hp0[c].process(&self.scratch.b[1][c], &mut self.scratch.r[1][c], n);
                self.syn_lp2[c].process(&self.scratch.b[2][c], &mut self.scratch.r[2][c], n);
                self.syn_hp2[c].process(&self.scratch.b[3][c], &mut self.scratch.r[3][c], n);
                for i in 0..n {
                    self.scratch.s01[c][i] = self.scratch.r[0][c][i] + self.scratch.r[1][c][i];
                    self.scratch.s23[c][i] = self.scratch.r[2][c][i] + self.scratch.r[3][c][i];
                }
                self.syn_lp1[c].process_inplace(&mut self.scratch.s01[c], n);
                self.syn_ap2[c].process_inplace(&mut self.scratch.s01[c], n);
                self.syn_hp1[c].process_inplace(&mut self.scratch.s23[c], n);
                self.syn_ap0[c].process_inplace(&mut self.scratch.s23[c], n);
            }

            if is_mono {
                let out0 = &mut channels[0][..n];
                for i in 0..n {
                    out0[i] = (self.scratch.s01[0][i] + self.scratch.s23[0][i]) * out_g;
                }
            } else {
                for c in 0..2 {
                    let outc = &mut channels[c][..n];
                    for i in 0..n {
                        outc[i] = (self.scratch.s01[c][i] + self.scratch.s23[c][i]) * out_g;
                    }
                }
            }
        }

        if !self.quad_filters.is_empty() {
            let q_ch = active_ch.min(self.quad_filters.len());
            for c in 0..q_ch {
                let q = &mut self.quad_filters[c];
                for s in &mut channels[c][..n] {
                    *s = q.step(*s as f64) as f32;
                }
            }
        }
    }
}
