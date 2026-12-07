// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact portable pure-Rust reimplementation of macOS ARM64
//! Accelerate `vDSP_biquadm` (multi-channel biquad IIR) and the shared
//! single-channel 3-tier lookahead TDF-II biquad ([`Biquad3Tier`]).
//!
//! Faithfully reproduces:
//! - Even/paired channel vectorized TDF-II (`z2 = fma(-a2, y, b2 * x)`)
//! - Odd trailing channel 3-tier `8 -> 4 -> scalar` lookahead (`H[8], C1[8], C2[8]`)
//! - `N == 1` scalar fallback `z2` operand flip (`z2 = fma(b2, x, -a2 * y)`)
//! - Exact DF-I -> TDF-II state synchronization on dynamic coefficient updates

#![allow(clippy::needless_range_loop)]

/// Computes 8-tap impulse response `H[0..8]` and state-propagation tables
/// `C1[0..8]`, `C2[0..8]` in `f64`, then rounds each entry to `f32`.
fn build_lookahead_tables(cd: [f64; 5]) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let [b0, b1, b2, a1, a2] = cd;
    let mut hd = [0.0f64; 8];
    let mut c1d = [0.0f64; 8];
    let mut c2d = [0.0f64; 8];

    let mut z1d = 0.0f64;
    let mut z2d = 0.0f64;
    for i in 0..8 {
        let xi = if i == 0 { 1.0 } else { 0.0 };
        let out = b0 * xi + z1d;
        z1d = b1 * xi - a1 * out + z2d;
        z2d = b2 * xi - a2 * out;
        hd[i] = out;
    }

    c1d[0] = 1.0;
    c1d[1] = -a1;
    c2d[0] = 0.0;
    c2d[1] = 1.0;
    for i in 2..8 {
        c1d[i] = -a1 * c1d[i - 1] - a2 * c1d[i - 2];
        c2d[i] = -a1 * c2d[i - 1] - a2 * c2d[i - 2];
    }

    let mut h = [0.0f32; 8];
    let mut c1 = [0.0f32; 8];
    let mut c2 = [0.0f32; 8];
    for i in 0..8 {
        h[i] = hd[i] as f32;
        c1[i] = c1d[i] as f32;
        c2[i] = c2d[i] as f32;
    }
    (h, c1, c2)
}

// =========================================================================
// 1. Standalone single-channel 3-tier lookahead TDF-II biquad
// =========================================================================

/// Single-channel 3-tier (`8 -> 4 -> scalar`) lookahead TDF-II biquad matching
/// macOS AudioDSP's internal scalar/vectorized single-channel biquad kernel
/// to literal 0 ULP.
///
/// Reused across stages `01_Norm`, `02_VirtBass`, `03_Tone1`, `05_Tone2`,
/// `06_VolT`, `07_Comp`, and `10a_LSM`.
#[derive(Clone, Debug)]
pub struct Biquad3Tier {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    h: [f32; 8],
    c1: [f32; 8],
    c2: [f32; 8],
    z1: f32,
    z2: f32,
}

impl Biquad3Tier {
    /// Creates a new 3-tier TDF-II biquad from single-precision coefficients
    /// `[b0, b1, b2, a1, a2]` (zero initial delay state).
    pub fn new(b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> Self {
        let (h, c1, c2) = build_lookahead_tables([
            b0 as f64,
            b1 as f64,
            b2 as f64,
            a1 as f64,
            a2 as f64,
        ]);
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            h,
            c1,
            c2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Updates single-precision coefficients `[b0, b1, b2, a1, a2]` and rebuilds
    /// the 3-tier lookahead tables while preserving internal delay state `(z1, z2)`.
    pub fn set_coeffs_keep_state(&mut self, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
        let (h, c1, c2) = build_lookahead_tables([
            b0 as f64,
            b1 as f64,
            b2 as f64,
            a1 as f64,
            a2 as f64,
        ]);
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
        self.h = h;
        self.c1 = c1;
        self.c2 = c2;
    }

    /// Resets internal TDF-II delay registers `(z1, z2)` to `0.0`.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Filters `x` into `y` (processes `n = x.len().min(y.len())` samples).
    pub fn process(&mut self, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let h = &self.h;
        let c1 = &self.c1;
        let c2 = &self.c2;
        let mut z1 = self.z1;
        let mut z2 = self.z2;
        let mut i = 0usize;

        // Tier 1: 8-sample lookahead blocks
        while i + 8 <= n {
            let xb = &x[i..i + 8];
            let yb = &mut y[i..i + 8];
            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }
            for k in 4..8 {
                let mut a_acc = h[k] * xb[0];
                a_acc = h[k - 1].mul_add(xb[1], a_acc);
                a_acc = h[k - 2].mul_add(xb[2], a_acc);
                a_acc = h[k - 3].mul_add(xb[3], a_acc);
                a_acc = c1[k].mul_add(z1, a_acc);

                let mut b_acc = h[k - 4] * xb[4];
                b_acc = c2[k].mul_add(z2, b_acc);
                if k >= 5 {
                    b_acc = h[k - 5].mul_add(xb[5], b_acc);
                }
                if k >= 6 {
                    b_acc = h[k - 6].mul_add(xb[6], b_acc);
                }
                if k >= 7 {
                    b_acc = h[k - 7].mul_add(xb[7], b_acc);
                }
                yb[k] = a_acc + b_acc;
            }
            z1 = (-a1).mul_add(yb[7], (-a2).mul_add(yb[6], b1.mul_add(xb[7], b2 * xb[6])));
            z2 = (-a2).mul_add(yb[7], b2 * xb[7]);
            i += 8;
        }

        // Tier 2: 4-sample lookahead block
        while i + 4 <= n {
            let xb = &x[i..i + 4];
            let yb = &mut y[i..i + 4];
            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }
            z1 = (-a1).mul_add(yb[3], (-a2).mul_add(yb[2], b1.mul_add(xb[3], b2 * xb[2])));
            z2 = (-a2).mul_add(yb[3], b2 * xb[3]);
            i += 4;
        }

        // Tier 3: 1..3-sample scalar tail (z2 = fma(b2, xi, -a2 * yi))
        while i < n {
            let xi = x[i];
            let yi = b0.mul_add(xi, z1);
            z1 = (-a1).mul_add(yi, b1.mul_add(xi, z2));
            z2 = b2.mul_add(xi, (-a2) * yi);
            y[i] = yi;
            i += 1;
        }

        self.z1 = z1;
        self.z2 = z2;
    }

    /// Filters `buf` in-place using the exact same 3-tier lookahead kernel.
    pub fn process_inplace(&mut self, buf: &mut [f32]) {
        let n = buf.len();
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let h = &self.h;
        let c1 = &self.c1;
        let c2 = &self.c2;
        let mut z1 = self.z1;
        let mut z2 = self.z2;
        let mut i = 0usize;

        while i + 8 <= n {
            let mut xb = [0.0f32; 8];
            xb.copy_from_slice(&buf[i..i + 8]);
            let mut yb = [0.0f32; 8];
            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }
            for k in 4..8 {
                let mut a_acc = h[k] * xb[0];
                a_acc = h[k - 1].mul_add(xb[1], a_acc);
                a_acc = h[k - 2].mul_add(xb[2], a_acc);
                a_acc = h[k - 3].mul_add(xb[3], a_acc);
                a_acc = c1[k].mul_add(z1, a_acc);

                let mut b_acc = h[k - 4] * xb[4];
                b_acc = c2[k].mul_add(z2, b_acc);
                if k >= 5 {
                    b_acc = h[k - 5].mul_add(xb[5], b_acc);
                }
                if k >= 6 {
                    b_acc = h[k - 6].mul_add(xb[6], b_acc);
                }
                if k >= 7 {
                    b_acc = h[k - 7].mul_add(xb[7], b_acc);
                }
                yb[k] = a_acc + b_acc;
            }
            buf[i..i + 8].copy_from_slice(&yb);
            z1 = (-a1).mul_add(yb[7], (-a2).mul_add(yb[6], b1.mul_add(xb[7], b2 * xb[6])));
            z2 = (-a2).mul_add(yb[7], b2 * xb[7]);
            i += 8;
        }

        while i + 4 <= n {
            let mut xb = [0.0f32; 4];
            xb.copy_from_slice(&buf[i..i + 4]);
            let mut yb = [0.0f32; 4];
            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }
            buf[i..i + 4].copy_from_slice(&yb);
            z1 = (-a1).mul_add(yb[3], (-a2).mul_add(yb[2], b1.mul_add(xb[3], b2 * xb[2])));
            z2 = (-a2).mul_add(yb[3], b2 * xb[3]);
            i += 4;
        }

        while i < n {
            let xi = buf[i];
            let yi = b0.mul_add(xi, z1);
            z1 = (-a1).mul_add(yi, b1.mul_add(xi, z2));
            z2 = b2.mul_add(xi, (-a2) * yi);
            buf[i] = yi;
            i += 1;
        }

        self.z1 = z1;
        self.z2 = z2;
    }
}

// =========================================================================
// 2. Multi-channel `vDSP_biquadm` setup & processor
// =========================================================================

#[derive(Clone, Debug)]
struct BiquadmSec {
    cd: [f64; 5],
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    h: [f32; 8],
    c1: [f32; 8],
    c2: [f32; 8],
    z1: f32,
    z2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadmSec {
    fn from_f64(cd: [f64; 5]) -> Self {
        let (h, c1, c2) = build_lookahead_tables(cd);
        Self {
            cd,
            b0: cd[0] as f32,
            b1: cd[1] as f32,
            b2: cd[2] as f32,
            a1: cd[3] as f32,
            a2: cd[4] as f32,
            h,
            c1,
            c2,
            z1: 0.0,
            z2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn rebuild_tables(&mut self) {
        self.b0 = self.cd[0] as f32;
        self.b1 = self.cd[1] as f32;
        self.b2 = self.cd[2] as f32;
        self.a1 = self.cd[3] as f32;
        self.a2 = self.cd[4] as f32;
        let (h, c1, c2) = build_lookahead_tables(self.cd);
        self.h = h;
        self.c1 = c1;
        self.c2 = c2;
    }

    fn sync_tdf2_from_df1(&mut self) {
        let b1 = self.cd[1];
        let b2 = self.cd[2];
        let a1 = self.cd[3];
        let a2 = self.cd[4];
        self.z1 = (b1 * (self.x1 as f64) + b2 * (self.x2 as f64)
            - a1 * (self.y1 as f64)
            - a2 * (self.y2 as f64)) as f32;
        self.z2 = (b2 * (self.x1 as f64) - a2 * (self.y1 as f64)) as f32;
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// 3-tier lookahead TDF-II kernel for a single unit-stride planar channel
    /// (also maintains DF-I state `(x1, x2, y1, y2)` for dynamic coeff updates).
    fn process_tier3(&mut self, x: &[f32], y: &mut [f32], n: usize) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let h = &self.h;
        let c1 = &self.c1;
        let c2 = &self.c2;

        let mut z1 = self.z1;
        let mut z2 = self.z2;
        let mut x1 = self.x1;
        let mut x2 = self.x2;
        let mut y1 = self.y1;
        let mut y2 = self.y2;
        let mut i = 0usize;

        while i + 8 <= n {
            let xb = &x[i..i + 8];
            let yb = &mut y[i..i + 8];

            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }
            for k in 4..8 {
                let mut a_acc = h[k] * xb[0];
                a_acc = h[k - 1].mul_add(xb[1], a_acc);
                a_acc = h[k - 2].mul_add(xb[2], a_acc);
                a_acc = h[k - 3].mul_add(xb[3], a_acc);
                a_acc = c1[k].mul_add(z1, a_acc);

                let mut b_acc = h[k - 4] * xb[4];
                b_acc = c2[k].mul_add(z2, b_acc);
                if k >= 5 {
                    b_acc = h[k - 5].mul_add(xb[5], b_acc);
                }
                if k >= 6 {
                    b_acc = h[k - 6].mul_add(xb[6], b_acc);
                }
                if k >= 7 {
                    b_acc = h[k - 7].mul_add(xb[7], b_acc);
                }
                yb[k] = a_acc + b_acc;
            }

            x1 = xb[7];
            x2 = xb[6];
            y1 = yb[7];
            y2 = yb[6];
            z1 = (-a1).mul_add(y1, (-a2).mul_add(y2, b1.mul_add(x1, b2 * x2)));
            z2 = (-a2).mul_add(y1, b2 * x1);
            i += 8;
        }

        while i + 4 <= n {
            let xb = &x[i..i + 4];
            let yb = &mut y[i..i + 4];

            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }

            x1 = xb[3];
            x2 = xb[2];
            y1 = yb[3];
            y2 = yb[2];
            z1 = (-a1).mul_add(y1, (-a2).mul_add(y2, b1.mul_add(x1, b2 * x2)));
            z2 = (-a2).mul_add(y1, b2 * x1);
            i += 4;
        }

        while i < n {
            let xi = x[i];
            let yi = b0.mul_add(xi, z1);
            z1 = (-a1).mul_add(yi, b1.mul_add(xi, z2));
            z2 = b2.mul_add(xi, (-a2) * yi);
            x2 = x1;
            x1 = xi;
            y2 = y1;
            y1 = yi;
            y[i] = yi;
            i += 1;
        }

        self.z1 = z1;
        self.z2 = z2;
        self.x1 = x1;
        self.x2 = x2;
        self.y1 = y1;
        self.y2 = y2;
    }

    fn process_tier3_inplace(&mut self, buf: &mut [f32], n: usize) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let h = &self.h;
        let c1 = &self.c1;
        let c2 = &self.c2;

        let mut z1 = self.z1;
        let mut z2 = self.z2;
        let mut x1 = self.x1;
        let mut x2 = self.x2;
        let mut y1 = self.y1;
        let mut y2 = self.y2;
        let mut i = 0usize;

        while i + 8 <= n {
            let mut xb = [0.0f32; 8];
            xb.copy_from_slice(&buf[i..i + 8]);
            let mut yb = [0.0f32; 8];

            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }
            for k in 4..8 {
                let mut a_acc = h[k] * xb[0];
                a_acc = h[k - 1].mul_add(xb[1], a_acc);
                a_acc = h[k - 2].mul_add(xb[2], a_acc);
                a_acc = h[k - 3].mul_add(xb[3], a_acc);
                a_acc = c1[k].mul_add(z1, a_acc);

                let mut b_acc = h[k - 4] * xb[4];
                b_acc = c2[k].mul_add(z2, b_acc);
                if k >= 5 {
                    b_acc = h[k - 5].mul_add(xb[5], b_acc);
                }
                if k >= 6 {
                    b_acc = h[k - 6].mul_add(xb[6], b_acc);
                }
                if k >= 7 {
                    b_acc = h[k - 7].mul_add(xb[7], b_acc);
                }
                yb[k] = a_acc + b_acc;
            }

            buf[i..i + 8].copy_from_slice(&yb);
            x1 = xb[7];
            x2 = xb[6];
            y1 = yb[7];
            y2 = yb[6];
            z1 = (-a1).mul_add(y1, (-a2).mul_add(y2, b1.mul_add(x1, b2 * x2)));
            z2 = (-a2).mul_add(y1, b2 * x1);
            i += 8;
        }

        while i + 4 <= n {
            let mut xb = [0.0f32; 4];
            xb.copy_from_slice(&buf[i..i + 4]);
            let mut yb = [0.0f32; 4];

            for k in 0..4 {
                let mut acc = h[k] * xb[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(xb[j], acc);
                }
                acc = c1[k].mul_add(z1, acc);
                acc = c2[k].mul_add(z2, acc);
                yb[k] = acc;
            }

            buf[i..i + 4].copy_from_slice(&yb);
            x1 = xb[3];
            x2 = xb[2];
            y1 = yb[3];
            y2 = yb[2];
            z1 = (-a1).mul_add(y1, (-a2).mul_add(y2, b1.mul_add(x1, b2 * x2)));
            z2 = (-a2).mul_add(y1, b2 * x1);
            i += 4;
        }

        while i < n {
            let xi = buf[i];
            let yi = b0.mul_add(xi, z1);
            z1 = (-a1).mul_add(yi, b1.mul_add(xi, z2));
            z2 = b2.mul_add(xi, (-a2) * yi);
            x2 = x1;
            x1 = xi;
            y2 = y1;
            y1 = yi;
            buf[i] = yi;
            i += 1;
        }

        self.z1 = z1;
        self.z2 = z2;
        self.x1 = x1;
        self.x2 = x2;
        self.y1 = y1;
        self.y2 = y2;
    }
}

/// Bit-exact macOS ARM64 `vDSP_biquadm_Setup` (planar unit-stride multi-channel
/// cascaded biquad filter).
#[derive(Clone, Debug)]
pub struct BiquadmSetup {
    num_sections: usize,
    num_channels: usize,
    secs: Vec<BiquadmSec>, // [sec * num_channels + ch]
}

impl BiquadmSetup {
    /// Creates a multi-channel biquad setup matching `vDSP_biquadm_CreateSetup`.
    ///
    /// `coeffs` contains `num_sections * num_channels * 5` double-precision
    /// values laid out in `[section][channel][b0, b1, b2, a1, a2]` order.
    pub fn new(coeffs: &[f64], num_sections: usize, num_channels: usize) -> Self {
        let total = num_sections * num_channels;
        assert!(
            coeffs.len() >= total * 5,
            "BiquadmSetup::new: coeffs slice too short ({} < {})",
            coeffs.len(),
            total * 5
        );
        let mut secs = Vec::with_capacity(total);
        for idx in 0..total {
            let base = idx * 5;
            secs.push(BiquadmSec::from_f64([
                coeffs[base],
                coeffs[base + 1],
                coeffs[base + 2],
                coeffs[base + 3],
                coeffs[base + 4],
            ]));
        }
        Self {
            num_sections,
            num_channels,
            secs,
        }
    }

    /// Resets all section/channel delay states to `0.0` (`vDSP_biquadm_ResetState`).
    pub fn reset_state(&mut self) {
        for sec in &mut self.secs {
            sec.reset();
        }
    }

    /// Updates a sub-grid of coefficients from single-precision values and
    /// re-synchronizes TDF-II delay registers from DF-I state
    /// (`vDSP_biquadm_SetCoefficientsSingle`).
    pub fn set_coefficients_f32(
        &mut self,
        coeffs: &[f32],
        start_sec: usize,
        start_ch: usize,
        n_sec: usize,
        n_ch: usize,
    ) {
        let c_total = self.num_channels;
        let s_total = self.num_sections;
        for s in 0..n_sec {
            let sec_idx = start_sec + s;
            if sec_idx >= s_total {
                break;
            }
            for c in 0..n_ch {
                let ch_idx = start_ch + c;
                if ch_idx >= c_total {
                    break;
                }
                let p_base = (s * n_ch + c) * 5;
                let sec = &mut self.secs[sec_idx * c_total + ch_idx];
                for k in 0..5 {
                    sec.cd[k] = coeffs[p_base + k] as f64;
                }
                sec.rebuild_tables();
                sec.sync_tdf2_from_df1();
            }
        }
    }

    /// Filters `n` planar unit-stride samples from `inputs` into `outputs`
    /// (`vDSP_biquadm` with `IX = 1, IY = 1`).
    pub fn process(&mut self, inputs: &[&[f32]], outputs: &mut [&mut [f32]], n: usize) {
        let s_count = self.num_sections;
        let c_count = self.num_channels;
        if n == 0 || s_count == 0 || c_count == 0 {
            return;
        }
        assert!(inputs.len() >= c_count && outputs.len() >= c_count);

        if n >= 2 {
            let n_paired = c_count & !1;
            if n_paired > 0 {
                for i in 0..n {
                    for c in 0..n_paired {
                        let mut x = inputs[c][i];
                        for s in 0..s_count {
                            let sec = &mut self.secs[s * c_count + c];
                            let y = sec.b0.mul_add(x, sec.z1);
                            sec.z1 = (-sec.a1).mul_add(y, sec.b1.mul_add(x, sec.z2));
                            sec.z2 = (-sec.a2).mul_add(y, sec.b2 * x);
                            sec.x2 = sec.x1;
                            sec.x1 = x;
                            sec.y2 = sec.y1;
                            sec.y1 = y;
                            x = y;
                        }
                        outputs[c][i] = x;
                    }
                }
            }

            if (c_count & 1) != 0 {
                let c = c_count - 1;
                for s in 0..s_count {
                    let sec = &mut self.secs[s * c_count + c];
                    if s == 0 {
                        sec.process_tier3(inputs[c], outputs[c], n);
                    } else {
                        sec.process_tier3_inplace(outputs[c], n);
                    }
                }
            }
        } else {
            // N == 1 scalar fallback path with exact z2 operand flip:
            // z2 = fma(b2, x, -a2 * y)
            for c in 0..c_count {
                let mut x = inputs[c][0];
                for s in 0..s_count {
                    let sec = &mut self.secs[s * c_count + c];
                    let y = sec.b0.mul_add(x, sec.z1);
                    sec.z1 = (-sec.a1).mul_add(y, sec.b1.mul_add(x, sec.z2));
                    sec.z2 = sec.b2.mul_add(x, (-sec.a2) * y);
                    sec.x2 = sec.x1;
                    sec.x1 = x;
                    sec.y2 = sec.y1;
                    sec.y1 = y;
                    x = y;
                }
                outputs[c][0] = x;
            }
        }
    }

    /// Filters `n` planar unit-stride samples in-place across `buffers`.
    pub fn process_inplace(&mut self, buffers: &mut [&mut [f32]], n: usize) {
        let s_count = self.num_sections;
        let c_count = self.num_channels;
        if n == 0 || s_count == 0 || c_count == 0 {
            return;
        }
        assert!(buffers.len() >= c_count);

        if n >= 2 {
            let n_paired = c_count & !1;
            if n_paired > 0 {
                for i in 0..n {
                    for c in 0..n_paired {
                        let mut x = buffers[c][i];
                        for s in 0..s_count {
                            let sec = &mut self.secs[s * c_count + c];
                            let y = sec.b0.mul_add(x, sec.z1);
                            sec.z1 = (-sec.a1).mul_add(y, sec.b1.mul_add(x, sec.z2));
                            sec.z2 = (-sec.a2).mul_add(y, sec.b2 * x);
                            sec.x2 = sec.x1;
                            sec.x1 = x;
                            sec.y2 = sec.y1;
                            sec.y1 = y;
                            x = y;
                        }
                        buffers[c][i] = x;
                    }
                }
            }

            if (c_count & 1) != 0 {
                let c = c_count - 1;
                for s in 0..s_count {
                    let sec = &mut self.secs[s * c_count + c];
                    sec.process_tier3_inplace(buffers[c], n);
                }
            }
        } else {
            for c in 0..c_count {
                let mut x = buffers[c][0];
                for s in 0..s_count {
                    let sec = &mut self.secs[s * c_count + c];
                    let y = sec.b0.mul_add(x, sec.z1);
                    sec.z1 = (-sec.a1).mul_add(y, sec.b1.mul_add(x, sec.z2));
                    sec.z2 = sec.b2.mul_add(x, (-sec.a2) * y);
                    sec.x2 = sec.x1;
                    sec.x1 = x;
                    sec.y2 = sec.y1;
                    sec.y1 = y;
                    x = y;
                }
                buffers[c][0] = x;
            }
        }
    }
}
