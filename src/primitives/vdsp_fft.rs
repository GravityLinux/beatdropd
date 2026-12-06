// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact portable pure-Rust reimplementation of macOS ARM64
//! Accelerate 64-byte-aligned AMX Bailey 2-step matrix-multiply DFT routines
//! for the 2 exact sizes used by the 10-stage acoustic DSP pipeline:
//! - [`DftZop320`]  (`vDSP_DFT_zop`,  M = 320 = 16 x 20 complex DFT)
//! - [`DftZrop640`] (`vDSP_DFT_zrop`, N = 640 real DFT, 320 split-complex bins)

const PI: f64 = core::f64::consts::PI;

const ORD16: [usize; 16] = [0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8];

const TW_Q1_640: [[u32; 2]; 161] = [
    [0x3f800000, 0x00000000], [0x3f7ffcd7, 0x3c20d8d3], [0x3f7ff35e, 0x3ca0d6d7], [0x3f7fe394, 0x3cf13d4c],
    [0x3f7fcd79, 0x3d20cee7], [0x3f7fb10f, 0x3d48fb30], [0x3f7f8e56, 0x3d712283], [0x3f7f654e, 0x3d8ca1f1],
    [0x3f7f35f9, 0x3da0af2a], [0x3f7f0059, 0x3db4b86b], [0x3f7ec46d, 0x3dc8bd36], [0x3f7e8238, 0x3ddcbd0d],
    [0x3f7e39bc, 0x3df0b773], [0x3f7deafa, 0x3e0255f4], [0x3f7d95f4, 0x3e0c4cf6], [0x3f7d3aac, 0x3e164083],
    [0x3f7cd925, 0x3e20305c], [0x3f7c7160, 0x3e2a1c40], [0x3f7c0361, 0x3e3403f1], [0x3f7b8f2a, 0x3e3de731],
    [0x3f7b14be, 0x3e47c5c2], [0x3f7a9421, 0x3e519f66], [0x3f7a0d54, 0x3e5b73dc], [0x3f79805c, 0x3e6542e9],
    [0x3f78ed3c, 0x3e6f0c4e], [0x3f7853f8, 0x3e78cfcd], [0x3f77b493, 0x3e814694], [0x3f770f11, 0x3e862211],
    [0x3f766377, 0x3e8afa3e], [0x3f75b1c9, 0x3e8fcefe], [0x3f74fa0b, 0x3e94a031], [0x3f743c41, 0x3e996dba],
    [0x3f737871, 0x3e9e377a], [0x3f72ae9e, 0x3ea2fd52], [0x3f71decf, 0x3ea7bf25], [0x3f710908, 0x3eac7cd4],
    [0x3f702d4f, 0x3eb13642], [0x3f6f4ba8, 0x3eb5eb4f], [0x3f6e641a, 0x3eba9be1], [0x3f6d76aa, 0x3ebf47d7],
    [0x3f6c835e, 0x3ec3ef16], [0x3f6b8a3d, 0x3ec8917e], [0x3f6a8b4b, 0x3ecd2ef4], [0x3f698690, 0x3ed1c75a],
    [0x3f687c12, 0x3ed65a92], [0x3f676bd8, 0x3edae880], [0x3f6655e7, 0x3edf7108], [0x3f653a48, 0x3ee3f40d],
    [0x3f641901, 0x3ee87172], [0x3f62f219, 0x3eece91a], [0x3f61c597, 0x3ef15aea], [0x3f609384, 0x3ef5c6c6],
    [0x3f5f5be6, 0x3efa2c91], [0x3f5e1ec5, 0x3efe8c30], [0x3f5cdc29, 0x3f0172c4], [0x3f5b941a, 0x3f039c3d],
    [0x3f5a46a0, 0x3f05c277], [0x3f58f3c4, 0x3f07e565], [0x3f579b8d, 0x3f0a04f8], [0x3f563e04, 0x3f0c2123],
    [0x3f54db31, 0x3f0e39da], [0x3f53731f, 0x3f104f0e], [0x3f5205d4, 0x3f1260b2], [0x3f50935b, 0x3f146eba],
    [0x3f4f1bbd, 0x3f167918], [0x3f4d9f02, 0x3f187fc0], [0x3f4c1d35, 0x3f1a82a5], [0x3f4a965e, 0x3f1c81b9],
    [0x3f490a87, 0x3f1e7cf1], [0x3f4779bb, 0x3f207440], [0x3f45e403, 0x3f22679a], [0x3f444969, 0x3f2456f1],
    [0x3f42a9f7, 0x3f26423b], [0x3f4105b8, 0x3f282969], [0x3f3f5cb5, 0x3f2a0c73], [0x3f3daef9, 0x3f2beb4a],
    [0x3f3bfc8f, 0x3f2dc5e3], [0x3f3a4582, 0x3f2f9c32], [0x3f3889dc, 0x3f316e2d], [0x3f36c9a9, 0x3f333bc6],
    [0x3f3504f3, 0x3f3504f3], [0x3f333bc6, 0x3f36c9a9], [0x3f316e2c, 0x3f3889dd], [0x3f2f9c32, 0x3f3a4583],
    [0x3f2dc5e2, 0x3f3bfc90], [0x3f2beb49, 0x3f3daefa], [0x3f2a0c72, 0x3f3f5cb5], [0x3f282969, 0x3f4105b8],
    [0x3f26423a, 0x3f42a9f7], [0x3f2456f1, 0x3f444969], [0x3f226799, 0x3f45e403], [0x3f207440, 0x3f4779bc],
    [0x3f1e7cf1, 0x3f490a88], [0x3f1c81b9, 0x3f4a965e], [0x3f1a82a4, 0x3f4c1d35], [0x3f187fc0, 0x3f4d9f02],
    [0x3f167918, 0x3f4f1bbd], [0x3f146eb9, 0x3f50935c], [0x3f1260b2, 0x3f5205d5], [0x3f104f0d, 0x3f53731f],
    [0x3f0e39d9, 0x3f54db32], [0x3f0c2123, 0x3f563e04], [0x3f0a04f7, 0x3f579b8d], [0x3f07e564, 0x3f58f3c4],
    [0x3f05c276, 0x3f5a46a1], [0x3f039c3c, 0x3f5b941b], [0x3f0172c2, 0x3f5cdc2a], [0x3efe8c2d, 0x3f5e1ec6],
    [0x3efa2c8e, 0x3f5f5be7], [0x3ef5c6c3, 0x3f609385], [0x3ef15ae7, 0x3f61c598], [0x3eece917, 0x3f62f21a],
    [0x3ee87172, 0x3f641901], [0x3ee3f40d, 0x3f653a48], [0x3edf7109, 0x3f6655e7], [0x3edae881, 0x3f676bd8],
    [0x3ed65a92, 0x3f687c12], [0x3ed1c759, 0x3f698690], [0x3ecd2ef4, 0x3f6a8b4b], [0x3ec8917e, 0x3f6b8a3d],
    [0x3ec3ef15, 0x3f6c835e], [0x3ebf47d7, 0x3f6d76aa], [0x3eba9be0, 0x3f6e641a], [0x3eb5eb4f, 0x3f6f4ba8],
    [0x3eb13641, 0x3f702d4f], [0x3eac7cd3, 0x3f710908], [0x3ea7bf24, 0x3f71decf], [0x3ea2fd51, 0x3f72ae9e],
    [0x3e9e3779, 0x3f737871], [0x3e996db9, 0x3f743c41], [0x3e94a030, 0x3f74fa0b], [0x3e8fcefc, 0x3f75b1c9],
    [0x3e8afa3d, 0x3f766378], [0x3e86220f, 0x3f770f12], [0x3e814692, 0x3f77b493], [0x3e78cfc8, 0x3f7853f8],
    [0x3e6f0c49, 0x3f78ed3c], [0x3e6542e4, 0x3f79805c], [0x3e5b73d7, 0x3f7a0d54], [0x3e519f60, 0x3f7a9421],
    [0x3e47c5bc, 0x3f7b14bf], [0x3e3de72b, 0x3f7b8f2b], [0x3e3403eb, 0x3f7c0361], [0x3e2a1c39, 0x3f7c7160],
    [0x3e203055, 0x3f7cd925], [0x3e164085, 0x3f7d3aac], [0x3e0c4cf7, 0x3f7d95f4], [0x3e0255f4, 0x3f7deafa],
    [0x3df0b773, 0x3f7e39bc], [0x3ddcbd0d, 0x3f7e8238], [0x3dc8bd35, 0x3f7ec46d], [0x3db4b869, 0x3f7f0059],
    [0x3da0af28, 0x3f7f35f9], [0x3d8ca1f0, 0x3f7f654e], [0x3d71227e, 0x3f7f8e56], [0x3d48fb29, 0x3f7fb10f],
    [0x3d20cedf, 0x3f7fcd79], [0x3cf13d3b, 0x3f7fe394], [0x3ca0d6c3, 0x3f7ff35e], [0x3c20d8a8, 0x3f7ffcd7],
    [0xb33bbd2e, 0x3f800000],
];

/// Precomputed AMX 2-step Bailey matrix-multiply complex DFT core of size `M = 16 * C`.
#[derive(Clone, Debug)]
struct AmxZopCore<const C: usize> {
    w16_r: [[f32; 16]; 16],
    w16_i: [[f32; 16]; 16],
    wc_r: [[f32; C]; C],
    wc_i: [[f32; C]; C],
    tw_r: [[f32; C]; 16],
    tw_i: [[f32; C]; 16],
}

impl<const C: usize> AmxZopCore<C> {
    fn new() -> Self {
        let m = 16 * C;

        let mut w16_r = [[0.0f32; 16]; 16];
        let mut w16_i = [[0.0f32; 16]; 16];
        for k in 0..16 {
            for r in 0..16 {
                let idx = (k * r) & 15;
                if (idx & 3) == 0 {
                    let q = idx >> 2;
                    w16_r[k][r] = match q {
                        0 => 1.0,
                        2 => -1.0,
                        _ => 0.0,
                    };
                    w16_i[k][r] = match q {
                        1 => -1.0,
                        3 => 1.0,
                        _ => 0.0,
                    };
                } else {
                    let ang = (-2.0 * PI * (idx as f64)) / 16.0;
                    w16_r[k][r] = ang.cos() as f32;
                    w16_i[k][r] = ang.sin() as f32;
                }
            }
        }

        let mut wc_r = [[0.0f32; C]; C];
        let mut wc_i = [[0.0f32; C]; C];
        for k in 0..C {
            wc_r[k][0] = 1.0;
            wc_i[k][0] = 0.0;
            wc_r[k][C / 2] = if (k & 1) != 0 { -1.0 } else { 1.0 };
            wc_i[k][C / 2] = 0.0;
            for c in 1..(C / 2) {
                let idx = (k * c) % C;
                let ang = (-2.0 * PI * (idx as f64)) / (C as f64);
                let cr = ang.cos() as f32;
                let ci = ang.sin() as f32;
                wc_r[k][c] = cr;
                wc_i[k][c] = ci;
                wc_r[k][C - c] = cr;
                wc_i[k][C - c] = -ci;
            }
        }

        let mut tw_r = [[1.0f32; C]; 16];
        let mut tw_i = [[0.0f32; C]; 16];
        for k1 in 1..16 {
            for c in 1..C {
                let idx = (k1 * c) % m;
                let ang = (-2.0 * PI * (idx as f64)) / (m as f64);
                tw_r[k1][c] = ang.cos() as f32;
                tw_i[k1][c] = ang.sin() as f32;
            }
        }

        Self {
            w16_r,
            w16_i,
            wc_r,
            wc_i,
            tw_r,
            tw_i,
        }
    }

    fn execute_fwd(&self, in_r: &[f32], in_i: &[f32], out_r: &mut [f32], out_i: &mut [f32]) {
        let m = 16 * C;
        assert!(
            in_r.len() >= m && in_i.len() >= m && out_r.len() >= m && out_i.len() >= m,
            "AMX DFT buffer too short (expected >= {m})"
        );

        // Step 1 (16-pt DFT along stride C) + Step 2 (twiddle W_M^(k1*c))
        let mut ar = [[0.0f32; C]; 16];
        let mut ai = [[0.0f32; C]; 16];
        for k1 in 0..16 {
            for c in 0..C {
                let mut sr = 0.0f32;
                let mut si = 0.0f32;
                for &r in &ORD16 {
                    let wr = self.w16_r[k1][r];
                    let wi = self.w16_i[k1][r];
                    let xr = in_r[r * C + c];
                    let xi = in_i[r * C + c];
                    sr = wr.mul_add(xr, sr);
                    sr = (-wi).mul_add(xi, sr);
                    si = wi.mul_add(xr, si);
                    si = wr.mul_add(xi, si);
                }
                if k1 == 0 || c == 0 {
                    ar[k1][c] = sr;
                    ai[k1][c] = si;
                } else {
                    let wc = self.tw_r[k1][c];
                    let ws = self.tw_i[k1][c];
                    ar[k1][c] = (-ws).mul_add(si, wc * sr);
                    ai[k1][c] = ws.mul_add(sr, wc * si);
                }
            }
        }

        // Step 3 (C-pt DFT along contiguous c = 0..C)
        for k2 in 0..C {
            for k1 in 0..16 {
                let mut sr = 0.0f32;
                let mut si = 0.0f32;
                for c in 0..C {
                    let wr = self.wc_r[k2][c];
                    let wi = self.wc_i[k2][c];
                    sr = wr.mul_add(ar[k1][c], sr);
                    sr = (-wi).mul_add(ai[k1][c], sr);
                    si = wr.mul_add(ai[k1][c], si);
                    si = wi.mul_add(ar[k1][c], si);
                }
                out_r[k2 * 16 + k1] = sr;
                out_i[k2 * 16 + k1] = si;
            }
        }
    }
}

fn zrop_execute_fwd<const C: usize, const HALF: usize>(
    core: &AmxZopCore<C>,
    tw: &[[u32; 2]],
    in_r: &[f32],
    in_i: &[f32],
    out_r: &mut [f32],
    out_i: &mut [f32],
) {
    assert!(
        in_r.len() >= HALF && in_i.len() >= HALF && out_r.len() >= HALF && out_i.len() >= HALF
    );
    let q = HALF / 2;

    let mut zr = [0.0f32; HALF];
    let mut zi = [0.0f32; HALF];
    core.execute_fwd(in_r, in_i, &mut zr, &mut zi);

    out_r[0] = (zr[0] + zi[0]) * 2.0;
    out_i[0] = (zr[0] - zi[0]) * 2.0;

    for k in 1..=q {
        let m = HALF - k;
        let c = f32::from_bits(tw[k][0]);
        let s = f32::from_bits(tw[k][1]);
        let (kr, ki, mr, mi) = (zr[k], zi[k], zr[m], zi[m]);
        let ar = kr + mr;
        let ai = ki - mi;

        let rk = (-s).mul_add(kr, s.mul_add(mr, c.mul_add(mi, c.mul_add(ki, ar))));
        let ik = (-s).mul_add(mi, (-s).mul_add(ki, (-c).mul_add(kr, c.mul_add(mr, ai))));
        let rm = s.mul_add(kr, (-s).mul_add(mr, (-c).mul_add(mi, (-c).mul_add(ki, ar))));
        let im_ = (-s).mul_add(mi, (-s).mul_add(ki, (-c).mul_add(kr, c.mul_add(mr, -ai))));

        out_r[k] = rk;
        out_i[k] = ik;
        out_r[m] = rm;
        out_i[m] = im_;
    }
}

fn zrop_execute_inv<const C: usize, const HALF: usize>(
    core: &AmxZopCore<C>,
    tw: &[[u32; 2]],
    in_r: &[f32],
    in_i: &[f32],
    out_r: &mut [f32],
    out_i: &mut [f32],
) {
    assert!(
        in_r.len() >= HALF && in_i.len() >= HALF && out_r.len() >= HALF && out_i.len() >= HALF
    );
    let q = HALF / 2;

    let mut pr = [0.0f32; HALF];
    let mut pi = [0.0f32; HALF];
    pr[0] = in_r[0] + in_i[0];
    pi[0] = in_r[0] - in_i[0];

    for k in 1..=q {
        let m = HALF - k;
        let c = f32::from_bits(tw[k][0]);
        let s = f32::from_bits(tw[k][1]);
        let (kr, ki, mr, mi) = (in_r[k], in_i[k], in_r[m], in_i[m]);
        let ar = kr + mr;
        let ai = ki - mi;

        let pkr = s.mul_add(mr, (-s).mul_add(kr, (-c).mul_add(mi, (-c).mul_add(ki, ar))));
        let pmr = (-s).mul_add(mr, s.mul_add(kr, c.mul_add(mi, c.mul_add(ki, ar))));
        let pki = (-s).mul_add(mi, (-s).mul_add(ki, (-c).mul_add(mr, c.mul_add(kr, ai))));
        let pmi = (-s).mul_add(mi, (-s).mul_add(ki, (-c).mul_add(mr, c.mul_add(kr, -ai))));

        pr[k] = pkr;
        pi[k] = pki;
        pr[m] = pmr;
        pi[m] = pmi;
    }

    core.execute_fwd(&pi, &pr, out_i, out_r);
}

// =========================================================================
// Public DFT setups
// =========================================================================

/// Bit-exact macOS ARM64 `vDSP_DFT_zop` setup for 320-point forward complex DFT (`16 x 20`).
#[derive(Clone, Debug)]
pub struct DftZop320 {
    core: AmxZopCore<20>,
}

impl DftZop320 {
    /// Creates a forward 320-point complex DFT setup.
    pub fn new_forward() -> Self {
        Self {
            core: AmxZopCore::new(),
        }
    }

    /// Executes the 320-point complex out-of-place forward DFT (`len >= 320` for all 4 slices).
    pub fn execute(&self, in_r: &[f32], in_i: &[f32], out_r: &mut [f32], out_i: &mut [f32]) {
        self.core.execute_fwd(in_r, in_i, out_r, out_i);
    }
}

/// Bit-exact macOS ARM64 `vDSP_DFT_zrop` setup for 640-point real DFT
/// (320 split-complex even/odd elements).
#[derive(Clone, Debug)]
pub struct DftZrop640 {
    core: AmxZopCore<20>,
    inverse: bool,
}

impl DftZrop640 {
    /// Creates a forward 640-point real DFT setup.
    pub fn new_forward() -> Self {
        Self {
            core: AmxZopCore::new(),
            inverse: false,
        }
    }

    /// Creates an inverse 640-point real DFT setup.
    pub fn new_inverse() -> Self {
        Self {
            core: AmxZopCore::new(),
            inverse: true,
        }
    }

    /// Executes the 640-point real out-of-place DFT (`len >= 320` for all 4 slices).
    pub fn execute(&self, in_r: &[f32], in_i: &[f32], out_r: &mut [f32], out_i: &mut [f32]) {
        if !self.inverse {
            zrop_execute_fwd::<20, 320>(&self.core, &TW_Q1_640, in_r, in_i, out_r, out_i);
        } else {
            zrop_execute_inv::<20, 320>(&self.core, &TW_Q1_640, in_r, in_i, out_r, out_i);
        }
    }
}
