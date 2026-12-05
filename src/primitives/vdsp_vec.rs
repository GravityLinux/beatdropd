// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact portable pure-Rust reimplementation of macOS ARM64
//! Accelerate `vDSP` vector, ramp, reduction, complex, polynomial, dB, and
//! split-complex conversion primitives.
//!
//! Only the minimal unit-stride subset used by the 10-stage DSP pipeline is
//! included. Every FMA vs non-FMA boundary and reduction tree matches the
//! C99 reference to literal 0 ULP.

#![allow(clippy::needless_range_loop, clippy::assign_op_pattern)]

use super::apple_libm::vvlog10f_scalar;

// =========================================================================
// 1. Elementwise vector operations
// =========================================================================

/// `c[i] = a[i] * scalar` (matches `vDSP_vsmul`).
pub fn vsmul(a: &[f32], scalar: f32, c: &mut [f32]) {
    let n = a.len().min(c.len());
    for i in 0..n {
        c[i] = a[i] * scalar;
    }
}

/// `c[i] = a[i] + b[i]` (matches `vDSP_vadd`).
pub fn vadd(a: &[f32], b: &[f32], c: &mut [f32]) {
    let n = a.len().min(b.len()).min(c.len());
    for i in 0..n {
        c[i] = a[i] + b[i];
    }
}

/// `c[i] = -a[i]` via IEEE-754 sign-bit flip (matches `vDSP_vneg`).
pub fn vneg(a: &[f32], c: &mut [f32]) {
    let n = a.len().min(c.len());
    for i in 0..n {
        c[i] = f32::from_bits(a[i].to_bits() ^ 0x8000_0000);
    }
}

/// `c[i] = a[i] + scalar` (matches `vDSP_vsadd`).
pub fn vsadd(a: &[f32], scalar: f32, c: &mut [f32]) {
    let n = a.len().min(c.len());
    for i in 0..n {
        c[i] = a[i] + scalar;
    }
}

/// `c[i] = a[i] * (1.0f32 / scalar)` (matches `vDSP_vsdiv`, always reciprocal multiply).
pub fn vsdiv(a: &[f32], scalar: f32, c: &mut [f32]) {
    let inv = 1.0f32 / scalar;
    let n = a.len().min(c.len());
    for i in 0..n {
        c[i] = a[i] * inv;
    }
}

/// `c[i] = a[i] * b[i]` (matches `vDSP_vmul`).
pub fn vmul(a: &[f32], b: &[f32], c: &mut [f32]) {
    let n = a.len().min(b.len()).min(c.len());
    for i in 0..n {
        c[i] = a[i] * b[i];
    }
}

// =========================================================================
// 2. Linear ramp and crossfade operations (16-byte-aligned vector path)
// =========================================================================

/// Linearly interpolated ramp from `a` to `b` over `c.len()` samples
/// (matches `vDSP_vgen` on 16-byte-aligned buffers).
///
/// Uses the deterministic 16-byte-aligned macOS ARM64 Accelerate vector path
/// so results do not vary with Rust stack or struct slice alignment.
pub fn vgen(a: f32, b: f32, c: &mut [f32]) {
    let n = c.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        c[0] = a;
        return;
    }
    let step = (b - a) / ((n - 1) as f32);

    let mut idx: usize = 0;
    let mut rem: usize = n;
    let mut r = a;

    if rem >= 4 {
        let mut v0 = [
            0.0f32.mul_add(step, r),
            1.0f32.mul_add(step, r),
            2.0f32.mul_add(step, r),
            3.0f32.mul_add(step, r),
        ];
        let s4 = 4.0f32 * step;

        if rem >= 32 {
            let mut v = [[0.0f32; 4]; 8];
            let s8 = 8.0f32 * step;
            let s16 = 16.0f32 * step;
            let s32 = 32.0f32 * step;

            for j in 0..4 {
                v[0][j] = v0[j];
                v[1][j] = v[0][j] + s4;
                v[2][j] = v[0][j] + s8;
                v[3][j] = v[2][j] + s4;
            }
            for k in 0..4 {
                for j in 0..4 {
                    v[k + 4][j] = v[k][j] + s16;
                }
            }

            while rem >= 32 {
                for k in 0..8 {
                    for j in 0..4 {
                        c[idx + k * 4 + j] = v[k][j];
                        v[k][j] += s32;
                    }
                }
                idx += 32;
                rem -= 32;
            }
            v0 = v[0];
        }

        while rem >= 4 {
            c[idx..idx + 4].copy_from_slice(&v0);
            for vj in &mut v0 {
                *vj += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while rem > 0 {
        c[idx] = r;
        r += step;
        idx += 1;
        rem -= 1;
    }
}

/// Dual-channel ramp multiply (matches `vDSP_vrampmul2` on 16-byte-aligned buffers).
///
/// Updates `*start` to the next ramp value after processing `n` samples.
/// Uses the deterministic 16-byte-aligned macOS ARM64 Accelerate vector path.
pub fn vrampmul2(
    i0: &[f32],
    i1: &[f32],
    start: &mut f32,
    step: f32,
    o0: &mut [f32],
    o1: &mut [f32],
) {
    let n = i0.len().min(i1.len()).min(o0.len()).min(o1.len());
    let mut r = *start;
    let mut idx: usize = 0;
    let mut rem: usize = n;

    {
        let mut v0 = [
            0.0f32.mul_add(step, r),
            1.0f32.mul_add(step, r),
            2.0f32.mul_add(step, r),
            3.0f32.mul_add(step, r),
        ];
        let s4 = 4.0f32 * step;

        if rem >= 32 {
            let mut v = [[0.0f32; 4]; 8];
            let s32 = 32.0f32 * step;

            v[0] = v0;
            for k in 1..8 {
                for j in 0..4 {
                    v[k][j] = v[k - 1][j] + s4;
                }
            }

            while rem >= 32 {
                for k in 0..8 {
                    for j in 0..4 {
                        let pos = idx + k * 4 + j;
                        o0[pos] = i0[pos] * v[k][j];
                        o1[pos] = i1[pos] * v[k][j];
                        v[k][j] += s32;
                    }
                }
                idx += 32;
                rem -= 32;
            }
            v0 = v[0];
        }

        while rem >= 4 {
            for j in 0..4 {
                let pos = idx + j;
                o0[pos] = i0[pos] * v0[j];
                o1[pos] = i1[pos] * v0[j];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while rem > 0 {
        o0[idx] = i0[idx] * r;
        o1[idx] = i1[idx] * r;
        r += step;
        idx += 1;
        rem -= 1;
    }
    *start = r;
}

/// Dual-channel ramp multiply-accumulate (matches `vDSP_vrampmuladd2` on
/// 16-byte-aligned buffers).
///
/// Vector blocks use separate non-FMA `mul + add`, while the 0..3 scalar tail
/// uses `mul_add` (FMA), matching macOS ARM64 Accelerate to 0 ULP.
pub fn vrampmuladd2(
    i0: &[f32],
    i1: &[f32],
    start: &mut f32,
    step: f32,
    o0: &mut [f32],
    o1: &mut [f32],
) {
    let n = i0.len().min(i1.len()).min(o0.len()).min(o1.len());
    let mut r = *start;
    let mut idx: usize = 0;
    let mut rem: usize = n;

    {
        let mut v0 = [
            0.0f32.mul_add(step, r),
            1.0f32.mul_add(step, r),
            2.0f32.mul_add(step, r),
            3.0f32.mul_add(step, r),
        ];
        let s4 = 4.0f32 * step;

        if rem >= 16 {
            let mut v = [[0.0f32; 4]; 4];
            let s16 = 16.0f32 * step;

            v[0] = v0;
            for k in 1..4 {
                for j in 0..4 {
                    v[k][j] = v[k - 1][j] + s4;
                }
            }

            while rem >= 16 {
                for k in 0..4 {
                    for j in 0..4 {
                        let pos = idx + k * 4 + j;
                        o0[pos] = (i0[pos] * v[k][j]) + o0[pos];
                        o1[pos] = (i1[pos] * v[k][j]) + o1[pos];
                        v[k][j] += s16;
                    }
                }
                idx += 16;
                rem -= 16;
            }
            v0 = v[0];
        }

        while rem >= 4 {
            for j in 0..4 {
                let pos = idx + j;
                o0[pos] = (i0[pos] * v0[j]) + o0[pos];
                o1[pos] = (i1[pos] * v0[j]) + o1[pos];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while rem > 0 {
        o0[idx] = i0[idx].mul_add(r, o0[idx]);
        o1[idx] = i1[idx].mul_add(r, o1[idx]);
        r += step;
        idx += 1;
        rem -= 1;
    }
    *start = r;
}

// =========================================================================
// 3. Vector sum reduction
// =========================================================================

/// Bit-exact macOS ARM64 `vDSP_sve` (unit stride).
pub fn sve(a: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }

    let mut v0 = [0.0f32; 4];
    let mut i: usize = 0;

    if n >= 32 {
        let mut acc = [0.0f32; 16];
        for k in 0..16 {
            acc[k] = a[k] + a[16 + k];
        }
        i = 32;

        if n >= 96 {
            let mut b = [0.0f32; 16];
            if n >= 128 {
                for k in 0..16 {
                    acc[k] += a[i + k];
                    b[k] += a[i + 16 + k];
                }
                i += 32;
                while n - i >= 64 {
                    for k in 0..16 {
                        acc[k] += a[i + k];
                        b[k] += a[i + 16 + k];
                    }
                    i += 32;
                }
            }
            for k in 0..16 {
                acc[k] += b[k];
            }
        }

        while n - i >= 32 {
            for k in 0..16 {
                acc[k] += a[i + k];
            }
            for k in 0..16 {
                acc[k] += a[i + 16 + k];
            }
            i += 32;
        }

        let mut v1 = [0.0f32; 4];
        for j in 0..4 {
            v0[j] = acc[j] + acc[8 + j];
            v1[j] = acc[4 + j] + acc[12 + j];
        }
        for j in 0..4 {
            v0[j] += v1[j];
        }
    } else if n >= 16 {
        let mut v1 = [0.0f32; 4];
        for j in 0..4 {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
        }
        for j in 0..4 {
            v0[j] += v1[j];
        }
        i = 16;
    } else if n >= 8 {
        for j in 0..4 {
            v0[j] = a[j] + a[4 + j];
        }
        i = 8;
    } else if n >= 4 {
        v0.copy_from_slice(&a[..4]);
        i = 4;
    }

    while n - i >= 4 {
        for j in 0..4 {
            v0[j] += a[i + j];
        }
        i += 4;
    }
    if n - i >= 2 {
        v0[0] += a[i];
        v0[1] += a[i + 1];
        v0[2] += 0.0;
        v0[3] += 0.0;
        i += 2;
    }
    if i < n {
        v0[0] += a[i];
        v0[1] += 0.0;
        v0[2] += 0.0;
        v0[3] += 0.0;
    }

    (v0[0] + v0[1]) + (v0[2] + v0[3])
}

// =========================================================================
// 4. Split-complex multiply & interleave conversions
// =========================================================================

/// Bit-exact macOS ARM64 `vDSP_zvmul` (unit stride).
///
/// - `conjugate == false` (matches Apple `Conjugate = +1`): `C = A * B`
/// - `conjugate == true`  (matches Apple `Conjugate = -1`): `C = conj(A) * B`
pub fn zvmul(
    ar: &[f32],
    ai: &[f32],
    br: &[f32],
    bi: &[f32],
    cr: &mut [f32],
    ci: &mut [f32],
    conjugate: bool,
) {
    let n = ar
        .len()
        .min(ai.len())
        .min(br.len())
        .min(bi.len())
        .min(cr.len())
        .min(ci.len());
    if !conjugate {
        for i in 0..n {
            let a_r = ar[i];
            let a_i = ai[i];
            let b_r = br[i];
            let b_i = bi[i];
            cr[i] = (-a_i).mul_add(b_i, a_r * b_r);
            ci[i] = a_i.mul_add(b_r, a_r * b_i);
        }
    } else {
        for i in 0..n {
            let a_r = ar[i];
            let a_i = ai[i];
            let b_r = br[i];
            let b_i = bi[i];
            cr[i] = a_r.mul_add(b_r, a_i * b_i);
            ci[i] = a_r.mul_add(b_i, -(a_i * b_r));
        }
    }
}

/// De-interleaves real/even and imag/odd samples into split-complex arrays
/// (matches `vDSP_ctoz((const DSPComplex *)interleaved, 2, &split, 1, N)`).
pub fn ctoz(interleaved: &[f32], realp: &mut [f32], imagp: &mut [f32]) {
    let n = realp.len().min(imagp.len()).min(interleaved.len() / 2);
    for i in 0..n {
        realp[i] = interleaved[2 * i];
        imagp[i] = interleaved[2 * i + 1];
    }
}

/// Interleaves split-complex arrays into alternating real/imag pairs
/// (matches `vDSP_ztoc(&split, 1, (DSPComplex *)interleaved, 2, N)`).
pub fn ztoc(realp: &[f32], imagp: &[f32], interleaved: &mut [f32]) {
    let n = realp.len().min(imagp.len()).min(interleaved.len() / 2);
    for i in 0..n {
        interleaved[2 * i] = realp[i];
        interleaved[2 * i + 1] = imagp[i];
    }
}

// =========================================================================
// 5. Polynomial evaluation (`vDSP_vpoly`)
// =========================================================================

#[inline(always)]
fn vpoly_eval(a: &[f32], x: f32) -> f32 {
    let mut acc = a[0];
    for &coef in &a[1..] {
        acc = acc.mul_add(x, coef);
    }
    acc
}

/// Out-of-place Horner polynomial evaluation (matches `vDSP_vpoly`).
///
/// `a` holds `P + 1` coefficients in descending degree order (`a[0] * x^P + ... + a[P]`).
pub fn vpoly(a: &[f32], b: &[f32], c: &mut [f32]) {
    if a.is_empty() {
        return;
    }
    let n = b.len().min(c.len());
    for i in 0..n {
        c[i] = vpoly_eval(a, b[i]);
    }
}

/// In-place Horner polynomial evaluation (matches in-place `vDSP_vpoly(A, 1, X, 1, X, 1, N, P)`).
///
/// Faithfully preserves the macOS ARM64 Accelerate quirk where `P >= 2`, `N > 4`,
/// and `(N & 3) != 0` finishes the tail via an overlapping 4-wide vector load/store
/// at offset `N - 4`, re-evaluating `P(P(x))` on `bc[N - 4 .. N & !3]`.
pub fn vpoly_inplace(a: &[f32], bc: &mut [f32]) {
    if a.is_empty() {
        return;
    }
    let p = a.len() - 1;
    let n = bc.len();
    if p >= 2 && n > 4 && (n & 3) != 0 {
        let n4 = n & !3;
        for x in &mut bc[..n4] {
            *x = vpoly_eval(a, *x);
        }
        for x in &mut bc[n - 4..n] {
            *x = vpoly_eval(a, *x);
        }
        return;
    }
    for x in bc.iter_mut() {
        *x = vpoly_eval(a, *x);
    }
}

// =========================================================================
// 6. Decibel conversion (`vDSP_vdbcon`)
// =========================================================================

/// Bit-exact macOS ARM64 `vDSP_vdbcon` (unit stride).
///
/// - `amplitude_flag == true`  (Apple `F = 1`): `20.0 * vvlog10f(a[i] * (1.0 / ref_val))`
/// - `amplitude_flag == false` (Apple `F = 0`): `10.0 * vvlog10f(a[i] * (1.0 / ref_val))`
pub fn vdbcon(a: &[f32], ref_val: f32, c: &mut [f32], amplitude_flag: bool) {
    let n = a.len().min(c.len());
    if n == 0 {
        return;
    }
    let k = if amplitude_flag { 20.0f32 } else { 10.0f32 };
    let inv_ref = 1.0f32 / ref_val;
    for i in 0..n {
        c[i] = k * vvlog10f_scalar(a[i] * inv_ref);
    }
}
