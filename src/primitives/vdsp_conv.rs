// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact portable pure-Rust reimplementation of macOS ARM64
//! Accelerate `vDSP_dotpr`, `vDSP_conv`, `vDSP_svesq`, and `vDSP_convD`
//! (unit-stride subset used by the 10-stage DSP pipeline).
//!
//! All accumulator lane counts, FMA schedules, and reduction trees match the
//! C99 reference to literal 0 ULP.

// =========================================================================
// 1. dotpr (`vDSP_dotpr`, unit stride)
// =========================================================================

/// Bit-exact macOS ARM64 `vDSP_dotpr` (unit positive strides).
pub fn dotpr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    if n < 4 {
        let mut s = 0.0f32;
        for i in 0..n {
            s = a[i].mul_add(b[i], s);
        }
        return s;
    }

    let mut i: usize = 0;
    let mut v = [0.0f32; 4];

    if n >= 8 {
        let mut acc0 = [0.0f32; 4];
        let mut acc1 = [0.0f32; 4];

        if n >= 32 {
            let mut v0 = [0.0f32; 4];
            let mut v1 = [0.0f32; 4];
            let mut v2 = [0.0f32; 4];
            let mut v3 = [0.0f32; 4];
            let mut v4 = [0.0f32; 4];
            let mut v5 = [0.0f32; 4];
            let mut v6 = [0.0f32; 4];
            let mut v7 = [0.0f32; 4];

            while i + 32 <= n {
                for k in 0..4 {
                    v0[k] = a[i + k].mul_add(b[i + k], v0[k]);
                    v1[k] = a[i + 4 + k].mul_add(b[i + 4 + k], v1[k]);
                    v2[k] = a[i + 8 + k].mul_add(b[i + 8 + k], v2[k]);
                    v3[k] = a[i + 12 + k].mul_add(b[i + 12 + k], v3[k]);
                    v4[k] = a[i + 16 + k].mul_add(b[i + 16 + k], v4[k]);
                    v5[k] = a[i + 20 + k].mul_add(b[i + 20 + k], v5[k]);
                    v6[k] = a[i + 24 + k].mul_add(b[i + 24 + k], v6[k]);
                    v7[k] = a[i + 28 + k].mul_add(b[i + 28 + k], v7[k]);
                }
                i += 32;
            }
            for k in 0..4 {
                let t01 = v0[k] + v1[k];
                let t23 = v2[k] + v3[k];
                let t45 = v4[k] + v5[k];
                let t67 = v6[k] + v7[k];
                acc0[k] = t23 + t45;
                acc1[k] = t01 + t67;
            }
        }

        while i + 8 <= n {
            for k in 0..4 {
                acc0[k] = a[i + k].mul_add(b[i + k], acc0[k]);
                acc1[k] = a[i + 4 + k].mul_add(b[i + 4 + k], acc1[k]);
            }
            i += 8;
        }
        for k in 0..4 {
            v[k] = acc0[k] + acc1[k];
        }
        if i + 4 <= n {
            for k in 0..4 {
                v[k] = a[i + k].mul_add(b[i + k], v[k]);
            }
            i += 4;
        }
    } else {
        for k in 0..4 {
            v[k] = a[k].mul_add(b[k], v[k]);
        }
        i = 4;
    }

    let mut d0 = v[0] + v[1];
    let mut d1 = v[2] + v[3];
    if i + 2 <= n {
        d0 = a[i].mul_add(b[i], d0);
        d1 = a[i + 1].mul_add(b[i + 1], d1);
        i += 2;
    }
    let mut s = d0 + d1;
    if i < n {
        s = a[i].mul_add(b[i], s);
    }
    s
}

// =========================================================================
// 2. conv (`vDSP_conv`, unit stride)
// =========================================================================

#[inline(always)]
fn conv_tap_f32(f: &[f32], f_reverse: bool, k: usize) -> f32 {
    if f_reverse {
        f[f.len() - 1 - k]
    } else {
        f[k]
    }
}

fn conv_block16(a_base: &[f32], f: &[f32], f_reverse: bool, c_out: &mut [f32]) {
    let p = f.len();
    let mut out = [0.0f32; 16];
    for lane in 0..16 {
        let is_mid = (4..8).contains(&lane);
        let a = &a_base[lane..];
        let (mut s0, mut s1, mut s2): (f32, f32, f32);
        let mut k: usize;

        if p >= 8 {
            if !is_mid {
                s0 = a[0] * conv_tap_f32(f, f_reverse, 0);
                s1 = a[1] * conv_tap_f32(f, f_reverse, 1);
                s2 = a[2] * conv_tap_f32(f, f_reverse, 2);
                s0 = a[3].mul_add(conv_tap_f32(f, f_reverse, 3), s0);
                s1 = a[4].mul_add(conv_tap_f32(f, f_reverse, 4), s1);
                s2 = a[5].mul_add(conv_tap_f32(f, f_reverse, 5), s2);
                s0 = a[6].mul_add(conv_tap_f32(f, f_reverse, 6), s0);
                s1 = a[7].mul_add(conv_tap_f32(f, f_reverse, 7), s1);
            } else {
                s0 = a[0] * conv_tap_f32(f, f_reverse, 0);
                s1 = a[1] * conv_tap_f32(f, f_reverse, 1);
                s2 = a[2] * conv_tap_f32(f, f_reverse, 2);
                s0 = a[4].mul_add(conv_tap_f32(f, f_reverse, 4), s0);
                s1 = a[5].mul_add(conv_tap_f32(f, f_reverse, 5), s1);
                s2 = a[6].mul_add(conv_tap_f32(f, f_reverse, 6), s2);
                s0 = a[7].mul_add(conv_tap_f32(f, f_reverse, 7), s0);
                s1 = a[3].mul_add(conv_tap_f32(f, f_reverse, 3), s1);
            }
            k = 8;
            while k + 8 <= p {
                if !is_mid {
                    s2 = a[k].mul_add(conv_tap_f32(f, f_reverse, k), s2);
                    s0 = a[k + 1].mul_add(conv_tap_f32(f, f_reverse, k + 1), s0);
                    s1 = a[k + 2].mul_add(conv_tap_f32(f, f_reverse, k + 2), s1);
                    s2 = a[k + 3].mul_add(conv_tap_f32(f, f_reverse, k + 3), s2);
                    s0 = a[k + 4].mul_add(conv_tap_f32(f, f_reverse, k + 4), s0);
                    s1 = a[k + 5].mul_add(conv_tap_f32(f, f_reverse, k + 5), s1);
                    s2 = a[k + 6].mul_add(conv_tap_f32(f, f_reverse, k + 6), s2);
                    s0 = a[k + 7].mul_add(conv_tap_f32(f, f_reverse, k + 7), s0);
                } else {
                    s2 = a[k].mul_add(conv_tap_f32(f, f_reverse, k), s2);
                    s0 = a[k + 1].mul_add(conv_tap_f32(f, f_reverse, k + 1), s0);
                    s1 = a[k + 2].mul_add(conv_tap_f32(f, f_reverse, k + 2), s1);
                    s2 = a[k + 4].mul_add(conv_tap_f32(f, f_reverse, k + 4), s2);
                    s0 = a[k + 5].mul_add(conv_tap_f32(f, f_reverse, k + 5), s0);
                    s1 = a[k + 6].mul_add(conv_tap_f32(f, f_reverse, k + 6), s1);
                    s2 = a[k + 7].mul_add(conv_tap_f32(f, f_reverse, k + 7), s2);
                    s0 = a[k + 3].mul_add(conv_tap_f32(f, f_reverse, k + 3), s0);
                }
                k += 8;
            }
            if k + 4 <= p {
                s1 = a[k].mul_add(conv_tap_f32(f, f_reverse, k), s1);
                s2 = a[k + 1].mul_add(conv_tap_f32(f, f_reverse, k + 1), s2);
                s1 = a[k + 2].mul_add(conv_tap_f32(f, f_reverse, k + 2), s1);
                s0 = a[k + 3].mul_add(conv_tap_f32(f, f_reverse, k + 3), s0);
                k += 4;
            }
        } else {
            s1 = a[0] * conv_tap_f32(f, f_reverse, 0);
            s2 = a[1] * conv_tap_f32(f, f_reverse, 1);
            s1 = a[2].mul_add(conv_tap_f32(f, f_reverse, 2), s1);
            s0 = a[3] * conv_tap_f32(f, f_reverse, 3);
            k = 4;
        }

        while k < p {
            s0 = a[k].mul_add(conv_tap_f32(f, f_reverse, k), s0);
            k += 1;
        }
        out[lane] = (s1 + s2) + s0;
    }
    c_out[..16].copy_from_slice(&out);
}

fn conv_block4(a_base: &[f32], f: &[f32], f_reverse: bool, c_out: &mut [f32]) {
    let p = f.len();
    let mut out = [0.0f32; 4];
    for lane in 0..4 {
        let a = &a_base[lane..];
        let mut v = [0.0f32; 4];
        let mut k: usize;

        if p >= 8 {
            let mut acc0 = [0.0f32; 4];
            let mut acc1 = [0.0f32; 4];
            for j in 0..4 {
                acc0[j] = a[j] * conv_tap_f32(f, f_reverse, j);
                acc1[j] = a[4 + j] * conv_tap_f32(f, f_reverse, 4 + j);
            }
            k = 8;
            while k + 8 <= p {
                for j in 0..4 {
                    acc0[j] = a[k + j].mul_add(conv_tap_f32(f, f_reverse, k + j), acc0[j]);
                    acc1[j] = a[k + 4 + j].mul_add(conv_tap_f32(f, f_reverse, k + 4 + j), acc1[j]);
                }
                k += 8;
            }
            for j in 0..4 {
                v[j] = acc0[j] + acc1[j];
            }
            if k + 4 <= p {
                for j in 0..4 {
                    v[j] = a[k + j].mul_add(conv_tap_f32(f, f_reverse, k + j), v[j]);
                }
                k += 4;
            }
        } else {
            for j in 0..4 {
                v[j] = a[j] * conv_tap_f32(f, f_reverse, j);
            }
            k = 4;
        }

        while k < p {
            v[0] = a[k].mul_add(conv_tap_f32(f, f_reverse, k), v[0]);
            k += 1;
        }
        out[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
    c_out[..4].copy_from_slice(&out);
}

fn conv_block1(a: &[f32], f: &[f32], f_reverse: bool) -> f32 {
    let p = f.len();
    let mut s = 0.0f32;
    let mut k: usize = 0;
    if p >= 8 {
        let mut acc0 = [0.0f32; 4];
        let mut acc1 = [0.0f32; 4];
        while k + 8 <= p {
            for j in 0..4 {
                acc0[j] = a[k + j].mul_add(conv_tap_f32(f, f_reverse, k + j), acc0[j]);
                acc1[j] = a[k + 4 + j].mul_add(conv_tap_f32(f, f_reverse, k + 4 + j), acc1[j]);
            }
            k += 8;
        }
        let mut v = [0.0f32; 4];
        for j in 0..4 {
            v[j] = acc0[j] + acc1[j];
        }
        s = (v[0] + v[1]) + (v[2] + v[3]);
    }
    while k < p {
        s = a[k].mul_add(conv_tap_f32(f, f_reverse, k), s);
        k += 1;
    }
    s
}

/// Bit-exact macOS ARM64 `vDSP_conv` (unit stride, single precision).
///
/// # Slice Convention
/// - `c` has length `N` (number of outputs to compute).
/// - `f` has length `P` (number of filter taps).
/// - `a` must have length at least `N + P - 1` when `N > 0 && P > 0`.
/// - When `f_reverse == false` (matches Apple `IF = +1`, correlation):
///   `c[n] = sum_{k=0..P} a[n + k] * f[k]`.
/// - When `f_reverse == true` (matches Apple `IF = -1` starting at `&f[P - 1]`, convolution):
///   `c[n] = sum_{k=0..P} a[n + k] * f[P - 1 - k]` (i.e., `f` is indexed backwards
///   from `f.len() - 1` down to `0`).
pub fn conv(a: &[f32], f: &[f32], f_reverse: bool, c: &mut [f32]) {
    let n = c.len();
    let p = f.len();
    if n == 0 {
        return;
    }
    if p == 0 {
        c.fill(0.0);
        return;
    }
    assert!(
        a.len() >= n + p - 1,
        "conv: input slice too short ({} < {})",
        a.len(),
        n + p - 1
    );

    if p < 4 {
        for idx in 0..n {
            let mut s = a[idx] * conv_tap_f32(f, f_reverse, 0);
            for k in 1..p {
                s = a[idx + k].mul_add(conv_tap_f32(f, f_reverse, k), s);
            }
            c[idx] = s;
        }
        return;
    }

    let mut idx: usize = 0;
    while idx + 16 <= n {
        conv_block16(&a[idx..], f, f_reverse, &mut c[idx..idx + 16]);
        idx += 16;
    }
    while idx + 4 <= n {
        conv_block4(&a[idx..], f, f_reverse, &mut c[idx..idx + 4]);
        idx += 4;
    }
    while idx < n {
        c[idx] = conv_block1(&a[idx..], f, f_reverse);
        idx += 1;
    }
}

// =========================================================================
// 3. svesq (`vDSP_svesq`, unit stride)
// =========================================================================

/// Bit-exact macOS ARM64 `vDSP_svesq` (sum of squares, unit stride).
pub fn svesq(a: &[f32]) -> f32 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }

    let mut v0 = [0.0f32; 4];
    let mut i: usize = 0;

    if n >= 32 {
        let mut acc = [0.0f32; 16];
        for k in 0..16 {
            acc[k] = a[k] * a[k];
        }
        if n >= 64 {
            let mut b = [0.0f32; 16];
            for k in 0..16 {
                b[k] = a[16 + k] * a[16 + k];
            }
            i = 32;
            while n - i >= 64 {
                for k in 0..16 {
                    let x = a[i + k];
                    let y = a[i + 16 + k];
                    acc[k] = x.mul_add(x, acc[k]);
                    b[k] = y.mul_add(y, b[k]);
                }
                i += 32;
            }
            for k in 0..16 {
                let x = a[i + k];
                acc[k] = x.mul_add(x, acc[k]);
            }
            for k in 0..16 {
                acc[k] += b[k];
            }
            for k in 0..16 {
                let y = a[i + 16 + k];
                acc[k] = y.mul_add(y, acc[k]);
            }
            i += 32;
        } else {
            for k in 0..16 {
                let y = a[16 + k];
                acc[k] = y.mul_add(y, acc[k]);
            }
            i = 32;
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
            v0[j] = (a[j] * a[j]) + (a[8 + j] * a[8 + j]);
            v1[j] = (a[4 + j] * a[4 + j]) + (a[12 + j] * a[12 + j]);
        }
        for j in 0..4 {
            v0[j] += v1[j];
        }
        i = 16;
    } else if n >= 8 {
        for j in 0..4 {
            v0[j] = (a[j] * a[j]) + (a[4 + j] * a[4 + j]);
        }
        i = 8;
    } else if n >= 4 {
        for j in 0..4 {
            v0[j] = a[j] * a[j];
        }
        i = 4;
    }

    while n - i >= 4 {
        for j in 0..4 {
            let x = a[i + j];
            v0[j] = x.mul_add(x, v0[j]);
        }
        i += 4;
    }
    if n - i >= 2 {
        v0[0] = a[i].mul_add(a[i], v0[0]);
        v0[1] = a[i + 1].mul_add(a[i + 1], v0[1]);
        i += 2;
    }
    if i < n {
        v0[0] = a[i].mul_add(a[i], v0[0]);
    }

    (v0[0] + v0[1]) + (v0[2] + v0[3])
}

// =========================================================================
// 4. conv_d (`vDSP_convD`, unit stride, double precision)
// =========================================================================

#[inline(always)]
fn conv_tap_f64(f: &[f64], f_reverse: bool, k: usize) -> f64 {
    if f_reverse {
        f[f.len() - 1 - k]
    } else {
        f[k]
    }
}

fn conv_d_block8(a_base: &[f64], f: &[f64], f_reverse: bool, c_out: &mut [f64]) {
    let p = f.len();
    let mut out = [0.0f64; 8];
    for lane in 0..8 {
        let a = &a_base[lane..];
        let mut v = [0.0f64; 4];
        for j in 0..4 {
            v[j] = a[j] * conv_tap_f64(f, f_reverse, j);
        }
        let mut k = 4usize;
        while k + 4 <= p {
            for j in 0..4 {
                v[j] = a[k + j].mul_add(conv_tap_f64(f, f_reverse, k + j), v[j]);
            }
            k += 4;
        }
        let mut s = (v[0] + v[1]) + (v[2] + v[3]);
        while k < p {
            s = a[k].mul_add(conv_tap_f64(f, f_reverse, k), s);
            k += 1;
        }
        out[lane] = s;
    }
    c_out[..8].copy_from_slice(&out);
}

fn conv_d_block2(a_base: &[f64], f: &[f64], f_reverse: bool, c_out: &mut [f64]) {
    let p = f.len();
    let mut out = [0.0f64; 2];
    for lane in 0..2 {
        let a = &a_base[lane..];
        let mut v = [0.0f64; 4];
        let mut k: usize;

        if p >= 8 {
            let mut acc0 = [0.0f64; 4];
            let mut acc1 = [0.0f64; 4];
            for j in 0..4 {
                acc0[j] = a[j] * conv_tap_f64(f, f_reverse, j);
                acc1[j] = a[4 + j] * conv_tap_f64(f, f_reverse, 4 + j);
            }
            k = 8;
            while k + 8 <= p {
                for j in 0..4 {
                    acc0[j] = a[k + j].mul_add(conv_tap_f64(f, f_reverse, k + j), acc0[j]);
                    acc1[j] = a[k + 4 + j].mul_add(conv_tap_f64(f, f_reverse, k + 4 + j), acc1[j]);
                }
                k += 8;
            }
            for j in 0..4 {
                v[j] = acc0[j] + acc1[j];
            }
            if k + 4 <= p {
                for j in 0..4 {
                    v[j] = a[k + j].mul_add(conv_tap_f64(f, f_reverse, k + j), v[j]);
                }
                k += 4;
            }
        } else {
            for j in 0..4 {
                v[j] = a[j] * conv_tap_f64(f, f_reverse, j);
            }
            k = 4;
        }

        while k < p {
            v[0] = a[k].mul_add(conv_tap_f64(f, f_reverse, k), v[0]);
            k += 1;
        }
        out[lane] = (v[0] + v[1]) + (v[2] + v[3]);
    }
    c_out[0] = out[0];
    c_out[1] = out[1];
}

fn conv_d_block1(a: &[f64], f: &[f64], f_reverse: bool) -> f64 {
    let p = f.len();
    let mut v = [0.0f64; 4];
    let mut k = 0usize;
    while k + 4 <= p {
        for j in 0..4 {
            v[j] = a[k + j].mul_add(conv_tap_f64(f, f_reverse, k + j), v[j]);
        }
        k += 4;
    }
    let mut s = (v[0] + v[2]) + (v[1] + v[3]);
    while k < p {
        s = a[k].mul_add(conv_tap_f64(f, f_reverse, k), s);
        k += 1;
    }
    s
}

/// Bit-exact macOS ARM64 `vDSP_convD` (unit stride, double precision).
///
/// # Slice Convention
/// - `c` has length `N` (number of outputs to compute).
/// - `f` has length `P` (number of filter taps).
/// - `a` must have length at least `N + P - 1` when `N > 0 && P > 0`.
/// - When `f_reverse == false` (matches Apple `IF = +1`, correlation):
///   `c[n] = sum_{k=0..P} a[n + k] * f[k]`.
/// - When `f_reverse == true` (matches Apple `IF = -1` starting at `&f[P - 1]`, convolution):
///   `c[n] = sum_{k=0..P} a[n + k] * f[P - 1 - k]` (i.e., `f` is indexed backwards
///   from `f.len() - 1` down to `0`).
pub fn conv_d(a: &[f64], f: &[f64], f_reverse: bool, c: &mut [f64]) {
    let n = c.len();
    let p = f.len();
    if n == 0 {
        return;
    }
    if p == 0 {
        c.fill(0.0);
        return;
    }
    assert!(
        a.len() >= n + p - 1,
        "conv_d: input slice too short ({} < {})",
        a.len(),
        n + p - 1
    );

    if p == 1 {
        let f0 = conv_tap_f64(f, f_reverse, 0);
        for idx in 0..n {
            c[idx] = a[idx] * f0;
        }
        return;
    }
    if p == 2 {
        let f0 = conv_tap_f64(f, f_reverse, 0);
        let f1 = conv_tap_f64(f, f_reverse, 1);
        for idx in 0..n {
            c[idx] = a[idx].mul_add(f0, a[idx + 1] * f1);
        }
        return;
    }
    if p == 3 {
        let f0 = conv_tap_f64(f, f_reverse, 0);
        let f1 = conv_tap_f64(f, f_reverse, 1);
        let f2 = conv_tap_f64(f, f_reverse, 2);
        for idx in 0..n {
            let mut s = 0.0f64;
            s = a[idx].mul_add(f0, s);
            s = a[idx + 1].mul_add(f1, s);
            s = a[idx + 2].mul_add(f2, s);
            c[idx] = s;
        }
        return;
    }

    let mut idx = 0usize;
    while idx + 8 <= n {
        conv_d_block8(&a[idx..], f, f_reverse, &mut c[idx..idx + 8]);
        idx += 8;
    }
    while idx + 2 <= n {
        conv_d_block2(&a[idx..], f, f_reverse, &mut c[idx..idx + 2]);
        idx += 2;
    }
    if idx < n {
        c[idx] = conv_d_block1(&a[idx..], f, f_reverse);
    }
}
