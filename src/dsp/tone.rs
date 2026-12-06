// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust `AUToneMeister` (`tmst`) engine backing
//! `03_Tone1`, `05_Tone2`, and `08_Tone3` (plus all 13 fleet filter types).
//!
//! Architecture (matching macOS `AUToneMeister` to 0 ULP):
//! 1. Optional scalar input gain (`powf(10, input_gain_db / 20)`).
//! 2. All active static slots FIRST in strict slot order inside one multi-channel
//!    `BiquadmSetup` (`vDSP_biquadm`). When there are no dynamic slots and
//!    `n_sec > 0`, `phase_flip_mask` is folded into section 0 `[b0, b1, b2]` so
//!    zero samples preserve their `+0.0f` sign bit.
//! 3. All active dynamic slots (`DynamicPeaking`, `DynamicLowShelf`,
//!    `DynamicHighShelf`) AFTER static slots in strict slot order:
//!    - `DynamicPeaking` (type 15): parallel `BP(f0, Q)` with mono `L + R` BP
//!      sidechain, block-RMS + 1-pole AR (`enable_ar = true`) or full-rate 4-pole
//!      1-decade Bedrosian/Weaver elliptic Hilbert + 16-sample ZOH hop
//!      (`enable_ar = false`), 44-knot `[-100, 0] dB` Uniform Cubic B-Spline LUT,
//!      and 3-tier float32 `20 Hz` `Biquad3Tier` linear-gain smoother.
//!    - `DynamicLowShelf` (type 17): mono `L + R` `LP2(f0)` sidechain + elliptic
//!      Hilbert at `f0 / sqrt(20)` (16-sample ZOH hop), 44-knot Cubic B-Spline
//!      LUT, 3-tier `20 Hz` `Biquad3Tier` smoother, 1024-sample boxcar pole
//!      target `K_p = K / mean(G)`, and 961-sample quadratic output crossfade.
//!    - `DynamicHighShelf` (type 18): fleet dynamic high-shelf support.
//! 4. Optional `output_gain_db` and remaining `phase_flip_mask` scaling.
//! 5. For `mvsc`-morphed banks (`!morph_from_taper_db && mvsc > 0`), applies the
//!    1920-sample (`40 ms` at `48 kHz`) quadratic startup crossfade
//!    `w(n) = (n / 1920)^2` from the unmorphed base bank to the morphed bank.

use std::f32::consts::PI as PIF;
use std::f64::consts::PI as PID;

use crate::config::{ToneBankConfig, ToneFilterType, ToneSlotConfig};
use crate::primitives::apple_libm;
use crate::primitives::vdsp_biquadm::BiquadmSetup;

/// Maximum per-call frame count processed without chunking (zero RT heap allocations).
const MAX_SCRATCH: usize = 2048;
/// Default `AUToneMeister` `MaxAllowedFilterOrder` (param 5).
const DEFAULT_MAX_ORDER: i32 = 10;
/// Default `AUToneMeister` `AlgorithmVersion` (param 12).
const DEFAULT_ALG_VER: i32 = 1;
/// Dynamic low-shelf boxcar window length (power of 2).
const DYN17_BOXCAR_LEN: usize = 1024;
/// Exact `10 * log10(2)` / `20 * log10(sqrt(2))` offset for mono `L + R` sidechain.
const HALF_POWER_DB: f64 = 3.010_299_956_639_812;
/// Exact `1 / sqrt(2)` matching `stage08_tone3.c`.
const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

#[inline]
fn is_dynamic_type(ft: ToneFilterType) -> bool {
    matches!(
        ft,
        ToneFilterType::DynamicPeaking
            | ToneFilterType::DynamicLowShelf
            | ToneFilterType::DynamicHighShelf
    )
}

#[inline]
fn gain_db_to_f32(db: f64) -> f32 {
    let dbf = db as f32;
    if dbf != 0.0f32 {
        apple_libm::powf(10.0f32, dbf / 20.0f32)
    } else {
        1.0f32
    }
}

// =========================================================================
// 1. Static biquad coefficient designers (1:1 with stage08_tone3.c + fleet)
// =========================================================================

#[derive(Clone, Copy, Debug)]
struct BiquadSec {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadSec {
    #[inline]
    const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }

    #[inline]
    const fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self { b0, b1, b2, a1, a2 }
    }

    #[inline]
    fn from_unnorm(b: [f64; 3], a: [f64; 3]) -> Self {
        let a0 = if a[0].abs() > 1e-15 { a[0] } else { 1.0 };
        Self {
            b0: b[0] / a0,
            b1: b[1] / a0,
            b2: b[2] / a0,
            a1: a[1] / a0,
            a2: a[2] / a0,
        }
    }
}

/// Type 9 (`ScalarGain`): `[f32(10^(g/20)), 0, 0, 0, 0]`.
fn design_gain(gain_db: f32, dst: &mut Vec<BiquadSec>) {
    let g = apple_libm::powf(10.0f32, gain_db / 20.0f32);
    dst.push(BiquadSec::new(g as f64, 0.0, 0.0, 0.0, 0.0));
}

/// Types 3 & 4 (`LowPass` / `HighPass`): Proakis/Mitra FMA Butterworth + 1st-order `cot`.
fn design_butterworth(f0: f32, order: i32, is_hp: bool, fs: f64, dst: &mut Vec<BiquadSec>) {
    let order = order.clamp(1, 20);
    let n_pairs = order / 2;
    let w0 = (2.0f32 * PIF) * f0 / (fs as f32);
    let cw = apple_libm::cosf(w0);
    let sw = apple_libm::sinf(w0);

    for k in 0..n_pairs {
        let sp = (((2 * k + 1) as f64) * PID / (2.0 * (order as f64))).sin() as f32;
        let a2 = (-sp).mul_add(sw, 1.0f32) / sp.mul_add(sw, 1.0f32);
        let a1 = -(1.0f32 + a2) * cw;
        let b0 = if is_hp {
            ((1.0f32 - a1) + a2) * 0.25f32
        } else {
            ((1.0f32 + a2) + a1) * 0.25f32
        };
        let b1 = if is_hp { -2.0f32 * b0 } else { 2.0f32 * b0 };
        dst.push(BiquadSec::new(
            b0 as f64, b1 as f64, b0 as f64, a1 as f64, a2 as f64,
        ));
    }

    if (order & 1) != 0 {
        let cot_w = (1.0 / ((PIF as f64) * (f0 as f64) / fs).tan()) as f32;
        let a1 = (1.0f32 - cot_w) / (1.0f32 + cot_w);
        let b0 = if is_hp {
            (1.0f32 - a1) * 0.5f32
        } else {
            (1.0f32 + a1) * 0.5f32
        };
        let b1 = if is_hp { -b0 } else { b0 };
        dst.push(BiquadSec::new(b0 as f64, b1 as f64, 0.0, a1 as f64, 0.0));
    }
}

/// Type 1 (`Peaking`): impulse-invariant `exp2f` poles + Vicanek 3-point magnitude matching
/// at `w = 0, pi/3, 2*pi/3` + exact double-precision cut inversion `1 / H_boost`.
fn design_peaking(
    f0: f32,
    q: f32,
    gain_db: f32,
    alg_ver: i32,
    fs: f32,
    dst: &mut Vec<BiquadSec>,
) {
    if gain_db == 0.0f32 || !q.is_finite() || q <= 0.0f32 {
        dst.push(BiquadSec::identity());
        return;
    }
    const LOG2EF: f32 = std::f32::consts::LOG2_E;
    let inv = gain_db < 0.0f32;
    let g = gain_db.abs();
    let g_lin = apple_libm::powf(10.0f32, 0.05f32 * g);
    let a_lin = g_lin.sqrt();
    let qp = if alg_ver == 0 { q * g_lin } else { q * a_lin };

    let w0 = (2.0 * PID * (f0 as f64) / (fs as f64)) as f32;
    let sig = w0 / (2.0f32 * qp);
    let sw = sig / w0;
    let a1 = if sw <= 1.0f32 {
        -2.0f32
            * apple_libm::exp2f(-sig * LOG2EF)
            * apple_libm::cosf(w0 * (1.0f32 - sw * sw).sqrt())
    } else {
        -2.0f32 * apple_libm::exp2f(-sig * LOG2EF) * (w0 * (sw * sw - 1.0f32).sqrt()).cosh()
    };
    let a2 = apple_libm::exp2f(-2.0f32 * sig * LOG2EF);

    const S32: f32 = 0.866_025_403_784_438_6f32;
    let r1 = (1.0f32 + 0.5f32 * a1) - 0.5f32 * a2;
    let i1 = S32 * (a1 + a2);
    let r2 = (1.0f32 - 0.5f32 * a1) - 0.5f32 * a2;
    let i2 = S32 * (a1 - a2);
    let a1f = i1.mul_add(i1, r1 * r1);
    let a2f = i2.mul_add(i2, r2 * r2);

    let w1 = PIF / 3.0f32;
    let w2 = (2.0f32 * PIF) / 3.0f32;
    let d1 = (-w1).mul_add(w1, w0 * w0);
    let d2 = (-w2).mul_add(w2, w0 * w0);
    let (h1, h2) = if alg_ver == 0 {
        let n1 = (w0 * w1) / q;
        let k1 = (w0 * w1) / qp;
        let n2 = (w0 * w2) / q;
        let k2 = (w0 * w2) / qp;
        (
            (n1.mul_add(n1, d1 * d1) / k1.mul_add(k1, d1 * d1)).sqrt(),
            (n2.mul_add(n2, d2 * d2) / k2.mul_add(k2, d2 * d2)).sqrt(),
        )
    } else {
        let n1 = ((w0 * w1) * a_lin) / q;
        let k1 = (w0 * w1) / (q * a_lin);
        let n2 = ((w0 * w2) * a_lin) / q;
        let k2 = (w0 * w2) / (q * a_lin);
        (
            (n1.mul_add(n1, d1 * d1) / k1.mul_add(k1, d1 * d1)).sqrt(),
            (n2.mul_add(n2, d2 * d2) / k2.mul_add(k2, d2 * d2)).sqrt(),
        )
    };

    let s0d = 1.0 + (a1 as f64) + (a2 as f64);
    let m0d = s0d * s0d;
    let m1d = (a1f as f64) * ((h1 as f64) * (h1 as f64));
    let m2d = (a2f as f64) * ((h2 as f64) * (h2 as f64));
    let b1_cap = (m0d - 2.0 * m1d) + 2.0 * m2d;
    let b2_cap = (2.0 * m1d - (4.0 / 3.0) * m0d) - (2.0 / 3.0) * m2d;
    if b1_cap < 0.0 {
        dst.push(BiquadSec::identity());
        return;
    }
    let s_b1 = b1_cap.sqrt();
    let wd = 0.5 * (s0d + s_b1);
    let b1d = 0.5 * (s0d - s_b1);
    let disc = wd * wd + b2_cap;
    if disc < 0.0 {
        dst.push(BiquadSec::identity());
        return;
    }
    let b0d = 0.5 * (wd + disc.sqrt());
    let b2d = wd - b0d;

    if inv {
        dst.push(BiquadSec::new(
            1.0 / b0d,
            (a1 as f64) / b0d,
            (a2 as f64) / b0d,
            b1d / b0d,
            b2d / b0d,
        ));
    } else {
        dst.push(BiquadSec::new(b0d, b1d, b2d, a1 as f64, a2 as f64));
    }
}

/// Type 2 (`FirstOrderShelf`) & Type 0 (`BandShelf` edges): Continuous-order Butterworth Shelf.
#[allow(clippy::too_many_arguments)]
fn design_cont_shelf(
    f_a: f32,
    f_b: f32,
    gain_db: f32,
    max_order: i32,
    fs: f64,
    rev_pairs: bool,
    split_n1: bool,
    rem_first: bool,
    dst: &mut Vec<BiquadSec>,
) {
    if gain_db == 0.0f32 {
        return;
    }
    let is_hs = f_a > f_b;
    let f_hi = if is_hs { f_a as f64 } else { f_b as f64 };
    let f_lo = if is_hs { f_b as f64 } else { f_a as f64 };
    let mut ratio = f_hi / f_lo;
    if ratio <= 1.0 {
        ratio = 1.0001;
    }

    let mut n_ord = (gain_db as f64).abs() / (3.0 * ratio.log2());
    if n_ord < 1.0 {
        n_ord = 1.0;
    }
    if n_ord > (max_order as f64) {
        n_ord = max_order as f64;
    }

    let wc = (PID * (f_lo * f_hi).sqrt() / fs).tan();
    let g_lin = 10.0_f64.powf((gain_db as f64) / 20.0);

    if n_ord <= 1.0 + 1e-12 && split_n1 {
        let a_lin = g_lin.sqrt();
        if is_hs {
            let d0 = 1.0 / a_lin + wc;
            let d1 = 1.0 + wc;
            dst.push(BiquadSec::new(
                (1.0 + wc) / d0,
                (wc - 1.0) / d0,
                0.0,
                (wc - 1.0 / a_lin) / d0,
                0.0,
            ));
            dst.push(BiquadSec::new(
                (a_lin + wc) / d1,
                (wc - a_lin) / d1,
                0.0,
                (wc - 1.0) / d1,
                0.0,
            ));
        } else {
            let wp = wc / a_lin;
            let wz = wc * a_lin;
            let d0 = 1.0 + wp;
            let d1 = 1.0 + wc;
            dst.push(BiquadSec::new(
                (1.0 + wc) / d0,
                (wc - 1.0) / d0,
                0.0,
                (wp - 1.0) / d0,
                0.0,
            ));
            dst.push(BiquadSec::new(
                (1.0 + wz) / d1,
                (wz - 1.0) / d1,
                0.0,
                (wc - 1.0) / d1,
                0.0,
            ));
        }
        return;
    }

    let m_lo = n_ord.floor() as i32;
    let m_hi = n_ord.ceil() as i32;
    let frac = n_ord - (m_lo as f64);
    let n_pairs = m_hi / 2;
    let rem = n_ord - 2.0 * (n_pairs as f64);

    let has_rem = rem.abs() > 1e-12;
    let rsec = if has_rem {
        let g_r = g_lin.powf(rem / (2.0 * n_ord));
        let (wz, wp, sc) = if is_hs {
            (wc / g_r, wc * g_r, g_lin.powf(rem / n_ord))
        } else {
            (wc * g_r, wc / g_r, 1.0)
        };
        let dp = 1.0 + wp;
        BiquadSec::new(
            sc * (1.0 + wz) / dp,
            sc * (wz - 1.0) / dp,
            0.0,
            (wp - 1.0) / dp,
            0.0,
        )
    } else {
        BiquadSec::identity()
    };

    if rem_first && has_rem {
        dst.push(rsec);
    }

    for idx in 0..n_pairs {
        let k = if rev_pairs { n_pairs - 1 - idx } else { idx };
        let mut th_lo = if m_lo > 0 {
            PID * ((m_lo - 2 * k - 1) as f64) / (2.0 * (m_lo as f64))
        } else {
            0.0
        };
        if th_lo < 0.0 {
            th_lo = 0.0;
        }
        let mut th_hi = PID * ((m_hi - 2 * k - 1) as f64) / (2.0 * (m_hi as f64));
        if th_hi < 0.0 {
            th_hi = 0.0;
        }
        let th = th_lo + frac * (th_hi - th_lo);
        let c = 2.0 * th.cos();

        let g_p = g_lin.powf(1.0 / (2.0 * n_ord));
        let (wz, wp, sc) = if is_hs {
            (wc / g_p, wc * g_p, g_lin.powf(2.0 / n_ord))
        } else {
            (wc * g_p, wc / g_p, 1.0)
        };
        let dp = 1.0 + c * wp + wp * wp;
        dst.push(BiquadSec::new(
            sc * (1.0 + c * wz + wz * wz) / dp,
            sc * 2.0 * (wz * wz - 1.0) / dp,
            sc * (1.0 - c * wz + wz * wz) / dp,
            2.0 * (wp * wp - 1.0) / dp,
            (1.0 - c * wp + wp * wp) / dp,
        ));
    }

    if !rem_first && has_rem {
        dst.push(rsec);
    }
}

fn rbj_lowshelf_sec(f0: f64, q: f64, gain_db: f64, sr: f64) -> BiquadSec {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PID * f / sr;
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
    BiquadSec::from_unnorm(b, a)
}

fn rbj_highshelf_sec(f0: f64, q: f64, gain_db: f64, sr: f64) -> BiquadSec {
    let f = f0.clamp(5.0, 0.49 * sr);
    let a_lin = 10.0_f64.powf(gain_db / 40.0);
    let w0 = 2.0 * PID * f / sr;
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
    BiquadSec::from_unnorm(b, a)
}

fn first_order_highshelf_sec(fc: f64, gain_db: f64, sr: f64) -> BiquadSec {
    let f = fc.clamp(5.0, 0.49 * sr);
    let g = 10.0_f64.powf(gain_db / 20.0);
    let k = (PID * f / sr).tan();
    let sg = g.sqrt();
    BiquadSec::from_unnorm([g + sg * k, -g + sg * k, 0.0], [1.0 + sg * k, -1.0 + sg * k, 0.0])
}

fn resonant_hp2_sec(f0: f64, q: f64, sr: f64) -> BiquadSec {
    let f = f0.clamp(5.0, 0.49 * sr);
    let w0 = 2.0 * PID * f / sr;
    let c = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(0.1));
    BiquadSec::from_unnorm(
        [(1.0 + c) * 0.5, -(1.0 + c), (1.0 + c) * 0.5],
        [1.0 + alpha, -2.0 * c, 1.0 - alpha],
    )
}

fn design_static_slot(
    slot: &ToneSlotConfig,
    f_hz: f32,
    g_db: f32,
    fs: f64,
    dst: &mut Vec<BiquadSec>,
) {
    dst.clear();
    match slot.filter_type {
        ToneFilterType::ScalarGain => design_gain(g_db, dst),
        ToneFilterType::HighPass => {
            let ord = (slot.order as f32).round() as i32;
            design_butterworth(f_hz, ord, true, fs, dst);
        }
        ToneFilterType::LowPass => {
            let ord = (slot.order as f32).round() as i32;
            design_butterworth(f_hz, ord, false, fs, dst);
        }
        ToneFilterType::Peaking => {
            design_peaking(f_hz, slot.q as f32, g_db, DEFAULT_ALG_VER, fs as f32, dst);
        }
        ToneFilterType::FirstOrderShelf => {
            if slot.q > 20.0 {
                design_cont_shelf(
                    f_hz,
                    slot.q as f32,
                    g_db,
                    DEFAULT_MAX_ORDER,
                    fs,
                    true,
                    true,
                    false,
                    dst,
                );
            } else {
                dst.push(first_order_highshelf_sec(f_hz as f64, g_db as f64, fs));
            }
        }
        ToneFilterType::BandShelf => {
            let f0 = f_hz;
            let f1 = slot.q as f32;
            let f2 = slot.order as f32;
            let f3 = slot.threshold_db.unwrap_or(2000.0) as f32;
            design_cont_shelf(f2, f3, g_db, DEFAULT_MAX_ORDER, fs, false, false, true, dst);
            design_cont_shelf(f0, f1, -g_db, DEFAULT_MAX_ORDER, fs, false, false, true, dst);
        }
        ToneFilterType::LowShelf => {
            dst.push(rbj_lowshelf_sec(f_hz as f64, slot.q, g_db as f64, fs));
        }
        ToneFilterType::HighShelf => {
            dst.push(rbj_highshelf_sec(f_hz as f64, slot.q, g_db as f64, fs));
        }
        ToneFilterType::ResonantHighPass => {
            dst.push(resonant_hp2_sec(f_hz as f64, slot.q, fs));
        }
        ToneFilterType::Tilt => {
            let spread = 2.0_f64.powf(1.45 * slot.q.max(0.3));
            let mut s1 = first_order_highshelf_sec((f_hz as f64) / spread, g_db as f64, fs);
            let s2 = first_order_highshelf_sec((f_hz as f64) * spread, g_db as f64, fs);
            let sc = 10.0_f64.powf(-(g_db as f64) / 20.0);
            s1.b0 *= sc;
            s1.b1 *= sc;
            s1.b2 *= sc;
            dst.push(s1);
            dst.push(s2);
        }
        ToneFilterType::DynamicPeaking
        | ToneFilterType::DynamicLowShelf
        | ToneFilterType::DynamicHighShelf => {}
    }
}

/// Evaluate piecewise-linear dB gain / piecewise-log Hz frequency Aux morphing
/// matching `tone_apply_aux_morph` in `stage08_tone3.c`.
fn eval_slot_morph(slot: &ToneSlotConfig, morph_param: f64, morph_from_taper_db: bool) -> (f32, f32) {
    let pts = &slot.morph_points;
    if pts.is_empty() {
        return (slot.freq_hz as f32, slot.gain_db as f32);
    }
    let v = if morph_from_taper_db {
        morph_param
    } else {
        (morph_param as f32) as f64
    };
    let first = &pts[0];
    let p_first = (first.mvsc as f32) as f64;
    if v <= p_first {
        return (first.freq_hz as f32, first.gain_db as f32);
    }
    let last = &pts[pts.len() - 1];
    let p_last = (last.mvsc as f32) as f64;
    if v >= p_last {
        return (last.freq_hz as f32, last.gain_db as f32);
    }
    for w in pts.windows(2) {
        let a = (w[0].mvsc as f32) as f64;
        let b = (w[1].mvsc as f32) as f64;
        if v <= b {
            let t = if b > a { (v - a) / (b - a) } else { 0.0 };
            let g0 = (w[0].gain_db as f32) as f64;
            let g1 = (w[1].gain_db as f32) as f64;
            let f0 = (w[0].freq_hz as f32) as f64;
            let f1 = (w[1].freq_hz as f32) as f64;
            let g_out = g0 + t * (g1 - g0);
            let f_out = if f0 > 0.0 && f1 > 0.0 {
                f0 * (f1 / f0).powf(t)
            } else {
                f0 + t * (f1 - f0)
            };
            return (f_out as f32, g_out as f32);
        }
    }
    (last.freq_hz as f32, last.gain_db as f32)
}

// =========================================================================
// 2. Dynamic DSP primitives (1:1 with stage08_tone3.c)
// =========================================================================

#[derive(Clone, Debug)]
struct DynBq {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl DynBq {
    fn new_bp(f0: f64, q: f64, fs: f64) -> Self {
        let mut s = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        s.set_bp(f0, q, fs);
        s
    }

    fn set_bp(&mut self, f0: f64, q: f64, fs: f64) {
        let k = (PID * f0 / fs).tan();
        let d = 1.0 + k / q + k * k;
        self.b0 = (k / q) / d;
        self.b1 = 0.0;
        self.b2 = -self.b0;
        self.a1 = 2.0 * (k * k - 1.0) / d;
        self.a2 = (1.0 - k / q + k * k) / d;
    }

    fn new_lp2(fc: f64, q: f64, fs: f64) -> Self {
        let mut s = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        s.set_lp2(fc, q, fs);
        s
    }

    fn set_lp2(&mut self, fc: f64, q: f64, fs: f64) {
        let k = (PID * fc / fs).tan();
        let d = 1.0 + k / q + k * k;
        self.b0 = (k * k) / d;
        self.b1 = 2.0 * self.b0;
        self.b2 = self.b0;
        self.a1 = 2.0 * (k * k - 1.0) / d;
        self.a2 = (1.0 - k / q + k * k) / d;
    }

    fn new_hp2(fc: f64, q: f64, fs: f64) -> Self {
        let mut s = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        s.set_hp2(fc, q, fs);
        s
    }

    fn set_hp2(&mut self, fc: f64, q: f64, fs: f64) {
        let k = (PID * fc.clamp(5.0, 0.49 * fs) / fs).tan();
        let d = 1.0 + k / q + k * k;
        self.b0 = 1.0 / d;
        self.b1 = -2.0 * self.b0;
        self.b2 = self.b0;
        self.a1 = 2.0 * (k * k - 1.0) / d;
        self.a2 = (1.0 - k / q + k * k) / d;
    }

    fn set_first_order_hs(&mut self, fc: f64, gain_db: f64, fs: f64) {
        let sec = first_order_highshelf_sec(fc, gain_db, fs);
        self.b0 = sec.b0;
        self.b1 = sec.b1;
        self.b2 = sec.b2;
        self.a1 = sec.a1;
        self.a2 = sec.a2;
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// 2-path 2+2 real-pole 1-decade (`B = 10`) Bedrosian/Weaver elliptic allpass Hilbert.
#[derive(Clone, Debug)]
struct DynHilb {
    a: [f64; 2],
    b: [f64; 2],
    xa1: [f64; 2],
    ya1: [f64; 2],
    xb1: [f64; 2],
    yb1: [f64; 2],
}

impl DynHilb {
    fn new(f_hilb: f64, fs: f64) -> Self {
        let mut h = Self {
            a: [0.0; 2],
            b: [0.0; 2],
            xa1: [0.0; 2],
            ya1: [0.0; 2],
            xb1: [0.0; 2],
            yb1: [0.0; 2],
        };
        h.set_center(f_hilb, fs);
        h
    }

    fn set_center(&mut self, f_hilb: f64, fs: f64) {
        let mut fc = f_hilb;
        if fc < 10.0 {
            fc = 10.0;
        }
        if fc > 0.2 * fs {
            fc = 0.2 * fs;
        }
        let k = (PID * fc / fs).tan();
        const R: [f64; 4] = [0.1514, 0.5970, 1.6750, 6.6053];
        for i in 0..2 {
            let ta = R[2 * i] * k;
            let tb = R[2 * i + 1] * k;
            self.a[i] = (1.0 - ta) / (1.0 + ta);
            self.b[i] = (1.0 - tb) / (1.0 + tb);
        }
    }

    #[inline(always)]
    fn env2(&mut self, x: f64) -> f64 {
        let mut va = x;
        let mut vb = x;
        for i in 0..2 {
            let ca = self.a[i];
            let ya = self.xa1[i] + ca * (self.ya1[i] - va);
            self.xa1[i] = va;
            self.ya1[i] = ya;
            va = ya;

            let cb = self.b[i];
            let yb = self.xb1[i] + cb * (self.yb1[i] - vb);
            self.xb1[i] = vb;
            self.yb1[i] = yb;
            vb = yb;
        }
        0.5 * (va * va + vb * vb)
    }
}

/// Exact 44-knot `[-100, 0] dB` (`step = 100/43 dB`) Uniform Cubic B-Spline LUT.
#[inline]
fn dyn_gain_db_bsp3(
    lvl_db: f64,
    thresh_db: f64,
    slope: f64,
    g_max_abs: f64,
    is_up: bool,
) -> f64 {
    const STEP: f64 = 100.0 / 43.0;
    let mut pos = (lvl_db + 100.0) / STEP;
    if pos < 0.0 {
        pos = 0.0;
    }
    if pos > 43.0 {
        pos = 43.0;
    }
    let k = pos.floor() as i32;
    let t = pos - (k as f64);
    let om = 1.0 - t;
    let w0 = om * om * om / 6.0;
    let w1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0;
    let w2 = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0;
    let w3 = t * t * t / 6.0;
    let ws = [w0, w1, w2, w3];
    let mut acc = 0.0;
    for (j, &wj) in ws.iter().enumerate() {
        let mut idx = k + (j as i32) - 1;
        if idx < 0 {
            idx = 0;
        }
        if idx > 43 {
            idx = 43;
        }
        let l_knot = -100.0 + (idx as f64) * STEP;
        let mut raw = if is_up {
            slope * (thresh_db - l_knot)
        } else {
            slope * (l_knot - thresh_db)
        };
        if raw < 0.0 {
            raw = 0.0;
        }
        if raw > g_max_abs {
            raw = g_max_abs;
        }
        acc += wj * raw;
    }
    acc
}

/// 3-tier vectorized float32 TDF-II biquad (`8 -> 4 -> scalar`) matching
/// `dynbq3_init_lp2` / `dynbq3_process` in `stage08_tone3.c` to 0 ULP, including
/// the exact initial state `(z1 = init_val * (1 - b0), z2 = init_val * (b2 - a2))`
/// required to hit the exact float32 deadband steady state under `bs >= 8 / 4..7 / 1..3`.
#[derive(Clone, Debug)]
struct DynBq3 {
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

impl DynBq3 {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            h: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            c1: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            c2: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn init_lp2(fc: f64, q: f64, fs: f64, init_val: f32, bs: usize) -> Self {
        let k = (PID * fc / fs).tan();
        let d = 1.0 + k / q + k * k;
        let b0 = ((k * k) / d) as f32;
        let b1 = 2.0f32 * b0;
        let b2 = b0;
        let a1 = (2.0 * (k * k - 1.0) / d) as f32;
        let a2 = ((1.0 - k / q + k * k) / d) as f32;

        let (bd0, bd1, bd2, ad1, ad2) = (b0 as f64, b1 as f64, b2 as f64, a1 as f64, a2 as f64);
        let mut h = [0.0f32; 8];
        let mut c1 = [0.0f32; 8];
        let mut c2 = [0.0f32; 8];

        let (mut z1d, mut z2d) = (0.0f64, 0.0f64);
        for k in 0..8 {
            let x = if k == 0 { 1.0 } else { 0.0 };
            let y = bd0 * x + z1d;
            z1d = bd1 * x - ad1 * y + z2d;
            z2d = bd2 * x - ad2 * y;
            h[k] = y as f32;
        }
        z1d = 1.0;
        z2d = 0.0;
        for c1k in &mut c1 {
            let y = z1d;
            z1d = -ad1 * y + z2d;
            z2d = -ad2 * y;
            *c1k = y as f32;
        }
        z1d = 0.0;
        z2d = 1.0;
        for c2k in &mut c2 {
            let y = z1d;
            z1d = -ad1 * y + z2d;
            z2d = -ad2 * y;
            *c2k = y as f32;
        }

        let mut bq = Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            h,
            c1,
            c2,
            z1: init_val * (1.0f32 - b0),
            z2: init_val * (b2 - a2),
        };
        let wbs = if bs >= 8 {
            8
        } else if bs >= 4 {
            4
        } else {
            1
        };
        let win = [init_val; 8];
        let mut wout = [0.0f32; 8];
        let n_iter = 24_000 / wbs;
        for _ in 0..n_iter {
            bq.process(&win[..wbs], &mut wout[..wbs]);
        }
        bq
    }

    fn process(&mut self, input: &[f32], out: &mut [f32]) {
        let n = input.len().min(out.len());
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let h = &self.h;
        let c1 = &self.c1;
        let c2 = &self.c2;
        let mut z1 = self.z1;
        let mut z2 = self.z2;
        let mut i = 0usize;

        while i + 8 <= n {
            let x = &input[i..i + 8];
            let y = &mut out[i..i + 8];
            for k in 0..4 {
                let mut acc = h[k] * x[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(x[j], acc);
                }
                y[k] = c2[k].mul_add(z2, c1[k].mul_add(z1, acc));
            }
            for k in 4..8 {
                let a_acc = c1[k].mul_add(
                    z1,
                    h[k - 3].mul_add(
                        x[3],
                        h[k - 2].mul_add(x[2], h[k - 1].mul_add(x[1], h[k] * x[0])),
                    ),
                );
                let mut b_acc = c2[k].mul_add(z2, h[k - 4] * x[4]);
                for j in 5..=k {
                    b_acc = h[k - j].mul_add(x[j], b_acc);
                }
                y[k] = a_acc + b_acc;
            }
            z1 = (-a1).mul_add(y[7], (-a2).mul_add(y[6], b1.mul_add(x[7], b2 * x[6])));
            z2 = (-a2).mul_add(y[7], b2 * x[7]);
            i += 8;
        }
        while i + 4 <= n {
            let x = &input[i..i + 4];
            let y = &mut out[i..i + 4];
            for k in 0..4 {
                let mut acc = h[k] * x[0];
                for j in 1..=k {
                    acc = h[k - j].mul_add(x[j], acc);
                }
                y[k] = c2[k].mul_add(z2, c1[k].mul_add(z1, acc));
            }
            z1 = (-a1).mul_add(y[3], (-a2).mul_add(y[2], b1.mul_add(x[3], b2 * x[2])));
            z2 = (-a2).mul_add(y[3], b2 * x[3]);
            i += 4;
        }
        while i < n {
            let xv = input[i];
            let yv = b0.mul_add(xv, z1);
            z1 = (-a1).mul_add(yv, b1.mul_add(xv, z2));
            z2 = b2.mul_add(xv, (-a2) * yv);
            out[i] = yv;
            i += 1;
        }
        self.z1 = z1;
        self.z2 = z2;
    }
}

/// Pick the two sidechain monitor channels for a dynamic slot.
/// For standard stereo (`n_ch >= 2`, `ch_mask & 3 == 3`) returns `(0, Some(1))` -> `L + R`.
fn pick_sidechain_channels(ch_mask: u32, n_ch: usize) -> (usize, Option<usize>) {
    let mut first = None;
    let mut second = None;
    for c in 0..n_ch.min(32) {
        if (ch_mask & (1u32 << c)) != 0 {
            if first.is_none() {
                first = Some(c);
            } else {
                second = Some(c);
                break;
            }
        }
    }
    match (first, second) {
        (Some(a), b) => (a, b),
        (None, _) => (0, if n_ch > 1 { Some(1) } else { None }),
    }
}

// =========================================================================
// 3. Per-slot dynamic processors (Type 15, Type 17, Type 18)
// =========================================================================

#[derive(Clone, Debug)]
struct DynPeakingState {
    slot_idx: usize,
    ch_mask: u32,
    sc0: usize,
    sc1: Option<usize>,
    f0: f64,
    q: f64,
    g_db_max: f64,
    slope: f64,
    thresh_db: f64,
    att_ms: f64,
    rel_ms: f64,
    ar_en: bool,
    bp_sc: DynBq,
    bp_ch: Vec<DynBq>,
    hb: DynHilb,
    lp_g: DynBq3,
    settled: bool,
    a_att: f64,
    a_rel: f64,
    env: f64,
    env2: f64,
    cur_gt: f32,
    sample_pos: usize,
}

impl DynPeakingState {
    fn new(slot_idx: usize, cfg: &ToneSlotConfig, n_ch: usize, fs: f64) -> Self {
        let f0 = (cfg.freq_hz as f32) as f64;
        let q = (cfg.q as f32) as f64;
        let g_db_max = (cfg.gain_db as f32) as f64;
        let ratio = (cfg.order as f32) as f64;
        let thresh_db = (cfg.threshold_db.unwrap_or(-20.0) as f32) as f64;
        let ar_en = cfg.enable_ar.unwrap_or(cfg.attack_ms.is_some());
        let att_ms = (cfg.attack_ms.unwrap_or(0.0) as f32) as f64;
        let rel_ms = (cfg.release_ms.unwrap_or(0.0) as f32) as f64;
        let slope = if ratio > 0.0 { 1.0 - 1.0 / ratio } else { 0.0 };
        let (sc0, sc1) = pick_sidechain_channels(cfg.channel_mask, n_ch);
        let bp = DynBq::new_bp(f0, q, fs);
        Self {
            slot_idx,
            ch_mask: cfg.channel_mask,
            sc0,
            sc1,
            f0,
            q,
            g_db_max,
            slope,
            thresh_db,
            att_ms,
            rel_ms,
            ar_en,
            bp_sc: bp.clone(),
            bp_ch: vec![bp; n_ch],
            hb: DynHilb::new(f0, fs),
            lp_g: DynBq3::identity(),
            settled: false,
            a_att: 0.0,
            a_rel: 0.0,
            env: 0.0,
            env2: 0.0,
            cur_gt: 1.0f32,
            sample_pos: 0,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64) {
        self.f0 = f_hz as f64;
        self.g_db_max = g_db as f64;
        self.bp_sc.set_bp(self.f0, self.q, fs);
        for bp in &mut self.bp_ch {
            bp.set_bp(self.f0, self.q, fs);
        }
        self.hb.set_center(self.f0, fs);
    }

    fn ensure_settled(&mut self, fs: f64, bs: usize) {
        if self.settled {
            return;
        }
        self.lp_g = DynBq3::init_lp2(20.0, if self.ar_en { 0.642 } else { 0.651 }, fs, 1.0f32, bs);
        let dt = (bs as f64) / fs;
        self.a_att = if self.att_ms > 0.0 {
            (-dt / (self.att_ms * 1e-3)).exp()
        } else {
            0.0
        };
        self.a_rel = if self.rel_ms > 0.0 {
            (-dt / (self.rel_ms * 1e-3)).exp()
        } else {
            0.0
        };
        self.settled = true;
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        gin: &mut [f32],
        gout: &mut [f32],
    ) {
        self.ensure_settled(fs, m);
        let n_ch = channels.len().min(self.bp_ch.len());
        let max_cut = self.g_db_max.abs();
        let is_down = self.g_db_max < 0.0;

        let sc_offset = if self.sc1.is_some() { HALF_POWER_DB } else { 0.0 };
        if self.ar_en {
            let mut acc = 0.0_f64;
            for k in 0..m {
                let x_sc = match self.sc1 {
                    Some(c1) => (channels[self.sc0][k] as f64) + (channels[c1][k] as f64),
                    None => channels[self.sc0][k] as f64,
                };
                let sc = self.bp_sc.step(x_sc);
                acc += sc * sc;
            }
            let rms = (acc / (m as f64)).sqrt();
            if rms > self.env {
                self.env = self.a_att * self.env + (1.0 - self.a_att) * rms;
            } else {
                self.env = self.a_rel * self.env + (1.0 - self.a_rel) * rms;
            }
            let lvl_db = 20.0 * (self.env + 1e-30).log10() - sc_offset;
            let clamped = dyn_gain_db_bsp3(lvl_db, self.thresh_db, self.slope, max_cut, false);
            let gt = 10.0_f64.powf((if is_down { -clamped } else { clamped }) / 20.0) as f32;
            gin[..m].fill(gt);
        } else {
            for k in 0..m {
                let i = self.sample_pos + k;
                let x_sc = match self.sc1 {
                    Some(c1) => (channels[self.sc0][k] as f64) + (channels[c1][k] as f64),
                    None => channels[self.sc0][k] as f64,
                };
                let sc = self.bp_sc.step(x_sc);
                self.env2 = self.hb.env2(sc);
                if (i & 15) == 0 {
                    let lvl_db = 10.0 * (self.env2 + 1e-30).log10() - sc_offset;
                    let clamped =
                        dyn_gain_db_bsp3(lvl_db, self.thresh_db, self.slope, max_cut, false);
                    self.cur_gt =
                        10.0_f64.powf((if is_down { -clamped } else { clamped }) / 20.0) as f32;
                }
                gin[k] = self.cur_gt;
            }
        }

        self.lp_g.process(&gin[..m], &mut gout[..m]);

        for k in 0..m {
            let gl = gout[k] as f64;
            for c in 0..n_ch {
                if (self.ch_mask & (1u32 << c)) != 0 {
                    let x = channels[c][k] as f64;
                    channels[c][k] = (x + (gl - 1.0) * self.bp_ch[c].step(x)) as f32;
                }
            }
        }
        self.sample_pos += m;
    }
}

#[derive(Clone, Debug)]
struct DynLowShelfState {
    slot_idx: usize,
    ch_mask: u32,
    sc0: usize,
    sc1: Option<usize>,
    f0: f64,
    max_boost: f64,
    g_max_lin: f64,
    slope: f64,
    thresh_db: f64,
    att_ms: f64,
    rel_ms: f64,
    ar_en: bool,
    k_coeff: f64,
    kp_old: f64,
    kp_new: f64,
    z_old: Vec<f64>,
    z_new: Vec<f64>,
    xfade_len: usize,
    inv_xf: f64,
    xf_pos: usize,
    g_ring: [f64; DYN17_BOXCAR_LEN],
    g_sum: f64,
    g_idx: usize,
    g_cnt: usize,
    sc_lp: DynBq,
    hb: DynHilb,
    lp_g: DynBq3,
    settled: bool,
    a_att: f64,
    a_rel: f64,
    env: f64,
    env2: f64,
    cur_gt: f32,
    sample_pos: usize,
}

impl DynLowShelfState {
    fn new(slot_idx: usize, cfg: &ToneSlotConfig, n_ch: usize, fs: f64) -> Self {
        let f0 = (cfg.freq_hz as f32) as f64;
        let g_db_max = (cfg.gain_db as f32) as f64;
        let max_boost = if g_db_max > 0.0 { g_db_max } else { 0.0 };
        let g_max_lin = 10.0_f64.powf(max_boost / 20.0);
        let ratio = (cfg.order as f32) as f64;
        let thresh_db = (cfg.threshold_db.unwrap_or(-15.0) as f32) as f64;
        let ar_en = cfg.enable_ar.unwrap_or(cfg.attack_ms.is_some());
        let att_ms = (cfg.attack_ms.unwrap_or(0.0) as f32) as f64;
        let rel_ms = (cfg.release_ms.unwrap_or(0.0) as f32) as f64;
        let slope = if ratio > 0.0 { 1.0 - 1.0 / ratio } else { 0.0 };
        let (sc0, sc1) = pick_sidechain_channels(cfg.channel_mask, n_ch);

        let k_coeff = 2.0 * PID * f0 / fs;
        let kp_init = k_coeff / g_max_lin;
        let xfade_len = (0.02 * fs).round() as usize + 1;
        let inv_xf = 1.0 / ((xfade_len.saturating_sub(1).max(1)) as f64);

        Self {
            slot_idx,
            ch_mask: cfg.channel_mask,
            sc0,
            sc1,
            f0,
            max_boost,
            g_max_lin,
            slope,
            thresh_db,
            att_ms,
            rel_ms,
            ar_en,
            k_coeff,
            kp_old: kp_init,
            kp_new: kp_init,
            z_old: vec![0.0; n_ch],
            z_new: vec![0.0; n_ch],
            xfade_len,
            inv_xf,
            xf_pos: xfade_len,
            g_ring: [0.0; DYN17_BOXCAR_LEN],
            g_sum: 0.0,
            g_idx: 0,
            g_cnt: 0,
            sc_lp: DynBq::new_lp2(f0, INV_SQRT2, fs),
            hb: DynHilb::new(f0 / 20.0_f64.sqrt(), fs),
            lp_g: DynBq3::identity(),
            settled: false,
            a_att: 0.0,
            a_rel: 0.0,
            env: 0.0,
            env2: 0.0,
            cur_gt: g_max_lin as f32,
            sample_pos: 0,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64, is_initial: bool) {
        self.f0 = f_hz as f64;
        let g_db_max = g_db as f64;
        self.max_boost = if g_db_max > 0.0 { g_db_max } else { 0.0 };
        self.g_max_lin = 10.0_f64.powf(self.max_boost / 20.0);
        self.k_coeff = 2.0 * PID * self.f0 / fs;
        self.sc_lp.set_lp2(self.f0, INV_SQRT2, fs);
        self.hb.set_center(self.f0 / 20.0_f64.sqrt(), fs);
        if is_initial {
            let kp_init = self.k_coeff / self.g_max_lin;
            self.kp_old = kp_init;
            self.kp_new = kp_init;
            self.cur_gt = self.g_max_lin as f32;
        }
    }

    fn ensure_settled(&mut self, fs: f64, bs: usize) {
        if self.settled {
            return;
        }
        self.lp_g = DynBq3::init_lp2(20.0, 0.651, fs, 1.0f32, bs);
        let dt = (bs as f64) / fs;
        self.a_att = if self.att_ms > 0.0 {
            (-dt / (self.att_ms * 1e-3)).exp()
        } else {
            0.0
        };
        self.a_rel = if self.rel_ms > 0.0 {
            (-dt / (self.rel_ms * 1e-3)).exp()
        } else {
            0.0
        };
        self.settled = true;
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        gin: &mut [f32],
        gout: &mut [f32],
    ) {
        self.ensure_settled(fs, m);
        let n_ch = channels.len().min(self.z_old.len());

        let sc_offset = if self.sc1.is_some() { HALF_POWER_DB } else { 0.0 };
        if self.ar_en {
            let mut acc = 0.0_f64;
            for k in 0..m {
                let x_sc = match self.sc1 {
                    Some(c1) => (channels[self.sc0][k] as f64) + (channels[c1][k] as f64),
                    None => channels[self.sc0][k] as f64,
                };
                let sc = self.sc_lp.step(x_sc);
                acc += sc * sc;
            }
            let rms = (acc / (m as f64)).sqrt();
            if rms > self.env {
                self.env = self.a_att * self.env + (1.0 - self.a_att) * rms;
            } else {
                self.env = self.a_rel * self.env + (1.0 - self.a_rel) * rms;
            }
            let lvl_db = 20.0 * (self.env + 1e-30).log10() - sc_offset;
            let clamped = dyn_gain_db_bsp3(lvl_db, self.thresh_db, self.slope, self.max_boost, true);
            let gt = 10.0_f64.powf(clamped / 20.0) as f32;
            gin[..m].fill(gt);
        } else {
            for k in 0..m {
                let i = self.sample_pos + k;
                let x_sc = match self.sc1 {
                    Some(c1) => (channels[self.sc0][k] as f64) + (channels[c1][k] as f64),
                    None => channels[self.sc0][k] as f64,
                };
                let sc = self.sc_lp.step(x_sc);
                self.env2 = self.hb.env2(sc);
                if (i & 15) == 0 {
                    let lvl_db = 10.0 * (self.env2 + 1e-30).log10() - sc_offset;
                    let clamped = dyn_gain_db_bsp3(
                        lvl_db,
                        self.thresh_db,
                        self.slope,
                        self.max_boost,
                        true,
                    );
                    self.cur_gt = 10.0_f64.powf(clamped / 20.0) as f32;
                }
                gin[k] = self.cur_gt;
            }
        }

        self.lp_g.process(&gin[..m], &mut gout[..m]);

        // Advance 1024-sample running boxcar over gout[0..m]
        for &gv_f32 in &gout[..m] {
            let mut gv = gv_f32 as f64;
            if gv < 0.2 {
                gv = 0.2;
            }
            if self.g_cnt < DYN17_BOXCAR_LEN {
                self.g_ring[self.g_idx] = gv;
                self.g_sum += gv;
                self.g_cnt += 1;
            } else {
                self.g_sum += gv - self.g_ring[self.g_idx];
                self.g_ring[self.g_idx] = gv;
            }
            self.g_idx = (self.g_idx + 1) & (DYN17_BOXCAR_LEN - 1);
        }

        // Launch a new 961-sample quadratic pole crossfade whenever the previous one finished
        if self.xf_pos >= self.xfade_len {
            let mut g_box = self.g_sum / (self.g_cnt as f64);
            if g_box < 0.2 {
                g_box = 0.2;
            }
            self.kp_new = self.k_coeff / g_box;
            if self.kp_new < 1e-5 {
                self.kp_new = 1e-5;
            }
            if self.sample_pos == 0 {
                self.kp_old = self.kp_new;
            }
            self.z_new[..n_ch].copy_from_slice(&self.z_old[..n_ch]);
            self.xf_pos = 0;
        }

        let mut pb0o = self.kp_old / (1.0 + self.kp_old);
        let mut pa1o = (self.kp_old - 1.0) / (1.0 + self.kp_old);
        let pb0n = self.kp_new / (1.0 + self.kp_new);
        let pa1n = (self.kp_new - 1.0) / (1.0 + self.kp_new);

        for k in 0..m {
            let mut g_lin = gout[k] as f64;
            if g_lin < 0.2 {
                g_lin = 0.2;
            }
            let do_xf = self.xf_pos < self.xfade_len;
            let w = if do_xf {
                let u = if self.xf_pos < self.xfade_len - 1 {
                    (self.xf_pos as f64) * self.inv_xf
                } else {
                    1.0
                };
                u * u
            } else {
                0.0
            };

            for c in 0..n_ch {
                if (self.ch_mask & (1u32 << c)) == 0 {
                    continue;
                }
                let x = channels[c][k] as f64;
                let lp_o = pb0o * x + self.z_old[c];
                self.z_old[c] = pb0o * x - pa1o * lp_o;
                let lp = if do_xf {
                    let lp_n = pb0n * x + self.z_new[c];
                    self.z_new[c] = pb0n * x - pa1n * lp_n;
                    (1.0 - w) * lp_o + w * lp_n
                } else {
                    lp_o
                };
                channels[c][k] = (x + (g_lin - 1.0) * lp) as f32;
            }

            if do_xf {
                self.xf_pos += 1;
                if self.xf_pos >= self.xfade_len {
                    self.kp_old = self.kp_new;
                    self.z_old[..n_ch].copy_from_slice(&self.z_new[..n_ch]);
                    pb0o = pb0n;
                    pa1o = pa1n;
                }
            }
        }
        self.sample_pos += m;
    }
}

#[derive(Clone, Debug)]
struct DynHighShelfState {
    slot_idx: usize,
    ch_mask: u32,
    sc0: usize,
    sc1: Option<usize>,
    f0: f64,
    g_db_max: f64,
    slope: f64,
    thresh_db: f64,
    att_ms: f64,
    rel_ms: f64,
    ar_en: bool,
    sc_hp: DynBq,
    hb: DynHilb,
    hs_ch: Vec<DynBq>,
    lp_g: DynBq3,
    settled: bool,
    a_att: f64,
    a_rel: f64,
    env: f64,
    env2: f64,
    cur_gt: f32,
    sample_pos: usize,
}

impl DynHighShelfState {
    fn new(slot_idx: usize, cfg: &ToneSlotConfig, n_ch: usize, fs: f64) -> Self {
        let f0 = (cfg.freq_hz as f32) as f64;
        let g_db_max = (cfg.gain_db as f32) as f64;
        let ratio = (cfg.order as f32) as f64;
        let thresh_db = (cfg.threshold_db.unwrap_or(-20.0) as f32) as f64;
        let ar_en = cfg.enable_ar.unwrap_or(cfg.attack_ms.is_some());
        let att_ms = (cfg.attack_ms.unwrap_or(0.0) as f32) as f64;
        let rel_ms = (cfg.release_ms.unwrap_or(0.0) as f32) as f64;
        let slope = if ratio > 0.0 { 1.0 - 1.0 / ratio } else { 0.0 };
        let (sc0, sc1) = pick_sidechain_channels(cfg.channel_mask, n_ch);
        let mut hs = DynBq::new_hp2(f0, INV_SQRT2, fs);
        hs.set_first_order_hs(f0, 0.0, fs);
        Self {
            slot_idx,
            ch_mask: cfg.channel_mask,
            sc0,
            sc1,
            f0,
            g_db_max,
            slope,
            thresh_db,
            att_ms,
            rel_ms,
            ar_en,
            sc_hp: DynBq::new_hp2(f0, INV_SQRT2, fs),
            hb: DynHilb::new(f0, fs),
            hs_ch: vec![hs; n_ch],
            lp_g: DynBq3::identity(),
            settled: false,
            a_att: 0.0,
            a_rel: 0.0,
            env: 0.0,
            env2: 0.0,
            cur_gt: 1.0f32,
            sample_pos: 0,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64) {
        self.f0 = f_hz as f64;
        self.g_db_max = g_db as f64;
        self.sc_hp.set_hp2(self.f0, INV_SQRT2, fs);
        self.hb.set_center(self.f0, fs);
    }

    fn ensure_settled(&mut self, fs: f64, bs: usize) {
        if self.settled {
            return;
        }
        self.lp_g = DynBq3::init_lp2(20.0, 0.651, fs, 1.0f32, bs);
        let dt = (bs as f64) / fs;
        self.a_att = if self.att_ms > 0.0 {
            (-dt / (self.att_ms * 1e-3)).exp()
        } else {
            0.0
        };
        self.a_rel = if self.rel_ms > 0.0 {
            (-dt / (self.rel_ms * 1e-3)).exp()
        } else {
            0.0
        };
        self.settled = true;
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        gin: &mut [f32],
        gout: &mut [f32],
    ) {
        self.ensure_settled(fs, m);
        let n_ch = channels.len().min(self.hs_ch.len());
        let is_up = self.g_db_max > 0.0;
        let max_abs = self.g_db_max.abs();

        let sc_offset = if self.sc1.is_some() { HALF_POWER_DB } else { 0.0 };
        if self.ar_en {
            let mut acc = 0.0_f64;
            for k in 0..m {
                let x_sc = match self.sc1 {
                    Some(c1) => (channels[self.sc0][k] as f64) + (channels[c1][k] as f64),
                    None => channels[self.sc0][k] as f64,
                };
                let sc = self.sc_hp.step(x_sc);
                acc += sc * sc;
            }
            let rms = (acc / (m as f64)).sqrt();
            if rms > self.env {
                self.env = self.a_att * self.env + (1.0 - self.a_att) * rms;
            } else {
                self.env = self.a_rel * self.env + (1.0 - self.a_rel) * rms;
            }
            let lvl_db = 20.0 * (self.env + 1e-30).log10() - sc_offset;
            let clamped = dyn_gain_db_bsp3(lvl_db, self.thresh_db, self.slope, max_abs, is_up);
            let gt = 10.0_f64.powf((if is_up { clamped } else { -clamped }) / 20.0) as f32;
            gin[..m].fill(gt);
        } else {
            for k in 0..m {
                let i = self.sample_pos + k;
                let x_sc = match self.sc1 {
                    Some(c1) => (channels[self.sc0][k] as f64) + (channels[c1][k] as f64),
                    None => channels[self.sc0][k] as f64,
                };
                let sc = self.sc_hp.step(x_sc);
                self.env2 = self.hb.env2(sc);
                if (i & 15) == 0 {
                    let lvl_db = 10.0 * (self.env2 + 1e-30).log10() - sc_offset;
                    let clamped =
                        dyn_gain_db_bsp3(lvl_db, self.thresh_db, self.slope, max_abs, is_up);
                    self.cur_gt =
                        10.0_f64.powf((if is_up { clamped } else { -clamped }) / 20.0) as f32;
                }
                gin[k] = self.cur_gt;
            }
        }

        self.lp_g.process(&gin[..m], &mut gout[..m]);

        for k in 0..m {
            if (k & 15) == 0 {
                let g_db = 20.0 * (gout[k] as f64).max(1e-6).log10();
                for c in 0..n_ch {
                    if (self.ch_mask & (1u32 << c)) != 0 {
                        self.hs_ch[c].set_first_order_hs(self.f0, g_db, fs);
                    }
                }
            }
            for c in 0..n_ch {
                if (self.ch_mask & (1u32 << c)) != 0 {
                    let x = channels[c][k] as f64;
                    channels[c][k] = self.hs_ch[c].step(x) as f32;
                }
            }
        }
        self.sample_pos += m;
    }
}

#[derive(Clone, Debug)]
enum DynSlot {
    Peaking(DynPeakingState),
    LowShelf(DynLowShelfState),
    HighShelf(DynHighShelfState),
}

impl DynSlot {
    fn slot_idx(&self) -> usize {
        match self {
            Self::Peaking(s) => s.slot_idx,
            Self::LowShelf(s) => s.slot_idx,
            Self::HighShelf(s) => s.slot_idx,
        }
    }

    fn apply_morph(&mut self, f_hz: f32, g_db: f32, fs: f64, is_initial: bool) {
        match self {
            Self::Peaking(s) => s.apply_morph(f_hz, g_db, fs),
            Self::LowShelf(s) => s.apply_morph(f_hz, g_db, fs, is_initial),
            Self::HighShelf(s) => s.apply_morph(f_hz, g_db, fs),
        }
    }

    fn process(
        &mut self,
        channels: &mut [&mut [f32]],
        m: usize,
        fs: f64,
        gin: &mut [f32],
        gout: &mut [f32],
    ) {
        match self {
            Self::Peaking(s) => s.process(channels, m, fs, gin, gout),
            Self::LowShelf(s) => s.process(channels, m, fs, gin, gout),
            Self::HighShelf(s) => s.process(channels, m, fs, gin, gout),
        }
    }
}

// =========================================================================
// 4. ToneCore: one full AUToneMeister bank instance
// =========================================================================

#[derive(Clone, Debug)]
struct ToneCore {
    n_ch: usize,
    sr: f64,
    in_gain: f32,
    out_gain: f32,
    phase_flip_mask: u32,
    fold_phase_flip: bool,
    n_sec: usize,
    biquadm: Option<BiquadmSetup>,
    dyn_slots: Vec<DynSlot>,
    // Pre-allocated RT scratch (zero allocs in process())
    gin: Vec<f32>,
    gout: Vec<f32>,
    tmp_secs: Vec<BiquadSec>,
    ch_secs: Vec<Vec<BiquadSec>>,
    coeffs_f32: Vec<f32>,
}

impl ToneCore {
    fn new(
        slots: &[ToneSlotConfig],
        n_ch: usize,
        sr: f64,
        in_gain: f32,
        out_gain: f32,
        phase_flip_mask: u32,
    ) -> Self {
        let mut dyn_slots = Vec::new();
        for (idx, slot) in slots.iter().enumerate() {
            match slot.filter_type {
                ToneFilterType::DynamicPeaking => {
                    dyn_slots.push(DynSlot::Peaking(DynPeakingState::new(idx, slot, n_ch, sr)));
                }
                ToneFilterType::DynamicLowShelf => {
                    dyn_slots.push(DynSlot::LowShelf(DynLowShelfState::new(idx, slot, n_ch, sr)));
                }
                ToneFilterType::DynamicHighShelf => {
                    dyn_slots.push(DynSlot::HighShelf(DynHighShelfState::new(idx, slot, n_ch, sr)));
                }
                _ => {}
            }
        }

        // Compute worst-case static section count across base & all morph points so live
        // coefficient updates never need to resize `BiquadmSetup`.
        let mut tmp_secs = Vec::with_capacity(32);
        let mut ch_secs: Vec<Vec<BiquadSec>> = (0..n_ch).map(|_| Vec::with_capacity(64)).collect();
        let mut max_ch_cap = vec![0usize; n_ch];

        for slot in slots {
            if is_dynamic_type(slot.filter_type) {
                continue;
            }
            let mut slot_max = 0usize;
            design_static_slot(slot, slot.freq_hz as f32, slot.gain_db as f32, sr, &mut tmp_secs);
            slot_max = slot_max.max(tmp_secs.len());
            for pt in &slot.morph_points {
                design_static_slot(slot, pt.freq_hz as f32, pt.gain_db as f32, sr, &mut tmp_secs);
                slot_max = slot_max.max(tmp_secs.len());
            }
            for c in 0..n_ch.min(32) {
                if (slot.channel_mask & (1u32 << c)) != 0 {
                    max_ch_cap[c] += slot_max;
                }
            }
        }

        // Build exact base f64 coefficient table.
        for slot in slots {
            if is_dynamic_type(slot.filter_type) {
                continue;
            }
            design_static_slot(slot, slot.freq_hz as f32, slot.gain_db as f32, sr, &mut tmp_secs);
            for c in 0..n_ch.min(32) {
                if (slot.channel_mask & (1u32 << c)) != 0 {
                    ch_secs[c].extend_from_slice(&tmp_secs);
                }
            }
        }

        let n_sec = max_ch_cap.iter().copied().max().unwrap_or(0);
        let fold_phase_flip = dyn_slots.is_empty() && n_sec > 0 && phase_flip_mask != 0;

        let biquadm = if n_sec > 0 && n_ch > 0 {
            let mut coeffs_f64 = vec![0.0_f64; n_sec * n_ch * 5];
            for s in 0..n_sec {
                for c in 0..n_ch {
                    let base = (s * n_ch + c) * 5;
                    let sec = if s < ch_secs[c].len() {
                        ch_secs[c][s]
                    } else {
                        BiquadSec::identity()
                    };
                    coeffs_f64[base] = sec.b0;
                    coeffs_f64[base + 1] = sec.b1;
                    coeffs_f64[base + 2] = sec.b2;
                    coeffs_f64[base + 3] = sec.a1;
                    coeffs_f64[base + 4] = sec.a2;
                }
            }
            if fold_phase_flip {
                for c in 0..n_ch.min(32) {
                    if (phase_flip_mask & (1u32 << c)) != 0 {
                        let base = c * 5;
                        coeffs_f64[base] = -coeffs_f64[base];
                        coeffs_f64[base + 1] = -coeffs_f64[base + 1];
                        coeffs_f64[base + 2] = -coeffs_f64[base + 2];
                    }
                }
            }
            Some(BiquadmSetup::new(&coeffs_f64, n_sec, n_ch))
        } else {
            None
        };

        let has_dyn = !dyn_slots.is_empty();
        let coeffs_f32 = vec![0.0_f32; n_sec * n_ch * 5];

        Self {
            n_ch,
            sr,
            in_gain,
            out_gain,
            phase_flip_mask,
            fold_phase_flip,
            n_sec,
            biquadm,
            dyn_slots,
            gin: if has_dyn { vec![0.0_f32; MAX_SCRATCH] } else { Vec::new() },
            gout: if has_dyn { vec![0.0_f32; MAX_SCRATCH] } else { Vec::new() },
            tmp_secs,
            ch_secs,
            coeffs_f32,
        }
    }

    /// Update all static & dynamic slot parameters for `morph_param` with zero heap allocations.
    fn update_morph(
        &mut self,
        slots: &[ToneSlotConfig],
        morph_param: f64,
        morph_from_taper_db: bool,
        is_initial: bool,
    ) {
        if self.n_sec > 0 {
            for ch in &mut self.ch_secs {
                ch.clear();
            }
            for slot in slots {
                if is_dynamic_type(slot.filter_type) {
                    continue;
                }
                let (f_hz, g_db) = eval_slot_morph(slot, morph_param, morph_from_taper_db);
                design_static_slot(slot, f_hz, g_db, self.sr, &mut self.tmp_secs);
                for c in 0..self.n_ch.min(32) {
                    if (slot.channel_mask & (1u32 << c)) != 0 {
                        self.ch_secs[c].extend_from_slice(&self.tmp_secs);
                    }
                }
            }
            for s in 0..self.n_sec {
                for c in 0..self.n_ch {
                    let base = (s * self.n_ch + c) * 5;
                    let sec = if s < self.ch_secs[c].len() {
                        self.ch_secs[c][s]
                    } else {
                        BiquadSec::identity()
                    };
                    self.coeffs_f32[base] = sec.b0 as f32;
                    self.coeffs_f32[base + 1] = sec.b1 as f32;
                    self.coeffs_f32[base + 2] = sec.b2 as f32;
                    self.coeffs_f32[base + 3] = sec.a1 as f32;
                    self.coeffs_f32[base + 4] = sec.a2 as f32;
                }
            }
            if self.fold_phase_flip {
                for c in 0..self.n_ch.min(32) {
                    if (self.phase_flip_mask & (1u32 << c)) != 0 {
                        let base = c * 5;
                        self.coeffs_f32[base] = -self.coeffs_f32[base];
                        self.coeffs_f32[base + 1] = -self.coeffs_f32[base + 1];
                        self.coeffs_f32[base + 2] = -self.coeffs_f32[base + 2];
                    }
                }
            }
            if let Some(bqm) = &mut self.biquadm {
                bqm.set_coefficients_f32(&self.coeffs_f32, 0, 0, self.n_sec, self.n_ch);
            }
        }

        for dyn_slot in &mut self.dyn_slots {
            let slot = &slots[dyn_slot.slot_idx()];
            if !slot.morph_points.is_empty() {
                let (f_hz, g_db) = eval_slot_morph(slot, morph_param, morph_from_taper_db);
                dyn_slot.apply_morph(f_hz, g_db, self.sr, is_initial);
            }
        }
    }

    /// Process a single block of `m <= MAX_SCRATCH` frames in-place across `channels`.
    fn process_block(&mut self, channels: &mut [&mut [f32]], m: usize) {
        let n_ch = channels.len().min(self.n_ch).min(32);
        if n_ch == 0 || m == 0 {
            return;
        }

        // Stage 0: scalar input gain
        if self.in_gain != 1.0f32 {
            let g = self.in_gain;
            for ch in channels[..n_ch].iter_mut() {
                for s in &mut ch[..m] {
                    *s *= g;
                }
            }
        }

        // Stage 1: All active static slots FIRST via multi-channel BiquadmSetup
        if let Some(bqm) = &mut self.biquadm {
            bqm.process_inplace(channels, m);
        }

        // Stage 2: All active dynamic slots AFTER static slots in strict slot order
        for dyn_slot in &mut self.dyn_slots {
            dyn_slot.process(channels, m, self.sr, &mut self.gin, &mut self.gout);
        }

        // Stage 3: Output gain and (if not folded into section 0) phase flip
        for (c, ch) in channels[..n_ch].iter_mut().enumerate() {
            let flip = !self.fold_phase_flip && c < 32 && ((self.phase_flip_mask >> c) & 1) != 0;
            let scale = if flip { -self.out_gain } else { self.out_gain };
            if scale == -1.0f32 {
                for s in &mut ch[..m] {
                    *s = f32::from_bits(s.to_bits() ^ 0x8000_0000);
                }
            } else if scale != 1.0f32 {
                for s in &mut ch[..m] {
                    *s *= scale;
                }
            }
        }
    }
}

// =========================================================================
// 5. Public `ToneBank` API
// =========================================================================

/// Clean-room bit-exact `AUToneMeister` multi-channel static + dynamic tone bank.
#[derive(Clone, Debug)]
pub struct ToneBank {
    n_ch: usize,
    morph_from_taper_db: bool,
    has_morph: bool,
    slots: Vec<ToneSlotConfig>,
    main_core: ToneCore,
    old_core: Option<ToneCore>,
    old_buf: Vec<Vec<f32>>,
    cur_morph: Option<f64>,
    xfade_active: bool,
    xfade_pos: usize,
    xfade_len: usize,
}

impl ToneBank {
    /// Construct a new `ToneBank` from `ToneBankConfig` for `n_ch` channels at `sr` Hz.
    pub fn new(cfg: &ToneBankConfig, n_ch: usize, sr: f64) -> Self {
        let mut slots = cfg.slots.clone();
        for s in &mut slots {
            s.morph_points.sort_by(|a, b| {
                a.mvsc
                    .partial_cmp(&b.mvsc)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let has_morph = slots.iter().any(|s| !s.morph_points.is_empty());
        let in_gain = gain_db_to_f32(cfg.input_gain_db);
        let out_gain = gain_db_to_f32(cfg.output_gain_db);

        let main_core = ToneCore::new(&slots, n_ch, sr, in_gain, out_gain, cfg.phase_flip_mask);
        let (old_core, old_buf) = if has_morph && !cfg.morph_from_taper_db {
            (
                Some(ToneCore::new(
                    &slots,
                    n_ch,
                    sr,
                    in_gain,
                    out_gain,
                    cfg.phase_flip_mask,
                )),
                (0..n_ch).map(|_| vec![0.0_f32; MAX_SCRATCH]).collect(),
            )
        } else {
            (None, Vec::new())
        };

        let xfade_len = (0.04 * sr).round() as usize;

        Self {
            n_ch,
            morph_from_taper_db: cfg.morph_from_taper_db,
            has_morph,
            slots,
            main_core,
            old_core,
            old_buf,
            cur_morph: None,
            xfade_active: false,
            xfade_pos: 0,
            xfade_len,
        }
    }

    /// Process planar audio channels in-place at volume control `mvsc` and optional `taper_db`.
    pub fn process(&mut self, channels: &mut [&mut [f32]], mvsc: f64, taper_db: Option<f64>) {
        let n_ch = channels.len().min(self.n_ch).min(32);
        if n_ch == 0 {
            return;
        }
        let total_frames = channels[0].len();
        if total_frames == 0 {
            return;
        }

        if self.has_morph {
            let morph_param = if self.morph_from_taper_db {
                taper_db.unwrap_or(0.0)
            } else {
                (mvsc as f32) as f64
            };
            match self.cur_morph {
                None => {
                    self.main_core.update_morph(
                        &self.slots,
                        morph_param,
                        self.morph_from_taper_db,
                        true,
                    );
                    if !self.morph_from_taper_db
                        && (mvsc as f32) > 0.0f32
                        && self.old_core.is_some()
                        && self.xfade_len > 0
                    {
                        self.xfade_active = true;
                        self.xfade_pos = 0;
                    }
                    self.cur_morph = Some(morph_param);
                }
                Some(prev) if (morph_param - prev).abs() > 1e-6 => {
                    self.main_core.update_morph(
                        &self.slots,
                        morph_param,
                        self.morph_from_taper_db,
                        false,
                    );
                    self.cur_morph = Some(morph_param);
                }
                _ => {}
            }
        }

        // Fast zero-alloc single-block path for `total_frames <= MAX_SCRATCH`
        if total_frames <= MAX_SCRATCH {
            self.process_chunk(channels, total_frames);
            return;
        }

        // Chunked zero-alloc path for oversized blocks (> 2048 frames)
        let mut offset = 0usize;
        while offset < total_frames {
            let m = (total_frames - offset).min(MAX_SCRATCH);
            let mut sub: [&mut [f32]; 32] = Default::default();
            let mut rest = &mut channels[..n_ch];
            for slot in &mut sub[..n_ch] {
                let Some((first, tail)) = rest.split_first_mut() else {
                    break;
                };
                *slot = &mut first[offset..offset + m];
                rest = tail;
            }
            self.process_chunk(&mut sub[..n_ch], m);
            offset += m;
        }
    }

    fn process_chunk(&mut self, channels: &mut [&mut [f32]], m: usize) {
        let n_ch = channels.len().min(self.n_ch).min(32);

        if self.xfade_active {
            let rem = self.xfade_len.saturating_sub(self.xfade_pos);
            let n_old = m.min(rem);
            if n_old > 0 {
                // Copy raw input into `old_buf` before `main_core` processes `channels` in-place
                for c in 0..n_ch {
                    self.old_buf[c][..n_old].copy_from_slice(&channels[c][..n_old]);
                }
                self.main_core.process_block(channels, m);

                if let Some(old_core) = &mut self.old_core {
                    let mut old_slices: [&mut [f32]; 32] = Default::default();
                    let mut rest = &mut self.old_buf[..n_ch];
                    for slot in &mut old_slices[..n_ch] {
                        let Some((first, tail)) = rest.split_first_mut() else {
                            break;
                        };
                        *slot = &mut first[..n_old];
                        rest = tail;
                    }
                    old_core.process_block(&mut old_slices[..n_ch], n_old);
                }

                let inv_len = 1.0 / (self.xfade_len as f64);
                for k in 0..n_old {
                    let u = ((self.xfade_pos + k) as f64) * inv_len;
                    let w = u * u;
                    for c in 0..n_ch {
                        channels[c][k] = ((1.0 - w) * (self.old_buf[c][k] as f64)
                            + w * (channels[c][k] as f64))
                            as f32;
                    }
                }
                self.xfade_pos += n_old;
                if self.xfade_pos >= self.xfade_len {
                    self.xfade_active = false;
                }
                return;
            }
            self.xfade_active = false;
        }

        self.main_core.process_block(channels, m);
    }
}
