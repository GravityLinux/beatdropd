// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room steady-state mechanical limiting & psychoacoustic velocity masking engine
//! for 352-sample lookahead (`lsm2`) speaker protection.
//!
//! Architecture (100% safe Rust, zero RT heap allocations in steady-state processing):
//! - 320-tap (M = 160 group delay) unwindowed IDFT 5-band linear-phase analysis filterbank
//!   with exact partition of unity (`sum_b h_b[n] == delta[n - 159]`).
//! - 192-sample post-filterbank delay (`160` AttackTime + `32` SpeakerResponseLookAhead =
//!   exact `352`-sample total latency matching `bypass_buf[352]`).
//! - Bilinear float64 Thiele-Small velocity `H_v(z)` & displacement `H_x(z)` predictors
//!   with post-limiter output biquads (`hv_out_bq`, `hx_out_bq`) for exact ZIR + ZSR
//!   lookahead decomposition, supporting live closed-loop `R_dc(T)` updates and conservative
//!   cold-`R_dc` fallback.
//! - Exact sequential `Velocity -> Displacement -> SamplePeak` iterative worst-peak
//!   water-filling solver (64 iterations) with `C^1` exponential soft-knee, Pass-2
//!   upper-bounded releasing-band coupling, per-sample `v_lim_win` delay line with
//!   falling-`v_lim` linear V-curve ramp, `MaxVelocityAttenuation` floor, and
//!   `VelocityIgnoreLowBand` / `VelocityIgnoreHighBand` post-solve exemption.
//! - Exact 160-sample raised-cosine attack ramp (`0.99` attack-target margin applied after
//!   `g_vel_min` floor clamping) and 1-pole Euler release (`LowBandReleaseTime` on Band 0,
//!   `FastReleaseTime` on Bands 1..4), plus 0-ULP idle bypass.
//! - Psychoacoustic cross-channel velocity masking engine: 640-pt Hann-windowed real DFT
//!   (`DftZrop640`, 608-sample Hann window zero-padded to 640), precomputed frequency-domain
//!   `|H_tw(k*df)|^2` (or flat `spl_offset_db` fallback), critical-band subband median with
//!   top-2 drop, full-band `L2/L1` tonality penalty, zero-latency `+3.0 / -12.0 dB`
//!   asymmetric deadband hysteresis, 3-state adaptive attack, and multi-tweeter max pooling.
//! - Conservative `g_slow` (thermal + Class-D power-rail gain from `SafetyEngine`) applied
//!   per-sample with Apple `min()` precedence (no double-cutting thermal into mechanical),
//!   hard sample-peak clamp, and non-finite sanitization.

#![forbid(unsafe_code)]

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::config::{DriverSafetySpec, SafetyConfig, VelocityMaskingSpec};
use crate::primitives::vdsp_conv::dotpr;
use crate::primitives::vdsp_fft::DftZrop640;
use crate::primitives::vdsp_vec::ctoz;
use crate::safety::MAX_SAFETY_CHANNELS;

pub const LSM_TOTAL_DELAY: usize = 352;
const N_BANDS: usize = 5;
const FB_LEN: usize = 320;
const FB_HALF: usize = 160;
const FB_TAPS: usize = 320;
const POST_DELAY: usize = 192; // 160 AttackTime + 32 LookAhead
const ATTACK_LEN: usize = 160;
const CHUNK_MAX: usize = 256;
const RING_LEN: usize = 1024;
const RING_MASK: usize = RING_LEN - 1;
const DELAY_RING: usize = 512;
const DELAY_MASK: usize = DELAY_RING - 1;
const TW_IR_LEN: usize = 1024;
const TW_RING_LEN: usize = 2048;
const TW_RING_MASK: usize = TW_RING_LEN - 1;
const MASK_DFT_LEN: usize = 640;
const MASK_DFT_HALF: usize = MASK_DFT_LEN / 2;
const MASK_WIN_LEN: usize = 608;
const UWIN_MAX: usize = POST_DELAY + CHUNK_MAX; // 448
const PASS2_REL_THRESH: f64 = FRAC_1_SQRT_2; // exact -3 dB (0.7071067811865476)

/// Per-channel telemetry returned from one `LsmMechEngine::process_subblock` call.
#[derive(Debug, Clone, Copy, Default)]
pub struct LsmChannelTelemetry {
    pub fast_gain: f64,
    pub vel_gain: f64,
    pub disp_gain: f64,
    pub peak_excursion_ratio: f64,
    pub peak_velocity_ratio: f64,
}

#[derive(Debug, Clone, Copy)]
struct Bq64 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Bq64 {
    const fn zero() -> Self {
        Self {
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Scratch buffers for 640-pt masking DFT (pre-allocated inside `LsmScratch`, zero RT allocs).
#[derive(Debug)]
struct MaskScratch {
    windowed: [f32; MASK_DFT_LEN],
    in_r: [f32; MASK_DFT_HALF],
    in_i: [f32; MASK_DFT_HALF],
    out_r: [f32; MASK_DFT_HALF],
    out_i: [f32; MASK_DFT_HALF],
    sp: [f64; MASK_DFT_HALF],
    sb_val: [f64; MASK_DFT_HALF],
}

impl MaskScratch {
    fn new() -> Self {
        Self {
            windowed: [0.0; MASK_DFT_LEN],
            in_r: [0.0; MASK_DFT_HALF],
            in_i: [0.0; MASK_DFT_HALF],
            out_r: [0.0; MASK_DFT_HALF],
            out_i: [0.0; MASK_DFT_HALF],
            sp: [1e-24; MASK_DFT_HALF],
            sb_val: [0.0; MASK_DFT_HALF],
        }
    }
}

/// Psychoacoustic tweeter->woofer velocity masking detector (pre-allocated, zero RT allocs).
///
/// Implements the exact 640-pt Hann-windowed real DFT (`df = 75 Hz`, 608-sample Hann window),
/// precomputed frequency-domain `|H_tw(k*df)|^2`, critical-band subband table with top-2 drop,
/// exact even/odd linear-power median, full-band `L2/L1` tonality penalty, zero-latency
/// `+3.0 / -12.0 dB` asymmetric deadband hysteresis, and 3-state adaptive attack smoother.
#[derive(Debug)]
struct MaskingDetector {
    source_channel: usize,
    sample_rate_hz: f64,
    has_tweeter_ir: bool,
    tweeter_gain: f64,
    tw_h2: Box<[f64; MASK_DFT_HALF]>,
    mask_sb_lo: Box<[usize; MASK_DFT_HALF]>,
    mask_sb_hi: Box<[usize; MASK_DFT_HALF]>,
    mask_n_sb: usize,
    tw_in_ring: Box<[f32; TW_RING_LEN]>,
    tw_pos: usize,
    tw_active_cnt: usize,
    mask_attack_s: f64,
    mask_attack_fast_s: f64,
    mask_release_s: f64,
    mask_attack_range_db: f64,
    mask_e_db: f64,
    mask_e_hyst: f64,
    mask_e_fast: f64,
    mask_e_slow: f64,
    mask_e_smooth: f64,
    velocity_limits_m_s: [f64; 3],
    mask_energy_db: [f64; 4],
}

impl MaskingDetector {
    fn new(spec: &VelocityMaskingSpec, source_vfs: f64, fs: f64) -> Self {
        let has_tweeter_ir = !spec.tweeter_ir.is_empty();
        let mut tw_h2 = Box::new([0.0f64; MASK_DFT_HALF]);
        let df_m = fs / (MASK_DFT_LEN as f64);

        if has_tweeter_ir {
            let len = spec.tweeter_ir.len().min(TW_IR_LEN);
            let tg2 = source_vfs * source_vfs;
            for (k, h2_slot) in tw_h2.iter_mut().enumerate() {
                let w_k = 2.0 * PI * ((k as f64) * df_m) / fs;
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for (m, &ir_val) in spec.tweeter_ir.iter().take(len).enumerate() {
                    let ir_m = ir_val as f64;
                    let ang = w_k * (m as f64);
                    re += ir_m * ang.cos();
                    im += ir_m * ang.sin();
                }
                *h2_slot = (re * re + im * im) * tg2;
            }
        } else {
            let flat_pa_per_fs = 20e-6_f64 * 10.0_f64.powf(spec.spl_offset_db / 20.0);
            let flat_h2 = flat_pa_per_fs * flat_pa_per_fs;
            tw_h2.fill(flat_h2);
        }

        let klo = ((spec.mask_band_hz[0] / df_m).round() as usize).clamp(1, MASK_DFT_HALF - 1);
        let khi = ((spec.mask_band_hz[1] / df_m).round() as usize).clamp(klo, MASK_DFT_HALF - 1);

        // Critical-band subband table over [klo..=khi] with top-2 subband drop:
        // k<64: w=1, 64..83: w=2, 84..98: w=3, 99..122: w=4, 123..137: w=5, 138..155: w=6, k>=156: w=8
        let mut mask_sb_lo = Box::new([0usize; MASK_DFT_HALF]);
        let mut mask_sb_hi = Box::new([0usize; MASK_DFT_HALF]);
        let mut n_sb = 0usize;
        let mut cur_k = 1usize;
        while cur_k < MASK_DFT_HALF - 1 {
            let w_sb = if cur_k < 64 {
                1
            } else if cur_k < 84 {
                2
            } else if cur_k < 99 {
                3
            } else if cur_k < 123 {
                4
            } else if cur_k < 138 {
                5
            } else if cur_k < 156 {
                6
            } else {
                8
            };
            let end_k = (cur_k + w_sb).min(MASK_DFT_HALF);
            if cur_k >= klo && cur_k <= khi {
                mask_sb_lo[n_sb] = cur_k;
                mask_sb_hi[n_sb] = end_k;
                n_sb += 1;
            }
            cur_k = end_k;
        }
        if n_sb > 2 {
            n_sb -= 2;
        } else if n_sb > 0 {
            n_sb = 1;
        } else {
            mask_sb_lo[0] = klo;
            mask_sb_hi[0] = (khi + 1).min(MASK_DFT_HALF);
            n_sb = 1;
        }

        Self {
            source_channel: spec.source_channel,
            sample_rate_hz: fs,
            has_tweeter_ir,
            tweeter_gain: source_vfs,
            tw_h2,
            mask_sb_lo,
            mask_sb_hi,
            mask_n_sb: n_sb,
            tw_in_ring: Box::new([0.0f32; TW_RING_LEN]),
            tw_pos: 0,
            tw_active_cnt: 0,
            mask_attack_s: spec.mask_attack_s,
            mask_attack_fast_s: spec.mask_attack_fast_s,
            mask_release_s: spec.mask_release_s,
            mask_attack_range_db: spec.mask_attack_range_db.max(1.0),
            mask_e_db: 0.0,
            mask_e_hyst: 0.0,
            mask_e_fast: 0.0,
            mask_e_slow: 0.0,
            mask_e_smooth: 0.0,
            velocity_limits_m_s: spec.velocity_limits_m_s,
            mask_energy_db: spec.mask_energy_db,
        }
    }

    fn update_tweeter_gain(&mut self, vfs: f64) {
        if self.has_tweeter_ir && self.tweeter_gain > 0.0 {
            let ratio = vfs / self.tweeter_gain;
            let scale = ratio * ratio;
            for h2 in self.tw_h2.iter_mut() {
                *h2 *= scale;
            }
        }
        self.tweeter_gain = vfs;
    }

    fn process_source_block(
        &mut self,
        src: &[f32],
        dft640: &DftZrop640,
        hann640: &[f32; MASK_DFT_LEN],
        mask_hann_norm: f64,
        ms: &mut MaskScratch,
    ) {
        const MASK_FLOOR: f64 = -205.14;
        const HYST_DB: f64 = 12.0;
        const P_REF2: f64 = 4e-10;

        let n = src.len();
        let dt_chunk = (n as f64) / self.sample_rate_hz;
        let a_slow = if self.mask_attack_s > 1e-6 {
            (-dt_chunk / self.mask_attack_s).exp()
        } else {
            0.0
        };
        let a_fast = if self.mask_attack_fast_s > 1e-7 {
            (-dt_chunk / self.mask_attack_fast_s).exp()
        } else {
            0.0
        };
        let a_rel = if self.mask_release_s > 1e-6 {
            (-dt_chunk / self.mask_release_s).exp()
        } else {
            0.0
        };
        let rng = self.mask_attack_range_db;

        let mut chunk_nz = false;
        for &raw in src {
            let u = if raw.is_finite() { raw } else { 0.0 };
            if u != 0.0 {
                chunk_nz = true;
                self.tw_active_cnt = MASK_DFT_LEN + CHUNK_MAX;
            }
            self.tw_in_ring[self.tw_pos] = u;
            self.tw_pos = (self.tw_pos + 1) & TW_RING_MASK;
        }
        if !chunk_nz && self.tw_active_cnt > 0 {
            self.tw_active_cnt = self.tw_active_cnt.saturating_sub(n);
        }

        let mut v_inst = MASK_FLOOR;
        if self.tw_active_cnt > 0 {
            let base_in = self.tw_pos.wrapping_sub(MASK_WIN_LEN) & TW_RING_MASK;
            for (k, &w) in hann640.iter().take(MASK_WIN_LEN).enumerate() {
                let idx = (base_in + k) & TW_RING_MASK;
                ms.windowed[k] = self.tw_in_ring[idx] * w;
            }
            ms.windowed[MASK_WIN_LEN..MASK_DFT_LEN].fill(0.0);

            ctoz(&ms.windowed, &mut ms.in_r, &mut ms.in_i);
            dft640.execute(&ms.in_r, &ms.in_i, &mut ms.out_r, &mut ms.out_i);

            // `DftZrop640` outputs 2 * X[k] (so |out[k]|^2 = 4 * |X[k]|^2).
            // Compensate the factor of 4 directly in `scale_pa` (2.0 / 4.0 = 0.5).
            let scale_pa = 0.5 / (mask_hann_norm * P_REF2);
            ms.sp[0] = 1e-24;
            let mut p_full = 0.0f64;
            let mut l1_full = 0.0f64;
            for k in 1..(MASK_DFT_HALF - 1) {
                let re = ms.out_r[k] as f64;
                let im = ms.out_i[k] as f64;
                let pk = ((re * re + im * im) * scale_pa * self.tw_h2[k]).max(1e-24);
                ms.sp[k] = pk;
                p_full += pk;
                l1_full += pk.sqrt();
            }
            ms.sp[MASK_DFT_HALF - 1] = 1e-24;

            if p_full > 1e-22 && self.mask_n_sb > 0 {
                let n_sb = self.mask_n_sb;
                for s in 0..n_sb {
                    let k0 = self.mask_sb_lo[s];
                    let k1 = self.mask_sb_hi[s];
                    let mut acc = 0.0f64;
                    for &p in &ms.sp[k0..k1] {
                        acc += p;
                    }
                    ms.sb_val[s] = acc / ((k1 - k0) as f64);
                }
                // Insertion sort + exact even/odd linear-power median
                for a in 1..n_sb {
                    let key = ms.sb_val[a];
                    let mut j = a;
                    while j > 0 && ms.sb_val[j - 1] > key {
                        ms.sb_val[j] = ms.sb_val[j - 1];
                        j -= 1;
                    }
                    ms.sb_val[j] = key;
                }
                let med_p = if (n_sb & 1) != 0 {
                    ms.sb_val[n_sb / 2]
                } else {
                    0.5 * (ms.sb_val[n_sb / 2 - 1] + ms.sb_val[n_sb / 2])
                };
                let med_db = 10.0 * med_p.max(1e-24).log10();
                let l2_l1 = (p_full.sqrt() / l1_full.max(1e-30)).min(0.2782);
                v_inst = (med_db - 71.5 * l2_l1 + 9.92).max(MASK_FLOOR);
            }
        }

        // 1) Zero-latency asymmetric deadband hysteresis (+3.0 dB up-jump, -12.0 dB down-track)
        let mut vh = self.mask_e_hyst;
        if v_inst > vh + 3.0 {
            vh = v_inst;
        } else if v_inst < vh - HYST_DB {
            vh = v_inst + HYST_DB;
        }
        self.mask_e_hyst = vh;

        // 2) Update fast (symmetric LPF) & slow (asymmetric) references BEFORE output
        let ef = a_fast * self.mask_e_fast + (1.0 - a_fast) * vh;
        let es = if vh > self.mask_e_slow {
            a_slow * self.mask_e_slow + (1.0 - a_slow) * vh
        } else {
            a_rel * self.mask_e_slow + (1.0 - a_rel) * vh
        };
        self.mask_e_fast = ef;
        self.mask_e_slow = es;

        // 3) Adaptive attack alpha lerp driven by (e_fast - e_slow) / MaskAttackRange
        let u_atk = ((ef - es) / rng).clamp(0.0, 1.0);
        let a_eff = a_slow + u_atk * (a_fast - a_slow);
        let eo = if vh > self.mask_e_smooth {
            a_eff * self.mask_e_smooth + (1.0 - a_eff) * vh
        } else {
            a_rel * self.mask_e_smooth + (1.0 - a_rel) * vh
        };
        self.mask_e_smooth = eo;
        self.mask_e_db = eo;
    }

    #[inline]
    fn eval_masked_vlim(&self, e_db: f64) -> f64 {
        let me = &self.mask_energy_db;
        let vl = &self.velocity_limits_m_s;
        if vl[1] < vl[0] || vl[2] < vl[1] {
            return vl[0];
        }
        if e_db <= me[0] {
            vl[0]
        } else if e_db <= me[1] {
            let t = (e_db - me[0]) / (me[1] - me[0]).max(1e-6);
            vl[0] + t * (vl[1] - vl[0])
        } else if e_db <= me[2] {
            let t = (e_db - me[1]) / (me[2] - me[1]).max(1e-6);
            vl[1] + t * (vl[2] - vl[1])
        } else {
            // Linear continuation past ME3 with same (ME2->ME3) slope to 2.0 m/s
            let t = (e_db - me[2]) / (me[3] - me[2]).max(1e-6);
            vl[2] + t * (2.0_f64.max(vl[2]) - vl[2])
        }
    }
}

/// Derive 5-band FIR center frequencies (Hz) from `velocity_band_hz = [f_lo, f_hi]`.
/// For AID37's `[280, 1450]` Hz, maps to DFT bins `[1, 3, 4, 6, 13]` (`df = 150 Hz`) —
/// matching Apple's `[160, 400, 600, 900, 2000]` Hz centers to 0 bin error.
fn derive_band_centers(vel_band_hz: [f64; 2]) -> [f64; N_BANDS] {
    let f_lo = vel_band_hz[0].max(60.0);
    let f_hi = vel_band_hz[1].max(f_lo * 2.0);
    let b0 = 0.55 * f_lo;
    let b1 = 1.45 * f_lo;
    let b3 = 0.62 * f_hi;
    let b2 = (b1 * b3).sqrt();
    let b4 = 1.38 * f_hi;
    [b0, b1, b2, b3, b4]
}

/// Build exact 320-tap unwindowed real IDFT raised-cosine 5-band linear-phase FIR kernels.
/// Guaranteed partition of unity: `sum_b h_band[b][lag + 159] == delta[lag]` (160-sample delay).
pub(crate) fn build_band_kernels(band_centers_hz: [f64; N_BANDS], fs: f64) -> [[f32; FB_TAPS]; N_BANDS] {
    let df = fs / (FB_LEN as f64);
    let mut ks = [0usize; N_BANDS];
    for b in 0..N_BANDS {
        let kb = (band_centers_hz[b] / df).round() as isize;
        ks[b] = kb.clamp(1, (FB_HALF - 1) as isize) as usize;
    }
    for b in 1..N_BANDS {
        if ks[b] <= ks[b - 1] {
            ks[b] = (ks[b - 1] + 1).min(FB_HALF - 1);
        }
    }

    let mut w = [[0.0f64; N_BANDS]; FB_HALF + 1];
    for (k, wk) in w.iter_mut().enumerate() {
        if k <= ks[0] {
            wk[0] = 1.0;
        } else if k >= ks[N_BANDS - 1] {
            wk[N_BANDS - 1] = 1.0;
        } else {
            for b in 0..(N_BANDS - 1) {
                if k >= ks[b] && k <= ks[b + 1] {
                    let t = ((k - ks[b]) as f64) / ((ks[b + 1] - ks[b]) as f64);
                    wk[b] = 0.5 * (1.0 + (PI * t).cos());
                    wk[b + 1] = 0.5 * (1.0 - (PI * t).cos());
                    break;
                }
            }
        }
    }

    let mut h_band = [[0.0f32; FB_TAPS]; N_BANDS];
    for (b, hb) in h_band.iter_mut().enumerate() {
        for lag in -159_i32..=160_i32 {
            let nyq_sign = if (lag & 1) != 0 { -1.0 } else { 1.0 };
            let mut s = w[0][b] + w[FB_HALF][b] * nyq_sign;
            for (k, wk) in w.iter().enumerate().take(FB_HALF).skip(1) {
                s += 2.0 * wk[b] * (2.0 * PI * (k as f64) * (lag as f64) / (FB_LEN as f64)).cos();
            }
            hb[(lag + 159) as usize] = (s / (FB_LEN as f64)) as f32;
        }
    }
    h_band
}

/// Exact water-filling 5-band gain solver:
/// finds unique water level `C >= 0` so `sum_b g_b * c_in[b] == target_l` where
/// `g_b = 1.0` if `fixed[b]` or `c_in[b] <= 0.0`, else `clamp(C / c_in[b], g_min_b[b], 1.0)`.
fn waterfill_solve(
    c_in: &[f64; N_BANDS],
    fixed: &[bool; N_BANDS],
    target_l: f64,
    g_min_b: &[f64; N_BANDS],
) -> [f64; N_BANDS] {
    let mut g_out = [1.0f64; N_BANDS];
    let mut sum_all = 0.0f64;
    for &c in c_in {
        sum_all += c;
    }
    if sum_all <= target_l {
        return g_out;
    }

    let mut rem_l = target_l;
    let mut sum_min = 0.0f64;
    let mut max_c = 0.0f64;
    let mut active = [false; N_BANDS];
    for b in 0..N_BANDS {
        if fixed[b] || c_in[b] <= 0.0 || g_min_b[b] >= 1.0 - 1e-9 {
            rem_l -= c_in[b];
        } else {
            active[b] = true;
            sum_min += g_min_b[b] * c_in[b];
            if c_in[b] > max_c {
                max_c = c_in[b];
            }
        }
    }

    if rem_l <= sum_min {
        for b in 0..N_BANDS {
            if active[b] {
                g_out[b] = g_min_b[b];
            }
        }
        return g_out;
    }

    let mut lo = 0.0f64;
    let mut hi = max_c;
    for _ in 0..54 {
        let mid = 0.5 * (lo + hi);
        let mut val = 0.0f64;
        for b in 0..N_BANDS {
            if !active[b] {
                continue;
            }
            let lo_b = g_min_b[b] * c_in[b];
            val += mid.clamp(lo_b, c_in[b]);
        }
        if val < rem_l {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let water = 0.5 * (lo + hi);
    for b in 0..N_BANDS {
        if !active[b] {
            continue;
        }
        g_out[b] = (water / c_in[b]).clamp(g_min_b[b], 1.0);
    }
    g_out
}

#[inline]
fn fir_ring_dot(ring: &[f32; RING_LEN], newest_idx: usize, h: &[f32; FB_TAPS]) -> f32 {
    let idx = newest_idx.wrapping_sub(FB_TAPS - 1) & RING_MASK;
    if idx + FB_TAPS <= RING_LEN {
        dotpr(&ring[idx..idx + FB_TAPS], h)
    } else {
        let part1 = RING_LEN - idx;
        let a1 = dotpr(&ring[idx..RING_LEN], &h[..part1]);
        let a2 = dotpr(&ring[..FB_TAPS - part1], &h[part1..FB_TAPS]);
        a1 + a2
    }
}

#[derive(Debug)]
struct LsmMechChannel {
    fast_link_group: Option<u8>,
    sample_rate_hz: f64,
    volts_full_scale: f64,
    rdc_cold_ohms: f64,
    rdc_ohms: f64,
    bl_tm: f64,
    mms_kg: f64,
    rms_kg_per_s: f64,
    kms_n_per_m: f64,
    eff_amp_limit: f64,
    eff_disp_limit: f64,
    vel_limit_base: f64,
    g_vel_min: f64,
    control_sample_peak: bool,
    control_displacement: bool,
    control_velocity: bool,
    vel_ignore_low: bool,
    vel_ignore_high: bool,

    // 5-band 320-tap FIR kernels
    h_band: [[f32; FB_TAPS]; N_BANDS],

    // Ring buffers (boxed once at init to keep struct compact; zero RT allocs)
    u_ring: Box<[f32; RING_LEN]>,
    v_ring: Box<[f32; RING_LEN]>,
    x_ring: Box<[f32; RING_LEN]>,
    ring_pos: usize,

    // Exact 352-sample bypass delay line (also serves C11 thermal emit prediction!)
    bypass_buf: Box<[f32; LSM_TOTAL_DELAY]>,
    bypass_pos: usize,

    // 192-sample post-filterbank delay line per band
    band_delay: Box<[[f32; DELAY_RING]; N_BANDS]>,
    band_delay_pos: usize,

    // Bilinear Thiele-Small velocity & displacement predictors (pre-limiter)
    hv_bq: Bq64,
    hx_bq: Bq64,
    // Post-limiter actual-output state for exact ZIR + ZSR lookahead decomposition
    hv_out_bq: Bq64,
    hx_out_bq: Bq64,

    // Optional cross-channel psychoacoustic masking detector
    masker: Option<MaskingDetector>,

    // Previous chunk's velocity limit, peak velocity, and 192-sample delayed v_lim profile
    v_lim_prev: f64,
    v_peak_prev: f64,
    v_lim_delay: [f64; POST_DELAY],

    // Per-band smoothed gain state
    g_cur: [f64; N_BANDS],
    g_ramp_start: [f64; N_BANDS],
    g_ramp_target: [f64; N_BANDS],
    ramp_pos: [isize; N_BANDS],
    active_mech: bool,

    // Per-chunk scratch (pre-allocated)
    u_band: Box<[[f32; CHUNK_MAX]; N_BANDS]>,
    bypass_out: Box<[f32; CHUNK_MAX]>,
    pending_need_analysis: bool,
    pending_pre_active: bool,
    pending_any_cut: bool,
    pending_g_tgt: [f64; N_BANDS],
    pending_telem: LsmChannelTelemetry,
}

impl LsmMechChannel {
    fn new(spec: &DriverSafetySpec, all_drivers: &[DriverSafetySpec], sample_rate_hz: u32) -> Self {
        let fs = sample_rate_hz as f64;
        // Preserve conservative cold R_dc (H6 invariant, identical to ExcursionModel::new)
        let (r_cal, _, calibrated) = spec.effective_calibration();
        let r_dc = if calibrated {
            r_cal.min(spec.mechanical.rdc_ohms)
        } else {
            spec.mechanical.rdc_ohms.min(spec.amp.r_min_ohms)
        };

        let eff_amp = (spec.mechanical.amplitude_limit - spec.mechanical.pilot_headroom.max(0.0))
            .max(0.01);
        let g_vel_min = 10.0_f64.powf(-spec.mechanical.max_velocity_attenuation_db.abs() / 20.0);
        let band_centers = spec
            .mechanical
            .band_centers_hz
            .unwrap_or_else(|| derive_band_centers(spec.mechanical.velocity_band_hz));
        let h_band = build_band_kernels(band_centers, fs);

        let masker = spec.mechanical.velocity_masking.as_ref().map(|m| {
            let src_idx = m.source_channel.min(all_drivers.len().saturating_sub(1));
            let src_vfs = all_drivers
                .get(src_idx)
                .map(|d| d.amp.volts_full_scale)
                .unwrap_or(spec.amp.volts_full_scale);
            MaskingDetector::new(m, src_vfs, fs)
        });

        let init_v_lim = masker
            .as_ref()
            .map(|m| m.velocity_limits_m_s[0])
            .unwrap_or(spec.mechanical.velocity_limit_m_s);

        let mut ch = Self {
            fast_link_group: spec.link_group,
            sample_rate_hz: fs,
            volts_full_scale: spec.amp.volts_full_scale,
            rdc_cold_ohms: r_dc,
            rdc_ohms: r_dc,
            bl_tm: spec.mechanical.bl_tm,
            mms_kg: spec.mechanical.mms_kg,
            rms_kg_per_s: spec.mechanical.rms_kg_per_s,
            kms_n_per_m: spec.mechanical.kms_n_per_m,
            eff_amp_limit: eff_amp,
            eff_disp_limit: spec.mechanical.x_max_m,
            vel_limit_base: spec.mechanical.velocity_limit_m_s,
            g_vel_min,
            control_sample_peak: spec.mechanical.control_sample_peak,
            control_displacement: spec.mechanical.control_displacement,
            control_velocity: spec.mechanical.control_velocity
                && spec.mechanical.velocity_limit_m_s > 0.0,
            vel_ignore_low: spec.mechanical.velocity_ignore_low_band,
            vel_ignore_high: spec.mechanical.velocity_ignore_high_band,
            h_band,
            u_ring: Box::new([0.0f32; RING_LEN]),
            v_ring: Box::new([0.0f32; RING_LEN]),
            x_ring: Box::new([0.0f32; RING_LEN]),
            ring_pos: 0,
            bypass_buf: Box::new([0.0f32; LSM_TOTAL_DELAY]),
            bypass_pos: 0,
            band_delay: Box::new([[0.0f32; DELAY_RING]; N_BANDS]),
            band_delay_pos: 0,
            hv_bq: Bq64::zero(),
            hx_bq: Bq64::zero(),
            hv_out_bq: Bq64::zero(),
            hx_out_bq: Bq64::zero(),
            masker,
            v_lim_prev: init_v_lim,
            v_peak_prev: 0.0,
            v_lim_delay: [init_v_lim; POST_DELAY],
            g_cur: [1.0; N_BANDS],
            g_ramp_start: [1.0; N_BANDS],
            g_ramp_target: [1.0; N_BANDS],
            ramp_pos: [-1; N_BANDS],
            active_mech: false,
            u_band: Box::new([[0.0f32; CHUNK_MAX]; N_BANDS]),
            bypass_out: Box::new([0.0f32; CHUNK_MAX]),
            pending_need_analysis: false,
            pending_pre_active: false,
            pending_any_cut: false,
            pending_g_tgt: [1.0; N_BANDS],
            pending_telem: LsmChannelTelemetry {
                fast_gain: 1.0,
                vel_gain: 1.0,
                disp_gain: 1.0,
                peak_excursion_ratio: 0.0,
                peak_velocity_ratio: 0.0,
            },
        };
        ch.recompute_ts_biquads(r_dc);
        ch
    }

    fn recompute_ts_biquads(&mut self, r_dc: f64) {
        let g0 = self.bl_tm / (r_dc * self.mms_kg);
        let d1 = (self.rms_kg_per_s + (self.bl_tm * self.bl_tm) / r_dc) / self.mms_kg;
        let w0_sq = self.kms_n_per_m / self.mms_kg;

        let k = 2.0 * self.sample_rate_hz;
        let k2 = k * k;
        let a0 = k2 + d1 * k + w0_sq;
        let a1 = (2.0 * (w0_sq - k2)) / a0;
        let a2 = (k2 - d1 * k + w0_sq) / a0;

        self.rdc_ohms = r_dc;

        let bv0 = (g0 * k) / a0;
        self.hv_bq.b0 = bv0;
        self.hv_bq.b1 = 0.0;
        self.hv_bq.b2 = -bv0;
        self.hv_bq.a1 = a1;
        self.hv_bq.a2 = a2;
        self.hv_out_bq.b0 = bv0;
        self.hv_out_bq.b1 = 0.0;
        self.hv_out_bq.b2 = -bv0;
        self.hv_out_bq.a1 = a1;
        self.hv_out_bq.a2 = a2;

        let bx0 = g0 / a0;
        self.hx_bq.b0 = bx0;
        self.hx_bq.b1 = 2.0 * bx0;
        self.hx_bq.b2 = bx0;
        self.hx_bq.a1 = a1;
        self.hx_bq.a2 = a2;
        self.hx_out_bq.b0 = bx0;
        self.hx_out_bq.b1 = 2.0 * bx0;
        self.hx_out_bq.b2 = bx0;
        self.hx_out_bq.a1 = a1;
        self.hx_out_bq.a2 = a2;
    }

    fn update_closed_loop_rdc(&mut self, r_live_ohms: f64) {
        if !r_live_ohms.is_finite() {
            return;
        }
        let clamped = r_live_ohms.clamp(self.rdc_cold_ohms, self.rdc_cold_ohms * 2.5);
        if (clamped - self.rdc_ohms).abs() > 0.02 {
            self.recompute_ts_biquads(clamped);
        }
    }

    fn reset_cold_rdc(&mut self) {
        if (self.rdc_ohms - self.rdc_cold_ohms).abs() > 1e-6 {
            self.recompute_ts_biquads(self.rdc_cold_ohms);
        }
    }
}

#[derive(Debug)]
struct LsmScratch {
    u_win: [[f32; UWIN_MAX]; N_BANDS],
    v_win: [[f32; UWIN_MAX]; N_BANDS],
    x_win: [[f32; UWIN_MAX]; N_BANDS],
    v_zir: [f64; UWIN_MAX],
    x_zir: [f64; UWIN_MAX],
    v_lim_win: [f64; UWIN_MAX],
    mask: MaskScratch,
}

/// Multi-channel `lsm2` 5-band mechanical limiting & psychoacoustic masking engine.
#[derive(Debug)]
pub struct LsmMechEngine {
    channels: Vec<LsmMechChannel>,
    ramp_lut: [f64; ATTACK_LEN],
    alpha_rel_fast: f64,
    alpha_rel_low: f64,
    dft640: DftZrop640,
    hann640: [f32; MASK_DFT_LEN],
    mask_hann_norm: f64,
    scratch: Box<LsmScratch>,
}

impl LsmMechEngine {
    pub fn new(config: &SafetyConfig, sample_rate_hz: u32) -> Self {
        let fs = sample_rate_hz as f64;
        let mut ramp_lut = [0.0f64; ATTACK_LEN];
        for (k, slot) in ramp_lut.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (PI * ((k + 1) as f64) / (ATTACK_LEN as f64)).cos());
        }

        let ln100 = 100.0_f64.ln();
        let fast_rel_ms = config.fast_release_ms.max(0.1);
        let low_rel_ms = config.fast_release_ms.clamp(0.1, 100.0);
        let alpha_rel_fast = (1.0 - ln100 / (fast_rel_ms * 1e-3 * fs)).max(0.0);
        let alpha_rel_low = (1.0 - ln100 / (low_rel_ms * 1e-3 * fs)).max(0.0);

        let dft640 = DftZrop640::new_forward();
        let mut hann640 = [0.0f32; MASK_DFT_LEN];
        let mut mask_hann_norm = 0.0f64;
        for (i, slot) in hann640.iter_mut().take(MASK_WIN_LEN).enumerate() {
            let w = (0.5 * (1.0 - (2.0 * PI * (i as f64) / (MASK_WIN_LEN as f64)).cos())) as f32;
            *slot = w;
            mask_hann_norm += (w as f64) * (w as f64);
        }

        let channels = config
            .drivers
            .iter()
            .map(|d| LsmMechChannel::new(d, &config.drivers, sample_rate_hz))
            .collect();

        Self {
            channels,
            ramp_lut,
            alpha_rel_fast,
            alpha_rel_low,
            dft640,
            hann640,
            mask_hann_norm,
            scratch: Box::new(LsmScratch {
                u_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                v_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                x_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                v_zir: [0.0f64; UWIN_MAX],
                x_zir: [0.0f64; UWIN_MAX],
                v_lim_win: [0.0f64; UWIN_MAX],
                mask: MaskScratch::new(),
            }),
        }
    }

    /// Fill `dst` with the exact `incoming.len()` samples that will exit the 352-sample
    /// delay line during this sub-block (for C11 thermal power prediction).
    pub fn populate_emit_scratch(&self, ch_idx: usize, incoming: &[f32], dst: &mut Vec<f32>) {
        let cs = &self.channels[ch_idx];
        let n = incoming.len();
        dst.clear();
        for i in 0..n {
            let s = if i < LSM_TOTAL_DELAY {
                cs.bypass_buf[(cs.bypass_pos + i) % LSM_TOTAL_DELAY]
            } else {
                let raw = incoming[i - LSM_TOTAL_DELAY];
                if raw.is_finite() { raw } else { 0.0 }
            };
            dst.push(s);
        }
    }

    pub fn update_closed_loop_rdc(&mut self, ch_idx: usize, r_live_ohms: f64) {
        if let Some(ch) = self.channels.get_mut(ch_idx) {
            ch.update_closed_loop_rdc(r_live_ohms);
        }
    }

    pub fn reset_cold_rdc(&mut self, ch_idx: usize) {
        if let Some(ch) = self.channels.get_mut(ch_idx) {
            ch.reset_cold_rdc();
        }
    }

    pub fn set_volts_full_scale(&mut self, ch_idx: usize, vfs: f64) {
        if !vfs.is_finite() || vfs <= 0.0 {
            return;
        }
        if let Some(ch) = self.channels.get_mut(ch_idx) {
            ch.volts_full_scale = vfs;
        }
        for ch in &mut self.channels {
            if let Some(masker) = &mut ch.masker
                && masker.source_channel == ch_idx
            {
                masker.update_tweeter_gain(vfs);
            }
        }
    }

    /// Process one sub-block (`n <= 256`) in-place on `audio[ch][offset..offset + n]`.
    ///
    /// - `g_slow[c][i]` is the per-sample conservative slow gain (`thermal_gain * power_rail_gain`).
    /// - `g_slow_pred_max[c]` is the conservative upper bound on `g_slow` for mechanical lookahead.
    /// - Writes per-channel mechanical telemetry into `telem_out[..n_ch]`.
    pub fn process_subblock(
        &mut self,
        audio: &mut [&mut [f32]],
        offset: usize,
        n: usize,
        g_slow: &[[f64; CHUNK_MAX]],
        g_slow_pred_max: &[f64],
        telem_out: &mut [LsmChannelTelemetry],
    ) {
        debug_assert!(n <= CHUNK_MAX);
        let n_ch = self.channels.len();

        // Step A: Advance bypass delay, ring buffers, TS predictors, and cross-channel masking
        //         detectors BEFORE overwriting any channel's audio buffer.
        for c in 0..n_ch {
            let cs = &mut self.channels[c];
            let vfs = cs.volts_full_scale;
            let in_slice = &audio[c][offset..offset + n];

            for (i, &raw) in in_slice.iter().enumerate() {
                let u = if raw.is_finite() { raw } else { 0.0 };

                // Exact 352-sample bypass delay line
                cs.bypass_out[i] = cs.bypass_buf[cs.bypass_pos];
                cs.bypass_buf[cs.bypass_pos] = u;
                cs.bypass_pos += 1;
                if cs.bypass_pos == LSM_TOTAL_DELAY {
                    cs.bypass_pos = 0;
                }

                // Write u into analysis ring
                cs.u_ring[cs.ring_pos] = u;

                // Thiele-Small velocity & displacement predictors
                let v_volt = (u as f64) * vfs;
                let vel = cs.hv_bq.step(v_volt);
                cs.v_ring[cs.ring_pos] = vel as f32;

                if cs.control_displacement {
                    let disp = cs.hx_bq.step(v_volt);
                    cs.x_ring[cs.ring_pos] = disp as f32;
                }

                cs.ring_pos = (cs.ring_pos + 1) & RING_MASK;
            }

            if let Some(masker) = &mut cs.masker {
                let src_idx = masker.source_channel.min(n_ch - 1);
                let src_slice = &audio[src_idx][offset..offset + n];
                masker.process_source_block(
                    src_slice,
                    &self.dft640,
                    &self.hann640,
                    self.mask_hann_norm,
                    &mut self.scratch.mask,
                );
            }
        }

        // Multi-tweeter max(E_mask) combination across all active tweeter maskers
        // (exact match to Apple's cross-channel max over bandwidth==2 channels, while also
        // working cleanly for 2ch woofer+tweeter setups with a single masker).
        let mut max_mask_e_db = -200.0_f64;
        for cs in &self.channels {
            if let Some(masker) = &cs.masker
                && masker.mask_e_db > max_mask_e_db
            {
                max_mask_e_db = masker.mask_e_db;
            }
        }

        // Step B1: Per-channel mechanical peak pre-check, 5-band FIR analysis, exact ZIR + ZSR
        //          lookahead decomposition, and sequential Vel -> Disp -> Peak water-filling.
        let mut any_fast_linked = false;
        let alpha_rel_fast = self.alpha_rel_fast;
        let alpha_rel_low = self.alpha_rel_low;
        let scratch = &mut *self.scratch;

        for (c, cs) in self.channels.iter_mut().enumerate() {
            if cs.fast_link_group.is_some() {
                any_fast_linked = true;
            }
            let g_slow_p = g_slow_pred_max[c].clamp(0.0, 1.0);
            let eff_amp = cs.eff_amp_limit;
            let eff_disp = cs.eff_disp_limit;
            let g_vel_min = cs.g_vel_min;

            let v_lim_raw = if cs.control_velocity {
                match &cs.masker {
                    Some(masker) => masker.eval_masked_vlim(max_mask_e_db),
                    None => cs.vel_limit_base,
                }
            } else {
                1e9
            };

            // Per-sample velocity limit profile across u_win[0 .. POST_DELAY + n]:
            // On falling v_lim (v_lim_raw < v_lim_prev), ramp linearly from
            // v_start = max(v_lim_raw, 0.25 * (v_lim_prev - v1), v1) (where v1 = min(v_peak_prev, v_lim_prev))
            // down to v_lim_raw over [POST_DELAY .. POST_DELAY + n).
            let n_uwin = POST_DELAY + n;
            scratch.v_lim_win[..POST_DELAY].copy_from_slice(&cs.v_lim_delay);
            if cs.control_velocity && v_lim_raw < cs.v_lim_prev {
                let v1 = cs.v_peak_prev.min(cs.v_lim_prev);
                let v_start = v_lim_raw.max(0.25 * (cs.v_lim_prev - v1)).max(v1);
                let inv_n = 1.0 / (n.max(1) as f64);
                for i in 0..n {
                    let frac = (i as f64) * inv_n;
                    scratch.v_lim_win[POST_DELAY + i] = v_start + frac * (v_lim_raw - v_start);
                }
            } else {
                scratch.v_lim_win[POST_DELAY..n_uwin].fill(v_lim_raw);
            }
            let mut v_lim_min = v_lim_raw;
            for &vl in &scratch.v_lim_win[..n_uwin] {
                if vl < v_lim_min {
                    v_lim_min = vl;
                }
            }

            // Quick peak pre-check over latency-aligned analysis window [0 .. POST_DELAY + n)
            let mut max_u_win = 0.0f64;
            let mut max_v_full = 0.0f64;
            let mut max_v_win = 0.0f64;
            let mut max_x_win = 0.0f64;
            let start_ring = cs.ring_pos.wrapping_sub(n) & RING_MASK;
            for offset_i in 0..n_uwin {
                let center_idx = start_ring
                    .wrapping_add(offset_i)
                    .wrapping_sub(POST_DELAY + FB_HALF)
                    & RING_MASK;
                let au = (cs.u_ring[center_idx] as f64).abs();
                if au > max_u_win {
                    max_u_win = au;
                }
                let av = (cs.v_ring[center_idx] as f64).abs();
                if av > max_v_full {
                    max_v_full = av;
                }
                if offset_i >= POST_DELAY - 32 {
                    if av > max_v_win {
                        max_v_win = av;
                    }
                    if cs.control_displacement {
                        let ax = (cs.x_ring[center_idx] as f64).abs();
                        if ax > max_x_win {
                            max_x_win = ax;
                        }
                    }
                }
            }

            let peak_x_ratio = if eff_disp > 0.0 {
                (max_x_win * g_slow_p) / eff_disp
            } else {
                0.0
            };
            let peak_v_ratio = if cs.control_velocity && v_lim_min.is_finite() && v_lim_min > 0.0 {
                (max_v_win * g_slow_p) / v_lim_min
            } else {
                0.0
            };
            cs.pending_telem.peak_excursion_ratio = peak_x_ratio;
            cs.pending_telem.peak_velocity_ratio = peak_v_ratio;

            // Mechanical triggers see post-slow-gain drive (Apple min() precedence: if g_slow
            // already keeps peaks below limit, mechanical limiter does not wake up unnecessarily).
            let trig_pk = cs.control_sample_peak && (max_u_win * g_slow_p > eff_amp);
            let trig_vel =
                cs.control_velocity && (max_v_win * g_slow_p > 0.95 * v_lim_min || cs.active_mech);
            let trig_dsp =
                cs.control_displacement && (max_x_win * g_slow_p > 0.95 * eff_disp || cs.active_mech);

            let pre_active = cs.active_mech;
            let need_analysis = pre_active || trig_pk || trig_vel || trig_dsp;

            let mut g_tgt = [1.0f64; N_BANDS];
            let mut any_cut = false;

            if need_analysis {
                // Seamless 192-sample backfill when waking from 0-ULP idle bypass
                if !pre_active {
                    for k in (1..=POST_DELAY).rev() {
                        let newest_hist = start_ring.wrapping_sub(k) & RING_MASK;
                        let dst = cs.band_delay_pos.wrapping_sub(k) & DELAY_MASK;
                        for b in 0..N_BANDS {
                            cs.band_delay[b][dst] =
                                fir_ring_dot(&cs.u_ring, newest_hist, &cs.h_band[b]);
                        }
                    }
                }

                for b in 0..N_BANDS {
                    for k in 0..POST_DELAY {
                        let hidx = cs.band_delay_pos.wrapping_sub(POST_DELAY - k) & DELAY_MASK;
                        scratch.u_win[b][k] = cs.band_delay[b][hidx];
                    }
                }
                for i in 0..n {
                    let newest = start_ring.wrapping_add(i) & RING_MASK;
                    for b in 0..N_BANDS {
                        let ub = fir_ring_dot(&cs.u_ring, newest, &cs.h_band[b]);
                        cs.u_band[b][i] = ub;
                        scratch.u_win[b][POST_DELAY + i] = ub;
                    }
                }

                let v_start = if n_uwin > 48 { 48 } else { 0 };
                let fixed_none = [false; N_BANDS];
                let gmin_zero = [0.0f64; N_BANDS];

                // Exact ZIR + ZSR velocity decomposition over u_win[0..n_uwin]
                if trig_vel {
                    let vfs_c = cs.volts_full_scale;
                    let vb0 = cs.hv_bq.b0;
                    let vb2 = cs.hv_bq.b2;
                    let va1 = cs.hv_bq.a1;
                    let va2 = cs.hv_bq.a2;

                    // ZIR from post-limiter output state at start of chunk:
                    // active on transition window [48..159], zero for i >= 160.
                    let mut z1 = cs.hv_out_bq.z1;
                    let mut z2 = cs.hv_out_bq.z2;
                    for i in 0..n_uwin {
                        let y = z1;
                        z1 = -va1 * y + z2;
                        z2 = -va2 * y;
                        scratch.v_zir[i] = if i < 160 { y } else { 0.0 };
                    }
                    // ZSR per band from zero initial state on u_win[b][0..n_uwin]
                    for b in 0..N_BANDS {
                        let mut bz1 = 0.0f64;
                        let mut bz2 = 0.0f64;
                        for i in 0..n_uwin {
                            let vv = (scratch.u_win[b][i] as f64) * vfs_c;
                            let y = vb0 * vv + bz1;
                            bz1 = -va1 * y + bz2;
                            bz2 = vb2 * vv - va2 * y;
                            scratch.v_win[b][i] = y as f32;
                        }
                    }
                }

                // Exact ZIR + ZSR displacement decomposition over u_win[0..n_uwin]
                if trig_dsp {
                    let vfs_c = cs.volts_full_scale;
                    let xb0 = cs.hx_bq.b0;
                    let xb1 = cs.hx_bq.b1;
                    let xb2 = cs.hx_bq.b2;
                    let xa1 = cs.hx_bq.a1;
                    let xa2 = cs.hx_bq.a2;

                    let mut z1 = cs.hx_out_bq.z1;
                    let mut z2 = cs.hx_out_bq.z2;
                    for i in 0..n_uwin {
                        let y = z1;
                        z1 = -xa1 * y + z2;
                        z2 = -xa2 * y;
                        scratch.x_zir[i] = y;
                    }
                    for b in 0..N_BANDS {
                        let mut bz1 = 0.0f64;
                        let mut bz2 = 0.0f64;
                        for i in 0..n_uwin {
                            let vv = (scratch.u_win[b][i] as f64) * vfs_c;
                            let y = xb0 * vv + bz1;
                            bz1 = xb1 * vv - xa1 * y + bz2;
                            bz2 = xb2 * vv - xa2 * y;
                            scratch.x_win[b][i] = y as f32;
                        }
                    }
                }

                // 1) Iterative worst-peak water-filling for Velocity (Pass-1 + Pass-2 coupling)
                if trig_vel {
                    let mut gv_acc = g_tgt;
                    for iter in 0..64 {
                        let mut worst_val = 0.0f64;
                        let mut worst_i = v_start;
                        for i in v_start..n_uwin {
                            let mut s = scratch.v_zir[i];
                            for (gb, vb) in gv_acc.iter().zip(scratch.v_win.iter()) {
                                s += gb * (vb[i] as f64);
                            }
                            let av = s.abs();
                            if av > worst_val {
                                worst_val = av;
                                worst_i = i;
                            }
                        }
                        let vl_i = scratch.v_lim_win[worst_i];
                        let worst_ratio = worst_val / vl_i;
                        if worst_ratio <= if iter == 0 { 0.95 } else { 0.999_999 } {
                            break;
                        }
                        let mut s = scratch.v_zir[worst_i];
                        for (gb, vb) in gv_acc.iter().zip(scratch.v_win.iter()) {
                            s += gb * (vb[worst_i] as f64);
                        }
                        let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
                        let mut cb = [0.0f64; N_BANDS];
                        for ((cb_slot, &gb), vb) in
                            cb.iter_mut().zip(gv_acc.iter()).zip(scratch.v_win.iter())
                        {
                            *cb_slot = sgn * gb * (vb[worst_i] as f64);
                        }
                        let l_soft = if iter == 0 && worst_ratio > 0.95 {
                            vl_i * (1.0 - 0.05 * (-20.0 * (worst_ratio - 0.95)).exp())
                        } else {
                            vl_i
                        };
                        let l_bands = (l_soft - sgn * scratch.v_zir[worst_i]).max(0.0);
                        let gd = waterfill_solve(&cb, &fixed_none, l_bands, &gmin_zero);
                        let mut changed = false;
                        for (gb, &d) in gv_acc.iter_mut().zip(gd.iter()) {
                            let ng = *gb * d;
                            if ng < *gb - 1e-8 {
                                changed = true;
                            }
                            *gb = ng;
                        }
                        if !changed {
                            break;
                        }
                    }

                    // Pass-2 upper-bounded releasing-band coupling (g_cur < -3 dB of Pass-1 gv_acc)
                    let mut is_rel = [false; N_BANDS];
                    let mut g_rel_cap = [1.0f64; N_BANDS];
                    let mut gv_p2 = [1.0f64; N_BANDS];
                    let mut n_fix = 0usize;
                    for b in 0..N_BANDS {
                        if cs.g_cur[b] < PASS2_REL_THRESH * gv_acc[b] {
                            let al = if b == 0 { alpha_rel_low } else { alpha_rel_fast };
                            let al_n = al.powi(n as i32);
                            let g_rel_end = gv_acc[b] - al_n * (gv_acc[b] - cs.g_cur[b]);
                            is_rel[b] = true;
                            g_rel_cap[b] = g_rel_end;
                            gv_p2[b] = g_rel_end;
                            n_fix += 1;
                        } else {
                            g_rel_cap[b] = g_tgt[b];
                            gv_p2[b] = g_tgt[b];
                        }
                    }
                    if n_fix > 0 {
                        for iter in 0..64 {
                            let mut worst_val = 0.0f64;
                            let mut worst_i = v_start;
                            for i in v_start..n_uwin {
                                let mut s = scratch.v_zir[i];
                                for (gb, vb) in gv_p2.iter().zip(scratch.v_win.iter()) {
                                    s += gb * (vb[i] as f64);
                                }
                                let av = s.abs();
                                if av > worst_val {
                                    worst_val = av;
                                    worst_i = i;
                                }
                            }
                            let vl_i = scratch.v_lim_win[worst_i];
                            let worst_ratio = worst_val / vl_i;
                            if worst_ratio <= if iter == 0 { 0.95 } else { 0.999_999 } {
                                break;
                            }
                            let mut s = scratch.v_zir[worst_i];
                            for (gb, vb) in gv_p2.iter().zip(scratch.v_win.iter()) {
                                s += gb * (vb[worst_i] as f64);
                            }
                            let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
                            let mut cb = [0.0f64; N_BANDS];
                            for ((cb_slot, &gb), vb) in
                                cb.iter_mut().zip(gv_p2.iter()).zip(scratch.v_win.iter())
                            {
                                *cb_slot = sgn * gb * (vb[worst_i] as f64);
                            }
                            let l_soft = if iter == 0 && worst_ratio > 0.95 {
                                vl_i * (1.0 - 0.05 * (-20.0 * (worst_ratio - 0.95)).exp())
                            } else {
                                vl_i
                            };
                            let l_bands = (l_soft - sgn * scratch.v_zir[worst_i]).max(0.0);
                            let gd = waterfill_solve(&cb, &fixed_none, l_bands, &gmin_zero);
                            let mut changed = false;
                            for (gb, &d) in gv_p2.iter_mut().zip(gd.iter()) {
                                let ng = *gb * d;
                                if ng < *gb - 1e-8 {
                                    changed = true;
                                }
                                *gb = ng;
                            }
                            if !changed {
                                break;
                            }
                        }
                        for b in 0..N_BANDS {
                            if !is_rel[b] || gv_p2[b] < g_rel_cap[b] - 1e-8 {
                                gv_acc[b] = gv_p2[b];
                            }
                        }
                    }

                    // Post-solve VelocityIgnoreLowBand / IgnoreHighBand and MaxVelocityAttenuation floor
                    for (b, gb) in gv_acc.iter_mut().enumerate() {
                        if (b == 0 && cs.vel_ignore_low) || (b == N_BANDS - 1 && cs.vel_ignore_high)
                        {
                            *gb = 1.0;
                        } else if *gb < g_vel_min {
                            *gb = g_vel_min;
                        }
                    }
                    for b in 0..N_BANDS {
                        if gv_acc[b] < g_tgt[b] {
                            g_tgt[b] = gv_acc[b];
                            any_cut = true;
                        }
                    }
                }

                // 2) Iterative worst-peak water-filling for Displacement (cascaded on g_tgt)
                if trig_dsp {
                    let mut gx_acc = g_tgt;
                    for iter in 0..64 {
                        let mut worst_val = 0.0f64;
                        let mut worst_i = v_start;
                        for i in v_start..n_uwin {
                            let mut s = scratch.x_zir[i];
                            for (gb, xb) in gx_acc.iter().zip(scratch.x_win.iter()) {
                                s += gb * (xb[i] as f64);
                            }
                            let ax = s.abs();
                            if ax > worst_val {
                                worst_val = ax;
                                worst_i = i;
                            }
                        }
                        let thresh = if iter == 0 { 0.95 } else { 0.999_999 } * eff_disp;
                        if worst_val <= thresh {
                            break;
                        }
                        let mut s = scratch.x_zir[worst_i];
                        for (gb, xb) in gx_acc.iter().zip(scratch.x_win.iter()) {
                            s += gb * (xb[worst_i] as f64);
                        }
                        let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
                        let mut cb = [0.0f64; N_BANDS];
                        for ((cb_slot, &gb), xb) in
                            cb.iter_mut().zip(gx_acc.iter()).zip(scratch.x_win.iter())
                        {
                            *cb_slot = sgn * gb * (xb[worst_i] as f64);
                        }
                        let x_norm = worst_val / eff_disp;
                        let l_soft = if iter == 0 && x_norm > 0.95 {
                            eff_disp * (1.0 - 0.05 * (-20.0 * (x_norm - 0.95)).exp())
                        } else {
                            eff_disp
                        };
                        let l_bands = (l_soft - sgn * scratch.x_zir[worst_i]).max(0.0);
                        let gd = waterfill_solve(&cb, &fixed_none, l_bands, &gmin_zero);
                        let mut changed = false;
                        for (gb, &d) in gx_acc.iter_mut().zip(gd.iter()) {
                            let ng = *gb * d;
                            if ng < *gb - 1e-8 {
                                changed = true;
                            }
                            *gb = ng;
                        }
                        any_cut = true;
                        if !changed {
                            break;
                        }
                    }
                    for b in 0..N_BANDS {
                        if gx_acc[b] < g_tgt[b] {
                            g_tgt[b] = gx_acc[b];
                        }
                    }
                }

                // 3) Iterative worst-peak water-filling for SamplePeak over u_win[0..n_uwin] (cascaded)
                if trig_pk {
                    let mut gp_acc = g_tgt;
                    for _ in 0..64 {
                        let mut worst_val = 0.0f64;
                        let mut worst_i = 0usize;
                        for i in 0..n_uwin {
                            let mut s = 0.0f64;
                            for (gb, ub) in gp_acc.iter().zip(scratch.u_win.iter()) {
                                s += gb * (ub[i] as f64);
                            }
                            let au = s.abs();
                            if au > worst_val {
                                worst_val = au;
                                worst_i = i;
                            }
                        }
                        if worst_val <= eff_amp * (1.0 + 1e-7) {
                            break;
                        }
                        let mut s = 0.0f64;
                        for (gb, ub) in gp_acc.iter().zip(scratch.u_win.iter()) {
                            s += gb * (ub[worst_i] as f64);
                        }
                        let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
                        let mut cb = [0.0f64; N_BANDS];
                        for ((cb_slot, &gb), ub) in
                            cb.iter_mut().zip(gp_acc.iter()).zip(scratch.u_win.iter())
                        {
                            *cb_slot = sgn * gb * (ub[worst_i] as f64);
                        }
                        let gd = waterfill_solve(&cb, &fixed_none, eff_amp, &gmin_zero);
                        let mut changed = false;
                        for (gb, &d) in gp_acc.iter_mut().zip(gd.iter()) {
                            let ng = *gb * d;
                            if ng < *gb - 1e-8 {
                                changed = true;
                            }
                            *gb = ng;
                        }
                        any_cut = true;
                        if !changed {
                            break;
                        }
                    }

                    // Pass-2 releasing-band coupling for SamplePeak (g_cur < -3 dB of gp_acc)
                    let mut fixed_rel = [false; N_BANDS];
                    let mut gp_p2 = [1.0f64; N_BANDS];
                    let mut n_fix = 0usize;
                    for b in 0..N_BANDS {
                        if cs.g_cur[b] < PASS2_REL_THRESH * gp_acc[b] {
                            let al = if b == 0 { alpha_rel_low } else { alpha_rel_fast };
                            let al_n = al.powi(n as i32);
                            let g_rel_end = gp_acc[b] - al_n * (gp_acc[b] - cs.g_cur[b]);
                            fixed_rel[b] = true;
                            gp_p2[b] = g_rel_end;
                            n_fix += 1;
                        } else {
                            gp_p2[b] = g_tgt[b];
                        }
                    }
                    if n_fix > 0 && n_fix < N_BANDS {
                        for _ in 0..64 {
                            let mut worst_val = 0.0f64;
                            let mut worst_i = 0usize;
                            for i in 0..n_uwin {
                                let mut s = 0.0f64;
                                for (gb, ub) in gp_p2.iter().zip(scratch.u_win.iter()) {
                                    s += gb * (ub[i] as f64);
                                }
                                let au = s.abs();
                                if au > worst_val {
                                    worst_val = au;
                                    worst_i = i;
                                }
                            }
                            if worst_val <= eff_amp * (1.0 + 1e-7) {
                                break;
                            }
                            let mut s = 0.0f64;
                            for (gb, ub) in gp_p2.iter().zip(scratch.u_win.iter()) {
                                s += gb * (ub[worst_i] as f64);
                            }
                            let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
                            let mut cb = [0.0f64; N_BANDS];
                            for ((cb_slot, &gb), ub) in
                                cb.iter_mut().zip(gp_p2.iter()).zip(scratch.u_win.iter())
                            {
                                *cb_slot = sgn * gb * (ub[worst_i] as f64);
                            }
                            let gd = waterfill_solve(&cb, &fixed_rel, eff_amp, &gmin_zero);
                            let mut changed = false;
                            for b in 0..N_BANDS {
                                if !fixed_rel[b] {
                                    let ng = gp_p2[b] * gd[b];
                                    if ng < gp_p2[b] - 1e-8 {
                                        changed = true;
                                    }
                                    gp_p2[b] = ng;
                                }
                            }
                            if !changed {
                                break;
                            }
                        }
                        for b in 0..N_BANDS {
                            if !fixed_rel[b] {
                                gp_acc[b] = gp_p2[b];
                            }
                        }
                    }

                    for b in 0..N_BANDS {
                        if gp_acc[b] < g_tgt[b] {
                            g_tgt[b] = gp_acc[b];
                        }
                    }
                }
            }

            // Advance per-sample v_lim delay line and previous-chunk peak/limit memory
            cs.v_lim_prev = v_lim_raw;
            cs.v_peak_prev = max_v_full;
            cs.v_lim_delay
                .copy_from_slice(&scratch.v_lim_win[n..n + POST_DELAY]);

            cs.pending_need_analysis = need_analysis;
            cs.pending_pre_active = pre_active;
            cs.pending_any_cut = any_cut;
            cs.pending_g_tgt = g_tgt;
        }

        // Optional fast_link_group linking (no-op on lsm2 Macs where link_group == None)
        if any_fast_linked {
            let mut grp_min = [[1.0f64; N_BANDS]; MAX_SAFETY_CHANNELS];
            for cs in &self.channels {
                if let Some(grp) = cs.fast_link_group {
                    let gi = (grp as usize) % MAX_SAFETY_CHANNELS;
                    for (gm, &gt) in grp_min[gi].iter_mut().zip(cs.pending_g_tgt.iter()) {
                        if gt < *gm {
                            *gm = gt;
                        }
                    }
                }
            }
            for cs in &mut self.channels {
                if let Some(grp) = cs.fast_link_group {
                    let gi = (grp as usize) % MAX_SAFETY_CHANNELS;
                    for (gt, &gm) in cs.pending_g_tgt.iter_mut().zip(grp_min[gi].iter()) {
                        if gm < *gt {
                            *gt = gm;
                            cs.pending_any_cut = true;
                        }
                    }
                    // If a linked partner triggered while this channel wasn't analyzed yet,
                    // backfill and populate u_band so synthesis is seamless.
                    if cs.pending_any_cut && !cs.pending_need_analysis {
                        let start_ring = cs.ring_pos.wrapping_sub(n) & RING_MASK;
                        if !cs.pending_pre_active {
                            for k in (1..=POST_DELAY).rev() {
                                let newest_hist = start_ring.wrapping_sub(k) & RING_MASK;
                                let dst = cs.band_delay_pos.wrapping_sub(k) & DELAY_MASK;
                                for b in 0..N_BANDS {
                                    cs.band_delay[b][dst] =
                                        fir_ring_dot(&cs.u_ring, newest_hist, &cs.h_band[b]);
                                }
                            }
                        }
                        for i in 0..n {
                            let newest = start_ring.wrapping_add(i) & RING_MASK;
                            for b in 0..N_BANDS {
                                cs.u_band[b][i] =
                                    fir_ring_dot(&cs.u_ring, newest, &cs.h_band[b]);
                            }
                        }
                        cs.pending_need_analysis = true;
                    }
                }
            }
        }

        // Step B2: Synthesize 5-band output (or 0-ULP idle bypass), apply per-sample g_slow
        //          with Apple min() precedence + hard peak clamp + non-finite guard, then
        //          advance post-limiter actual-output H_v / H_x state for next chunk's ZIR.
        for c in 0..n_ch {
            let cs = &mut self.channels[c];
            let g_tgt = cs.pending_g_tgt;
            let any_cut = cs.pending_any_cut;
            let pre_active = cs.pending_pre_active;
            let need_analysis = cs.pending_need_analysis;
            let lim = cs.eff_amp_limit as f32;
            let out_slice = &mut audio[c][offset..offset + n];

            if need_analysis && (pre_active || any_cut) {
                cs.active_mech = true;
                let mut attacking = [false; N_BANDS];
                for b in 0..N_BANDS {
                    if g_tgt[b] < cs.g_cur[b] - 1e-9 {
                        // Exact 0.99 attack-target margin applied after g_vel_min floor clamping
                        let t99 = 0.99 * g_tgt[b];
                        // Preserve an in-progress <160-sample ramp unless a deeper cut arrives
                        if cs.ramp_pos[b] >= 0 && t99 >= cs.g_ramp_target[b] - 1e-9 {
                            attacking[b] = true;
                        } else {
                            cs.g_ramp_start[b] = cs.g_cur[b];
                            cs.g_ramp_target[b] = t99;
                            cs.ramp_pos[b] = 0;
                            attacking[b] = true;
                        }
                    } else {
                        cs.ramp_pos[b] = -1;
                        attacking[b] = false;
                    }
                }

                let mut still_active = false;
                for i in 0..n {
                    let g_slow_i = g_slow[c][i];
                    let mut sum = 0.0f64;
                    for b in 0..N_BANDS {
                        let ridx = cs.band_delay_pos.wrapping_sub(POST_DELAY) & DELAY_MASK;
                        let delayed_ub = cs.band_delay[b][ridx];
                        cs.band_delay[b][cs.band_delay_pos] = cs.u_band[b][i];

                        let gb = if attacking[b] {
                            let rp = cs.ramp_pos[b];
                            if rp >= 0 && (rp as usize) < ATTACK_LEN {
                                let frac = self.ramp_lut[rp as usize];
                                let g = cs.g_ramp_start[b]
                                    + frac * (cs.g_ramp_target[b] - cs.g_ramp_start[b]);
                                cs.g_cur[b] = g;
                                cs.ramp_pos[b] = rp + 1;
                                g
                            } else {
                                let g = cs.g_ramp_target[b];
                                cs.g_cur[b] = g;
                                cs.ramp_pos[b] = -1;
                                g
                            }
                        } else {
                            let alpha = if b == 0 {
                                self.alpha_rel_low
                            } else {
                                self.alpha_rel_fast
                            };
                            let gf = g_tgt[b];
                            if cs.g_cur[b] < gf {
                                cs.g_cur[b] = gf - alpha * (gf - cs.g_cur[b]);
                                if gf - cs.g_cur[b] < 1e-8 {
                                    cs.g_cur[b] = gf;
                                }
                            }
                            cs.g_cur[b]
                        };

                        if gb < 1.0 - 1e-7 || g_tgt[b] < 1.0 - 1e-7 {
                            still_active = true;
                        }
                        let g_eff_b = g_slow_i.min(gb);
                        sum += g_eff_b * (delayed_ub as f64);
                    }
                    cs.band_delay_pos = (cs.band_delay_pos + 1) & DELAY_MASK;

                    let y = sum as f32;
                    let y_safe = if y.is_finite() {
                        if cs.control_sample_peak {
                            y.clamp(-lim, lim)
                        } else {
                            y
                        }
                    } else {
                        0.0
                    };
                    out_slice[i] = y_safe + 0.0_f32;
                }

                if !still_active && !any_cut {
                    cs.active_mech = false;
                }

                let mut min_all = 1.0f64;
                let mut min_vel = 1.0f64;
                for b in 0..N_BANDS {
                    if cs.g_cur[b] < min_all {
                        min_all = cs.g_cur[b];
                    }
                    if cs.control_velocity
                        && !((b == 0 && cs.vel_ignore_low)
                            || (b == N_BANDS - 1 && cs.vel_ignore_high))
                        && cs.g_cur[b] < min_vel
                    {
                        min_vel = cs.g_cur[b];
                    }
                }
                cs.pending_telem.fast_gain = min_all;
                cs.pending_telem.vel_gain = min_vel;
                cs.pending_telem.disp_gain = if cs.control_displacement {
                    cs.g_cur[0].min(cs.g_cur[1])
                } else {
                    1.0
                };
            } else {
                // 0-ULP byte-exact idle bypass (scaled by g_slow when thermally/rail limited)
                for i in 0..n {
                    let bypass_s = cs.bypass_out[i];
                    let g_slow_i = g_slow[c][i];
                    let y = if g_slow_i == 1.0 {
                        bypass_s
                    } else {
                        ((bypass_s as f64) * g_slow_i) as f32
                    };
                    let y_safe = if y.is_finite() {
                        if cs.control_sample_peak {
                            y.clamp(-lim, lim)
                        } else {
                            y
                        }
                    } else {
                        0.0
                    };
                    out_slice[i] = y_safe + 0.0_f32;
                }
                cs.pending_telem.fast_gain = 1.0;
                cs.pending_telem.vel_gain = 1.0;
                cs.pending_telem.disp_gain = 1.0;
            }

            // Advance post-limiter actual-output H_v / H_x state for next chunk's exact ZIR
            if cs.control_velocity {
                let vfs_c = cs.volts_full_scale;
                for &y in out_slice.iter() {
                    let _ = cs.hv_out_bq.step((y as f64) * vfs_c);
                }
            }
            if cs.control_displacement {
                let vfs_c = cs.volts_full_scale;
                for &y in out_slice.iter() {
                    let _ = cs.hx_out_bq.step((y as f64) * vfs_c);
                }
            }

            telem_out[c] = cs.pending_telem;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        AmpSpec, CalibrationBounds, MechanicalSpec, SenseMode, ThermalSpec,
    };
    use crate::safety::SafetyEngine;

    fn aid37_woofer(with_masking: bool, tweeter_ir: Vec<f32>) -> DriverSafetySpec {
        DriverSafetySpec {
            name: "lw".to_string(),
            spts_key: Some("spA0".to_string()),
            link_group: None,
            thermal_link_group: Some(0),
            thermal: ThermalSpec {
                r_coil_k_per_w: 32.1,
                tau_coil_s: 4.70,
                r_magnet_k_per_w: 20.0,
                tau_magnet_s: 66.5,
                ambient_c: 50.0,
                soft_limit_c: 120.0,
                hard_limit_c: 135.0,
                alpha_20c: 0.0037004,
                parasitic_r_ohms: 0.246,
                headroom_c: 5.0,
                slow_release_s: 100.0,
                use_back_emf_power: true,
            },
            mechanical: MechanicalSpec {
                rdc_ohms: 4.211228,
                bl_tm: 0.777516,
                mms_kg: 0.756e-3,
                rms_kg_per_s: 0.804329,
                kms_n_per_m: 8109.35,
                x_max_m: 0.0004,
                amplitude_limit: 1.0,
                control_displacement: false,
                control_velocity: true,
                control_sample_peak: true,
                velocity_limit_m_s: 0.045578,
                max_velocity_attenuation_db: 11.0,
                velocity_band_hz: [280.0, 1450.0],
                band_centers_hz: Some([160.0, 400.0, 600.0, 900.0, 2000.0]),
                velocity_ignore_low_band: true,
                velocity_ignore_high_band: true,
                velocity_masking: if with_masking {
                    Some(VelocityMaskingSpec {
                        velocity_limits_m_s: [0.045578, 0.097092, 0.203126],
                        mask_energy_db: [22.014, 32.928, 41.977, 64.284],
                        mask_band_hz: [2999.385, 10000.006],
                        mask_attack_s: 0.075,
                        mask_release_s: 0.300,
                        source_channel: 1,
                        spl_offset_db: 86.0,
                        mask_attack_fast_s: 0.015,
                        mask_attack_range_db: 75.0,
                        tweeter_ir,
                    })
                } else {
                    None
                },
                displacement_band_hz: 220.0,
                pilot_headroom: 0.015_848_932,
            },
            amp: AmpSpec {
                volts_full_scale: 11.9,
                sense_mode: SenseMode::OpenLoop,
                r_min_ohms: 4.211228,
                vi_v_full_scale: None,
                vi_i_full_scale: None,
                vi_v_slot: None,
                vi_i_slot: None,
            },
            calibration_bounds: CalibrationBounds {
                r_min_ohms: 2.5,
                r_max_ohms: 6.0,
                t_min_c: 10.0,
                t_max_c: 70.0,
                default_t_ref_c: 25.0,
                default_r_ref_ohms: 4.211228,
                uncalibrated_margin_c: 25.0,
            },
            unit_calibration: None,
        }
    }

    fn aid37_tweeter() -> DriverSafetySpec {
        DriverSafetySpec {
            name: "lt".to_string(),
            spts_key: Some("spA2".to_string()),
            link_group: None,
            thermal_link_group: Some(0),
            thermal: ThermalSpec {
                r_coil_k_per_w: 140.0,
                tau_coil_s: 1.47,
                r_magnet_k_per_w: 200.0,
                tau_magnet_s: 52.0,
                ambient_c: 50.0,
                soft_limit_c: 120.0,
                hard_limit_c: 135.0,
                alpha_20c: 0.00371,
                parasitic_r_ohms: 0.268,
                headroom_c: 5.0,
                slow_release_s: 100.0,
                use_back_emf_power: false,
            },
            mechanical: MechanicalSpec {
                rdc_ohms: 3.546,
                bl_tm: 0.213,
                mms_kg: 0.042e-3,
                rms_kg_per_s: 0.0966,
                kms_n_per_m: 8875.0,
                x_max_m: 0.0004,
                amplitude_limit: 1.0,
                control_displacement: false,
                control_velocity: false,
                control_sample_peak: true,
                velocity_limit_m_s: 0.0,
                max_velocity_attenuation_db: 36.0,
                velocity_band_hz: [150.0, 1950.0],
                band_centers_hz: None,
                velocity_ignore_low_band: false,
                velocity_ignore_high_band: false,
                velocity_masking: None,
                displacement_band_hz: 220.0,
                pilot_headroom: 0.015_848_932,
            },
            amp: AmpSpec {
                volts_full_scale: 11.89,
                sense_mode: SenseMode::ClosedLoop,
                r_min_ohms: 2.5531,
                vi_v_full_scale: None,
                vi_i_full_scale: None,
                vi_v_slot: None,
                vi_i_slot: None,
            },
            calibration_bounds: CalibrationBounds {
                r_min_ohms: 2.5,
                r_max_ohms: 6.0,
                t_min_c: 10.0,
                t_max_c: 70.0,
                default_t_ref_c: 25.0,
                default_r_ref_ohms: 3.546,
                uncalibrated_margin_c: 25.0,
            },
            unit_calibration: None,
        }
    }

    #[test]
    fn five_band_fir_sums_to_exact_unit_impulse_at_160_delay() {
        let h = build_band_kernels([160.0, 400.0, 600.0, 900.0, 2000.0], 48_000.0);
        for t in 0..FB_TAPS {
            let sum: f64 = h.iter().map(|hb| hb[t] as f64).sum();
            let expected = if t == 159 { 1.0 } else { 0.0 };
            assert!(
                (sum - expected).abs() < 1e-6,
                "tap {t}: sum={sum}, expected={expected}"
            );
        }
    }

    #[test]
    fn waterfill_solver_hits_exact_ceiling_and_respects_floor() {
        let c = [0.1, 0.8, 0.6, 0.2, 0.05];
        let fixed = [false; N_BANDS];
        let gmin = [0.0; N_BANDS];
        let g = waterfill_solve(&c, &fixed, 1.0, &gmin);
        let total: f64 = (0..N_BANDS).map(|b| g[b] * c[b]).sum();
        assert!((total - 1.0).abs() < 1e-9, "total={total}");
        assert!((g[0] - 1.0).abs() < 1e-9);
        assert!((g[4] - 1.0).abs() < 1e-9);
        assert!((g[1] * c[1] - g[2] * c[2]).abs() < 1e-9);
    }

    #[test]
    fn quiet_signal_is_0_ulp_bypass_at_exact_352_sample_latency() {
        let cfg = SafetyConfig {
            lookahead_samples: LSM_TOTAL_DELAY,
            fast_attack_ms: 0.5,
            fast_release_ms: 200.0,
            thermal_release_ms: 500.0,
            power_rail: None,
            drivers: vec![aid37_woofer(false, Vec::new()), aid37_tweeter()],
        };
        for blk in [32usize, 64, 128, 256] {
            let mut eng = SafetyEngine::new(&cfg, 48_000).unwrap();
            let n = 1024;
            let orig_w: Vec<f32> = (0..n)
                .map(|i| (0.005 * (2.0 * PI * 440.0 * (i as f64) / 48_000.0).sin()) as f32)
                .collect();
            let orig_t: Vec<f32> = (0..n)
                .map(|i| (0.01 * (2.0 * PI * 5000.0 * (i as f64) / 48_000.0).sin()) as f32)
                .collect();
            let mut w = orig_w.clone();
            let mut t = orig_t.clone();
            for off in (0..n).step_by(blk) {
                let end = (off + blk).min(n);
                let mut sl = [&mut w[off..end], &mut t[off..end]];
                eng.process_planar(&mut sl, None);
            }
            for i in 0..LSM_TOTAL_DELAY {
                assert_eq!(w[i].to_bits(), 0u32, "blk={blk} pre-delay w[{i}]");
                assert_eq!(t[i].to_bits(), 0u32, "blk={blk} pre-delay t[{i}]");
            }
            for i in LSM_TOTAL_DELAY..n {
                assert_eq!(
                    w[i].to_bits(),
                    (orig_w[i - LSM_TOTAL_DELAY] + 0.0_f32).to_bits(),
                    "blk={blk} w[{i}] not 0-ULP bypass"
                );
                assert_eq!(
                    t[i].to_bits(),
                    (orig_t[i - LSM_TOTAL_DELAY] + 0.0_f32).to_bits(),
                    "blk={blk} t[{i}] not 0-ULP bypass"
                );
            }
        }
    }

    #[test]
    fn psychoacoustic_masking_unmasks_broadband_and_rejects_tonal_chime() {
        // Test BOTH flat spl_offset_db fallback and explicit 1024-tap TweeterResponse IR
        let mut ir = vec![0.0_f32; TW_IR_LEN];
        ir[0] = 0.038;
        for ir_vec in [Vec::new(), ir] {
            let cfg = SafetyConfig {
                lookahead_samples: LSM_TOTAL_DELAY,
                fast_attack_ms: 0.5,
                fast_release_ms: 200.0,
                thermal_release_ms: 500.0,
                power_rail: None,
                drivers: vec![aid37_woofer(true, ir_vec), aid37_tweeter()],
            };
            let n = 24_000;
            let woofer_tone: Vec<f32> = (0..n)
                .map(|i| (0.07 * (2.0 * PI * 521.0 * (i as f64) / 48_000.0).sin()) as f32)
                .collect();

            // 1) Pure tonal 6 kHz chime on tweeter -> Johnston SFM penalty rejects masking
            let mut eng_tone = SafetyEngine::new(&cfg, 48_000).unwrap();
            let mut w_tone = woofer_tone.clone();
            let mut t_tone: Vec<f32> = (0..n)
                .map(|i| (0.015 * (2.0 * PI * 6000.0 * (i as f64) / 48_000.0).sin()) as f32)
                .collect();
            for off in (0..n).step_by(256) {
                let end = (off + 256).min(n);
                let mut sl = [&mut w_tone[off..end], &mut t_tone[off..end]];
                eng_tone.process_planar(&mut sl, None);
            }

            // 2) Broadband white noise (same RMS) on tweeter -> flat SFM unmasks woofer!
            let mut eng_wn = SafetyEngine::new(&cfg, 48_000).unwrap();
            let mut w_wn = woofer_tone.clone();
            let mut seed: u64 = 0x1234_5678_9abc_def0;
            let mut t_wn: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = (((seed >> 33) as f64) / ((1u64 << 31) as f64)) - 0.5;
                    (u * 0.12) as f32
                })
                .collect();
            for off in (0..n).step_by(256) {
                let end = (off + 256).min(n);
                let mut sl = [&mut w_wn[off..end], &mut t_wn[off..end]];
                eng_wn.process_planar(&mut sl, None);
            }

            let rms = |v: &[f32]| -> f64 {
                (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / (v.len() as f64)).sqrt()
            };
            let rms_tone = rms(&w_tone[12_000..]);
            let rms_wn = rms(&w_wn[12_000..]);
            assert!(
                rms_wn > rms_tone * 1.35,
                "broadband noise must unmask woofer vs tonal chime: rms_wn={rms_wn:.4}, rms_tone={rms_tone:.4}"
            );
        }
    }

    #[test]
    fn lsm_352_retains_hot_tweeter_uncalibrated_conservatism_and_closed_loop_rdc() {
        // Default uncalibrated_margin_c = 25.0 must keep hot tweeter strictly < hard_limit_c (135 C)
        let cfg = SafetyConfig {
            lookahead_samples: LSM_TOTAL_DELAY,
            fast_attack_ms: 0.5,
            fast_release_ms: 200.0,
            thermal_release_ms: 500.0,
            power_rail: None,
            drivers: vec![aid37_woofer(false, Vec::new()), aid37_tweeter()],
        };
        let mut eng = SafetyEngine::new(&cfg, 48_000).unwrap();
        let mut w = vec![0.0_f32; 256];
        let mut t = vec![0.0_f32; 256];
        let mut phase = 0.0_f64;
        let omega = 2.0 * PI * 4000.0 / 48_000.0;
        let mut max_t_tw = 0.0_f64;
        for _ in 0..(10 * 48_000 / 256) {
            w.fill(0.0);
            for s in &mut t {
                *s = (0.95 * phase.sin()) as f32;
                phase += omega;
            }
            let mut sl = [w.as_mut_slice(), t.as_mut_slice()];
            eng.process_planar(&mut sl, None);
            max_t_tw = max_t_tw.max(eng.telemetry()[1].thermal.temp_coil_c);
        }
        assert!(
            max_t_tw < 110.5,
            "uncalibrated 25 C margin must clamp tweeter well below 135 C (got {max_t_tw:.2} C)"
        );
        assert!(eng.telemetry()[1].thermal_gain < 0.35);

        // Verify live closed-loop R_dc updates + reset_cold_rdc on both pre- and post-limiter biquads
        let mut lsm = LsmMechEngine::new(&cfg, 48_000);
        let bv0_cold = lsm.channels[0].hv_bq.b0;
        let bx0_cold = lsm.channels[0].hx_bq.b0;
        assert_eq!(lsm.channels[0].hv_out_bq.b0, bv0_cold);
        assert_eq!(lsm.channels[0].hx_out_bq.b0, bx0_cold);
        lsm.update_closed_loop_rdc(0, 6.0);
        assert!(lsm.channels[0].hv_bq.b0 < bv0_cold);
        assert_eq!(lsm.channels[0].hv_out_bq.b0, lsm.channels[0].hv_bq.b0);
        assert_eq!(lsm.channels[0].hx_out_bq.b0, lsm.channels[0].hx_bq.b0);
        lsm.reset_cold_rdc(0);
        assert!((lsm.channels[0].hv_bq.b0 - bv0_cold).abs() < 1e-12);
        assert_eq!(lsm.channels[0].hv_out_bq.b0, lsm.channels[0].hv_bq.b0);
        assert_eq!(lsm.channels[0].hx_out_bq.b0, lsm.channels[0].hx_bq.b0);
    }

    #[test]
    fn stereo_multi_tweeter_max_masking_and_falling_vlim_ramp() {
        // 4ch stereo setup (ch0 lw -> ch2 lt, ch1 rw -> ch3 rt): broadband noise ONLY on ch3 rt
        // must unmask BOTH ch0 lw and ch1 rw via max(ch2, ch3) tweeter masking, and when noise
        // drops off, the falling-v_lim ramp cleanly re-engages velocity limiting.
        let mut lw = aid37_woofer(true, Vec::new());
        lw.mechanical.velocity_masking.as_mut().unwrap().source_channel = 2;
        let mut rw = aid37_woofer(true, Vec::new());
        rw.name = "rw".to_string();
        rw.mechanical.velocity_masking.as_mut().unwrap().source_channel = 3;
        let lt = aid37_tweeter();
        let mut rt = aid37_tweeter();
        rt.name = "rt".to_string();

        let cfg = SafetyConfig {
            lookahead_samples: LSM_TOTAL_DELAY,
            fast_attack_ms: 0.5,
            fast_release_ms: 200.0,
            thermal_release_ms: 500.0,
            power_rail: None,
            drivers: vec![lw, rw, lt, rt],
        };
        let mut eng = SafetyEngine::new(&cfg, 48_000).unwrap();

        let n = 48_000;
        let mut ch0: Vec<f32> = (0..n)
            .map(|i| (0.07 * (2.0 * PI * 521.0 * (i as f64) / 48_000.0).sin()) as f32)
            .collect();
        let mut ch1 = ch0.clone();
        let mut ch2 = vec![0.0_f32; n];
        let mut seed: u64 = 0xfeed_face_cafe_beef;
        // Broadband masker on ch3 ONLY during first half [0..24_000), silent in second half
        let mut ch3: Vec<f32> = (0..n)
            .map(|i| {
                if i < n / 2 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = (((seed >> 33) as f64) / ((1u64 << 31) as f64)) - 0.5;
                    (u * 0.14) as f32
                } else {
                    0.0
                }
            })
            .collect();

        for off in (0..n).step_by(256) {
            let end = (off + 256).min(n);
            let mut sl = [
                &mut ch0[off..end],
                &mut ch1[off..end],
                &mut ch2[off..end],
                &mut ch3[off..end],
            ];
            eng.process_planar(&mut sl, None);
        }

        let rms = |v: &[f32]| -> f64 {
            (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / (v.len() as f64)).sqrt()
        };
        let rms_ch0_masked = rms(&ch0[12_000..22_000]);
        let rms_ch0_unmasked = rms(&ch0[38_000..47_000]);
        assert!(
            rms_ch0_masked > rms_ch0_unmasked * 1.35,
            "ch3 rt broadband noise must unmask ch0 lw and re-limit on drop: masked={rms_ch0_masked:.4}, unmasked={rms_ch0_unmasked:.4}"
        );
    }
}
