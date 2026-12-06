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
//!   supporting live closed-loop `R_dc(T)` updates and conservative cold-`R_dc` fallback.
//! - Exact sequential `Velocity -> Displacement -> SamplePeak` iterative worst-peak
//!   water-filling solver with `C^1` exponential soft-knee, `MaxVelocityAttenuation` floor,
//!   `VelocityIgnoreLowBand` / `VelocityIgnoreHighBand` post-solve exemption, and `2.0 * v_lim`
//!   overflow fallback rule.
//! - Exact 160-sample raised-cosine attack ramp and 1-pole exponential release
//!   (`LowBandReleaseTime` on Band 0, `FastReleaseTime` on Bands 1..4), plus 0-ULP idle bypass.
//! - Psychoacoustic cross-channel velocity masking engine: optional 1024-tap `TweeterResponse`
//!   FIR convolution via `dotpr` (or flat `spl_offset_db` fallback), 320-sample-hop Hann
//!   `DftZop320`, bottom-75% linear power + Johnston SFM tonality rejection, 2-state adaptive
//!   attack (`e_slow`), and `10.5 dB` deadband hysteresis release.
//! - Conservative `g_slow` (thermal + Class-D power-rail gain from `SafetyEngine`) applied
//!   per-sample with Apple `min()` precedence (no double-cutting thermal into mechanical),
//!   hard sample-peak clamp, and non-finite sanitization.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use crate::config::{DriverSafetySpec, SafetyConfig, VelocityMaskingSpec};
use crate::primitives::vdsp_conv::dotpr;
use crate::primitives::vdsp_fft::DftZop320;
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
const MASK_DFT_LEN: usize = 320;
const OV_LEN: usize = 112;
const UWIN_MAX: usize = POST_DELAY + CHUNK_MAX; // 448
const MWIN_MAX: usize = OV_LEN + 32 + CHUNK_MAX; // 400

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

/// Psychoacoustic tweeter->woofer velocity masking detector (pre-allocated, zero RT allocs).
#[derive(Debug)]
struct MaskingDetector {
    source_channel: usize,
    has_tweeter_ir: bool,
    tw_ir_rev: Box<[f32; TW_IR_LEN]>,
    tweeter_gain: f64,
    flat_pa_per_fs: f32,
    tw_in_ring: Box<[f32; TW_RING_LEN]>,
    tw_pa_ring: Box<[f32; TW_RING_LEN]>,
    tw_pos: usize,
    tw_active_cnt: usize,
    mask_k_lo: usize,
    mask_k_hi: usize,
    mask_atk_slow: f64,
    mask_atk_fast: f64,
    mask_rel: f64,
    mask_attack_range_db: f64,
    mask_hop_cnt: usize,
    mask_chunk_acc: usize,
    mask_e_db: f64,
    mask_e_prev: f64,
    mask_e_pre: f64,
    mask_e_smooth: f64,
    velocity_limits_m_s: [f64; 3],
    mask_energy_db: [f64; 4],
}

impl MaskingDetector {
    fn new(spec: &VelocityMaskingSpec, source_vfs: f64, fs: f64) -> Self {
        let mut tw_ir_rev = Box::new([0.0f32; TW_IR_LEN]);
        let has_tweeter_ir = !spec.tweeter_ir.is_empty();
        if has_tweeter_ir {
            let len = spec.tweeter_ir.len().min(TW_IR_LEN);
            // Reverse IR taps so dotpr(ring[start..start+1024], tw_ir_rev) computes causal convolution
            // y[n] = sum_{m=0..len} h[m] * x[n - m].
            for m in 0..len {
                tw_ir_rev[TW_IR_LEN - 1 - m] = spec.tweeter_ir[m];
            }
        }
        let flat_pa_per_fs = (20e-6_f64 * 10.0_f64.powf(spec.spl_offset_db / 20.0)) as f32;

        let df_m = fs / (MASK_DFT_LEN as f64);
        let klo = ((spec.mask_band_hz[0] / df_m).round() as usize).clamp(1, MASK_DFT_LEN / 2 - 1);
        let khi =
            ((spec.mask_band_hz[1] / df_m).round() as usize).clamp(klo, MASK_DFT_LEN / 2 - 1);

        let dt_hop = (MASK_DFT_LEN as f64) / fs;
        let mask_atk_slow = (-dt_hop / spec.mask_attack_s.max(0.001)).exp();
        let mask_atk_fast = (-dt_hop / spec.mask_attack_fast_s.max(0.0001)).exp();
        let mask_rel = (-dt_hop / spec.mask_release_s.max(0.001)).exp();

        Self {
            source_channel: spec.source_channel,
            has_tweeter_ir,
            tw_ir_rev,
            tweeter_gain: source_vfs,
            flat_pa_per_fs,
            tw_in_ring: Box::new([0.0f32; TW_RING_LEN]),
            tw_pa_ring: Box::new([0.0f32; TW_RING_LEN]),
            tw_pos: 0,
            tw_active_cnt: 0,
            mask_k_lo: klo,
            mask_k_hi: khi,
            mask_atk_slow,
            mask_atk_fast,
            mask_rel,
            mask_attack_range_db: spec.mask_attack_range_db.max(1.0),
            mask_hop_cnt: MASK_DFT_LEN - CHUNK_MAX, // 64: hops fire at 256 + 320*k
            mask_chunk_acc: 0,
            mask_e_db: 0.0,
            mask_e_prev: 0.0,
            mask_e_pre: 0.0,
            mask_e_smooth: 0.0,
            velocity_limits_m_s: spec.velocity_limits_m_s,
            mask_energy_db: spec.mask_energy_db,
        }
    }

    fn process_source_block(
        &mut self,
        src: &[f32],
        dft320: &DftZop320,
        hann320: &[f32; MASK_DFT_LEN],
        mask_hann_norm: f64,
    ) {
        const MASK_FLOOR: f64 = -200.0;
        const HYST_DB: f64 = 10.5;
        const P_REF2: f64 = 4e-10;
        let scale_pa = 2.0 / ((MASK_DFT_LEN as f64) * mask_hann_norm * P_REF2);

        let a_slow = self.mask_atk_slow;
        let a_fast = self.mask_atk_fast;
        let a_rel = self.mask_rel;
        let rng = self.mask_attack_range_db;
        let tw_gain = self.tweeter_gain as f32;

        let mut chunk_nz = false;
        for &raw in src {
            let u = if raw.is_finite() { raw } else { 0.0 };
            if u != 0.0 {
                chunk_nz = true;
                self.tw_active_cnt = TW_IR_LEN + MASK_DFT_LEN + CHUNK_MAX;
            }
            self.tw_in_ring[self.tw_pos] = u;

            let pa = if chunk_nz || self.tw_active_cnt > 0 {
                let p = if self.has_tweeter_ir {
                    let start_ir = (self.tw_pos + 1).wrapping_sub(TW_IR_LEN) & TW_RING_MASK;
                    let conv = if start_ir + TW_IR_LEN <= TW_RING_LEN {
                        dotpr(
                            &self.tw_in_ring[start_ir..start_ir + TW_IR_LEN],
                            &self.tw_ir_rev[..],
                        )
                    } else {
                        let p1 = TW_RING_LEN - start_ir;
                        let a1 = dotpr(&self.tw_in_ring[start_ir..TW_RING_LEN], &self.tw_ir_rev[..p1]);
                        let a2 = dotpr(
                            &self.tw_in_ring[..TW_IR_LEN - p1],
                            &self.tw_ir_rev[p1..TW_IR_LEN],
                        );
                        a1 + a2
                    };
                    conv * tw_gain
                } else {
                    u * self.flat_pa_per_fs
                };
                if !chunk_nz && self.tw_active_cnt > 0 {
                    self.tw_active_cnt -= 1;
                }
                p
            } else {
                0.0
            };

            self.tw_pa_ring[self.tw_pos] = pa;
            self.tw_pos = (self.tw_pos + 1) & TW_RING_MASK;
            self.mask_hop_cnt += 1;

            if self.mask_hop_cnt >= MASK_DFT_LEN {
                self.mask_hop_cnt = 0;
                let mut v_inst = MASK_FLOOR;

                if self.tw_active_cnt > 0 {
                    let mut in_re = [0.0f32; MASK_DFT_LEN];
                    let in_im = [0.0f32; MASK_DFT_LEN];
                    let mut out_re = [0.0f32; MASK_DFT_LEN];
                    let mut out_im = [0.0f32; MASK_DFT_LEN];
                    let base_pa = self.tw_pos.wrapping_sub(MASK_DFT_LEN) & TW_RING_MASK;
                    for k in 0..MASK_DFT_LEN {
                        let idx = (base_pa + k) & TW_RING_MASK;
                        in_re[k] = self.tw_pa_ring[idx] * hann320[k];
                    }
                    dft320.execute(&in_re, &in_im, &mut out_re, &mut out_im);

                    let mut pwr = [0.0f64; MASK_DFT_LEN / 2];
                    let mut cnt = 0usize;
                    let mut p_sum_all = 0.0f64;
                    let mut log_sum = 0.0f64;
                    for k in self.mask_k_lo..=self.mask_k_hi {
                        let re = out_re[k] as f64;
                        let im = out_im[k] as f64;
                        let pk = ((re * re + im * im) * scale_pa).max(1e-24);
                        pwr[cnt] = pk;
                        cnt += 1;
                        p_sum_all += pk;
                        log_sum += pk.log10();
                    }
                    if cnt > 0 && p_sum_all > 1e-22 {
                        // Bottom-75% linear power sum + 0.45 * SFM tonality rejection
                        let gmean_db = 10.0 * (log_sum / (cnt as f64));
                        let amean_db = 10.0 * (p_sum_all / (cnt as f64)).log10();
                        let sfm_db = gmean_db - amean_db; // <= 0 dB
                        for a in 1..cnt {
                            let key = pwr[a];
                            let mut j = a;
                            while j > 0 && pwr[j - 1] > key {
                                pwr[j] = pwr[j - 1];
                                j -= 1;
                            }
                            pwr[j] = key;
                        }
                        let n_keep = (cnt - (cnt / 4)).max(1);
                        let mut p_sum_b75 = 0.0f64;
                        for &p in &pwr[..n_keep] {
                            p_sum_b75 += p;
                        }
                        let b75_lin_db = 10.0
                            * (p_sum_b75 * ((cnt as f64) / (n_keep as f64)))
                                .max(1e-24)
                                .log10();
                        v_inst = (b75_lin_db + 0.45 * sfm_db + 13.85).max(MASK_FLOOR);
                    }
                }

                // Exact 2-state adaptive attack + 10.5 dB deadband release
                let mut e_slow = self.mask_e_pre;
                if v_inst > self.mask_e_smooth {
                    let delta = v_inst - e_slow;
                    let u_blend = if delta > 0.0 {
                        (delta / rng).min(1.0)
                    } else {
                        0.0
                    };
                    let a_eff = a_slow + u_blend * (a_fast - a_slow);
                    self.mask_e_smooth = a_eff * self.mask_e_smooth + (1.0 - a_eff) * v_inst;
                } else if v_inst < self.mask_e_smooth - HYST_DB {
                    let target = v_inst + HYST_DB;
                    self.mask_e_smooth = a_rel * self.mask_e_smooth + (1.0 - a_rel) * target;
                }
                if v_inst > e_slow {
                    e_slow = a_slow * e_slow + (1.0 - a_slow) * v_inst;
                } else if v_inst < e_slow - HYST_DB {
                    let target = v_inst + HYST_DB;
                    e_slow = a_rel * e_slow + (1.0 - a_rel) * target;
                }
                self.mask_e_pre = e_slow;
            }
        }

        // 1-chunk (256-sample) aligned E_mask delay for woofer lookahead, invariant to sub-block size
        self.mask_chunk_acc += src.len();
        while self.mask_chunk_acc >= CHUNK_MAX {
            self.mask_chunk_acc -= CHUNK_MAX;
            self.mask_e_db = self.mask_e_prev;
            self.mask_e_prev = self.mask_e_smooth;
        }
    }

    #[inline]
    fn eval_masked_vlim(&self) -> f64 {
        let e_db = self.mask_e_db;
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
        } else if e_db < me[3] {
            let t = (e_db - me[2]) / (me[3] - me[2]).max(1e-6);
            vl[2] + t * (2.0_f64.max(vl[2]) - vl[2])
        } else {
            1e9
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

    // Bilinear Thiele-Small velocity & displacement predictors
    hv_bq: Bq64,
    hx_bq: Bq64,

    // Optional cross-channel psychoacoustic masking detector
    masker: Option<MaskingDetector>,

    // Per-band smoothed gain state
    g_cur: [f64; N_BANDS],
    g_ramp_start: [f64; N_BANDS],
    g_ramp_target: [f64; N_BANDS],
    ramp_pos: [isize; N_BANDS],
    active_mech: bool,

    // Previous chunk overlap window [b*256+48 .. b*256+159] (112 samples)
    prev_v_win: Box<[[f32; OV_LEN]; N_BANDS]>,
    prev_x_win: Box<[[f32; OV_LEN]; N_BANDS]>,
    has_prev_v: bool,
    has_prev_x: bool,

    // Per-chunk scratch (pre-allocated)
    u_band: Box<[[f32; CHUNK_MAX]; N_BANDS]>,
    bypass_out: Box<[f32; CHUNK_MAX]>,
    pending_need_analysis: bool,
    pending_pre_active: bool,
    pending_any_cut: bool,
    pending_g_tgt: [f64; N_BANDS],
    pending_g_min_floor: [f64; N_BANDS],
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
            masker,
            g_cur: [1.0; N_BANDS],
            g_ramp_start: [1.0; N_BANDS],
            g_ramp_target: [1.0; N_BANDS],
            ramp_pos: [-1; N_BANDS],
            active_mech: false,
            prev_v_win: Box::new([[0.0f32; OV_LEN]; N_BANDS]),
            prev_x_win: Box::new([[0.0f32; OV_LEN]; N_BANDS]),
            has_prev_v: false,
            has_prev_x: false,
            u_band: Box::new([[0.0f32; CHUNK_MAX]; N_BANDS]),
            bypass_out: Box::new([0.0f32; CHUNK_MAX]),
            pending_need_analysis: false,
            pending_pre_active: false,
            pending_any_cut: false,
            pending_g_tgt: [1.0; N_BANDS],
            pending_g_min_floor: [0.0; N_BANDS],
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

        let bx0 = g0 / a0;
        self.hx_bq.b0 = bx0;
        self.hx_bq.b1 = 2.0 * bx0;
        self.hx_bq.b2 = bx0;
        self.hx_bq.a1 = a1;
        self.hx_bq.a2 = a2;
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
    v_win: [[f32; MWIN_MAX]; N_BANDS],
    x_win: [[f32; MWIN_MAX]; N_BANDS],
}

/// Multi-channel `lsm2` 5-band mechanical limiting & psychoacoustic masking engine.
#[derive(Debug)]
pub struct LsmMechEngine {
    channels: Vec<LsmMechChannel>,
    ramp_lut: [f64; ATTACK_LEN],
    alpha_rel_fast: f64,
    alpha_rel_low: f64,
    dft320: DftZop320,
    hann320: [f32; MASK_DFT_LEN],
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
        let alpha_rel_fast = (-ln100 / (fast_rel_ms * 1e-3 * fs)).exp();
        let alpha_rel_low = (-ln100 / (low_rel_ms * 1e-3 * fs)).exp();

        let dft320 = DftZop320::new_forward();
        let mut hann320 = [0.0f32; MASK_DFT_LEN];
        let mut mask_hann_norm = 0.0f64;
        for (i, slot) in hann320.iter_mut().enumerate() {
            let w = (0.5 * (1.0 - (2.0 * PI * (i as f64) / (MASK_DFT_LEN as f64)).cos())) as f32;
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
            dft320,
            hann320,
            mask_hann_norm,
            scratch: Box::new(LsmScratch {
                u_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                v_win: [[0.0f32; MWIN_MAX]; N_BANDS],
                x_win: [[0.0f32; MWIN_MAX]; N_BANDS],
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
                masker.tweeter_gain = vfs;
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
                    &self.dft320,
                    &self.hann320,
                    self.mask_hann_norm,
                );
            }
        }

        // Step B1: Per-channel mechanical peak pre-check, 5-band FIR analysis, and sequential
        //          Vel -> Disp -> Peak iterative worst-peak water-filling.
        let mut any_fast_linked = false;
        let scratch = &mut *self.scratch;

        for (c, cs) in self.channels.iter_mut().enumerate() {
            if cs.fast_link_group.is_some() {
                any_fast_linked = true;
            }
            let g_slow_p = g_slow_pred_max[c].clamp(0.0, 1.0);
            let eff_amp = cs.eff_amp_limit;
            let eff_disp = cs.eff_disp_limit;
            let g_vel_min = cs.g_vel_min;

            let v_lim = if cs.control_velocity {
                match &cs.masker {
                    Some(masker) => masker.eval_masked_vlim(),
                    None => cs.vel_limit_base,
                }
            } else {
                1e9
            };

            // Quick peak pre-check over latency-aligned analysis window [0 .. POST_DELAY + n)
            let mut max_u_win = 0.0f64;
            let mut max_v_win = 0.0f64;
            let mut max_x_win = 0.0f64;
            let start_ring = cs.ring_pos.wrapping_sub(n) & RING_MASK;
            for offset_i in 0..(POST_DELAY + n) {
                let center_idx = start_ring
                    .wrapping_add(offset_i)
                    .wrapping_sub(POST_DELAY + FB_HALF)
                    & RING_MASK;
                let au = (cs.u_ring[center_idx] as f64).abs();
                if au > max_u_win {
                    max_u_win = au;
                }
                if offset_i >= POST_DELAY - 32 {
                    let av = (cs.v_ring[center_idx] as f64).abs();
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
            let peak_v_ratio = if cs.control_velocity && v_lim.is_finite() && v_lim > 0.0 {
                (max_v_win * g_slow_p) / v_lim
            } else {
                0.0
            };
            cs.pending_telem.peak_excursion_ratio = peak_x_ratio;
            cs.pending_telem.peak_velocity_ratio = peak_v_ratio;

            // Mechanical triggers see post-slow-gain drive (Apple min() precedence: if g_slow
            // already keeps peaks below limit, mechanical limiter does not wake up unnecessarily).
            let trig_pk = cs.control_sample_peak && (max_u_win * g_slow_p > eff_amp);
            let trig_vel =
                cs.control_velocity && (max_v_win * g_slow_p > 0.50 * v_lim || cs.has_prev_v);
            let trig_dsp =
                cs.control_displacement && (max_x_win * g_slow_p > 0.85 * eff_disp || cs.has_prev_x);

            let pre_active = cs.active_mech;
            let need_analysis = pre_active || trig_pk || trig_vel || trig_dsp;

            let mut g_tgt = [1.0f64; N_BANDS];
            let mut g_min_floor = [0.0f64; N_BANDS];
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

                let n_uwin = POST_DELAY + n;
                let pre = FB_HALF; // 160-sample AttackTime pre-roll
                let n_mwin = n_uwin - pre; // 32 + n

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

                let ov_len = if n == CHUNK_MAX { OV_LEN } else { 0 };
                let fixed_none = [false; N_BANDS];
                let gmin_zero = [0.0f64; N_BANDS];

                // 1) Velocity water-filling (unclamped solve -> floor + IgnoreLow/High -> 2.0*v_lim overflow)
                if trig_vel {
                    let vfs_c = cs.volts_full_scale;
                    let vb0 = cs.hv_bq.b0;
                    let vb2 = cs.hv_bq.b2;
                    let va1 = cs.hv_bq.a1;
                    let va2 = cs.hv_bq.a2;
                    let off = if cs.has_prev_v && ov_len > 0 { ov_len } else { 0 };
                    let n_vchk = off + n_mwin;

                    for b in 0..N_BANDS {
                        if off > 0 {
                            scratch.v_win[b][..off].copy_from_slice(&cs.prev_v_win[b][..off]);
                        }
                        let mut z1 = 0.0f64;
                        let mut z2 = 0.0f64;
                        for i in 0..n_uwin {
                            let vv = (scratch.u_win[b][i] as f64) * vfs_c;
                            let y = vb0 * vv + z1;
                            z1 = -va1 * y + z2;
                            z2 = vb2 * vv - va2 * y;
                            if i >= pre {
                                scratch.v_win[b][off + (i - pre)] = y as f32;
                            }
                        }
                        if ov_len > 0 && n_mwin >= CHUNK_MAX {
                            cs.prev_v_win[b][..ov_len]
                                .copy_from_slice(&scratch.v_win[b][off + 144..off + 144 + ov_len]);
                        }
                    }
                    cs.has_prev_v = ov_len > 0 && max_v_win * g_slow_p > 0.50 * v_lim;

                    let mut gv_acc = g_tgt;
                    for iter in 0..12 {
                        let mut worst_val = 0.0f64;
                        let mut worst_i = 0usize;
                        for i in 0..n_vchk {
                            let mut s = 0.0f64;
                            for (gb, vb) in gv_acc.iter().zip(scratch.v_win.iter()) {
                                s += gb * (vb[i] as f64);
                            }
                            let av = s.abs();
                            if av > worst_val {
                                worst_val = av;
                                worst_i = i;
                            }
                        }
                        let thresh = if iter == 0 { 0.95 } else { 0.999_999 } * v_lim;
                        if worst_val <= thresh {
                            break;
                        }
                        let mut s = 0.0f64;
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
                        let x_norm = worst_val / v_lim;
                        let l_soft = if iter == 0 && x_norm > 0.95 {
                            v_lim * (1.0 - 0.05 * (-20.0 * (x_norm - 0.95)).exp())
                        } else {
                            v_lim
                        };
                        let gd = waterfill_solve(&cb, &fixed_none, l_soft, &gmin_zero);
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

                    // Post-solve MaxVelocityAttenuation floor, IgnoreLow/High, and 2.0*v_lim overflow rule
                    let mut n_clamped = 0usize;
                    for (b, gb) in gv_acc.iter_mut().enumerate() {
                        if (b == 0 && cs.vel_ignore_low) || (b == N_BANDS - 1 && cs.vel_ignore_high)
                        {
                            *gb = 1.0;
                        } else if *gb <= g_vel_min + 1e-9 {
                            *gb = g_vel_min;
                            n_clamped += 1;
                        }
                    }
                    if n_clamped <= 1 {
                        let mut res_v_peak = 0.0f64;
                        for i in 0..n_vchk {
                            let mut s = 0.0f64;
                            for (gb, vb) in gv_acc.iter().zip(scratch.v_win.iter()) {
                                s += gb * (vb[i] as f64);
                            }
                            let av = s.abs();
                            if av > res_v_peak {
                                res_v_peak = av;
                            }
                        }
                        if res_v_peak > 2.0 * v_lim {
                            for (b, gb) in gv_acc.iter_mut().enumerate() {
                                if !((b == 0 && cs.vel_ignore_low)
                                    || (b == N_BANDS - 1 && cs.vel_ignore_high))
                                {
                                    *gb = g_vel_min;
                                }
                            }
                        }
                    }
                    for b in 0..N_BANDS {
                        if gv_acc[b] < g_tgt[b] {
                            g_tgt[b] = gv_acc[b];
                            g_min_floor[b] = g_vel_min;
                            any_cut = true;
                        }
                    }
                } else {
                    cs.has_prev_v = false;
                }

                // 2) Displacement water-filling (cascaded on g_tgt)
                if trig_dsp {
                    let vfs_c = cs.volts_full_scale;
                    let xb0 = cs.hx_bq.b0;
                    let xb1 = cs.hx_bq.b1;
                    let xb2 = cs.hx_bq.b2;
                    let xa1 = cs.hx_bq.a1;
                    let xa2 = cs.hx_bq.a2;
                    let off = if cs.has_prev_x && ov_len > 0 { ov_len } else { 0 };
                    let n_xchk = off + n_mwin;

                    for b in 0..N_BANDS {
                        if off > 0 {
                            scratch.x_win[b][..off].copy_from_slice(&cs.prev_x_win[b][..off]);
                        }
                        let mut z1 = 0.0f64;
                        let mut z2 = 0.0f64;
                        for i in 0..n_uwin {
                            let vv = (scratch.u_win[b][i] as f64) * vfs_c;
                            let y = xb0 * vv + z1;
                            z1 = xb1 * vv - xa1 * y + z2;
                            z2 = xb2 * vv - xa2 * y;
                            if i >= pre {
                                scratch.x_win[b][off + (i - pre)] = y as f32;
                            }
                        }
                        if ov_len > 0 && n_mwin >= CHUNK_MAX {
                            cs.prev_x_win[b][..ov_len]
                                .copy_from_slice(&scratch.x_win[b][off + 144..off + 144 + ov_len]);
                        }
                    }
                    cs.has_prev_x = ov_len > 0 && max_x_win * g_slow_p > 0.85 * eff_disp;

                    let mut gx_acc = g_tgt;
                    for iter in 0..12 {
                        let mut worst_val = 0.0f64;
                        let mut worst_i = 0usize;
                        for i in 0..n_xchk {
                            let mut s = 0.0f64;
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
                        let mut s = 0.0f64;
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
                        let gd = waterfill_solve(&cb, &fixed_none, l_soft, &gmin_zero);
                        for (gb, &d) in gx_acc.iter_mut().zip(gd.iter()) {
                            *gb *= d;
                        }
                        any_cut = true;
                    }
                    for b in 0..N_BANDS {
                        if gx_acc[b] < g_tgt[b] {
                            g_tgt[b] = gx_acc[b];
                            g_min_floor[b] = 0.0;
                        }
                    }
                } else {
                    cs.has_prev_x = false;
                }

                // 3) SamplePeak water-filling over u_win[0..n_uwin] (cascaded on g_tgt)
                if trig_pk {
                    let mut gp_acc = g_tgt;
                    for _ in 0..12 {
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
                        for (gb, &d) in gp_acc.iter_mut().zip(gd.iter()) {
                            *gb *= d;
                        }
                        any_cut = true;
                    }
                    for b in 0..N_BANDS {
                        if gp_acc[b] < g_tgt[b] {
                            g_tgt[b] = gp_acc[b];
                            g_min_floor[b] = 0.0;
                        }
                    }
                }
            }

            cs.pending_need_analysis = need_analysis;
            cs.pending_pre_active = pre_active;
            cs.pending_any_cut = any_cut;
            cs.pending_g_tgt = g_tgt;
            cs.pending_g_min_floor = g_min_floor;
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
        //          with Apple min() precedence + hard peak clamp + non-finite guard.
        for c in 0..n_ch {
            let cs = &mut self.channels[c];
            let g_tgt = cs.pending_g_tgt;
            let g_min_floor = cs.pending_g_min_floor;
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
                        let t99 = (0.99 * g_tgt[b]).max(g_min_floor[b]);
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

        // Verify live closed-loop R_dc updates + reset_cold_rdc on LsmMechEngine directly
        let mut lsm = LsmMechEngine::new(&cfg, 48_000);
        let bv0_cold = lsm.channels[0].hv_bq.b0;
        lsm.update_closed_loop_rdc(0, 6.0);
        assert!(lsm.channels[0].hv_bq.b0 < bv0_cold);
        lsm.reset_cold_rdc(0);
        assert!((lsm.channels[0].hv_bq.b0 - bv0_cold).abs() < 1e-12);
    }
}
