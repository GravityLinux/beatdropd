// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room steady-state mechanical limiting & psychoacoustic velocity masking engine
//! for 352-sample lookahead (`lsm2`) speaker protection.
//!
//! Architecture (100% safe Rust, `#![forbid(unsafe_code)]`, zero RT heap allocations in
//! steady-state processing):
//! - Shared 640-pt real DFT (`DftZrop640`) 4-band overlap-save linear-phase filterbank +
//!   strict left-to-right Band 4 subtraction (`(((u_del - u0) - u1) - u2) - u3`), with
//!   320-tap direct FIR (`dotpr`) fallback for partial chunks (`n < 256`) and exact 3-chunk
//!   filterbank idle cooldown (`fb_idle_cnt`, warm `0.90` gate while `< 3`, `-96`-sample
//!   pre-bypass backfill shift on `fb_idle_cnt == 2`).
//! - 192-sample post-filterbank delay (`160` AttackTime + `32` SpeakerResponseLookAhead =
//!   exact `352`-sample total latency matching `bypass_buf[352]`).
//! - Float32-bilinear 3-tier vectorized TDF-II (`Biquad3Tier`) Thiele-Small velocity `H_v(z)`
//!   & displacement `H_x(z)` predictors with post-limiter output biquads (`hv_out_bq`,
//!   `hx_out_bq`) for exact ZIR + ZSR lookahead decomposition, supporting live closed-loop
//!   `R_dc(T)` updates and conservative cold-`R_dc` fallback.
//! - Unified Pass-1 + single shared Pass-2 (`-3 dB` releasing-band coupling + `KEEP_P1_REL`
//!   guard) iterative worst-peak water-filling solver (512 iterations) in
//!   `Displacement -> Velocity -> SamplePeak` cascade, with per-sample soft-knee `v_lim_win`
//!   (`0.95` knee) and `x_lim_win` (`0.99` knee) 192-sample delay lines + falling linear
//!   ramps, `MaxVelocityAttenuation` floor, and `VelocityIgnoreLowBand` /
//!   `VelocityIgnoreHighBand` post-solve exemption.
//! - Exact 0-ULP float32 160-sample raised-cosine attack ramp (`ramp_down_f32.mul_add(gs - gt, gt)`
//!   to `0.99f32 * (g_tgt as f32)`), 1-pole exponential release (`LowBandReleaseTime` on Band 0,
//!   `FastReleaseTime` on Bands 1..4), `-0.01 dB` release-to-unity & bypass deactivation snap,
//!   strict left-to-right non-FMA float32 5-band synthesis, and 0-ULP idle bypass with
//!   `-0.0 -> +0.0` canonicalization.
//! - Float32 psychoacoustic cross-channel velocity masking engine reusing the shared
//!   `DftZrop640`: 608-sample periodic Hann window zero-padded to 640, precomputed 321-bin
//!   `|H_tw(k*df)|^2 * vfs^2` (or flat `spl_offset_db` fallback), uniform bin scaling across
//!   all 321 bins, critical-band subband mean (`sve`) with top-2 drop, sorted linear-power
//!   median, smoothed `L2/L1` tonality penalty (`mask_r_smooth`), float32 `+3.0 / -12.0 dB`
//!   deadband hysteresis, 3-state adaptive attack, and multi-tweeter max pooling.
//! - Conservative `g_slow` (thermal + Class-D power-rail gain from `SafetyEngine`) applied
//!   per-sample with Apple `min()` precedence (no double-cutting thermal into mechanical),
//!   hard sample-peak clamp, and non-finite sanitization.

#![forbid(unsafe_code)]

use std::f64::consts::PI;

use crate::config::{DriverSafetySpec, SafetyConfig, VelocityMaskingSpec};
use crate::primitives::apple_libm::log10f;
use crate::primitives::vdsp_biquadm::Biquad3Tier;
use crate::primitives::vdsp_conv::dotpr;
use crate::primitives::vdsp_fft::DftZrop640;
use crate::primitives::vdsp_vec::{ctoz, sve, vsmul, ztoc, zvmul};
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
const TW_RING_LEN: usize = 2048;
const TW_RING_MASK: usize = TW_RING_LEN - 1;
const MASK_DFT_LEN: usize = 640;
const MASK_DFT_HALF: usize = MASK_DFT_LEN / 2;
const MASK_WIN_LEN: usize = 608;
const UWIN_MAX: usize = POST_DELAY + CHUNK_MAX; // 448
const WF_MAX_ITERS: usize = 512;
const PASS2_REL_THRESH: f64 = 0.707_945_784_384_137_9; // 10^(-3/20)
const SNAP_TH: f64 = 0.998_849_369_936_505_2; // 10^(-0.01/20)
const ZEROS_UWIN: [f32; UWIN_MAX] = [0.0f32; UWIN_MAX];

/// Per-channel telemetry returned from one `LsmMechEngine::process_subblock` call.
#[derive(Debug, Clone, Copy, Default)]
pub struct LsmChannelTelemetry {
    pub fast_gain: f64,
    pub vel_gain: f64,
    pub disp_gain: f64,
    pub peak_excursion_ratio: f64,
    pub peak_velocity_ratio: f64,
}

/// Bit-exact macOS ARM64 `vDSP_zvmags` (unit stride): 4-wide non-FMA vector lanes
/// `(re * re) + (im * im)` + scalar tail `re.mul_add(re, im * im)`.
#[inline]
fn zvmags(re: &[f32], im: &[f32], out: &mut [f32]) {
    let n = re.len().min(im.len()).min(out.len());
    let n4 = n & !3;
    for k in 0..n4 {
        let r = re[k];
        let i = im[k];
        out[k] = (r * r) + (i * i);
    }
    for k in n4..n {
        let r = re[k];
        let i = im[k];
        out[k] = r.mul_add(r, i * i);
    }
}

/// Scratch buffers for 640-pt float32 masking DFT (pre-allocated inside `LsmScratch`, zero RT allocs).
#[derive(Debug)]
struct MaskScratch {
    in_r: [f32; MASK_DFT_HALF],
    in_i: [f32; MASK_DFT_HALF],
    out_r: [f32; MASK_DFT_HALF],
    out_i: [f32; MASK_DFT_HALF],
    mag2: [f32; MASK_DFT_HALF + 1],
    sp: [f32; MASK_DFT_HALF + 1],
    sb_val: [f32; MASK_DFT_HALF],
}

impl MaskScratch {
    fn new() -> Self {
        Self {
            in_r: [0.0; MASK_DFT_HALF],
            in_i: [0.0; MASK_DFT_HALF],
            out_r: [0.0; MASK_DFT_HALF],
            out_i: [0.0; MASK_DFT_HALF],
            mag2: [0.0; MASK_DFT_HALF + 1],
            sp: [0.0; MASK_DFT_HALF + 1],
            sb_val: [0.0; MASK_DFT_HALF],
        }
    }
}

/// Psychoacoustic tweeter->woofer velocity masking detector (pre-allocated, zero RT allocs).
///
/// Implements the exact float32 640-pt Hann-windowed real DFT (`df = 75 Hz`, 608-sample
/// periodic Hann window zero-padded to 640), precomputed 321-bin `|H_tw(k*df)|^2 * vfs^2`,
/// uniform bin scaling across all 321 bins, critical-band subband mean (`sve`) with top-2
/// drop, exact sorted linear-power median, smoothed `L2/L1` tonality penalty (`mask_r_smooth`),
/// float32 `+3.0 / -12.0 dB` asymmetric deadband hysteresis, and 3-state adaptive attack.
#[derive(Debug)]
struct MaskingDetector {
    source_channel: usize,
    sample_rate_hz: f64,
    has_tweeter_ir: bool,
    tw_h2_unit: Box<[f32; MASK_DFT_HALF + 1]>,
    tw_h2: Box<[f32; MASK_DFT_HALF + 1]>,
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
    mask_e_db: f32,
    mask_e_hyst: f32,
    mask_e_fast: f32,
    mask_e_slow: f32,
    mask_e_smooth: f32,
    mask_r_smooth: f32,
    velocity_limits_m_s: [f64; 3],
    mask_energy_db: [f64; 4],
}

impl MaskingDetector {
    fn new(
        spec: &VelocityMaskingSpec,
        source_vfs: f64,
        fs: f64,
        dft_fb_fwd: &DftZrop640,
    ) -> Self {
        let has_tweeter_ir = !spec.tweeter_ir.is_empty();
        let mut tw_h2_unit = Box::new([0.0f32; MASK_DFT_HALF + 1]);
        let mut tw_h2 = Box::new([0.0f32; MASK_DFT_HALF + 1]);
        let df_m = fs / (MASK_DFT_LEN as f64);

        if has_tweeter_ir {
            // Precompute |H_tw(k*df)|^2 * vfs^2 from truncated TweeterResponse[0..639] via DftZrop640.
            // DftZrop640 output is 2*X -> scale by 0.25 * vfs^2 to recover |X|^2 * vfs^2.
            let mut ir_re = [0.0f32; MASK_DFT_HALF];
            let mut ir_im = [0.0f32; MASK_DFT_HALF];
            let mut h_re = [0.0f32; MASK_DFT_HALF];
            let mut h_im = [0.0f32; MASK_DFT_HALF];
            for k in 0..MASK_DFT_HALF {
                ir_re[k] = spec.tweeter_ir.get(2 * k).copied().unwrap_or(0.0);
                ir_im[k] = spec.tweeter_ir.get(2 * k + 1).copied().unwrap_or(0.0);
            }
            dft_fb_fwd.execute(&ir_re, &ir_im, &mut h_re, &mut h_im);

            tw_h2_unit[0] = h_re[0] * h_re[0];
            tw_h2_unit[MASK_DFT_HALF] = h_im[0] * h_im[0];
            zvmags(
                &h_re[1..MASK_DFT_HALF],
                &h_im[1..MASK_DFT_HALF],
                &mut tw_h2_unit[1..MASK_DFT_HALF],
            );

            let vfs_f = source_vfs as f32;
            let sc_h2 = 0.25_f32 * vfs_f * vfs_f;
            for k in 0..=MASK_DFT_HALF {
                tw_h2[k] = tw_h2_unit[k] * sc_h2;
            }
        } else {
            let flat_pa_per_fs = 20e-6_f64 * 10.0_f64.powf(spec.spl_offset_db / 20.0);
            let flat_h2 = (flat_pa_per_fs * flat_pa_per_fs) as f32;
            tw_h2_unit.fill(flat_h2);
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
            tw_h2_unit,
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
            mask_r_smooth: 1.0,
            velocity_limits_m_s: spec.velocity_limits_m_s,
            mask_energy_db: spec.mask_energy_db,
        }
    }

    fn update_tweeter_gain(&mut self, vfs: f64) {
        if self.has_tweeter_ir {
            let vfs_f = vfs as f32;
            let sc_h2 = 0.25_f32 * vfs_f * vfs_f;
            for k in 0..=MASK_DFT_HALF {
                self.tw_h2[k] = self.tw_h2_unit[k] * sc_h2;
            }
        }
    }

    fn process_source_block(
        &mut self,
        src: &[f32],
        dft640: &DftZrop640,
        hann640: &[f32; MASK_DFT_LEN],
        mask_hann_norm: f64,
        ms: &mut MaskScratch,
    ) {
        const HYST_DB: f32 = 12.0;
        const EPS_MED_P: f32 = 1.25e-21; // 5e-31 / 4e-10 -> -203.0 dB silence floor
        const GAIN_OFF_DB: f32 = 10.030_9; // 1.0 + 10*log10(8) = 11.0 - 10*log10(1.25)
        const MASK_FLOOR: f32 = -203.0;

        let n = src.len();
        let dt_chunk = (n as f64) / self.sample_rate_hz;
        let a_slow = if self.mask_attack_s > 1e-6 {
            (-dt_chunk / self.mask_attack_s).exp() as f32
        } else {
            0.0_f32
        };
        let a_fast = if self.mask_attack_fast_s > 1e-7 {
            (-dt_chunk / self.mask_attack_fast_s).exp() as f32
        } else {
            0.0_f32
        };
        let a_rel = if self.mask_release_s > 1e-6 {
            (-dt_chunk / self.mask_release_s).exp() as f32
        } else {
            0.0_f32
        };
        let rng = self.mask_attack_range_db.max(1.0) as f32;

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
        let mut got_signal = false;
        if self.tw_active_cnt > 0 {
            let base_in = self.tw_pos.wrapping_sub(MASK_WIN_LEN) & TW_RING_MASK;
            for k in 0..MASK_DFT_HALF {
                let p0 = 2 * k;
                let p1 = 2 * k + 1;
                ms.in_r[k] = if p0 < MASK_WIN_LEN {
                    self.tw_in_ring[(base_in + p0) & TW_RING_MASK] * hann640[p0]
                } else {
                    0.0
                };
                ms.in_i[k] = if p1 < MASK_WIN_LEN {
                    self.tw_in_ring[(base_in + p1) & TW_RING_MASK] * hann640[p1]
                } else {
                    0.0
                };
            }
            dft640.execute(&ms.in_r, &ms.in_i, &mut ms.out_r, &mut ms.out_i);

            // zrop output is 2*X -> |2*X|^2 = 4*|X|^2; uniform scale across all 321 bins (NO 0.5x on DC/Nyquist)
            let scale_pa = (2.0 / (4.0 * mask_hann_norm * 4e-10)) as f32;
            ms.mag2[0] = ms.out_r[0] * ms.out_r[0];
            ms.mag2[MASK_DFT_HALF] = ms.out_i[0] * ms.out_i[0];
            zvmags(
                &ms.out_r[1..MASK_DFT_HALF],
                &ms.out_i[1..MASK_DFT_HALF],
                &mut ms.mag2[1..MASK_DFT_HALF],
            );
            for k in 0..=MASK_DFT_HALF {
                ms.sp[k] = ms.mag2[k] * scale_pa * self.tw_h2[k];
            }
            let p_full = sve(&ms.sp);
            let mut l1_full = 0.0_f32;
            for &pk in &ms.sp {
                l1_full += pk.sqrt();
            }

            if p_full > 0.0 && self.mask_n_sb > 0 {
                got_signal = true;
                let n_sb = self.mask_n_sb;
                for s in 0..n_sb {
                    let k0 = self.mask_sb_lo[s];
                    let k1 = self.mask_sb_hi[s];
                    let acc = sve(&ms.sp[k0..k1]);
                    ms.sb_val[s] = acc / ((k1 - k0) as f32);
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
                    0.5_f32 * (ms.sb_val[n_sb / 2 - 1] + ms.sb_val[n_sb / 2])
                };
                let med_db = 10.0_f32 * log10f(med_p + EPS_MED_P);
                let r_inst =
                    ((MASK_DFT_HALF + 1) as f32).sqrt() * p_full.sqrt() / (l1_full + 3.4e-5_f32);
                let r_sm = 0.1_f32 * self.mask_r_smooth + 0.9_f32 * r_inst;
                self.mask_r_smooth = r_sm;
                let r_cl = r_sm.clamp(1.0, 5.0);
                v_inst = med_db + GAIN_OFF_DB - 4.0_f32 * r_cl;
            }
        }
        if !got_signal {
            self.mask_r_smooth *= 0.1_f32;
            let r_cl = self.mask_r_smooth.clamp(1.0, 5.0);
            v_inst = 10.0_f32 * log10f(EPS_MED_P) + GAIN_OFF_DB - 4.0_f32 * r_cl;
        }

        // 1) Zero-latency asymmetric deadband hysteresis (+3.0 dB up-jump, -12.0 dB down-track)
        let mut vh = self.mask_e_hyst;
        if v_inst > vh + 3.0_f32 {
            vh = v_inst;
        } else if v_inst < vh - HYST_DB {
            vh = v_inst + HYST_DB;
        }
        self.mask_e_hyst = vh;

        // 2) Update fast (symmetric LPF) & slow (asymmetric) references BEFORE output
        let ef = a_fast * self.mask_e_fast + (1.0_f32 - a_fast) * vh;
        let es = if vh > self.mask_e_slow {
            a_slow * self.mask_e_slow + (1.0_f32 - a_slow) * vh
        } else {
            a_rel * self.mask_e_slow + (1.0_f32 - a_rel) * vh
        };
        self.mask_e_fast = ef;
        self.mask_e_slow = es;

        // 3) Adaptive attack alpha lerp driven by (e_fast - e_slow) / MaskAttackRange
        let delta = ef - es;
        let u_atk = if delta > 0.0_f32 {
            (delta / rng).min(1.0_f32)
        } else {
            0.0_f32
        };
        let a_eff = a_slow + u_atk * (a_fast - a_slow);
        let eo = if vh > self.mask_e_smooth {
            a_eff * self.mask_e_smooth + (1.0_f32 - a_eff) * vh
        } else {
            a_rel * self.mask_e_smooth + (1.0_f32 - a_rel) * vh
        };
        self.mask_e_smooth = eo;
        self.mask_e_db = eo.max(-20.0_f32);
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

fn build_band_weights(band_centers_hz: [f64; N_BANDS], fs: f64) -> [[f64; N_BANDS]; FB_HALF + 1] {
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
    w
}

/// Build exact 320-tap unwindowed real IDFT raised-cosine 5-band linear-phase FIR kernels.
/// Guaranteed partition of unity: `sum_b h_band[b][lag + 159] == delta[lag]` (160-sample delay).
pub(crate) fn build_band_kernels(
    band_centers_hz: [f64; N_BANDS],
    fs: f64,
) -> [[f32; FB_TAPS]; N_BANDS] {
    let w = build_band_weights(band_centers_hz, fs);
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

type FbDftKernels = (
    Box<[[f32; MASK_DFT_HALF]; N_BANDS - 1]>,
    Box<[[f32; MASK_DFT_HALF]; N_BANDS - 1]>,
);

/// Precompute 640-pt real DFT (`DftZrop640`) frequency-domain filterbank kernels for bands `0..3`
/// centered at `c_h = 416` (`h640[256..415] = h320[160..319]`, `h640[416..575] = h320[0..159]`)
/// and scaled by `1.0 / (4.0 * 640.0)` via `vsmul`.
fn build_band_dft640_kernels(
    band_centers_hz: [f64; N_BANDS],
    fs: f64,
    dft_fb_fwd: &DftZrop640,
) -> FbDftKernels {
    let w = build_band_weights(band_centers_hz, fs);
    let mut h_band_re = Box::new([[0.0f32; MASK_DFT_HALF]; N_BANDS - 1]);
    let mut h_band_im = Box::new([[0.0f32; MASK_DFT_HALF]; N_BANDS - 1]);
    let inv640_sc = 1.0_f32 / (4.0_f32 * (MASK_DFT_LEN as f32));

    let mut h320 = [0.0f32; FB_LEN];
    let mut h640 = [0.0f32; MASK_DFT_LEN];
    let mut h_re = [0.0f32; MASK_DFT_HALF];
    let mut h_im = [0.0f32; MASK_DFT_HALF];
    let mut out_re = [0.0f32; MASK_DFT_HALF];
    let mut out_im = [0.0f32; MASK_DFT_HALF];

    for b in 0..(N_BANDS - 1) {
        for (n, slot) in h320.iter_mut().enumerate() {
            let nyq_sign = if (n & 1) != 0 { -1.0 } else { 1.0 };
            let mut s = w[0][b] + w[FB_HALF][b] * nyq_sign;
            for (k, wk) in w.iter().enumerate().take(FB_HALF).skip(1) {
                s += 2.0 * wk[b] * (2.0 * PI * (k as f64) * (n as f64) / (FB_LEN as f64)).cos();
            }
            *slot = (s / (FB_LEN as f64)) as f32;
        }

        h640.fill(0.0);
        h640[256..256 + FB_HALF].copy_from_slice(&h320[FB_HALF..FB_HALF * 2]);
        h640[416..416 + FB_HALF].copy_from_slice(&h320[..FB_HALF]);

        ctoz(&h640, &mut h_re, &mut h_im);
        dft_fb_fwd.execute(&h_re, &h_im, &mut out_re, &mut out_im);
        vsmul(&out_re, inv640_sc, &mut h_band_re[b]);
        vsmul(&out_im, inv640_sc, &mut h_band_im[b]);
    }

    (h_band_re, h_band_im)
}

/// Exact water-filling 5-band gain solver:
/// given contributions `c_in[0..5]` aligned with the sign of the peak and target ceiling `target_l`,
/// finds unique water level `C >= 0` so `sum_b min(c_b, C) == target_l` (over positive `c_b`).
fn waterfill_solve(c_in: &[f64; N_BANDS], target_l: f64) -> [f64; N_BANDS] {
    let mut g_out = [1.0f64; N_BANDS];
    let mut sum_all = 0.0f64;
    for &c in c_in {
        sum_all += c;
    }
    if sum_all <= target_l {
        return g_out;
    }

    let mut rem_l = target_l;
    let mut max_c = 0.0f64;
    let mut active = [false; N_BANDS];
    for b in 0..N_BANDS {
        if c_in[b] <= 0.0 {
            rem_l -= c_in[b];
        } else {
            active[b] = true;
            if c_in[b] > max_c {
                max_c = c_in[b];
            }
        }
    }

    if rem_l <= 0.0 {
        for b in 0..N_BANDS {
            if active[b] {
                g_out[b] = 0.0;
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
            val += if mid > c_in[b] { c_in[b] } else { mid };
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
        g_out[b] = (water / c_in[b]).clamp(0.0, 1.0);
    }
    g_out
}

/// Iterative worst-peak water-filling over lookahead window `[i0..i1)` with per-sample limit
/// profile `lim_win[i]` and ZIR offset `zir[i]`.
#[allow(clippy::too_many_arguments)]
fn solve_mech_window(
    zir: &[f64; UWIN_MAX],
    win: &[[f32; UWIN_MAX]; N_BANDS],
    lim_win: &[f64; UWIN_MAX],
    phys_lim_win: &[f64; UWIN_MAX],
    i0: usize,
    i1: usize,
    trig_th: f64,
    g: &mut [f64; N_BANDS],
) {
    // 1. Primary soft-knee pass matching macOS LSM amplitude-peak selection.
    //    Guard against lim_win[worst_i] == 0.0 (silence-to-burst pre-ringing on small chunks)
    //    by falling back to the true physical limit phys_lim_win[worst_i].
    for iter in 0..WF_MAX_ITERS {
        let mut worst_val = 0.0f64;
        let mut worst_i = i0;
        for i in i0..i1 {
            let mut s = zir[i];
            for (gb, wb) in g.iter().zip(win.iter()) {
                s += gb * (wb[i] as f64);
            }
            let av = s.abs();
            if av > worst_val {
                worst_val = av;
                worst_i = i;
            }
        }
        if worst_val == 0.0 {
            break;
        }
        let lim_i = if lim_win[worst_i] > 1e-12 {
            lim_win[worst_i]
        } else {
            phys_lim_win[worst_i].max(1e-12)
        };
        let worst_ratio = worst_val / lim_i;
        let stop_th = if iter == 0 { trig_th } else { 0.999_999 };
        if worst_ratio <= stop_th {
            break;
        }

        let mut s = zir[worst_i];
        for (gb, wb) in g.iter().zip(win.iter()) {
            s += gb * (wb[worst_i] as f64);
        }
        let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
        let mut cb = [0.0f64; N_BANDS];
        for ((cb_slot, &gb), wb) in cb.iter_mut().zip(g.iter()).zip(win.iter()) {
            *cb_slot = sgn * gb * (wb[worst_i] as f64);
        }
        let l_bands = (lim_i - sgn * zir[worst_i]).max(0.0);
        let gd = waterfill_solve(&cb, l_bands);

        let mut changed = false;
        for (gb, &d) in g.iter_mut().zip(gd.iter()) {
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

    // 2. Hard physical ratio backstop: across a falling masking limit ramp, a smaller
    //    amplitude on the unmasked side can violate |s[i]| / phys_lim[i] > 1 even when
    //    the max-|s| sample on the masked side is safe. Enforce <= 1.0x everywhere.
    for _ in 0..WF_MAX_ITERS {
        let mut worst_ratio = 0.0f64;
        let mut worst_i = i0;
        for i in i0..i1 {
            let mut s = zir[i];
            for (gb, wb) in g.iter().zip(win.iter()) {
                s += gb * (wb[i] as f64);
            }
            let r = s.abs() / phys_lim_win[i].max(1e-12);
            if r > worst_ratio {
                worst_ratio = r;
                worst_i = i;
            }
        }
        if worst_ratio <= 1.02 {
            break;
        }
        let mut s = zir[worst_i];
        for (gb, wb) in g.iter().zip(win.iter()) {
            s += gb * (wb[worst_i] as f64);
        }
        let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
        let mut cb = [0.0f64; N_BANDS];
        for ((cb_slot, &gb), wb) in cb.iter_mut().zip(g.iter()).zip(win.iter()) {
            *cb_slot = sgn * gb * (wb[worst_i] as f64);
        }
        let l_bands = (phys_lim_win[worst_i] - sgn * zir[worst_i]).max(0.0);
        let gd = waterfill_solve(&cb, l_bands);

        let mut changed = false;
        for (gb, &d) in g.iter_mut().zip(gd.iter()) {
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
}

fn solve_peak_window(
    u_win: &[[f32; UWIN_MAX]; N_BANDS],
    n_uwin: usize,
    eff_amp: f64,
    g: &mut [f64; N_BANDS],
) {
    for _ in 0..WF_MAX_ITERS {
        let mut worst_val = 0.0f64;
        let mut worst_i = 0usize;
        for i in 0..n_uwin {
            let mut s = 0.0f64;
            for (gb, ub) in g.iter().zip(u_win.iter()) {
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
        for (gb, ub) in g.iter().zip(u_win.iter()) {
            s += gb * (ub[worst_i] as f64);
        }
        let sgn = if s >= 0.0 { 1.0 } else { -1.0 };
        let mut cb = [0.0f64; N_BANDS];
        for ((cb_slot, &gb), ub) in cb.iter_mut().zip(g.iter()).zip(u_win.iter()) {
            *cb_slot = sgn * gb * (ub[worst_i] as f64);
        }
        let gd = waterfill_solve(&cb, eff_amp);

        let mut changed = false;
        for (gb, &d) in g.iter_mut().zip(gd.iter()) {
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
}

/// Unified `Displacement -> Velocity -> SamplePeak` cascade solver pass.
#[allow(clippy::too_many_arguments)]
fn run_mech_cascade(
    vel_ignore_low: bool,
    vel_ignore_high: bool,
    trig_dsp: bool,
    trig_vel: bool,
    trig_pk: bool,
    x_zir: &[f64; UWIN_MAX],
    x_win: &[[f32; UWIN_MAX]; N_BANDS],
    x_lim_win: &[f64; UWIN_MAX],
    x_phys_win: &[f64; UWIN_MAX],
    x_th: f64,
    v_zir: &[f64; UWIN_MAX],
    v_win: &[[f32; UWIN_MAX]; N_BANDS],
    v_lim_win: &[f64; UWIN_MAX],
    v_phys_win: &[f64; UWIN_MAX],
    v_start: usize,
    v_th: f64,
    g_vel_min: f64,
    u_win: &[[f32; UWIN_MAX]; N_BANDS],
    n_uwin: usize,
    eff_amp: f64,
    g: &mut [f64; N_BANDS],
) {
    if trig_dsp {
        solve_mech_window(x_zir, x_win, x_lim_win, x_phys_win, 0, n_uwin, x_th, g);
    }
    if trig_vel {
        let mut gv_tmp = *g;
        solve_mech_window(
            v_zir,
            v_win,
            v_lim_win,
            v_phys_win,
            v_start,
            n_uwin,
            v_th,
            &mut gv_tmp,
        );
        for b in 0..N_BANDS {
            if (b == 0 && vel_ignore_low) || (b == N_BANDS - 1 && vel_ignore_high) {
                // Keep Displacement cut on velocity-ignored band
            } else {
                if gv_tmp[b] < g_vel_min {
                    gv_tmp[b] = g[b].min(g_vel_min);
                }
                g[b] = g[b].min(gv_tmp[b]);
            }
        }
    }
    if trig_pk {
        solve_peak_window(u_win, n_uwin, eff_amp, g);
    }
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
struct FbDftScratch {
    in_re: [f32; MASK_DFT_HALF],
    in_im: [f32; MASK_DFT_HALF],
    x_re: [f32; MASK_DFT_HALF],
    x_im: [f32; MASK_DFT_HALF],
    y_re: [f32; MASK_DFT_HALF],
    y_im: [f32; MASK_DFT_HALF],
    o_re: [f32; MASK_DFT_HALF],
    o_im: [f32; MASK_DFT_HALF],
    tmp_band: [[f32; CHUNK_MAX]; N_BANDS],
}

impl FbDftScratch {
    fn new() -> Self {
        Self {
            in_re: [0.0; MASK_DFT_HALF],
            in_im: [0.0; MASK_DFT_HALF],
            x_re: [0.0; MASK_DFT_HALF],
            x_im: [0.0; MASK_DFT_HALF],
            y_re: [0.0; MASK_DFT_HALF],
            y_im: [0.0; MASK_DFT_HALF],
            o_re: [0.0; MASK_DFT_HALF],
            o_im: [0.0; MASK_DFT_HALF],
            tmp_band: [[0.0; CHUNK_MAX]; N_BANDS],
        }
    }
}

/// 640-pt real DFT (`DftZrop640`) 4-band overlap-save analysis + strict left-to-right
/// Band 4 subtraction (`(((u_del - u0) - u1) - u2) - u3`).
/// When `shift_96_pre_bypass` is true (`fb_idle_cnt == 2` idle wakeup backfill), samples
/// prior to `bypass_buf` (`p < 640 - 352 = 288`) read `-96` samples earlier.
#[allow(clippy::too_many_arguments)]
fn fb_dft640_block(
    dft_fb_fwd: &DftZrop640,
    dft_fb_inv: &DftZrop640,
    u_ring: &[f32; RING_LEN],
    h_band_re: &[[f32; MASK_DFT_HALF]; N_BANDS - 1],
    h_band_im: &[[f32; MASK_DFT_HALF]; N_BANDS - 1],
    start_ring: usize,
    shift_96_pre_bypass: bool,
    fb: &mut FbDftScratch,
) {
    let base = start_ring.wrapping_sub(384) & RING_MASK;
    if !shift_96_pre_bypass {
        for k in 0..MASK_DFT_HALF {
            fb.in_re[k] = u_ring[(base + 2 * k) & RING_MASK];
            fb.in_im[k] = u_ring[(base + 2 * k + 1) & RING_MASK];
        }
    } else {
        const CUT_POINT: usize = MASK_DFT_LEN - LSM_TOTAL_DELAY; // 640 - 352 = 288
        for k in 0..MASK_DFT_HALF {
            let p0 = 2 * k;
            let p1 = 2 * k + 1;
            let idx0 = if p0 < CUT_POINT {
                base.wrapping_add(p0).wrapping_sub(96) & RING_MASK
            } else {
                (base + p0) & RING_MASK
            };
            let idx1 = if p1 < CUT_POINT {
                base.wrapping_add(p1).wrapping_sub(96) & RING_MASK
            } else {
                (base + p1) & RING_MASK
            };
            fb.in_re[k] = u_ring[idx0];
            fb.in_im[k] = u_ring[idx1];
        }
    }

    dft_fb_fwd.execute(&fb.in_re, &fb.in_im, &mut fb.x_re, &mut fb.x_im);

    for b in 0..(N_BANDS - 1) {
        fb.y_re[0] = fb.x_re[0] * h_band_re[b][0];
        fb.y_im[0] = fb.x_im[0] * h_band_im[b][0];
        zvmul(
            &fb.x_re[1..MASK_DFT_HALF],
            &fb.x_im[1..MASK_DFT_HALF],
            &h_band_re[b][1..MASK_DFT_HALF],
            &h_band_im[b][1..MASK_DFT_HALF],
            &mut fb.y_re[1..MASK_DFT_HALF],
            &mut fb.y_im[1..MASK_DFT_HALF],
            false,
        );
        dft_fb_inv.execute(&fb.y_re, &fb.y_im, &mut fb.o_re, &mut fb.o_im);
        ztoc(
            &fb.o_re[..CHUNK_MAX / 2],
            &fb.o_im[..CHUNK_MAX / 2],
            &mut fb.tmp_band[b],
        );
    }

    for i in 0..CHUNK_MAX {
        let ud = u_ring[start_ring.wrapping_add(i).wrapping_sub(FB_HALF) & RING_MASK];
        fb.tmp_band[4][i] =
            (((ud - fb.tmp_band[0][i]) - fb.tmp_band[1][i]) - fb.tmp_band[2][i])
                - fb.tmp_band[3][i];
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

    // 5-band 320-tap FIR kernels (fallback for partial chunks n < 256)
    h_band: [[f32; FB_TAPS]; N_BANDS],
    // 640-pt real DFT (zrop) frequency-domain filterbank kernels for bands 0..3
    h_band_re: Box<[[f32; MASK_DFT_HALF]; N_BANDS - 1]>,
    h_band_im: Box<[[f32; MASK_DFT_HALF]; N_BANDS - 1]>,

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

    // Float32-bilinear 3-tier TDF-II Thiele-Small velocity & displacement predictors
    hv_bq: Biquad3Tier,
    hx_bq: Biquad3Tier,
    // Post-limiter actual-output state for exact ZIR + ZSR lookahead decomposition
    hv_out_bq: Biquad3Tier,
    hx_out_bq: Biquad3Tier,

    // Optional cross-channel psychoacoustic masking detector
    masker: Option<MaskingDetector>,

    // Previous chunk's soft velocity/displacement limits and 192-sample delayed limit profiles
    v_lim_prev: f64,
    v_lim_delay: [f64; POST_DELAY],
    v_phys_delay: [f64; POST_DELAY],
    x_lim_prev: f64,
    x_lim_delay: [f64; POST_DELAY],

    // Per-band smoothed gain state
    g_cur: [f64; N_BANDS],
    g_ramp_start: [f64; N_BANDS],
    g_ramp_target: [f64; N_BANDS],
    ramp_pos: [isize; N_BANDS],
    active_mech: bool,
    // 3-chunk filterbank idle cooldown counter (0=warm, 4=cold)
    fb_idle_cnt: u8,

    // Per-chunk scratch (pre-allocated)
    u_band: Box<[[f32; CHUNK_MAX]; N_BANDS]>,
    bypass_out: Box<[f32; CHUNK_MAX]>,
    pending_need_analysis: bool,
    pending_pre_active: bool,
    pending_any_cut: bool,
    pending_fb_warm_trig: bool,
    pending_g_tgt: [f64; N_BANDS],
    pending_telem: LsmChannelTelemetry,
}

impl LsmMechChannel {
    fn new(
        spec: &DriverSafetySpec,
        all_drivers: &[DriverSafetySpec],
        sample_rate_hz: u32,
        dft_fb_fwd: &DftZrop640,
    ) -> Self {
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
        let eff_disp = spec.mechanical.x_max_m;
        let g_vel_min = 10.0_f64.powf(-spec.mechanical.max_velocity_attenuation_db.abs() / 20.0);
        let band_centers = spec
            .mechanical
            .band_centers_hz
            .unwrap_or_else(|| derive_band_centers(spec.mechanical.velocity_band_hz));
        let h_band = build_band_kernels(band_centers, fs);
        let (h_band_re, h_band_im) = build_band_dft640_kernels(band_centers, fs, dft_fb_fwd);

        let masker = spec.mechanical.velocity_masking.as_ref().map(|m| {
            let src_idx = m.source_channel.min(all_drivers.len().saturating_sub(1));
            let src_vfs = all_drivers
                .get(src_idx)
                .map(|d| d.amp.volts_full_scale)
                .unwrap_or(spec.amp.volts_full_scale);
            MaskingDetector::new(m, src_vfs, fs, dft_fb_fwd)
        });

        let init_v_lim = masker
            .as_ref()
            .map(|m| m.velocity_limits_m_s[0])
            .unwrap_or(spec.mechanical.velocity_limit_m_s);

        let zero_bq = Biquad3Tier::new(0.0, 0.0, 0.0, 0.0, 0.0);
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
            eff_disp_limit: eff_disp,
            vel_limit_base: spec.mechanical.velocity_limit_m_s,
            g_vel_min,
            control_sample_peak: spec.mechanical.control_sample_peak,
            control_displacement: spec.mechanical.control_displacement,
            control_velocity: spec.mechanical.control_velocity
                && spec.mechanical.velocity_limit_m_s > 0.0,
            vel_ignore_low: spec.mechanical.velocity_ignore_low_band,
            vel_ignore_high: spec.mechanical.velocity_ignore_high_band,
            h_band,
            h_band_re,
            h_band_im,
            u_ring: Box::new([0.0f32; RING_LEN]),
            v_ring: Box::new([0.0f32; RING_LEN]),
            x_ring: Box::new([0.0f32; RING_LEN]),
            ring_pos: 0,
            bypass_buf: Box::new([0.0f32; LSM_TOTAL_DELAY]),
            bypass_pos: 0,
            band_delay: Box::new([[0.0f32; DELAY_RING]; N_BANDS]),
            band_delay_pos: 0,
            hv_bq: zero_bq.clone(),
            hx_bq: zero_bq.clone(),
            hv_out_bq: zero_bq.clone(),
            hx_out_bq: zero_bq,
            masker,
            v_lim_prev: 0.0,
            v_lim_delay: [init_v_lim; POST_DELAY],
            v_phys_delay: [init_v_lim; POST_DELAY],
            x_lim_prev: 0.0,
            x_lim_delay: [eff_disp; POST_DELAY],
            g_cur: [1.0; N_BANDS],
            g_ramp_start: [1.0; N_BANDS],
            g_ramp_target: [1.0; N_BANDS],
            ramp_pos: [-1; N_BANDS],
            active_mech: false,
            fb_idle_cnt: 4,
            u_band: Box::new([[0.0f32; CHUNK_MAX]; N_BANDS]),
            bypass_out: Box::new([0.0f32; CHUNK_MAX]),
            pending_need_analysis: false,
            pending_pre_active: false,
            pending_any_cut: false,
            pending_fb_warm_trig: false,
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

    /// Build exact float32-bilinear 3-tier TDF-II Thiele-Small `H_v(z)` and `H_x(z)` with
    /// `volts_full_scale as f32` folded into `b0/b1/b2`.
    fn recompute_ts_biquads(&mut self, r_dc: f64) {
        let rdc = r_dc as f32;
        let bl = self.bl_tm as f32;
        let mms = self.mms_kg as f32;
        let rms = self.rms_kg_per_s as f32;
        let kms = self.kms_n_per_m as f32;
        let vfs = self.volts_full_scale as f32;

        let g0 = bl / (rdc * mms);
        let d1 = (rms + (bl * bl) / rdc) / mms;
        let w0_sq = kms / mms;

        let k = 2.0_f32 * (self.sample_rate_hz as f32);
        let k2 = k * k;
        let a0 = k2 + d1 * k + w0_sq;
        let a1 = (2.0_f32 * (w0_sq - k2)) / a0;
        let a2 = (k2 - d1 * k + w0_sq) / a0;

        let bv0 = ((g0 * k) / a0) * vfs;
        let bx0 = (g0 / a0) * vfs;

        self.rdc_ohms = r_dc;
        self.hv_bq.set_coeffs_keep_state(bv0, 0.0, -bv0, a1, a2);
        self.hv_out_bq.set_coeffs_keep_state(bv0, 0.0, -bv0, a1, a2);
        self.hx_bq
            .set_coeffs_keep_state(bx0, 2.0_f32 * bx0, bx0, a1, a2);
        self.hx_out_bq
            .set_coeffs_keep_state(bx0, 2.0_f32 * bx0, bx0, a1, a2);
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
    u_tmp: [f32; CHUNK_MAX],
    v_tmp: [f32; CHUNK_MAX],
    x_tmp: [f32; CHUNK_MAX],
    u_win: [[f32; UWIN_MAX]; N_BANDS],
    v_win: [[f32; UWIN_MAX]; N_BANDS],
    x_win: [[f32; UWIN_MAX]; N_BANDS],
    zir_f: [f32; UWIN_MAX],
    v_zir: [f64; UWIN_MAX],
    x_zir: [f64; UWIN_MAX],
    v_lim_win: [f64; UWIN_MAX],
    v_phys_win: [f64; UWIN_MAX],
    x_lim_win: [f64; UWIN_MAX],
    x_phys_win: [f64; UWIN_MAX],
    fb: FbDftScratch,
    mask: MaskScratch,
}

/// Multi-channel `lsm2` 5-band mechanical limiting & psychoacoustic masking engine.
#[derive(Debug)]
pub struct LsmMechEngine {
    channels: Vec<LsmMechChannel>,
    ramp_down_f32: [f32; ATTACK_LEN],
    alpha_rel_fast: f64,
    alpha_rel_low: f64,
    dft_fb_fwd: DftZrop640,
    dft_fb_inv: DftZrop640,
    hann640: [f32; MASK_DFT_LEN],
    mask_hann_norm: f64,
    scratch: Box<LsmScratch>,
}

impl LsmMechEngine {
    pub fn new(config: &SafetyConfig, sample_rate_hz: u32) -> Self {
        let fs = sample_rate_hz as f64;
        let mut ramp_down_f32 = [0.0f32; ATTACK_LEN];
        for (k, slot) in ramp_down_f32.iter_mut().enumerate() {
            *slot = (0.5 * (1.0 + (PI * ((k + 1) as f64) / (ATTACK_LEN as f64)).cos())) as f32;
        }

        let ln100 = 100.0_f64.ln();
        let fast_rel_ms = config.fast_release_ms.max(0.1);
        let low_rel_ms = config.fast_release_ms.clamp(0.1, 100.0);
        let alpha_rel_fast = (1.0 - ln100 / (fast_rel_ms * 1e-3 * fs)).max(0.0);
        let alpha_rel_low = (1.0 - ln100 / (low_rel_ms * 1e-3 * fs)).max(0.0);

        let dft_fb_fwd = DftZrop640::new_forward();
        let dft_fb_inv = DftZrop640::new_inverse();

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
            .map(|d| LsmMechChannel::new(d, &config.drivers, sample_rate_hz, &dft_fb_fwd))
            .collect();

        Self {
            channels,
            ramp_down_f32,
            alpha_rel_fast,
            alpha_rel_low,
            dft_fb_fwd,
            dft_fb_inv,
            hann640,
            mask_hann_norm,
            scratch: Box::new(LsmScratch {
                u_tmp: [0.0f32; CHUNK_MAX],
                v_tmp: [0.0f32; CHUNK_MAX],
                x_tmp: [0.0f32; CHUNK_MAX],
                u_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                v_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                x_win: [[0.0f32; UWIN_MAX]; N_BANDS],
                zir_f: [0.0f32; UWIN_MAX],
                v_zir: [0.0f64; UWIN_MAX],
                x_zir: [0.0f64; UWIN_MAX],
                v_lim_win: [0.0f64; UWIN_MAX],
                v_phys_win: [0.0f64; UWIN_MAX],
                x_lim_win: [0.0f64; UWIN_MAX],
                x_phys_win: [0.0f64; UWIN_MAX],
                fb: FbDftScratch::new(),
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
        if let Some(ch) = self.channels.get_mut(ch_idx)
            && (ch.volts_full_scale - vfs).abs() > 1e-6
        {
            ch.volts_full_scale = vfs;
            let r_dc = ch.rdc_ohms;
            ch.recompute_ts_biquads(r_dc);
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
        let scratch = &mut *self.scratch;

        // Step A: Advance bypass delay, ring buffers, float32-bilinear 3-tier TS predictors,
        //         and cross-channel masking detectors BEFORE overwriting any channel's audio.
        for c in 0..n_ch {
            let cs = &mut self.channels[c];
            let in_slice = &audio[c][offset..offset + n];

            for (i, &raw) in in_slice.iter().enumerate() {
                scratch.u_tmp[i] = if raw.is_finite() { raw } else { 0.0 };
            }

            if cs.control_velocity {
                cs.hv_bq
                    .process(&scratch.u_tmp[..n], &mut scratch.v_tmp[..n]);
            }
            if cs.control_displacement {
                cs.hx_bq
                    .process(&scratch.u_tmp[..n], &mut scratch.x_tmp[..n]);
            }

            for i in 0..n {
                let u = scratch.u_tmp[i];

                // Exact 352-sample bypass delay line
                cs.bypass_out[i] = cs.bypass_buf[cs.bypass_pos];
                cs.bypass_buf[cs.bypass_pos] = u;
                cs.bypass_pos += 1;
                if cs.bypass_pos == LSM_TOTAL_DELAY {
                    cs.bypass_pos = 0;
                }

                // Write u, v, x into analysis rings
                cs.u_ring[cs.ring_pos] = u;
                if cs.control_velocity {
                    cs.v_ring[cs.ring_pos] = scratch.v_tmp[i];
                }
                if cs.control_displacement {
                    cs.x_ring[cs.ring_pos] = scratch.x_tmp[i];
                }
                cs.ring_pos = (cs.ring_pos + 1) & RING_MASK;
            }

            if let Some(masker) = &mut cs.masker {
                let src_idx = masker.source_channel.min(n_ch - 1);
                let src_slice = &audio[src_idx][offset..offset + n];
                masker.process_source_block(
                    src_slice,
                    &self.dft_fb_fwd,
                    &self.hann640,
                    self.mask_hann_norm,
                    &mut scratch.mask,
                );
            }
        }

        // Multi-tweeter max(E_mask) combination across all active tweeter maskers
        // (exact match to Apple's cross-channel max over bandwidth==2 channels, while also
        // working cleanly for 2ch woofer+tweeter setups with a single masker).
        let mut max_mask_e_db = -200.0_f64;
        for cs in &self.channels {
            if let Some(masker) = &cs.masker {
                let e_db = masker.mask_e_db as f64;
                if e_db > max_mask_e_db {
                    max_mask_e_db = e_db;
                }
            }
        }

        // Step B1: Per-channel mechanical peak pre-check, 640-pt overlap-save 5-band analysis
        //          (with 320-tap FIR fallback for n < 256), exact ZIR + ZSR lookahead, and
        //          unified Pass-1 + shared Pass-2 Disp -> Vel -> SamplePeak water-filling.
        let mut any_fast_linked = false;
        let alpha_rel_fast = self.alpha_rel_fast;
        let alpha_rel_low = self.alpha_rel_low;
        let dft_fb_fwd = &self.dft_fb_fwd;
        let dft_fb_inv = &self.dft_fb_inv;
        let use_dft640_fb = n == CHUNK_MAX;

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

            // Quick peak pre-check over latency-aligned analysis window [0 .. POST_DELAY + n)
            let n_uwin = POST_DELAY + n;
            let mut max_u_win = 0.0f64;
            let mut max_v_full = 0.0f64;
            let mut max_x_full = 0.0f64;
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
                if cs.control_displacement {
                    let ax = (cs.x_ring[center_idx] as f64).abs();
                    if ax > max_x_full {
                        max_x_full = ax;
                    }
                }
            }

            // Per-sample soft-knee velocity limit profile + 192-sample delay + falling linear ramp
            scratch.v_lim_win[..POST_DELAY].copy_from_slice(&cs.v_lim_delay);
            scratch.v_phys_win[..POST_DELAY].copy_from_slice(&cs.v_phys_delay);
            scratch.v_phys_win[POST_DELAY..n_uwin].fill(v_lim_raw);
            let v_lim_next_prev = if cs.control_velocity {
                let x_pk = max_v_full / v_lim_raw.max(1e-12);
                let v_lim_soft = if x_pk > 0.95 {
                    v_lim_raw * (1.0 - 0.05 * (-20.0 * (x_pk - 0.95)).exp())
                } else {
                    max_v_full
                };
                if v_lim_soft < cs.v_lim_prev {
                    for i in 0..n {
                        let frac = ((i + 1) as f64) / (n as f64);
                        scratch.v_lim_win[POST_DELAY + i] =
                            cs.v_lim_prev + frac * (v_lim_soft - cs.v_lim_prev);
                    }
                } else {
                    scratch.v_lim_win[POST_DELAY..n_uwin].fill(v_lim_soft);
                }
                v_lim_soft
            } else {
                scratch.v_lim_win[POST_DELAY..n_uwin].fill(v_lim_raw);
                v_lim_raw
            };

            // Per-sample soft-knee displacement limit profile + 192-sample delay + falling linear ramp
            scratch.x_lim_win[..POST_DELAY].copy_from_slice(&cs.x_lim_delay);
            scratch.x_phys_win[..n_uwin].fill(eff_disp);
            let x_lim_next_prev = if cs.control_displacement {
                let x_pk = max_x_full / eff_disp.max(1e-12);
                let x_lim_soft = if x_pk > 0.99 {
                    eff_disp * (1.0 - 0.01 * (-100.0 * (x_pk - 0.99)).exp())
                } else {
                    max_x_full
                };
                if x_lim_soft < cs.x_lim_prev {
                    for i in 0..n {
                        let frac = ((i + 1) as f64) / (n as f64);
                        scratch.x_lim_win[POST_DELAY + i] =
                            cs.x_lim_prev + frac * (x_lim_soft - cs.x_lim_prev);
                    }
                } else {
                    scratch.x_lim_win[POST_DELAY..n_uwin].fill(x_lim_soft);
                }
                x_lim_soft
            } else {
                scratch.x_lim_win[POST_DELAY..n_uwin].fill(eff_disp);
                eff_disp
            };

            let eff_max_u = max_u_win * g_slow_p;
            let eff_max_v = max_v_full * g_slow_p;
            let eff_max_x = max_x_full * g_slow_p;

            let peak_x_ratio = if eff_disp > 0.0 {
                eff_max_x / eff_disp
            } else {
                0.0
            };
            let peak_v_ratio = if cs.control_velocity && v_lim_raw.is_finite() && v_lim_raw > 0.0 {
                eff_max_v / v_lim_raw
            } else {
                0.0
            };
            cs.pending_telem.peak_excursion_ratio = peak_x_ratio;
            cs.pending_telem.peak_velocity_ratio = peak_v_ratio;

            // Mechanical triggers see post-slow-gain drive (Apple min() precedence: if g_slow
            // already keeps peaks below limit, mechanical limiter does not wake up unnecessarily).
            let pre_active = cs.active_mech;
            let warm_gate = pre_active || (cs.fb_idle_cnt < 3);
            let v_gate = if !warm_gate { 0.9790123 } else { 0.90 };
            let x_gate = if !pre_active { 0.9957819 } else { 0.90 };
            let trig_pk = cs.control_sample_peak && (eff_max_u > eff_amp);
            let trig_vel = cs.control_velocity && (eff_max_v > v_gate * v_lim_raw);
            let trig_dsp = cs.control_displacement && (eff_max_x > x_gate * eff_disp);
            let need_analysis = pre_active || trig_pk || trig_vel || trig_dsp;

            cs.pending_fb_warm_trig = (cs.control_velocity && eff_max_v > 0.95 * v_lim_raw)
                || (cs.control_displacement && eff_max_x > 0.99 * eff_disp)
                || trig_pk;

            let mut g_tgt = [1.0f64; N_BANDS];
            let mut any_cut = false;

            if need_analysis {
                // Backfill last POST_DELAY=192 samples into band_delay when waking up from idle
                if !pre_active {
                    if use_dft640_fb {
                        fb_dft640_block(
                            dft_fb_fwd,
                            dft_fb_inv,
                            &cs.u_ring,
                            &cs.h_band_re,
                            &cs.h_band_im,
                            start_ring.wrapping_sub(CHUNK_MAX) & RING_MASK,
                            cs.fb_idle_cnt == 2,
                            &mut scratch.fb,
                        );
                        for k in (1..=POST_DELAY).rev() {
                            let dst = cs.band_delay_pos.wrapping_sub(k) & DELAY_MASK;
                            for b in 0..N_BANDS {
                                cs.band_delay[b][dst] = scratch.fb.tmp_band[b][CHUNK_MAX - k];
                            }
                        }
                    } else {
                        for k in (1..=POST_DELAY).rev() {
                            let newest_hist = start_ring.wrapping_sub(k) & RING_MASK;
                            let dst = cs.band_delay_pos.wrapping_sub(k) & DELAY_MASK;
                            for b in 0..N_BANDS {
                                cs.band_delay[b][dst] =
                                    fir_ring_dot(&cs.u_ring, newest_hist, &cs.h_band[b]);
                            }
                        }
                    }
                }

                // Assemble unified lookahead window u_win[b][0..POST_DELAY + n)
                for b in 0..N_BANDS {
                    for k in 0..POST_DELAY {
                        let hidx = cs.band_delay_pos.wrapping_sub(POST_DELAY - k) & DELAY_MASK;
                        scratch.u_win[b][k] = cs.band_delay[b][hidx];
                    }
                }
                if use_dft640_fb {
                    fb_dft640_block(
                        dft_fb_fwd,
                        dft_fb_inv,
                        &cs.u_ring,
                        &cs.h_band_re,
                        &cs.h_band_im,
                        start_ring,
                        false,
                        &mut scratch.fb,
                    );
                    for b in 0..N_BANDS {
                        cs.u_band[b][..n].copy_from_slice(&scratch.fb.tmp_band[b][..n]);
                        scratch.u_win[b][POST_DELAY..n_uwin]
                            .copy_from_slice(&scratch.fb.tmp_band[b][..n]);
                    }
                } else {
                    for i in 0..n {
                        let newest = start_ring.wrapping_add(i) & RING_MASK;
                        for b in 0..N_BANDS {
                            let ub = fir_ring_dot(&cs.u_ring, newest, &cs.h_band[b]);
                            cs.u_band[b][i] = ub;
                            scratch.u_win[b][POST_DELAY + i] = ub;
                        }
                    }
                }

                // Exact ZIR + ZSR velocity & displacement decomposition via Biquad3Tier
                let v_start = if n_uwin > 48 { 48 } else { 0 };
                if trig_vel {
                    let mut zq = cs.hv_out_bq.clone();
                    zq.process(&ZEROS_UWIN[..n_uwin], &mut scratch.zir_f[..n_uwin]);
                    for i in 0..n_uwin {
                        scratch.v_zir[i] = if i < FB_HALF {
                            scratch.zir_f[i] as f64
                        } else {
                            0.0
                        };
                    }
                    for b in 0..N_BANDS {
                        let mut bq_b = cs.hv_bq.clone();
                        bq_b.reset();
                        bq_b.process(&scratch.u_win[b][..n_uwin], &mut scratch.v_win[b][..n_uwin]);
                    }
                }
                if trig_dsp {
                    let mut zq = cs.hx_out_bq.clone();
                    zq.process(&ZEROS_UWIN[..n_uwin], &mut scratch.zir_f[..n_uwin]);
                    for i in 0..n_uwin {
                        scratch.x_zir[i] = if i < FB_HALF {
                            scratch.zir_f[i] as f64
                        } else {
                            0.0
                        };
                    }
                    for b in 0..N_BANDS {
                        let mut bq_b = cs.hx_bq.clone();
                        bq_b.reset();
                        bq_b.process(&scratch.u_win[b][..n_uwin], &mut scratch.x_win[b][..n_uwin]);
                    }
                }

                // Unified Pass-1 + single shared Pass-2 across Disp -> Vel -> SamplePeak
                let v_th = if max_v_full <= 0.975 * v_lim_raw {
                    1.0 / 0.99
                } else {
                    0.999_999
                };
                let x_th = if max_x_full <= 0.99 * eff_disp {
                    1.0 / 0.99
                } else {
                    0.999_999
                };

                let mut g_p1 = [1.0f64; N_BANDS];
                run_mech_cascade(
                    cs.vel_ignore_low,
                    cs.vel_ignore_high,
                    trig_dsp,
                    trig_vel,
                    trig_pk,
                    &scratch.x_zir,
                    &scratch.x_win,
                    &scratch.x_lim_win,
                    &scratch.x_phys_win,
                    x_th,
                    &scratch.v_zir,
                    &scratch.v_win,
                    &scratch.v_lim_win,
                    &scratch.v_phys_win,
                    v_start,
                    v_th,
                    g_vel_min,
                    &scratch.u_win,
                    n_uwin,
                    eff_amp,
                    &mut g_p1,
                );

                let mut is_rel = [false; N_BANDS];
                let mut g_rel_cap = [1.0f64; N_BANDS];
                let mut n_fix = 0usize;
                for b in 0..N_BANDS {
                    if cs.g_cur[b] < PASS2_REL_THRESH * g_p1[b] {
                        let al = if b == 0 {
                            alpha_rel_low
                        } else {
                            alpha_rel_fast
                        };
                        let al_n = al.powf(n as f64);
                        g_rel_cap[b] = g_p1[b] - al_n * (g_p1[b] - cs.g_cur[b]);
                        is_rel[b] = true;
                        n_fix += 1;
                    }
                }
                if n_fix > 0 {
                    let mut g2_fin = g_rel_cap;
                    run_mech_cascade(
                        cs.vel_ignore_low,
                        cs.vel_ignore_high,
                        trig_dsp,
                        trig_vel,
                        trig_pk,
                        &scratch.x_zir,
                        &scratch.x_win,
                        &scratch.x_lim_win,
                        &scratch.x_phys_win,
                        x_th,
                        &scratch.v_zir,
                        &scratch.v_win,
                        &scratch.v_lim_win,
                        &scratch.v_phys_win,
                        v_start,
                        v_th,
                        g_vel_min,
                        &scratch.u_win,
                        n_uwin,
                        eff_amp,
                        &mut g2_fin,
                    );
                    for b in 0..N_BANDS {
                        let g2 = g2_fin[b];
                        // KEEP_P1_REL guard
                        if !is_rel[b] && g2 >= 1.0 - 1e-8 && cs.g_cur[b] < g_p1[b] {
                            continue;
                        }
                        if !is_rel[b] || g2 < g_rel_cap[b] - 1e-8 {
                            g_p1[b] = g2;
                        }
                    }
                }

                for b in 0..N_BANDS {
                    g_tgt[b] = g_p1[b];
                    if g_tgt[b] < 1.0 {
                        any_cut = true;
                    }
                }
            }

            // Advance per-sample soft-knee and physical v_lim / x_lim delay lines
            cs.v_lim_prev = v_lim_next_prev;
            cs.v_lim_delay
                .copy_from_slice(&scratch.v_lim_win[n..n + POST_DELAY]);
            cs.v_phys_delay
                .copy_from_slice(&scratch.v_phys_win[n..n + POST_DELAY]);
            cs.x_lim_prev = x_lim_next_prev;
            cs.x_lim_delay
                .copy_from_slice(&scratch.x_lim_win[n..n + POST_DELAY]);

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
                            if use_dft640_fb {
                                fb_dft640_block(
                                    dft_fb_fwd,
                                    dft_fb_inv,
                                    &cs.u_ring,
                                    &cs.h_band_re,
                                    &cs.h_band_im,
                                    start_ring.wrapping_sub(CHUNK_MAX) & RING_MASK,
                                    cs.fb_idle_cnt == 2,
                                    &mut scratch.fb,
                                );
                                for k in (1..=POST_DELAY).rev() {
                                    let dst = cs.band_delay_pos.wrapping_sub(k) & DELAY_MASK;
                                    for b in 0..N_BANDS {
                                        cs.band_delay[b][dst] =
                                            scratch.fb.tmp_band[b][CHUNK_MAX - k];
                                    }
                                }
                            } else {
                                for k in (1..=POST_DELAY).rev() {
                                    let newest_hist = start_ring.wrapping_sub(k) & RING_MASK;
                                    let dst = cs.band_delay_pos.wrapping_sub(k) & DELAY_MASK;
                                    for b in 0..N_BANDS {
                                        cs.band_delay[b][dst] =
                                            fir_ring_dot(&cs.u_ring, newest_hist, &cs.h_band[b]);
                                    }
                                }
                            }
                        }
                        if use_dft640_fb {
                            fb_dft640_block(
                                dft_fb_fwd,
                                dft_fb_inv,
                                &cs.u_ring,
                                &cs.h_band_re,
                                &cs.h_band_im,
                                start_ring,
                                false,
                                &mut scratch.fb,
                            );
                            for b in 0..N_BANDS {
                                cs.u_band[b][..n].copy_from_slice(&scratch.fb.tmp_band[b][..n]);
                            }
                        } else {
                            for i in 0..n {
                                let newest = start_ring.wrapping_add(i) & RING_MASK;
                                for b in 0..N_BANDS {
                                    cs.u_band[b][i] =
                                        fir_ring_dot(&cs.u_ring, newest, &cs.h_band[b]);
                                }
                            }
                        }
                        cs.pending_need_analysis = true;
                    }
                }
            }
        }

        // Step B2: Synthesize exact 0-ULP float32 5-band output (or 0-ULP idle bypass),
        //          apply per-sample g_slow with Apple min() precedence + hard peak clamp +
        //          non-finite guard, update 3-chunk filterbank idle cooldown, and advance
        //          post-limiter actual-output H_v / H_x state for next chunk's ZIR.
        let ramp_down_f32 = &self.ramp_down_f32;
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
                    if cs.g_cur[b] >= SNAP_TH {
                        cs.g_cur[b] = 1.0;
                    }
                    if g_tgt[b] < cs.g_cur[b] - 1e-9 {
                        let new_target = (0.99_f32 * (g_tgt[b] as f32)) as f64;
                        let rp = cs.ramp_pos[b];
                        if rp > 0 && (rp as usize) < ATTACK_LEN {
                            // Continue an in-flight attack ramp on sub-blocks < ATTACK_LEN
                            // so small/odd period sizes never starve convergence.
                            if new_target < cs.g_ramp_target[b] - 1e-9 {
                                let c_prev = ramp_down_f32[(rp - 1) as usize] as f64;
                                cs.g_ramp_target[b] = new_target;
                                cs.g_ramp_start[b] = if c_prev > 1e-6 {
                                    new_target + (cs.g_cur[b] - new_target) / c_prev
                                } else {
                                    cs.g_cur[b]
                                };
                            }
                        } else {
                            cs.g_ramp_start[b] = cs.g_cur[b];
                            cs.g_ramp_target[b] = new_target;
                            cs.ramp_pos[b] = 0;
                        }
                        attacking[b] = true;
                    } else {
                        cs.ramp_pos[b] = -1;
                        attacking[b] = false;
                    }
                }

                let mut still_active = false;
                for i in 0..n {
                    let g_slow_f = g_slow[c][i] as f32;
                    let mut terms = [0.0_f32; N_BANDS];
                    for b in 0..N_BANDS {
                        let ridx = cs.band_delay_pos.wrapping_sub(POST_DELAY) & DELAY_MASK;
                        let delayed_ub = cs.band_delay[b][ridx];
                        cs.band_delay[b][cs.band_delay_pos] = cs.u_band[b][i];

                        let gbf: f32 = if attacking[b] {
                            let rp = cs.ramp_pos[b];
                            if rp >= 0 && (rp as usize) < ATTACK_LEN {
                                let w_dn = ramp_down_f32[rp as usize];
                                let gs = cs.g_ramp_start[b] as f32;
                                let gt = cs.g_ramp_target[b] as f32;
                                let g = w_dn.mul_add(gs - gt, gt);
                                cs.g_cur[b] = g as f64;
                                cs.ramp_pos[b] = rp + 1;
                                g
                            } else {
                                let g = cs.g_ramp_target[b] as f32;
                                cs.g_cur[b] = g as f64;
                                cs.ramp_pos[b] = -1;
                                g
                            }
                        } else {
                            let alpha = if b == 0 {
                                alpha_rel_low
                            } else {
                                alpha_rel_fast
                            };
                            let gf = g_tgt[b];
                            if cs.g_cur[b] < gf {
                                cs.g_cur[b] = gf - alpha * (gf - cs.g_cur[b]);
                                if gf - cs.g_cur[b] < 1e-8 {
                                    cs.g_cur[b] = gf;
                                }
                            }
                            cs.g_cur[b] as f32
                        };

                        let geff = if g_slow_f < gbf { g_slow_f } else { gbf };
                        terms[b] = geff * delayed_ub;

                        if (gbf as f64) < SNAP_TH || g_tgt[b] < SNAP_TH {
                            still_active = true;
                        }
                    }
                    cs.band_delay_pos = (cs.band_delay_pos + 1) & DELAY_MASK;

                    // Strict left-to-right non-FMA float32 5-band sum
                    let sum_f = (((terms[0] + terms[1]) + terms[2]) + terms[3]) + terms[4];
                    let y_safe = if sum_f.is_finite() {
                        if cs.control_sample_peak {
                            sum_f.clamp(-lim, lim)
                        } else {
                            sum_f
                        }
                    } else {
                        0.0
                    };
                    out_slice[i] = y_safe + 0.0_f32;
                }

                for (g_cur, &is_att) in cs.g_cur.iter_mut().zip(attacking.iter()) {
                    if !is_att {
                        *g_cur = (*g_cur as f32) as f64;
                    }
                }
                if !still_active && !any_cut {
                    cs.active_mech = false;
                    cs.g_cur = [1.0; N_BANDS];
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

            // Update 3-chunk filterbank idle cooldown counter
            let fb_warm = pre_active || cs.active_mech || cs.pending_fb_warm_trig;
            if fb_warm {
                cs.fb_idle_cnt = 0;
            } else if cs.fb_idle_cnt < 4 {
                cs.fb_idle_cnt += 1;
            }

            // Advance post-limiter actual-output H_v / H_x state for next chunk's exact ZIR
            if cs.control_velocity {
                cs.hv_out_bq.process(out_slice, &mut scratch.v_tmp[..n]);
            }
            if cs.control_displacement {
                cs.hx_out_bq.process(out_slice, &mut scratch.x_tmp[..n]);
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
        let g = waterfill_solve(&c, 1.0);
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
        let mut ir = vec![0.0_f32; 1024];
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

            // 1) Pure tonal 6 kHz chime on tweeter -> tonality penalty rejects masking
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

            // 2) Broadband white noise (same RMS) on tweeter -> flat spectrum unmasks woofer!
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

        // Verify live closed-loop R_dc updates + reset_cold_rdc + set_volts_full_scale on both
        // pre- and post-limiter Biquad3Tier predictors.
        let b0_of = |bq: &Biquad3Tier| -> f32 {
            let mut c = bq.clone();
            c.reset();
            let mut y = [0.0f32; 1];
            c.process(&[1.0f32], &mut y);
            y[0]
        };
        let mut lsm = LsmMechEngine::new(&cfg, 48_000);
        let bv0_cold = b0_of(&lsm.channels[0].hv_bq);
        let bx0_cold = b0_of(&lsm.channels[0].hx_bq);
        assert_eq!(b0_of(&lsm.channels[0].hv_out_bq), bv0_cold);
        assert_eq!(b0_of(&lsm.channels[0].hx_out_bq), bx0_cold);
        lsm.update_closed_loop_rdc(0, 6.0);
        assert!(b0_of(&lsm.channels[0].hv_bq) < bv0_cold);
        assert_eq!(
            b0_of(&lsm.channels[0].hv_out_bq),
            b0_of(&lsm.channels[0].hv_bq)
        );
        assert_eq!(
            b0_of(&lsm.channels[0].hx_out_bq),
            b0_of(&lsm.channels[0].hx_bq)
        );
        lsm.reset_cold_rdc(0);
        assert!((b0_of(&lsm.channels[0].hv_bq) - bv0_cold).abs() < 1e-12);
        assert_eq!(
            b0_of(&lsm.channels[0].hv_out_bq),
            b0_of(&lsm.channels[0].hv_bq)
        );
        assert_eq!(
            b0_of(&lsm.channels[0].hx_out_bq),
            b0_of(&lsm.channels[0].hx_bq)
        );
        lsm.set_volts_full_scale(0, 23.8);
        assert!((b0_of(&lsm.channels[0].hv_bq) - 2.0 * bv0_cold).abs() < 1e-6);
        assert_eq!(
            b0_of(&lsm.channels[0].hv_out_bq),
            b0_of(&lsm.channels[0].hv_bq)
        );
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

    #[test]
    fn dft640_filterbank_matches_direct_320_tap_fir_and_cooldown_backfill() {
        let centers = [160.0, 400.0, 600.0, 900.0, 2000.0];
        let fs = 48_000.0;
        let h_fir = build_band_kernels(centers, fs);
        let dft_fwd = DftZrop640::new_forward();
        let dft_inv = DftZrop640::new_inverse();
        let (h_re, h_im) = build_band_dft640_kernels(centers, fs, &dft_fwd);

        let mut u_ring = [0.0f32; RING_LEN];
        let mut seed: u64 = 0xdead_beef_cafe_1234;
        for slot in &mut u_ring {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = (((seed >> 33) as f64) / ((1u64 << 31) as f64)) - 0.5;
            *slot = (u * 0.8) as f32;
        }

        let start_ring = 512usize;
        let mut fb = FbDftScratch::new();
        fb_dft640_block(
            &dft_fwd,
            &dft_inv,
            &u_ring,
            &h_re,
            &h_im,
            start_ring,
            false,
            &mut fb,
        );

        let mut max_err = 0.0f32;
        for i in 0..CHUNK_MAX {
            let newest = start_ring.wrapping_add(i) & RING_MASK;
            let mut sum = 0.0f32;
            for (fir_b, dft_b) in h_fir.iter().zip(fb.tmp_band.iter()) {
                let fir_val = fir_ring_dot(&u_ring, newest, fir_b);
                let dft_val = dft_b[i];
                max_err = max_err.max((fir_val - dft_val).abs());
                sum += dft_val;
            }
            let ud = u_ring[start_ring.wrapping_add(i).wrapping_sub(FB_HALF) & RING_MASK];
            assert!(
                (sum - ud).abs() < 1e-6,
                "perfect reconstruction violated at i={i}: sum={sum}, ud={ud}"
            );
        }
        assert!(
            max_err < 2e-6,
            "DFT640 filterbank diverged from 320-tap FIR: max_err={max_err:.3e}"
        );
    }

    #[test]
    fn unified_disp_vel_peak_cascade_enforces_all_three_limits() {
        let mut drv = aid37_woofer(false, Vec::new());
        drv.mechanical.control_displacement = true;
        drv.mechanical.control_velocity = true;
        drv.mechanical.control_sample_peak = true;
        drv.mechanical.x_max_m = 0.00025;
        drv.mechanical.velocity_limit_m_s = 0.045;
        drv.mechanical.velocity_ignore_low_band = true;
        drv.mechanical.velocity_ignore_high_band = true;

        let cfg = SafetyConfig {
            lookahead_samples: LSM_TOTAL_DELAY,
            fast_attack_ms: 0.5,
            fast_release_ms: 200.0,
            thermal_release_ms: 500.0,
            power_rail: None,
            drivers: vec![drv],
        };
        let mut eng = SafetyEngine::new(&cfg, 48_000).unwrap();

        // Low-frequency 80 Hz tone (displacement) + 520 Hz tone (velocity) + high peak
        let n = 8192;
        let mut buf: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i as f64) / 48_000.0;
                (0.75 * (2.0 * PI * 80.0 * t).sin() + 0.45 * (2.0 * PI * 520.0 * t).sin()) as f32
            })
            .collect();
        for off in (0..n).step_by(256) {
            let end = (off + 256).min(n);
            let mut sl = [&mut buf[off..end]];
            eng.process_planar(&mut sl, None);
        }

        let lim = (1.0 - 0.015_848_932) as f32;
        for (i, &s) in buf.iter().enumerate() {
            assert!(s.is_finite(), "non-finite output at {i}");
            assert!(
                s.abs() <= lim + 1e-6,
                "sample peak breached at {i}: |{s}| > {lim}"
            );
        }
        let rms = (buf[2048..].iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
            / ((n - 2048) as f64))
        .sqrt();
        assert!(
            rms < 0.35,
            "combined Disp+Vel+Peak cascade must attenuate strongly (got rms={rms:.4})"
        );
    }

    #[test]
    fn h1_h2_h3_ts_state_retention_small_block_attack_and_falling_limit_guard() {
        // [H1]: Periodic identical set_volts_full_scale (500 ms verify_amp_gain) must be
        // bit-exact (no TS biquad state wipe), and closed-loop R_dc updates must preserve state.
        let cfg = SafetyConfig {
            lookahead_samples: LSM_TOTAL_DELAY,
            fast_attack_ms: 0.5,
            fast_release_ms: 200.0,
            thermal_release_ms: 500.0,
            power_rail: None,
            drivers: vec![aid37_woofer(false, Vec::new())],
        };
        let mut eng_ref = LsmMechEngine::new(&cfg, 48_000);
        let mut eng_vfs = LsmMechEngine::new(&cfg, 48_000);
        let vfs0 = cfg.drivers[0].amp.volts_full_scale;

        let n = 4096usize;
        let mut sig_ref: Vec<f32> = (0..n)
            .map(|i| (0.65 * (2.0 * PI * 520.0 * (i as f64) / 48_000.0).sin()) as f32)
            .collect();
        let mut sig_vfs = sig_ref.clone();
        let g_slow = [[1.0_f64; 256]; 1];
        let mut telem = [LsmChannelTelemetry::default(); 1];

        for off in (0..n).step_by(160) {
            let len = (n - off).min(160);
            if off == 1600 || off == 3200 {
                eng_vfs.set_volts_full_scale(0, vfs0);
            }
            let mut s1 = [sig_ref.as_mut_slice()];
            eng_ref.process_subblock(&mut s1, off, len, &g_slow, &[1.0], &mut telem);
            let mut s2 = [sig_vfs.as_mut_slice()];
            eng_vfs.process_subblock(&mut s2, off, len, &g_slow, &[1.0], &mut telem);
        }
        assert_eq!(
            sig_ref, sig_vfs,
            "[H1] no-op set_volts_full_scale wiped TS filter state"
        );

        // Live closed-loop R_dc shift preserves non-zero TS state (no sudden zero-glitch).
        eng_vfs.update_closed_loop_rdc(0, 4.5);
        let mut tail = vec![0.0_f32; 160];
        let mut st = [tail.as_mut_slice()];
        eng_vfs.process_subblock(&mut st, 0, 160, &g_slow, &[1.0], &mut telem);
        assert!(
            tail.iter().all(|s| s.is_finite()),
            "[H1] non-finite output after closed-loop R_dc update"
        );

        // [H2]: Small sub-blocks (n = 32, 64 < ATTACK_LEN = 160) must STILL converge the attack
        // ramp instead of restarting ramp_pos = 0 every chunk.
        let mut cfg_h2 = cfg.clone();
        cfg_h2.drivers[0].mechanical.max_velocity_attenuation_db = 24.0;
        for blk in [32usize, 64usize] {
            let mut eng_small = LsmMechEngine::new(&cfg_h2, 48_000);
            let mut buf: Vec<f32> = (0..6400)
                .map(|i| (0.25 * (2.0 * PI * 521.0 * (i as f64) / 48_000.0).sin()) as f32)
                .collect();
            for off in (0..buf.len()).step_by(blk) {
                let len = (buf.len() - off).min(blk);
                let mut sl = [buf.as_mut_slice()];
                eng_small.process_subblock(&mut sl, off, len, &g_slow, &[1.0], &mut telem);
            }
            let mut ts = crate::excursion::ExcursionModel::new(&cfg_h2.drivers[0], 48_000);
            let mut max_v_ratio = 0.0_f64;
            for (i, &s) in buf.iter().enumerate() {
                let (_, vr) = ts.step_normalized_kinematics(s);
                if i >= 1600 {
                    max_v_ratio = max_v_ratio.max(vr);
                }
            }
            assert!(
                max_v_ratio <= 1.08,
                "[H2] small sub-block n={blk} starved attack ramp: max_v_ratio={max_v_ratio:.3}"
            );
        }

        // [H3]: solve_mech_window must catch an unmasked 3.33x ratio violation behind a larger
        // safe masked sample, AND must not zero-crush when lim_win[i] == 0.0.
        let zir = [0.0_f64; UWIN_MAX];
        let mut win = [[0.0_f32; UWIN_MAX]; N_BANDS];
        let mut lim_win = [0.20_f64; UWIN_MAX];
        let mut phys_lim_win = [0.20_f64; UWIN_MAX];
        win[2][10] = 0.18; // masked side: 0.18 < 0.20 (safe)
        win[2][20] = 0.15; // unmasked side: 0.15 > 0.045 (3.33x violation!)
        lim_win[20] = 0.045;
        phys_lim_win[20] = 0.045;
        let mut g = [1.0_f64; N_BANDS];
        solve_mech_window(&zir, &win, &lim_win, &phys_lim_win, 0, 64, 0.999_999, &mut g);
        assert!(
            (g[2] * 0.15) <= 0.045 * 1.02,
            "[H3] falling limit ramp bypassed water-filling: g[2]={}, v={}",
            g[2],
            g[2] * 0.15
        );

        let mut win2 = [[0.0_f32; UWIN_MAX]; N_BANDS];
        let lim_zero = [0.0_f64; UWIN_MAX];
        let phys_ok = [0.045_f64; UWIN_MAX];
        win2[2][5] = 0.01;
        let mut g2 = [1.0_f64; N_BANDS];
        solve_mech_window(&zir, &win2, &lim_zero, &phys_ok, 0, 64, 0.999_999, &mut g2);
        assert!(
            (g2[2] - 1.0).abs() < 1e-9,
            "[H3] lim_win==0.0 crushed safe pre-ringing to g={}",
            g2[2]
        );
    }
}
