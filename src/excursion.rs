// SPDX-License-Identifier: GPL-2.0-or-later
//! Linear 2nd-order Thiele-Small electromechanical displacement, cone-velocity,
//! and coupled back-EMF electrical power predictor.
//!
//! Discretizes both:
//!   H_x(s) = X(s) / V(s) = g0 / (s^2 + d1*s + w0^2)
//!   H_v(s) = s * H_x(s)  = (g0 * s) / (s^2 + d1*s + w0^2)
//! via bilinear (Tustin) transform into two float64 biquads sharing exact poles.
//!
//! Coupled electrical input power uses the exact back-EMF current
//! `i(t) = (V(t) - Bl * v(t)) / R_dc`, `P_elec(t) = max(0, V(t) * i(t))`,
//! reproducing Apple LSM's `R_dc / Z(f0)` resonance impedance drop while
//! remaining slightly conservative (omitting parasitic lead resistance).

use crate::config::DriverSafetySpec;

#[derive(Debug, Clone)]
pub struct ExcursionModel {
    sample_rate_hz: f64,
    volts_full_scale: f64,
    rdc_cold_ohms: f64,
    rdc_ohms: f64,
    r_min_ohms: f64,
    bl_tm: f64,
    mms_kg: f64,
    rms_kg_per_s: f64,
    kms_n_per_m: f64,
    x_max_m: f64,
    v_max_m_s: f64,
    // Shared denominator poles (normalized by a0)
    a1: f64,
    a2: f64,
    // Displacement numerator H_x(z)
    bx0: f64,
    bx1: f64,
    bx2: f64,
    // Velocity numerator H_v(z) = s * H_x(z) (bv1 == 0, bv2 == -bv0)
    bv0: f64,
    // Lookahead (pre-limiter) filter states
    zx1: f64,
    zx2: f64,
    zv1: f64,
    zv2: f64,
    // Post-limiter velocity state for coupled back-EMF electrical power
    pv1: f64,
    pv2: f64,
}

impl ExcursionModel {
    pub fn new(spec: &DriverSafetySpec, sample_rate_hz: u32) -> Self {
        let fs = sample_rate_hz as f64;
        // Use calibrated per-unit R_dc when available; otherwise use conservative min(rdc, r_min)
        // so cold unit-to-unit R_dc variance cannot under-predict excursion or cone velocity (H6).
        let (r_cal, _, calibrated) = spec.effective_calibration();
        let r_dc = if calibrated {
            r_cal.min(spec.mechanical.rdc_ohms)
        } else {
            spec.mechanical.rdc_ohms.min(spec.amp.r_min_ohms)
        };
        let mut model = Self {
            sample_rate_hz: fs,
            volts_full_scale: spec.amp.volts_full_scale,
            rdc_cold_ohms: r_dc,
            rdc_ohms: r_dc,
            r_min_ohms: spec.amp.r_min_ohms,
            bl_tm: spec.mechanical.bl_tm,
            mms_kg: spec.mechanical.mms_kg,
            rms_kg_per_s: spec.mechanical.rms_kg_per_s,
            kms_n_per_m: spec.mechanical.kms_n_per_m,
            x_max_m: spec.mechanical.x_max_m,
            v_max_m_s: spec.mechanical.velocity_limit_m_s,
            a1: 0.0,
            a2: 0.0,
            bx0: 0.0,
            bx1: 0.0,
            bx2: 0.0,
            bv0: 0.0,
            zx1: 0.0,
            zx2: 0.0,
            zv1: 0.0,
            zv2: 0.0,
            pv1: 0.0,
            pv2: 0.0,
        };
        model.recompute_coeffs(r_dc);
        model
    }

    fn recompute_coeffs(&mut self, r_dc: f64) {
        let g0 = self.bl_tm / (r_dc * self.mms_kg);
        let d1 = (self.rms_kg_per_s + (self.bl_tm * self.bl_tm) / r_dc) / self.mms_kg;
        let w0_sq = self.kms_n_per_m / self.mms_kg;

        let k = 2.0 * self.sample_rate_hz;
        let k2 = k * k;
        let a0 = k2 + d1 * k + w0_sq;

        self.rdc_ohms = r_dc;
        self.a1 = (2.0 * (w0_sq - k2)) / a0;
        self.a2 = (k2 - d1 * k + w0_sq) / a0;
        self.bx0 = g0 / a0;
        self.bx1 = 2.0 * g0 / a0;
        self.bx2 = g0 / a0;
        self.bv0 = (g0 * k) / a0;
    }

    /// Update live voice-coil resistance from validated closed-loop V/I sense
    /// (matching macOS SysID -> LSM live R_dc coupling while never dropping below cold R_dc).
    #[allow(dead_code)]
    pub fn update_closed_loop_rdc(&mut self, r_live_ohms: f64) {
        if !r_live_ohms.is_finite() {
            return;
        }
        let clamped = r_live_ohms.clamp(self.rdc_cold_ohms, self.rdc_cold_ohms * 2.5);
        if (clamped - self.rdc_ohms).abs() > 0.02 {
            self.recompute_coeffs(clamped);
        }
    }

    /// Reset live voice-coil resistance back to conservative cold R_dc on V/I dropout (C7 fix).
    #[allow(dead_code)]
    pub fn reset_cold_rdc(&mut self) {
        if (self.rdc_ohms - self.rdc_cold_ohms).abs() > 1e-6 {
            self.recompute_coeffs(self.rdc_cold_ohms);
        }
    }

    pub fn set_volts_full_scale(&mut self, vfs: f64) {
        if vfs.is_finite() && vfs > 0.0 {
            self.volts_full_scale = vfs;
        }
    }

    /// Non-mutating one-sample lookahead of `(excursion_ratio, velocity_ratio)` for post-filter
    /// feedback safety guard (H9 fix).
    #[inline]
    pub fn peek_normalized_kinematics(&self, sample_fs: f32) -> (f64, f64) {
        let v = if sample_fs.is_finite() {
            (sample_fs as f64) * self.volts_full_scale
        } else {
            0.0
        };
        let x = self.bx0 * v + self.zx1;
        let vel = self.bv0 * v + self.zv1;
        let ex_ratio = x.abs() / self.x_max_m;
        let vel_ratio = if self.v_max_m_s > 0.0 {
            vel.abs() / self.v_max_m_s
        } else {
            0.0
        };
        (ex_ratio, vel_ratio)
    }

    /// Process one digital sample `[-1.0, 1.0]` and return `(displacement_m, velocity_m_s)`.
    #[inline]
    pub fn step_kinematics(&mut self, sample_fs: f32) -> (f64, f64) {
        let v = if sample_fs.is_finite() {
            (sample_fs as f64) * self.volts_full_scale
        } else {
            0.0
        };
        let x = self.bx0 * v + self.zx1;
        self.zx1 = self.bx1 * v - self.a1 * x + self.zx2;
        self.zx2 = self.bx2 * v - self.a2 * x;

        let vel = self.bv0 * v + self.zv1;
        self.zv1 = -self.a1 * vel + self.zv2;
        self.zv2 = -self.bv0 * v - self.a2 * vel;

        (x, vel)
    }

    /// Process one digital sample and return `(excursion_ratio, velocity_ratio)`.
    #[inline]
    pub fn step_normalized_kinematics(&mut self, sample_fs: f32) -> (f64, f64) {
        let (x, vel) = self.step_kinematics(sample_fs);
        let x_ratio = x.abs() / self.x_max_m;
        let v_ratio = if self.v_max_m_s > 0.0 {
            vel.abs() / self.v_max_m_s
        } else {
            0.0
        };
        (x_ratio, v_ratio)
    }

    /// Estimate coupled electrical input power (W) for a block using a read-only clone of the
    /// post-limiter velocity state (used for predictive thermal gain before limiting).
    pub fn predict_block_power_w(&self, pcm: &[f32], use_back_emf: bool) -> f64 {
        if pcm.is_empty() {
            return 0.0;
        }
        if !use_back_emf {
            let mut sum_sq = 0.0_f64;
            for &s in pcm {
                let x = if s.is_finite() { s as f64 } else { 0.0 };
                sum_sq += x * x;
            }
            let mean_sq = sum_sq / (pcm.len() as f64);
            return (mean_sq * self.volts_full_scale * self.volts_full_scale) / self.r_min_ohms;
        }
        let mut z1 = self.pv1;
        let mut z2 = self.pv2;
        let mut sum_p = 0.0_f64;
        for &s in pcm {
            let v = if s.is_finite() {
                (s as f64) * self.volts_full_scale
            } else {
                0.0
            };
            let vel = self.bv0 * v + z1;
            z1 = -self.a1 * vel + z2;
            z2 = -self.bv0 * v - self.a2 * vel;
            let i = (v - self.bl_tm * vel) / self.rdc_ohms;
            let p = (v * i).max(0.0);
            sum_p += p;
        }
        sum_p / (pcm.len() as f64)
    }

    /// Advance the post-limiter back-EMF velocity state over `output_pcm` and return
    /// actual coupled electrical input power (W) delivered to the driver.
    pub fn consume_post_block_power_w(&mut self, output_pcm: &[f32], use_back_emf: bool) -> f64 {
        if output_pcm.is_empty() {
            return 0.0;
        }
        let mut sum_p = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &s in output_pcm {
            let x = if s.is_finite() { s as f64 } else { 0.0 };
            let v = x * self.volts_full_scale;
            let vel = self.bv0 * v + self.pv1;
            self.pv1 = -self.a1 * vel + self.pv2;
            self.pv2 = -self.bv0 * v - self.a2 * vel;
            if use_back_emf {
                let i = (v - self.bl_tm * vel) / self.rdc_ohms;
                sum_p += (v * i).max(0.0);
            } else {
                sum_sq += x * x;
            }
        }
        if use_back_emf {
            sum_p / (output_pcm.len() as f64)
        } else {
            let mean_sq = sum_sq / (output_pcm.len() as f64);
            (mean_sq * self.volts_full_scale * self.volts_full_scale) / self.r_min_ohms
        }
    }

}
