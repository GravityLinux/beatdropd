// SPDX-License-Identifier: GPL-2.0-or-later
//! Stage `04_XTC` (`axtc`) — Bit-exact (0 ULP) symmetric 2x2 crosstalk-cancellation
//! overlap-save block convolver (`N = 640`, `vDSP_DFT_zrop`) with optional macOS
//! startup crossfade (CF1 `h_old -> h_new`) and post-init second crossfade (CF2).
//!
//! Pure safe Rust (zero `unsafe`), zero heap allocations in `process_planar()`.

use crate::config::XtcConfig;
use crate::primitives::vdsp_fft::DftZrop640;
use crate::primitives::vdsp_vec::{ctoz, vadd, vrampmul2, vrampmuladd2, vsmul, ztoc, zvmul};

const DFT_N: usize = 640;
const DFT_N2: usize = 320;
const H_OFF: usize = 512;
const MAX_CHUNK: usize = 512;
const MAX_TAPS: usize = DFT_N - H_OFF; // 128
const INV_4N: f32 = 1.0f32 / ((4 * DFT_N) as f32); // 1.0f32 / 2560.0f32

#[derive(Debug, Clone)]
struct DftScratch {
    xr: [f32; DFT_N2],
    xi: [f32; DFT_N2],
    xl_r: [f32; DFT_N2],
    xl_i: [f32; DFT_N2],
    xr_r: [f32; DFT_N2],
    xr_i: [f32; DFT_N2],
    t1_r: [f32; DFT_N2],
    t1_i: [f32; DFT_N2],
    t2_r: [f32; DFT_N2],
    t2_i: [f32; DFT_N2],
    yr: [f32; DFT_N2],
    yi: [f32; DFT_N2],
    out1: [f32; DFT_N],
    out2: [f32; DFT_N],
}

impl DftScratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            xr: [0.0; DFT_N2],
            xi: [0.0; DFT_N2],
            xl_r: [0.0; DFT_N2],
            xl_i: [0.0; DFT_N2],
            xr_r: [0.0; DFT_N2],
            xr_i: [0.0; DFT_N2],
            t1_r: [0.0; DFT_N2],
            t1_i: [0.0; DFT_N2],
            t2_r: [0.0; DFT_N2],
            t2_i: [0.0; DFT_N2],
            yr: [0.0; DFT_N2],
            yi: [0.0; DFT_N2],
            out1: [0.0; DFT_N],
            out2: [0.0; DFT_N],
        })
    }
}

#[derive(Debug, Clone)]
struct CfScratch {
    y_a_l: [f32; MAX_CHUNK],
    y_a_r: [f32; MAX_CHUNK],
    y_b_l: [f32; MAX_CHUNK],
    y_b_r: [f32; MAX_CHUNK],
    o_l: [f32; MAX_CHUNK],
    o_r: [f32; MAX_CHUNK],
}

impl CfScratch {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            y_a_l: [0.0; MAX_CHUNK],
            y_a_r: [0.0; MAX_CHUNK],
            y_b_l: [0.0; MAX_CHUNK],
            y_b_r: [0.0; MAX_CHUNK],
            o_l: [0.0; MAX_CHUNK],
            o_r: [0.0; MAX_CHUNK],
        })
    }
}

#[derive(Debug, Clone)]
struct Conv640 {
    hs_r: [f32; DFT_N2],
    hs_i: [f32; DFT_N2],
    hc_r: [f32; DFT_N2],
    hc_i: [f32; DFT_N2],
    ring_l: [f32; DFT_N],
    ring_r: [f32; DFT_N],
}

impl Conv640 {
    fn new_boxed(h_same: &[f32], h_cross: &[f32], fwd: &DftZrop640) -> Box<Self> {
        let mut tmp = [0.0f32; DFT_N];
        let mut xr = [0.0f32; DFT_N2];
        let mut xi = [0.0f32; DFT_N2];
        let mut tr = [0.0f32; DFT_N2];
        let mut ti = [0.0f32; DFT_N2];
        let mut hs_r = [0.0f32; DFT_N2];
        let mut hs_i = [0.0f32; DFT_N2];
        let mut hc_r = [0.0f32; DFT_N2];
        let mut hc_i = [0.0f32; DFT_N2];

        let len_s = h_same.len().min(MAX_TAPS);
        tmp[H_OFF..H_OFF + len_s].copy_from_slice(&h_same[..len_s]);
        ctoz(&tmp, &mut xr, &mut xi);
        fwd.execute(&xr, &xi, &mut tr, &mut ti);
        vsmul(&tr, INV_4N, &mut hs_r);
        vsmul(&ti, INV_4N, &mut hs_i);

        tmp.fill(0.0);
        let len_c = h_cross.len().min(MAX_TAPS);
        tmp[H_OFF..H_OFF + len_c].copy_from_slice(&h_cross[..len_c]);
        ctoz(&tmp, &mut xr, &mut xi);
        fwd.execute(&xr, &xi, &mut tr, &mut ti);
        vsmul(&tr, INV_4N, &mut hc_r);
        vsmul(&ti, INV_4N, &mut hc_i);

        Box::new(Self {
            hs_r,
            hs_i,
            hc_r,
            hc_i,
            ring_l: [0.0; DFT_N],
            ring_r: [0.0; DFT_N],
        })
    }

    fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
    }

    fn push_input(&mut self, in_l: &[f32], in_r: &[f32]) {
        let n = in_l.len();
        self.ring_l.copy_within(n..DFT_N, 0);
        self.ring_r.copy_within(n..DFT_N, 0);
        self.ring_l[DFT_N - n..DFT_N].copy_from_slice(in_l);
        self.ring_r[DFT_N - n..DFT_N].copy_from_slice(in_r);
    }

    fn convolve(
        &self,
        fwd: &DftZrop640,
        inv: &DftZrop640,
        s: &mut DftScratch,
        n: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        ctoz(&self.ring_l, &mut s.xr, &mut s.xi);
        fwd.execute(&s.xr, &s.xi, &mut s.xl_r, &mut s.xl_i);
        ctoz(&self.ring_r, &mut s.xr, &mut s.xi);
        fwd.execute(&s.xr, &s.xi, &mut s.xr_r, &mut s.xr_i);

        let roff = H_OFF - n;

        // yL = L * h_same + R * h_cross
        zvmul(
            &s.xl_r,
            &s.xl_i,
            &self.hs_r,
            &self.hs_i,
            &mut s.t1_r,
            &mut s.t1_i,
            false,
        );
        s.t1_r[0] = s.xl_r[0] * self.hs_r[0];
        s.t1_i[0] = s.xl_i[0] * self.hs_i[0];
        inv.execute(&s.t1_r, &s.t1_i, &mut s.yr, &mut s.yi);
        ztoc(&s.yr, &s.yi, &mut s.out1);

        zvmul(
            &s.xr_r,
            &s.xr_i,
            &self.hc_r,
            &self.hc_i,
            &mut s.t2_r,
            &mut s.t2_i,
            false,
        );
        s.t2_r[0] = s.xr_r[0] * self.hc_r[0];
        s.t2_i[0] = s.xr_i[0] * self.hc_i[0];
        inv.execute(&s.t2_r, &s.t2_i, &mut s.yr, &mut s.yi);
        ztoc(&s.yr, &s.yi, &mut s.out2);
        vadd(&s.out1[roff..roff + n], &s.out2[roff..roff + n], &mut out_l[..n]);

        // yR = R * h_same + L * h_cross
        zvmul(
            &s.xr_r,
            &s.xr_i,
            &self.hs_r,
            &self.hs_i,
            &mut s.t1_r,
            &mut s.t1_i,
            false,
        );
        s.t1_r[0] = s.xr_r[0] * self.hs_r[0];
        s.t1_i[0] = s.xr_i[0] * self.hs_i[0];
        inv.execute(&s.t1_r, &s.t1_i, &mut s.yr, &mut s.yi);
        ztoc(&s.yr, &s.yi, &mut s.out1);

        zvmul(
            &s.xl_r,
            &s.xl_i,
            &self.hc_r,
            &self.hc_i,
            &mut s.t2_r,
            &mut s.t2_i,
            false,
        );
        s.t2_r[0] = s.xl_r[0] * self.hc_r[0];
        s.t2_i[0] = s.xl_i[0] * self.hc_i[0];
        inv.execute(&s.t2_r, &s.t2_i, &mut s.yr, &mut s.yi);
        ztoc(&s.yr, &s.yi, &mut s.out2);
        vadd(&s.out1[roff..roff + n], &s.out2[roff..roff + n], &mut out_r[..n]);
    }
}

/// Bit-exact macOS `04_XTC` (`axtc`) processor.
#[derive(Debug, Clone)]
pub struct Stage04Xtc {
    fwd: Box<DftZrop640>,
    inv: Box<DftZrop640>,
    c_old: Option<Box<Conv640>>,
    c_new: Box<Conv640>,
    c_new2: Option<Box<Conv640>>,
    dft_scratch: Box<DftScratch>,
    cf_scratch: Box<CfScratch>,
    do_second_cf: bool,
    cf_total: usize,
    step: f32,
    phase: u8,
    cf1_pos: usize,
    cf2_pos: usize,
    su1: f32,
    su2: f32,
}

impl Stage04Xtc {
    /// Constructs a bit-exact `04_XTC` processor from `XtcConfig` and sample rate `sr`.
    pub fn new(cfg: &XtcConfig, sr: f64) -> Self {
        let fwd = Box::new(DftZrop640::new_forward());
        let inv = Box::new(DftZrop640::new_inverse());

        let unity = [1.0f32];
        let (h_same, h_cross): (&[f32], &[f32]) = if cfg.h_same.is_empty() {
            (&unity, &[])
        } else {
            (&cfg.h_same, &cfg.h_cross)
        };

        let cf_ms = cfg.crossfade_ms;
        let cf_sec = cf_ms / 1000.0f32;
        let cf_len = if cf_ms > 0.0 {
            ((cf_ms as f64) * sr / 1000.0).round().max(0.0) as usize
        } else {
            0
        };
        let cf_total = if cf_len > 0 { cf_len + 1 } else { 0 };
        let sr_f32 = sr as f32;
        let step = if cf_sec > 0.0 && sr_f32 > 0.0 {
            (1.0f32 / sr_f32) / cf_sec
        } else {
            0.0f32
        };

        let do_startup_cf = !cfg.h_same_old.is_empty() && cf_total > 0;
        let do_second_cf = do_startup_cf && cfg.dual_crossfade;

        let c_old = if do_startup_cf {
            Some(Conv640::new_boxed(&cfg.h_same_old, &cfg.h_cross_old, &fwd))
        } else {
            None
        };
        let c_new = Conv640::new_boxed(h_same, h_cross, &fwd);
        let c_new2 = if do_second_cf {
            Some(Conv640::new_boxed(h_same, h_cross, &fwd))
        } else {
            None
        };

        Self {
            fwd,
            inv,
            c_old,
            c_new,
            c_new2,
            dft_scratch: DftScratch::new_boxed(),
            cf_scratch: CfScratch::new_boxed(),
            do_second_cf,
            cf_total,
            step,
            phase: if do_startup_cf { 1 } else { 3 },
            cf1_pos: 0,
            cf2_pos: 0,
            su1: 0.0,
            su2: 0.0,
        }
    }

    /// Processes planar stereo channels in-place with zero heap allocations.
    pub fn process_planar(&mut self, channels: &mut [&mut [f32]]) {
        if channels.len() < 2 {
            return;
        }
        let (first, rest) = channels.split_at_mut(1);
        let ch_l = &mut *first[0];
        let ch_r = &mut *rest[0];
        let n_frames = ch_l.len().min(ch_r.len());
        if n_frames == 0 {
            return;
        }

        let mstep = -self.step;
        let mut off = 0usize;
        while off < n_frames {
            let n = (n_frames - off).min(MAX_CHUNK);
            let dst_l = &mut ch_l[off..off + n];
            let dst_r = &mut ch_r[off..off + n];

            if self.phase == 1 {
                if let Some(c_old) = self.c_old.as_mut() {
                    c_old.push_input(dst_l, dst_r);
                    c_old.convolve(
                        &self.fwd,
                        &self.inv,
                        &mut self.dft_scratch,
                        n,
                        &mut self.cf_scratch.y_a_l,
                        &mut self.cf_scratch.y_a_r,
                    );
                }
                self.c_new.push_input(dst_l, dst_r);
                self.c_new.convolve(
                    &self.fwd,
                    &self.inv,
                    &mut self.dft_scratch,
                    n,
                    &mut self.cf_scratch.y_b_l,
                    &mut self.cf_scratch.y_b_r,
                );

                let rem = self.cf_total.saturating_sub(self.cf1_pos);
                let n_cf = n.min(rem);
                let cf = &mut *self.cf_scratch;
                if n_cf > 0 {
                    let mut sd = 1.0f32 - self.su1;
                    vrampmul2(
                        &cf.y_b_l[..n_cf],
                        &cf.y_b_r[..n_cf],
                        &mut self.su1,
                        self.step,
                        &mut cf.o_l[..n_cf],
                        &mut cf.o_r[..n_cf],
                    );
                    vrampmuladd2(
                        &cf.y_a_l[..n_cf],
                        &cf.y_a_r[..n_cf],
                        &mut sd,
                        mstep,
                        &mut cf.o_l[..n_cf],
                        &mut cf.o_r[..n_cf],
                    );
                    self.cf1_pos += n_cf;
                }
                if n_cf < n {
                    cf.o_l[n_cf..n].copy_from_slice(&cf.y_b_l[n_cf..n]);
                    cf.o_r[n_cf..n].copy_from_slice(&cf.y_b_r[n_cf..n]);
                }
                dst_l.copy_from_slice(&cf.o_l[..n]);
                dst_r.copy_from_slice(&cf.o_r[..n]);

                if self.cf1_pos >= self.cf_total {
                    if self.do_second_cf {
                        if let Some(c_new2) = self.c_new2.as_mut() {
                            self.phase = 2;
                            self.cf2_pos = 0;
                            self.su2 = 0.0;
                            c_new2.reset();
                        } else {
                            self.phase = 3;
                        }
                    } else {
                        self.phase = 3;
                    }
                }
            } else if self.phase == 2 {
                self.c_new.push_input(dst_l, dst_r);
                self.c_new.convolve(
                    &self.fwd,
                    &self.inv,
                    &mut self.dft_scratch,
                    n,
                    &mut self.cf_scratch.y_a_l,
                    &mut self.cf_scratch.y_a_r,
                );
                if let Some(c_new2) = self.c_new2.as_mut() {
                    c_new2.push_input(dst_l, dst_r);
                    c_new2.convolve(
                        &self.fwd,
                        &self.inv,
                        &mut self.dft_scratch,
                        n,
                        &mut self.cf_scratch.y_b_l,
                        &mut self.cf_scratch.y_b_r,
                    );
                }

                let rem = self.cf_total.saturating_sub(self.cf2_pos);
                let n_cf = n.min(rem);
                let cf = &mut *self.cf_scratch;
                if n_cf > 0 {
                    let mut sd = 1.0f32 - self.su2;
                    vrampmul2(
                        &cf.y_b_l[..n_cf],
                        &cf.y_b_r[..n_cf],
                        &mut self.su2,
                        self.step,
                        &mut cf.o_l[..n_cf],
                        &mut cf.o_r[..n_cf],
                    );
                    vrampmuladd2(
                        &cf.y_a_l[..n_cf],
                        &cf.y_a_r[..n_cf],
                        &mut sd,
                        mstep,
                        &mut cf.o_l[..n_cf],
                        &mut cf.o_r[..n_cf],
                    );
                    self.cf2_pos += n_cf;
                }
                if n_cf < n {
                    cf.o_l[n_cf..n].copy_from_slice(&cf.y_b_l[n_cf..n]);
                    cf.o_r[n_cf..n].copy_from_slice(&cf.y_b_r[n_cf..n]);
                }
                dst_l.copy_from_slice(&cf.o_l[..n]);
                dst_r.copy_from_slice(&cf.o_r[..n]);

                if self.cf2_pos >= self.cf_total {
                    self.phase = 3;
                }
            } else {
                let active = if self.do_second_cf {
                    self.c_new2.as_mut().unwrap_or(&mut self.c_new)
                } else {
                    &mut self.c_new
                };
                active.push_input(dst_l, dst_r);
                active.convolve(&self.fwd, &self.inv, &mut self.dft_scratch, n, dst_l, dst_r);
            }

            off += n;
        }
    }
}
