// SPDX-License-Identifier: GPL-2.0-or-later
//! Stage `10a_LSM (Poff)` — Bit-exact (0 ULP) transducer resonance compensation
//! 3-tier TDF-II biquad (`Biquad3Tier`) + fixed lookahead ring-buffer delay +
//! `-0.0f32 -> +0.0f32` canonicalization.
//!
//! Pure safe Rust (zero `unsafe`), zero RT heap allocations in `process()`.

use crate::config::ResonanceBiquadConfig;
use crate::primitives::vdsp_biquadm::Biquad3Tier;

#[derive(Debug, Clone)]
struct DelayRing {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayRing {
    fn new(delay_samples: usize) -> Self {
        Self {
            buf: vec![0.0; delay_samples],
            pos: 0,
        }
    }

    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == self.buf.len() {
            self.pos = 0;
        }
        y
    }
}

/// Bit-exact macOS `10a_LSM (Poff)` resonance compensation biquad + delay stage.
#[derive(Debug, Clone)]
pub struct Stage10ResonanceComp {
    channel_mask: u32,
    is_identity: bool,
    biquads: Vec<Option<Biquad3Tier>>,
    delays: Vec<Option<DelayRing>>,
}

impl Stage10ResonanceComp {
    /// Constructs a bit-exact `Stage10ResonanceComp` stage for `n_ch` planar channels.
    pub fn new(cfg: &ResonanceBiquadConfig, n_ch: usize) -> Self {
        let a0 = if cfg.a[0].abs() > 1e-15 {
            cfg.a[0]
        } else {
            1.0
        };
        let b0 = (cfg.b[0] / a0) as f32;
        let b1 = (cfg.b[1] / a0) as f32;
        let b2 = (cfg.b[2] / a0) as f32;
        let a1 = (cfg.a[1] / a0) as f32;
        let a2 = (cfg.a[2] / a0) as f32;
        let is_identity = b0 == 1.0 && b1 == 0.0 && b2 == 0.0 && a1 == 0.0 && a2 == 0.0;

        let mut biquads = Vec::with_capacity(n_ch);
        let mut delays = Vec::with_capacity(n_ch);
        for c in 0..n_ch {
            let masked = c < 32 && (cfg.channel_mask & (1u32 << c)) != 0;
            if masked && !is_identity {
                biquads.push(Some(Biquad3Tier::new(b0, b1, b2, a1, a2)));
            } else {
                biquads.push(None);
            }
            if masked && cfg.delay_samples > 0 {
                delays.push(Some(DelayRing::new(cfg.delay_samples)));
            } else {
                delays.push(None);
            }
        }

        Self {
            channel_mask: cfg.channel_mask,
            is_identity,
            biquads,
            delays,
        }
    }

    /// Processes masked planar channels in-place.
    ///
    /// Runs the 3-tier TDF-II resonator biquad BEFORE the delay line (matching macOS LSM).
    /// - `apply_delay == false`: runs only the biquad (when `SafetyEngine` supplies lookahead delay).
    /// - `apply_delay == true`: runs biquad -> ring-buffer delay -> `+ 0.0f32` (`-0.0 -> +0.0`).
    pub fn process(&mut self, channels: &mut [&mut [f32]], apply_delay: bool) {
        let limit = channels.len().min(self.biquads.len()).min(32);
        for (c, ch_slot) in channels.iter_mut().enumerate().take(limit) {
            if (self.channel_mask & (1u32 << c)) == 0 {
                continue;
            }
            let ch = &mut **ch_slot;

            if !self.is_identity
                && let Some(bq) = self.biquads[c].as_mut()
            {
                bq.process_inplace(ch);
            }

            if apply_delay {
                if let Some(delay) = self.delays[c].as_mut() {
                    for s in ch.iter_mut() {
                        *s = delay.step(*s) + 0.0f32;
                    }
                } else {
                    for s in ch.iter_mut() {
                        *s += 0.0f32;
                    }
                }
            }
        }
    }
}
