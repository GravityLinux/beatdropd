// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact pure-Rust math & vDSP primitives (minimal subset used
//! by the 10-stage acoustic DSP pipeline).

pub mod apple_libm;
pub mod vdsp_biquadm;
pub mod vdsp_conv;
pub mod vdsp_fft;
pub mod vdsp_vec;

#[cfg(test)]
mod tests {
    use super::apple_libm as m;
    use super::vdsp_biquadm::{Biquad3Tier, BiquadmSetup};
    use super::vdsp_conv as c;
    use super::vdsp_fft::{DftZop320, DftZrop640, DftZrop1024};
    use super::vdsp_vec as v;

    #[test]
    fn apple_libm_bitexact_goldens_and_specials() {
        assert_eq!(m::expf(1.0).to_bits(), 0x402d_f854);
        assert_eq!(m::expf(-10.5).to_bits(), 0x37e6_fe13);
        assert_eq!(m::expf(f32::NEG_INFINITY).to_bits(), 0x0000_0000);
        assert_eq!(m::expf(f32::INFINITY).to_bits(), 0x7f80_0000);
        assert_eq!(m::exp2f(3.25).to_bits(), 0x4118_37f0);
        assert_eq!(m::exp2f(-0.0).to_bits(), 0x3f80_0000);

        assert_eq!(m::tanhf(-0.0).to_bits(), 0x8000_0000);
        assert_eq!(m::tanhf(0.1).to_bits(), 0x3dcc_1ebc);
        assert_eq!(m::tanhf(0.35).to_bits(), 0x3eac_396a);
        assert_eq!(m::tanhf(0.65).to_bits(), 0x3f12_58f6);
        assert_eq!(m::tanhf(1.5).to_bits(), 0x3f67_b7cc);
        assert_eq!(m::tanhf(-20.0).to_bits(), 0xbf80_0000);

        let mut vt = [0.0f32; 2];
        m::vvtanhf(&mut vt, &[0.35, -1.5]);
        assert_eq!(vt[0].to_bits(), 0x3eac_396a);
        assert_eq!(vt[1].to_bits(), 0xbf67_b7cc);

        assert_eq!(m::logf(2.718_281_7).to_bits(), 0x3f7f_ffff);
        assert_eq!(m::logf(0.0).to_bits(), 0xff80_0000);
        assert_eq!(m::logf(-1.0).to_bits(), 0x7fc0_0000);
        assert_eq!(m::log10f(1000.0).to_bits(), 0x4040_0000);
        assert_eq!(m::log10f(0.37).to_bits(), 0xbedd_14aa);

        let mut vl = [0.0f32; 2];
        m::vvlog10f(&mut vl, &[0.37, 100.0]);
        assert_eq!(vl[0].to_bits(), 0xbedd_14ab);
        assert_eq!(vl[1].to_bits(), 0x4000_0000);

        assert_eq!(m::sinf(-0.0).to_bits(), 0x8000_0000);
        assert_eq!(m::sinf(1.234).to_bits(), 0x3f71_9e12);
        assert_eq!(m::sinf(1e9).to_bits(), 0x3f0b_bc66);
        assert_eq!(m::cosf(1.234).to_bits(), 0x3ea9_32ba);
        assert_eq!(m::cosf(1e9).to_bits(), 0x3f56_7fc6);

        assert_eq!(m::powf(10.0, -3.5).to_bits(), 0x39a5_cb5f);
        assert_eq!(m::powf(1.0, f32::NAN).to_bits(), 0x3f80_0000);
        assert_eq!(m::powf(f32::NAN, 0.0).to_bits(), 0x3f80_0000);
        assert_eq!(m::powf(-2.0, 3.0).to_bits(), (-8.0f32).to_bits());
        assert_eq!(m::powf(-2.0, 2.5).to_bits(), 0x7fc0_0000);

        assert_eq!(m::hypotf(3.0, 4.0).to_bits(), 0x40a0_0000);
        assert_eq!(m::hypotf(f32::NEG_INFINITY, f32::NAN).to_bits(), 0x7f80_0000);
    }

    #[test]
    fn vdsp_vec_ops_and_vpoly_inplace_overlap() {
        let mut ramp = [0.0f32; 37];
        v::vgen(f32::from_bits(0x3f00_4dcf), 1.0, &mut ramp);
        assert_eq!(ramp[0].to_bits(), 0x3f00_4dcf);
        assert_eq!(ramp[17].to_bits(), 0x3f3c_9ad8);
        assert_eq!(ramp[36].to_bits(), 0x3f80_0000);

        // Verify vpoly_inplace macOS ARM64 overlapping 4-wide tail quirk (P=3, N=5)
        let coef = [-0.153_421_37f32, 0.0, 1.011_726_7, 0.0];
        let x = [0.1f32, 0.2, 0.3, 0.4, 0.5];
        let mut oop = [0.0f32; 5];
        let mut ip = x;
        v::vpoly(&coef, &x, &mut oop);
        v::vpoly_inplace(&coef, &mut ip);
        assert_eq!(ip[0].to_bits(), oop[0].to_bits());
        assert_eq!(ip[4].to_bits(), oop[4].to_bits());
        // Indices 1, 2, 3 are re-evaluated as P(P(x)) on macOS ARM64
        let mut pp = [0.0f32; 5];
        v::vpoly(&coef, &oop, &mut pp);
        for k in 1..4 {
            assert_eq!(ip[k].to_bits(), pp[k].to_bits());
        }

        // ctoz / ztoc exact bit-preservation
        let inter = [-0.0f32, f32::from_bits(0x7fc1_2345), 1.5, -2.5];
        let (mut r, mut i) = ([0.0f32; 2], [0.0f32; 2]);
        let mut back = [0.0f32; 4];
        v::ctoz(&inter, &mut r, &mut i);
        v::ztoc(&r, &i, &mut back);
        for k in 0..4 {
            assert_eq!(back[k].to_bits(), inter[k].to_bits());
        }

        // vdbcon amplitude vs power
        let mut db_amp = [0.0f32; 2];
        let mut db_pow = [0.0f32; 2];
        v::vdbcon(&[10.0, 100.0], 1.0, &mut db_amp, true);
        v::vdbcon(&[10.0, 100.0], 1.0, &mut db_pow, false);
        assert!((db_amp[0] - 20.0).abs() < 1e-5);
        assert!((db_pow[0] - 10.0).abs() < 1e-5);
        assert!((db_amp[1] - 40.0).abs() < 1e-5);
        assert!((db_pow[1] - 20.0).abs() < 1e-5);

        // sve golden
        let a: Vec<f32> = (0..100).map(|k| (k as f32 * 0.137).sin()).collect();
        assert_eq!(v::sve(&a).to_bits(), 0x406f_f5d4);
    }

    #[test]
    fn vdsp_conv_dotpr_svesq_and_reverse() {
        let a: Vec<f32> = (0..100).map(|k| (k as f32 * 0.137).sin()).collect();
        let b: Vec<f32> = (0..100).map(|k| (k as f32 * 0.271).cos()).collect();
        assert_eq!(c::dotpr(&a, &b).to_bits(), 0x3faf_4afa);
        assert_eq!(c::svesq(&a).to_bits(), 0x4240_cb4e);

        // conv f_reverse == true matches correlation with explicitly reversed kernel
        let f = [0.1f32, -0.25, 0.5, 0.75, -0.3, 0.2, 0.11, -0.05, 0.03];
        let f_rev: Vec<f32> = f.iter().copied().rev().collect();
        let mut out1 = [0.0f32; 23];
        let mut out2 = [0.0f32; 23];
        c::conv(&a, &f, true, &mut out1);
        c::conv(&a, &f_rev, false, &mut out2);
        for k in 0..23 {
            assert_eq!(out1[k].to_bits(), out2[k].to_bits());
        }

        // conv_d f_reverse == true matches correlation with explicitly reversed kernel
        let ad: Vec<f64> = a.iter().map(|&x| x as f64).collect();
        let fd: Vec<f64> = f.iter().map(|&x| x as f64).collect();
        let fd_rev: Vec<f64> = fd.iter().copied().rev().collect();
        let mut d1 = [0.0f64; 23];
        let mut d2 = [0.0f64; 23];
        c::conv_d(&ad, &fd, true, &mut d1);
        c::conv_d(&ad, &fd_rev, false, &mut d2);
        for k in 0..23 {
            assert_eq!(d1[k].to_bits(), d2[k].to_bits());
        }
    }

    #[test]
    fn vdsp_biquadm_and_tier3_parity() {
        let cf32 = [0.25f32, 0.5, 0.25, -0.6, 0.2];
        let cf64 = cf32.map(|x| x as f64);

        let mut t3 = Biquad3Tier::new(cf32[0], cf32[1], cf32[2], cf32[3], cf32[4]);
        let mut bqm = BiquadmSetup::new(&cf64, 1, 1);

        let x: Vec<f32> = (0..37).map(|i| ((i as f32) * 0.23).sin()).collect();
        let mut y_t3 = vec![0.0f32; 37];
        let mut y_bqm = vec![0.0f32; 37];
        t3.process(&x, &mut y_t3);
        bqm.process(&[&x], &mut [&mut y_bqm], 37);
        for i in 0..37 {
            assert_eq!(y_t3[i].to_bits(), y_bqm[i].to_bits());
        }

        // Verify N == 1 and multi-channel odd/even streaming + reset_state
        let c3: Vec<f64> = (0..3).flat_map(|_| cf64).collect();
        let mut b3 = BiquadmSetup::new(&c3, 1, 3);
        let mut o0 = [0.0f32; 1];
        let mut o1 = [0.0f32; 1];
        let mut o2 = [0.0f32; 1];
        b3.process(&[&[1.0], &[1.0], &[1.0]], &mut [&mut o0, &mut o1, &mut o2], 1);
        assert_eq!(o0[0].to_bits(), o1[0].to_bits());
        assert_eq!(o0[0].to_bits(), o2[0].to_bits());
        b3.reset_state();
        let mut o_a = [0.0f32; 13];
        let mut o_b = [0.0f32; 13];
        let mut o_c = [0.0f32; 13];
        b3.process(&[&x[..13], &x[..13], &x[..13]], &mut [&mut o_a, &mut o_b, &mut o_c], 13);
        assert_eq!(o_a, o_b);
        for i in 0..13 {
            assert!((o_a[i] - o_c[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn vdsp_fft_goldens_and_roundtrips() {
        let mut ir = [0.0f32; 320];
        let mut ii = [0.0f32; 320];
        for k in 0..320 {
            ir[k] = (k as f32) * 0.01;
            ii[k] = -(k as f32) * 0.005;
        }
        let (mut or, mut oi) = ([0.0f32; 320], [0.0f32; 320]);
        let z320_f = DftZop320::new_forward();
        let z320_i = DftZop320::new_inverse();
        z320_f.execute(&ir, &ii, &mut or, &mut oi);
        assert_eq!(or[0].to_bits(), 0x43ff_3332);
        assert_eq!(oi[0].to_bits(), 0xc37f_3332);
        assert_eq!(or[17].to_bits(), 0x4049_8597);
        assert_eq!(oi[17].to_bits(), 0x4124_c2d9);

        let (mut rr, mut ri) = ([0.0f32; 320], [0.0f32; 320]);
        z320_i.execute(&or, &oi, &mut rr, &mut ri);
        for k in 0..320 {
            assert!((rr[k] / 320.0 - ir[k]).abs() < 1e-4);
            assert!((ri[k] / 320.0 - ii[k]).abs() < 1e-4);
        }

        let r640_f = DftZrop640::new_forward();
        let r640_i = DftZrop640::new_inverse();
        r640_f.execute(&ir, &ii, &mut or, &mut oi);
        assert_eq!(or[0].to_bits(), 0x43ff_3332);
        assert_eq!(oi[0].to_bits(), 0x44bf_6666);
        assert_eq!(or[17].to_bits(), 0xc04c_ccf3);
        assert_eq!(oi[17].to_bits(), 0x4115_d1f8);
        r640_i.execute(&or, &oi, &mut rr, &mut ri);
        for k in 0..320 {
            assert!((rr[k] / 1280.0 - ir[k]).abs() < 1e-4);
            assert!((ri[k] / 1280.0 - ii[k]).abs() < 1e-4);
        }

        let mut ir5 = [0.0f32; 512];
        let mut ii5 = [0.0f32; 512];
        for k in 0..512 {
            ir5[k] = (k as f32) * 0.01;
            ii5[k] = -(k as f32) * 0.005;
        }
        let (mut or5, mut oi5) = ([0.0f32; 512], [0.0f32; 512]);
        DftZrop1024::new_inverse().execute(&ir5, &ii5, &mut or5, &mut oi5);
        assert_eq!(or5[0].to_bits(), 0x4523_851e);
        assert_eq!(oi5[0].to_bits(), 0xc35e_e2a0);
        assert_eq!(or5[17].to_bits(), 0xc1ec_957b);
        assert_eq!(oi5[17].to_bits(), 0x41df_fd0e);
    }
}
