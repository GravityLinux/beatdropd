// SPDX-License-Identifier: GPL-2.0-or-later
//! Clean-room bit-exact portable pure-Rust reimplementation of macOS ARM64
//! `libSystem.B.dylib` and Accelerate `vecLib` single-precision math primitives.
//!
//! Only the minimal subset used by the 10-stage acoustic DSP pipeline is ported:
//! - [`expf`], [`exp2f`]
//! - [`tanhf`], [`vvtanhf`]
//! - [`logf`], [`log10f`], [`vvlog10f`]
//! - [`sinf`], [`cosf`]
//! - [`powf`], [`hypotf`]
//!
//! Every FMA (`mul_add`) and non-FMA (`a * b + c`) boundary is preserved
//! verbatim so outputs match the macOS ARM64 C99 reference to literal 0 ULP.

const fn bits_to_f64<const N: usize>(bits: [u64; N]) -> [f64; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    while i < N {
        out[i] = f64::from_bits(bits[i]);
        i += 1;
    }
    out
}

// =========================================================================
// Shared lookup tables (exact IEEE-754 f64 bit patterns)
// =========================================================================

const EXP2_TAB_128: [f64; 128] = bits_to_f64([
    0x3ff0000000000000, 0x3ff0163da9fb3335, 0x3ff02c9a3e778061, 0x3ff04315e86e7f85,
    0x3ff059b0d3158574, 0x3ff0706b29ddf6de, 0x3ff0874518759bc8, 0x3ff09e3ecac6f383,
    0x3ff0b5586cf9890f, 0x3ff0cc922b7247f7, 0x3ff0e3ec32d3d1a2, 0x3ff0fb66affed31b,
    0x3ff11301d0125b51, 0x3ff12abdc06c31cc, 0x3ff1429aaea92de0, 0x3ff15a98c8a58e51,
    0x3ff172b83c7d517b, 0x3ff18af9388c8dea, 0x3ff1a35beb6fcb75, 0x3ff1bbe084045cd4,
    0x3ff1d4873168b9aa, 0x3ff1ed5022fcd91d, 0x3ff2063b88628cd6, 0x3ff21f49917ddc96,
    0x3ff2387a6e756238, 0x3ff251ce4fb2a63f, 0x3ff26b4565e27cdd, 0x3ff284dfe1f56381,
    0x3ff29e9df51fdee1, 0x3ff2b87fd0dad990, 0x3ff2d285a6e4030b, 0x3ff2ecafa93e2f56,
    0x3ff306fe0a31b715, 0x3ff32170fc4cd831, 0x3ff33c08b26416ff, 0x3ff356c55f929ff1,
    0x3ff371a7373aa9cb, 0x3ff38cae6d05d866, 0x3ff3a7db34e59ff7, 0x3ff3c32dc313a8e5,
    0x3ff3dea64c123422, 0x3ff3fa4504ac801c, 0x3ff4160a21f72e2a, 0x3ff431f5d950a897,
    0x3ff44e086061892d, 0x3ff46a41ed1d0057, 0x3ff486a2b5c13cd0, 0x3ff4a32af0d7d3de,
    0x3ff4bfdad5362a27, 0x3ff4dcb299fddd0d, 0x3ff4f9b2769d2ca7, 0x3ff516daa2cf6642,
    0x3ff5342b569d4f82, 0x3ff551a4ca5d920f, 0x3ff56f4736b527da, 0x3ff58d12d497c7fd,
    0x3ff5ab07dd485429, 0x3ff5c9268a5946b7, 0x3ff5e76f15ad2148, 0x3ff605e1b976dc09,
    0x3ff6247eb03a5585, 0x3ff6434634ccc320, 0x3ff6623882552225, 0x3ff68155d44ca973,
    0x3ff6a09e667f3bcd, 0x3ff6c012750bdabf, 0x3ff6dfb23c651a2f, 0x3ff6ff7df9519484,
    0x3ff71f75e8ec5f74, 0x3ff73f9a48a58174, 0x3ff75feb564267c9, 0x3ff780694fde5d3f,
    0x3ff7a11473eb0187, 0x3ff7c1ed0130c132, 0x3ff7e2f336cf4e62, 0x3ff80427543e1a12,
    0x3ff82589994cce13, 0x3ff8471a4623c7ad, 0x3ff868d99b4492ed, 0x3ff88ac7d98a6699,
    0x3ff8ace5422aa0db, 0x3ff8cf3216b5448c, 0x3ff8f1ae99157736, 0x3ff9145b0b91ffc6,
    0x3ff93737b0cdc5e5, 0x3ff95a44cbc8520f, 0x3ff97d829fde4e50, 0x3ff9a0f170ca07ba,
    0x3ff9c49182a3f090, 0x3ff9e86319e32323, 0x3ffa0c667b5de565, 0x3ffa309bec4a2d33,
    0x3ffa5503b23e255d, 0x3ffa799e1330b358, 0x3ffa9e6b5579fdbf, 0x3ffac36bbfd3f37a,
    0x3ffae89f995ad3ad, 0x3ffb0e07298db666, 0x3ffb33a2b84f15fb, 0x3ffb59728de5593a,
    0x3ffb7f76f2fb5e47, 0x3ffba5b030a1064a, 0x3ffbcc1e904bc1d2, 0x3ffbf2c25bd71e09,
    0x3ffc199bdd85529c, 0x3ffc40ab5fffd07a, 0x3ffc67f12e57d14b, 0x3ffc8f6d9406e7b5,
    0x3ffcb720dcef9069, 0x3ffcdf0b555dc3fa, 0x3ffd072d4a07897c, 0x3ffd2f87080d89f2,
    0x3ffd5818dcfba487, 0x3ffd80e316c98398, 0x3ffda9e603db3285, 0x3ffdd321f301b460,
    0x3ffdfc97337b9b5f, 0x3ffe264614f5a129, 0x3ffe502ee78b3ff6, 0x3ffe7a51fbc74c83,
    0x3ffea4afa2a490da, 0x3ffecf482d8e67f1, 0x3ffefa1bee615a27, 0x3fff252b376bba97,
    0x3fff50765b6e4540, 0x3fff7bfdad9cbe14, 0x3fffa7c1819e90d8, 0x3fffd3c22b8f71f1,
]);

const LOG10_TAB_65: [f64; 65] = bits_to_f64([
    0x0000000000000000, 0x3f7b9476a4fcd10f, 0x3f8b5e908eb13790, 0x3f945f4f5acb8be0,
    0x3f9af5f92b00e610, 0x3fa0ba01a8170000, 0x3fa3ed1199a5e425, 0x3fa71483427d2a99,
    0x3faa30a9d609efea, 0x3fad41d5164facb4, 0x3fb02428c1f08016, 0x3fb1a23445501816,
    0x3fb31b3055c47118, 0x3fb48f3ed1df48fb, 0x3fb5fe80488af4fd, 0x3fb769140a2526fd,
    0x3fb8cf183886480d, 0x3fba30a9d609efea, 0x3fbb8de4d3ab3d98, 0x3fbce6e41e463da5,
    0x3fbe3bc1ab0e19fe, 0x3fbf8c9683468191, 0x3fc06cbd67a6c3b6, 0x3fc11142f0811357,
    0x3fc1b3e71ec94f7b, 0x3fc254b4d35e7d3c, 0x3fc2f3b691c5a001, 0x3fc390f6844a0b83,
    0x3fc42c7e7fe3fc02, 0x3fc4c65807e93338, 0x3fc55e8c518b10f8, 0x3fc5f52447255c92,
    0x3fc68a288b60b7fc, 0x3fc71da17c2b7e80, 0x3fc7af97358b9e04, 0x3fc84011944bcb75,
    0x3fc8cf183886480d, 0x3fc95cb2880f45ba, 0x3fc9e8e7b0c0d4be, 0x3fca73beaaaa22f4,
    0x3fcafd3e3a23b680, 0x3fcb856cf1ca3105, 0x3fcc0c5134610e26, 0x3fcc91f1369eb7ca,
    0x3fcd165300e333f7, 0x3fcd997c70da9b47, 0x3fce1b733b0c7381, 0x3fce9c3cec58f807,
    0x3fcf1bdeeb654901, 0x3fcf9a5e79f76ac5, 0x3fd00be05b217844, 0x3fd04a054e139004,
    0x3fd087a0832fa7ac, 0x3fd0c4b457d3193d, 0x3fd1014319e661bd, 0x3fd13d4f0862b2e1,
    0x3fd178da53d1ee01, 0x3fd1b3e71ec94f7b, 0x3fd1ee777e5f0dc3, 0x3fd2288d7a9b2b64,
    0x3fd2622b0ee3b79d, 0x3fd29b522a64b609, 0x3fd2d404b073e27e, 0x3fd30c4478f0835f,
    0x3fd34413509f79ff,
]);

const INVC_128: [f64; 128] = bits_to_f64([
    0x3ff0000000000000, 0x3fefc07f01fc07f0, 0x3fef81f81f81f820, 0x3fef44659e4a4271,
    0x3fef07c1f07c1f08, 0x3feecc07b301ecc0, 0x3fee9131abf0b767, 0x3fee573ac901e574,
    0x3fee1e1e1e1e1e1e, 0x3fede5d6e3f8868a, 0x3fedae6076b981db, 0x3fed77b654b82c34,
    0x3fed41d41d41d41d, 0x3fed0cb58f6ec074, 0x3fecd85689039b0b, 0x3feca4b3055ee191,
    0x3fec71c71c71c71c, 0x3fec3f8f01c3f8f0, 0x3fec0e070381c0e0, 0x3febdd2b899406f7,
    0x3febacf914c1bad0, 0x3feb7d6c3dda338b, 0x3feb4e81b4e81b4f, 0x3feb2036406c80d9,
    0x3feaf286bca1af28, 0x3feac5701ac5701b, 0x3fea98ef606a63be, 0x3fea6d01a6d01a6d,
    0x3fea41a41a41a41a, 0x3fea16d3f97a4b02, 0x3fe9ec8e951033d9, 0x3fe9c2d14ee4a102,
    0x3fe999999999999a, 0x3fe970e4f80cb872, 0x3fe948b0fcd6e9e0, 0x3fe920fb49d0e229,
    0x3fe8f9c18f9c18fa, 0x3fe8d3018d3018d3, 0x3fe8acb90f6bf3aa, 0x3fe886e5f0abb04a,
    0x3fe8618618618618, 0x3fe83c977ab2bedd, 0x3fe8181818181818, 0x3fe7f405fd017f40,
    0x3fe7d05f417d05f4, 0x3fe7ad2208e0ecc3, 0x3fe78a4c8178a4c8, 0x3fe767dce434a9b1,
    0x3fe745d1745d1746, 0x3fe724287f46debc, 0x3fe702e05c0b8170, 0x3fe6e1f76b4337c7,
    0x3fe6c16c16c16c17, 0x3fe6a13cd1537290, 0x3fe6816816816817, 0x3fe661ec6a5122f9,
    0x3fe642c8590b2164, 0x3fe623fa77016240, 0x3fe6058160581606, 0x3fe5e75bb8d015e7,
    0x3fe5c9882b931057, 0x3fe5ac056b015ac0, 0x3fe58ed2308158ed, 0x3fe571ed3c506b3a,
    0x3fe5555555555555, 0x3fe5390948f40feb, 0x3fe51d07eae2f815, 0x3fe5015015015015,
    0x3fe4e5e0a72f0539, 0x3fe4cab88725af6e, 0x3fe4afd6a052bf5b, 0x3fe49539e3b2d067,
    0x3fe47ae147ae147b, 0x3fe460cbc7f5cf9a, 0x3fe446f86562d9fb, 0x3fe42d6625d51f87,
    0x3fe4141414141414, 0x3fe3fb013fb013fb, 0x3fe3e22cbce4a902, 0x3fe3c995a47babe7,
    0x3fe3b13b13b13b14, 0x3fe3991c2c187f63, 0x3fe3813813813814, 0x3fe3698df3de0748,
    0x3fe3521cfb2b78c1, 0x3fe33ae45b57bcb2, 0x3fe323e34a2b10bf, 0x3fe30d190130d190,
    0x3fe2f684bda12f68, 0x3fe2e025c04b8097, 0x3fe2c9fb4d812ca0, 0x3fe2b404ad012b40,
    0x3fe29e4129e4129e, 0x3fe288b01288b013, 0x3fe27350b8812735, 0x3fe25e22708092f1,
    0x3fe2492492492492, 0x3fe23456789abcdf, 0x3fe21fb78121fb78, 0x3fe20b470c67c0d9,
    0x3fe1f7047dc11f70, 0x3fe1e2ef3b3fb874, 0x3fe1cf06ada2811d, 0x3fe1bb4a4046ed29,
    0x3fe1a7b9611a7b96, 0x3fe19453808ca29c, 0x3fe1811811811812, 0x3fe16e0689427379,
    0x3fe15b1e5f75270d, 0x3fe1485f0e0acd3b, 0x3fe135c81135c811, 0x3fe12358e75d3033,
    0x3fe1111111111111, 0x3fe0fef010fef011, 0x3fe0ecf56be69c90, 0x3fe0db20a88f4696,
    0x3fe0c9714fbcda3b, 0x3fe0b7e6ec259dc8, 0x3fe0a6810a6810a7, 0x3fe0953f39010954,
    0x3fe0842108421084, 0x3fe073260a47f7c6, 0x3fe0624dd2f1a9fc, 0x3fe05197f7d73404,
    0x3fe0410410410410, 0x3fe03091b51f5e1a, 0x3fe0204081020408, 0x3fe0101010101010,
]);

const LOG_T_128: [f64; 128] = bits_to_f64([
    0x0000000000000000, 0x3f7fe02a6b106789, 0x3f8fc0a8b0fc03e4, 0x3f97b91b07d5b11b,
    0x3f9f829b0e783300, 0x3fa39e87b9febd60, 0x3fa77458f632dcfc, 0x3fab42dd711971bf,
    0x3faf0a30c01162a6, 0x3fb16536eea37ae1, 0x3fb341d7961bd1d1, 0x3fb51b073f06183f,
    0x3fb6f0d28ae56b4c, 0x3fb8c345d6319b21, 0x3fba926d3a4ad563, 0x3fbc5e548f5bc743,
    0x3fbe27076e2af2e6, 0x3fbfec9131dbeabb, 0x3fc0d77e7cd08e59, 0x3fc1b72ad52f67a0,
    0x3fc29552f81ff523, 0x3fc371fc201e8f74, 0x3fc44d2b6ccb7d1e, 0x3fc526e5e3a1b438,
    0x3fc5ff3070a793d4, 0x3fc6d60fe719d21d, 0x3fc7ab890210d909, 0x3fc87fa06520c911,
    0x3fc9525a9cf456b4, 0x3fca23bc1fe2b563, 0x3fcaf3c94e80bff3, 0x3fcbc286742d8cd6,
    0x3fcc8ff7c79a9a22, 0x3fcd5c216b4fbb91, 0x3fce27076e2af2e6, 0x3fcef0adcbdc5936,
    0x3fcfb9186d5e3e2b, 0x3fd0402594b4d041, 0x3fd0a324e27390e3, 0x3fd1058bf9ae4ad5,
    0x3fd1675cababa60e, 0x3fd1c898c16999fb, 0x3fd22941fbcf7966, 0x3fd2895a13de86a3,
    0x3fd2e8e2bae11d31, 0x3fd347dd9a987d55, 0x3fd3a64c556945ea, 0x3fd404308686a7e4,
    0x3fd4618bc21c5ec2, 0x3fd4be5f957778a1, 0x3fd51aad872df82d, 0x3fd5767717455a6c,
    0x3fd5d1bdbf5809ca, 0x3fd62c82f2b9c795, 0x3fd686c81e9b14af, 0x3fd6e08eaa2ba1e4,
    0x3fd739d7f6bbd007, 0x3fd792a55fdd47a2, 0x3fd7eaf83b82afc3, 0x3fd842d1da1e8b17,
    0x3fd89a3386c1425b, 0x3fd8f11e873662c7, 0x3fd947941c2116fb, 0x3fd99d958117e08b,
    0x3fd9f323ecbf984c, 0x3fda484090e5bb0a, 0x3fda9cec9a9a084a, 0x3fdaf1293247786b,
    0x3fdb44f77bcc8f63, 0x3fdb9858969310fb, 0x3fdbeb4d9da71b7c, 0x3fdc3dd7a7cdad4d,
    0x3fdc8ff7c79a9a22, 0x3fdce1af0b85f3eb, 0x3fdd32fe7e00ebd5, 0x3fdd83e7258a2f3e,
    0x3fddd46a04c1c4a1, 0x3fde24881a7c6c26, 0x3fde744261d68788, 0x3fdec399d2468cc0,
    0x3fdf128f5faf06ed, 0x3fdf6123fa7028ac, 0x3fdfaf588f78f31f, 0x3fdffd2e0857f498,
    0x3fe02552a5a5d0ff, 0x3fe04bdf9da926d2, 0x3fe0723e5c1cdf40, 0x3fe0986f4f573521,
    0x3fe0be72e4252a83, 0x3fe0e44985d1cc8c, 0x3fe109f39e2d4c97, 0x3fe12f719593efbc,
    0x3fe154c3d2f4d5ea, 0x3fe179eabbd899a1, 0x3fe19ee6b467c96f, 0x3fe1c3b81f713c25,
    0x3fe1e85f5e7040d0, 0x3fe20cdcd192ab6e, 0x3fe23130d7bebf43, 0x3fe2555bce98f7cb,
    0x3fe2795e1289b11b, 0x3fe29d37fec2b08b, 0x3fe2c0e9ed448e8c, 0x3fe2e47436e40268,
    0x3fe307d7334f10be, 0x3fe32b1339121d71, 0x3fe34e289d9ce1d3, 0x3fe37117b54747b6,
    0x3fe393e0d3562a1a, 0x3fe3b68449fffc23, 0x3fe3d9026a7156fb, 0x3fe3fb5b84d16f42,
    0x3fe41d8fe84672ae, 0x3fe43f9fe2f9ce67, 0x3fe4618bc21c5ec2, 0x3fe48353d1ea88df,
    0x3fe4a4f85db03ebb, 0x3fe4c679afccee3a, 0x3fe4e7d811b75bb1, 0x3fe50913cc01686b,
    0x3fe52a2d265bc5ab, 0x3fe54b2467999498, 0x3fe56bf9d5b3f399, 0x3fe58cadb5cd7989,
    0x3fe5ad404c359f2d, 0x3fe5cdb1dc6c1765, 0x3fe5ee02a9241675, 0x3fe60e32f44788d9,
]);

const LOG2_T_128: [f64; 128] = bits_to_f64([
    0x0000000000000000, 0x3f86fe50b6ef0851, 0x3f96e79685c2d22a, 0x3fa11cd1d5133413,
    0x3fa6bad3758efd87, 0x3fac4dfab90aab5f, 0x3fb0eb389fa29f9b, 0x3fb3aa2fdd27f1c3,
    0x3fb663f6fac91316, 0x3fb918a16e46335b, 0x3fbbc84240adabba, 0x3fbe72ec117fa5b2,
    0x3fc08c588cda79e4, 0x3fc1dcd197552b7b, 0x3fc32ae9e278ae1a, 0x3fc476a9f983f74d,
    0x3fc5c01a39fbd688, 0x3fc70742d4ef027f, 0x3fc84c2bd02f03b3, 0x3fc98edd077e70df,
    0x3fcacf5e2db4ec94, 0x3fcc0db6cdd94dee, 0x3fcd49ee4c325970, 0x3fce840be74e6a4d,
    0x3fcfbc16b902680a, 0x3fd0790adbb03009, 0x3fd11307dad30b76, 0x3fd1ac05b291f070,
    0x3fd24407ab0e073a, 0x3fd2db10fc4d9aaf, 0x3fd37124cea4cded, 0x3fd406463b1b0449,
    0x3fd49a784bcd1b8b, 0x3fd52dbdfc4c96b3, 0x3fd5c01a39fbd688, 0x3fd6518fe4677ba7,
    0x3fd6e221cd9d0cde, 0x3fd771d2ba7efb3c, 0x3fd800a563161c54, 0x3fd88e9c72e0b226,
    0x3fd91bba891f1709, 0x3fd9a802391e232f, 0x3fda33760a7f6051, 0x3fdabe18797f1f49,
    0x3fdb47ebf73882a1, 0x3fdbd0f2e9e79031, 0x3fdc592fad295b56, 0x3fdce0a4923a587d,
    0x3fdd6753e032ea0f, 0x3fdded3fd442364c, 0x3fde726aa1e754d2, 0x3fdef6d67328e220,
    0x3fdf7a8568cb06cf, 0x3fdffd799a83ff9b, 0x3fe03fda8b97997f, 0x3fe0809cf27f703d,
    0x3fe0c10500d63aa6, 0x3fe10113b153c8ea, 0x3fe140c9faa1e544, 0x3fe18028cf72976a,
    0x3fe1bf311e95d00e, 0x3fe1fde3d30e8126, 0x3fe23c41d42727c8, 0x3fe27a4c0585cbf8,
    0x3fe2b803473f7ad1, 0x3fe2f56875eb3f26, 0x3fe3327c6ab49ca7, 0x3fe36f3ffb6d9162,
    0x3fe3abb3faa02167, 0x3fe3e7d9379f7016, 0x3fe423b07e986aa9, 0x3fe45f3a98a20739,
    0x3fe49a784bcd1b8b, 0x3fe4d56a5b33cec4, 0x3fe510118708a8f9, 0x3fe54a6e8ca5438e,
    0x3fe5848226989d34, 0x3fe5be4d0cb51435, 0x3fe5f7cff41e09af, 0x3fe6310b8f553048,
    0x3fe66a008e4788cc, 0x3fe6a2af9e5a0f0a, 0x3fe6db196a76194a, 0x3fe7133e9b156c7c,
    0x3fe74b1fd64e0754, 0x3fe782bdbfdda657, 0x3fe7ba18f93502e4, 0x3fe7f1322182cf16,
    0x3fe82809d5be7073, 0x3fe85ea0b0b27b26, 0x3fe894f74b06ef8b, 0x3fe8cb0e3b4b3bbe,
    0x3fe900e6160002cd, 0x3fe9367f6da0ab2f, 0x3fe96bdad2acb5f6, 0x3fe9a0f8d3b0e050,
    0x3fe9d5d9fd5010b3, 0x3fea0a7eda4c112d, 0x3fea3ee7f38e181f, 0x3fea7315d02f20c8,
    0x3feaa708f58014d3, 0x3feadac1e711c833, 0x3feb0e4126bcc86c, 0x3feb418734a9008c,
    0x3feb74948f5532da, 0x3feba769b39e4964, 0x3febda071cc67e6e, 0x3fec0c6d447c5dd3,
    0x3fec3e9ca2e1a055, 0x3fec7095ae91e1c7, 0x3feca258dca93316, 0x3fecd3e6a0ca8907,
    0x3fed053f6d260896, 0x3fed3663b27f31d5, 0x3fed6753e032ea0f, 0x3fed9810643d6615,
    0x3fedc899ab3ff56c, 0x3fedf8f02086af2c, 0x3fee29142e0e0140, 0x3fee59063c8822ce,
    0x3fee88c6b3626a73, 0x3feeb855f8ca88fb, 0x3feee7b471b3a950, 0x3fef16e281db7630,
    0x3fef45e08bcf0655, 0x3fef74aef0efafae, 0x3fefa34e1177c233, 0x3fefd1be4c7f2af9,
]);

const INVPI_HI_53: [f64; 53] = bits_to_f64([
    0x3fd45f306e000000, 0xbfc7419f24000000, 0xbfad067c92000000, 0x3f77cc1b72000000,
    0xbf6067c91b000000, 0xbf09f246c7000000, 0xbf09f246c7000000, 0xbf09f246c7000000,
    0x3ee836e4e4000000, 0xbecf246c6f000000, 0x3e7b727221000000, 0x3e7b727221000000,
    0xbe5236377d000000, 0x3e4b939105000000, 0xbe21b1bbeb000000, 0xbdeb1bbead000000,
    0xbdeb1bbead000000, 0x3dc391054a000000, 0x3d9c882a54000000, 0xbd6bbead60000000,
    0xbd6bbead60000000, 0x3d41054a7f000000, 0x3d0054a7f1000000, 0x3d0054a7f1000000,
    0x3ca529fc27000000, 0x3ca529fc27000000, 0x3ca529fc27000000, 0x3c84a7f09d000000,
    0x3c629fc275000000, 0x3c34fe13ac000000, 0xbc2603d8a8000000, 0xbc080f62a1000000,
    0x3befc2757d000000, 0xbb7ec54170000000, 0xbb7ec54170000000, 0xbb7ec54170000000,
    0x3b33abe8fb000000, 0x3b33abe8fb000000, 0xbb28a82e0b000000, 0x3b0d5f47d5000000,
    0xbad505c159000000, 0x3ac5f47d4d000000, 0x3aa7d1f535000000, 0x3a8f47d4d3000000,
    0xba37056591000000, 0xba37056591000000, 0x3a21f534de000000, 0x39ef534ddc000000,
    0x39ef534ddc000000, 0xb99596447e000000, 0xb99596447e000000, 0x3984d37703000000,
    0x39634ddc0e000000,
]);

const INVPI_LO_53: [f64; 53] = bits_to_f64([
    0xbdeb1bbead603d8b, 0xbdeb1bbead603d8b, 0x3dc391054a7f09d6, 0x3d9c882a53f84eb0,
    0xbd6bbead603d8a83, 0x3d0054a7f09d5f48, 0x3d0054a7f09d5f48, 0x3d0054a7f09d5f48,
    0x3d0054a7f09d5f48, 0x3ca529fc2757d1f5, 0xbc95ac07b1505c16, 0xbc95ac07b1505c16,
    0xbc76b01ec5417056, 0x3c629fc2757d1f53, 0x3c34fe13abe8fa9a, 0xbc080f62a0b82b2d,
    0xbc080f62a0b82b2d, 0x3befc2757d1f534e, 0xbb7ec54170565912, 0xbb7ec54170565912,
    0xbb7ec54170565912, 0x3b33abe8fa9a6ee0, 0xbb28a82e0acb223f, 0xbb28a82e0acb223f,
    0x3ac5f47d4d377037, 0x3ac5f47d4d377037, 0x3ac5f47d4d377037, 0x3aa7d1f534ddc0db,
    0x3a8f47d4d377036e, 0xba370565911f924f, 0xba370565911f924f, 0x3a21f534ddc0db63,
    0x39ef534ddc0db629, 0xb99596447e493ad5, 0xb99596447e493ad5, 0xb99596447e493ad5,
    0xb9596447e493ad4d, 0xb9596447e493ad4d, 0x393a6ee06db14acd, 0xb916447e493ad4ce,
    0xb8f911f924eb5336, 0x38dbb81b6c52b328, 0xb8b11f924eb53362, 0x38adc0db6295993c,
    0xb83f924eb53361de, 0xb83f924eb53361de, 0xb83f924eb53361de, 0x37db6c52b3278872,
    0x37db6c52b3278872, 0xb7b24eb53361de38, 0xb7b24eb53361de38, 0x37ab6295993c4390,
    0xb78275a99b0ef1bf,
]);

// =========================================================================
// 1. expf & exp2f
// =========================================================================

#[inline(always)]
fn expf_kernel_d(xd: f64) -> f64 {
    const INV_LN2_128: f64 = f64::from_bits(0x40671547652b82fe); // 0x1.71547652b82fep+7
    const LN2_128_HI: f64 = f64::from_bits(0x3f762e42fefa39ef); // 0x1.62e42fefa39efp-8
    const LN2_128_LO: f64 = f64::from_bits(0x3c0abc9e3b39803f); // 0x1.abc9e3b39803fp-63
    const C1: f64 = f64::from_bits(0x3ff00000f5e88d12); // 0x1.00000f5e88d12p+0

    let kd = (xd * INV_LN2_128).round_ties_even();
    let k = kd as i64;
    let r = (-kd).mul_add(LN2_128_LO, (-kd).mul_add(LN2_128_HI, xd));

    // Floor division k = 128*m + j with j in [0, 127].
    let m = k >> 7;
    let j = (k & 127) as usize;

    let tu = EXP2_TAB_128[j]
        .to_bits()
        .wrapping_add((m as u64).wrapping_shl(52));
    let s = f64::from_bits(tu);
    let poly = r.mul_add(r.mul_add(0.5, C1), 1.0);
    s * poly
}

/// Bit-exact macOS ARM64 `expf`.
pub fn expf(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;

    if ax >= 0x7f80_0000 {
        if ax > 0x7f80_0000 {
            return x + x;
        }
        return if (ux & 0x8000_0000) != 0 {
            0.0
        } else {
            f32::INFINITY
        };
    }
    if x > f32::from_bits(0x42b1_7217) {
        return f32::INFINITY;
    }
    if x < f32::from_bits(0xc2cf_f1b4) {
        return 0.0;
    }
    expf_kernel_d(x as f64) as f32
}

/// Bit-exact macOS ARM64 `exp2f`.
pub fn exp2f(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax == 0 {
        return 1.0;
    }
    if ax >= 0x7f80_0000 {
        if ax > 0x7f80_0000 {
            return x + x;
        }
        return if (ux >> 31) != 0 { 0.0 } else { x };
    }
    if x >= 128.0 {
        return f32::from_bits(0x7f80_0000);
    }
    if x <= -150.0 {
        return 0.0;
    }

    let dx = x as f64;
    let kd = (dx * 128.0).round_ties_even();
    let k = kd as i64;
    let r = dx - kd * (1.0 / 128.0);
    let j = (k & 127) as usize;
    let e = k >> 7;

    let tb = EXP2_TAB_128[j]
        .to_bits()
        .wrapping_add((e as u64).wrapping_shl(52));
    let scale = f64::from_bits(tb);

    const E1: f64 = f64::from_bits(0x3fe62e4453e10400); // 0x1.62e4453e10400p-1
    const E2: f64 = f64::from_bits(0x3fcebfbdff280000); // 0x1.ebfbdff280000p-3
    (scale * r.mul_add(r.mul_add(E2, E1), 1.0)) as f32
}

// =========================================================================
// 2. tanhf & vvtanhf
// =========================================================================

#[inline(always)]
fn tanhf_horner11(x: f32, c: &[u32; 5]) -> f32 {
    let x2 = x * x;
    let p = x2.mul_add(
        x2.mul_add(
            x2.mul_add(
                x2.mul_add(f32::from_bits(c[4]), f32::from_bits(c[3])),
                f32::from_bits(c[2]),
            ),
            f32::from_bits(c[1]),
        ),
        f32::from_bits(c[0]),
    );
    x.mul_add(x2 * p, x)
}

/// Bit-exact macOS ARM64 `tanhf`.
pub fn tanhf(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    let sgn = ux & 0x8000_0000;

    if ax >= 0x7f80_0000 {
        if ax > 0x7f80_0000 {
            return x + x;
        }
        return f32::from_bits(sgn | 0x3f80_0000);
    }
    if ax < 0x3980_0000 {
        return x;
    }
    if ax < 0x3e00_0000 {
        let x2 = x * x;
        return x.mul_add(
            x2 * f32::from_bits(0x3e07_5604).mul_add(x2, f32::from_bits(0xbeaa_a9ed)),
            x,
        );
    }
    if ax < 0x3f00_0000 {
        const C1: [u32; 5] = [
            0xbeaa_aaa6,
            0x3e08_8701,
            0xbd5c_b058,
            0x3cad_d2b4,
            0xbbd6_21d2,
        ];
        return tanhf_horner11(x, &C1);
    }
    if ax < 0x3f40_0000 {
        const C2: [u32; 5] = [
            0xbeaa_a8ae,
            0x3e08_51d2,
            0xbd58_5d60,
            0x3c99_1673,
            0xbb88_3ecc,
        ];
        return tanhf_horner11(x, &C2);
    }
    if ax >= 0x4110_2cb4 {
        return f32::from_bits(sgn | 0x3f80_0000);
    }

    let fx = f32::from_bits(ax);
    let e = expf_kernel_d(-2.0 * (fx as f64));
    let r = ((1.0 - e) / (1.0 + e)) as f32;
    f32::from_bits(r.to_bits() | sgn)
}

#[inline(always)]
fn vvexpm1f_pos(u: f32) -> f32 {
    const INV_LN2: f32 = f32::from_bits(0x3fb8_aa3b);
    const LN2_HI: f32 = f32::from_bits(0x3f31_7000);
    const LN2_LO: f32 = f32::from_bits(0x3805_fdf4);

    let kf = (u * INV_LN2).round_ties_even();
    let ki = kf as i32;
    let r = (-kf).mul_add(LN2_LO, (-kf).mul_add(LN2_HI, u));
    let r2 = r * r;

    let p = r.mul_add(
        r.mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(f32::from_bits(0x3950_6967), f32::from_bits(0x3ab7_43ce)),
                    f32::from_bits(0x3c08_8908),
                ),
                f32::from_bits(0x3d2a_a9c1),
            ),
            f32::from_bits(0x3e2a_aaaa),
        ),
        0.5,
    );
    let p = r2.mul_add(p, r);
    if ki == 0 {
        return p;
    }

    let scale = f32::from_bits(((ki + 127) as u32) << 23);
    scale.mul_add(1.0 + p, -1.0)
}

#[inline(always)]
fn vvtanhf_scalar(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    let sgn = ux & 0x8000_0000;

    if ax >= 0x7f80_0000 {
        if ax > 0x7f80_0000 {
            return x + x;
        }
        return f32::from_bits(sgn | 0x3f80_0000);
    }
    if ax >= 0x4110_2cb4 {
        return f32::from_bits(sgn | 0x3f80_0000);
    }
    if ax < 0x3335_04f4 {
        return x;
    }

    let fx = f32::from_bits(ax);
    let m = vvexpm1f_pos(2.0 * fx);
    let r = m / (m + 2.0);
    f32::from_bits(r.to_bits() | sgn)
}

/// Bit-exact macOS ARM64 Accelerate `vvtanhf`.
pub fn vvtanhf(out: &mut [f32], input: &[f32]) {
    for (o, &x) in out.iter_mut().zip(input.iter()) {
        *o = vvtanhf_scalar(x);
    }
}

// =========================================================================
// 3. logf, log10f, vvlog10f
// =========================================================================

/// Bit-exact macOS ARM64 `logf`.
pub fn logf(mut x: f32) -> f32 {
    let mut ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax == 0 {
        return f32::from_bits(0xff80_0000);
    }
    if ax > 0x7f80_0000 {
        return x;
    }
    if ux >= 0x8000_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if ux == 0x7f80_0000 {
        return x;
    }

    let mut e: i32 = 0;
    if ux < 0x0080_0000 {
        x *= f32::from_bits(0x4b80_0000); // 2^24
        ux = x.to_bits();
        e = -24;
    }

    e += ((ux >> 23) as i32) - 127;
    let mant = ux & 0x007f_ffff;
    let mut j = ((mant + 0x8000) >> 16) as usize;
    let mut m = f32::from_bits(0x3f80_0000 | mant) as f64;
    if j == 128 {
        j = 0;
        e += 1;
        m *= 0.5;
    }

    let r = m.mul_add(INVC_128[j], -1.0);
    const C1: f64 = f64::from_bits(0x3fefffffffff6c3a); // 0x1.fffffffff6c3ap-1
    const C2: f64 = f64::from_bits(0xbfe0000600200000); // -0x1.0000600200000p-1
    const C3: f64 = f64::from_bits(0x3fd5556160000000); // 0x1.5556160000000p-2
    const LN2: f64 = f64::from_bits(0x3fe62e42fefa39ef); // 0x1.62e42fefa39efp-1
    let poly = r * r.mul_add(r.mul_add(C3, C2), C1);
    (e as f64).mul_add(LN2, LOG_T_128[j] + poly) as f32
}

/// Bit-exact macOS ARM64 `log10f`.
pub fn log10f(mut x: f32) -> f32 {
    let mut ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;

    if ax == 0 {
        return f32::NEG_INFINITY;
    }
    if ax > 0x7f80_0000 {
        return x;
    }
    if ux >= 0x8000_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if ux == 0x7f80_0000 {
        return f32::INFINITY;
    }
    if ux == 0x3f80_0000 {
        return 0.0;
    }

    let mut exp_bias: i32 = 0;
    if ux < 0x0080_0000 {
        x *= f32::from_bits(0x4b80_0000); // 2^24
        ux = x.to_bits();
        exp_bias = -24;
    }

    let mut e = ((ux >> 23) as i32) - 127 + exp_bias;
    let mant = ux & 0x007f_ffff;
    let m = f32::from_bits(0x3f80_0000 | mant) as f64;

    let mut j = ((mant + 0x0001_0000) >> 17) as usize;
    let c = if j == 64 {
        j = 0;
        e += 1;
        2.0
    } else {
        1.0 + (j as f64) * (1.0 / 64.0)
    };
    let r = (m - c) / c;

    let poly = r.mul_add(1.0 / 7.0, -1.0 / 6.0);
    let poly = r.mul_add(poly, 1.0 / 5.0);
    let poly = r.mul_add(poly, -1.0 / 4.0);
    let poly = r.mul_add(poly, 1.0 / 3.0);
    let poly = r.mul_add(poly, -0.5);
    let ln1pr = (r * r).mul_add(poly, r);

    const LOG10_2_HI: f64 = f64::from_bits(0x3fd34413509f79ff); // 0x1.34413509f79ffp-2
    const LOG10_2_LO: f64 = f64::from_bits(0xbc49dc1da994fd21); // -0x1.9dc1da994fd21p-59
    const LOG10_E: f64 = f64::from_bits(0x3fdbcb7b1526e50e); // 0x1.bcb7b1526e50ep-2

    let lo = (e as f64).mul_add(LOG10_2_LO, LOG10_E.mul_add(ln1pr, LOG10_TAB_65[j]));
    let y = (e as f64).mul_add(LOG10_2_HI, lo);
    y as f32
}

const VVLOG2_INVC: [u32; 9] = [
    0x3fba_8deb,
    0x3faa_d23b,
    0x3f9d_7339,
    0x3f92_c6ac,
    0x3f88_27e9,
    0x3f80_0000,
    0x3f64_2f47,
    0x3f4d_34fa,
    0x3f3a_8deb,
];

const VVLOG2_T: [u32; 9] = [
    0xbf0b_1fb1,
    0xbed5_2af4,
    0xbe98_f5dc,
    0xbe4a_3655,
    0xbdb6_8248,
    0x0000_0000,
    0x3e29_ecac,
    0x3ea3_5c65,
    0x3ee9_c09e,
];

#[inline(always)]
fn vvlog2f_scalar(mut x: f32) -> f32 {
    let mut ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax == 0 {
        return f32::from_bits(0xff80_0000);
    }
    if ax > 0x7f80_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if ux >= 0x8000_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if ux == 0x7f80_0000 {
        return x;
    }

    let mut e: i32 = 0;
    if ux < 0x0080_0000 {
        x *= f32::from_bits(0x4b80_0000); // 2^24
        ux = x.to_bits();
        e = -24;
    }

    let u_adj = ux.wrapping_sub(0x3f35_04f4);
    e += (u_adj as i32) >> 23;
    let um = (u_adj & 0x007f_ffff).wrapping_add(0x3f35_04f4);
    let m = f32::from_bits(um);
    let idx = (((um + 0x0008_0000) >> 20) - 0x3f3) as usize;

    let r = m.mul_add(f32::from_bits(VVLOG2_INVC[idx]), -1.0);
    let r2 = r * r;
    let r5 = (r2 * r2) * r;
    let p03 = r2.mul_add(
        r.mul_add(f32::from_bits(0xbeb9_2e1d), f32::from_bits(0x3ef6_3993)),
        r.mul_add(f32::from_bits(0xbf38_aa2d), f32::from_bits(0x3fb8_aa3b)),
    );
    let base = r5.mul_add(
        f32::from_bits(0x3e92_0aa6),
        (e as f32) + f32::from_bits(VVLOG2_T[idx]),
    );
    (r * p03) + base
}

#[inline(always)]
pub(crate) fn vvlog10f_scalar(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax == 0 {
        return f32::from_bits(0xff80_0000);
    }
    if ax > 0x7f80_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if ux >= 0x8000_0000 {
        return f32::from_bits(0x7fc0_0000);
    }
    if ux == 0x7f80_0000 {
        return x;
    }
    f32::from_bits(0x3e9a_209b) * vvlog2f_scalar(x)
}

/// Bit-exact macOS ARM64 Accelerate `vvlog10f`.
pub fn vvlog10f(out: &mut [f32], input: &[f32]) {
    for (o, &x) in out.iter_mut().zip(input.iter()) {
        *o = vvlog10f_scalar(x);
    }
}

// =========================================================================
// 4. sinf & cosf
// =========================================================================

const INV_PIO2: f64 = f64::from_bits(0x3fe45f306dc9c883); // 0x1.45f306dc9c883p-1
const PIO2_HI: f64 = f64::from_bits(0x3ff921fb54442d18); // 0x1.921fb54442d18p+0
const PIO2_LO: f64 = f64::from_bits(0x3c91a62633145c07); // 0x1.1a62633145c07p-54

const F_S3: f64 = f64::from_bits(0xbfc555545268a223); // -0x1.555545268a223p-3
const F_S5: f64 = f64::from_bits(0x3f811073afd1f190); //  0x1.11073afd1f190p-7
const F_S7: f64 = f64::from_bits(0xbf29943e0ff37046); // -0x1.9943e0ff37046p-13

const F_C2: f64 = f64::from_bits(0xbfdffffffcb82e30); // -0x1.ffffffcb82e30p-2
const F_C4: f64 = f64::from_bits(0x3fa55553c78983f6); //  0x1.55553c78983f6p-5
const F_C6: f64 = f64::from_bits(0xbf56c07f16911077); // -0x1.6c07f16911077p-10
const F_C8: f64 = f64::from_bits(0x3ef99169fcb075bd); //  0x1.99169fcb075bdp-16

const L_P1: f64 = f64::from_bits(0x400921fb54442d17); //  0x1.921fb54442d17p+1
const L_P3: f64 = f64::from_bits(0xc014abbb5f416f47); // -0x1.4abbb5f416f47p+2
const L_P5: f64 = f64::from_bits(0x40046664446d79f2); //  0x1.46664446d79f2p+1
const L_P7: f64 = f64::from_bits(0xbfe3208fcaa3cb51); // -0x1.3208fcaa3cb51p-1
const L_P9: f64 = f64::from_bits(0x3fb39502de6d147c); //  0x1.39502de6d147cp-4

#[inline(always)]
fn eval_s7(r: f64) -> f64 {
    let r2 = r * r;
    (r * r2).mul_add(r2.mul_add(r2.mul_add(F_S7, F_S5), F_S3), r)
}

#[inline(always)]
fn eval_c8(r: f64) -> f64 {
    let r2 = r * r;
    r2.mul_add(r2.mul_add(r2.mul_add(r2.mul_add(F_C8, F_C6), F_C4), F_C2), 1.0)
}

#[inline(always)]
fn eval_pf9(f: f64) -> f64 {
    let f2 = f * f;
    f * f2.mul_add(
        f2.mul_add(f2.mul_add(f2.mul_add(L_P9, L_P7), L_P5), L_P3),
        L_P1,
    )
}

/// Bit-exact macOS ARM64 `sinf`.
pub fn sinf(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax == 0 {
        return x;
    }
    if ax >= 0x7f80_0000 {
        return if ax == 0x7f80_0000 {
            f32::from_bits(0x7fc0_0000)
        } else {
            x + x
        };
    }

    if ax <= 0x42f0_0000 {
        let dx = x as f64;
        let qd = (dx * INV_PIO2).round_ties_even();
        let q = qd as i64;
        let r = (-qd).mul_add(PIO2_HI, dx);
        let mut res = if (q & 1) != 0 { eval_c8(r) } else { eval_s7(r) };
        if (q & 2) != 0 {
            res = -res;
        }
        return res as f32;
    }

    let e = ((ax >> 23) as i32) - 127;
    let idx = if e >= 25 { ((e - 23) >> 1) as usize } else { 0 };
    let dx = x as f64;
    let q_hi = dx * INVPI_HI_53[idx];
    let q = q_hi.round_ties_even();
    let mut f = dx.mul_add(INVPI_LO_53[idx], q_hi - q);
    if ((q as i64) & 1) != 0 {
        f = -f;
    }
    eval_pf9(f) as f32
}

/// Bit-exact macOS ARM64 `cosf`.
pub fn cosf(x: f32) -> f32 {
    let ux = x.to_bits();
    let ax = ux & 0x7fff_ffff;
    if ax >= 0x7f80_0000 {
        if ax == 0x7f80_0000 {
            return f32::from_bits(0x7fc0_0000);
        }
        let pax = f32::from_bits(ax);
        return pax + pax;
    }

    if ax < 0x4c80_0000 {
        let dx = f32::from_bits(ax) as f64;
        let qd = (dx * INV_PIO2).round_ties_even();
        let q = qd as i64;
        let mut r = (-qd).mul_add(PIO2_HI, dx);
        if ax > 0x42f0_0000 {
            r = (-qd).mul_add(PIO2_LO, r);
        }
        let mut res = if (q & 1) != 0 { eval_s7(r) } else { eval_c8(r) };
        if ((q + 1) & 2) != 0 {
            res = -res;
        }
        return res as f32;
    }

    let e = ((ax >> 23) as i32) - 127;
    let idx = ((e - 23) >> 1) as usize;
    let dx = f32::from_bits(ax) as f64;
    let q_hi = dx * INVPI_HI_53[idx];
    let q = (q_hi + 0.5).round_ties_even();
    let mut f = dx.mul_add(INVPI_LO_53[idx], (q_hi + 0.5) - q);
    if ((q as i64) & 1) != 0 {
        f = -f;
    }
    eval_pf9(f) as f32
}

// =========================================================================
// 5. powf & hypotf
// =========================================================================

/// Returns 0 if not an integer, 1 if odd integer, 2 if even integer (for finite `y`).
#[inline(always)]
fn classify_int_f(y: f32) -> i32 {
    let uy = y.to_bits() & 0x7fff_ffff;
    if uy == 0 {
        return 2;
    }
    let e = ((uy >> 23) as i32) - 127;
    if e < 0 {
        return 0;
    }
    if e >= 24 {
        return 2;
    }
    let shift = (23 - e) as u32;
    let frac_mask = (1u32 << shift) - 1;
    if (uy & frac_mask) != 0 {
        return 0;
    }
    let mant = (uy & 0x007f_ffff) | 0x0080_0000;
    if ((mant >> shift) & 1) != 0 { 1 } else { 2 }
}

/// Bit-exact macOS ARM64 `powf`.
pub fn powf(x: f32, y: f32) -> f32 {
    let ux = x.to_bits();
    let uy = y.to_bits();
    let ax = ux & 0x7fff_ffff;
    let ay = uy & 0x7fff_ffff;

    if ux == 0x3f80_0000 || ay == 0 {
        return 1.0;
    }
    if ay > 0x7f80_0000 {
        return y + y;
    }
    if ax > 0x7f80_0000 {
        return x + x;
    }
    if uy == 0x3f80_0000 {
        return x;
    }

    if ay == 0x7f80_0000 {
        if ax == 0x3f80_0000 {
            return 1.0;
        }
        let gt1 = ax > 0x3f80_0000;
        let yneg = (uy >> 31) != 0;
        return if gt1 ^ yneg {
            f32::from_bits(0x7f80_0000)
        } else {
            0.0
        };
    }

    if ax == 0 {
        let odd = classify_int_f(y) == 1;
        let neg_res = ((ux >> 31) != 0) && odd;
        return if (uy >> 31) != 0 {
            if neg_res {
                f32::from_bits(0xff80_0000)
            } else {
                f32::from_bits(0x7f80_0000)
            }
        } else if neg_res {
            f32::from_bits(0x8000_0000)
        } else {
            0.0
        };
    }

    if ax == 0x7f80_0000 {
        let odd = classify_int_f(y) == 1;
        let neg_res = ((ux >> 31) != 0) && odd;
        return if (uy >> 31) != 0 {
            if neg_res {
                f32::from_bits(0x8000_0000)
            } else {
                0.0
            }
        } else if neg_res {
            f32::from_bits(0xff80_0000)
        } else {
            f32::from_bits(0x7f80_0000)
        };
    }

    let mut res_sign: f64 = 1.0;
    if (ux >> 31) != 0 {
        let cls = classify_int_f(y);
        if cls == 0 {
            return f32::from_bits(0x7fc0_0000);
        }
        if cls == 1 {
            res_sign = -1.0;
        }
    }

    // log2(|x|)
    let mut e: i32 = 0;
    let mut u = ax;
    if u < 0x0080_0000 {
        let xs = f32::from_bits(u) * f32::from_bits(0x4b80_0000); // 2^24
        u = xs.to_bits();
        e = -24;
    }
    e += ((u >> 23) as i32) - 127;
    let mant = u & 0x007f_ffff;
    let mut j = ((mant + 0x8000) >> 16) as usize;
    let mut m = f32::from_bits(0x3f80_0000 | mant) as f64;
    if j == 128 {
        j = 0;
        e += 1;
        m *= 0.5;
    }
    let c = 1.0 + (j as f64) * (1.0 / 128.0);
    let r = (m - c) * INVC_128[j];

    const L1: f64 = f64::from_bits(0x3ff71547652aef3b); //  0x1.71547652aef3bp+0
    const L2: f64 = f64::from_bits(0xbfe71547652957cd); // -0x1.71547652957cdp-1
    const L3: f64 = f64::from_bits(0x3fdec71c7d154ac4); //  0x1.ec71c7d154ac4p-2
    const L4: f64 = f64::from_bits(0xbfd71567a81a6456); // -0x1.71567a81a6456p-2
    let l2x = (e as f64) + (LOG2_T_128[j] + r * r.mul_add(r.mul_add(r.mul_add(L4, L3), L2), L1));

    let t = (y as f64) * l2x;
    if t >= 128.0 {
        return if res_sign < 0.0 {
            f32::from_bits(0xff80_0000)
        } else {
            f32::from_bits(0x7f80_0000)
        };
    }
    if t <= -150.0 {
        return if res_sign < 0.0 {
            f32::from_bits(0x8000_0000)
        } else {
            0.0
        };
    }

    // exp2(t) — uses round-half-away-from-zero (`round`), matching C `round()`
    let kd = (t * 128.0).round();
    let k = kd as i64;
    let re = t - kd * (1.0 / 128.0);
    let je = (k & 127) as usize;
    let ee = k >> 7;

    let tb = EXP2_TAB_128[je]
        .to_bits()
        .wrapping_add((ee as u64).wrapping_shl(52));
    let scale = f64::from_bits(tb);

    const E1: f64 = f64::from_bits(0x3fe62e4453e10400); // 0x1.62e4453e10400p-1
    const E2: f64 = f64::from_bits(0x3fcebfbdff280000); // 0x1.ebfbdff280000p-3
    ((res_sign * scale) * re.mul_add(re.mul_add(E2, E1), 1.0)) as f32
}

/// Bit-exact macOS ARM64 `hypotf`.
pub fn hypotf(x: f32, y: f32) -> f32 {
    let ax = x.to_bits() & 0x7fff_ffff;
    let ay = y.to_bits() & 0x7fff_ffff;
    // IEEE-754: +-Inf overrides NaN
    if ax == 0x7f80_0000 || ay == 0x7f80_0000 {
        return f32::from_bits(0x7f80_0000);
    }
    // NaN propagation: x wins over y, quiets sNaN preserving sign + payload
    if ax > 0x7f80_0000 {
        return x + x;
    }
    if ay > 0x7f80_0000 {
        return y + y;
    }
    let dx = x as f64;
    let dy = y as f64;
    ((dx * dx) + (dy * dy)).sqrt() as f32
}
