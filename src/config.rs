// SPDX-License-Identifier: GPL-2.0-or-later
//! Typed JSON tuning schema, embedded SHA-256 verification, and ADT/FDT hardware reader.
//!
//! `beatdropd` assumes the compiled per-model JSON config already exists on disk (placed by
//! the installer / packaging script). If the file is missing, invalid, targets the wrong
//! `acoustic_id`, or fails the embedded SHA-256 check, `beatdropd` fails closed and exits
//! without unmuting the speakers.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Default directory where the installer / dnf script places compiled per-model JSON configs.
pub const DEFAULT_CONFIG_DIR: &str = "/var/lib/beatdropd";
/// Default Linux Device Tree root.
pub const DEFAULT_DT_ROOT: &str = "/proc/device-tree";
/// Current supported JSON config schema version.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;
/// Default copper resistance temperature coefficient at 20 °C (1/°C).
#[allow(dead_code)]
pub const DEFAULT_COPPER_ALPHA_20C: f64 = 0.00393;

/// Embedded allowlist entry mapping a Mac `(acoustic_id, speaker_id)` to approved JSON SHA-256s.
#[derive(Debug, Clone, Copy)]
pub struct ExpectedHashEntry {
    pub acoustic_id: u32,
    pub speaker_id: Option<u32>,
    pub sha256_allowlist: &'static [&'static str],
}

/// Embedded expected SHA-256 hashes of compiled per-model JSON configs.
///
/// Populated as each board's deterministic JSON tuning compiler output is qualified.
/// Contains zero Apple tuning data — only 32-byte SHA-256 integrity digests.
pub const EXPECTED_CONFIG_HASHES: &[ExpectedHashEntry] = &[
    ExpectedHashEntry { acoustic_id: 3, speaker_id: None, sha256_allowlist: &["6693c35ed9554abcc3100ebf1723667588513fae07037df56b41a9b438af7264"] },
    ExpectedHashEntry { acoustic_id: 4, speaker_id: None, sha256_allowlist: &["368f1d922a7d45c85154f91ef7825351ebea03ff9cdcf17375f0f0a4f037efa8"] },
    ExpectedHashEntry { acoustic_id: 5, speaker_id: None, sha256_allowlist: &["8cc4d05862a8686e324e854a959c8cb3a52f22f4d168e7da74aa93d50268c33a"] },
    ExpectedHashEntry { acoustic_id: 6, speaker_id: None, sha256_allowlist: &["7f7bde17c1ab576798a8e6311af26820d80795a45e7ce11a5f4f6098994b7f83"] },
    ExpectedHashEntry { acoustic_id: 7, speaker_id: None, sha256_allowlist: &["e1ae91beb683c4b4cdf6b318a9edb341c96621c205d305c7316696af32594e54"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: None, sha256_allowlist: &["412a76d781268b4696558042bd76bb0d2252c5073a15e2cfe0a7f9fcce1b82b3"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: Some(0), sha256_allowlist: &["f73f92104523661e75d83e9917243eda1ee628019e7556806a37355a3561ff0c"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: Some(3), sha256_allowlist: &["3bcab616880086c9ae9c84d7cc8b99650b83858e8f88336e820c763542885216"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: None, sha256_allowlist: &["11bb71b71148d200806ef68171fe72d4088a1ea449fa24dd1ee73a5dfcf044dc"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: Some(0), sha256_allowlist: &["b9ea204503630bbb95c47f7b20f48a6ef7b4115d4e5f11343e190fd69dd9b608"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: Some(3), sha256_allowlist: &["5d9ffb25deb0f60c83c70782e6f79cd10e70790bb1179845d28f0628b071907d"] },
    ExpectedHashEntry { acoustic_id: 10, speaker_id: None, sha256_allowlist: &["0cd21c5ae8ea8d54f5cfe66f2a14ee3285250a933de1e25f38fc3f8a70917570"] },
    ExpectedHashEntry { acoustic_id: 12, speaker_id: None, sha256_allowlist: &["b8b057da7521791f37b545c344e36b8d86b4a1ac71e4b1d6d950a3c617d89681"] },
    ExpectedHashEntry { acoustic_id: 13, speaker_id: None, sha256_allowlist: &["563a32d07721f27e5f6fa973e039b2126187a99bd8e3796fd697403d4574657d"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: None, sha256_allowlist: &["e0eb6ef6ac5a223257999737e045051b69a8296a83eefcb12c3c7adc4fa3f8a7"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: Some(0), sha256_allowlist: &["78ac5f3894c1b8bd6c96376b6f2e45428c49a084b66b3b6b048a039a4cb21a74"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: Some(3), sha256_allowlist: &["62f9097ee1cf4b026791c7ce810de45ddcfa16b4ca6917c908dfe79adf3e10f1"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: None, sha256_allowlist: &["e6277a7299c38b3f34dbecb1852cada636eff72a526af0db973fbac185c7b9df"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: Some(0), sha256_allowlist: &["2a6ed1f7625225f7864d3b09a1cabf0997398586f44f2a7e5eadf283f4646e74"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: Some(3), sha256_allowlist: &["8f9c148d1d79655bc1c27c67a3c14be4fc155901adfbcc8f3e62390bbd270a31"] },
    ExpectedHashEntry { acoustic_id: 18, speaker_id: None, sha256_allowlist: &["ccaa6091549fe968975bcd69af85b6616fbe43bab0fce51b690615fedbac5ed2"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: None, sha256_allowlist: &["6458934fd72f7ed7abd7571f38536d285b81e428b3898b23a8214bce1ed78d8c"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: Some(0), sha256_allowlist: &["84302aa2428f538a5d4942119032548f93f76ddc13241ae0ec4e36b9cf012602"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: Some(3), sha256_allowlist: &["1d18cfa82093de70470354ebb7ea0d9f42447598baebf2312271ea264840d525"] },
    ExpectedHashEntry { acoustic_id: 20, speaker_id: None, sha256_allowlist: &["26df21a8f1aa599aa2acc9b462a280037981e9b8625749b378ded9a4a362825b"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: None, sha256_allowlist: &["c8972b7273ac3302da4cb40b47e598713da44dbd58d89cb2d0f865c77c748630"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: Some(0), sha256_allowlist: &["13c4d543ea3f126b4042040e69be73520bda64abc1148d01b6d7bb863e0160a9"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: Some(3), sha256_allowlist: &["94cba6478a351cc07facb2bd1bfe5695f28b02d4a6fc9e2940dddbd86ee4fbe3"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: None, sha256_allowlist: &["3214c2b5e2ab30914e47b505edd8d06e9915ea3b7169423b220801f18c61ebe7"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: Some(0), sha256_allowlist: &["74410e4917442866362f4c556a2e00b3fef3c154848e0e3d5181828be0e82711"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: Some(3), sha256_allowlist: &["e038acd5fb44ef76b025229073c5e1820d002d902b3a401755b6e106815ab5cc"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: None, sha256_allowlist: &["d5339ed7ea5f90be35098e6ae717a0e2ba0562657b19145d8b9a194121b8cc2f"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: Some(0), sha256_allowlist: &["90cb032de9c357923dd70c09b04dde6010b531b8e85e45c3b19e1b14dcc7e478"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: Some(3), sha256_allowlist: &["73921f2515142afd5f308e9780b10a37dbf5e50cc26566860cdd6cbd2a0f378f"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: None, sha256_allowlist: &["576aa736846a5717df41dfc68c9d4ef2084a01a951d2630a33d9944a4c316e1d"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: Some(0), sha256_allowlist: &["7eb209507fad3e2b7abf83acffdedfb5b71d542e187d1fab09f9d86aed960c51"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: Some(3), sha256_allowlist: &["d6498f83fe24b61094e308c4fa644922c923dc418c8a1cf45903a8f589589111"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: None, sha256_allowlist: &["00b30505ff9632d3222c6536d8365d72532f5a2017b19be3cfb20d1ddc91005d"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: Some(0), sha256_allowlist: &["bbbf8b4a24d1fe51ecbc7b1b0f0c950b128ce55e9f359b0c348928f8ed7407c4"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: Some(3), sha256_allowlist: &["d5e6a246ae411def13c91dd9c3b4cabde6d4159733b86e664f1af0ea694fc81d"] },
    ExpectedHashEntry { acoustic_id: 26, speaker_id: None, sha256_allowlist: &["9eca5ffb7c6793c7de3ef905e3fb478b6fa467b20c7bcaefd703163d7c114ba3"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: None, sha256_allowlist: &["186f1bc0a57f29a0aa98a5a7ae39936f6730294c1948eda5342b51dbd77c1a52"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: Some(0), sha256_allowlist: &["28fb2a576f01f3a668916ef1365ca75c1a2c0f56c87cefd04c65ce5d6091680d"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: Some(3), sha256_allowlist: &["90346c314787412ea59814aa98e94efe047a11b9aec93f3f1c424e7d0d2a91cb"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: None, sha256_allowlist: &["ad2f3a107e25bc003d98a34ac4f3e1aecf0e84bf92f9889ec87feb240def5160"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: Some(0), sha256_allowlist: &["227021a82ff75d15c0650fa7877439bab524d1f5db766889d61fb99c38c501d7"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: Some(3), sha256_allowlist: &["545d09724420c562c556266d6eb9b763aa83c4dc4005a6ae6f50c21cd5d7451e"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: None, sha256_allowlist: &["d9398d48d2dbab6a224555ad3630e5089bb3c0115255c7afa5359b51d4781e8d"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: Some(0), sha256_allowlist: &["6d58b8d4fd86c6c1935a9f48f436155a24123a4c9c6602f1d31e193aa710ce65"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: Some(3), sha256_allowlist: &["2e28837b709f9f0f06f7c2bd6bb71bfadbeee1d6411efdec3b95c079e776a26d"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: None, sha256_allowlist: &["380c391fd0cfeb24e2d6721aea939014ddb3ca75085e2fb101a8e62401c86c83"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: Some(0), sha256_allowlist: &["0520b1a09288cd592f9b0a17c969e0ea030eab2f48a617cb4604e4bf386e2f7f"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: Some(3), sha256_allowlist: &["ebf948d1032e499d384fe5617ea20c913008f985a92f659b2b9b47de6275c1aa"] },
    ExpectedHashEntry { acoustic_id: 31, speaker_id: None, sha256_allowlist: &["9953e8cee44f4f2e38c75a35651dfd43a6b2fc0dc15d6f1e4ceb4dd43ae6ecc4"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: None, sha256_allowlist: &["561315602b4bf6ca8628f18a3f3bc3debaf3065fb567b4079693cbc51793b0dd"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: Some(0), sha256_allowlist: &["48341cb8d14ecabf726ba7ba70c812e04d19b7d1ff46cd026ea4b7687e4d2789"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: Some(3), sha256_allowlist: &["a64407c2f9f3e09e1f182a8f8d5a610794ca7770c983b1808529b175951fd100"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: None, sha256_allowlist: &["33659f09bbd33e0e89462c4dce78805c4c1a3c3a25885334660976bf4bca992e"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: Some(0), sha256_allowlist: &["f1ab8209174381c629292f53b613749ad27fc7eef378e12fa48b30f502200edc"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: Some(3), sha256_allowlist: &["49ee0a98b7ed4553a1c266048043de5737604d1dcd411bf1f49130d5b42de1e9"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: None, sha256_allowlist: &["90b5646f011e82e37d5770c4cd81982e7958c4f6aac760afd825fb265ecbe3f9"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: Some(0), sha256_allowlist: &["27fc307ba285e8c940a132c8ac787f3e5ffb6eefefae735f1aff744b1867e5df"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: Some(3), sha256_allowlist: &["02cfc32d3f7864c15ed9a47eedfa19a1a7429e2a39abe6129f87bf0a02fb4b8b"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: None, sha256_allowlist: &["8a060190df885ff663efafe557298bd4d6b12f92b5d9c9c821546d39f7f5ce2f"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: Some(0), sha256_allowlist: &["7b37b21bb9639ef261ff73796b5a02ed0a6ddfd6d1013bafbc28bc24322e1913"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: Some(3), sha256_allowlist: &["baea3ce2b44fbc3565a4b3be36caf3f0f7526f4fee74efa51547e97ed6b1b3d4"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: None, sha256_allowlist: &["794616fd3741bc5bad50bd6e37fc56bd0aa81b3b4fc0718ad50ea5a0d7f36e0f"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: Some(0), sha256_allowlist: &["fabc4c6634ca1552151227788a3a7286f602b17708c7a488e049bf1f684e2395"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: Some(3), sha256_allowlist: &["153fcd925ae8f6d66eb261bcfde4622fc44d40f79ec03e4e49d02ec52a1fee31"] },
    ExpectedHashEntry { acoustic_id: 37, speaker_id: None, sha256_allowlist: &["7ca911a8e3fc6a18821a062989e60fc0a2d057d19ddc6c1cbecc68492c752959"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: None, sha256_allowlist: &["cc2b32cb3c3369ebf8453bc8da8d9a723ea405ae6fed02b89e5db96655e28954"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: Some(0), sha256_allowlist: &["e70f123b2118618bb318eb80ecfe9556fac60d9d55877742bbabad39545e9ce2"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: Some(3), sha256_allowlist: &["834771cc9b9fd1da9dfc40645360adaf1c6112f8602a9f2d71c95b6da20a7bed"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: None, sha256_allowlist: &["1588a73f0bc3021c15e0234fb7c086dd136db79e2172fd0b58c9670709cd6d0c"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: Some(0), sha256_allowlist: &["cd3339868d0cbd46e555618d4eb0cf797e8144c3388f6f3a7265c029162257c9"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: Some(3), sha256_allowlist: &["0266e9ab3a197332ab408886ca227281c08b5cb514e6bdf110524728e650069b"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: None, sha256_allowlist: &["f5ff31e68117c0ba9849906ddb9d7aca2926a0ceb49d3dd4593b592d48723924"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: Some(0), sha256_allowlist: &["ea642f74f23ca0c232ea7ff55002a4ed5424769b6f062a5df5e4fdc8d4346584"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: Some(3), sha256_allowlist: &["d755be242061316934abfb182994d300d4bd97fcc42b4cb0245fc5d6b5ae77af"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: None, sha256_allowlist: &["52ce378cfa44ebfba12faa059a39ac2ed1b865a3b8b5b63e77d9a9d9a7b3c5bf"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: Some(0), sha256_allowlist: &["11c76074d27630bef280b2dfa5d77c822c16c6faf93ffbb0804a97f910da3e9e"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: Some(3), sha256_allowlist: &["43cf45baee91d6a3437c25e166c95adbcaa21b3a3bd8e3ddbb0f6803831cd32e"] },
    ExpectedHashEntry { acoustic_id: 42, speaker_id: None, sha256_allowlist: &["996f272fd9072479e8c87cc81f63adb962f0396f1f5937cd38d756dc0b98c650"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: None, sha256_allowlist: &["7fe9c083595d1633c1f9a503c2eb7040739939668dcc3b4e8d13df0e8e390c81"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: Some(0), sha256_allowlist: &["17fe0e29052c4a80e2663eebb6f6e542469e7093b909dde6106f859fd85757cc"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: Some(3), sha256_allowlist: &["d90e02183d1e035af13f7736cc23f4124616c66df2faf18585c1a8d812e4929e"] },
    ExpectedHashEntry { acoustic_id: 44, speaker_id: None, sha256_allowlist: &["a68a222d8ab0dcad4f0046d8874c2ec7319f1b68a551f4f868e5daf15aca9391"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: None, sha256_allowlist: &["2cdc87f9ddff9ea316068c547763e7b6931e7310f8c329c7abeb90979143c81d"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: Some(0), sha256_allowlist: &["f8727ef0078dc285f9e1b75c28990d5dc47459d77551d956af713dcaac1c0037"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: Some(3), sha256_allowlist: &["a4620523baca74e5db749b404773ec7a4a04c92411e44318aa17488e36555d94"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: None, sha256_allowlist: &["ec91f437c0c10b9f7028369d142cf62dc09a8645697e26a7aa599bbcd8ba151d"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: Some(0), sha256_allowlist: &["de501ba849906dd36ec9bb7d427c312647280bceda9a0c8cd345755aa29de848"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: Some(3), sha256_allowlist: &["470e448dfde22a5eb12444f3d609f727566058a418472a68046cdace46bd61f6"] },
];

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config file not found at {0}")]
    MissingFile(PathBuf),
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("no embedded expected hash registered for acoustic_id={acoustic_id} speaker_id={speaker_id:?}")]
    UnknownBoard {
        acoustic_id: u32,
        speaker_id: Option<u32>,
    },
    #[error("config SHA-256 mismatch for {path}: got {actual}, expected one of {expected:?}")]
    HashMismatch {
        path: PathBuf,
        actual: String,
        expected: Vec<String>,
    },
    #[error("failed to parse JSON config {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported config schema_version {0} (expected {CONFIG_SCHEMA_VERSION})")]
    UnsupportedSchema(u32),
    #[error("config acoustic_id {config_id} does not match hardware acoustic_id {hw_id}")]
    AcousticIdMismatch { config_id: u32, hw_id: u32 },
    #[error("invalid config parameter '{field}': {detail}")]
    InvalidParam { field: String, detail: String },
    #[error("invalid device-tree property '{prop}': {detail}")]
    InvalidDeviceTree { prop: String, detail: String },
}

// ---------------------------------------------------------------------------
// Hardware identity & per-unit ADT `spts` calibration
// ---------------------------------------------------------------------------

/// One speaker's factory calibration parsed from ADT `/product/audio/speaker-thiele-small`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SptsRecord {
    /// FourCC driver tag from ADT (e.g., `"spA0"`, `"spA1"`).
    pub name: String,
    /// Factory-measured voice-coil DC resistance in ohms (`r_mohm / 1000.0`).
    pub r_ref_ohms: f64,
    /// Voice-coil temperature during factory measurement in °C (`temp_q7 / 128.0`).
    pub t_ref_c: f64,
}

/// Hardware audio identity discovered from `/proc/device-tree`.
#[derive(Debug, Clone)]
pub struct HardwareIdentity {
    pub acoustic_id: u32,
    pub speaker_id: Option<u32>,
    pub spts: Vec<SptsRecord>,
}

impl HardwareIdentity {
    /// Read hardware identity (`acoustic-id`, optional `speaker-id`, optional `spts`) from FDT.
    pub fn from_device_tree(dt_root: &Path) -> Result<Self, ConfigError> {
        let acoustic_id = read_dt_u32_first(
            dt_root,
            &[
                "chosen/apple,acoustic-id",
                "audio/acoustic-id",
                "arm-io/mca-switch/acoustic-id",
                "arm-io/aop/aop-audio/acoustic-id",
                "product/audio/acoustic-id",
                "acoustic-id",
            ],
        )?
        .ok_or_else(|| ConfigError::InvalidDeviceTree {
            prop: "apple,acoustic-id".to_string(),
            detail: format!("not found under {}", dt_root.display()),
        })?;

        let speaker_id = read_dt_u32_first(
            dt_root,
            &[
                "chosen/apple,speaker-id",
                "audio/speaker-id",
                "product/audio/speaker-id",
                "speaker-id",
            ],
        )?;

        let spts = match read_dt_bytes_first(
            dt_root,
            &[
                "chosen/apple,speaker-thiele-small",
                "product/audio/speaker-thiele-small",
            ],
        )? {
            Some(bytes) => match parse_spts_blob(&bytes) {
                Ok(recs) => recs,
                Err(_) => Vec::new(), // Corrupt/invalid spts -> fall back conservatively to uncalibrated
            },
            None => Vec::new(),
        };

        Ok(Self {
            acoustic_id,
            speaker_id,
            spts,
        })
    }

    /// Expected config filename under `config_dir` (e.g. `AID35_spk3.json`, `AID35-3.json`, or `AID37.json`).
    pub fn config_path(&self, config_dir: &Path) -> PathBuf {
        if let Some(sid) = self.speaker_id {
            let spk = config_dir.join(format!("AID{}_spk{}.json", self.acoustic_id, sid));
            if spk.exists() {
                return spk;
            }
            let dash = config_dir.join(format!("AID{}-{}.json", self.acoustic_id, sid));
            if dash.exists() {
                return dash;
            }
        }
        config_dir.join(format!("AID{}.json", self.acoustic_id))
    }
}

fn read_dt_u32_first(dt_root: &Path, candidates: &[&str]) -> Result<Option<u32>, ConfigError> {
    for rel in candidates {
        let p = dt_root.join(rel);
        if p.exists() {
            let bytes = fs::read(&p).map_err(|source| ConfigError::Io {
                path: p.clone(),
                source,
            })?;
            if bytes.len() != 4 {
                return Err(ConfigError::InvalidDeviceTree {
                    prop: (*rel).to_string(),
                    detail: format!("expected 4-byte u32, got {} bytes", bytes.len()),
                });
            }
            // Linux FDT properties are big-endian u32.
            return Ok(Some(u32::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ])));
        }
    }
    Ok(None)
}

fn read_dt_bytes_first(
    dt_root: &Path,
    candidates: &[&str],
) -> Result<Option<Vec<u8>>, ConfigError> {
    for rel in candidates {
        let p = dt_root.join(rel);
        if p.exists() {
            let bytes = fs::read(&p).map_err(|source| ConfigError::Io {
                path: p.clone(),
                source,
            })?;
            return Ok(Some(bytes));
        }
    }
    Ok(None)
}

/// Parse Apple's `/product/audio/speaker-thiele-small` (`spts`) binary structure.
///
/// Layout (verified from ADT structure):
/// - 4-byte header: `unk0: u16le`, `unk1: u16le`
/// - N × 22-byte speaker records:
///   `pad0: u32le`, `r_mohm: u16le`, `temp_q7: u16le`, `pad1: u32le`,
///   `pad2: u32le`, `pad3: u16le`, `name_fourcc: u32le` (rendered big-endian ASCII)
/// - 2-byte trailing `checksum: u16le`
pub fn parse_spts_blob(bytes: &[u8]) -> Result<Vec<SptsRecord>, ConfigError> {
    const HEADER_LEN: usize = 4;
    const RECORD_LEN: usize = 22;
    const TRAILER_LEN: usize = 2;

    if bytes.len() < HEADER_LEN + TRAILER_LEN {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("blob too short: {} bytes", bytes.len()),
        });
    }
    let body_len = bytes.len() - HEADER_LEN - TRAILER_LEN;
    if body_len % RECORD_LEN != 0 {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("body length {body_len} is not a multiple of {RECORD_LEN}"),
        });
    }

    let n = body_len / RECORD_LEN;
    if n == 0 {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: "contains zero speaker records".to_string(),
        });
    }

    // Validate header record framing: unk1 = (n_records << 8) | 22, and reject all-zero blobs.
    let unk1 = u16::from_le_bytes([bytes[2], bytes[3]]);
    if (unk1 & 0xff) as usize != RECORD_LEN || (unk1 >> 8) as usize != n {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("invalid header framing unk1=0x{unk1:04x} for {n} records"),
        });
    }

    // Verify exact trailing 2-byte two's-complement byte-sum checksum (verified on J713 & J616c ADTs).
    let mut nonzero = false;
    let mut byte_sum: u16 = 0;
    for &b in &bytes[..bytes.len() - TRAILER_LEN] {
        if b != 0 {
            nonzero = true;
        }
        byte_sum = byte_sum.wrapping_add(b as u16);
    }
    if !nonzero {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: "blob is all-zero (uncalibrated module)".to_string(),
        });
    }
    let ck = u16::from_le_bytes([bytes[bytes.len() - 2], bytes[bytes.len() - 1]]);
    if byte_sum.wrapping_add(ck) != 0 {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("checksum mismatch (sum=0x{byte_sum:04x}, ck=0x{ck:04x})"),
        });
    }

    let mut records = Vec::with_capacity(n);
    for i in 0..n {
        let off = HEADER_LEN + i * RECORD_LEN;
        let rec = &bytes[off..off + RECORD_LEN];
        let r_mohm = u16::from_le_bytes([rec[4], rec[5]]);
        let temp_q7 = u16::from_le_bytes([rec[6], rec[7]]);
        let fourcc = u32::from_le_bytes([rec[18], rec[19], rec[20], rec[21]]);
        let name_bytes = fourcc.to_be_bytes();
        let name = String::from_utf8_lossy(&name_bytes).into_owned();

        records.push(SptsRecord {
            name,
            r_ref_ohms: (r_mohm as f64) / 1000.0,
            t_ref_c: (temp_q7 as f64) / 128.0,
        });
    }
    Ok(records)
}

// ---------------------------------------------------------------------------
// Top-level typed JSON config schema
// ---------------------------------------------------------------------------

/// Complete verified per-model configuration loaded by `beatdropd`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceConfig {
    pub schema_version: u32,
    pub acoustic_id: u32,
    #[serde(default)]
    pub speaker_id: Option<u32>,
    pub model_label: String,
    pub sample_rate_hz: u32,
    pub input_channels: usize,
    pub output_channels: usize,
    pub safety: SafetyConfig,
    #[serde(default)]
    pub dsp: DspPipelineConfig,
}

// --- Safety config types ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SenseMode {
    /// Open-loop estimation strictly from output PCM waveform (e.g. Neo MAX98360, Mac Mini).
    OpenLoop,
    /// Closed-loop V/I sensing with open-loop fallback on fault (e.g. SN012776 / CS35L84 / TAS2764).
    ClosedLoop,
}

fn default_headroom_c() -> f64 {
    5.0
}
fn default_slow_release_s() -> f64 {
    20.0
}
fn default_pilot_headroom() -> f64 {
    0.015_848_932 // 10^(-36/20), matching macOS LSM ControlSamplePeak reservation
}
fn default_max_vel_atten_db() -> f64 {
    12.0
}
fn default_vel_band_hz() -> [f64; 2] {
    [350.0, 1100.0]
}
fn default_disp_band_hz() -> f64 {
    220.0
}
fn default_thermal_link_group() -> Option<u8> {
    Some(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalSpec {
    pub r_coil_k_per_w: f64,
    pub tau_coil_s: f64,
    pub r_magnet_k_per_w: f64,
    pub tau_magnet_s: f64,
    pub ambient_c: f64,
    pub soft_limit_c: f64,
    pub hard_limit_c: f64,
    pub alpha_20c: f64,
    pub parasitic_r_ohms: f64,
    /// Soft transient knee below `soft_limit_c` (°C, matches `TemperatureHeadroom`).
    #[serde(default = "default_headroom_c")]
    pub headroom_c: f64,
    /// Cooldown release time constant in seconds (matches `SlowReleaseTime`, e.g. 100 s AID37 / 20 s AID44).
    #[serde(default = "default_slow_release_s")]
    pub slow_release_s: f64,
    /// Use coupled Thiele-Small back-EMF electrical power `V * i` (matches macOS LSM).
    #[serde(default = "default_true")]
    pub use_back_emf_power: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanicalSpec {
    pub rdc_ohms: f64,
    pub bl_tm: f64,
    pub mms_kg: f64,
    pub rms_kg_per_s: f64,
    pub kms_n_per_m: f64,
    pub x_max_m: f64,
    pub amplitude_limit: f64,
    /// Enable multiband displacement limiter (`ControlDisplacement`: OFF on AID37, ON on AID44).
    #[serde(default = "default_true")]
    pub control_displacement: bool,
    /// Enable multiband cone-velocity limiter (`ControlVelocity`: ON on AID37 & AID44).
    #[serde(default = "default_true")]
    pub control_velocity: bool,
    /// Enable sample-peak limiter (`ControlSamplePeak`: ON on AID37 & AID44).
    #[serde(default = "default_true")]
    pub control_sample_peak: bool,
    /// Peak cone velocity limit in m/s (`0.0` disables velocity limiting).
    #[serde(default)]
    pub velocity_limit_m_s: f64,
    /// Soft multiband velocity attenuation cap in dB (broadband emergency ceiling still prevents runaway).
    #[serde(default = "default_max_vel_atten_db")]
    pub max_velocity_attenuation_db: f64,
    /// Multiband velocity protection band `[f_lo, f_hi]` Hz (resonance region, e.g. `[350, 1100]`).
    #[serde(default = "default_vel_band_hz")]
    pub velocity_band_hz: [f64; 2],
    /// Multiband displacement low-pass crossover frequency Hz (e.g. `220 Hz` on AID44).
    #[serde(default = "default_disp_band_hz")]
    pub displacement_band_hz: f64,
    /// Additive peak headroom reserved below `amplitude_limit` (`0.01585 = 10^(-36/20)`).
    #[serde(default = "default_pilot_headroom")]
    pub pilot_headroom: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowerRailSpec {
    #[serde(default)]
    pub enabled: bool,
    /// 4 averaging timescales in seconds (e.g. `[0.001, 0.1, 1.0, 60.0]`).
    pub time_scales_s: [f64; 4],
    /// 4 amplifier total power hard limits in Watts (e.g. `[100.0, 10.0, 2.8154, 2.5]`).
    pub hard_limits_w: [f64; 4],
    /// Maximum broadband power-rail attenuation in dB (e.g. `3.0`).
    pub max_attenuation_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmpSpec {
    pub volts_full_scale: f64,
    pub sense_mode: SenseMode,
    pub r_min_ohms: f64,
    /// Optional 16-bit full-scale voltage of the amplifier V-sense ADC (default: 16.0 V for TAS2764/SN012776).
    #[serde(default)]
    pub vi_v_full_scale: Option<f64>,
    /// Optional 16-bit full-scale current of the amplifier I-sense ADC (default: 3.3 A for TAS2764/SN012776).
    #[serde(default)]
    pub vi_i_full_scale: Option<f64>,
    /// Optional 16-bit TDM slot index for V-sense on `"Speaker Sense"` capture (default: `ch * 2`).
    #[serde(default)]
    pub vi_v_slot: Option<usize>,
    /// Optional 16-bit TDM slot index for I-sense on `"Speaker Sense"` capture (default: `ch * 2 + 1`).
    #[serde(default)]
    pub vi_i_slot: Option<usize>,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl AmpSpec {
    pub fn sense_v_scale(&self) -> f32 {
        (self.vi_v_full_scale.unwrap_or(16.0) / 32_768.0) as f32
    }

    pub fn sense_i_scale(&self) -> f32 {
        (self.vi_i_full_scale.unwrap_or(3.3) / 32_768.0) as f32
    }

    pub fn sense_slots(&self, ch_idx: usize) -> (usize, usize) {
        (
            self.vi_v_slot.unwrap_or(ch_idx * 2),
            self.vi_i_slot.unwrap_or(ch_idx * 2 + 1),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationBounds {
    pub r_min_ohms: f64,
    pub r_max_ohms: f64,
    pub t_min_c: f64,
    pub t_max_c: f64,
    pub default_t_ref_c: f64,
    pub default_r_ref_ohms: f64,
    pub uncalibrated_margin_c: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitCalibration {
    pub r_ref_ohms: f64,
    pub t_ref_c: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverSafetySpec {
    /// Human-readable driver label (e.g. `"lw"`, `"rw"`, `"lt"`, `"rt"`).
    pub name: String,
    /// Optional ADT `spts` key matching this channel (e.g. `"spA0"`).
    #[serde(default)]
    pub spts_key: Option<String>,
    /// Optional fast mechanical gain-link group (`None` = unlinked per channel, matching macOS LSM).
    #[serde(default)]
    pub link_group: Option<u8>,
    /// Slow thermal gain-link group (`Some(0)` = all channels linked, matching macOS `LinkSlowGains=1`).
    #[serde(default = "default_thermal_link_group")]
    pub thermal_link_group: Option<u8>,
    pub thermal: ThermalSpec,
    pub mechanical: MechanicalSpec,
    pub amp: AmpSpec,
    pub calibration_bounds: CalibrationBounds,
    /// Populated at runtime from ADT `spts` (skipped in JSON files).
    #[serde(skip)]
    pub unit_calibration: Option<UnitCalibration>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetyConfig {
    pub lookahead_samples: usize,
    pub fast_attack_ms: f64,
    pub fast_release_ms: f64,
    pub thermal_release_ms: f64,
    /// Optional 4-timescale Class-D boost-rail power limiter (active on AID44 Neo).
    #[serde(default)]
    pub power_rail: Option<PowerRailSpec>,
    pub drivers: Vec<DriverSafetySpec>,
}

// --- Tonal DSP pipeline config types (populated as Phase 2/3 stages come online) ---

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DspPipelineConfig {
    #[serde(default)]
    pub norm: Option<NormConfig>,
    #[serde(default)]
    pub virt_bass: Option<VirtBassConfig>,
    #[serde(default)]
    pub tone1: Option<ToneBankConfig>,
    #[serde(default)]
    pub xtc: Option<XtcConfig>,
    #[serde(default)]
    pub tone2: Option<ToneBankConfig>,
    #[serde(default)]
    pub volume_taper: Option<VolumeTaperConfig>,
    #[serde(default)]
    pub multiband_comp: Option<MultibandCompConfig>,
    #[serde(default)]
    pub tone3: Option<ToneBankConfig>,
    #[serde(default)]
    pub control_freak: Vec<ControlFreakConfig>,
    #[serde(default)]
    pub resonance_comp: Vec<ResonanceBiquadConfig>,
    /// Optional ordered generic `.dspg` execution stages; when non-empty, supersedes the fixed 10-stage layout.
    #[serde(default)]
    pub stages: Vec<DspStageConfig>,
}

fn default_all_channels_mask() -> u32 {
    u32::MAX
}

fn default_lowflow_delay() -> usize {
    256
}

fn default_xover_orders() -> [f64; 3] {
    [4.0, 4.0, 4.0]
}

fn default_up_thresh() -> f64 {
    -40.0
}

fn default_ratio_one() -> f64 {
    1.0
}

fn default_exp_thresh() -> f64 {
    -70.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteTap {
    pub src: usize,
    #[serde(default = "default_ratio_one")]
    pub gain: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    pub outputs: Vec<Vec<RouteTap>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixConfig {
    pub matrix: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DelayConfig {
    #[serde(default)]
    pub channel_mask: Option<u32>,
    pub delays_samples: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GainConfig {
    #[serde(default = "default_all_channels_mask")]
    pub channel_mask: u32,
    pub gain_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuzzConfig {
    #[serde(default = "default_all_channels_mask")]
    pub channel_mask: u32,
    pub delay_samples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LowFlowConfig {
    #[serde(default = "default_all_channels_mask")]
    pub channel_mask: u32,
    #[serde(default = "default_lowflow_delay")]
    pub delay_samples: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarEqFilterType {
    Parametric,
    LowPass,
    HighPass,
    ResonantLowPass,
    ResonantHighPass,
    BandPass,
    BandStop,
    LowShelf,
    HighShelf,
    ResonantLowShelf,
    ResonantHighShelf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarEqBandConfig {
    pub filter_type: VarEqFilterType,
    pub freq_hz: f64,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default = "default_bw_half")]
    pub bandwidth_oct: f64,
}

fn default_bw_half() -> f64 {
    0.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarEqBankConfig {
    #[serde(default)]
    pub global_gain_db: f64,
    #[serde(default)]
    pub bands: Vec<VarEqBandConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarEqConfig {
    #[serde(default)]
    pub pre_gain_db: f64,
    pub breakpoints: Vec<f64>,
    pub banks: Vec<VarEqBankConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DspStageConfig {
    Route(RouteConfig),
    Norm(NormConfig),
    VirtBass(VirtBassConfig),
    ToneBank(ToneBankConfig),
    Xtc(XtcConfig),
    VarEq(VarEqConfig),
    VolumeTaper(VolumeTaperConfig),
    MbComp(MultibandCompConfig),
    ControlFreak(ControlFreakConfig),
    Matrix(MatrixConfig),
    Delay(DelayConfig),
    Gain(GainConfig),
    Buzz(BuzzConfig),
    LowFlow(LowFlowConfig),
    LsmResonators {
        configs: Vec<ResonanceBiquadConfig>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormConfig {
    pub lookahead_samples: usize,
    pub sidechain_hpf_hz: f64,
    pub target_lkfs: f64,
    pub max_gain_db: f64,
    pub upwards_range_db: f64,
    pub downwards_range_db: f64,
    #[serde(default = "default_expected_reset")]
    pub expected_reset_lkfs: f64,
    #[serde(default = "default_algo_v3")]
    pub algo_version: u32,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
}

fn default_expected_reset() -> f64 {
    -18.0
}

fn default_algo_v3() -> u32 {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VirtBassConfig {
    pub crossover_hz: f64,
    pub crossover_order: f64,
    pub wet_high_hz: f64,
    #[serde(default = "default_vb_ord")]
    pub wet_lo_order: usize,
    #[serde(default = "default_vb_ord")]
    pub wet_hi_order: usize,
    pub harmonic_gain_db: f64,
    pub low_end_blend_db: f64,
    pub alc_enabled: bool,
    pub nld_type: u32,
    #[serde(default = "default_vb_dry_delay")]
    pub dry_delay_samples: usize,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
}

fn default_vb_ord() -> usize {
    4
}

fn default_vb_dry_delay() -> usize {
    2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneFilterType {
    BandShelf,
    Peaking,
    FirstOrderShelf,
    HighShelf,
    LowShelf,
    LowPass,
    HighPass,
    ResonantHighPass,
    Tilt,
    ScalarGain,
    DynamicPeaking,
    DynamicLowShelf,
    DynamicHighShelf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeMorphPoint {
    pub mvsc: f64,
    pub gain_db: f64,
    pub freq_hz: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneSlotConfig {
    pub filter_type: ToneFilterType,
    pub channel_mask: u32,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
    pub order: f64,
    #[serde(default)]
    pub threshold_db: Option<f64>,
    #[serde(default)]
    pub attack_ms: Option<f64>,
    #[serde(default)]
    pub release_ms: Option<f64>,
    #[serde(default)]
    pub morph_points: Vec<VolumeMorphPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneBankConfig {
    #[serde(default)]
    pub phase_flip_mask: u32,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
    /// When true, slot `morph_points[*].mvsc` values are keyed in volume-taper dB rather than `[0, 1]`.
    #[serde(default)]
    pub morph_from_taper_db: bool,
    pub slots: Vec<ToneSlotConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XtcConfig {
    pub speaker_spacing_cm: f64,
    pub listening_distance_cm: f64,
    pub opening_angle_deg: f64,
    pub group_delay_percent: f64,
    pub wet_mix_percent: f64,
    /// Optional symmetric 2x2 FIR taps (`h_same = H_LL = H_RR`, `h_cross = H_LR = H_RL`).
    #[serde(default)]
    pub h_same: Vec<f32>,
    #[serde(default)]
    pub h_cross: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeTaperConfig {
    /// Uniform grid points `i / (len - 1)` in dB (17 points on macOS).
    pub curve_db: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompBandConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub bypassed: bool,
    #[serde(default)]
    pub muted: bool,
    pub input_gain_db: f64,
    pub makeup_gain_db: f64,
    pub threshold_db: f64,
    pub ratio: f64,
    #[serde(default = "default_dn_range")]
    pub max_cut_db: f64,
    pub knee_db: f64,
    #[serde(default)]
    pub det_offset_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    #[serde(default = "default_up_thresh")]
    pub up_threshold_db: f64,
    #[serde(default = "default_ratio_one")]
    pub up_ratio: f64,
    #[serde(default)]
    pub up_max_boost_db: f64,
    #[serde(default = "default_exp_thresh")]
    pub exp_threshold_db: f64,
    /// Optional volume-automated downward threshold breakpoints `[taper_db, threshold_db]`.
    #[serde(default)]
    pub auto_thresholds_db: Vec<[f64; 2]>,
}

fn default_dn_range() -> f64 {
    -24.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultibandCompConfig {
    pub input_gain_db: f64,
    pub output_gain_db: f64,
    #[serde(default = "default_true")]
    pub bandwidth_comp: bool,
    #[serde(default = "default_algo_v3")]
    pub algo_version: u32,
    pub crossover_hz: Vec<f64>,
    #[serde(default = "default_xover_orders")]
    pub crossover_orders: [f64; 3],
    pub bands: Vec<CompBandConfig>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlFreakConfig {
    pub channel_mask: u32,
    pub lookahead_samples: usize,
    pub limiter_threshold_db: f64,
    pub release_ms: f64,
    pub oversampling_mode: u32,
    pub saturation_enabled: bool,
    #[serde(default = "default_sat_flavor")]
    pub saturation_flavor: u32,
    pub max_saturation_db: f64,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
}

fn default_sat_flavor() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResonanceBiquadConfig {
    pub channel_mask: u32,
    pub delay_samples: usize,
    pub b: [f64; 3],
    pub a: [f64; 3],
}

// ---------------------------------------------------------------------------
// Validation, SHA-256 verification & loading
// ---------------------------------------------------------------------------

impl DriverSafetySpec {
    pub fn validate(&self) -> Result<(), ConfigError> {
        let check_pos = |field: &str, v: f64| -> Result<(), ConfigError> {
            if !v.is_finite() || v <= 0.0 {
                return Err(ConfigError::InvalidParam {
                    field: format!("{}.{field}", self.name),
                    detail: format!("must be finite and > 0, got {v}"),
                });
            }
            Ok(())
        };
        check_pos("thermal.r_coil_k_per_w", self.thermal.r_coil_k_per_w)?;
        check_pos("thermal.tau_coil_s", self.thermal.tau_coil_s)?;
        check_pos("thermal.r_magnet_k_per_w", self.thermal.r_magnet_k_per_w)?;
        check_pos("thermal.tau_magnet_s", self.thermal.tau_magnet_s)?;
        check_pos("thermal.alpha_20c", self.thermal.alpha_20c)?;
        check_pos("mechanical.rdc_ohms", self.mechanical.rdc_ohms)?;
        check_pos("mechanical.bl_tm", self.mechanical.bl_tm)?;
        check_pos("mechanical.mms_kg", self.mechanical.mms_kg)?;
        check_pos("mechanical.rms_kg_per_s", self.mechanical.rms_kg_per_s)?;
        check_pos("mechanical.kms_n_per_m", self.mechanical.kms_n_per_m)?;
        check_pos("mechanical.x_max_m", self.mechanical.x_max_m)?;
        check_pos("mechanical.amplitude_limit", self.mechanical.amplitude_limit)?;
        if self.mechanical.amplitude_limit > 1.0 {
            return Err(ConfigError::InvalidParam {
                field: format!("{}.mechanical.amplitude_limit", self.name),
                detail: format!("must be <= 1.0, got {}", self.mechanical.amplitude_limit),
            });
        }
        if !self.mechanical.control_sample_peak {
            return Err(ConfigError::InvalidParam {
                field: format!("{}.mechanical.control_sample_peak", self.name),
                detail: "sample peak protection must be enabled".to_string(),
            });
        }
        if !self.mechanical.velocity_limit_m_s.is_finite()
            || self.mechanical.velocity_limit_m_s < 0.0
            || (self.mechanical.control_velocity && self.mechanical.velocity_limit_m_s <= 0.0)
        {
            return Err(ConfigError::InvalidParam {
                field: format!("{}.mechanical.velocity_limit_m_s", self.name),
                detail: format!(
                    "must be finite >= 0 (and > 0 when control_velocity=true), got {}",
                    self.mechanical.velocity_limit_m_s
                ),
            });
        }
        check_pos("amp.volts_full_scale", self.amp.volts_full_scale)?;
        check_pos("amp.r_min_ohms", self.amp.r_min_ohms)?;

        if !self.thermal.ambient_c.is_finite()
            || !self.thermal.soft_limit_c.is_finite()
            || !self.thermal.hard_limit_c.is_finite()
            || self.thermal.ambient_c < 0.0
            || self.thermal.ambient_c > 85.0
            || self.thermal.hard_limit_c > 180.0
            || self.thermal.soft_limit_c <= self.thermal.ambient_c
            || self.thermal.hard_limit_c <= self.thermal.soft_limit_c
        {
            return Err(ConfigError::InvalidParam {
                field: format!("{}.thermal.limits", self.name),
                detail: format!(
                    "must be finite and satisfy ambient ({}) < soft ({}) < hard ({})",
                    self.thermal.ambient_c, self.thermal.soft_limit_c, self.thermal.hard_limit_c
                ),
            });
        }
        if !self.thermal.parasitic_r_ohms.is_finite() || self.thermal.parasitic_r_ohms < 0.0 {
            return Err(ConfigError::InvalidParam {
                field: format!("{}.thermal.parasitic_r_ohms", self.name),
                detail: format!("must be finite and >= 0, got {}", self.thermal.parasitic_r_ohms),
            });
        }
        let cb = &self.calibration_bounds;
        check_pos("calibration_bounds.default_r_ref_ohms", cb.default_r_ref_ohms)?;
        check_pos("calibration_bounds.r_min_ohms", cb.r_min_ohms)?;
        check_pos("calibration_bounds.r_max_ohms", cb.r_max_ohms)?;
        if cb.r_min_ohms > cb.r_max_ohms
            || !cb.t_min_c.is_finite()
            || !cb.t_max_c.is_finite()
            || cb.t_min_c > cb.t_max_c
            || !cb.default_t_ref_c.is_finite()
            || !cb.uncalibrated_margin_c.is_finite()
            || cb.uncalibrated_margin_c < 0.0
        {
            return Err(ConfigError::InvalidParam {
                field: format!("{}.calibration_bounds", self.name),
                detail: "invalid or non-finite calibration bounds".to_string(),
            });
        }
        Ok(())
    }

    /// Returns validated `(r_ref_ohms, t_ref_c, calibrated)` for this driver.
    pub fn effective_calibration(&self) -> (f64, f64, bool) {
        let b = &self.calibration_bounds;
        if let Some(cal) = self.unit_calibration {
            if cal.r_ref_ohms.is_finite()
                && cal.t_ref_c.is_finite()
                && (b.r_min_ohms..=b.r_max_ohms).contains(&cal.r_ref_ohms)
                && (b.t_min_c..=b.t_max_c).contains(&cal.t_ref_c)
            {
                return (cal.r_ref_ohms, cal.t_ref_c, true);
            }
        }
        (b.default_r_ref_ohms, b.default_t_ref_c, false)
    }

    /// Effective thermal limits accounting for uncalibrated safety margin.
    pub fn effective_limits_c(&self) -> (f64, f64) {
        let (_, _, calibrated) = self.effective_calibration();
        let margin = if !calibrated {
            match self.amp.sense_mode {
                SenseMode::ClosedLoop => self.calibration_bounds.uncalibrated_margin_c.max(0.0),
                // Open-loop boards without per-unit spts still keep conservative headroom
                // when the config expects spts calibration or specifies an uncalibrated margin.
                SenseMode::OpenLoop => {
                    if self.spts_key.is_some() {
                        (0.2 * self.calibration_bounds.uncalibrated_margin_c).clamp(0.0, 10.0)
                    } else {
                        0.0
                    }
                }
            }
        } else {
            0.0
        };
        let hard = (self.thermal.hard_limit_c - margin).max(self.thermal.ambient_c + 5.0);
        let soft = (self.thermal.soft_limit_c - margin)
            .max(self.thermal.ambient_c + 2.0)
            .min(hard - 1.0);
        (soft, hard)
    }
}

fn validate_biquad_poles(field: &str, a: [f64; 3]) -> Result<(), ConfigError> {
    let a0 = a[0];
    if !a0.is_finite() || a0.abs() < 1e-12 {
        return Err(ConfigError::InvalidParam {
            field: format!("{field}[0]"),
            detail: "must be finite and non-zero".to_string(),
        });
    }
    let a1 = a[1] / a0;
    let a2 = a[2] / a0;
    if !a1.is_finite() || !a2.is_finite() || a2.abs() >= 1.0 || a1.abs() >= 1.0 + a2 {
        return Err(ConfigError::InvalidParam {
            field: field.to_string(),
            detail: format!("unstable biquad poles (a1={a1}, a2={a2})"),
        });
    }
    Ok(())
}

impl DeviceConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != CONFIG_SCHEMA_VERSION {
            return Err(ConfigError::UnsupportedSchema(self.schema_version));
        }
        if self.sample_rate_hz == 0 {
            return Err(ConfigError::InvalidParam {
                field: "sample_rate_hz".to_string(),
                detail: "must be > 0".to_string(),
            });
        }
        if self.input_channels == 0 || self.output_channels == 0 || self.output_channels > 32 {
            return Err(ConfigError::InvalidParam {
                field: "channels".to_string(),
                detail: format!(
                    "input_channels must be > 0 and output_channels in 1..=32 (got {}/{})",
                    self.input_channels, self.output_channels
                ),
            });
        }
        if self.safety.lookahead_samples == 0 || self.safety.lookahead_samples > 1024 {
            return Err(ConfigError::InvalidParam {
                field: "safety.lookahead_samples".to_string(),
                detail: format!(
                    "must be in 1..=1024, got {}",
                    self.safety.lookahead_samples
                ),
            });
        }
        if !self.safety.fast_attack_ms.is_finite()
            || self.safety.fast_attack_ms < 0.0
            || self.safety.fast_attack_ms > 5.0
            || !self.safety.fast_release_ms.is_finite()
            || self.safety.fast_release_ms < 0.0
            || !self.safety.thermal_release_ms.is_finite()
            || self.safety.thermal_release_ms < 0.0
        {
            return Err(ConfigError::InvalidParam {
                field: "safety.ballistics".to_string(),
                detail: "fast_attack_ms must be in 0..=5 ms and release times finite >= 0"
                    .to_string(),
            });
        }
        if let Some(pr) = &self.safety.power_rail {
            if !pr.max_attenuation_db.is_finite() || pr.max_attenuation_db < 0.0 {
                return Err(ConfigError::InvalidParam {
                    field: "safety.power_rail.max_attenuation_db".to_string(),
                    detail: "must be finite and >= 0".to_string(),
                });
            }
            for k in 0..4 {
                if !pr.time_scales_s[k].is_finite()
                    || pr.time_scales_s[k] <= 0.0
                    || !pr.hard_limits_w[k].is_finite()
                    || pr.hard_limits_w[k] <= 0.0
                {
                    return Err(ConfigError::InvalidParam {
                        field: format!("safety.power_rail[{k}]"),
                        detail: "time_scales_s and hard_limits_w must be finite and > 0".to_string(),
                    });
                }
            }
        }
        for (idx, rc) in self.dsp.resonance_comp.iter().enumerate() {
            validate_biquad_poles(&format!("dsp.resonance_comp[{idx}].a"), rc.a)?;
        }
        if !self.dsp.stages.is_empty() {
            let mut cur_ch = self.input_channels;
            for (idx, st) in self.dsp.stages.iter().enumerate() {
                match st {
                    DspStageConfig::Route(r) => {
                        if r.outputs.is_empty() || r.outputs.len() > 32 {
                            return Err(ConfigError::InvalidParam {
                                field: format!("dsp.stages[{idx}].outputs"),
                                detail: format!("must have 1..=32 outputs, got {}", r.outputs.len()),
                            });
                        }
                        for (oc, taps) in r.outputs.iter().enumerate() {
                            for tap in taps {
                                if tap.src >= cur_ch || !tap.gain.is_finite() {
                                    return Err(ConfigError::InvalidParam {
                                        field: format!("dsp.stages[{idx}].outputs[{oc}]"),
                                        detail: format!(
                                            "invalid tap src={} (cur_ch={}) gain={}",
                                            tap.src, cur_ch, tap.gain
                                        ),
                                    });
                                }
                            }
                        }
                        cur_ch = r.outputs.len();
                    }
                    DspStageConfig::Matrix(m) => {
                        if m.matrix.is_empty() || m.matrix.len() > 32 {
                            return Err(ConfigError::InvalidParam {
                                field: format!("dsp.stages[{idx}].matrix"),
                                detail: format!("must have 1..=32 rows, got {}", m.matrix.len()),
                            });
                        }
                        for (r_idx, row) in m.matrix.iter().enumerate() {
                            if row.len() != cur_ch || row.iter().any(|v| !v.is_finite()) {
                                return Err(ConfigError::InvalidParam {
                                    field: format!("dsp.stages[{idx}].matrix[{r_idx}]"),
                                    detail: format!(
                                        "row length {} does not match cur_ch {} or has non-finite value",
                                        row.len(),
                                        cur_ch
                                    ),
                                });
                            }
                        }
                        cur_ch = m.matrix.len();
                    }
                    DspStageConfig::Xtc(_) if cur_ch != 2 => {
                        return Err(ConfigError::InvalidParam {
                            field: format!("dsp.stages[{idx}]"),
                            detail: format!("Xtc requires 2 channels, got {cur_ch}"),
                        });
                    }
                    DspStageConfig::VarEq(v) => {
                        if v.banks.is_empty() || !v.pre_gain_db.is_finite() {
                            return Err(ConfigError::InvalidParam {
                                field: format!("dsp.stages[{idx}]"),
                                detail: "VarEq requires non-empty banks and finite pre_gain_db"
                                    .to_string(),
                            });
                        }
                    }
                    DspStageConfig::Gain(g) if !g.gain_db.is_finite() => {
                        return Err(ConfigError::InvalidParam {
                            field: format!("dsp.stages[{idx}].gain_db"),
                            detail: "must be finite".to_string(),
                        });
                    }
                    DspStageConfig::LsmResonators { configs } => {
                        for (r_idx, rc) in configs.iter().enumerate() {
                            validate_biquad_poles(
                                &format!("dsp.stages[{idx}].configs[{r_idx}].a"),
                                rc.a,
                            )?;
                        }
                    }
                    _ => {}
                }
            }
            if cur_ch != self.output_channels {
                return Err(ConfigError::InvalidParam {
                    field: "dsp.stages".to_string(),
                    detail: format!(
                        "final stage channel count {cur_ch} does not match output_channels {}",
                        self.output_channels
                    ),
                });
            }
        }
        if self.safety.drivers.len() != self.output_channels {
            return Err(ConfigError::InvalidParam {
                field: "safety.drivers".to_string(),
                detail: format!(
                    "expected {} drivers matching output_channels, got {}",
                    self.output_channels,
                    self.safety.drivers.len()
                ),
            });
        }
        for d in &self.safety.drivers {
            d.validate()?;
            if !d.thermal.headroom_c.is_finite()
                || d.thermal.headroom_c < 0.0
                || !d.thermal.slow_release_s.is_finite()
                || d.thermal.slow_release_s <= 0.0
            {
                return Err(ConfigError::InvalidParam {
                    field: format!("{}.thermal.dynamics", d.name),
                    detail: "headroom_c must be >= 0 and slow_release_s > 0".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Apply per-unit ADT `spts` calibration records onto matching drivers by `spts_key`.
    pub fn apply_spts(&mut self, records: &[SptsRecord]) {
        let by_name: HashMap<&str, &SptsRecord> =
            records.iter().map(|r| (r.name.as_str(), r)).collect();
        for d in &mut self.safety.drivers {
            if let Some(key) = d.spts_key.as_deref() {
                if let Some(rec) = by_name.get(key) {
                    d.unit_calibration = Some(UnitCalibration {
                        r_ref_ohms: rec.r_ref_ohms,
                        t_ref_c: rec.t_ref_c,
                    });
                }
            }
        }
    }
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Load a JSON config from `path`, strictly verify its SHA-256 against `allowlist`,
/// verify it matches `hw`, validate all parameters, and merge per-unit ADT `spts`.
pub fn load_and_verify_config(
    path: &Path,
    hw: &HardwareIdentity,
    allowlist: &[ExpectedHashEntry],
) -> Result<DeviceConfig, ConfigError> {
    if !path.exists() {
        return Err(ConfigError::MissingFile(path.to_path_buf()));
    }
    let bytes = fs::read(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    // Look up exact (acoustic_id, speaker_id); never silently downgrade a known multi-vendor
    // speaker_id to an unindexed generic entry.
    let entry = if hw.speaker_id.is_some() {
        allowlist
            .iter()
            .find(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id == hw.speaker_id)
    } else {
        allowlist
            .iter()
            .find(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_none())
    }
    .ok_or(ConfigError::UnknownBoard {
        acoustic_id: hw.acoustic_id,
        speaker_id: hw.speaker_id,
    })?;

    let actual = sha256_hex(&bytes);
    let matched = entry
        .sha256_allowlist
        .iter()
        .any(|exp| exp.eq_ignore_ascii_case(&actual));
    if !matched {
        return Err(ConfigError::HashMismatch {
            path: path.to_path_buf(),
            actual,
            expected: entry
                .sha256_allowlist
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        });
    }

    let mut cfg: DeviceConfig = serde_json::from_slice(&bytes).map_err(|source| ConfigError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    if cfg.acoustic_id != hw.acoustic_id {
        return Err(ConfigError::AcousticIdMismatch {
            config_id: cfg.acoustic_id,
            hw_id: hw.acoustic_id,
        });
    }
    if hw.speaker_id.is_some() && cfg.speaker_id != hw.speaker_id {
        return Err(ConfigError::InvalidParam {
            field: "speaker_id".to_string(),
            detail: format!(
                "config speaker_id {:?} does not match hardware speaker_id {:?}",
                cfg.speaker_id, hw.speaker_id
            ),
        });
    }
    cfg.validate()?;
    cfg.apply_spts(&hw.spts);
    Ok(cfg)
}
