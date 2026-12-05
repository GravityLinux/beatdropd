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
    ExpectedHashEntry { acoustic_id: 3, speaker_id: None, sha256_allowlist: &["ac5f050136eac767fffb269677c6e6245d94a3769da24446efce0c22f47bc34a"] },
    ExpectedHashEntry { acoustic_id: 4, speaker_id: None, sha256_allowlist: &["277293c351cb38e038bd5e796590dfe74510c9f210685c105ea8f6e234111d98"] },
    ExpectedHashEntry { acoustic_id: 5, speaker_id: None, sha256_allowlist: &["e5693abecec511127f6fbab72bdc4bfcb04e7574de0add9a8a2d6bddf01a21ef"] },
    ExpectedHashEntry { acoustic_id: 6, speaker_id: None, sha256_allowlist: &["1565eebe76b45a013d2a4fee05f85ee042532fb99296d792cad0668d1761d3f4"] },
    ExpectedHashEntry { acoustic_id: 7, speaker_id: None, sha256_allowlist: &["f8a131173b6354025009c9c14c804364a7ecaaab57e1b06823f9d93d3a660df8"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: Some(0), sha256_allowlist: &["5b01a4c6ae841af08169637ca86b04ca8eff9bcbe96191d765fc06456f069907"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: Some(3), sha256_allowlist: &["199315f8478ca18b6a02f321257af376ae0e7cde385985689e8334c7a2e36226"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: Some(0), sha256_allowlist: &["2b6a6a09e64e2308d80c24de33719f3e2a395c095e38f11c4cd33f060a94c85b"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: Some(3), sha256_allowlist: &["40f655b085e9aeb8e99df2d245b76aaaf89c485103e778d135402b586a40989a"] },
    ExpectedHashEntry { acoustic_id: 10, speaker_id: None, sha256_allowlist: &["2d9e797ae445d0e3c330afe4af4bac76677dd83e3012a0f53ac4d8b12ee82f08"] },
    ExpectedHashEntry { acoustic_id: 12, speaker_id: None, sha256_allowlist: &["46d28a3cfb55834797f231429fa4c33129376f8bf55b2fd1a6e12d63c4bbfe61"] },
    ExpectedHashEntry { acoustic_id: 13, speaker_id: None, sha256_allowlist: &["e136f977cdb416cba7ee8922dc0ec2e8678315b376426daa509c0ea60ceefddb"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: Some(0), sha256_allowlist: &["ee8a043587ff03bb5fbcdfbccb884eece7bdfaf237ada8b2e4af1596b772f8c1"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: Some(3), sha256_allowlist: &["3166bfdb1644bb56844327264be0feb849eb8ccdf5f445043d2453adea140a1f"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: Some(0), sha256_allowlist: &["e477851bb3f1b25bb917751d3b61d4b428a2d4ccff8622d21700c064ea69d1ce"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: Some(3), sha256_allowlist: &["0c4b96c2f8d43e25bf5afc411dd2e1dc122009fcdf0d6ebc56912ed8d712fb75"] },
    ExpectedHashEntry { acoustic_id: 18, speaker_id: None, sha256_allowlist: &["66fa5c2ec8aa0f20b8a1e3c63825f9eede78ad618ce646fb138a4d7c9024e6ef"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: None, sha256_allowlist: &["ab0de303da75ac4da7e774e9ddcbb3104d2daadb566aa9bf87c6c3199c126153"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: Some(0), sha256_allowlist: &["f8fe7ede3eb9bfef21854c0551acd80b58ac436e2befa09421b96e5bea386c2a"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: Some(3), sha256_allowlist: &["0daa0d2c1e7aeffc7abb69e75d6c2aa1044e4709ffa2cb6a515acae81028d95d"] },
    ExpectedHashEntry { acoustic_id: 20, speaker_id: None, sha256_allowlist: &["85d1b10678fba11027b7abadd4c2b29ee9d7feb569614d84545f4092f07f9cac"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: Some(0), sha256_allowlist: &["64d5886250ab5373f83ffb27b44bdb518c4072aa67cc1c48ae057b0c9403a45f"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: Some(3), sha256_allowlist: &["eedb6b198b3f17230bc77cfafff639e66cb6d1b4a160f76156efe1e0f1cc8c04"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: None, sha256_allowlist: &["a00d98d1598acb9602a0bb66654d5731027515bc83a42c9b4f6e020557cee5e3"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: Some(0), sha256_allowlist: &["20d361bd2b6436c17fbdcf495c5ad37a368e449c803086f25436943b25a05776"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: Some(3), sha256_allowlist: &["d64e49154ccf0f853f1dbc1122c4ec6e63ee7e86a371130bca2a190b5c900fa3"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: None, sha256_allowlist: &["58a6b08636698561fe3fb818e9a950464770dada28399433392eded29e194e3e"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: Some(0), sha256_allowlist: &["c401c0ee36626c6729de1ddf010d39afe6733c07951ea5d7bb322bf65b54f493"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: Some(3), sha256_allowlist: &["dbf450980c417554c1da936326baf759b311959ae5cedd20934c1eeb5e6bf7ed"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: Some(0), sha256_allowlist: &["a40785043de6dcd3fc58c33e8c19004a53e5b4fc7bf56c6f9e9ec766ded8056a"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: Some(3), sha256_allowlist: &["c4349975583b4794de2f61886f26a76918d58aabff44c5f4c206960c0f2e5340"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: None, sha256_allowlist: &["9277caf98ed2abfacef646cb4e1bc969f3621277b2e36a7c17cdcd9d76ab02d9"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: Some(0), sha256_allowlist: &["cb62820cd408902c0935d053ad9a5bf0ccfa7f127f61cc06a3bee183b0ea9969"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: Some(3), sha256_allowlist: &["1bffc8d1f61176b1fa6e13cbc833df0db8230eca943353e149698f2610681e3a"] },
    ExpectedHashEntry { acoustic_id: 26, speaker_id: None, sha256_allowlist: &["d3a1062016479edd57bfce2f7ef168934bb5440e14a5d4ce1299e9863a22b728"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: Some(0), sha256_allowlist: &["44e1ba593df3bb1ab4773fad601a9748e7114e480f09c249a60f18e55fbb8fcb"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: Some(3), sha256_allowlist: &["d6eb8b3882c5d1d7e8b69e4feb41f286ca72700123fdf52f01431397ce0ff339"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: Some(0), sha256_allowlist: &["68343ff9c24c32b9cb3c0879ee40e11e5d065ef070111bd6199a87a211e3d420"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: Some(3), sha256_allowlist: &["0ebae0c7b7c0f76dde9a0a21055816d5f282806bfea756a66baeb9cb6b5ead4f"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: None, sha256_allowlist: &["b142144d578845f8e3a46b53a7f18feade390d2dfaba1335872b0ee3e4edb9e4"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: Some(0), sha256_allowlist: &["510ebe2570e57ce9e1c526a3fbe22eed29243fce4d04971289e8ad34927d88b2"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: Some(3), sha256_allowlist: &["32b9a03513784299ce1bffc1a4f4fa072c02793e548f9eeff827926d0ea0bcef"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: Some(0), sha256_allowlist: &["764dbfa1f982e7b06358cdbdf65ac4240e938d8cf002740f753501eccd93a89b"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: Some(3), sha256_allowlist: &["1369b553d2e30c4a7a7ee79ea2fd64957abc718782d1fa58df252a40f58b6fee"] },
    ExpectedHashEntry { acoustic_id: 31, speaker_id: None, sha256_allowlist: &["356ace9304ff675c560591307d40ee0c44b595c530f25c4b4b5018d7db893190"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: None, sha256_allowlist: &["ecc559c6174cfba7a326d6cbd88d244125906c152228d77f59096bdf51ec07aa"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: Some(0), sha256_allowlist: &["f165c3655af0ff8ab1632a05847ad26bfde2f9396463ba524811e5ddf8b7e9f4"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: Some(3), sha256_allowlist: &["5f8124bc3f4b756115a99b0ab2a5f14f9a13cf19a229863567cd2d570b402181"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: None, sha256_allowlist: &["5f835596181135d361d52d0239a8a95e551ef3e0befc98e5ec6bf578055dfa65"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: Some(0), sha256_allowlist: &["85bf99d8de0d5077b6a80059d54b70ca511239d3757f0891084d3ac6c3378ca6"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: Some(3), sha256_allowlist: &["a74c7b15344f56a040827ea161117750fdd2842c92c3d0aef7f179bd5251f38d"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: Some(0), sha256_allowlist: &["6833a773ca3b12cde8ead2b175e941180bcf5737bacd2d02349c03ec62101d16"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: Some(3), sha256_allowlist: &["82c12cf00256f23cbc4e09922340376b16a5fa3f0daa367742a7b9d8ba7f5749"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: Some(0), sha256_allowlist: &["a6432dcac1c84be7eb2fce7657a7a2151bf6a0469c46695f1002584f14b1a14a"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: Some(3), sha256_allowlist: &["ecae8d7902af1d270f2edfce4ce6170e8ddfb6e9c85bed1b5a8da1d0be3f0ede"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: None, sha256_allowlist: &["a38c8f70a77f1514e0b919743aa9bbccc8177b4ab66aed24a367520687076cea"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: Some(0), sha256_allowlist: &["a9a34973539102e359dbce5efabe5aa2d16fb0b9e87a5c3cd0f53bc9df9f2bd0"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: Some(3), sha256_allowlist: &["a7bd3d123815e9382fedd7cd76fc22903fa765b7732ecea297949c518d0d5ca4"] },
    ExpectedHashEntry { acoustic_id: 37, speaker_id: None, sha256_allowlist: &["1cd840a2a42eabafd14c094c81ddbb1987322bf899e6c5db526a14124233e7d3"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: Some(0), sha256_allowlist: &["abbfde5155e9ef26377e144c608dbf063df40ef2d28d8c8313647317a8451aca"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: Some(3), sha256_allowlist: &["192f30ca85cd3a7553023c9651cdb9f4efd2a09f5b0fe06ff6827535fb38ace3"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: Some(0), sha256_allowlist: &["24d74dc1d32d07a0a78e9eee2e6a6a4e25dc985662206cbdbcc02748522758ea"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: Some(3), sha256_allowlist: &["0de1c3e0fc99d82c1b2d0ba9fb0728f1445f0a3f5cbf24a16ed02382c957a05e"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: Some(0), sha256_allowlist: &["c9ae00fc374367bed4ccc752de5db81fdc15b77542735a684188c0e7d64c1317"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: Some(3), sha256_allowlist: &["1bcfd88e1cf072d5726b59da7259e90286839c916c5e4f3e35884b8f27ddf5db"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: Some(0), sha256_allowlist: &["82e53acaf3e00afa4f41be77f0f4a4df0bf17f0120b1569c562e725b823d06ae"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: Some(3), sha256_allowlist: &["297b66c91cd2b72cb1f040025b988ec516b33c13922cf54756c34f50db88f836"] },
    ExpectedHashEntry { acoustic_id: 42, speaker_id: None, sha256_allowlist: &["809d05f11fb7b3bd9d499fd6fd2fb5fff29d128e9a71c458caacd5c5bb40b376"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: Some(0), sha256_allowlist: &["3f0b1485768e330e95872fcc7367ca42119592309093a6581a3e66db079d9e6c"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: Some(3), sha256_allowlist: &["87480c38ac698a7370f94cb51c74f7bd72f7cc63e9941e0231b32ffe5d285f3e"] },
    ExpectedHashEntry { acoustic_id: 44, speaker_id: None, sha256_allowlist: &["11c3bd265e9153d4173774a0babca3a2fe12c00c361fd97c9b53734be926d8fd"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: None, sha256_allowlist: &["5d7b5c785cc5c1a56140caa6c402e7c763fc31ea81838a68373a3f0580b9b1a9"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: Some(0), sha256_allowlist: &["548d855da5431e395a32a424e161cc24a47232f62f9f359a4626eb1bc88bced0"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: Some(3), sha256_allowlist: &["2c71db6bf83410ad89b851052d33386b3978006aba9b580ac77bcf8f56254314"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: None, sha256_allowlist: &["a2690b181df363e55527dd5c20151980dc6558b9e66fb185e489d79b832ad3a4"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: Some(0), sha256_allowlist: &["169ea5b3c141e56fa4057f608bd0a5aa978adeb6cab6b7b0f9429e6fe82931a2"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: Some(3), sha256_allowlist: &["812ad6c8005cdb8065998ad09a6e8061a06edc68a1adbb07ba23ed0b2b60da27"] },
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
    #[error("hardware device tree is missing apple,speaker-id required for multi-vendor acoustic_id={acoustic_id}; refusing generic fallback")]
    MissingSpeakerId { acoustic_id: u32 },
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

fn default_mask_attack_fast_s() -> f64 {
    0.015
}
fn default_mask_attack_range_db() -> f64 {
    75.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VelocityMaskingSpec {
    /// 3 cone-velocity limits in m/s (`VelocityLimit0..2`) interpolated across `mask_energy_db[0..3]`.
    pub velocity_limits_m_s: [f64; 3],
    /// 4 masking energy breakpoints in dB SPL (`MaskEnergy0..3`); above `[3]` velocity limiting is bypassed.
    pub mask_energy_db: [f64; 4],
    /// High-frequency masking detection band `[MaskBandMin, MaskBandMax]` in Hz.
    pub mask_band_hz: [f64; 2],
    /// Masking envelope attack time constant in seconds (`MaskAttack`).
    pub mask_attack_s: f64,
    /// Masking envelope release time constant in seconds (`MaskRelease`).
    pub mask_release_s: f64,
    /// Source driver channel index whose high-frequency acoustic output masks woofer rub-and-buzz
    /// (same-side tweeter via `SystemNumber`, or own channel for full-range drivers).
    pub source_channel: usize,
    /// Acoustic sensitivity offset (dB SPL at 0 dBFS RMS in `mask_band_hz`).
    pub spl_offset_db: f64,
    /// Fast adaptive masking attack time constant in seconds (`MaskAttackFast`, default `0.015` s).
    #[serde(default = "default_mask_attack_fast_s")]
    pub mask_attack_fast_s: f64,
    /// Dynamic range (dB) over which adaptive attack interpolates from slow to fast (`MaskAttackRange`, default `75.0` dB).
    #[serde(default = "default_mask_attack_range_db")]
    pub mask_attack_range_db: f64,
    /// Optional 1024-tap `TweeterResponse` IR from `aid37-aufx-flow-appl.plist`; when empty, uses flat `spl_offset_db`.
    #[serde(default)]
    pub tweeter_ir: Vec<f32>,
}

fn default_one() -> f64 {
    1.0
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
    /// Soft multiband velocity attenuation cap in dB (`MaxVelocityAttenuation`, e.g. `11.0 dB` on AID37).
    #[serde(default = "default_max_vel_atten_db")]
    pub max_velocity_attenuation_db: f64,
    /// Multiband velocity protection band `[f_lo, f_hi]` Hz (resonance region, e.g. `[280, 1450]`).
    #[serde(default = "default_vel_band_hz")]
    pub velocity_band_hz: [f64; 2],
    /// Exempt energy below `velocity_band_hz[0]` from velocity detection (`VelocityIgnoreLowBand`).
    #[serde(default)]
    pub velocity_ignore_low_band: bool,
    /// Exempt energy above `velocity_band_hz[1]` from velocity detection (`VelocityIgnoreHighBand`).
    #[serde(default)]
    pub velocity_ignore_high_band: bool,
    /// Optional psychoacoustic masking curve relaxing `velocity_limit_m_s` under broadband audio.
    #[serde(default)]
    pub velocity_masking: Option<VelocityMaskingSpec>,
    /// Multiband displacement low-pass crossover frequency Hz (e.g. `1140 Hz` on AID44).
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
    /// Boost/low-rail efficiency multiplier (`LowRailPowerRatio`, e.g. `1.124` on AID44).
    #[serde(default = "default_one")]
    pub low_rail_power_ratio: f64,
    /// Per-channel amplifier idle rail draw in Watts (`LowRailIdlePower`, e.g. `0.018` on AID44).
    #[serde(default)]
    pub low_rail_idle_power_w: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmpSpec {
    pub volts_full_scale: f64,
    pub sense_mode: SenseMode,
    pub r_min_ohms: f64,
    /// Optional 16-bit full-scale voltage of the amplifier V-sense ADC (default: 14.0 V for TAS2764/SN012776).
    #[serde(default)]
    pub vi_v_full_scale: Option<f64>,
    /// Optional 16-bit full-scale current of the amplifier I-sense ADC (default: 3.75 A for TAS2764/SN012776).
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
        (self.vi_v_full_scale.unwrap_or(14.0) / 32_768.0) as f32
    }

    pub fn sense_i_scale(&self) -> f32 {
        (self.vi_i_full_scale.unwrap_or(3.75) / 32_768.0) as f32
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
    /// Ordered `.dspg` execution stages.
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
    #[serde(default)]
    pub use_downward_ratio: bool,
    #[serde(default)]
    pub downward_ratio: f64,
    #[serde(default)]
    pub sidechain_lpf_hz: f64,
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
    /// Optional exact fractional wet lower/upper filter orders from Apple tuning plists.
    #[serde(default)]
    pub wet_lo_order_f: Option<f64>,
    #[serde(default)]
    pub wet_hi_order_f: Option<f64>,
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
    /// Explicit per-dynamic-slot attack/release detector enable (`AUToneMeister` param `618 + 3*k`).
    /// When `None`, defaults to `attack_ms.is_some()`.
    #[serde(default)]
    pub enable_ar: Option<bool>,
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
    /// Optional initial-preset 95-tap FIRs for bit-exact macOS startup crossfade parity.
    #[serde(default)]
    pub h_same_old: Vec<f32>,
    #[serde(default)]
    pub h_cross_old: Vec<f32>,
    /// Startup crossfade duration in ms (`0.0` = steady-state only; `100.0` = macOS default).
    #[serde(default)]
    pub crossfade_ms: f32,
    /// When true, also emulate macOS's post-init BypassMode second crossfade.
    #[serde(default)]
    pub dual_crossfade: bool,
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
    /// Enable per-band sidechain overshoot peaking compensation (`ovs=1` on AID37).
    #[serde(default = "default_true")]
    pub overshoot_comp: bool,
    /// Enable output odd-cubic saturation stage (`sat=1` on AID37).
    #[serde(default = "default_true")]
    pub saturation_enabled: bool,
    #[serde(default = "default_sat_flavor")]
    pub saturation_flavor: u32,
    #[serde(default = "default_comp_max_sat")]
    pub max_saturation_db: f64,
    pub bands: Vec<CompBandConfig>,
}

fn default_comp_max_sat() -> f64 {
    0.5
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
    /// Enable 4x polyphase true-peak detection (`TP=1` on AID37).
    #[serde(default = "default_true")]
    pub true_peak: bool,
    /// Pre/post saturator peaking de-esser boost/cut in dB (`12.0` on AID37 HF, `0.0` on LF).
    #[serde(default)]
    pub de_esser_db: f64,
    #[serde(default = "default_de_esser_hz")]
    pub de_esser_hz: f64,
    #[serde(default = "default_one")]
    pub de_esser_q: f64,
    #[serde(default = "default_true")]
    pub limiter_enabled: bool,
}

fn default_de_esser_hz() -> f64 {
    10_000.0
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
// Driver classification & validation helpers
// ---------------------------------------------------------------------------

/// Acoustic transducer role derived from a driver or ALSA control name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverRole {
    Woofer,
    Tweeter,
}

impl DriverRole {
    /// Classify a configured driver name (`t_*`, `lt`, `rt`, `*tweeter*` -> `Tweeter`).
    pub fn from_name(name: &str) -> Self {
        let lc = name.to_ascii_lowercase();
        if lc.starts_with("t_") || lc == "lt" || lc == "rt" || lc.contains("tweeter") {
            Self::Tweeter
        } else {
            Self::Woofer
        }
    }

    /// Classify an ALSA kcontrol or `"Speaker Channel Map"` label (`None` if unlabelled).
    pub fn from_alsa_label(label: &str) -> Option<Self> {
        let lc = label.to_ascii_lowercase();
        if lc.contains("tweeter") {
            Some(Self::Tweeter)
        } else if lc.contains("woofer") {
            Some(Self::Woofer)
        } else {
            None
        }
    }
}

/// Stereo side derived from a driver or ALSA control name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelSide {
    Left,
    Right,
    Unassigned,
}

impl ChannelSide {
    /// Classify a configured driver name (`l`, `lw`, `lt`, `*_l*`, `*left*` vs right).
    pub fn from_name(name: &str) -> Self {
        let lc = name.to_ascii_lowercase();
        let left =
            lc == "l" || lc == "lw" || lc == "lt" || lc.contains("_l") || lc.contains("left");
        let right =
            lc == "r" || lc == "rw" || lc == "rt" || lc.contains("_r") || lc.contains("right");
        match (left, right) {
            (true, false) => Self::Left,
            (false, true) => Self::Right,
            _ => Self::Unassigned,
        }
    }

    /// Classify an ALSA kcontrol or `"Speaker Channel Map"` label.
    pub fn from_alsa_label(label: &str) -> Self {
        let lc = label.to_ascii_lowercase();
        match (lc.contains("left"), lc.contains("right")) {
            (true, false) => Self::Left,
            (false, true) => Self::Right,
            _ => Self::Unassigned,
        }
    }

    /// Returns true if both sides are assigned and opposite (`Left` vs `Right`).
    pub fn conflicts_with(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Left, Self::Right) | (Self::Right, Self::Left)
        )
    }
}

fn invalid_param(field: impl Into<String>, detail: impl Into<String>) -> ConfigError {
    ConfigError::InvalidParam {
        field: field.into(),
        detail: detail.into(),
    }
}

fn check_finite(field: impl Into<String>, v: f64) -> Result<(), ConfigError> {
    if !v.is_finite() {
        return Err(invalid_param(field, format!("must be finite, got {v}")));
    }
    Ok(())
}

fn check_finite_pos(field: impl Into<String>, v: f64) -> Result<(), ConfigError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(invalid_param(
            field,
            format!("must be finite and > 0, got {v}"),
        ));
    }
    Ok(())
}

fn check_finite_nonneg(field: impl Into<String>, v: f64) -> Result<(), ConfigError> {
    if !v.is_finite() || v < 0.0 {
        return Err(invalid_param(
            field,
            format!("must be finite and >= 0, got {v}"),
        ));
    }
    Ok(())
}

fn check_finite_range(
    field: impl Into<String>,
    v: f64,
    lo: f64,
    hi: f64,
) -> Result<(), ConfigError> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(invalid_param(
            field,
            format!("must be finite in {lo}..={hi}, got {v}"),
        ));
    }
    Ok(())
}

fn check_usize_range(
    field: impl Into<String>,
    v: usize,
    lo: usize,
    hi: usize,
) -> Result<(), ConfigError> {
    if v < lo || v > hi {
        return Err(invalid_param(
            field,
            format!("must be in {lo}..={hi}, got {v}"),
        ));
    }
    Ok(())
}

impl DriverSafetySpec {
    pub fn role(&self) -> DriverRole {
        DriverRole::from_name(&self.name)
    }

    pub fn side(&self) -> ChannelSide {
        ChannelSide::from_name(&self.name)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let f = |sub: &str| format!("{}.{sub}", self.name);
        check_finite_pos(f("thermal.r_coil_k_per_w"), self.thermal.r_coil_k_per_w)?;
        check_finite_pos(f("thermal.tau_coil_s"), self.thermal.tau_coil_s)?;
        check_finite_pos(f("thermal.r_magnet_k_per_w"), self.thermal.r_magnet_k_per_w)?;
        check_finite_pos(f("thermal.tau_magnet_s"), self.thermal.tau_magnet_s)?;
        check_finite_pos(f("thermal.alpha_20c"), self.thermal.alpha_20c)?;
        check_finite_pos(f("mechanical.rdc_ohms"), self.mechanical.rdc_ohms)?;
        check_finite_pos(f("mechanical.bl_tm"), self.mechanical.bl_tm)?;
        check_finite_pos(f("mechanical.mms_kg"), self.mechanical.mms_kg)?;
        check_finite_pos(f("mechanical.rms_kg_per_s"), self.mechanical.rms_kg_per_s)?;
        check_finite_pos(f("mechanical.kms_n_per_m"), self.mechanical.kms_n_per_m)?;
        check_finite_pos(f("mechanical.x_max_m"), self.mechanical.x_max_m)?;
        check_finite_pos(f("mechanical.amplitude_limit"), self.mechanical.amplitude_limit)?;
        if self.mechanical.amplitude_limit > 1.0 {
            return Err(invalid_param(
                f("mechanical.amplitude_limit"),
                format!("must be <= 1.0, got {}", self.mechanical.amplitude_limit),
            ));
        }
        if !self.mechanical.control_sample_peak {
            return Err(invalid_param(
                f("mechanical.control_sample_peak"),
                "sample peak protection must be enabled",
            ));
        }
        check_finite_nonneg(
            f("mechanical.velocity_limit_m_s"),
            self.mechanical.velocity_limit_m_s,
        )?;
        if self.mechanical.control_velocity && self.mechanical.velocity_limit_m_s <= 0.0 {
            return Err(invalid_param(
                f("mechanical.velocity_limit_m_s"),
                format!(
                    "must be > 0 when control_velocity=true, got {}",
                    self.mechanical.velocity_limit_m_s
                ),
            ));
        }
        if let Some(mask) = &self.mechanical.velocity_masking {
            let valid = mask
                .velocity_limits_m_s
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
                && mask.mask_energy_db.iter().all(|e| e.is_finite())
                && mask.mask_energy_db.windows(2).all(|w| w[0] <= w[1])
                && mask.mask_band_hz[0].is_finite()
                && mask.mask_band_hz[1].is_finite()
                && mask.mask_band_hz[0] > 0.0
                && mask.mask_band_hz[1] > mask.mask_band_hz[0]
                && mask.mask_attack_s.is_finite()
                && mask.mask_attack_s > 0.0
                && mask.mask_release_s.is_finite()
                && mask.mask_release_s > 0.0
                && mask.spl_offset_db.is_finite()
                && mask.mask_attack_fast_s.is_finite()
                && mask.mask_attack_fast_s > 0.0
                && mask.mask_attack_range_db.is_finite()
                && mask.mask_attack_range_db > 0.0
                && mask.tweeter_ir.len() <= 1024
                && mask.tweeter_ir.iter().all(|v| v.is_finite());
            if !valid {
                return Err(invalid_param(
                    f("mechanical.velocity_masking"),
                    "invalid velocity_masking parameters",
                ));
            }
        }
        check_finite_pos(f("amp.volts_full_scale"), self.amp.volts_full_scale)?;
        check_finite_pos(f("amp.r_min_ohms"), self.amp.r_min_ohms)?;

        check_finite_range(f("thermal.ambient_c"), self.thermal.ambient_c, 0.0, 85.0)?;
        check_finite(f("thermal.soft_limit_c"), self.thermal.soft_limit_c)?;
        check_finite_range(f("thermal.hard_limit_c"), self.thermal.hard_limit_c, 0.0, 180.0)?;
        if self.thermal.soft_limit_c <= self.thermal.ambient_c
            || self.thermal.hard_limit_c <= self.thermal.soft_limit_c
        {
            return Err(invalid_param(
                f("thermal.limits"),
                format!(
                    "must satisfy ambient ({}) < soft ({}) < hard ({})",
                    self.thermal.ambient_c, self.thermal.soft_limit_c, self.thermal.hard_limit_c
                ),
            ));
        }
        check_finite_nonneg(f("thermal.parasitic_r_ohms"), self.thermal.parasitic_r_ohms)?;
        let cb = &self.calibration_bounds;
        check_finite_pos(f("calibration_bounds.default_r_ref_ohms"), cb.default_r_ref_ohms)?;
        check_finite_pos(f("calibration_bounds.r_min_ohms"), cb.r_min_ohms)?;
        check_finite_pos(f("calibration_bounds.r_max_ohms"), cb.r_max_ohms)?;
        check_finite(f("calibration_bounds.t_min_c"), cb.t_min_c)?;
        check_finite(f("calibration_bounds.t_max_c"), cb.t_max_c)?;
        check_finite(f("calibration_bounds.default_t_ref_c"), cb.default_t_ref_c)?;
        check_finite_nonneg(
            f("calibration_bounds.uncalibrated_margin_c"),
            cb.uncalibrated_margin_c,
        )?;
        if cb.r_min_ohms > cb.r_max_ohms || cb.t_min_c > cb.t_max_c {
            return Err(invalid_param(
                f("calibration_bounds"),
                "r_min_ohms <= r_max_ohms and t_min_c <= t_max_c required",
            ));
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
        let eff_ambient = self
            .thermal
            .ambient_c
            .max(crate::thermal::MIN_WORST_CASE_AMBIENT_C);
        let hard = (self.thermal.hard_limit_c - margin).max(eff_ambient + 5.0);
        let soft = (self.thermal.soft_limit_c - margin)
            .max(eff_ambient + 2.0)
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
    /// Trace per-channel high-pass filter protection (`freq_hz >= min_hz`) through
    /// `dsp.stages` (propagating through `Route` and `Matrix` stages). An output channel
    /// is marked true iff every non-zero signal path feeding it has passed an active
    /// `HighPass` or `ResonantHighPass` slot at or above `min_hz`.
    pub fn dsp_hpf_channel_mask(&self, min_hz: f64) -> Vec<bool> {
        let mut hpf = vec![false; self.input_channels];
        for st in &self.dsp.stages {
            match st {
                DspStageConfig::Route(r) => {
                    let mut next = Vec::with_capacity(r.outputs.len());
                    for taps in &r.outputs {
                        let mut has_active = false;
                        let mut all_hpf = true;
                        for tap in taps {
                            if tap.gain.abs() > 1e-12 {
                                has_active = true;
                                if !hpf.get(tap.src).copied().unwrap_or(false) {
                                    all_hpf = false;
                                }
                            }
                        }
                        next.push(!has_active || all_hpf);
                    }
                    hpf = next;
                }
                DspStageConfig::Matrix(m) => {
                    let mut next = Vec::with_capacity(m.matrix.len());
                    for row in &m.matrix {
                        let mut has_active = false;
                        let mut all_hpf = true;
                        for (src, &g) in row.iter().enumerate() {
                            if g.abs() > 1e-12 {
                                has_active = true;
                                if !hpf.get(src).copied().unwrap_or(false) {
                                    all_hpf = false;
                                }
                            }
                        }
                        next.push(!has_active || all_hpf);
                    }
                    hpf = next;
                }
                DspStageConfig::ToneBank(tb) => {
                    for sl in &tb.slots {
                        if matches!(
                            sl.filter_type,
                            ToneFilterType::HighPass | ToneFilterType::ResonantHighPass
                        ) && sl.freq_hz.is_finite()
                            && sl.freq_hz >= min_hz
                        {
                            for (ch, flag) in hpf.iter_mut().enumerate() {
                                if ch < 32 && (sl.channel_mask & (1u32 << ch)) != 0 {
                                    *flag = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        hpf
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != CONFIG_SCHEMA_VERSION {
            return Err(ConfigError::UnsupportedSchema(self.schema_version));
        }
        if self.sample_rate_hz == 0 {
            return Err(invalid_param("sample_rate_hz", "must be > 0"));
        }
        check_usize_range("input_channels", self.input_channels, 1, 32)?;
        check_usize_range("output_channels", self.output_channels, 1, 32)?;
        check_usize_range(
            "safety.lookahead_samples",
            self.safety.lookahead_samples,
            1,
            1024,
        )?;
        check_finite_range(
            "safety.fast_attack_ms",
            self.safety.fast_attack_ms,
            0.0,
            5.0,
        )?;
        check_finite_nonneg("safety.fast_release_ms", self.safety.fast_release_ms)?;
        check_finite_nonneg("safety.thermal_release_ms", self.safety.thermal_release_ms)?;

        if let Some(pr) = &self.safety.power_rail {
            check_finite_nonneg(
                "safety.power_rail.max_attenuation_db",
                pr.max_attenuation_db,
            )?;
            for k in 0..4 {
                check_finite_pos(format!("safety.power_rail[{k}].time_scales_s"), pr.time_scales_s[k])?;
                check_finite_pos(format!("safety.power_rail[{k}].hard_limits_w"), pr.hard_limits_w[k])?;
            }
        }
        if self.dsp.stages.is_empty() {
            return Err(invalid_param(
                "dsp.stages",
                "must not be empty (refusing full-band passthrough)",
            ));
        }
        let mut cur_ch = self.input_channels;
        for (idx, st) in self.dsp.stages.iter().enumerate() {
            match st {
                DspStageConfig::Route(r) => {
                    check_usize_range(format!("dsp.stages[{idx}].outputs"), r.outputs.len(), 1, 32)?;
                    for (oc, taps) in r.outputs.iter().enumerate() {
                        for tap in taps {
                            if tap.src >= cur_ch || !tap.gain.is_finite() {
                                return Err(invalid_param(
                                    format!("dsp.stages[{idx}].outputs[{oc}]"),
                                    format!(
                                        "invalid tap src={} (cur_ch={}) gain={}",
                                        tap.src, cur_ch, tap.gain
                                    ),
                                ));
                            }
                        }
                    }
                    cur_ch = r.outputs.len();
                }
                DspStageConfig::Matrix(m) => {
                    check_usize_range(format!("dsp.stages[{idx}].matrix"), m.matrix.len(), 1, 32)?;
                    for (r_idx, row) in m.matrix.iter().enumerate() {
                        if row.len() != cur_ch || row.iter().any(|v| !v.is_finite()) {
                            return Err(invalid_param(
                                format!("dsp.stages[{idx}].matrix[{r_idx}]"),
                                format!(
                                    "row length {} does not match cur_ch {} or has non-finite value",
                                    row.len(),
                                    cur_ch
                                ),
                            ));
                        }
                    }
                    cur_ch = m.matrix.len();
                }
                DspStageConfig::Xtc(_) if cur_ch != 2 => {
                    return Err(invalid_param(
                        format!("dsp.stages[{idx}]"),
                        format!("Xtc requires 2 channels, got {cur_ch}"),
                    ));
                }
                DspStageConfig::VarEq(v) => {
                    if v.banks.is_empty() || !v.pre_gain_db.is_finite() {
                        return Err(invalid_param(
                            format!("dsp.stages[{idx}]"),
                            "VarEq requires non-empty banks and finite pre_gain_db",
                        ));
                    }
                }
                DspStageConfig::Gain(g) => {
                    check_finite(format!("dsp.stages[{idx}].gain_db"), g.gain_db)?;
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
            return Err(invalid_param(
                "dsp.stages",
                format!(
                    "final stage channel count {cur_ch} does not match output_channels {}",
                    self.output_channels
                ),
            ));
        }
        if self.safety.drivers.len() != self.output_channels {
            return Err(invalid_param(
                "safety.drivers",
                format!(
                    "expected {} drivers matching output_channels, got {}",
                    self.output_channels,
                    self.safety.drivers.len()
                ),
            ));
        }
        let hpf200 = self.dsp_hpf_channel_mask(200.0);
        let mut seen_names = std::collections::HashSet::with_capacity(self.safety.drivers.len());
        for (idx, d) in self.safety.drivers.iter().enumerate() {
            if !seen_names.insert(d.name.as_str()) {
                return Err(invalid_param(
                    "safety.drivers",
                    format!("duplicate driver name '{}'", d.name),
                ));
            }
            d.validate()?;
            if d.role() == DriverRole::Tweeter && !hpf200.get(idx).copied().unwrap_or(false) {
                return Err(invalid_param(
                    format!("{}.dsp.hpf", d.name),
                    format!(
                        "tweeter channel {idx} lacks an active >=200 Hz high-pass filter in dsp.stages"
                    ),
                ));
            }
            check_finite_nonneg(format!("{}.thermal.headroom_c", d.name), d.thermal.headroom_c)?;
            check_finite_pos(
                format!("{}.thermal.slow_release_s", d.name),
                d.thermal.slow_release_s,
            )?;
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
    // Refuse silent generic fallback when an acoustic_id has distinct vendor-specific
    // configs and no generic (speaker_id: None) allowlist entry.
    if hw.speaker_id.is_none()
        && allowlist
            .iter()
            .any(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_some())
        && !allowlist
            .iter()
            .any(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_none())
    {
        return Err(ConfigError::MissingSpeakerId {
            acoustic_id: hw.acoustic_id,
        });
    }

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
