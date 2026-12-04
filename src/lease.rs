// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(dead_code)]
//! Zero-UAPI Linux ALSA speaker safety watchdog client + deterministic test mock.
//!
//! Uses standard upstream ALSA control ioctls (`<uapi/sound/asound.h>`) against
//! the existing `"Speaker Volume Unlock"` and `"Speaker Protection Fault"` kcontrols
//! exposed by `sound/soc/apple/macaudio.c` on every Apple Silicon Mac (M1-M5 & Neo):
//! - Hardware amps initialize muted and remain muted until this process holds
//!   `SNDRV_CTL_IOCTL_ELEM_LOCK` on `"Speaker Volume Unlock"` and writes
//!   `SPEAKER_MAGIC_STRICT` (`0xdec1be16`).
//! - Writing `SPEAKER_MAGIC_STRICT` arms/renews the kernel's 50 ms hard-IRQ `hrtimer`
//!   watchdog (spinlock-only steady-state renewal) and unmutes hardware amps.
//! - Writing `0` performs an explicit synchronous hardware mute while retaining ownership.
//! - Dropping the lease (or process crash / OOM / `SIGKILL`) closes `/dev/snd/controlC*`
//!   -> ALSA core unlocks the kcontrol -> `macaudio_slk_unlock()` immediately hardware-mutes
//!   and drops SDZ / stops AOP DMA.

use std::time::{Duration, Instant};

use thiserror::Error;

/// Default ALSA control device path (auto-discovery scans `/dev/snd/controlC0..31`).
pub const DEFAULT_CONTROL_DEVICE: &str = "/dev/snd/controlC0";
/// Existing ALSA mixer kcontrol name driving the 50 ms hard-IRQ speaker safety watchdog.
pub const SPEAKER_UNLOCK_KCTL: &str = "Speaker Volume Unlock";
/// Existing read-only ALSA mixer kcontrol reporting kernel speaker protection fault flags.
pub const SPEAKER_FAULT_KCTL: &str = "Speaker Protection Fault";
/// Read-only ALSA mixer kcontrol reporting TDM-slot-ordered speaker driver labels.
pub const SPEAKER_CHMAP_KCTL: &str = "Speaker Channel Map";

/// Classify an ALSA mixer control name into `(is_speaker_volume, is_speaker_switch, is_vi_sense)`.
/// Explicitly excludes headphone/headset/jack controls (e.g. `cs42l84` `"Jack DAC Playback Volume"`).
pub(crate) fn classify_speaker_mixer_control(name: &str) -> (bool, bool, bool) {
    if name == SPEAKER_UNLOCK_KCTL
        || name == SPEAKER_FAULT_KCTL
        || name == SPEAKER_CHMAP_KCTL
        || name.starts_with("Jack ")
        || name.contains("Headphone")
        || name.contains("Headset")
    {
        return (false, false, false);
    }

    let has_speaker_prefix = name.starts_with("Left ")
        || name.starts_with("Right ")
        || name.starts_with("Front ")
        || name.starts_with("Rear ")
        || name.starts_with("Tweeter ")
        || name.starts_with("Woofer ")
        || name.starts_with("Speaker ");

    let is_vol = name.ends_with("Speaker Volume")
        || name.ends_with("Speaker Playback Volume")
        || name.ends_with("Amp Gain Volume")
        || (has_speaker_prefix && name.ends_with("DAC Playback Volume"));
    let is_sw = name == "Speaker Switch"
        || name.ends_with(" Speaker Switch")
        || name == "Speaker Playback Switch"
        || name.ends_with(" Speaker Playback Switch");
    let is_sense = name == "ISENSE Switch"
        || name.ends_with(" ISENSE Switch")
        || name == "VSENSE Switch"
        || name.ends_with(" VSENSE Switch");

    (is_vol, is_sw, is_sense)
}
/// Strict 50 ms hard-IRQ watchdog magic value (signed 32-bit integer in `[INT_MIN, INT_MAX]`).
pub const SPEAKER_MAGIC_STRICT: i32 = 0xdec1_be16_u32 as i32;
/// Default kernel watchdog timeout (ms): fast enough to protect tweeters on userspace hang.
pub const DEFAULT_WATCHDOG_MS: u32 = 50;
/// Default max DMA ring buffer duration (ms) enforced by the kernel.
pub const DEFAULT_MAX_RING_MS: u32 = 20;

/// Watchdog & ring parameters requested by `beatdropd` (enforced kernel-side in strict mode).
#[derive(Debug, Clone, Copy)]
pub struct LeaseParams {
    /// Watchdog expiry timeout in milliseconds (kernel enforces 50 ms in strict mode).
    pub timeout_ms: u32,
    /// Maximum allowed ALSA DMA ring size in milliseconds (kernel enforces 8..20 ms).
    pub max_ring_ms: u32,
}

impl Default for LeaseParams {
    fn default() -> Self {
        Self {
            timeout_ms: DEFAULT_WATCHDOG_MS,
            max_ring_ms: DEFAULT_MAX_RING_MS,
        }
    }
}

/// Protection status read from `"Speaker Volume Unlock"` + `"Speaker Protection Fault"`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LeaseStatus {
    pub armed: u32,
    pub muted: u32,
    pub timeout_ms: u32,
    pub fault_flags: u32,
}

#[derive(Debug, Error)]
pub enum LeaseError {
    #[error("failed to open ALSA control device '{path}': {source}")]
    Open {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("no ALSA card exposes '{kctl}'")]
    NotFound { kctl: &'static str },
    #[error("ALSA control ioctl '{op}' failed: {source}")]
    Ioctl {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
    #[error("speaker safety watchdog expired (hardware auto-muted)")]
    Expired,
    #[error("hardware safety invariant mismatch: {0}")]
    HardwareMismatch(String),
}

/// Per-driver full-scale voltage expectation used by `verify_amp_gain` (H1).
#[derive(Debug, Clone)]
pub struct DriverGainTarget {
    pub name: String,
    pub is_tweeter: bool,
    pub is_left: bool,
    pub is_right: bool,
    pub volts_full_scale: f64,
}

impl DriverGainTarget {
    pub fn from_config(cfg: &crate::config::DeviceConfig) -> Vec<Self> {
        let dsp_tw = cfg.dsp_hpf_channel_mask(500.0);
        cfg.safety
            .drivers
            .iter()
            .enumerate()
            .map(|(idx, d)| {
                let lc = d.name.to_ascii_lowercase();
                let is_tweeter = crate::config::is_tweeter_name(&d.name)
                    || dsp_tw.get(idx).copied().unwrap_or(false);
                let is_left = lc == "l"
                    || lc == "lw"
                    || lc == "lt"
                    || lc.contains("_l")
                    || lc.contains("left");
                let is_right = lc == "r"
                    || lc == "rw"
                    || lc == "rt"
                    || lc.contains("_r")
                    || lc.contains("right");
                Self {
                    name: d.name.clone(),
                    is_tweeter,
                    is_left,
                    is_right,
                    volts_full_scale: d.amp.volts_full_scale,
                }
            })
            .collect()
    }
}

fn amp_control_matches_target(ctl_name: &str, t: &DriverGainTarget) -> bool {
    let lc = ctl_name.to_ascii_lowercase();
    let want_tw = lc.contains("tweeter");
    let want_wf = lc.contains("woofer");
    let want_l = lc.contains("left");
    let want_r = lc.contains("right");
    if want_tw && !t.is_tweeter {
        return false;
    }
    if want_wf && t.is_tweeter {
        return false;
    }
    if want_l && t.is_right && !t.is_left {
        return false;
    }
    if want_r && t.is_left && !t.is_right {
        return false;
    }
    true
}

/// Resolve the conservative (minimum matching) configured `volts_full_scale` for a
/// hardware ALSA `* Amp Gain Volume` control name.
pub(crate) fn expected_vfs_for_amp_control(
    ctl_name: &str,
    targets: &[DriverGainTarget],
) -> Option<f64> {
    if targets.is_empty() {
        return None;
    }
    let mut min_vfs = f64::INFINITY;
    for t in targets {
        if !amp_control_matches_target(ctl_name, t) {
            continue;
        }
        if t.volts_full_scale.is_finite() && t.volts_full_scale > 0.0 {
            min_vfs = min_vfs.min(t.volts_full_scale);
        }
    }
    if min_vfs.is_finite() {
        return Some(min_vfs);
    }
    // Conservative fallback: minimum volts_full_scale across all drivers.
    let global_min = targets
        .iter()
        .map(|t| t.volts_full_scale)
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(f64::INFINITY, f64::min);
    global_min.is_finite().then_some(global_min)
}

/// Map `(control_name, hw_vfs_vpk)` readbacks onto per-driver active hardware `V_peak` limits.
///
/// For safety conservatism:
/// - Each driver takes the **maximum** `hw_vfs` among all ALSA amp gain controls matching that
///   driver (never the global minimum across unrelated drivers, so lowering a tweeter's gain can
///   never undercount a woofer's thermal/excursion voltage).
/// - Any driver that did not match a specific named control falls back to the **global maximum**
///   across all observed speaker amp controls.
/// - Returns `None` when no valid readings are present (e.g. AOP-managed boards).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn resolve_per_driver_hw_vfs(
    readings: &[(String, f64)],
    targets: &[DriverGainTarget],
) -> Option<Vec<f64>> {
    if readings.is_empty() || targets.is_empty() {
        return None;
    }
    let mut per_driver: Vec<Option<f64>> = vec![None; targets.len()];
    let mut global_max: Option<f64> = None;
    for (name, hw_vfs) in readings {
        if !hw_vfs.is_finite() || *hw_vfs <= 0.0 {
            continue;
        }
        global_max = Some(global_max.map_or(*hw_vfs, |m| m.max(*hw_vfs)));
        for (slot, target) in per_driver.iter_mut().zip(targets.iter()) {
            if amp_control_matches_target(name, target) {
                *slot = Some(slot.map_or(*hw_vfs, |m| m.max(*hw_vfs)));
            }
        }
    }
    let fallback = global_max?;
    Some(
        per_driver
            .into_iter()
            .map(|v| v.unwrap_or(fallback))
            .collect(),
    )
}

/// Abstract instant-mute lease interface (standard Linux ALSA control or in-process mock).
pub trait SpeakerLease: Send {
    fn unmute(&mut self, params: LeaseParams) -> Result<(), LeaseError>;
    fn renew(&mut self) -> Result<(), LeaseError>;
    fn mute(&mut self) -> Result<(), LeaseError>;
    fn status(&self) -> Result<LeaseStatus, LeaseError>;
    /// Initialize hardware amplifier mixer controls (`* Speaker Volume`, `* Amp Gain Volume`,
    /// `* Speaker Switch`, `"Speaker Playback Mux"`, `ISENSE`/`VSENSE`).
    fn init_speaker_mixer(&mut self, _wants_sense: bool) -> Result<usize, LeaseError> {
        Ok(0)
    }
    /// Read TDM-slot-ordered speaker driver labels from `"Speaker Channel Map"` if exposed.
    fn speaker_channel_map(&self) -> Result<Option<Vec<String>>, LeaseError> {
        Ok(None)
    }
    /// Read back speaker amplifier gain controls and verify each driver's hardware Vfs
    /// does not exceed its configured `volts_full_scale` or the kernel-enforced gain cap.
    /// Returns per-driver active hardware full-scale voltages (`V_peak`, matching `targets`
    /// order, using conservative per-driver max) when discrete ALSA amp gain controls are
    /// exposed (`None` on AOP-managed boards).
    fn verify_amp_gain(&self, _targets: &[DriverGainTarget]) -> Result<Option<Vec<f64>>, LeaseError> {
        Ok(None)
    }
}

/// Verify that the kernel's TDM-slot-ordered `"Speaker Channel Map"` matches the
/// `DeviceConfig` driver count and tweeter/woofer role on every channel (#4 / H3).
pub(crate) fn verify_speaker_channel_map(
    cfg: &crate::config::DeviceConfig,
    hw_slots: &[String],
) -> Result<(), String> {
    if hw_slots.len() != cfg.output_channels {
        return Err(format!(
            "kernel Speaker Channel Map has {} slots ({:?}), expected {} for AID{}",
            hw_slots.len(),
            hw_slots,
            cfg.output_channels,
            cfg.acoustic_id
        ));
    }
    let dsp_tweeters = cfg.dsp_hpf_channel_mask(500.0);
    // On 6ch layouts where config driver names alternate L/R explicitly (e.g. w_l_1, w_r_1, ...),
    // also enforce woofer L/R side matching; on spp3 plists that group w_l_1/w_l_2/w_r_1/w_r_2
    // before FreakJoin interleaving, verify all 4 woofers are woofers and verify tweeter sides.
    let check_6ch_woofer_sides = cfg.output_channels == 6 && {
        let sides: Vec<Option<bool>> = cfg
            .safety
            .drivers
            .iter()
            .filter(|d| !crate::config::is_tweeter_name(&d.name))
            .map(|d| {
                let lc = d.name.to_ascii_lowercase();
                if lc.contains("_l") || lc.contains("left") {
                    Some(true)
                } else if lc.contains("_r") || lc.contains("right") {
                    Some(false)
                } else {
                    None
                }
            })
            .collect();
        sides.len() == 4 && sides[0] != sides[1]
    };

    for (idx, (hw, drv)) in hw_slots.iter().zip(cfg.safety.drivers.iter()).enumerate() {
        let hw_lc = hw.to_ascii_lowercase();
        let drv_lc = drv.name.to_ascii_lowercase();
        let hw_is_tweeter = hw_lc.contains("tweeter");
        let drv_is_tweeter = crate::config::is_tweeter_name(&drv.name)
            || dsp_tweeters.get(idx).copied().unwrap_or(false);
        if hw_is_tweeter != drv_is_tweeter {
            return Err(format!(
                "channel {idx} role mismatch: hardware slot is '{hw}' (tweeter={hw_is_tweeter}) \
                 but config driver '{}' has tweeter={drv_is_tweeter}",
                drv.name
            ));
        }
        if hw_is_tweeter || cfg.output_channels <= 4 || check_6ch_woofer_sides {
            let hw_left = hw_lc.contains("left");
            let hw_right = hw_lc.contains("right");
            let drv_left = drv_lc == "l"
                || drv_lc == "lw"
                || drv_lc == "lt"
                || drv_lc.contains("_l")
                || drv_lc.contains("left");
            let drv_right = drv_lc == "r"
                || drv_lc == "rw"
                || drv_lc == "rt"
                || drv_lc.contains("_r")
                || drv_lc.contains("right");
            if (hw_left && drv_right && !drv_left) || (hw_right && drv_left && !drv_right) {
                return Err(format!(
                    "channel {idx} side mismatch: hardware slot is '{hw}' but config driver is '{}'",
                    drv.name
                ));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-UAPI Linux ALSA control implementation (`/dev/snd/controlC*`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub mod linux {
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};

    use super::{
        DEFAULT_WATCHDOG_MS, DriverGainTarget, LeaseError, LeaseParams, LeaseStatus,
        SPEAKER_CHMAP_KCTL, SPEAKER_FAULT_KCTL, SPEAKER_MAGIC_STRICT, SPEAKER_UNLOCK_KCTL,
        SpeakerLease, expected_vfs_for_amp_control, resolve_per_driver_hw_vfs,
    };

    // Standard Linux `<uapi/sound/asound.h>` constants and ABI structs (zero custom UAPI).
    const SNDRV_CTL_ELEM_IFACE_MIXER: i32 = 2;
    const SNDRV_CTL_ELEM_ID_NAME_MAXLEN: usize = 44;

    const IOC_WRITE: libc::c_ulong = 1;
    const IOC_READ: libc::c_ulong = 2;
    const IOC_READWRITE: libc::c_ulong = IOC_READ | IOC_WRITE;
    const ALSA_CTL_MAGIC: libc::c_ulong = b'U' as libc::c_ulong;

    const fn ioc(dir: libc::c_ulong, nr: libc::c_ulong, size: usize) -> libc::c_ulong {
        (dir << 30) | ((size as libc::c_ulong) << 16) | (ALSA_CTL_MAGIC << 8) | nr
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlElemId {
        numid: u32,
        iface: i32,
        device: u32,
        subdevice: u32,
        name: [u8; SNDRV_CTL_ELEM_ID_NAME_MAXLEN],
        index: u32,
    }

    impl SndCtlElemId {
        fn mixer(name: &str) -> Self {
            let mut id = Self {
                numid: 0,
                iface: SNDRV_CTL_ELEM_IFACE_MIXER,
                device: 0,
                subdevice: 0,
                name: [0u8; SNDRV_CTL_ELEM_ID_NAME_MAXLEN],
                index: 0,
            };
            let bytes = name.as_bytes();
            let n = bytes.len().min(SNDRV_CTL_ELEM_ID_NAME_MAXLEN - 1);
            id.name[..n].copy_from_slice(&bytes[..n]);
            id
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union SndCtlElemValueUnion {
        integer: [libc::c_long; 128],
        integer64: [i64; 64],
        enumerated: [u32; 128],
        bytes: [u8; 512],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlElemValue {
        id: SndCtlElemId,
        indirect: u32,
        value: SndCtlElemValueUnion,
        reserved: [u8; 128],
    }

    impl SndCtlElemValue {
        fn new(id: SndCtlElemId) -> Self {
            Self {
                id,
                indirect: 0,
                value: SndCtlElemValueUnion { integer: [0; 128] },
                reserved: [0u8; 128],
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlElemList {
        offset: u32,
        space: u32,
        used: u32,
        count: u32,
        pids: *mut SndCtlElemId,
        reserved: [u8; 50],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlElemInfoInteger {
        min: libc::c_long,
        max: libc::c_long,
        step: libc::c_long,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union SndCtlElemInfoValue {
        integer: SndCtlElemInfoInteger,
        raw: [u8; 128],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndCtlElemInfo {
        id: SndCtlElemId,
        elem_type: i32,
        access: u32,
        count: u32,
        owner: libc::pid_t,
        value: SndCtlElemInfoValue,
        dimen: [u16; 4],
        reserved: [u8; 56],
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<SndCtlElemId>() == 64);
        assert!(std::mem::size_of::<SndCtlElemList>() == 80);
        assert!(std::mem::size_of::<SndCtlElemInfo>() == 272);
        assert!(std::mem::size_of::<SndCtlElemValue>() == 1224);
    };

    const SNDRV_CTL_ELEM_TYPE_BOOLEAN: i32 = 1;
    const SNDRV_CTL_ELEM_TYPE_INTEGER: i32 = 2;
    const SNDRV_CTL_ELEM_TYPE_ENUMERATED: i32 = 3;
    const SNDRV_CTL_ELEM_TYPE_BYTES: i32 = 4;

    const SNDRV_CTL_IOCTL_ELEM_LIST: libc::c_ulong =
        ioc(IOC_READWRITE, 0x10, std::mem::size_of::<SndCtlElemList>());
    const SNDRV_CTL_IOCTL_ELEM_INFO: libc::c_ulong =
        ioc(IOC_READWRITE, 0x11, std::mem::size_of::<SndCtlElemInfo>());
    const SNDRV_CTL_IOCTL_ELEM_READ: libc::c_ulong =
        ioc(IOC_READWRITE, 0x12, std::mem::size_of::<SndCtlElemValue>());
    const SNDRV_CTL_IOCTL_ELEM_WRITE: libc::c_ulong =
        ioc(IOC_READWRITE, 0x13, std::mem::size_of::<SndCtlElemValue>());
    const SNDRV_CTL_IOCTL_ELEM_LOCK: libc::c_ulong =
        ioc(IOC_WRITE, 0x14, std::mem::size_of::<SndCtlElemId>());
    const SNDRV_CTL_IOCTL_ELEM_UNLOCK: libc::c_ulong =
        ioc(IOC_WRITE, 0x15, std::mem::size_of::<SndCtlElemId>());

    pub struct LinuxAlsaLease {
        file: File,
        unlock_id: SndCtlElemId,
        fault_id: SndCtlElemId,
        locked: bool,
    }

    impl LinuxAlsaLease {
        /// Open a specific ALSA control device (e.g. `/dev/snd/controlC0`) and lock
        /// `"Speaker Volume Unlock"` for exclusive strict-mode speaker protection.
        pub fn open(path: &Path) -> Result<Self, LeaseError> {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .map_err(|source| LeaseError::Open {
                    path: path.display().to_string(),
                    source,
                })?;

            let unlock_id = SndCtlElemId::mixer(SPEAKER_UNLOCK_KCTL);
            let fault_id = SndCtlElemId::mixer(SPEAKER_FAULT_KCTL);

            // Verify control exists and acquire exclusive ALSA element lock.
            let ret = unsafe {
                libc::ioctl(
                    file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_LOCK as _,
                    &unlock_id as *const _,
                )
            };
            if ret < 0 {
                return Err(LeaseError::Ioctl {
                    op: "SNDRV_CTL_IOCTL_ELEM_LOCK",
                    source: std::io::Error::last_os_error(),
                });
            }

            Ok(Self {
                file,
                unlock_id,
                fault_id,
                locked: true,
            })
        }

        /// Auto-discover `/dev/snd/controlC0..31` exposing `"Speaker Volume Unlock"`.
        pub fn open_auto() -> Result<Self, LeaseError> {
            for card in 0..32u32 {
                let path = PathBuf::from(format!("/dev/snd/controlC{card}"));
                if !path.exists() {
                    continue;
                }
                if let Ok(lease) = Self::open(&path) {
                    return Ok(lease);
                }
            }
            Err(LeaseError::NotFound {
                kctl: SPEAKER_UNLOCK_KCTL,
            })
        }

        fn write_unlock(&self, val: i32, op: &'static str) -> Result<(), LeaseError> {
            let mut ev = SndCtlElemValue::new(self.unlock_id);
            unsafe {
                ev.value.integer[0] = val as libc::c_long;
            }
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_WRITE as _,
                    &mut ev as *mut _,
                )
            };
            if ret < 0 {
                let err = std::io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::ETIMEDOUT) | Some(libc::EPIPE)) {
                    return Err(LeaseError::Expired);
                }
                return Err(LeaseError::Ioctl { op, source: err });
            }
            Ok(())
        }

        fn read_int(&self, id: SndCtlElemId, op: &'static str) -> Result<i64, LeaseError> {
            let mut ev = SndCtlElemValue::new(id);
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_READ as _,
                    &mut ev as *mut _,
                )
            };
            if ret < 0 {
                return Err(LeaseError::Ioctl {
                    op,
                    source: std::io::Error::last_os_error(),
                });
            }
            Ok(unsafe { ev.value.integer[0] as i64 })
        }
    }

    impl SpeakerLease for LinuxAlsaLease {
        fn unmute(&mut self, _params: LeaseParams) -> Result<(), LeaseError> {
            self.write_unlock(SPEAKER_MAGIC_STRICT, "ELEM_WRITE(STRICT_UNMUTE)")
        }

        fn renew(&mut self) -> Result<(), LeaseError> {
            self.write_unlock(SPEAKER_MAGIC_STRICT, "ELEM_WRITE(STRICT_RENEW)")
        }

        fn mute(&mut self) -> Result<(), LeaseError> {
            self.write_unlock(0, "ELEM_WRITE(MUTE)")
        }

        fn status(&self) -> Result<LeaseStatus, LeaseError> {
            let active = self.read_int(self.unlock_id, "ELEM_READ(UNLOCK)")? != 0;
            let fault_flags = self.read_int(self.fault_id, "ELEM_READ(FAULT)")? as u32;
            Ok(LeaseStatus {
                armed: u32::from(active),
                muted: u32::from(!active),
                timeout_ms: DEFAULT_WATCHDOG_MS,
                fault_flags,
            })
        }

        fn init_speaker_mixer(&mut self, wants_sense: bool) -> Result<usize, LeaseError> {
            // Query total mixer control count on this Apple audio card.
            let mut list: SndCtlElemList = unsafe { std::mem::zeroed() };
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_LIST as _,
                    &mut list as *mut _,
                )
            };
            if ret < 0 || list.count == 0 {
                return Ok(0);
            }
            let total = (list.count as usize).min(512);
            let mut ids: Vec<SndCtlElemId> = vec![unsafe { std::mem::zeroed() }; total];
            list.offset = 0;
            list.space = total as u32;
            list.pids = ids.as_mut_ptr();
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_LIST as _,
                    &mut list as *mut _,
                )
            };
            if ret < 0 {
                return Ok(0);
            }

            let mut updated = 0usize;
            for &id in &ids[..(list.used as usize).min(total)] {
                if id.iface != SNDRV_CTL_ELEM_IFACE_MIXER {
                    continue;
                }
                let len = id.name.iter().position(|&b| b == 0).unwrap_or(id.name.len());
                let name = std::str::from_utf8(&id.name[..len]).unwrap_or("");
                let is_spk_mux = name == "Speaker Playback Mux";
                let (is_vol, is_sw, is_sense) = super::classify_speaker_mixer_control(name);
                if !is_vol && !is_sw && !is_sense && !is_spk_mux {
                    continue;
                }

                let mut info: SndCtlElemInfo = unsafe { std::mem::zeroed() };
                info.id = id;
                if unsafe {
                    libc::ioctl(
                        self.file.as_raw_fd(),
                        SNDRV_CTL_IOCTL_ELEM_INFO as _,
                        &mut info as *mut _,
                    )
                } < 0
                {
                    continue;
                }
                let count = (info.count as usize).clamp(1, 128);
                let mut ev = SndCtlElemValue::new(id);
                if is_spk_mux && info.elem_type == SNDRV_CTL_ELEM_TYPE_ENUMERATED {
                    // Route MCA speaker playback to Secondary (index 1: PCM1 TX on M1-M3,
                    // PCM0 TX 4ch speakers on M4 Air T8132), leaving Primary free for jack.
                    unsafe {
                        ev.value.enumerated[0] = 1;
                    }
                } else {
                    let val: libc::c_long = if is_vol && info.elem_type == SNDRV_CTL_ELEM_TYPE_INTEGER {
                        // `macaudio` clamps max to calibrated 0 dB / amp_gain when unlocked.
                        unsafe { info.value.integer.max }
                    } else if is_sw && info.elem_type == SNDRV_CTL_ELEM_TYPE_BOOLEAN {
                        1
                    } else if is_sense && info.elem_type == SNDRV_CTL_ELEM_TYPE_BOOLEAN {
                        libc::c_long::from(wants_sense)
                    } else {
                        continue;
                    };
                    unsafe {
                        for ch in 0..count {
                            ev.value.integer[ch] = val;
                        }
                    }
                }
                if unsafe {
                    libc::ioctl(
                        self.file.as_raw_fd(),
                        SNDRV_CTL_IOCTL_ELEM_WRITE as _,
                        &mut ev as *mut _,
                    )
                } == 0
                {
                    updated += 1;
                }
            }
            Ok(updated)
        }

        fn speaker_channel_map(&self) -> Result<Option<Vec<String>>, LeaseError> {
            let id = SndCtlElemId::mixer(SPEAKER_CHMAP_KCTL);
            let mut info: SndCtlElemInfo = unsafe { std::mem::zeroed() };
            info.id = id;
            if unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_INFO as _,
                    &mut info as *mut _,
                )
            } < 0
            {
                return Err(LeaseError::HardwareMismatch(format!(
                    "kernel control '{}' missing or unreadable: {}",
                    SPEAKER_CHMAP_KCTL,
                    std::io::Error::last_os_error()
                )));
            }
            if info.elem_type != SNDRV_CTL_ELEM_TYPE_BYTES || info.count == 0 {
                return Err(LeaseError::HardwareMismatch(format!(
                    "kernel control '{}' has unexpected type {} or empty count {}",
                    SPEAKER_CHMAP_KCTL, info.elem_type, info.count
                )));
            }
            let mut ev = SndCtlElemValue::new(id);
            let ret = unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_READ as _,
                    &mut ev as *mut _,
                )
            };
            if ret < 0 {
                return Err(LeaseError::Ioctl {
                    op: "ELEM_READ(CHMAP)",
                    source: std::io::Error::last_os_error(),
                });
            }
            let raw = unsafe { &ev.value.bytes[..(info.count as usize).min(512)] };
            let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let s = std::str::from_utf8(&raw[..nul])
                .map_err(|e| {
                    LeaseError::HardwareMismatch(format!(
                        "kernel control '{}' is not valid UTF-8: {e}",
                        SPEAKER_CHMAP_KCTL
                    ))
                })?
                .trim();
            if s.is_empty() {
                return Err(LeaseError::HardwareMismatch(format!(
                    "kernel control '{}' is empty",
                    SPEAKER_CHMAP_KCTL
                )));
            }
            let slots: Vec<String> = s
                .split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect();
            if slots.is_empty() {
                return Err(LeaseError::HardwareMismatch(format!(
                    "kernel control '{}' parsed to zero channel slots",
                    SPEAKER_CHMAP_KCTL
                )));
            }
            Ok(Some(slots))
        }

        fn verify_amp_gain(&self, targets: &[DriverGainTarget]) -> Result<Option<Vec<f64>>, LeaseError> {
            let mut list: SndCtlElemList = unsafe { std::mem::zeroed() };
            if unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_LIST as _,
                    &mut list as *mut _,
                )
            } < 0
            {
                return Err(LeaseError::Ioctl {
                    op: "ELEM_LIST(AMP_GAIN_COUNT)",
                    source: std::io::Error::last_os_error(),
                });
            }
            if list.count == 0 {
                return Err(LeaseError::HardwareMismatch(
                    "ALSA control card reported zero mixer elements".to_string(),
                ));
            }
            let total = (list.count as usize).min(512);
            let mut ids: Vec<SndCtlElemId> = vec![unsafe { std::mem::zeroed() }; total];
            list.offset = 0;
            list.space = total as u32;
            list.pids = ids.as_mut_ptr();
            if unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_LIST as _,
                    &mut list as *mut _,
                )
            } < 0
            {
                return Err(LeaseError::Ioctl {
                    op: "ELEM_LIST(AMP_GAIN)",
                    source: std::io::Error::last_os_error(),
                });
            }

            let mut saw_speaker_vol_ctl = false;
            let mut checked_amp_gain = 0usize;
            let mut readings: Vec<(String, f64)> = Vec::new();
            for &id in &ids[..(list.used as usize).min(total)] {
                if id.iface != SNDRV_CTL_ELEM_IFACE_MIXER {
                    continue;
                }
                let len = id.name.iter().position(|&b| b == 0).unwrap_or(id.name.len());
                let name = std::str::from_utf8(&id.name[..len]).unwrap_or("");
                if name.starts_with("Jack ")
                    || name.contains("Headphone")
                    || name.contains("Headset")
                {
                    continue;
                }
                if name.ends_with("Speaker Volume") || name.ends_with("Speaker Playback Volume") {
                    saw_speaker_vol_ctl = true;
                }
                if !name.ends_with("Amp Gain Volume") {
                    continue;
                }
                let mut info: SndCtlElemInfo = unsafe { std::mem::zeroed() };
                info.id = id;
                if unsafe {
                    libc::ioctl(
                        self.file.as_raw_fd(),
                        SNDRV_CTL_IOCTL_ELEM_INFO as _,
                        &mut info as *mut _,
                    )
                } < 0
                {
                    return Err(LeaseError::Ioctl {
                        op: "ELEM_INFO(AMP_GAIN)",
                        source: std::io::Error::last_os_error(),
                    });
                }
                if info.elem_type != SNDRV_CTL_ELEM_TYPE_INTEGER {
                    return Err(LeaseError::HardwareMismatch(format!(
                        "{name} has unexpected ALSA control type {}",
                        info.elem_type
                    )));
                }
                let mut ev = SndCtlElemValue::new(id);
                if unsafe {
                    libc::ioctl(
                        self.file.as_raw_fd(),
                        SNDRV_CTL_IOCTL_ELEM_READ as _,
                        &mut ev as *mut _,
                    )
                } < 0
                {
                    return Err(LeaseError::Ioctl {
                        op: "ELEM_READ(AMP_GAIN)",
                        source: std::io::Error::last_os_error(),
                    });
                }
                let val = unsafe { ev.value.integer[0] };
                let max_cap = unsafe { info.value.integer.max };
                if val > max_cap {
                    return Err(LeaseError::HardwareMismatch(format!(
                        "{name} readback {val} exceeds kernel cap {max_cap}"
                    )));
                }
                // TAS2764/SN012776 analog gain register step: 11.0 + 0.5*val dBV_rms -> Vpeak.
                let hw_vfs = 10.0_f64.powf((11.0 + 0.5 * (val as f64)) / 20.0)
                    * std::f64::consts::SQRT_2;
                let expected_vfs = expected_vfs_for_amp_control(name, targets).ok_or_else(|| {
                    LeaseError::HardwareMismatch(format!(
                        "no valid configured volts_full_scale for {name}"
                    ))
                })?;
                // Tight per-driver ceiling (<= 1.05x, strictly below one 0.5 dB step).
                if hw_vfs > expected_vfs * 1.05 {
                    return Err(LeaseError::HardwareMismatch(format!(
                        "{name} hardware Vfs ({hw_vfs:.2} Vpk at step {val}) exceeds per-driver config volts_full_scale ({expected_vfs:.2} Vpk)"
                    )));
                }
                if hw_vfs.is_finite() && hw_vfs > 0.0 {
                    readings.push((name.to_string(), hw_vfs));
                }
                checked_amp_gain += 1;
            }
            // MCA boards that expose discrete amplifier Speaker Volume controls must also expose
            // verifiable Amp Gain Volume controls (AOP boards have neither and manage gain in firmware).
            if saw_speaker_vol_ctl && checked_amp_gain == 0 {
                return Err(LeaseError::HardwareMismatch(
                    "discrete amplifier controls present but zero Amp Gain Volume controls found"
                        .to_string(),
                ));
            }
            Ok(resolve_per_driver_hw_vfs(&readings, targets))
        }
    }

    impl Drop for LinuxAlsaLease {
        fn drop(&mut self) {
            // Best-effort explicit mute + unlock before fd close (ALSA core also unlocks
            // and mutes synchronously on fd release even on SIGKILL/OOM).
            let _ = self.mute();
            if self.locked {
                unsafe {
                    let _ = libc::ioctl(
                        self.file.as_raw_fd(),
                        SNDRV_CTL_IOCTL_ELEM_UNLOCK as _,
                        &self.unlock_id as *const _,
                    );
                }
                self.locked = false;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic in-process mock watchdog (for unit tests & macOS development)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct MockLease {
    armed: bool,
    timeout: Duration,
    last_kick: Option<Instant>,
    pub unmute_count: u64,
    pub renew_count: u64,
    pub mute_count: u64,
}

impl Default for MockLease {
    fn default() -> Self {
        Self {
            armed: false,
            timeout: Duration::from_millis(DEFAULT_WATCHDOG_MS as u64),
            last_kick: None,
            unmute_count: 0,
            renew_count: 0,
            mute_count: 0,
        }
    }
}

impl MockLease {
    pub fn is_effectively_muted(&self) -> bool {
        if !self.armed {
            return true;
        }
        match self.last_kick {
            Some(t) => t.elapsed() >= self.timeout,
            None => true,
        }
    }
}

impl SpeakerLease for MockLease {
    fn unmute(&mut self, params: LeaseParams) -> Result<(), LeaseError> {
        self.timeout = Duration::from_millis(params.timeout_ms.max(1) as u64);
        self.armed = true;
        self.last_kick = Some(Instant::now());
        self.unmute_count += 1;
        Ok(())
    }

    fn renew(&mut self) -> Result<(), LeaseError> {
        if self.is_effectively_muted() {
            self.armed = false;
            return Err(LeaseError::Expired);
        }
        self.last_kick = Some(Instant::now());
        self.renew_count += 1;
        Ok(())
    }

    fn mute(&mut self) -> Result<(), LeaseError> {
        self.armed = false;
        self.last_kick = None;
        self.mute_count += 1;
        Ok(())
    }

    fn status(&self) -> Result<LeaseStatus, LeaseError> {
        let muted = self.is_effectively_muted();
        Ok(LeaseStatus {
            armed: u32::from(self.armed && !muted),
            muted: u32::from(muted),
            timeout_ms: self.timeout.as_millis() as u32,
            fault_flags: 0,
        })
    }
}
