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
    /// Read back speaker amplifier gain controls and verify they do not exceed
    /// `max_expected_vfs` or the kernel-enforced gain cap.
    fn verify_amp_gain(&self, _max_expected_vfs: f64) -> Result<(), LeaseError> {
        Ok(())
    }
}

/// Verify that the kernel's TDM-slot-ordered `"Speaker Channel Map"` matches the
/// `DeviceConfig` driver count and tweeter/woofer role on every channel (#4).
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
    for (idx, (hw, drv)) in hw_slots.iter().zip(cfg.safety.drivers.iter()).enumerate() {
        let hw_lc = hw.to_ascii_lowercase();
        let drv_lc = drv.name.to_ascii_lowercase();
        let hw_is_tweeter = hw_lc.contains("tweeter");
        let drv_is_tweeter = drv_lc.starts_with("t_")
            || drv_lc == "lt"
            || drv_lc == "rt"
            || drv_lc.contains("tweeter");
        if hw_is_tweeter != drv_is_tweeter {
            return Err(format!(
                "channel {idx} role mismatch: hardware slot is '{hw}' (tweeter={hw_is_tweeter}) \
                 but config driver '{}' has tweeter={drv_is_tweeter}",
                drv.name
            ));
        }
        // Verify L/R side on tweeters and on non-6ch layouts (on 6ch AID35, Apple's spp3 plist
        // names all 4 identical woofers W_L_1/W_L_2/W_R_1/W_R_2 while FreakJoin routes L/R/L/R).
        if hw_is_tweeter || cfg.output_channels <= 4 {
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
        DEFAULT_WATCHDOG_MS, LeaseError, LeaseParams, LeaseStatus, SPEAKER_CHMAP_KCTL,
        SPEAKER_FAULT_KCTL, SPEAKER_MAGIC_STRICT, SPEAKER_UNLOCK_KCTL, SpeakerLease,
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
                return Ok(None);
            }
            if info.elem_type != SNDRV_CTL_ELEM_TYPE_BYTES || info.count == 0 {
                return Ok(None);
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
            let s = std::str::from_utf8(&raw[..nul]).unwrap_or("").trim();
            if s.is_empty() {
                return Ok(None);
            }
            let slots: Vec<String> = s
                .split(',')
                .map(|part| part.trim().to_string())
                .filter(|part| !part.is_empty())
                .collect();
            Ok(Some(slots))
        }

        fn verify_amp_gain(&self, max_expected_vfs: f64) -> Result<(), LeaseError> {
            let mut list: SndCtlElemList = unsafe { std::mem::zeroed() };
            if unsafe {
                libc::ioctl(
                    self.file.as_raw_fd(),
                    SNDRV_CTL_IOCTL_ELEM_LIST as _,
                    &mut list as *mut _,
                )
            } < 0
                || list.count == 0
            {
                return Ok(());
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
                return Ok(());
            }

            for &id in &ids[..(list.used as usize).min(total)] {
                if id.iface != SNDRV_CTL_ELEM_IFACE_MIXER {
                    continue;
                }
                let len = id.name.iter().position(|&b| b == 0).unwrap_or(id.name.len());
                let name = std::str::from_utf8(&id.name[..len]).unwrap_or("");
                if !name.ends_with("Amp Gain Volume")
                    || name.starts_with("Jack ")
                    || name.contains("Headphone")
                {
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
                    || info.elem_type != SNDRV_CTL_ELEM_TYPE_INTEGER
                {
                    continue;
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
                // TAS2764/SN012776 analog gain register step: 11.0 + 0.5*val dBV_peak -> Vpeak.
                let hw_vfs = 10.0_f64.powf((11.0 + 0.5 * (val as f64)) / 20.0);
                if max_expected_vfs.is_finite()
                    && max_expected_vfs > 0.0
                    && hw_vfs > max_expected_vfs * 1.20
                {
                    return Err(LeaseError::HardwareMismatch(format!(
                        "{name} hardware Vfs ({hw_vfs:.2} V at step {val}) exceeds config volts_full_scale ({max_expected_vfs:.2} V)"
                    )));
                }
            }
            Ok(())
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
