// SPDX-License-Identifier: GPL-2.0-or-later
//! Privilege-split Unix-socket audio IPC between the user-session PipeWire sink
//! (`beatdropd --pipewire-sink`) and the privileged hardware-safety daemon (`beatdropd`).
//!
//! Security & real-time design:
//! - The system daemon owns the hardware speaker PCM, ALSA `"Speaker Volume Unlock"`
//!   watchdog, and thermal state. It trusts NOTHING from the user session: all incoming
//!   samples are sanitized (NaN/Inf -> 0.0), `mvsc` is clamped to `[0.0, 1.0]`, and all
//!   DSP/thermal/excursion/velocity/power-rail limits are enforced inside the system daemon.
//! - Non-blocking `poll()` with a bounded `15 ms` timeout guarantees the RT audio loop
//!   never stalls past the 50 ms hard-IRQ watchdog when PipeWire pauses, switches to
//!   headphones, or restarts across GDM -> desktop login transitions.

use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tracing::{debug, info, warn};

use crate::runtime::{AudioInputSource, RuntimeError};

pub const DEFAULT_AUDIO_SOCKET: &str = "/run/beatdropd/audio.sock";

pub const HELLO_MAGIC: [u8; 4] = *b"BDRH";
pub const FRAME_MAGIC: [u8; 4] = *b"BDRF";
pub const PACE_MAGIC: [u8; 4] = *b"BDRP";
pub const PROTOCOL_VERSION: u32 = 1;

pub const FLAG_ACTIVE: u32 = 1 << 0;
pub const FLAG_MUTED: u32 = 1 << 1;

pub const HELLO_BYTES: usize = 16;
pub const FRAME_HEADER_BYTES: usize = 24;
pub const PACE_BYTES: usize = 16;
pub const MAX_IPC_FRAMES: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioHello {
    pub version: u32,
    pub sample_rate_hz: u32,
    pub period_frames: u32,
}

impl AudioHello {
    pub fn to_bytes(self) -> [u8; HELLO_BYTES] {
        let mut buf = [0u8; HELLO_BYTES];
        buf[0..4].copy_from_slice(&HELLO_MAGIC);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.sample_rate_hz.to_le_bytes());
        buf[12..16].copy_from_slice(&self.period_frames.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; HELLO_BYTES]) -> io::Result<Self> {
        if buf[0..4] != HELLO_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad hello magic"));
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != PROTOCOL_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported IPC version {version}"),
            ));
        }
        let sample_rate_hz = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let period_frames = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if sample_rate_hz == 0 || period_frames == 0 || (period_frames as usize) > MAX_IPC_FRAMES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid hello stream parameters",
            ));
        }
        Ok(Self {
            version,
            sample_rate_hz,
            period_frames,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioPacketHeader {
    pub flags: u32,
    pub mvsc: f32,
    pub frames: u32,
    pub seq: u64,
}

impl AudioPacketHeader {
    pub fn to_bytes(self) -> [u8; FRAME_HEADER_BYTES] {
        let mut buf = [0u8; FRAME_HEADER_BYTES];
        buf[0..4].copy_from_slice(&FRAME_MAGIC);
        buf[4..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..12].copy_from_slice(&self.mvsc.to_le_bytes());
        buf[12..16].copy_from_slice(&self.frames.to_le_bytes());
        buf[16..24].copy_from_slice(&self.seq.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; FRAME_HEADER_BYTES]) -> io::Result<Self> {
        if buf[0..4] != FRAME_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad frame magic"));
        }
        let flags = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let raw_mvsc = f32::from_le_bytes(buf[8..12].try_into().unwrap());
        let mvsc = if raw_mvsc.is_finite() {
            raw_mvsc.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let frames = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if (frames as usize) > MAX_IPC_FRAMES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "frame count exceeds MAX_IPC_FRAMES",
            ));
        }
        let seq = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        Ok(Self {
            flags,
            mvsc,
            frames,
            seq,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioPace {
    pub flags: u32,
    pub seq: u64,
}

impl AudioPace {
    pub fn to_bytes(self) -> [u8; PACE_BYTES] {
        let mut buf = [0u8; PACE_BYTES];
        buf[0..4].copy_from_slice(&PACE_MAGIC);
        buf[4..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..16].copy_from_slice(&self.seq.to_le_bytes());
        buf
    }
}

fn poll_readable(fd: i32, timeout_ms: i32) -> io::Result<bool> {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let ret = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if ret < 0 {
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(err);
    }
    Ok(ret > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0)
}

fn read_exact_with_timeout(
    stream: &mut UnixStream,
    dst: &mut [u8],
    timeout_ms: i32,
) -> io::Result<bool> {
    let mut got = 0usize;
    let mut body_deadline: Option<Instant> = None;
    while got < dst.len() {
        let wait = if got == 0 {
            timeout_ms
        } else {
            let dl = *body_deadline.get_or_insert_with(|| Instant::now() + Duration::from_millis(10));
            let rem = dl.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Ok(false);
            }
            rem.as_millis().clamp(1, 10) as i32
        };
        if !poll_readable(stream.as_raw_fd(), wait)? {
            return Ok(false);
        }
        match stream.read(&mut dst[got..]) {
            Ok(0) => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "client closed")),
            Ok(n) => got += n,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::Interrupted =>
            {
                continue;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// System-daemon side of the audio IPC socket, implementing `AudioInputSource`.
pub struct UnixAudioServer {
    path: PathBuf,
    listener: UnixListener,
    client: Option<UnixStream>,
    hello: AudioHello,
    mvsc_bits: Arc<AtomicU64>,
    client_muted: Arc<AtomicBool>,
    poll_timeout_ms: i32,
    idle_poll_timeout_ms: i32,
    consecutive_timeouts: u32,
    armed: bool,
    stream_paused: bool,
    raw_buf: Vec<u8>,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl UnixAudioServer {
    pub fn bind(
        path: &Path,
        sample_rate_hz: u32,
        period_frames: usize,
        mvsc_bits: Arc<AtomicU64>,
        client_muted: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path)?;
        // Allow user-session `beatdropd --pipewire-sink` (GDM or desktop user) to connect;
        // safety invariants remain strictly enforced inside the privileged system daemon.
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o666));
        listener.set_nonblocking(true)?;
        info!(path = %path.display(), "listening for PipeWire sink audio IPC");
        Ok(Self {
            path: path.to_path_buf(),
            listener,
            client: None,
            hello: AudioHello {
                version: PROTOCOL_VERSION,
                sample_rate_hz,
                period_frames: period_frames as u32,
            },
            mvsc_bits,
            client_muted,
            poll_timeout_ms: 12,
            idle_poll_timeout_ms: 500,
            consecutive_timeouts: 0,
            armed: false,
            stream_paused: false,
            raw_buf: vec![0u8; MAX_IPC_FRAMES * 2 * 4],
        })
    }

    fn try_accept(&mut self) {
        while let Ok((mut stream, _)) = self.listener.accept() {
            // Never allow a new connection to hijack an active PipeWire client.
            if self.client.is_some() {
                warn!("rejecting extra audio IPC connection while an active client is connected");
                drop(stream);
                continue;
            }
            if !peer_is_authorized(&stream) {
                warn!("rejecting unauthorized audio IPC peer");
                drop(stream);
                continue;
            }
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_write_timeout(Some(std::time::Duration::from_millis(10)));
            if let Err(e) = stream.write_all(&self.hello.to_bytes()) {
                warn!(error = %e, "failed to send IPC hello to audio client");
                continue;
            }
            let _ = stream.set_nonblocking(true);
            info!("accepted PipeWire audio sink client");
            self.client = Some(stream);
        }
    }
}

impl Drop for UnixAudioServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl AudioInputSource for UnixAudioServer {
    fn set_armed(&mut self, armed: bool) {
        self.armed = armed;
    }

    fn read_stereo(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<bool, RuntimeError> {
        self.try_accept();
        let frames = left.len().min(right.len());

        let Some(ref mut stream) = self.client else {
            left[..frames].fill(0.0);
            right[..frames].fill(0.0);
            self.client_muted.store(true, Ordering::Relaxed);
            self.stream_paused = false;
            self.consecutive_timeouts = 0;
            // Block cleanly on listener readability (instant wake on connect, <= 2 Hz idle wake).
            let _ = poll_readable(self.listener.as_raw_fd(), self.idle_poll_timeout_ms);
            return Ok(true);
        };

        // While armed, keep IPC wait below 1 hardware period (5.33 ms) — and 0 ms when
        // PipeWire explicitly paused — so `output.write_planar()` paces at exact 48 kHz
        // cadence without XRUNs or watchdog expiry during short pauses/seeks. Once
        // disarmed/idle, back off to 250 ms so E-cores enter CPU PD cleanly.
        let wait_ms = if self.armed {
            if self.stream_paused {
                0
            } else {
                4
            }
        } else if self.consecutive_timeouts >= 40 {
            250
        } else {
            self.poll_timeout_ms
        };
        let mut hdr_buf = [0u8; FRAME_HEADER_BYTES];
        match read_exact_with_timeout(stream, &mut hdr_buf, wait_ms) {
            Ok(false) => {
                self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
                left[..frames].fill(0.0);
                right[..frames].fill(0.0);
                return Ok(true);
            }
            Err(e) => {
                debug!(error = %e, "PipeWire audio client disconnected");
                self.client = None;
                self.consecutive_timeouts = 0;
                self.stream_paused = false;
                self.client_muted.store(true, Ordering::Relaxed);
                left[..frames].fill(0.0);
                right[..frames].fill(0.0);
                return Ok(true);
            }
            Ok(true) => {
                self.consecutive_timeouts = 0;
            }
        }

        let hdr = match AudioPacketHeader::from_bytes(&hdr_buf) {
            Ok(h) => h,
            Err(e) => {
                warn!(error = %e, "dropping audio client after invalid packet header");
                self.client = None;
                self.stream_paused = false;
                self.client_muted.store(true, Ordering::Relaxed);
                left[..frames].fill(0.0);
                right[..frames].fill(0.0);
                return Ok(true);
            }
        };

        let payload_bytes = (hdr.frames as usize) * 2 * 4;
        if payload_bytes > self.raw_buf.len() {
            self.raw_buf.resize(payload_bytes, 0);
        }
        if payload_bytes > 0 {
            match read_exact_with_timeout(stream, &mut self.raw_buf[..payload_bytes], 10) {
                Ok(true) => {}
                Ok(false) | Err(_) => {
                    warn!("audio client timed out mid-packet; disconnecting");
                    self.client = None;
                    self.stream_paused = false;
                    self.client_muted.store(true, Ordering::Relaxed);
                    left[..frames].fill(0.0);
                    right[..frames].fill(0.0);
                    return Ok(true);
                }
            }
        }

        // Send non-blocking pace acknowledgment back to PipeWire client.
        let pace = AudioPace {
            flags: 0,
            seq: hdr.seq,
        };
        let _ = stream.write(&pace.to_bytes());

        self.mvsc_bits
            .store((hdr.mvsc as f64).clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        // Only desktop mute (`FLAG_MUTED`) triggers immediate hardware mute; a PipeWire
        // pause (`!FLAG_ACTIVE`, e.g. video seek or brief track gap) feeds digital silence
        // through the normal `idle_mute_ms` hold window so the amps do not power-cycle.
        let explicitly_muted = (hdr.flags & FLAG_MUTED) != 0;
        let active = (hdr.flags & FLAG_ACTIVE) != 0;
        self.client_muted.store(explicitly_muted, Ordering::Relaxed);
        self.stream_paused = !active;

        if explicitly_muted || !active {
            left[..frames].fill(0.0);
            right[..frames].fill(0.0);
            return Ok(true);
        }

        let copy_n = frames.min(hdr.frames as usize);
        for f in 0..copy_n {
            let base = f * 8;
            let l = f32::from_le_bytes(self.raw_buf[base..base + 4].try_into().unwrap());
            let r = f32::from_le_bytes(self.raw_buf[base + 4..base + 8].try_into().unwrap());
            left[f] = if l.is_finite() {
                l.clamp(-16.0, 16.0)
            } else {
                0.0
            };
            right[f] = if r.is_finite() {
                r.clamp(-16.0, 16.0)
            } else {
                0.0
            };
        }
        if copy_n < frames {
            left[copy_n..frames].fill(0.0);
            right[copy_n..frames].fill(0.0);
        }

        Ok(true)
    }
}

#[cfg(target_os = "linux")]
fn peer_is_authorized(stream: &UnixStream) -> bool {
    let mut cred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let ret = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut cred as *mut _ as *mut libc::c_void,
            &mut len,
        )
    };
    if ret != 0 {
        return false;
    }
    let my_uid = unsafe { libc::geteuid() };
    if cred.uid == 0 || cred.uid == my_uid {
        return true;
    }
    // Check systemd-logind seat0 active console UID (readable by unprivileged beatdropd).
    if let Ok(seat) = std::fs::read_to_string("/run/systemd/seats/seat0") {
        for line in seat.lines() {
            if let Some(rest) = line.strip_prefix("ACTIVE_UID=") {
                if rest.trim().parse::<u32>().ok() == Some(cred.uid) {
                    return true;
                }
            }
        }
        return false;
    }
    // Non-systemd fallback: require an active user runtime directory.
    Path::new(&format!("/run/user/{}", cred.uid)).exists()
}

#[cfg(not(target_os = "linux"))]
fn peer_is_authorized(_stream: &UnixStream) -> bool {
    true
}

/// User-session PipeWire sink client connected to `/run/beatdropd/audio.sock`.
#[cfg_attr(not(all(target_os = "linux", feature = "pipewire")), allow(dead_code))]
pub struct UnixAudioClient {
    stream: UnixStream,
    pub hello: AudioHello,
    seq: u64,
    tx_buf: Vec<u8>,
}

#[cfg_attr(not(all(target_os = "linux", feature = "pipewire")), allow(dead_code))]
impl UnixAudioClient {
    pub fn connect(path: &Path) -> io::Result<Self> {
        let mut stream = UnixStream::connect(path)?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(std::time::Duration::from_millis(25)))?;
        let mut hbuf = [0u8; HELLO_BYTES];
        stream.read_exact(&mut hbuf)?;
        let hello = AudioHello::from_bytes(&hbuf)?;
        stream.set_read_timeout(Some(std::time::Duration::from_millis(2)))?;
        Ok(Self {
            stream,
            hello,
            seq: 0,
            tx_buf: Vec::with_capacity(FRAME_HEADER_BYTES + (hello.period_frames as usize) * 8),
        })
    }

    /// Send one interleaved stereo `f32` frame chunk (`interleaved.len() == frames * 2`).
    pub fn send_interleaved(
        &mut self,
        interleaved: &[f32],
        mvsc: f32,
        active: bool,
        muted: bool,
    ) -> io::Result<()> {
        let frames = (interleaved.len() / 2).min(MAX_IPC_FRAMES);
        let mut flags = 0u32;
        if active {
            flags |= FLAG_ACTIVE;
        }
        if muted {
            flags |= FLAG_MUTED;
        }
        self.seq = self.seq.wrapping_add(1);
        let hdr = AudioPacketHeader {
            flags,
            mvsc: if mvsc.is_finite() {
                mvsc.clamp(0.0, 1.0)
            } else {
                0.0
            },
            frames: frames as u32,
            seq: self.seq,
        };
        self.tx_buf.clear();
        self.tx_buf.extend_from_slice(&hdr.to_bytes());
        for &s in &interleaved[..frames * 2] {
            let clean = if s.is_finite() { s } else { 0.0 };
            self.tx_buf.extend_from_slice(&clean.to_le_bytes());
        }
        self.stream.write_all(&self.tx_buf)?;
        // Drain any pending pace acks without blocking the PipeWire RT callback.
        let _ = self.stream.set_nonblocking(true);
        let mut pbuf = [0u8; PACE_BYTES];
        let mut peer_eof = false;
        loop {
            match self.stream.read(&mut pbuf) {
                Ok(0) => {
                    peer_eof = true;
                    break;
                }
                Ok(_) => continue,
                Err(_) => break,
            }
        }
        let _ = self.stream.set_nonblocking(false);
        if peer_eof {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "daemon closed audio socket",
            ));
        }
        Ok(())
    }
}
