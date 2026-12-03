// SPDX-License-Identifier: GPL-2.0-or-later
//! User-session native PipeWire Audio/Sink (`beatdropd --pipewire-sink`).
//!
//! Runs inside the logged-in user's PipeWire session (`beatdropd-pipewire.service`),
//! registers `"Built-in Speakers"` natively in PipeWire, and streams unity-gain stereo
//! `f32` audio + desktop `mvsc` volume + mute state to the privileged system daemon
//! over `/run/beatdropd/audio.sock`.

use std::path::Path;

#[cfg(all(target_os = "linux", feature = "pipewire"))]
mod imp {
    use std::ffi::c_void;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use tracing::{info, warn};

    use crate::ipc::UnixAudioClient;

    type AudioCallback = unsafe extern "C" fn(
        userdata: *mut c_void,
        interleaved_stereo: *const f32,
        frames: u32,
        mvsc: f32,
        active: bool,
        muted: bool,
    );

    unsafe extern "C" {
        fn beatdrop_pw_run_sink(
            sample_rate: u32,
            period_frames: u32,
            initial_mvsc: f32,
            cb: AudioCallback,
            userdata: *mut c_void,
        ) -> i32;
    }

    struct SinkState {
        sock_path: PathBuf,
        client: Option<UnixAudioClient>,
        period_frames: usize,
        accum: Vec<f32>,
        last_reconnect: Instant,
    }

    impl SinkState {
        fn ensure_connected(&mut self) -> bool {
            if self.client.is_some() {
                return true;
            }
            if self.last_reconnect.elapsed() < Duration::from_millis(250) {
                return false;
            }
            self.last_reconnect = Instant::now();
            match UnixAudioClient::connect(&self.sock_path) {
                Ok(c) => {
                    self.period_frames = c.hello.period_frames as usize;
                    self.accum.clear();
                    info!(
                        socket = %self.sock_path.display(),
                        rate = c.hello.sample_rate_hz,
                        period = c.hello.period_frames,
                        "connected PipeWire sink to beatdropd system daemon"
                    );
                    self.client = Some(c);
                    true
                }
                Err(_) => false,
            }
        }

        fn push_audio(&mut self, samples: &[f32], mvsc: f32, active: bool, muted: bool) {
            if !self.ensure_connected() {
                return;
            }
            if !active || muted {
                self.accum.clear();
                let zeros = vec![0.0_f32; self.period_frames * 2];
                if let Some(ref mut c) = self.client {
                    if c.send_interleaved(&zeros, mvsc, active, muted).is_err() {
                        warn!("lost connection to beatdropd system daemon; will reconnect");
                        self.client = None;
                    }
                }
                return;
            }

            self.accum.extend_from_slice(samples);
            let chunk_samples = self.period_frames * 2;
            while self.accum.len() >= chunk_samples {
                let mut failed = false;
                if let Some(ref mut c) = self.client {
                    if c.send_interleaved(&self.accum[..chunk_samples], mvsc, true, false)
                        .is_err()
                    {
                        failed = true;
                    }
                }
                self.accum.drain(..chunk_samples);
                if failed {
                    warn!("lost connection to beatdropd system daemon; will reconnect");
                    self.client = None;
                    self.accum.clear();
                    break;
                }
            }
        }
    }

    unsafe extern "C" fn on_pw_audio(
        userdata: *mut c_void,
        interleaved_stereo: *const f32,
        frames: u32,
        mvsc: f32,
        active: bool,
        muted: bool,
    ) {
        let state = unsafe { &mut *(userdata as *mut SinkState) };
        let slice = if interleaved_stereo.is_null() || frames == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(interleaved_stereo, (frames as usize) * 2) }
        };
        state.push_audio(slice, mvsc, active, muted);
    }

    pub fn run(audio_socket: &Path, initial_mvsc: f64) -> Result<(), String> {
        crate::runtime::linux_rt::pin_to_efficiency_cores();
        // Wait briefly for system daemon socket to learn exact period_frames/rate,
        // or start with 48000 / 256 and reconnect seamlessly once beatdropd comes up.
        let mut rate = 48_000u32;
        let mut period = 256u32;
        let mut initial_client = None;
        for _ in 0..20 {
            if let Ok(c) = UnixAudioClient::connect(audio_socket) {
                rate = c.hello.sample_rate_hz;
                period = c.hello.period_frames;
                initial_client = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        let mut state = SinkState {
            sock_path: audio_socket.to_path_buf(),
            client: initial_client,
            period_frames: period as usize,
            accum: Vec::with_capacity((period as usize) * 8),
            last_reconnect: Instant::now() - Duration::from_secs(1),
        };

        info!(
            socket = %audio_socket.display(),
            rate,
            period,
            "starting native PipeWire Built-in Speakers sink"
        );
        let rc = unsafe {
            beatdrop_pw_run_sink(
                rate,
                period,
                initial_mvsc.clamp(0.0, 1.0) as f32,
                on_pw_audio,
                (&mut state as *mut SinkState).cast(),
            )
        };
        if rc != 0 {
            return Err(format!("PipeWire sink exited with status {rc}"));
        }
        Ok(())
    }
}

pub fn run_pipewire_sink(audio_socket: &Path, initial_mvsc: f64) -> Result<(), String> {
    #[cfg(all(target_os = "linux", feature = "pipewire"))]
    {
        imp::run(audio_socket, initial_mvsc)
    }
    #[cfg(not(all(target_os = "linux", feature = "pipewire")))]
    {
        let _ = (audio_socket, initial_mvsc);
        Err("this beatdropd binary was built without --features pipewire on Linux".to_string())
    }
}
