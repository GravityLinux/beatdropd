// SPDX-License-Identifier: GPL-2.0-or-later
//! Optional build script: compiles `src/pw_sink_shim.c` against `libpipewire-0.3`
//! when built with `--features pipewire` on Linux (zero extra crates, no bindgen/clang).

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/pw_sink_shim.c");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=CC");

    if env::var_os("CARGO_FEATURE_PIPEWIRE").is_none() {
        return;
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    let pkg_config = env::var("PKG_CONFIG").unwrap_or_else(|_| "pkg-config".to_string());
    let cflags_out = Command::new(&pkg_config)
        .args(["--cflags", "libpipewire-0.3"])
        .output()
        .expect("failed to invoke pkg-config for libpipewire-0.3");
    assert!(
        cflags_out.status.success(),
        "pkg-config --cflags libpipewire-0.3 failed: {}",
        String::from_utf8_lossy(&cflags_out.stderr)
    );
    let libs_out = Command::new(&pkg_config)
        .args(["--libs", "libpipewire-0.3"])
        .output()
        .expect("failed to invoke pkg-config --libs libpipewire-0.3");
    assert!(
        libs_out.status.success(),
        "pkg-config --libs libpipewire-0.3 failed: {}",
        String::from_utf8_lossy(&libs_out.stderr)
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("pw_sink_shim.o");
    let lib_path = out_dir.join("libpw_sink_shim.a");

    let cc = env::var("CC").unwrap_or_else(|_| {
        let target = env::var("TARGET").unwrap_or_default();
        let host = env::var("HOST").unwrap_or_default();
        if target != host && target.starts_with("aarch64-") {
            "aarch64-linux-gnu-gcc".to_string()
        } else {
            "cc".to_string()
        }
    });

    let cflags_str = String::from_utf8_lossy(&cflags_out.stdout);
    let mut cmd = Command::new(&cc);
    cmd.args(["-std=gnu11", "-O2", "-Wall", "-Wextra", "-fPIC", "-c"]);
    for flag in cflags_str.split_whitespace() {
        cmd.arg(flag);
    }
    cmd.arg("src/pw_sink_shim.c").arg("-o").arg(&obj_path);
    let status = cmd.status().expect("failed to compile src/pw_sink_shim.c");
    assert!(status.success(), "compiling src/pw_sink_shim.c failed");

    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ar_status = Command::new(&ar)
        .args(["crs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to archive libpw_sink_shim.a");
    assert!(ar_status.success(), "archiving libpw_sink_shim.a failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=pw_sink_shim");
    println!("cargo:rustc-link-lib=m");

    let libs_str = String::from_utf8_lossy(&libs_out.stdout);
    for token in libs_str.split_whitespace() {
        if let Some(dir) = token.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={dir}");
        } else if let Some(lib) = token.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
