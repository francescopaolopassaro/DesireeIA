// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The engine carried inside the program: written to the user's cache folder, then loaded from there.

use std::fs;
use std::path::PathBuf;

#[cfg(all(feature = "bundled", all(windows, target_arch = "x86_64")))]
use desireeia_native_win_x64::FILES;

#[cfg(all(feature = "bundled", target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
use desireeia_native_linux_x64::FILES;

#[cfg(all(feature = "bundled", target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
use desireeia_native_linux_arm64::FILES;

#[cfg(not(all(
    feature = "bundled",
    any(
        all(windows, target_arch = "x86_64"),
        all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))
    )
)))]
const FILES: &[(&str, &[u8])] = &[];

/// The engine for AMD GPUs (ROCm), where there is one.
#[cfg(all(feature = "bundled", target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
use desireeia_native_linux_x64_hip::FILES as AMD_FILES;

#[cfg(not(all(feature = "bundled", target_os = "linux", target_env = "gnu", target_arch = "x86_64")))]
const AMD_FILES: &[(&str, &[u8])] = &[];

/// The user's own cache folder: never a shared temporary one, where another user could plant a library.
fn cache_dir() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_absolute());
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
    }?;
    Some(base.join("desireeia").join(env!("CARGO_PKG_VERSION")))
}

/// Path of the extracted engine, or `None` when this build carries none.
pub(crate) fn extract() -> std::io::Result<Option<PathBuf>> {
    write_out(FILES)
}

/// The same for the engine for AMD GPUs.
pub(crate) fn extract_amd() -> std::io::Result<Option<PathBuf>> {
    write_out(AMD_FILES)
}

fn write_out(files: &[(&str, &[u8])]) -> std::io::Result<Option<PathBuf>> {
    let (Some(&(engine, _)), Some(dir)) = (files.first(), cache_dir()) else { return Ok(None) };
    fs::create_dir_all(&dir)?;
    for &(name, content) in files {
        let path = dir.join(name);
        // Compared byte by byte: a damaged or replaced file is written again.
        if fs::read(&path).is_ok_and(|found| found == content) {
            continue;
        }
        // Written aside and renamed, so that another process never loads half a file.
        let partial = dir.join(format!("{name}.{}.tmp", std::process::id()));
        fs::write(&partial, content)?;
        if let Err(e) = fs::rename(&partial, &path) {
            let _ = fs::remove_file(&partial);
            if !fs::read(&path).is_ok_and(|found| found == content) {
                return Err(e);
            }
        }
    }
    Ok(Some(dir.join(engine)))
}
