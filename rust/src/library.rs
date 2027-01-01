// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Finding and loading the native engine.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use libloading::Library;

use crate::error::{Error, Result};
use crate::ffi::{Api, ABI_VERSION};

static API: OnceLock<Api> = OnceLock::new();
static LOADING: Mutex<()> = Mutex::new(());

#[cfg(windows)]
const NAMES: &[&str] = &["DesireeIALocaleEngine.dll"];
#[cfg(target_os = "macos")]
const NAMES: &[&str] = &["libDesireeIALocaleEngine.dylib"];
#[cfg(all(unix, not(target_os = "macos")))]
const NAMES: &[&str] = &["libDesireeIALocaleEngine.so", "DesireeIALocaleEngine.so"];

/// Loads the engine from `path`. Call it before anything else to choose the
/// library; without it `DESIREEIA_NATIVE_LIB` is used, then the folder of the
/// running executable, then the engine bundled with the program (feature
/// `bundled`), then the system search path. The engine is loaded once
/// per process: a later call does nothing.
pub fn load_library(path: impl AsRef<Path>) -> Result<()> {
    let _guard = LOADING.lock().unwrap_or_else(|e| e.into_inner());
    if API.get().is_none() {
        let api = open(path.as_ref())?;
        let _ = API.set(api);
    }
    Ok(())
}

pub(crate) fn api() -> Result<&'static Api> {
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let _guard = LOADING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(api) = API.get() {
        return Ok(api);
    }
    let api = search()?;
    Ok(API.get_or_init(|| api))
}

/// The table of an engine already loaded: for code holding a native handle.
pub(crate) fn loaded() -> &'static Api {
    API.get().expect("a native handle exists only after the engine was loaded")
}

const AMD_NAME: &str = "DesireeIALocaleEngineHip.so";

/// Families the ROCm engine is built for, as the kernel driver writes them (110502 is gfx1152).
const AMD_GPUS: [std::ops::RangeInclusive<u32>; 4] =
    [100300..=100306, 110000..=110003, 110500..=110503, 120000..=120001];

/// Linux x64 with an AMD GPU the ROCm engine supports and no NVIDIA one, which comes first.
/// `DESIREEIA_AMD=0` turns the ROCm engine off.
fn amd_gpu() -> bool {
    cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && std::env::var_os("DESIREEIA_AMD").is_none_or(|v| v != "0")
        && amd_gpu_in(Path::new("/"))
}

fn amd_gpu_in(root: &Path) -> bool {
    if root.join("proc/driver/nvidia/version").exists() {
        return false;
    }
    let Ok(nodes) = std::fs::read_dir(root.join("sys/class/kfd/kfd/topology/nodes")) else { return false };
    nodes.flatten().filter_map(|n| std::fs::read_to_string(n.path().join("properties")).ok()).any(|text| {
        text.lines()
            .filter_map(|l| l.strip_prefix("gfx_target_version ")?.trim().parse::<u32>().ok())
            .any(|v| AMD_GPUS.iter().any(|family| family.contains(&v)))
    })
}

fn search() -> Result<Api> {
    if let Some(path) = std::env::var_os("DESIREEIA_NATIVE_LIB").filter(|p| !p.is_empty()) {
        return open(Path::new(&path));
    }
    let beside_exe: Option<PathBuf> = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    // An AMD GPU has an engine of its own; without the ROCm runtime it does not load and the usual one is used.
    if amd_gpu() {
        let beside = beside_exe.as_ref().map(|d| d.join(AMD_NAME)).filter(|p| p.is_file());
        if let Some(Ok(api)) = beside.or_else(|| crate::bundled::extract_amd().ok().flatten()).map(|p| open(&p)) {
            return Ok(api);
        }
    }
    if let Some(dir) = beside_exe {
        if let Some(found) = NAMES.iter().map(|n| dir.join(n)).find(|p| p.is_file()) {
            return open(&found);
        }
    }
    if let Some(bundled) = crate::bundled::extract()? {
        return open(&bundled);
    }
    let mut last = None;
    for name in NAMES {
        match open(Path::new(name)) {
            Ok(api) => return Ok(api),
            Err(e) => last = Some(e),
        }
    }
    Err(Error::Library(format!(
        "cannot find {}: set DESIREEIA_NATIVE_LIB to its path, put it next to the executable, \
         or call desireeia::load_library ({})",
        NAMES[0],
        last.map(|e| e.to_string()).unwrap_or_default()
    )))
}

#[cfg(windows)]
fn open_raw(path: &Path) -> std::result::Result<Library, libloading::Error> {
    use libloading::os::windows::{Library as Windows, LOAD_WITH_ALTERED_SEARCH_PATH};
    // The DLLs shipped beside the engine (cudart, MinGW runtime) are only found
    // with the altered search path, which needs an absolute path.
    let flags = if path.is_absolute() { LOAD_WITH_ALTERED_SEARCH_PATH } else { 0 };
    // SAFETY: loading the engine runs its initializers, which is what the caller asked for.
    unsafe { Windows::load_with_flags(path, flags) }.map(Library::from)
}

#[cfg(not(windows))]
fn open_raw(path: &Path) -> std::result::Result<Library, libloading::Error> {
    // SAFETY: loading the engine runs its initializers, which is what the caller asked for.
    unsafe { Library::new(path) }
}

fn open(path: &Path) -> Result<Api> {
    let absolute = if path.is_file() { std::fs::canonicalize(path).ok().map(plain) } else { None };
    let path = absolute.as_deref().unwrap_or(path);
    let fail = |e: libloading::Error| Error::Library(format!("{}: {e}", path.display()));
    let lib = open_raw(path).map_err(fail)?;
    // SAFETY: the signature is the one of abi.h; the version is checked before the rest is resolved.
    let version =
        unsafe { lib.get::<unsafe extern "C" fn() -> i32>(b"desireeia_abi_version\0").map(|f| f()).unwrap_or(0) };
    if version < ABI_VERSION {
        return Err(Error::Library(format!(
            "{}: native engine interface {version} is older than this crate ({ABI_VERSION})",
            path.display()
        )));
    }
    // SAFETY: the engine reports an ABI that contains every symbol.
    let api = unsafe { Api::resolve(&lib) }.map_err(fail)?;
    std::mem::forget(lib); // the table is 'static: the engine stays loaded
    Ok(api)
}

/// `canonicalize` gives `\\?\C:\...` on Windows, which the loader does not always accept.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(s) if !s.starts_with("UNC\\") => PathBuf::from(s),
        _ => path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_engine_only_with_its_hardware() {
        let root = std::env::temp_dir().join(format!("desireeia-amd-{}", std::process::id()));
        let node = root.join("sys/class/kfd/kfd/topology/nodes/1");
        assert!(!amd_gpu_in(&root));
        std::fs::create_dir_all(&node).unwrap();
        for (version, wanted) in [("0", false), ("90012", false), ("100302", true), ("110502", true), ("120001", true)] {
            std::fs::write(node.join("properties"), format!("simd_count 8\ngfx_target_version {version}\n")).unwrap();
            assert_eq!(amd_gpu_in(&root), wanted, "{version}");
        }
        std::fs::create_dir_all(root.join("proc/driver/nvidia")).unwrap();
        std::fs::write(root.join("proc/driver/nvidia/version"), "x").unwrap();
        assert!(!amd_gpu_in(&root));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
