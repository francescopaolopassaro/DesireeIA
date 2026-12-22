// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Process-wide functions of the engine.

use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::sync::{Arc, RwLock};

use crate::error::{check, cpath, last_error_text, text_of, Result};
use crate::ffi;
use crate::library::api;
use crate::types::ExecutionPlan;

/// Receives the engine's log lines, possibly from its own threads.
pub type Logger = Arc<dyn Fn(&str) + Send + Sync>;

/// A GPU the engine can use.
#[derive(Clone, Debug)]
pub struct Gpu {
    pub index: i32,
    pub name: String,
    pub total_bytes: u64,
    /// Free video memory at the moment of the probe.
    pub free_bytes: u64,
    pub compute_capability: (i32, i32),
    pub multiprocessors: i32,
}

/// What the machine offers.
#[derive(Clone, Debug, Default)]
pub struct HardwareProfile {
    pub cpu_threads: i32,
    pub avx: bool,
    pub avx2: bool,
    pub avx512: bool,
    pub neon: bool,
    pub cuda_device_count: i32,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub intel_gpu_count: i32,
    pub axelera_device_count: i32,
    pub metal: bool,
    pub vulkan: bool,
    pub gpus: Vec<Gpu>,
}

/// Version string of the native engine.
pub fn version() -> Result<String> {
    let api = api()?;
    // SAFETY: the engine returns a static NUL-terminated string.
    Ok(unsafe { CStr::from_ptr((api.desireeia_version)()) }.to_string_lossy().into_owned())
}

/// Interface version of the native engine.
pub fn abi_version() -> Result<i32> {
    // SAFETY: no arguments.
    Ok(unsafe { (api()?.desireeia_abi_version)() })
}

/// Text of the last error raised on the calling thread.
pub fn last_error() -> Result<String> {
    api()?;
    Ok(last_error_text(std::ptr::null_mut()))
}

/// GPUs the engine can use (empty without CUDA).
pub fn gpus() -> Result<Vec<Gpu>> {
    let api = api()?;
    let mut out = Vec::new();
    // SAFETY: `info` is a valid, writable struct of the expected layout.
    unsafe {
        for index in 0..(api.desireeia_gpu_count)() {
            let mut info: ffi::GpuInfo = std::mem::zeroed();
            if (api.desireeia_probe_gpu)(index, &mut info) != 0 {
                continue;
            }
            let name: Vec<u8> = info.name.iter().map(|&c| c as u8).collect();
            out.push(Gpu {
                index,
                name: text_of(&name),
                total_bytes: info.total_bytes,
                free_bytes: info.free_bytes,
                compute_capability: (info.cc_major, info.cc_minor),
                multiprocessors: info.multiprocessors,
            });
        }
    }
    Ok(out)
}

fn probe_native() -> Result<ffi::HwInfo> {
    let api = api()?;
    let mut hw = ffi::HwInfo::default();
    // SAFETY: `hw` is writable.
    let rc = unsafe { (api.desireeia_probe_hw)(&mut hw) };
    check(rc, "probe_hw", std::ptr::null_mut())?;
    Ok(hw)
}

/// Probes the machine.
pub fn detect_hardware() -> Result<HardwareProfile> {
    let hw = probe_native()?;
    Ok(HardwareProfile {
        cpu_threads: hw.cpu_threads,
        avx: hw.cpu_has_avx != 0,
        avx2: hw.cpu_has_avx2 != 0,
        avx512: hw.cpu_has_avx512 != 0,
        neon: hw.cpu_has_neon != 0,
        cuda_device_count: hw.cuda_device_count,
        ram_total_mb: hw.ram_total_mb,
        ram_free_mb: hw.ram_free_mb,
        intel_gpu_count: hw.intel_gpu_count,
        axelera_device_count: hw.axelera_device_count,
        metal: hw.has_metal != 0,
        vulkan: hw.has_vulkan != 0,
        gpus: if hw.cuda_device_count > 0 { gpus()? } else { Vec::new() },
    })
}

/// Lets the engine pick a plan for this machine and model, keeping `overrides`.
pub fn build_plan(model_path: Option<&Path>, overrides: Option<&ExecutionPlan>) -> Result<ExecutionPlan> {
    let api = api()?;
    let hw = probe_native()?;
    let path = model_path.map(cpath).transpose()?;
    let wanted = overrides.map(ExecutionPlan::to_native);
    let mut out = ffi::Plan::default();
    // SAFETY: every pointer is null or points to a live value of this frame.
    let rc = unsafe {
        (api.desireeia_make_plan)(
            &hw,
            path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            wanted.as_ref().map_or(std::ptr::null(), |p| p as *const _),
            &mut out,
        )
    };
    check(rc, "make_plan", std::ptr::null_mut())?;
    Ok(ExecutionPlan::from_native(&out))
}

/// Cumulative profiling counters of the matmul kernels.
pub fn profile_dump() -> Result<String> {
    let mut buf = vec![0u8; 2048];
    // SAFETY: the buffer has the size passed.
    unsafe { (api()?.desireeia_profile_dump)(buf.as_mut_ptr().cast(), buf.len()) };
    Ok(text_of(&buf))
}

/// Zeroes the profiling counters.
pub fn profile_reset() -> Result<()> {
    // SAFETY: no arguments.
    unsafe { (api()?.desireeia_profile_reset)() };
    Ok(())
}

static PROCESS_LOGGER: RwLock<Option<Logger>> = RwLock::new(None);

/// Sets or removes the process-wide logger.
pub fn set_logger(logger: Option<Logger>) -> Result<()> {
    let api = api()?;
    let on = logger.is_some();
    *PROCESS_LOGGER.write().unwrap_or_else(|e| e.into_inner()) = logger;
    let cb: ffi::LogCb = if on { Some(process_log) } else { None };
    // SAFETY: the callback is a plain function and takes no user data.
    let rc = unsafe { (api.desireeia_set_logger)(cb, std::ptr::null_mut()) };
    check(rc, "set_logger", std::ptr::null_mut())
}

unsafe extern "C" fn process_log(_level: i32, msg: *const c_char, _user: *mut c_void) {
    let logger = PROCESS_LOGGER.read().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(logger) = logger {
        emit(&logger, msg);
    }
}

/// `user` is a `*const Logger` kept alive by the owner of the context.
pub(crate) unsafe extern "C" fn context_log(_level: i32, msg: *const c_char, user: *mut c_void) {
    if let Some(logger) = user.cast::<Logger>().as_ref() {
        emit(logger, msg);
    }
}

unsafe fn emit(logger: &Logger, msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    let text = CStr::from_ptr(msg).to_string_lossy();
    // A panic must not unwind into the engine.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| logger(&text)));
}
