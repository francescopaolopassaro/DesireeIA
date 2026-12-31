// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The parts of the machine that can compute, used by the engine or not, and the real speed of its disk.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Device {
    /// `cpu`, `gpu` or `npu`.
    pub kind: &'static str,
    pub vendor: &'static str,
    pub name: String,
}

pub fn vendor(name: &str) -> &'static str {
    let n = name.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
    if has(&["nvidia", "geforce", "quadro", "tesla", "0x10de"]) {
        "NVIDIA"
    } else if has(&["amd", "radeon", "ryzen", "epyc", "threadripper", "0x1002", "0x1022"]) {
        "AMD"
    } else if has(&["intel", "0x8086"]) {
        "Intel"
    } else if has(&["apple"]) {
        "Apple"
    } else if has(&["qualcomm", "adreno", "snapdragon", "hexagon"]) {
        "Qualcomm"
    } else if has(&["axelera", "0x1f9d"]) {
        "Axelera"
    } else {
        ""
    }
}

/// The names under one class of the Windows registry: `    DriverDesc    REG_SZ    NVIDIA GeForce ...`.
#[cfg_attr(not(windows), allow(dead_code))]
fn registry_names(text: &str) -> Vec<String> {
    let mut out: Vec<String> = text.lines().filter_map(|l| Some(l.trim().strip_prefix("DriverDesc")?.split_once("REG_SZ")?.1.trim().to_string())).collect();
    out.retain(|n| !n.is_empty() && !n.contains("Basic Display") && !n.contains("Remote Display"));
    out.sort();
    out.dedup();
    out
}

#[cfg(windows)]
fn pci() -> Vec<Device> {
    let names = |class: &str| {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let key = format!(r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{class}");
        let out = std::process::Command::new("reg.exe").args(["query", &key, "/s", "/v", "DriverDesc"]).creation_flags(CREATE_NO_WINDOW).output();
        registry_names(&out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default())
    };
    let device = |kind| move |name: String| Device { kind, vendor: vendor(&name), name };
    let mut out: Vec<Device> = names("{4d36e968-e325-11ce-bfc1-08002be10318}").into_iter().map(device("gpu")).collect();
    out.extend(names("{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}").into_iter().map(device("npu")));
    out
}

#[cfg(target_os = "linux")]
fn pci() -> Vec<Device> {
    let mut out = Vec::new();
    for d in std::fs::read_dir("/sys/bus/pci/devices").into_iter().flatten().flatten() {
        let read = |f: &str| std::fs::read_to_string(d.path().join(f)).unwrap_or_default().trim().to_string();
        let kind = match read("class").get(..6) {
            Some("0x0300" | "0x0302" | "0x0380") => "gpu",
            Some("0x1200") => "npu",
            // The AI engine of Ryzen processors calls itself a generic signal processor.
            Some("0x1180") if d.path().join("accel").is_dir() => "npu",
            _ => continue,
        };
        let vendor = vendor(&read("vendor"));
        out.push(Device { kind, vendor, name: format!("{vendor} {}", read("device")).trim().to_string() });
    }
    out
}

#[cfg(not(any(windows, target_os = "linux")))]
fn pci() -> Vec<Device> {
    Vec::new()
}

/// Every device with whether the engine computes on it: `technology` is what it uses there.
pub fn report(cpu: &str, isa: &str, hw: &desireeia::HardwareProfile) -> Value {
    static FOUND: OnceLock<Vec<Device>> = OnceLock::new();
    let engine: Vec<String> = hw.gpus.iter().map(|g| g.name.clone()).collect();
    let technology = |v: &str| if v == "AMD" { "ROCm" } else { "CUDA" };
    let mut out = vec![json!({ "kind": "cpu", "vendor": vendor(cpu), "name": cpu, "used": true, "technology": isa })];
    out.extend(hw.gpus.iter().map(|g| {
        json!({ "kind": "gpu", "vendor": vendor(&g.name), "name": g.name, "used": true, "technology": technology(vendor(&g.name)), "memory_mb": g.total_bytes >> 20 })
    }));
    let known = |d: &Device| d.kind == "gpu" && engine.iter().any(|e| e.contains(&d.name) || d.name.contains(e.as_str()) || (cfg!(target_os = "linux") && vendor(e) == d.vendor));
    let others = FOUND.get_or_init(pci).iter().filter(|d| !known(d));
    out.extend(others.map(|d| json!({ "kind": d.kind, "vendor": d.vendor, "name": d.name, "used": false, "technology": null })));
    if hw.metal {
        out.push(json!({ "kind": "gpu", "vendor": "Apple", "name": "Apple GPU", "used": true, "technology": "Metal" }));
    }
    if hw.axelera_device_count > 0 {
        out.push(json!({ "kind": "npu", "vendor": "Axelera", "name": "Axelera", "used": true, "technology": "Axelera" }));
    }
    json!(out)
}

const PAGE: usize = 4096;

/// Opens a file so that reads come from the disk and not from the memory of the system.
fn open_direct(path: &Path) -> io::Result<File> {
    let mut o = OpenOptions::new();
    o.read(true);
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::custom_flags(&mut o, 0x2000_0000); // FILE_FLAG_NO_BUFFERING
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut o, 0o40000); // O_DIRECT
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    std::os::unix::fs::OpenOptionsExt::custom_flags(&mut o, 0o200000); // O_DIRECT
    o.open(path)
}

/// How fast the disk gives the weights: in order, as when loading, and in small scattered pieces,
/// as when experts stay on the disk.
pub fn disk_speed(path: &Path) -> io::Result<Value> {
    let mut f = open_direct(path)?;
    let size = f.metadata()?.len();
    let mut run = |block: usize, scattered: bool| -> io::Result<f64> {
        let mut raw = vec![0u8; block + PAGE];
        let start = raw.as_ptr().align_offset(PAGE);
        let blocks = (size / block as u64).max(1);
        let (clock, mut read, mut i) = (Instant::now(), 0u64, 0u64);
        while i < blocks && clock.elapsed() < Duration::from_millis(1500) {
            // A fixed step that visits every block once, far from the one before.
            let at = if scattered { (i * 7919) % blocks } else { i };
            f.seek(SeekFrom::Start(at * block as u64))?;
            read += f.read(&mut raw[start..start + block])? as u64;
            i += 1;
        }
        Ok((read as f64 / 1e6 / clock.elapsed().as_secs_f64()).round())
    };
    Ok(json!({ "sequential_mb_per_second": run(8 << 20, false)?, "scattered_mb_per_second": run(256 << 10, true)?, "scattered_block_kb": 256 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        let text = "HKEY\\0000\r\n    DriverDesc    REG_SZ    AMD Radeon 860M Graphics\r\n\r\n    DriverDesc    REG_SZ    Microsoft Basic Display Adapter\r\n";
        assert_eq!(registry_names(text), ["AMD Radeon 860M Graphics"]);
        for (n, v) in [("NVIDIA RTX A1000", "NVIDIA"), ("AMD Ryzen AI 7 PRO 350", "AMD"), ("13th Gen Intel(R) Core(TM)", "Intel"), ("x", "")] {
            assert_eq!(vendor(n), v);
        }
    }

    #[test]
    fn disk() {
        let p = std::env::temp_dir().join(format!("desireeia-disk-{}", std::process::id()));
        std::fs::write(&p, vec![1u8; 20 << 20]).unwrap();
        // Memory file systems refuse direct reads.
        if let Ok(v) = disk_speed(&p) {
            assert!(v["sequential_mb_per_second"].as_f64().unwrap() > 0.0, "{v}");
        }
        std::fs::remove_file(p).unwrap();
    }
}
