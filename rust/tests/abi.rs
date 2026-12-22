// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The bindings stay in step with `abi.h` (skipped outside the repository).

use desireeia::ffi;

fn header() -> Option<String> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../src/DesireeIA.LocaleEngine/include/desireeia/abi.h");
    std::fs::read_to_string(path).ok()
}

/// `(name, parameter count)` of every exported function.
fn declarations(text: &str) -> Vec<(String, usize)> {
    text.split("\nDESIREEIA_API ")
        .skip(1)
        .map(|d| {
            let d = &d[..d.find(");").expect("declaration end")];
            let open = d.find('(').expect("parameter list");
            let name = d[..open].rsplit([' ', '*']).next().unwrap().to_string();
            let params = d[open + 1..].trim();
            let count = if params == "void" { 0 } else { params.split(',').count() };
            (name, count)
        })
        .collect()
}

#[test]
fn every_function_of_the_header_is_bound() {
    let Some(text) = header() else { return };
    let mut declared: Vec<String> = declarations(&text).into_iter().map(|d| d.0).collect();
    let mut bound: Vec<String> = ffi::SYMBOLS.iter().map(|s| s.to_string()).collect();
    declared.sort();
    bound.sort();
    assert_eq!(declared, bound);
}

#[test]
fn parameter_counts_match_the_header() {
    let Some(text) = header() else { return };
    let source = include_str!("../src/ffi.rs");
    for (name, count) in declarations(&text) {
        let start = source.find(&format!("fn {name}(")).expect("bound") + name.len() + 4;
        let params = &source[start..start + source[start..].find(')').unwrap()];
        let bound = params.split(',').filter(|p| !p.trim().is_empty()).count();
        assert_eq!(bound, count, "{name}");
    }
}

#[test]
fn abi_version_matches_the_header() {
    let Some(text) = header() else { return };
    assert!(text.contains(&format!("#define DESIREEIA_ABI_VERSION {}", ffi::ABI_VERSION)));
}

#[test]
fn struct_layouts() {
    use std::mem::size_of;
    assert_eq!(size_of::<ffi::HwInfo>(), 64);
    assert_eq!(size_of::<ffi::Plan>(), 72);
    assert_eq!(size_of::<ffi::Sampling>(), 32);
    assert_eq!(size_of::<ffi::SamplingExt>(), 20);
    assert_eq!(size_of::<ffi::GpuInfo>(), 288);
    assert_eq!(size_of::<ffi::VisionConfig>(), 28);
}
