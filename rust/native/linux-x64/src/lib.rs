// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Native DesireeIA engine for Linux x64 (glibc 2.35 or newer), CPU and CUDA.

/// `(file name, content)` of the engine and the libraries it needs; the engine comes first.
pub const FILES: &[(&str, &[u8])] = &[
    ("DesireeIALocaleEngine.so", include_bytes!("../lib/DesireeIALocaleEngine.so")),
];
