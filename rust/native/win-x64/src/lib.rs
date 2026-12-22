// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Native DesireeIA engine for Windows x64, CPU and CUDA.

/// `(file name, content)` of the engine and the libraries it needs; the engine comes first.
pub const FILES: &[(&str, &[u8])] = &[
    ("DesireeIALocaleEngine.dll", include_bytes!("../lib/DesireeIALocaleEngine.dll")),
    ("cudart64_13.dll", include_bytes!("../lib/cudart64_13.dll")),
];
