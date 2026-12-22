// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Rust wrapper for the DesireeIA local inference engine.
//!
//! The crate does not link against the engine: the native library is loaded at
//! run time, the first time it is needed (see [`load_library`]). With the
//! default `bundled` feature the program carries it, on Windows x64 and Linux.
//!
//! ```no_run
//! use desireeia::{GenerateOptions, LocalModel};
//!
//! # fn main() -> desireeia::Result<()> {
//! let (mut model, config) = LocalModel::load_auto("model.gguf", None)?;
//! let options = GenerateOptions { max_tokens: config.max_tokens, ..Default::default() };
//! model.chat_stream(&[("user", "Hello!")], &options, |piece| {
//!     print!("{piece}");
//!     true
//! })?;
//! # Ok(())
//! # }
//! ```
//!
//! [`ffi`] exposes the whole C interface (`abi.h`) for anything the safe API
//! does not cover.

mod autoconfig;
mod bundled;
mod engine;
mod error;
pub mod ffi;
mod generation;
mod library;
mod memory;
mod model;
mod types;
mod vision;

pub use autoconfig::*;
pub use engine::*;
pub use error::{Error, ErrorCode, Result};
pub use generation::*;
pub use library::load_library;
pub use memory::ContextMemory;
pub use model::*;
pub use types::*;
pub use vision::{Image, VisionConfig, VisionEncoder};
