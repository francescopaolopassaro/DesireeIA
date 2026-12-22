// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Errors.

use std::ffi::CString;
use std::fmt;
use std::path::Path;

use crate::ffi;
use crate::library::loaded;

/// Result of every fallible call of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// The engine's `desireeia_error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorCode {
    InvalidArg,
    NotSupported,
    Io,
    Parse,
    NoMem,
    Undefined,
    Cancelled,
}

impl ErrorCode {
    fn from_raw(v: i32) -> Self {
        match v {
            -1 => Self::InvalidArg,
            -2 => Self::NotSupported,
            -3 => Self::Io,
            -4 => Self::Parse,
            -5 => Self::NoMem,
            -7 => Self::Cancelled,
            _ => Self::Undefined,
        }
    }
}

/// What can go wrong.
#[derive(Debug)]
pub enum Error {
    /// The native engine could not be found or loaded, or is too old.
    Library(String),
    /// The engine refused a call. `detail` is its last error text, often empty.
    Native {
        call: &'static str,
        code: ErrorCode,
        detail: String,
    },
    /// An argument the crate rejects before calling the engine.
    InvalidArgument(String),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl Error {
    /// The engine's code, when the engine is the one that refused.
    pub fn code(&self) -> Option<ErrorCode> {
        match self {
            Self::Native { code, .. } => Some(*code),
            _ => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Library(m) | Self::InvalidArgument(m) => f.write_str(m),
            Self::Native { call, code, detail } if detail.is_empty() => write!(f, "{call} failed: {code:?}"),
            Self::Native { call, code, detail } => write!(f, "{call} failed: {code:?} - {detail}"),
            Self::Io(e) => e.fmt(f),
            Self::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

/// Text of the last native error: the context's, else the calling thread's.
pub(crate) fn last_error_text(ctx: *mut ffi::Ctx) -> String {
    let api = loaded();
    // SAFETY: `ctx` is null or a live context; the buffer has the size passed.
    unsafe {
        let n = (api.desireeia_last_error)(ctx, std::ptr::null_mut(), 0);
        if n == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; n + 1];
        (api.desireeia_last_error)(ctx, buf.as_mut_ptr().cast(), buf.len());
        text_of(&buf)
    }
}

pub(crate) fn check(rc: i32, call: &'static str, ctx: *mut ffi::Ctx) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    Err(Error::Native { call, code: ErrorCode::from_raw(rc), detail: last_error_text(ctx) })
}

/// Text of a NUL-terminated buffer.
pub(crate) fn text_of(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

pub(crate) fn cstr(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::InvalidArgument("text passed to the engine contains a NUL byte".into()))
}

/// Paths cross the interface as UTF-8.
pub(crate) fn cpath(p: &Path) -> Result<CString> {
    let s = p.to_str().ok_or_else(|| Error::InvalidArgument(format!("path is not valid UTF-8: {}", p.display())))?;
    cstr(s)
}
