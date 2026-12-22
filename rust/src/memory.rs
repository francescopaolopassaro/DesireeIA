// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Context memory: the engine's on-disk store with hybrid search. Storage,
//! indexing and expiry all run natively; this module only passes strings.

use std::ffi::{c_char, CStr};
use std::path::Path;
use std::ptr::{null, null_mut};

use serde_json::Value;

use crate::error::{check, cpath, cstr, Result};
use crate::ffi::{self, Api};
use crate::library::api;
use crate::model::LocalModel;

/// A store of tool payloads, organised in sessions.
pub struct ContextMemory {
    mem: *mut ffi::Memory,
    api: &'static Api,
    embedder: Option<LocalModel>,
}

// SAFETY: no thread affinity; `&mut self` serialises use.
unsafe impl Send for ContextMemory {}

impl ContextMemory {
    /// Opens a store under `root_dir`; sessions idle longer than `ttl_seconds` are deleted.
    pub fn open(root_dir: impl AsRef<Path>, ttl_seconds: f64) -> Result<Self> {
        let api = api()?;
        let c = cpath(root_dir.as_ref())?;
        let mut mem = null_mut();
        // SAFETY: NUL-terminated path, writable handle.
        let rc = unsafe { (api.desireeia_memory_open)(c.as_ptr(), ttl_seconds, &mut mem) };
        check(rc, "memory_open", null_mut())?;
        Ok(Self { mem, api, embedder: None })
    }

    /// Gives the store an encoder for vector search (`None` = BM25 only) and returns the previous one.
    pub fn set_embedder(&mut self, model: Option<LocalModel>) -> Result<Option<LocalModel>> {
        let ctx = model.as_ref().map_or(null_mut(), LocalModel::raw);
        // SAFETY: the store owns the model for as long as it uses its context.
        let rc = unsafe { (self.api.desireeia_memory_set_embedder)(self.mem, ctx) };
        check(rc, "memory_set_embedder", null_mut())?;
        Ok(std::mem::replace(&mut self.embedder, model))
    }

    fn json(&self, call: &'static str, f: impl FnOnce(*mut *mut c_char) -> i32) -> Result<Value> {
        let mut out: *mut c_char = null_mut();
        check(f(&mut out), call, null_mut())?;
        // SAFETY: on success the engine returns a NUL-terminated string that we release.
        let text = unsafe {
            let text = CStr::from_ptr(out).to_string_lossy().into_owned();
            (self.api.desireeia_memory_free_string)(out);
            text
        };
        Ok(serde_json::from_str(&text)?)
    }

    pub fn put_file(&mut self, session: &str, name: &str, path: impl AsRef<Path>) -> Result<Value> {
        let (s, n, p) = (cstr(session)?, cstr(name)?, cpath(path.as_ref())?);
        // SAFETY: live handle, NUL-terminated strings (also below).
        self.json("memory_put_file", |out| unsafe {
            (self.api.desireeia_memory_put_file)(self.mem, s.as_ptr(), n.as_ptr(), p.as_ptr(), out)
        })
    }

    pub fn put_text(&mut self, session: &str, name: &str, text: &str) -> Result<Value> {
        let (s, n, t) = (cstr(session)?, cstr(name)?, cstr(text)?);
        self.json("memory_put_text", |out| unsafe {
            (self.api.desireeia_memory_put_text)(self.mem, s.as_ptr(), n.as_ptr(), t.as_ptr(), text.len(), out)
        })
    }

    pub fn append(&mut self, session: &str, name: &str, text: &str) -> Result<Value> {
        let (s, n, t) = (cstr(session)?, cstr(name)?, cstr(text)?);
        self.json("memory_append", |out| unsafe {
            (self.api.desireeia_memory_append)(self.mem, s.as_ptr(), n.as_ptr(), t.as_ptr(), text.len(), out)
        })
    }

    /// Lines from `offset` (1-based), at most `limit`.
    pub fn read(&mut self, session: &str, handle: &str, offset: u32, limit: u32) -> Result<Value> {
        let (s, h) = (cstr(session)?, cstr(handle)?);
        self.json("memory_read", |out| unsafe {
            (self.api.desireeia_memory_read)(self.mem, s.as_ptr(), h.as_ptr(), offset, limit, out)
        })
    }

    /// Searches one item, or the whole session when `handle` is `None`.
    pub fn search(&mut self, session: &str, query: &str, handle: Option<&str>, k: u32) -> Result<Value> {
        let (s, q) = (cstr(session)?, cstr(query)?);
        let h = handle.map(cstr).transpose()?;
        let h = h.as_ref().map_or(null(), |h| h.as_ptr());
        self.json("memory_search", |out| unsafe {
            (self.api.desireeia_memory_search)(self.mem, s.as_ptr(), q.as_ptr(), h, k, out)
        })
    }

    pub fn list(&mut self, session: &str) -> Result<Value> {
        let s = cstr(session)?;
        self.json("memory_list", |out| unsafe { (self.api.desireeia_memory_list)(self.mem, s.as_ptr(), out) })
    }

    /// Replaces lines `first..=last` (1-based); `first = last + 1` inserts.
    pub fn replace_lines(&mut self, session: &str, handle: &str, first: u32, last: u32, text: &str) -> Result<Value> {
        let (s, h, t) = (cstr(session)?, cstr(handle)?, cstr(text)?);
        self.json("memory_replace_lines", |out| unsafe {
            (self.api.desireeia_memory_replace_lines)(
                self.mem,
                s.as_ptr(),
                h.as_ptr(),
                first,
                last,
                t.as_ptr(),
                text.len(),
                out,
            )
        })
    }

    pub fn export(&mut self, session: &str, handle: &str, path: impl AsRef<Path>) -> Result<Value> {
        let (s, h, p) = (cstr(session)?, cstr(handle)?, cpath(path.as_ref())?);
        self.json("memory_export", |out| unsafe {
            (self.api.desireeia_memory_export)(self.mem, s.as_ptr(), h.as_ptr(), p.as_ptr(), out)
        })
    }

    pub fn touch(&mut self, session: &str) -> Result<()> {
        let s = cstr(session)?;
        // SAFETY: live handle.
        let rc = unsafe { (self.api.desireeia_memory_touch)(self.mem, s.as_ptr()) };
        check(rc, "memory_touch", null_mut())
    }

    pub fn drop_session(&mut self, session: &str) -> Result<()> {
        let s = cstr(session)?;
        // SAFETY: live handle.
        let rc = unsafe { (self.api.desireeia_memory_drop_session)(self.mem, s.as_ptr()) };
        check(rc, "memory_drop_session", null_mut())
    }

    /// Deletes expired sessions now, returning how many.
    pub fn sweep(&mut self) -> Result<i32> {
        let mut removed = 0;
        // SAFETY: writable count.
        let rc = unsafe { (self.api.desireeia_memory_sweep)(self.mem, &mut removed) };
        check(rc, "memory_sweep", null_mut())?;
        Ok(removed)
    }
}

impl Drop for ContextMemory {
    fn drop(&mut self) {
        // SAFETY: closed once, before the embedder field is dropped.
        unsafe { (self.api.desireeia_memory_close)(self.mem) };
    }
}
