// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Images and the standalone CLIP encoder.

use std::path::Path;
use std::ptr::null_mut;

use crate::error::{check, cpath, Error, ErrorCode, Result};
use crate::ffi::{self, Api};
use crate::library::api;

pub use crate::ffi::VisionConfig;

/// An image decoded by the engine (PNG, JPEG, BMP).
pub struct Image {
    raw: ffi::Image,
    api: &'static Api,
}

// SAFETY: the pixel buffer is owned by this value only.
unsafe impl Send for Image {}

impl Image {
    /// Loads an image with `channels` 1, 3 or 4.
    pub fn load(path: impl AsRef<Path>, channels: i32) -> Result<Self> {
        let api = api()?;
        let c = cpath(path.as_ref())?;
        let mut raw = ffi::Image { width: 0, height: 0, channels: 0, data: null_mut() };
        // SAFETY: NUL-terminated path, writable struct.
        let rc = unsafe { (api.desireeia_load_image)(c.as_ptr(), channels, &mut raw) };
        check(rc, "load_image", null_mut())?;
        Ok(Self { raw, api })
    }

    pub fn width(&self) -> u32 {
        self.raw.width
    }

    pub fn height(&self) -> u32 {
        self.raw.height
    }

    pub fn channels(&self) -> u32 {
        self.raw.channels
    }

    /// Interleaved pixels, `width * height * channels` bytes.
    pub fn pixels(&self) -> &[u8] {
        let n = self.raw.width as usize * self.raw.height as usize * self.raw.channels as usize;
        if self.raw.data.is_null() {
            return &[];
        }
        // SAFETY: the engine allocated `n` bytes, freed only on drop.
        unsafe { std::slice::from_raw_parts(self.raw.data, n) }
    }

    pub(crate) fn raw(&self) -> *const ffi::Image {
        &self.raw
    }

    /// Resizes to a square and normalises to `[0, 1]` floats.
    pub fn preprocess(&self, target_size: i32) -> Result<Vec<f32>> {
        let mut len = 0;
        // SAFETY: live image; a null buffer only asks for the size.
        let rc = unsafe { (self.api.desireeia_vision_preprocess)(self.raw(), target_size, null_mut(), 0, &mut len) };
        check(rc, "vision_preprocess", null_mut())?;
        let mut out = vec![0f32; len];
        // SAFETY: the buffer has the capacity passed.
        let rc = unsafe {
            (self.api.desireeia_vision_preprocess)(self.raw(), target_size, out.as_mut_ptr(), out.len(), &mut len)
        };
        check(rc, "vision_preprocess", null_mut())?;
        Ok(out)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: freed once.
        unsafe { (self.api.desireeia_free_image)(&mut self.raw) };
    }
}

/// A CLIP vision encoder loaded on its own.
pub struct VisionEncoder {
    ctx: *mut ffi::VisionCtx,
    api: &'static Api,
}

// SAFETY: no thread affinity; `&mut self` serialises use.
unsafe impl Send for VisionEncoder {}

impl VisionEncoder {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let api = api()?;
        let c = cpath(path.as_ref())?;
        // SAFETY: NUL-terminated path, no logger.
        let ctx = unsafe { (api.desireeia_vision_create)(c.as_ptr(), None, null_mut()) };
        if ctx.is_null() {
            return Err(Error::Native {
                call: "vision_create",
                code: ErrorCode::Undefined,
                detail: crate::engine::last_error()?,
            });
        }
        Ok(Self { ctx, api })
    }

    pub fn config(&self) -> Result<VisionConfig> {
        let mut config = VisionConfig::default();
        // SAFETY: live context, writable struct.
        let rc = unsafe { (self.api.desireeia_vision_get_config)(self.ctx, &mut config) };
        check(rc, "vision_get_config", null_mut())?;
        Ok(config)
    }

    /// Encodes an image, returning the vectors back to back and the width of each.
    pub fn encode(&mut self, image: &Image) -> Result<(Vec<f32>, u32)> {
        let (mut len, mut dim) = (0, 0);
        // SAFETY: live handles; a null buffer only asks for the size.
        let rc =
            unsafe { (self.api.desireeia_vision_encode)(self.ctx, image.raw(), null_mut(), 0, &mut len, &mut dim) };
        check(rc, "vision_encode", null_mut())?;
        let mut out = vec![0f32; len];
        // SAFETY: the buffer has the capacity passed.
        let rc = unsafe {
            (self.api.desireeia_vision_encode)(self.ctx, image.raw(), out.as_mut_ptr(), out.len(), &mut len, &mut dim)
        };
        check(rc, "vision_encode", null_mut())?;
        Ok((out, dim))
    }
}

impl Drop for VisionEncoder {
    fn drop(&mut self) {
        // SAFETY: destroyed once.
        unsafe { (self.api.desireeia_vision_destroy)(self.ctx) };
    }
}
