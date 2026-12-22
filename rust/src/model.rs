// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! A loaded model.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::autoconfig::{auto_configure, AutoConfiguration, ModelTraits};
use crate::engine::{context_log, gpus, Logger};
use crate::error::{check, cpath, cstr, text_of, Error, ErrorCode, Result};
use crate::ffi::{self, Api};
use crate::generation::{GenerateOptions, StopSequenceScanner, Utf8Stream};
use crate::library::{api, loaded};
use crate::types::*;
use crate::vision::Image;

/// Video memory kept free after the KV cache, for the compute buffers of a prefill.
const COMPUTE_MARGIN_MB: u64 = 384;

type Progress = Box<dyn FnMut(u64, u64) + Send>;

/// The pointer shared with cancel handles; null once the model is dropped.
struct Shared(Mutex<*mut ffi::Ctx>);
// SAFETY: the only cross-thread use is desireeia_cancel, which the engine allows from any thread.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Stops a prefill running on another thread.
#[derive(Clone)]
pub struct CancelHandle(Arc<Shared>);

impl CancelHandle {
    /// The running `predict` returns [`ErrorCode::Cancelled`] at the next layer. No effect once the model is dropped.
    pub fn cancel(&self) {
        let ctx = self.0 .0.lock().unwrap_or_else(|e| e.into_inner());
        if !ctx.is_null() {
            // SAFETY: the lock keeps the context alive during the call.
            unsafe { (loaded().desireeia_cancel)(*ctx) };
        }
    }
}

/// Scores of a text the model did not write.
#[derive(Clone, Debug, Default)]
pub struct Scores {
    pub tokens: Vec<i32>,
    pub logprobs: Vec<f32>,
    /// Entropy (nats) of the distribution at each position.
    pub entropies: Vec<f32>,
}

/// Figures of the last token drawn.
#[derive(Clone, Copy, Debug)]
pub struct TokenStats {
    pub logprob: f32,
    pub entropy: f32,
    pub max_prob: f32,
}

/// State of the prefix store.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefixCacheInfo {
    pub bytes: u64,
    pub entries: i32,
    pub hits: u64,
    pub restored_tokens: u64,
}

/// What the attention probe recorded.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub layers: i32,
    pub heads: i32,
    pub positions: i32,
    pub total_positions: i32,
}

/// Counters of speculative decoding.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpeculationInfo {
    pub rounds: u64,
    pub proposed: u64,
    pub accepted: u64,
}

/// Where the memory of a model goes, in megabytes (estimated).
#[derive(Clone, Debug, Default)]
pub struct MemoryBreakdown {
    pub device: String,
    pub video_total_mb: u64,
    pub video_free_mb: u64,
    pub video_used_mb: u64,
    pub weights_mb: u64,
    pub kv_reserved_mb: u64,
    pub reserved_positions: u64,
    pub kv_bytes_per_token: u64,
}

/// A loaded model. Every method that changes native state takes `&mut self`,
/// because a context must not be used by two threads at once.
pub struct LocalModel {
    shared: Arc<Shared>,
    ctx: *mut ffi::Ctx,
    api: &'static Api,
    path: PathBuf,
    plan: ExecutionPlan,
    reserved_positions: u64,
    _logger: Option<Box<Logger>>,
    progress: Option<Box<Progress>>,
}

// SAFETY: a context has no thread affinity, and `&mut self` serialises its use.
unsafe impl Send for LocalModel {}

impl LocalModel {
    /// Loads a model file (or the folder of a decision model) with `plan`.
    pub fn load(path: impl AsRef<Path>, plan: &ExecutionPlan) -> Result<Self> {
        Self::open(path.as_ref(), plan, None)
    }

    /// Like [`load`](Self::load), receiving the engine's log lines of the load and of the model.
    pub fn load_with_logger(
        path: impl AsRef<Path>,
        plan: &ExecutionPlan,
        logger: impl Fn(&str) + Send + Sync + 'static,
    ) -> Result<Self> {
        Self::open(path.as_ref(), plan, Some(Box::new(Arc::new(logger))))
    }

    /// Loads with the configuration picked for this machine and applies its sampling.
    pub fn load_auto(path: impl AsRef<Path>, overrides: Option<&ExecutionPlan>) -> Result<(Self, AutoConfiguration)> {
        let path = path.as_ref();
        let config = auto_configure(path, overrides)?;
        let mut model = Self::load(path, &config.plan)?;
        model.set_sampling(&config.sampling)?;
        Ok((model, config))
    }

    fn open(path: &Path, plan: &ExecutionPlan, logger: Option<Box<Logger>>) -> Result<Self> {
        let api = api()?;
        let c = cpath(path)?;
        let native = plan.to_native();
        let (cb, user): (ffi::LogCb, *mut c_void) = match &logger {
            Some(l) => (Some(context_log), (&**l as *const Logger).cast_mut().cast()),
            None => (None, null_mut()),
        };
        let mut ctx = null_mut();
        // SAFETY: the logger box lives as long as the model that owns the context.
        let rc = unsafe { (api.desireeia_create)(c.as_ptr(), &native, cb, user, &mut ctx) };
        check(rc, "create", null_mut())?;
        Ok(Self {
            shared: Arc::new(Shared(Mutex::new(ctx))),
            ctx,
            api,
            path: path.to_path_buf(),
            plan: plan.clone(),
            reserved_positions: 0,
            _logger: logger,
            progress: None,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub(crate) fn raw(&self) -> *mut ffi::Ctx {
        self.ctx
    }

    fn check(&self, rc: i32, call: &'static str) -> Result<()> {
        check(rc, call, self.ctx)
    }

    // ---- inference ----------------------------------------------------------

    /// Prefills `tokens` and returns the next one.
    pub fn predict(&mut self, tokens: &[i32]) -> Result<i32> {
        let mut out = 0;
        // SAFETY: pointer and length describe `tokens`.
        let rc = unsafe { (self.api.desireeia_predict)(self.ctx, tokens.as_ptr(), tokens.len(), &mut out) };
        self.check(rc, "predict")?;
        Ok(out)
    }

    /// Decodes one more token.
    pub fn next_token(&mut self) -> Result<i32> {
        let mut out = 0;
        // SAFETY: `out` is writable.
        let rc = unsafe { (self.api.desireeia_next_token)(self.ctx, &mut out) };
        self.check(rc, "next_token")?;
        Ok(out)
    }

    pub fn context_size(&self) -> usize {
        // SAFETY: live context.
        unsafe { (self.api.desireeia_context_size)(self.ctx) }
    }

    /// The model's declared context length, 0 when unknown. Informational only.
    pub fn trained_context_length(&self) -> u32 {
        // SAFETY: live context.
        unsafe { (self.api.desireeia_context_length_trained)(self.ctx) }
    }

    /// A handle that stops a prefill from another thread.
    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle(self.shared.clone())
    }

    /// `callback(done_layers, total_layers)` during a multi-token prefill; `None` removes it.
    pub fn set_prefill_progress(&mut self, callback: Option<Progress>) -> Result<()> {
        let boxed = callback.map(Box::new);
        let (cb, user): (ffi::ProgressCb, *mut c_void) = match &boxed {
            Some(b) => (Some(on_progress), (&**b as *const Progress).cast_mut().cast()),
            None => (None, null_mut()),
        };
        // SAFETY: the box is stored in the model and replaced only after the engine has the new pointer.
        let rc = unsafe { (self.api.desireeia_set_progress_callback)(self.ctx, cb, user) };
        self.check(rc, "set_progress_callback")?;
        self.progress = boxed;
        Ok(())
    }

    /// Sends this model's log lines to `logger` instead of the process-wide one.
    pub fn set_logger(&mut self, logger: Option<Logger>) -> Result<()> {
        let boxed = logger.map(Box::new);
        let (cb, user): (ffi::LogCb, *mut c_void) = match &boxed {
            Some(l) => (Some(context_log), (&**l as *const Logger).cast_mut().cast()),
            None => (None, null_mut()),
        };
        // SAFETY: as above.
        let rc = unsafe { (self.api.desireeia_set_ctx_logger)(self.ctx, cb, user) };
        self.check(rc, "set_ctx_logger")?;
        self._logger = boxed;
        Ok(())
    }

    // ---- KV cache -----------------------------------------------------------

    /// Whether a KV cache for `positions` fits the free video memory; the error text says why not.
    pub fn can_reserve(&self, positions: u64) -> std::result::Result<(), String> {
        if self.plan.backend != Backend::Cuda {
            return Ok(());
        }
        // A probe that fails must not stop a load that would have worked.
        let (Ok(found), Ok(traits)) = (gpus(), ModelTraits::read(&self.path)) else { return Ok(()) };
        let quantized = self.plan.kv_compression;
        let Some(free) = found.iter().map(|g| g.free_bytes).max() else { return Ok(()) };
        // A cache already reserved is already out of the free figure: only the difference is new.
        let extra = traits
            .kv_bytes_for(quantized, positions)
            .saturating_sub(traits.kv_bytes_for(quantized, self.reserved_positions));
        if traits.kv_bytes_per_token_for(quantized) == 0 || extra + (COMPUTE_MARGIN_MB << 20) <= free {
            return Ok(());
        }
        Err(format!(
            "a KV cache for {positions} positions needs ~{} MB more video memory, {} MB are free \
             (keeping {COMPUTE_MARGIN_MB} MB for the compute buffers)",
            extra >> 20,
            free >> 20
        ))
    }

    /// Allocates the KV cache for `positions` at once. Refused when it would spill out of video memory.
    pub fn reserve_context(&mut self, positions: u64) -> Result<()> {
        self.can_reserve(positions).map_err(|reason| Error::Native {
            call: "reserve_context",
            code: ErrorCode::NoMem,
            detail: reason,
        })?;
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_reserve_context)(self.ctx, positions as usize) };
        self.check(rc, "reserve_context")?;
        self.reserved_positions = positions;
        Ok(())
    }

    /// Gives back the whole KV cache and drops the session.
    pub fn trim_cache(&mut self) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_trim_cache)(self.ctx) };
        self.check(rc, "trim_cache")?;
        self.reserved_positions = 0;
        Ok(())
    }

    pub fn memory_breakdown(&self) -> MemoryBreakdown {
        let mut out = MemoryBreakdown { reserved_positions: self.reserved_positions, ..Default::default() };
        if let Some(gpu) = gpus().ok().and_then(|g| g.into_iter().max_by_key(|g| g.free_bytes)) {
            out.video_total_mb = gpu.total_bytes >> 20;
            out.video_free_mb = gpu.free_bytes >> 20;
            out.video_used_mb = gpu.total_bytes.saturating_sub(gpu.free_bytes) >> 20;
            out.device = gpu.name;
        }
        if let Ok(traits) = ModelTraits::read(&self.path) {
            let quantized = self.plan.kv_compression;
            out.kv_bytes_per_token = traits.kv_bytes_per_token_for(quantized);
            out.kv_reserved_mb = traits.kv_bytes_for(quantized, self.reserved_positions) >> 20;
            out.weights_mb = traits.file_size_bytes >> 20;
        }
        out
    }

    /// One short prefill and decode that brings kernels and buffers up, then drops the session.
    pub fn warmup(&mut self) -> Result<()> {
        let tokens = self.tokenize("Hello", true)?;
        let result = self.stream(&tokens, &GenerateOptions { max_tokens: 1, ..Default::default() }, |_| true);
        self.reset_session()?;
        result
    }

    // ---- session ------------------------------------------------------------

    /// 0 = always full prefill, 1 = exact reuse (default), 2 = also reuse generated tokens.
    pub fn set_session_reuse(&mut self, mode: i32) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_session_reuse)(self.ctx, mode) };
        self.check(rc, "set_session_reuse")
    }

    pub fn reset_session(&mut self) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_session_reset)(self.ctx) };
        self.check(rc, "session_reset")
    }

    /// Prompt tokens the last `predict` took from the cache.
    pub fn last_reused_tokens(&self) -> usize {
        // SAFETY: live context.
        unsafe { (self.api.desireeia_last_reused_tokens)(self.ctx) }
    }

    /// Saves the first `prefix_tokens` positions of the session (0 = all).
    pub fn save_session(&mut self, path: impl AsRef<Path>, prefix_tokens: usize) -> Result<()> {
        let c = cpath(path.as_ref())?;
        // SAFETY: NUL-terminated path.
        let rc = unsafe { (self.api.desireeia_session_save)(self.ctx, c.as_ptr(), prefix_tokens) };
        self.check(rc, "session_save")
    }

    /// Restores a saved session, returning the positions restored.
    pub fn load_session(&mut self, path: impl AsRef<Path>) -> Result<usize> {
        let c = cpath(path.as_ref())?;
        let mut n = 0;
        // SAFETY: NUL-terminated path, writable count.
        let rc = unsafe { (self.api.desireeia_session_load)(self.ctx, c.as_ptr(), &mut n) };
        self.check(rc, "session_load")?;
        Ok(n)
    }

    /// The session image in memory, empty when there is nothing to save.
    pub fn save_session_bytes(&mut self, prefix_tokens: usize) -> Result<Vec<u8>> {
        let mut size = 0;
        // SAFETY: a null buffer only asks for the size.
        let rc = unsafe { (self.api.desireeia_session_save_mem)(self.ctx, prefix_tokens, null_mut(), 0, &mut size) };
        self.check(rc, "session_save_mem")?;
        let mut buf = vec![0u8; size];
        if size > 0 {
            // SAFETY: the buffer has the capacity passed.
            let rc = unsafe {
                (self.api.desireeia_session_save_mem)(self.ctx, prefix_tokens, buf.as_mut_ptr(), buf.len(), &mut size)
            };
            self.check(rc, "session_save_mem")?;
            buf.truncate(size);
        }
        Ok(buf)
    }

    pub fn load_session_bytes(&mut self, image: &[u8]) -> Result<usize> {
        let mut n = 0;
        // SAFETY: pointer and length describe `image`.
        let rc = unsafe { (self.api.desireeia_session_load_mem)(self.ctx, image.as_ptr(), image.len(), &mut n) };
        self.check(rc, "session_load_mem")?;
        Ok(n)
    }

    // ---- prefix store -------------------------------------------------------

    /// Keeps the K/V of earlier prompts in host memory, up to `budget_bytes` (0 = off).
    pub fn set_prefix_cache(&mut self, budget_bytes: u64, min_tokens: i32) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_prefix_cache)(self.ctx, budget_bytes, min_tokens) };
        self.check(rc, "set_prefix_cache")
    }

    pub fn prefix_cache_info(&mut self) -> Result<PrefixCacheInfo> {
        let mut i = PrefixCacheInfo::default();
        // SAFETY: four writable values.
        let rc = unsafe {
            (self.api.desireeia_get_prefix_cache_info)(
                self.ctx,
                &mut i.bytes,
                &mut i.entries,
                &mut i.hits,
                &mut i.restored_tokens,
            )
        };
        self.check(rc, "get_prefix_cache_info")?;
        Ok(i)
    }

    /// Writes the kept prompts into `dir`, returning how many.
    pub fn save_prefix_cache(&mut self, dir: impl AsRef<Path>) -> Result<i32> {
        let c = cpath(dir.as_ref())?;
        let mut n = 0;
        // SAFETY: NUL-terminated path.
        let rc = unsafe { (self.api.desireeia_save_prefix_cache)(self.ctx, c.as_ptr(), &mut n) };
        self.check(rc, "save_prefix_cache")?;
        Ok(n)
    }

    /// Reads back the prompts of this model saved in `dir`, returning how many.
    pub fn load_prefix_cache(&mut self, dir: impl AsRef<Path>) -> Result<i32> {
        let c = cpath(dir.as_ref())?;
        let mut n = 0;
        // SAFETY: NUL-terminated path.
        let rc = unsafe { (self.api.desireeia_load_prefix_cache)(self.ctx, c.as_ptr(), &mut n) };
        self.check(rc, "load_prefix_cache")?;
        Ok(n)
    }

    // ---- tokenizer ----------------------------------------------------------

    pub fn tokenize(&mut self, text: &str, add_bos: bool) -> Result<Vec<i32>> {
        let c = cstr(text)?;
        let mut count = 0;
        // SAFETY: a null buffer only asks for the count.
        let rc =
            unsafe { (self.api.desireeia_tokenize)(self.ctx, c.as_ptr(), add_bos.into(), null_mut(), 0, &mut count) };
        self.check(rc, "tokenize")?;
        let mut ids = vec![0i32; count];
        if count > 0 {
            // SAFETY: the buffer has the capacity passed.
            let rc = unsafe {
                (self.api.desireeia_tokenize)(
                    self.ctx,
                    c.as_ptr(),
                    add_bos.into(),
                    ids.as_mut_ptr(),
                    ids.len(),
                    &mut count,
                )
            };
            self.check(rc, "tokenize")?;
            ids.truncate(count);
        }
        Ok(ids)
    }

    /// The raw bytes of a token: it may be only part of a UTF-8 character (see [`Utf8Stream`]).
    pub fn token_bytes(&mut self, id: i32) -> Result<Vec<u8>> {
        let mut buf = [0u8; 256];
        // SAFETY: the buffer has the size passed.
        let rc = unsafe { (self.api.desireeia_token_piece)(self.ctx, id, buf.as_mut_ptr().cast(), buf.len()) };
        self.check(rc, "token_piece")?;
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        Ok(buf[..end].to_vec())
    }

    pub fn token_piece(&mut self, id: i32) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.token_bytes(id)?).into_owned())
    }

    pub fn special_token_id(&self, which: SpecialToken) -> Option<i32> {
        let mut out = -1;
        // SAFETY: `out` is writable.
        let rc = unsafe { (self.api.desireeia_special_token_id)(self.ctx, which as i32, &mut out) };
        (rc == 0 && out >= 0).then_some(out)
    }

    /// EOS or a chat turn terminator.
    pub fn is_end_of_generation(&self, id: i32) -> bool {
        let mut out = 0;
        // SAFETY: `out` is writable.
        let rc = unsafe { (self.api.desireeia_is_eog_token)(self.ctx, id, &mut out) };
        rc == 0 && out != 0
    }

    // ---- chat templates and generation --------------------------------------

    /// Renders `(role, content)` pairs with the model's chat format.
    pub fn apply_chat_template(&self, messages: &[(&str, &str)], add_assistant: bool) -> Result<String> {
        let roles = messages.iter().map(|m| cstr(m.0)).collect::<Result<Vec<CString>>>()?;
        let contents = messages.iter().map(|m| cstr(m.1)).collect::<Result<Vec<CString>>>()?;
        let mut r: Vec<*const c_char> = roles.iter().map(|s| s.as_ptr()).collect();
        let mut c: Vec<*const c_char> = contents.iter().map(|s| s.as_ptr()).collect();
        self.sized_text("apply_chat_template", |buf, cap, len| {
            // SAFETY: both arrays have `messages.len()` live strings; the buffer has capacity `cap`.
            unsafe {
                (self.api.desireeia_apply_chat_template)(
                    self.ctx,
                    r.as_mut_ptr(),
                    c.as_mut_ptr(),
                    messages.len(),
                    add_assistant.into(),
                    buf,
                    cap,
                    len,
                )
            }
        })
    }

    /// Renders OpenAI-shaped messages (tool calls, tool results) and tool definitions
    /// through the model's own Jinja template.
    pub fn apply_chat_template_json(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_assistant: bool,
    ) -> Result<String> {
        let messages = cstr(&messages.to_string())?;
        let tools = tools.map(|t| cstr(&t.to_string())).transpose()?;
        let tools_ptr = tools.as_ref().map_or(null(), |t| t.as_ptr());
        self.sized_text("apply_chat_template_json", |buf, cap, len| {
            // SAFETY: NUL-terminated inputs; the buffer has capacity `cap`.
            unsafe {
                (self.api.desireeia_apply_chat_template_json)(
                    self.ctx,
                    messages.as_ptr(),
                    tools_ptr,
                    add_assistant.into(),
                    buf,
                    cap,
                    len,
                )
            }
        })
    }

    /// Query-size convention: ask the length, then fill a buffer one byte larger.
    fn sized_text(
        &self,
        call: &'static str,
        mut f: impl FnMut(*mut c_char, usize, *mut usize) -> i32,
    ) -> Result<String> {
        let mut len = 0;
        self.check(f(null_mut(), 0, &mut len), call)?;
        let mut buf = vec![0u8; len + 1];
        self.check(f(buf.as_mut_ptr().cast(), buf.len(), &mut len), call)?;
        Ok(text_of(&buf))
    }

    /// Generates from `prompt`, handing each piece of text to `on_piece`; return `false` to stop.
    pub fn stream(
        &mut self,
        prompt: &[i32],
        options: &GenerateOptions,
        mut on_piece: impl FnMut(&str) -> bool,
    ) -> Result<()> {
        let mut scanner = StopSequenceScanner::new(&options.stop_sequences);
        let mut utf8 = Utf8Stream::default();
        let mut token = self.predict(prompt)?;
        for i in 0..options.max_tokens {
            if self.is_end_of_generation(token) {
                break;
            }
            let piece = utf8.push(&self.token_bytes(token).unwrap_or_default());
            if !piece.is_empty() {
                let (emit, stopped) = scanner.feed(&piece);
                if !emit.is_empty() && !on_piece(&emit) {
                    return Ok(());
                }
                if stopped {
                    return Ok(());
                }
            }
            if i + 1 < options.max_tokens {
                token = self.next_token()?;
            }
        }
        let (mut rest, stopped) = scanner.feed(&utf8.finish());
        if !stopped {
            rest.push_str(&scanner.flush());
        }
        if !rest.is_empty() {
            on_piece(&rest);
        }
        Ok(())
    }

    /// [`stream`](Self::stream) from a conversation.
    pub fn chat_stream(
        &mut self,
        messages: &[(&str, &str)],
        options: &GenerateOptions,
        on_piece: impl FnMut(&str) -> bool,
    ) -> Result<()> {
        let prompt = self.apply_chat_template(messages, true)?;
        let ids = self.tokenize(&prompt, true)?;
        self.stream(&ids, options, on_piece)
    }

    /// The whole reply to a conversation.
    pub fn chat(&mut self, messages: &[(&str, &str)], options: &GenerateOptions) -> Result<String> {
        let mut out = String::new();
        self.chat_stream(messages, options, |p| {
            out.push_str(p);
            true
        })?;
        Ok(out)
    }

    // ---- sampling and constraints -------------------------------------------

    pub fn set_sampling(&mut self, o: &SamplingOptions) -> Result<()> {
        let native = ffi::Sampling {
            temperature: o.temperature,
            top_k: o.top_k,
            top_p: o.top_p,
            penalty_repeat: o.penalty_repeat,
            penalty_freq: o.penalty_frequency,
            penalty_present: o.penalty_presence,
            penalty_last_n: o.penalty_last_n,
            seed: o.seed,
        };
        // SAFETY: valid struct.
        let rc = unsafe { (self.api.desireeia_set_sampling)(self.ctx, &native) };
        self.check(rc, "set_sampling")
    }

    pub fn sampling(&self) -> Result<SamplingOptions> {
        let mut s = ffi::Sampling::default();
        // SAFETY: writable struct.
        let rc = unsafe { (self.api.desireeia_get_sampling)(self.ctx, &mut s) };
        self.check(rc, "get_sampling")?;
        Ok(SamplingOptions {
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            penalty_repeat: s.penalty_repeat,
            penalty_frequency: s.penalty_freq,
            penalty_presence: s.penalty_present,
            penalty_last_n: s.penalty_last_n,
            seed: s.seed,
        })
    }

    pub fn set_sampling_extras(&mut self, o: &SamplingExtras) -> Result<()> {
        let native = ffi::SamplingExt {
            min_p: o.min_p,
            dry_multiplier: o.dry_multiplier,
            dry_base: o.dry_base,
            dry_allowed_length: o.dry_allowed_length,
            dry_last_n: o.dry_last_n,
        };
        // SAFETY: valid struct.
        let rc = unsafe { (self.api.desireeia_set_sampling_ext)(self.ctx, &native) };
        self.check(rc, "set_sampling_ext")
    }

    pub fn sampling_extras(&self) -> Result<SamplingExtras> {
        let mut s = ffi::SamplingExt::default();
        // SAFETY: writable struct.
        let rc = unsafe { (self.api.desireeia_get_sampling_ext)(self.ctx, &mut s) };
        self.check(rc, "get_sampling_ext")?;
        Ok(SamplingExtras {
            min_p: s.min_p,
            dry_multiplier: s.dry_multiplier,
            dry_base: s.dry_base,
            dry_allowed_length: s.dry_allowed_length,
            dry_last_n: s.dry_last_n,
        })
    }

    /// Once `open_tag` is generated, only a valid call to one of `tool_names` (empty = any name) can follow.
    pub fn set_tool_constraint(&mut self, tool_names: &[&str], open_tag: &str, close_tag: &str) -> Result<()> {
        let names = tool_names.iter().map(|n| cstr(n)).collect::<Result<Vec<_>>>()?;
        let mut ptrs: Vec<*const c_char> = names.iter().map(|s| s.as_ptr()).collect();
        let (open, close) = (cstr(open_tag)?, cstr(close_tag)?);
        // SAFETY: the array holds `ptrs.len()` live strings.
        let rc = unsafe {
            (self.api.desireeia_set_tool_constraint)(
                self.ctx,
                open.as_ptr(),
                close.as_ptr(),
                ptrs.as_mut_ptr(),
                ptrs.len(),
            )
        };
        self.check(rc, "set_tool_constraint")
    }

    pub fn clear_tool_constraint(&mut self) -> Result<()> {
        // SAFETY: null tags turn the constraint off.
        let rc = unsafe { (self.api.desireeia_set_tool_constraint)(self.ctx, null(), null(), null_mut(), 0) };
        self.check(rc, "set_tool_constraint")
    }

    /// Makes the output a document valid against a JSON schema (`"json"` = any JSON value); `None` turns it off.
    pub fn set_json_schema(&mut self, schema: Option<&str>) -> Result<()> {
        let c = schema.filter(|s| !s.is_empty()).map(cstr).transpose()?;
        // SAFETY: null or NUL-terminated.
        let rc = unsafe { (self.api.desireeia_set_json_schema)(self.ctx, c.as_ref().map_or(null(), |s| s.as_ptr())) };
        self.check(rc, "set_json_schema")
    }

    /// Adds a bias to the logit of each token; an empty map clears it, -100 forbids.
    pub fn set_logit_bias(&mut self, bias: &HashMap<i32, f32>) -> Result<()> {
        let (ids, values): (Vec<i32>, Vec<f32>) = bias.iter().map(|(&k, &v)| (k, v)).unzip();
        // SAFETY: both arrays have `ids.len()` entries; with 0 they are not read.
        let rc = unsafe { (self.api.desireeia_set_logit_bias)(self.ctx, ids.as_ptr(), values.as_ptr(), ids.len()) };
        self.check(rc, "set_logit_bias")
    }

    /// Caps the thinking of a reasoning model; 0 turns it off.
    pub fn set_reasoning_budget(&mut self, max_tokens: i32, open_tag: &str, close_tag: &str) -> Result<()> {
        let (open, close) = (cstr(open_tag)?, cstr(close_tag)?);
        // SAFETY: NUL-terminated tags.
        let rc =
            unsafe { (self.api.desireeia_set_reasoning_budget)(self.ctx, max_tokens, open.as_ptr(), close.as_ptr()) };
        self.check(rc, "set_reasoning_budget")
    }

    /// Speculative decoding from the text itself: longest guess 1..=32, 0 = off.
    pub fn set_speculation(&mut self, max_draft: i32) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_speculation)(self.ctx, max_draft) };
        self.check(rc, "set_speculation")
    }

    pub fn speculation_info(&mut self) -> Result<SpeculationInfo> {
        let mut i = SpeculationInfo::default();
        // SAFETY: three writable values.
        let rc = unsafe {
            (self.api.desireeia_get_speculation_info)(self.ctx, &mut i.rounds, &mut i.proposed, &mut i.accepted)
        };
        self.check(rc, "get_speculation_info")?;
        Ok(i)
    }

    // ---- introspection ------------------------------------------------------

    /// Log-probability and entropy of `tokens[from_index..]`; `from_index >= 1`.
    pub fn score_tokens(&mut self, tokens: &[i32], from_index: usize) -> Result<Scores> {
        if from_index < 1 || from_index >= tokens.len() {
            return Err(Error::InvalidArgument("from_index must be in [1, tokens.len())".into()));
        }
        let n = tokens.len() - from_index;
        let mut out = Scores { tokens: tokens[from_index..].to_vec(), logprobs: vec![0.0; n], entropies: vec![0.0; n] };
        // SAFETY: the two outputs have `n` entries.
        let rc = unsafe {
            (self.api.desireeia_score_tokens)(
                self.ctx,
                tokens.as_ptr(),
                tokens.len(),
                from_index,
                out.logprobs.as_mut_ptr(),
                out.entropies.as_mut_ptr(),
            )
        };
        self.check(rc, "score_tokens")?;
        Ok(out)
    }

    /// Scores `text` as a continuation of `prefix` (which may be empty).
    pub fn score_text(&mut self, text: &str, prefix: &str) -> Result<Scores> {
        let mut tokens = self.tokenize(prefix, true)?;
        let body = self.tokenize(text, false)?;
        if body.is_empty() {
            return Ok(Scores::default());
        }
        let head = tokens.len();
        tokens.extend_from_slice(&body);
        if head > 0 {
            return self.score_tokens(&tokens, head);
        }
        // No start token: the first one of the text has nothing before it and scores 0.
        let mut rest = if body.len() > 1 { self.score_tokens(&body, 1)? } else { Scores::default() };
        rest.tokens.insert(0, body[0]);
        rest.logprobs.insert(0, 0.0);
        rest.entropies.insert(0, 0.0);
        Ok(rest)
    }

    pub fn set_confidence_tracking(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_confidence_tracking)(self.ctx, enabled.into()) };
        self.check(rc, "set_confidence_tracking")
    }

    /// `None` when nothing was recorded.
    pub fn token_stats(&self) -> Option<TokenStats> {
        let mut s = TokenStats { logprob: 0.0, entropy: 0.0, max_prob: 0.0 };
        // SAFETY: three writable values.
        let rc =
            unsafe { (self.api.desireeia_get_token_stats)(self.ctx, &mut s.logprob, &mut s.entropy, &mut s.max_prob) };
        (rc == 0).then_some(s)
    }

    /// Records the `k` (0..=16, 0 = off) most likely tokens of every draw.
    pub fn set_top_candidates(&mut self, k: i32) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_top_candidates)(self.ctx, k) };
        self.check(rc, "set_top_candidates")
    }

    /// `(token, logprob)` best first; empty when nothing was recorded.
    pub fn top_candidates(&self) -> Vec<(i32, f32)> {
        let (mut ids, mut probs, mut n) = ([0i32; 16], [0f32; 16], 0);
        // SAFETY: both arrays have the capacity passed.
        let rc = unsafe {
            (self.api.desireeia_get_top_candidates)(self.ctx, ids.as_mut_ptr(), probs.as_mut_ptr(), 16, &mut n)
        };
        if rc != 0 {
            return Vec::new();
        }
        ids.into_iter().zip(probs).take(n.max(0) as usize).collect()
    }

    pub fn set_attention_probe(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_attention_probe)(self.ctx, enabled.into()) };
        self.check(rc, "set_attention_probe")
    }

    pub fn attention_shape(&mut self) -> Option<AttentionShape> {
        let mut s = AttentionShape { layers: 0, heads: 0, positions: 0, total_positions: 0 };
        // SAFETY: four writable values.
        let rc = unsafe {
            (self.api.desireeia_get_attention_shape)(
                self.ctx,
                &mut s.layers,
                &mut s.heads,
                &mut s.positions,
                &mut s.total_positions,
            )
        };
        (rc == 0).then_some(s)
    }

    /// Attention weights of one layer for the last decoded token; `head = -1` is the mean.
    pub fn attention(&mut self, layer: i32, head: i32) -> Option<Vec<f32>> {
        let shape = self.attention_shape()?;
        let mut weights = vec![0f32; shape.positions.max(0) as usize];
        let mut n = 0;
        // SAFETY: the buffer has the capacity passed.
        let rc = unsafe {
            (self.api.desireeia_get_attention)(self.ctx, layer, head, weights.as_mut_ptr(), shape.positions, &mut n)
        };
        if rc != 0 {
            return None;
        }
        weights.truncate(n.max(0) as usize);
        Some(weights)
    }

    // ---- embeddings and decisions -------------------------------------------

    /// One embedding per token (encoder models only).
    pub fn embed(&mut self, tokens: &[i32]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let (mut len, mut dim) = (0, 0);
        // SAFETY: a null buffer only asks for the size.
        let rc = unsafe {
            (self.api.desireeia_embed)(self.ctx, tokens.as_ptr(), tokens.len(), null_mut(), 0, &mut len, &mut dim)
        };
        self.check(rc, "embed")?;
        let mut flat = vec![0f32; len];
        if len == 0 || dim == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: the buffer has the capacity passed.
        let rc = unsafe {
            (self.api.desireeia_embed)(
                self.ctx,
                tokens.as_ptr(),
                tokens.len(),
                flat.as_mut_ptr(),
                flat.len(),
                &mut len,
                &mut dim,
            )
        };
        self.check(rc, "embed")?;
        Ok(flat.chunks(dim as usize).map(<[f32]>::to_vec).collect())
    }

    /// Typed decisions from a decision model. `questions` is the JSON array described in `abi.h`.
    pub fn decide(&mut self, state: &Value, questions: &Value, calibrate: bool, truncate_left: bool) -> Result<Value> {
        let request = cstr(
            &json!({ "state": state, "questions": questions, "calibrate": calibrate, "truncate_left": truncate_left })
                .to_string(),
        )?;
        let text = self.sized_text("decide", |buf, cap, len| {
            // SAFETY: NUL-terminated request; the buffer has capacity `cap`.
            unsafe { (self.api.desireeia_decide)(self.ctx, request.as_ptr(), buf, cap, len) }
        })?;
        Ok(serde_json::from_str(&text)?)
    }

    // ---- adapters -----------------------------------------------------------

    pub fn load_lora_adapter(&mut self, path: impl AsRef<Path>, scale: f32) -> Result<()> {
        let c = cpath(path.as_ref())?;
        // SAFETY: NUL-terminated path.
        let rc = unsafe { (self.api.desireeia_load_lora_adapter)(self.ctx, c.as_ptr(), scale) };
        self.check(rc, "load_lora_adapter")
    }

    pub fn clear_lora_adapters(&mut self) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_clear_lora_adapters)(self.ctx) };
        self.check(rc, "clear_lora_adapters")
    }

    pub fn load_prerouter(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let c = cpath(path.as_ref())?;
        // SAFETY: NUL-terminated path.
        let rc = unsafe { (self.api.desireeia_load_prerouter)(self.ctx, c.as_ptr()) };
        self.check(rc, "load_prerouter")
    }

    pub fn clear_prerouter(&mut self) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_clear_prerouter)(self.ctx) };
        self.check(rc, "clear_prerouter")
    }

    pub fn set_prerouter_heuristic(&mut self, enabled: bool) -> Result<()> {
        // SAFETY: live context.
        let rc = unsafe { (self.api.desireeia_set_prerouter_heuristic)(self.ctx, enabled.into()) };
        self.check(rc, "set_prerouter_heuristic")
    }

    // ---- vision -------------------------------------------------------------

    pub fn has_vision(&mut self) -> bool {
        let mut out = 0;
        // SAFETY: `out` is writable.
        let rc = unsafe { (self.api.desireeia_has_vision)(self.ctx, &mut out) };
        rc == 0 && out != 0
    }

    /// Embedding vectors per image, i.e. placeholder tokens to put in the prompt.
    pub fn vision_token_count(&mut self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: `out` is writable.
        let rc = unsafe { (self.api.desireeia_vision_token_count)(self.ctx, &mut out) };
        self.check(rc, "vision_token_count")?;
        Ok(out.max(0) as usize)
    }

    /// The image placeholder token.
    pub fn vision_image_token(&mut self) -> Option<i32> {
        let mut out = -1;
        // SAFETY: `out` is writable.
        let rc = unsafe { (self.api.desireeia_vision_image_token)(self.ctx, &mut out) };
        (rc == 0 && out >= 0).then_some(out)
    }

    /// Encodes an image, returning the vectors back to back and the width of each.
    pub fn encode_image(&mut self, image: &Image) -> Result<(Vec<f32>, u32)> {
        let (mut len, mut dim) = (0, 0);
        // SAFETY: live image; a null buffer only asks for the size.
        let rc =
            unsafe { (self.api.desireeia_vision_encode_ctx)(self.ctx, image.raw(), null_mut(), 0, &mut len, &mut dim) };
        self.check(rc, "vision_encode_ctx")?;
        let mut out = vec![0f32; len];
        if len > 0 {
            // SAFETY: the buffer has the capacity passed.
            let rc = unsafe {
                (self.api.desireeia_vision_encode_ctx)(
                    self.ctx,
                    image.raw(),
                    out.as_mut_ptr(),
                    out.len(),
                    &mut len,
                    &mut dim,
                )
            };
            self.check(rc, "vision_encode_ctx")?;
        }
        Ok((out, dim))
    }

    /// Like [`predict`](Self::predict) with image vectors in place of the placeholder tokens (`None` = automatic).
    pub fn predict_with_image(&mut self, tokens: &[i32], embeddings: &[f32], image_token: Option<i32>) -> Result<i32> {
        let mut out = 0;
        // SAFETY: pointers and lengths describe the two slices.
        let rc = unsafe {
            (self.api.desireeia_predict_image)(
                self.ctx,
                tokens.as_ptr(),
                tokens.len(),
                embeddings.as_ptr(),
                embeddings.len(),
                image_token.unwrap_or(-1),
                &mut out,
            )
        };
        self.check(rc, "predict_image")?;
        Ok(out)
    }
}

impl Drop for LocalModel {
    fn drop(&mut self) {
        let mut shared = self.shared.0.lock().unwrap_or_else(|e| e.into_inner());
        *shared = null_mut();
        // SAFETY: the context is destroyed once; cancel handles now see null.
        unsafe { (self.api.desireeia_destroy)(self.ctx) };
    }
}

unsafe extern "C" fn on_progress(done: u64, total: u64, user: *mut c_void) {
    if let Some(callback) = user.cast::<Progress>().as_mut() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(done, total)));
    }
}
