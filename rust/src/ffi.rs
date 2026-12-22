// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Raw bindings, one to one with `include/desireeia/abi.h`.
//!
//! Struct field order and types must stay identical to the C structs, and C
//! enums travel as `i32`.

#![allow(missing_docs)]

use std::ffi::{c_char, c_void};

pub const ABI_VERSION: i32 = 6;

pub type LogCb = Option<unsafe extern "C" fn(level: i32, msg: *const c_char, user: *mut c_void)>;
pub type ProgressCb = Option<unsafe extern "C" fn(done: u64, total: u64, user: *mut c_void)>;

/// Opaque `desireeia_ctx`.
#[repr(C)]
pub struct Ctx {
    _private: [u8; 0],
}
/// Opaque `DesireeAIVisionCtx`.
#[repr(C)]
pub struct VisionCtx {
    _private: [u8; 0],
}
/// Opaque `desireeia_memory`.
#[repr(C)]
pub struct Memory {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct HwInfo {
    pub cpu_threads: i32,
    pub cpu_has_avx: i32,
    pub cpu_has_avx2: i32,
    pub cpu_has_avx512: i32,
    pub cpu_has_neon: i32,
    pub cuda_device_count: i32,
    pub cuda_total_mb: i32,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub has_metal: i32,
    pub has_vulkan: i32,
    pub intel_gpu_count: i32,
    pub axelera_device_count: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Plan {
    pub backend: i32,
    pub format: i32,
    pub dense_quant: i32,
    pub expert_quant: i32,
    pub n_threads: i32,
    pub ram_budget_mb: u64,
    pub expert_cache_count: i32,
    pub expert_prefetch_enabled: i32,
    pub kv_compression_enabled: i32,
    pub expert_pin_enabled: i32,
    pub expert_prefetch_depth: i32,
    pub batch_union_enabled: i32,
    pub dual_ssd_enabled: i32,
    pub ssd_tier_mode: i32,
    pub ssd_tier_cache_mb: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub penalty_repeat: f32,
    pub penalty_freq: f32,
    pub penalty_present: f32,
    pub penalty_last_n: i32,
    pub seed: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SamplingExt {
    pub min_p: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_last_n: i32,
}

#[repr(C)]
pub struct GpuInfo {
    pub name: [c_char; 256],
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub multiprocessors: i32,
    pub reserved: i32,
}

#[repr(C)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub data: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VisionConfig {
    pub embedding_dim: i32,
    pub patch_size: i32,
    pub image_size: i32,
    pub num_heads: i32,
    pub num_layers: i32,
    pub projection_dim: i32,
    pub has_encoder: i32,
}

macro_rules! api {
    ($(fn $name:ident($($arg:ty),* $(,)?) $(-> $ret:ty)?;)*) => {
        /// Every function of the loaded engine.
        pub struct Api {
            $(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        /// Names of the symbols [`Api`] resolves.
        pub const SYMBOLS: &[&str] = &[$(stringify!($name)),*];

        impl Api {
            /// # Safety
            /// `lib` must be a DesireeIA engine with ABI [`ABI_VERSION`] and must outlive the table.
            pub(crate) unsafe fn resolve(lib: &libloading::Library) -> Result<Self, libloading::Error> {
                Ok(Self { $($name: *lib.get(concat!(stringify!($name), "\0").as_bytes())?,)* })
            }
        }
    };
}

type S = *const c_char;
type C = *mut Ctx;
type M = *mut Memory;
type Out = *mut *mut c_char;

api! {
    fn desireeia_version() -> S;
    fn desireeia_abi_version() -> i32;
    fn desireeia_set_logger(LogCb, *mut c_void) -> i32;
    fn desireeia_probe_hw(*mut HwInfo) -> i32;
    fn desireeia_make_plan(*const HwInfo, S, *const Plan, *mut Plan) -> i32;
    fn desireeia_create(S, *const Plan, LogCb, *mut c_void, *mut C) -> i32;
    fn desireeia_destroy(C) -> i32;
    fn desireeia_predict(C, *const i32, usize, *mut i32) -> i32;
    fn desireeia_next_token(C, *mut i32) -> i32;
    fn desireeia_context_size(C) -> usize;
    fn desireeia_context_length_trained(C) -> u32;
    fn desireeia_session_reset(C) -> i32;
    fn desireeia_set_session_reuse(C, i32) -> i32;
    fn desireeia_last_reused_tokens(C) -> usize;
    fn desireeia_session_save(C, S, usize) -> i32;
    fn desireeia_session_load(C, S, *mut usize) -> i32;
    fn desireeia_session_save_mem(C, usize, *mut u8, usize, *mut usize) -> i32;
    fn desireeia_session_load_mem(C, *const u8, usize, *mut usize) -> i32;
    fn desireeia_tokenize(C, S, i32, *mut i32, usize, *mut usize) -> i32;
    fn desireeia_token_piece(C, i32, *mut c_char, usize) -> i32;
    fn desireeia_special_token_id(C, i32, *mut i32) -> i32;
    fn desireeia_is_eog_token(C, i32, *mut i32) -> i32;
    fn desireeia_embed(C, *const i32, usize, *mut f32, usize, *mut usize, *mut u32) -> i32;
    fn desireeia_set_sampling(C, *const Sampling) -> i32;
    fn desireeia_get_sampling(C, *mut Sampling) -> i32;
    fn desireeia_load_lora_adapter(C, S, f32) -> i32;
    fn desireeia_clear_lora_adapters(C) -> i32;
    fn desireeia_load_prerouter(C, S) -> i32;
    fn desireeia_clear_prerouter(C) -> i32;
    fn desireeia_set_prerouter_heuristic(C, i32) -> i32;
    fn desireeia_apply_chat_template(C, *const S, *const S, usize, i32, *mut c_char, usize, *mut usize) -> i32;
    fn desireeia_apply_chat_template_json(C, S, S, i32, *mut c_char, usize, *mut usize) -> i32;
    fn desireeia_profile_dump(*mut c_char, usize);
    fn desireeia_profile_reset();
    fn desireeia_load_image(S, i32, *mut Image) -> i32;
    fn desireeia_free_image(*mut Image);
    fn desireeia_vision_create(S, LogCb, *mut c_void) -> *mut VisionCtx;
    fn desireeia_vision_destroy(*mut VisionCtx);
    fn desireeia_vision_get_config(*const VisionCtx, *mut VisionConfig) -> i32;
    fn desireeia_vision_encode(*mut VisionCtx, *const Image, *mut f32, usize, *mut usize, *mut u32) -> i32;
    fn desireeia_vision_preprocess(*const Image, i32, *mut f32, usize, *mut usize) -> i32;
    fn desireeia_has_vision(C, *mut i32) -> i32;
    fn desireeia_vision_token_count(C, *mut i32) -> i32;
    fn desireeia_vision_image_token(C, *mut i32) -> i32;
    fn desireeia_vision_encode_ctx(C, *const Image, *mut f32, usize, *mut usize, *mut u32) -> i32;
    fn desireeia_predict_image(C, *const i32, usize, *const f32, usize, i32, *mut i32) -> i32;
    fn desireeia_last_error(C, *mut c_char, usize) -> usize;
    fn desireeia_set_ctx_logger(C, LogCb, *mut c_void) -> i32;
    fn desireeia_cancel(C) -> i32;
    fn desireeia_set_progress_callback(C, ProgressCb, *mut c_void) -> i32;
    fn desireeia_gpu_count() -> i32;
    fn desireeia_probe_gpu(i32, *mut GpuInfo) -> i32;
    fn desireeia_reserve_context(C, usize) -> i32;
    fn desireeia_trim_cache(C) -> i32;
    fn desireeia_set_tool_constraint(C, S, S, *const S, usize) -> i32;
    fn desireeia_set_speculation(C, i32) -> i32;
    fn desireeia_get_speculation_info(C, *mut u64, *mut u64, *mut u64) -> i32;
    fn desireeia_score_tokens(C, *const i32, usize, usize, *mut f32, *mut f32) -> i32;
    fn desireeia_set_logit_bias(C, *const i32, *const f32, usize) -> i32;
    fn desireeia_set_json_schema(C, S) -> i32;
    fn desireeia_set_sampling_ext(C, *const SamplingExt) -> i32;
    fn desireeia_get_sampling_ext(C, *mut SamplingExt) -> i32;
    fn desireeia_set_reasoning_budget(C, i32, S, S) -> i32;
    fn desireeia_set_confidence_tracking(C, i32) -> i32;
    fn desireeia_get_token_stats(C, *mut f32, *mut f32, *mut f32) -> i32;
    fn desireeia_set_top_candidates(C, i32) -> i32;
    fn desireeia_get_top_candidates(C, *mut i32, *mut f32, i32, *mut i32) -> i32;
    fn desireeia_set_prefix_cache(C, u64, i32) -> i32;
    fn desireeia_get_prefix_cache_info(C, *mut u64, *mut i32, *mut u64, *mut u64) -> i32;
    fn desireeia_save_prefix_cache(C, S, *mut i32) -> i32;
    fn desireeia_load_prefix_cache(C, S, *mut i32) -> i32;
    fn desireeia_set_attention_probe(C, i32) -> i32;
    fn desireeia_get_attention_shape(C, *mut i32, *mut i32, *mut i32, *mut i32) -> i32;
    fn desireeia_get_attention(C, i32, i32, *mut f32, i32, *mut i32) -> i32;
    fn desireeia_memory_open(S, f64, *mut M) -> i32;
    fn desireeia_memory_close(M) -> i32;
    fn desireeia_memory_set_embedder(M, C) -> i32;
    fn desireeia_memory_free_string(*mut c_char);
    fn desireeia_memory_put_file(M, S, S, S, Out) -> i32;
    fn desireeia_memory_put_text(M, S, S, S, usize, Out) -> i32;
    fn desireeia_memory_append(M, S, S, S, usize, Out) -> i32;
    fn desireeia_memory_read(M, S, S, u32, u32, Out) -> i32;
    fn desireeia_memory_search(M, S, S, S, u32, Out) -> i32;
    fn desireeia_memory_list(M, S, Out) -> i32;
    fn desireeia_memory_replace_lines(M, S, S, u32, u32, S, usize, Out) -> i32;
    fn desireeia_memory_export(M, S, S, S, Out) -> i32;
    fn desireeia_memory_touch(M, S) -> i32;
    fn desireeia_memory_drop_session(M, S) -> i32;
    fn desireeia_memory_sweep(M, *mut i32) -> i32;
    fn desireeia_decide(C, S, *mut c_char, usize, *mut usize) -> i32;
}
