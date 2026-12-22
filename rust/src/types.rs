// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Public data types.

use crate::ffi;

macro_rules! native_enum {
    ($(#[$doc:meta])* $name:ident { $($variant:ident = $value:literal),* } default $default:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(i32)]
        pub enum $name { $($variant = $value),* }

        impl $name {
            pub(crate) fn from_raw(v: i32) -> Self {
                match v { $($value => Self::$variant,)* _ => Self::$default }
            }
        }

        impl Default for $name {
            fn default() -> Self { Self::$default }
        }
    };
}

native_enum!(
    /// `Unconfigured` lets the engine detect the backend.
    Backend { Unconfigured = 0, Cpu = 1, Cuda = 2, Metal = 3, Vulkan = 4, Intel = 5, Axelera = 6 } default Unconfigured
);
native_enum!(ModelFormat { Unknown = 0, Gguf = 1, Safetensors = 2 } default Unknown);
native_enum!(Quantization { F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q8_0 = 4, Q4K = 5, Q5K = 6, Q6K = 7 } default Q8_0);
native_enum!(SsdTierMode { Off = 0, Auto = 1, Always = 2 } default Auto);

/// Special tokens of a vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum SpecialToken {
    Bos = 0,
    Eos = 1,
    Unk = 2,
    Pad = 3,
}

/// How the model is run.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionPlan {
    pub backend: Backend,
    pub format: ModelFormat,
    pub dense_quantization: Quantization,
    pub expert_quantization: Quantization,
    pub thread_count: i32,
    pub ram_budget_mb: u64,
    pub expert_cache_size: i32,
    pub expert_prefetch: bool,
    pub kv_compression: bool,
    pub expert_pin_learning: bool,
    pub prefetch_depth: i32,
    pub batch_union: bool,
    pub dual_ssd: bool,
    pub ssd_tier: SsdTierMode,
    pub ssd_tier_cache_mb: u64,
}

impl Default for ExecutionPlan {
    fn default() -> Self {
        Self {
            backend: Backend::Unconfigured,
            format: ModelFormat::Unknown,
            dense_quantization: Quantization::Q8_0,
            expert_quantization: Quantization::Q4K,
            thread_count: std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(1),
            ram_budget_mb: 0,
            expert_cache_size: 256,
            expert_prefetch: true,
            kv_compression: true,
            expert_pin_learning: true,
            prefetch_depth: 1,
            batch_union: true,
            dual_ssd: false,
            ssd_tier: SsdTierMode::Auto,
            ssd_tier_cache_mb: 0,
        }
    }
}

impl ExecutionPlan {
    pub(crate) fn to_native(&self) -> ffi::Plan {
        ffi::Plan {
            backend: self.backend as i32,
            format: self.format as i32,
            dense_quant: self.dense_quantization as i32,
            expert_quant: self.expert_quantization as i32,
            n_threads: self.thread_count,
            ram_budget_mb: self.ram_budget_mb,
            expert_cache_count: self.expert_cache_size,
            expert_prefetch_enabled: self.expert_prefetch.into(),
            kv_compression_enabled: self.kv_compression.into(),
            expert_pin_enabled: self.expert_pin_learning.into(),
            expert_prefetch_depth: self.prefetch_depth,
            batch_union_enabled: self.batch_union.into(),
            dual_ssd_enabled: self.dual_ssd.into(),
            ssd_tier_mode: self.ssd_tier as i32,
            ssd_tier_cache_mb: self.ssd_tier_cache_mb,
        }
    }

    pub(crate) fn from_native(p: &ffi::Plan) -> Self {
        Self {
            backend: Backend::from_raw(p.backend),
            format: ModelFormat::from_raw(p.format),
            dense_quantization: Quantization::from_raw(p.dense_quant),
            expert_quantization: Quantization::from_raw(p.expert_quant),
            thread_count: p.n_threads,
            ram_budget_mb: p.ram_budget_mb,
            expert_cache_size: p.expert_cache_count,
            expert_prefetch: p.expert_prefetch_enabled != 0,
            kv_compression: p.kv_compression_enabled != 0,
            expert_pin_learning: p.expert_pin_enabled != 0,
            prefetch_depth: p.expert_prefetch_depth,
            batch_union: p.batch_union_enabled != 0,
            dual_ssd: p.dual_ssd_enabled != 0,
            ssd_tier: SsdTierMode::from_raw(p.ssd_tier_mode),
            ssd_tier_cache_mb: p.ssd_tier_cache_mb,
        }
    }
}

/// Sampling parameters. `temperature <= 0` is greedy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingOptions {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub penalty_repeat: f32,
    pub penalty_frequency: f32,
    pub penalty_presence: f32,
    pub penalty_last_n: i32,
    /// 0 = random.
    pub seed: u32,
}

impl Default for SamplingOptions {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            penalty_repeat: 1.0,
            penalty_frequency: 0.0,
            penalty_presence: 0.0,
            penalty_last_n: 64,
            seed: 0,
        }
    }
}

/// Extra samplers, all off by default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingExtras {
    pub min_p: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: i32,
    pub dry_last_n: i32,
}

impl Default for SamplingExtras {
    fn default() -> Self {
        Self { min_p: 0.0, dry_multiplier: 0.0, dry_base: 1.75, dry_allowed_length: 2, dry_last_n: 256 }
    }
}
