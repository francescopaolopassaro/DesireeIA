// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Automatic configuration for the current machine. Same defaults and rules as
//! the C# `AutoConfigurator` and the Python `auto_configure`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::engine::{build_plan, detect_hardware, HardwareProfile};
use crate::error::{Error, Result};
use crate::types::{Backend, ExecutionPlan, SamplingOptions};

pub const DEFAULT_TEMPERATURE: f32 = 0.7;
pub const DEFAULT_TOP_K: i32 = 40;
pub const DEFAULT_TOP_P: f32 = 0.9;
pub const DEFAULT_MAX_TOKENS: usize = 2048;
pub const TARGET_CONTEXT_SIZE: u64 = 16384;
/// Target when the KV cache is windowed: only the global layers grow with the context.
pub const WINDOWED_TARGET_CONTEXT_SIZE: u64 = 32768;
pub const MIN_CONTEXT_SIZE: u64 = 2048;
pub const SAFETY_MARGIN_MB: u64 = 1024;
/// Video memory kept free after weights and KV cache.
pub const VIDEO_MARGIN_MB: u64 = 384;
/// Extra positions a local layer keeps beyond its window.
pub const WINDOWED_KV_SLACK: u64 = 64 + 1024;

/// A GGUF metadata value. Arrays are skipped, except the local-attention flags.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    Flags(Vec<i64>),
}

fn bad(what: &str) -> Error {
    Error::InvalidArgument(format!("invalid GGUF file: {what}"))
}

fn bytes<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn u32_of(r: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(r)?))
}

fn u64_of(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(r)?))
}

fn string(r: &mut impl Read) -> Result<String> {
    let n = u64_of(r)?;
    let mut buf = Vec::new();
    // `take` instead of a preallocation: a corrupt length must not exhaust memory.
    if r.take(n).read_to_end(&mut buf)? as u64 != n {
        return Err(bad("truncated string"));
    }
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn width(kind: u32) -> Result<u64> {
    Ok(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return Err(bad("unknown value type")),
    })
}

fn scalar(r: &mut impl Read, kind: u32) -> Result<GgufValue> {
    use GgufValue::{Bool, Float, Int};
    Ok(match kind {
        0 => Int(bytes::<1>(r)?[0].into()),
        1 => Int(i8::from_le_bytes(bytes(r)?).into()),
        2 => Int(u16::from_le_bytes(bytes(r)?).into()),
        3 => Int(i16::from_le_bytes(bytes(r)?).into()),
        4 => Int(u32_of(r)?.into()),
        5 => Int(i32::from_le_bytes(bytes(r)?).into()),
        6 => Float(f32::from_le_bytes(bytes(r)?).into()),
        7 => Bool(bytes::<1>(r)?[0] != 0),
        10 => Int(u64_of(r)?.min(i64::MAX as u64) as i64),
        11 => Int(i64::from_le_bytes(bytes(r)?)),
        12 => Float(f64::from_le_bytes(bytes(r)?)),
        _ => return Err(bad("unknown value type")),
    })
}

fn skip_array<R: Read + Seek>(r: &mut R, depth: u32) -> Result<()> {
    let kind = u32_of(r)?;
    let count = u64_of(r)?;
    match kind {
        8 => {
            for _ in 0..count {
                string(r)?;
            }
        }
        9 if depth < 4 => {
            for _ in 0..count {
                skip_array(r, depth + 1)?;
            }
        }
        _ => {
            let size = count.checked_mul(width(kind)?).filter(|&n| n <= i64::MAX as u64);
            r.seek(SeekFrom::Current(size.ok_or_else(|| bad("array too large"))? as i64))?;
        }
    }
    Ok(())
}

/// The key/value metadata of a GGUF file.
pub fn read_gguf_metadata(path: impl AsRef<Path>) -> Result<HashMap<String, GgufValue>> {
    let mut r = BufReader::new(File::open(path)?);
    if &bytes::<4>(&mut r)? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let _version = u32_of(&mut r)?;
    let _tensors = u64_of(&mut r)?;
    let count = u64_of(&mut r)?;
    let mut out = HashMap::new();
    for _ in 0..count {
        let key = string(&mut r)?;
        let kind = u32_of(&mut r)?;
        match kind {
            8 => {
                let v = string(&mut r)?;
                out.insert(key, GgufValue::Text(v));
            }
            9 => {
                if !key.ends_with("attention.sliding_window_pattern") {
                    skip_array(&mut r, 0)?;
                    continue;
                }
                let element = u32_of(&mut r)?;
                let n = u64_of(&mut r)?;
                if n > 4096 {
                    return Err(bad("attention pattern too long"));
                }
                let flags = (0..n)
                    .map(|_| {
                        Ok(match scalar(&mut r, element)? {
                            GgufValue::Int(i) => i,
                            GgufValue::Bool(b) => b.into(),
                            _ => return Err(bad("attention pattern is not integral")),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                out.insert(key, GgufValue::Flags(flags));
            }
            _ => {
                let v = scalar(&mut r, kind)?;
                out.insert(key, v);
            }
        }
    }
    Ok(out)
}

/// What the configuration needs to know about a model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelTraits {
    pub architecture: String,
    pub trained_context_length: u64,
    pub layer_count: u64,
    pub head_count_kv: u64,
    pub key_length: u64,
    pub value_length: u64,
    pub sliding_window: u64,
    pub file_size_bytes: u64,
    pub recommended_temperature: Option<f32>,
    pub recommended_top_k: Option<i32>,
    pub recommended_top_p: Option<f32>,
    /// Layers that attend to `sliding_window` positions only.
    pub local_layer_count: u64,
}

impl ModelTraits {
    /// Positions one local layer holds in the windowed cache.
    pub fn local_kv_positions(&self) -> u64 {
        if self.sliding_window > 0 {
            self.sliding_window - 1 + WINDOWED_KV_SLACK
        } else {
            0
        }
    }

    fn per_layer_bytes(&self, quantized: bool) -> u64 {
        let values = self.head_count_kv * (self.key_length + self.value_length);
        if quantized {
            (values * 34).div_ceil(32)
        } else {
            values * 4
        }
    }

    fn locals(&self, quantized: bool) -> u64 {
        if quantized && self.sliding_window > 0 {
            self.local_layer_count.min(self.layer_count)
        } else {
            0
        }
    }

    /// KV-cache bytes for `positions` of context.
    pub fn kv_bytes_for(&self, quantized: bool, positions: u64) -> u64 {
        let per = self.per_layer_bytes(quantized);
        let locals = self.locals(quantized);
        (self.layer_count - locals) * positions * per + locals * positions.min(self.local_kv_positions()) * per
    }

    /// The context a KV cache of at most `budget_bytes` holds.
    pub fn max_positions_for(&self, quantized: bool, budget_bytes: u64) -> u64 {
        let whole = self.kv_bytes_for(quantized, 1);
        if whole == 0 {
            return 0;
        }
        let locals = self.locals(quantized);
        if locals == 0 {
            return budget_bytes / whole;
        }
        let per = self.per_layer_bytes(quantized);
        let globals = self.layer_count - locals;
        if globals == 0 {
            return i32::MAX as u64;
        }
        let fixed = locals * self.local_kv_positions() * per;
        if budget_bytes > fixed {
            let by_global = (budget_bytes - fixed) / (globals * per);
            if by_global >= self.local_kv_positions() {
                return by_global;
            }
        }
        (budget_bytes / whole).min(self.local_kv_positions())
    }

    /// KV-cache bytes per token with every layer counted: float32, or Q8_0 when `quantized`.
    pub fn kv_bytes_per_token_for(&self, quantized: bool) -> u64 {
        // Rounding applies to the total, as in the other wrappers.
        let values = self.layer_count * self.head_count_kv * (self.key_length + self.value_length);
        if quantized {
            (values * 34).div_ceil(32)
        } else {
            values * 4
        }
    }

    /// Reads the traits from a GGUF header.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let kv = read_gguf_metadata(path)?;
        let arch = match kv.get("general.architecture") {
            Some(GgufValue::Text(t)) => t.clone(),
            _ => "unknown".to_string(),
        };
        let int = |key: &str| match kv.get(&format!("{arch}.{key}")) {
            Some(&GgufValue::Int(i)) if i > 0 => i as u64,
            _ => 0,
        };
        let float = |key: &str| match kv.get(key) {
            Some(&GgufValue::Float(f)) => Some(f as f32),
            Some(&GgufValue::Int(i)) => Some(i as f32),
            _ => None,
        };
        let or = |a: u64, b: u64| if a > 0 { a } else { b };

        let head_count = int("attention.head_count");
        let head_dim = int("embedding_length").checked_div(head_count).unwrap_or(0);
        let key_length = or(int("attention.key_length"), head_dim);
        let layers = int("block_count").min(4096);
        let sliding = int("attention.sliding_window");
        let local_layers = if sliding > 0 && layers > 0 {
            match kv.get(&format!("{arch}.attention.sliding_window_pattern")) {
                Some(GgufValue::Flags(f)) if !f.is_empty() => {
                    f.iter().take(layers as usize).filter(|&&x| x != 0).count() as u64
                }
                other => {
                    let period = match other {
                        Some(&GgufValue::Int(i)) if i > 0 => i as u64,
                        _ => 6,
                    };
                    (0..layers).filter(|l| l % period != period - 1).count() as u64
                }
            }
        } else {
            0
        };
        Ok(Self {
            trained_context_length: int("context_length"),
            layer_count: layers,
            head_count_kv: or(int("attention.head_count_kv"), head_count),
            key_length,
            value_length: or(int("attention.value_length"), key_length),
            sliding_window: sliding,
            file_size_bytes: std::fs::metadata(path)?.len(),
            recommended_temperature: float("general.sampling.temp"),
            recommended_top_k: match kv.get("general.sampling.top_k") {
                Some(&GgufValue::Int(i)) if i > 0 => Some(i as i32),
                _ => None,
            },
            recommended_top_p: float("general.sampling.top_p"),
            local_layer_count: local_layers,
            architecture: arch,
        })
    }
}

/// The settings picked for a machine and model.
#[derive(Clone, Debug)]
pub struct AutoConfiguration {
    pub hardware: HardwareProfile,
    pub plan: ExecutionPlan,
    pub model: ModelTraits,
    pub sampling: SamplingOptions,
    pub context_size: u64,
    pub max_tokens: usize,
    pub notes: Vec<String>,
    /// The largest context that still fits this machine, never below `context_size`.
    pub max_context_size: u64,
}

/// The context to aim for with this model and plan.
pub fn target_context_for(model: &ModelTraits, plan: &ExecutionPlan) -> u64 {
    if plan.kv_compression && model.local_layer_count > 0 && model.sliding_window > 0 {
        WINDOWED_TARGET_CONTEXT_SIZE
    } else {
        TARGET_CONTEXT_SIZE
    }
}

/// The context that fits the video memory, with the reason, when it can be told.
pub fn max_context_by_video_memory(
    hw: &HardwareProfile,
    plan: &ExecutionPlan,
    model: &ModelTraits,
) -> Option<(u64, String)> {
    if plan.backend != Backend::Cuda || model.kv_bytes_per_token_for(plan.kv_compression) == 0 {
        return None;
    }
    let gpu = hw.gpus.iter().max_by_key(|g| g.free_bytes)?;
    let free_mb = gpu.free_bytes >> 20;
    let model_mb = model.file_size_bytes >> 20;
    let usable_mb = free_mb.saturating_sub(VIDEO_MARGIN_MB + model_mb);
    if usable_mb == 0 {
        return Some((
            MIN_CONTEXT_SIZE,
            format!(
                "video memory: {free_mb} MB free on {}, the weights alone are ~{model_mb} MB (+{VIDEO_MARGIN_MB} MB \
                 margin): no room for a KV cache on the GPU, the smallest context is used",
                gpu.name
            ),
        ));
    }
    let fit = model.max_positions_for(plan.kv_compression, usable_mb << 20);
    let kv_at_64k = model.kv_bytes_for(plan.kv_compression, 65536) / 65536;
    Some((
        fit,
        format!(
            "video memory: {free_mb} MB free on {}, weights ~{model_mb} MB, ~{} KB of KV per token: \
             up to {fit} tokens of context fit",
            gpu.name,
            kv_at_64k / 1024
        ),
    ))
}

/// The pure decision, without probing.
pub fn compute_configuration(
    hardware: HardwareProfile,
    plan: ExecutionPlan,
    model: ModelTraits,
    target_context: u64,
) -> AutoConfiguration {
    let mut notes = vec![format!(
        "backend {:?}, {} threads, RAM budget {} MB (cpu threads {}, cuda devices {}, free RAM {} MB)",
        plan.backend,
        plan.thread_count,
        plan.ram_budget_mb,
        hardware.cpu_threads,
        hardware.cuda_device_count,
        hardware.ram_free_mb
    )];

    let target = if target_context == TARGET_CONTEXT_SIZE { target_context_for(&model, &plan) } else { target_context };
    let mut context = target.max(MIN_CONTEXT_SIZE);
    let mut max_context: Option<u64> = None;
    let trained = model.trained_context_length;
    if trained > 0 {
        max_context = Some(trained);
        if trained < context {
            context = trained;
            notes.push(format!("context limited to the trained length {trained}"));
        }
    }

    let budget_mb = if plan.ram_budget_mb > 0 { plan.ram_budget_mb } else { hardware.ram_free_mb };
    let model_mb = model.file_size_bytes >> 20;
    let kv_per_token = model.kv_bytes_per_token_for(plan.kv_compression);
    if budget_mb > 0 && kv_per_token > 0 {
        let free_mb = budget_mb.saturating_sub(model_mb + SAFETY_MARGIN_MB);
        let by_memory = model.max_positions_for(plan.kv_compression, (free_mb << 20) / 2);
        max_context = Some(max_context.map_or(by_memory, |m| m.min(by_memory)));
        if by_memory < context {
            context = by_memory.max(MIN_CONTEXT_SIZE);
            notes.push(format!(
                "context limited by memory: ~{} KB of KV cache per token ({}), {free_mb} MB available after the model",
                kv_per_token / 1024,
                if plan.kv_compression { "Q8_0" } else { "float32" }
            ));
        }
    }

    if let Some((by_video, note)) = max_context_by_video_memory(&hardware, &plan, &model) {
        notes.push(note);
        max_context = Some(max_context.map_or(by_video, |m| m.min(by_video)));
        if by_video < context {
            context = by_video.max(MIN_CONTEXT_SIZE);
            notes.push(format!("context limited by video memory to {context} tokens"));
        }
    }
    if context > MIN_CONTEXT_SIZE {
        context -= context % 1024;
    }
    context = context.max(MIN_CONTEXT_SIZE);
    if let Some(m) = max_context.as_mut().filter(|m| **m > MIN_CONTEXT_SIZE) {
        *m -= *m % 1024;
    }
    let max_context_size = max_context.map_or(context, |m| m.max(context));
    let max_tokens = DEFAULT_MAX_TOKENS.min((context / 4) as usize);

    let sampling = SamplingOptions {
        temperature: DEFAULT_TEMPERATURE,
        top_k: DEFAULT_TOP_K,
        top_p: DEFAULT_TOP_P,
        ..Default::default()
    };
    if model.recommended_temperature.is_some() || model.recommended_top_p.is_some() || model.recommended_top_k.is_some()
    {
        let f = |v: Option<f32>| v.map_or_else(|| "-".to_string(), |v| format!("{}", (v * 100.0).round() / 100.0));
        notes.push(format!(
            "the model file suggests temp={} top-k={} top-p={}; defaults used: temp={DEFAULT_TEMPERATURE} \
             top-k={DEFAULT_TOP_K} top-p={DEFAULT_TOP_P}",
            f(model.recommended_temperature),
            model.recommended_top_k.map_or_else(|| "-".to_string(), |k| k.to_string()),
            f(model.recommended_top_p)
        ));
    }
    notes.push(format!("context {context} tokens, replies up to {max_tokens} tokens"));

    AutoConfiguration { hardware, plan, model, sampling, context_size: context, max_tokens, notes, max_context_size }
}

/// Configures the model at `path` for the current machine.
pub fn auto_configure(path: impl AsRef<Path>, overrides: Option<&ExecutionPlan>) -> Result<AutoConfiguration> {
    let path = path.as_ref();
    let traits = ModelTraits::read(path)?;
    let hardware = detect_hardware()?;
    let plan = build_plan(Some(path), overrides)?;
    Ok(compute_configuration(hardware, plan, traits, TARGET_CONTEXT_SIZE))
}
