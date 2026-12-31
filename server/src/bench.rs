// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Measures the engine in a process of its own, so that engine settings, a different engine library or a
//! crash never touch the server. The server starts `desireeia-server engine-bench` and writes a [`Spec`]
//! to its input; the answer is one line of JSON.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use desireeia::{Backend, ExecutionPlan, LocalModel, SamplingOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;

use crate::error::{ApiError, ApiResult};

/// Settings of the engine that only change how it computes. Those that write files or change
/// what is read from the disk are left out.
const REFUSED: [&str; 7] = [
    "DESIREEIA_TRACE",
    "DESIREEIA_MODEL_MIRROR",
    "DESIREEIA_NATIVE_LIB",
    "DESIREEIA_API_KEY",
    "DESIREEIA_DATA_DIR",
    "DESIREEIA_CONFIG",
    "DESIREEIA_MODEL",
];

/// A plain English text to score: the same on every machine, so its perplexity compares quantizations and kernels.
const PROSE: &str = "The river had been rising since the morning, and by the time the lamps were lit the lower road was \
already under water. Nobody in the village was surprised. The old people remembered three floods worse than this one, and \
the children thought of it as a holiday, because the school stood on the wrong side of the bridge. The miller moved his \
sacks to the upper floor, counted them twice, and sat down at the window to wait. Water, he used to say, is patient: it \
does not break a wall, it leans on it until the wall gives up. Toward midnight the wind changed and the rain stopped. In \
the silence they could hear the river itself, a low and steady sound, like a crowd talking in another room. When the sun \
came up the fields were a single sheet of light, with the tops of the fences drawn across it like lines on a page.";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Spec {
    /// A label for the report.
    pub name: String,
    /// Filled in by the server.
    pub path: PathBuf,
    pub backend: Option<String>,
    pub threads: Option<i32>,
    pub ram_budget_mb: u64,
    pub kv_compression: Option<bool>,
    pub speculation: i32,
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    pub repeat: usize,
    /// Also score a fixed text: slower or faster is not better when the answers get worse.
    pub quality: bool,
    pub profile: bool,
    pub env: std::collections::BTreeMap<String, String>,
    /// Engine library uploaded for this measurement.
    pub engine: Option<String>,
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            name: String::new(),
            path: PathBuf::new(),
            backend: None,
            threads: None,
            ram_budget_mb: 0,
            kv_compression: None,
            speculation: 0,
            prompt_tokens: 512,
            new_tokens: 64,
            repeat: 3,
            quality: true,
            profile: false,
            env: Default::default(),
            engine: None,
        }
    }
}

/// Only variables of the engine, with plain values, and none that writes files or changes what is read.
pub fn check_env(env: &std::collections::BTreeMap<String, String>) -> ApiResult<()> {
    for (k, v) in env {
        let name = k.strip_prefix("DESIREEIA_").is_some_and(|n| n.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'));
        if !name || REFUSED.contains(&k.as_str()) {
            return Err(ApiError::param("env", format!("{k} cannot be set here")));
        }
        if v.len() > 64 || !v.chars().all(|c| c.is_ascii_alphanumeric() || ",.:-_".contains(c)) {
            return Err(ApiError::param("env", format!("the value of {k} is not accepted")));
        }
    }
    Ok(())
}

impl Spec {
    pub fn check(&self) -> ApiResult<()> {
        check_env(&self.env)?;
        if !(1..=65_536).contains(&self.prompt_tokens) || !(2..=4096).contains(&self.new_tokens) || !(1..=20).contains(&self.repeat) {
            return Err(ApiError::invalid("prompt_tokens goes from 1 to 65536, new_tokens from 2 to 4096, repeat from 1 to 20"));
        }
        backend(self.backend.as_deref()).map(drop)
    }
}

pub fn backend(name: Option<&str>) -> ApiResult<Backend> {
    Ok(match name {
        None => Backend::Unconfigured,
        Some("cpu") => Backend::Cpu,
        Some("cuda" | "hip") => Backend::Cuda,
        Some("metal") => Backend::Metal,
        Some("vulkan") => Backend::Vulkan,
        Some("intel") => Backend::Intel,
        Some("axelera") => Backend::Axelera,
        Some(other) => return Err(ApiError::param("backend", format!("unknown backend '{other}'"))),
    })
}

/// What this process has read from files so far.
fn disk_read_mb() -> u64 {
    let Ok(pid) = sysinfo::get_current_pid() else { return 0 };
    let mut s = sysinfo::System::new();
    s.refresh_processes_specifics(sysinfo::ProcessesToUpdate::Some(&[pid]), true, sysinfo::ProcessRefreshKind::nothing().with_disk_usage());
    s.process(pid).map_or(0, |p| p.disk_usage().total_read_bytes >> 20)
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else {
        (v[(n - 1) / 2] + v[n / 2]) / 2.0
    }
}

fn figure(v: &[f64]) -> Value {
    let round = |x: f64| (x * 100.0).round() / 100.0;
    let (min, max) = v.iter().fold((f64::MAX, 0.0f64), |a, x| (a.0.min(*x), a.1.max(*x)));
    json!({ "median": round(median(v)), "min": round(min), "max": round(max), "runs": v.iter().map(|x| round(*x)).collect::<Vec<_>>() })
}

fn measure(spec: &Spec) -> Result<Value, Box<dyn std::error::Error>> {
    let mut wanted = ExecutionPlan { backend: backend(spec.backend.as_deref()).map_err(|e| e.message)?, ram_budget_mb: spec.ram_budget_mb, ..Default::default() };
    if let Some(t) = spec.threads {
        wanted.thread_count = t;
    }
    let mut plan = desireeia::build_plan(Some(&spec.path), Some(&wanted))?;
    if let Some(kv) = spec.kv_compression {
        plan.kv_compression = kv;
    }
    let video = || desireeia::gpus().map_or(0, |g| g.iter().map(|g| g.total_bytes.saturating_sub(g.free_bytes)).sum::<u64>() >> 20);
    let video_before = video();
    // Before the load, which would leave the file in the memory of the system.
    let disk = crate::devices::disk_speed(&spec.path).unwrap_or_else(|e| json!({ "unavailable": e.to_string() }));
    let (ram_before, disk_before) = (crate::pool::process_mb(), disk_read_mb());
    let clock = Instant::now();
    let mut model = LocalModel::load(&spec.path, &plan)?;
    model.warmup()?;
    let load_ms = clock.elapsed().as_millis() as u64;
    let (gpu_mb, ram_mb, disk_loaded) = (video().saturating_sub(video_before), crate::pool::process_mb().saturating_sub(ram_before), disk_read_mb());
    let file_mb = crate::store::model_bytes(&spec.path) >> 20;
    let weights_gpu = gpu_mb.min(file_mb);
    let weights_ram = ram_mb.min(file_mb - weights_gpu);
    model.set_sampling(&SamplingOptions::default())?; // greedy: every run computes the same
    if spec.speculation > 0 {
        model.set_speculation(spec.speculation)?;
    }
    let text = model.tokenize(PROSE, true)?;
    let prompt: Vec<i32> = text.iter().copied().cycle().take(spec.prompt_tokens).collect();
    if spec.profile {
        desireeia::profile_reset()?;
    }
    let (mut read, mut write, mut first, mut slowest) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut outputs: Vec<Vec<i32>> = Vec::new();
    for _ in 0..spec.repeat {
        model.reset_session()?;
        let clock = Instant::now();
        let mut out = vec![model.predict(&prompt)?];
        let prefill = clock.elapsed().as_secs_f64();
        let mut worst = 0.0f64;
        let clock = Instant::now();
        while out.len() < spec.new_tokens {
            let step = Instant::now();
            // An end token is only noted: the measurement needs the same work every time.
            out.push(model.next_token()?);
            worst = worst.max(step.elapsed().as_secs_f64());
        }
        write.push((out.len() - 1) as f64 / clock.elapsed().as_secs_f64());
        read.push(prompt.len() as f64 / prefill);
        first.push(prefill * 1000.0);
        slowest.push(worst * 1000.0);
        outputs.push(out);
    }
    let disk_answering = disk_read_mb().saturating_sub(disk_loaded);
    let profile = if spec.profile { json!(desireeia::profile_dump()?) } else { Value::Null };
    let quality = if spec.quality {
        model.reset_session()?;
        match model.score_text(PROSE, "") {
            Ok(s) => {
                let lp: Vec<f32> = s.logprobs.iter().copied().skip(1).collect();
                let mean = lp.iter().map(|x| f64::from(*x)).sum::<f64>() / lp.len().max(1) as f64;
                json!({ "perplexity": (-mean).exp(), "mean_logprob": mean, "tokens": lp.len() })
            }
            Err(e) => json!({ "unavailable": e.to_string() }),
        }
    } else {
        Value::Null
    };
    Ok(json!({
        "name": spec.name, "engine": desireeia::version()?, "abi": desireeia::abi_version()?,
        "plan": { "backend": format!("{:?}", plan.backend).to_lowercase(), "threads": plan.thread_count, "kv_compression": plan.kv_compression, "ram_budget_mb": plan.ram_budget_mb },
        "env": spec.env, "prompt_tokens": prompt.len(), "new_tokens": spec.new_tokens,
        "load_ms": load_ms, "gpu_mb": gpu_mb, "ram_mb": ram_mb,
        "weights": { "file_mb": file_mb, "gpu_mb": weights_gpu, "ram_mb": weights_ram, "ssd_mb": file_mb - weights_gpu - weights_ram },
        "disk": { "speed": disk, "read_while_loading_mb": disk_loaded.saturating_sub(disk_before), "read_while_answering_mb": disk_answering },
        "read_tokens_per_second": figure(&read), "write_tokens_per_second": figure(&write),
        "first_token_ms": figure(&first), "slowest_token_ms": figure(&slowest),
        "repeatable": outputs.windows(2).all(|w| w[0] == w[1]), "output_tokens": outputs[0],
        "quality": quality, "profile": profile,
    }))
}

/// The child process.
pub fn child() -> i32 {
    let spec: Result<Spec, _> = serde_json::from_reader(std::io::stdin().lock());
    let result = match spec {
        Ok(spec) => measure(&spec).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    let ok = result.is_ok();
    println!("{}", result.unwrap_or_else(|e| json!({ "error": e })));
    i32::from(!ok)
}

/// Runs one measurement in a child process.
pub async fn run(spec: &Spec, engine: Option<PathBuf>, limit: Duration) -> Value {
    let failed = |e: String| json!({ "name": spec.name, "error": e });
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return failed(e.to_string()),
    };
    let mut command = tokio::process::Command::new(exe);
    command.arg("engine-bench").envs(&spec.env).kill_on_drop(true);
    command.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    // Not `DESIREEIA_API_KEY`: a measurement has no use for it.
    command.env_remove("DESIREEIA_API_KEY");
    if let Some(e) = engine {
        command.env("DESIREEIA_NATIVE_LIB", e);
    }
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return failed(e.to_string()),
    };
    let input = serde_json::to_vec(spec).unwrap_or_default();
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&input).await;
    }
    let out = match tokio::time::timeout(limit, child.wait_with_output()).await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => return failed(e.to_string()),
        Err(_) => return failed(format!("stopped after {} seconds", limit.as_secs())),
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok().filter(Value::is_object));
    let errors: String = String::from_utf8_lossy(&out.stderr).chars().rev().take(4000).collect::<String>().chars().rev().collect();
    let mut line = line.unwrap_or_else(|| failed(format!("the measurement ended without a result ({})", out.status)));
    line["name"] = json!(spec.name);
    if !errors.is_empty() {
        line["engine_output"] = json!(errors);
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_harmless_settings() {
        let with = |k: &str, v: &str| Spec { env: [(k.to_string(), v.to_string())].into(), ..Default::default() }.check().is_ok();
        assert!(with("DESIREEIA_CUDA_NO_GRAPH", "1") && with("DESIREEIA_TENSOR_SPLIT", "3,1"));
        for (k, v) in [("DESIREEIA_TRACE", "x"), ("DESIREEIA_NATIVE_LIB", "x"), ("PATH", "x"), ("DESIREEIA_CPU_ISA", "../x y"), ("DESIREEIA_a", "1")] {
            assert!(!with(k, v), "{k}");
        }
        assert!(Spec { backend: Some("magic".into()), ..Default::default() }.check().is_err());
    }

    #[test]
    fn medians() {
        assert_eq!((median(&[3.0, 1.0, 2.0]), median(&[4.0, 1.0]), median(&[])), (2.0, 2.5, 0.0));
    }
}
