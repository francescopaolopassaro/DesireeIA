// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! `dev-tuning-engine`: remote access for the developers of DesireeIA, to measure the engine on the machine
//! where it runs and to try settings and new engine builds. It is open from the first start, with a password
//! made for that installation alone; an administrator sees it, changes it, or closes the access. From another
//! computer it works only over HTTPS. Its routes never show chats, prompts, users or keys, and everything
//! done through it is written to the log. The shell of the system is apart: off until an administrator of that
//! machine turns it on, for a few hours, and no route of this channel can do it.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{FromRequestParts, Path, Query, State};
use axum::http::request::Parts;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use base64::Engine;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::access::{digest, random_hex, same, write_private, Identity};
use crate::bench::{self, Spec};
use crate::config::Settings;
use crate::error::{ApiError, ApiResult};
use crate::http::{self, Body_};
use crate::state::{lock, unix_now, App};
use crate::{gguf, log};

pub const USER: &str = "dev-tuning-engine";
const JOBS_KEPT: usize = 50;
const MAX_SHELL_HOURS: u64 = 24;
const MAX_MINUTES: u64 = 7 * 24 * 60;

pub struct Tuning {
    path: PathBuf,
    door: Mutex<Door>,
    jobs: Mutex<BTreeMap<u64, Job>>,
    /// Only one measurement at a time: two would disturb each other.
    one: Arc<tokio::sync::Mutex<()>>,
}

/// Kept in a file that only the account of the server can read, so that an administrator can look the password up.
#[derive(Clone, Default, Serialize, Deserialize)]
struct Door {
    open: bool,
    password: String,
    /// `None`: until somebody closes it.
    until: Option<u64>,
    /// The shell of the system may be used until then.
    #[serde(default)]
    shell_until: Option<u64>,
}

struct Job {
    state: &'static str,
    started: u64,
    ended: Option<u64>,
    request: Value,
    results: Vec<Value>,
    total: usize,
    task: Option<tokio::task::AbortHandle>,
}

impl Tuning {
    /// Open from the first start, with a password made for this installation alone.
    pub fn load(path: PathBuf) -> std::io::Result<Self> {
        let door = match std::fs::read(&path) {
            Ok(raw) => serde_json::from_slice(&raw)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let door = Door { open: true, password: random_hex(16), ..Door::default() };
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                write_private(&path, &serde_json::to_vec_pretty(&door)?)?;
                door
            }
            Err(e) => return Err(e),
        };
        Ok(Self { path, door: Mutex::new(door), jobs: Mutex::default(), one: Arc::default() })
    }

    fn set(&self, door: Door) -> ApiResult<()> {
        write_private(&self.path, &serde_json::to_vec_pretty(&door).map_err(std::io::Error::from)?)?;
        *lock(&self.door) = door;
        Ok(())
    }

    /// Opens with a new password, for some minutes or, with 0, until somebody closes it.
    pub fn open(&self, minutes: u64, by: &str) -> ApiResult<()> {
        let until = (minutes > 0).then(|| unix_now() + minutes.clamp(5, MAX_MINUTES) * 60);
        self.set(Door { open: true, password: random_hex(16), until, shell_until: None })?;
        log::access(format!("{USER} opened by {by} with a new password"));
        Ok(())
    }

    pub fn close(&self, why: &str) -> ApiResult<()> {
        self.stop();
        if lock(&self.door).open {
            self.set(Door::default())?;
            log::access(format!("{USER} closed: {why}"));
        }
        Ok(())
    }

    /// Lets the shell of the system be used for some hours, or with 0 no more. For administrators only.
    pub fn allow_shell(&self, hours: u64, by: &str) -> ApiResult<()> {
        let Some(mut door) = self.now() else { return Err(ApiError::invalid("dev-tuning-engine is closed")) };
        door.shell_until = (hours > 0).then(|| unix_now() + hours.min(MAX_SHELL_HOURS) * 3600);
        self.set(door)?;
        log::warning(format!("{USER}: shell {} by {by}", if hours > 0 { "allowed" } else { "turned off" }));
        Ok(())
    }

    fn shell(&self) -> Option<u64> {
        self.now()?.shell_until.filter(|u| *u > unix_now())
    }

    /// Ends the measurements that are running.
    pub fn stop(&self) {
        for job in lock(&self.jobs).values_mut() {
            if let Some(t) = job.task.take() {
                t.abort();
                (job.state, job.ended) = ("cancelled", Some(unix_now()));
            }
        }
    }

    /// Whether a measurement is waiting or running.
    pub fn busy(&self) -> bool {
        lock(&self.jobs).values().any(|j| j.ended.is_none())
    }

    pub fn tick(&self) {
        let over = lock(&self.door).until.is_some_and(|u| u <= unix_now());
        if over {
            if let Err(e) = self.close("the time is over") {
                log::warning(format!("{USER} did not close: {}", e.message));
            }
        }
    }

    fn now(&self) -> Option<Door> {
        Some(lock(&self.door).clone()).filter(|d| d.open && !d.password.is_empty() && d.until.is_none_or(|u| u > unix_now()))
    }

    pub fn status(&self) -> Value {
        match self.now() {
            Some(d) => json!({ "open": true, "user": USER, "until": d.until, "shell_until": self.shell() }),
            None => json!({ "open": false }),
        }
    }

    /// For administrators only.
    pub fn credentials(&self) -> Value {
        let mut out = self.status();
        out["password"] = json!(self.now().map(|d| d.password));
        out
    }

    fn check(&self, user: &str, password: &str) -> bool {
        self.now().is_some_and(|d| same(&digest(&d.password), &digest(password)) && user == USER)
    }
}

/// A developer whose name and password were checked.
pub struct Developer {
    from: String,
}

impl Developer {
    fn did(&self, what: impl std::fmt::Display) {
        log::access(format!("{USER} from {}: {what}", self.from));
    }
}

impl FromRequestParts<Arc<App>> for Developer {
    type Rejection = Response;
    async fn from_request_parts(parts: &mut Parts, app: &Arc<App>) -> Result<Self, Response> {
        let settings = app.settings();
        // Closed, the routes look as if they did not exist.
        if !settings.allow_tuning || app.tuning.status()["open"] != true {
            return Err(ApiError::not_found("no such route").into_response());
        }
        if !app.secure && !http::is_local_peer(parts) {
            return Err(ApiError::forbidden("dev-tuning-engine needs HTTPS: start the server with --tls-self-signed or a certificate").into_response());
        }
        let basic = parts.headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Basic "));
        let pair = basic.and_then(|b| base64::engine::general_purpose::STANDARD.decode(b.trim()).ok()).and_then(|b| String::from_utf8(b).ok());
        let from = http::peer(parts);
        if pair.as_deref().and_then(|p| p.split_once(':')).is_some_and(|(u, p)| app.tuning.check(u, p)) {
            return Ok(Self { from });
        }
        if pair.is_some() {
            log::refused(format!("{USER}: wrong name or password from {from}"));
        }
        let mut r = ApiError::new(401, "authentication_error", "wrong_password", "wrong name or password").into_response();
        r.headers_mut().insert(header::WWW_AUTHENTICATE, header::HeaderValue::from_static("Basic realm=\"dev-tuning-engine\""));
        Err(r)
    }
}

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/dev-tuning-engine", get(index))
        .route("/dev-tuning-engine/machine", get(machine))
        .route("/dev-tuning-engine/live", get(live))
        .route("/dev-tuning-engine/inference", get(inference))
        .route("/dev-tuning-engine/advice", get(advice))
        .route("/dev-tuning-engine/pull", post(pull))
        .route("/dev-tuning-engine/restart", post(restart))
        .route("/dev-tuning-engine/requests", get(requests))
        .route("/dev-tuning-engine/shell", post(shell))
        .route("/dev-tuning-engine/shell/file", get(read_file).put(write_file))
        .route("/dev-tuning-engine/network", get(network))
        .route("/dev-tuning-engine/logs", get(logs))
        .route("/dev-tuning-engine/models", get(models))
        .route("/dev-tuning-engine/models/{id}/tensors", get(tensors))
        .route("/dev-tuning-engine/models/{id}/load", post(load))
        .route("/dev-tuning-engine/models/{id}/unload", post(unload))
        .route("/dev-tuning-engine/profile", get(profile).delete(profile_reset))
        .route("/dev-tuning-engine/settings", get(settings).patch(change_settings))
        .route("/dev-tuning-engine/bench", post(start_bench))
        .route("/dev-tuning-engine/jobs", get(jobs))
        .route("/dev-tuning-engine/jobs/{id}", get(job).delete(cancel_job))
        .route("/dev-tuning-engine/engines", get(engines))
        .route("/dev-tuning-engine/engines/{name}", put(put_engine).delete(delete_engine))
}

async fn index(State(app): State<Arc<App>>, _dev: Developer) -> Json<Value> {
    let base = "/dev-tuning-engine";
    Json(json!({
        "access": app.tuning.status(),
        "engine_upload": app.settings().tuning_engine_upload,
        "routes": {
            format!("GET {base}/machine"): "computer, operating system, processor, memory, graphics cards present and in use, drivers, disk, versions, engine variables set",
            format!("GET {base}/live"): "speed of the last five minutes, queues, prompt cache, tokens",
            format!("GET {base}/inference"): "what the engine uses now: plan, speculation and how much of it holds, memory, caches, engine variables",
            format!("GET {base}/advice"): "where to act first, with the figures behind each point",
            format!("POST {base}/shell"): "{command, folder, timeout_seconds}: one command in the shell of the system; off until an administrator turns it on in the page Engine",
            format!("GET, PUT {base}/shell/file?path=/any/file"): "reads or writes a file of the machine, with the same permission as the shell",
            format!("GET {base}/network?last=50"): "incoming calls: how many every 5 seconds, data in and out, and the last ones with address, route, answer and time",
            format!("POST {base}/restart"): "{settings, env, engine}: starts the whole server again with these engine variables; {} goes back to none. If it fails twice they are dropped",
            format!("POST {base}/pull"): "{name}: downloads a model to measure",
            format!("GET {base}/requests?last=50"): "times and tokens of the last answers, never their text",
            format!("GET {base}/logs?last=200"): "log of the engine and the server",
            format!("GET {base}/models"): "models, state, and where their weights are (video memory, RAM, disk)",
            format!("GET {base}/models/<id>/tensors?all=1"): "quantization per tensor type and role",
            format!("POST {base}/models/<id>/load | unload"): "loads or unloads a model",
            format!("GET | DELETE {base}/profile"): "time spent in each kernel; DELETE starts from zero",
            format!("GET | PATCH {base}/settings"): "settings of the server; PATCH applies and keeps them",
            format!("POST {base}/bench"): "{model, rounds, unload, variants: [measurement]}: speed and quality of each variant, alternated",
            format!("GET | DELETE {base}/jobs/<number>"): "result of a measurement; DELETE stops it",
            format!("GET {base}/engines, PUT | DELETE {base}/engines/<file>"): "engine builds to measure, when the server allows uploads",
        },
        "measurement": Spec::default(),
    }))
}

async fn machine(State(app): State<Arc<App>>, dev: Developer) -> ApiResult<Json<Value>> {
    dev.did("read the machine");
    let out = tokio::task::spawn_blocking(move || {
        let mut m = app.machine();
        let hw = desireeia::detect_hardware().unwrap_or_default();
        let s = lock(&app.system);
        m["cpu_cores"] = json!(s.physical_core_count());
        m["cpu_mhz"] = json!(s.cpus().first().map(|c| c.frequency()));
        m["cpu_percent_each"] = s.cpus().iter().map(|c| json!(c.cpu_usage().round())).collect();
        m["ram_available_mb"] = json!(s.available_memory() >> 20);
        m["swap_used_mb"] = json!(s.used_swap() >> 20);
        m["server_ram_mb"] = json!(crate::pool::process_mb());
        let parts = sysinfo::Components::new_with_refreshed_list();
        m["temperatures"] = parts.iter().filter_map(|c| Some(json!({ "part": c.label(), "celsius": c.temperature()? }))).collect();
        m["gpu_details"] = hw.gpus.iter().map(|g| json!({ "name": g.name, "compute": format!("{}.{}", g.compute_capability.0, g.compute_capability.1), "multiprocessors": g.multiprocessors })).collect();
        m["accelerators"] = json!({ "cuda_or_hip": hw.cuda_device_count, "metal": hw.metal, "vulkan": hw.vulkan, "intel": hw.intel_gpu_count, "axelera": hw.axelera_device_count });
        let env = std::env::vars().filter(|(k, _)| k.starts_with("DESIREEIA_") && !k.contains("KEY") && !matches!(k.as_str(), "DESIREEIA_WATCHED" | "DESIREEIA_SUPERVISED"));
        m["engine_variables"] = json!(env.collect::<BTreeMap<_, _>>());
        m
    });
    Ok(Json(out.await.map_err(|e| ApiError::internal(e.to_string()))?))
}

fn engine_env() -> Value {
    std::env::vars().filter(|(k, _)| k.starts_with("DESIREEIA_") && !k.contains("KEY") && !matches!(k.as_str(), "DESIREEIA_WATCHED" | "DESIREEIA_SUPERVISED") && !k.contains("DIR")).map(|(k, v)| (k, json!(v))).collect::<serde_json::Map<_, _>>().into()
}

async fn inference(State(app): State<Arc<App>>, dev: Developer) -> Json<Value> {
    dev.did("read what the engine is using");
    let s = app.settings();
    let models = app.pool.groups().iter().map(|g| json!({ "id": g.id, "state": g.state(), "info": g.info, "error": g.error(), "copies": g.inference() })).collect::<Vec<_>>();
    Json(json!({
        "engine": desireeia::version().ok(), "abi": desireeia::abi_version().ok(), "engine_variables": engine_env(),
        "speculation": s.speculation, "models_loaded_since_start": app.pool.loads.load(std::sync::atomic::Ordering::Relaxed) as u64,
        "sampling": { "temperature": s.temperature, "top_k": s.top_k, "top_p": s.top_p, "repeat_penalty": s.repeat_penalty, "repeat_last_n": s.repeat_last_n },
        "models": models,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
#[derive(Default)]
struct Restart {
    settings: serde_json::Map<String, Value>,
    env: BTreeMap<String, String>,
    /// An engine build uploaded before.
    engine: Option<String>,
}

async fn restart(State(app): State<Arc<App>>, dev: Developer, Body_(b): Body_) -> ApiResult<(StatusCode, Json<Value>)> {
    let r: Restart = serde_json::from_value(Value::Object(b)).map_err(|e| ApiError::invalid(e.to_string()))?;
    bench::check_env(&r.env)?;
    let library = match &r.engine {
        Some(name) => Some(engine_file(&app, name)?).filter(|p| p.is_file()).ok_or_else(|| ApiError::not_found("no such engine build")).map(Some)?,
        None => None,
    };
    if !r.settings.is_empty() {
        change_tunable(&app, &r.settings)?;
    }
    crate::update::Trial::save(&app.settings().data_dir(), r.env.clone(), library)?;
    dev.did(format!("restarted the server with {}", json!({ "settings": r.settings, "env": r.env, "engine": r.engine })));
    app.updates.restart_now();
    Ok((StatusCode::ACCEPTED, Json(json!({ "restarting": true, "ready_when": "GET /health answers with a small uptime_s" }))))
}

async fn pull(State(app): State<Arc<App>>, dev: Developer, Body_(b): Body_) -> ApiResult<Json<Value>> {
    dev.did("asked for a model");
    crate::admin::pull_model(&app, USER, &b).await
}

/// What the figures of this server say, most useful first. Each point names the measurement that would confirm it.
async fn advice(State(app): State<Arc<App>>, dev: Developer) -> ApiResult<Json<Value>> {
    dev.did("read the advice");
    let app2 = app.clone();
    let devices = tokio::task::spawn_blocking(move || app2.machine()["devices"].take());
    let devices = devices.await.map_err(|e| ApiError::internal(e.to_string()))?;
    let models = app.pool.groups().iter().flat_map(|g| g.inference().into_iter().map(|c| (g.id.clone(), c))).collect::<Vec<_>>();
    let requests = app.metrics.requests(200);
    let profile = desireeia::profile_dump().unwrap_or_default();
    Ok(Json(json!(points(&app.settings(), &devices, &models, &requests, app.pool.loads.load(std::sync::atomic::Ordering::Relaxed) as u64, &profile))))
}

fn points(s: &Settings, devices: &Value, models: &[(String, Value)], requests: &Value, loads: u64, profile: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut say = |area: &str, what: String, next: &str| out.push(json!({ "area": area, "what": what, "next": next }));
    let n = |v: &Value| v.as_f64().unwrap_or(0.0);
    let gpu = devices.as_array().into_iter().flatten().any(|d| d["kind"] == "gpu" && d["used"] == true);
    for (id, c) in models {
        let p = &c["placement"];
        let (file, ssd, ram, seconds) = (n(&p["file_mb"]), n(&p["ssd_mb"]), n(&p["ram_mb"]), n(&p["load_ms"]) / 1000.0);
        if ssd > 0.0 {
            say("placement", format!("{id}: {ssd} of {file} MB are read from the disk while it answers"), "bench with a smaller quantization, or more RAM budget; compare disk.read_while_answering_mb");
        }
        if gpu && p["backend"] == "cpu" {
            say("placement", format!("{id} runs on the CPU although there is a graphics card the engine can use"), "check settings.backend and video_free_mb");
        } else if gpu && ram > 0.0 {
            say("placement", format!("{id}: {ram} of {file} MB stay in RAM, not on the graphics card"), "bench kv_compression and a smaller context_size");
        }
        if file > 500.0 && file / seconds.max(0.001) < 800.0 {
            say("loading", format!("{id} loaded at {:.0} MB/s ({seconds:.1} s)", file / seconds.max(0.001)), "bench it: compare with disk.speed.sequential_mb_per_second; far below it, the time goes in preparing the weights, not in reading them");
        }
        let d = &c["speculation"];
        if s.speculation > 0 && n(&d["proposed"]) > 200.0 && n(&d["accepted_percent"]) < 30.0 {
            say("speculation", format!("{id}: only {}% of the guesses hold", d["accepted_percent"]), "bench speculation 0, 4 and 8 with the prompts of this server");
        }
    }
    if s.speculation > 0 && s.temperature > 0.0 && !models.is_empty() {
        say("speculation", format!("speculation is on, but answers with a temperature ({}) do not use it", s.temperature), "the engine guesses only at temperature 0: checking the guesses with the sampler would extend it to every chat");
    }
    if s.speculation == 0 && !models.is_empty() {
        say("speculation", "speculation is off".into(), "bench with speculation 0, 4, 8 and 15: text that repeats its prompt (code edits, summaries) gains most");
    }
    let rows: Vec<&Value> = requests.as_array().into_iter().flatten().collect();
    let sum = |k: &str| rows.iter().map(|r| n(&r[k])).sum::<f64>();
    let (prompt, cached) = (sum("prompt_tokens"), sum("cached_tokens"));
    if prompt > 5000.0 && cached / prompt < 0.3 {
        say("prompt cache", format!("{:.0}% of {prompt:.0} prompt tokens came from the cache", cached * 100.0 / prompt), "look at cached_tokens in requests: the same beginning should be reused; check that models are not unloaded between answers");
    }
    let (written, thought) = (sum("completion_tokens"), sum("thinking_tokens"));
    if written > 500.0 && thought / written > 0.6 {
        say("answers", format!("{:.0}% of the tokens written are reasoning", thought * 100.0 / written), "a reasoning budget would shorten the wait");
    }
    let reads: f64 = sum("prompt_ms");
    if reads > 0.0 && reads > sum("completion_ms") {
        say("reading", format!("reading prompts takes longer than writing: {:.0} s against {:.0} s", reads / 1000.0, sum("completion_ms") / 1000.0), "bench prompt_tokens 512, 2048 and 8192, then profile");
    }
    if loads > models.len() as u64 + 3 {
        say("memory", format!("models were loaded {loads} times and {} are in memory", models.len()), "models take turns: models_max 0 keeps as many as fit, or use a smaller quantization");
    }
    // Weights without a kernel for their type are expanded first: slow on any machine.
    let slow = profile.split("f32_fallback=").skip(1).filter_map(|p| p.split("ms").next()?.trim().parse::<f64>().ok()).sum::<f64>();
    if slow > 1.0 {
        say("kernels", format!("{slow:.0} ms went in the generic kernel, used when a type has none of its own"), "models/<id>/tensors tells which types; they need a kernel in the engine");
    }
    for d in devices.as_array().into_iter().flatten().filter(|d| d["used"] != true) {
        say("devices", format!("the engine cannot use {}", d["name"].as_str().unwrap_or("a device")), "it needs a backend for this device");
    }
    out
}

async fn requests(State(app): State<Arc<App>>, Query(q): Query<Last>, dev: Developer) -> Json<Value> {
    dev.did("read the times of the last answers");
    Json(app.metrics.requests(q.last.unwrap_or(50)))
}

#[derive(Deserialize)]
struct FilePath {
    path: PathBuf,
}

fn need_shell(app: &App, dev: &Developer) -> ApiResult<()> {
    if app.tuning.shell().is_none() {
        dev.did("asked for the shell, which is off");
        return Err(ApiError::forbidden("the shell is off: an administrator of this machine turns it on in the page Engine"));
    }
    Ok(())
}

async fn read_file(State(app): State<Arc<App>>, Query(q): Query<FilePath>, dev: Developer) -> ApiResult<Response> {
    need_shell(&app, &dev)?;
    dev.did(format!("read the file {}", q.path.display()));
    let file = tokio::fs::File::open(&q.path).await.map_err(|e| ApiError::invalid(format!("{}: {e}", q.path.display())))?;
    let parts = futures_util::stream::try_unfold(file, |mut f| async move {
        let mut part = vec![0; 1 << 16];
        let n = tokio::io::AsyncReadExt::read(&mut f, &mut part).await?;
        part.truncate(n);
        Ok::<_, std::io::Error>((n > 0).then_some((part, f)))
    });
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], axum::body::Body::from_stream(parts)).into_response())
}

/// The file takes its name only when it is whole.
async fn write_file(State(app): State<Arc<App>>, Query(q): Query<FilePath>, dev: Developer, body: axum::body::Body) -> ApiResult<Json<Value>> {
    use tokio::io::AsyncWriteExt;
    need_shell(&app, &dev)?;
    dev.did(format!("wrote the file {}", q.path.display()));
    let wrong = |e: std::io::Error| ApiError::invalid(format!("{}: {e}", q.path.display()));
    let mut name = q.path.clone().into_os_string();
    name.push(format!(".{}.part", random_hex(4)));
    let partial = PathBuf::from(name);
    let copied = async {
        let mut file = tokio::fs::File::create(&partial).await.map_err(wrong)?;
        let (mut stream, mut bytes) = (body.into_data_stream(), 0u64);
        while let Some(part) = stream.next().await {
            let part = part.map_err(|e| ApiError::invalid(format!("the upload stopped: {e}")))?;
            bytes += part.len() as u64;
            file.write_all(&part).await.map_err(wrong)?;
        }
        file.flush().await.map_err(wrong)?;
        drop(file);
        tokio::fs::rename(&partial, &q.path).await.map_err(wrong)?;
        Ok::<_, ApiError>(bytes)
    }
    .await;
    if copied.is_err() {
        let _ = tokio::fs::remove_file(&partial).await;
    }
    Ok(Json(json!({ "path": q.path, "bytes": copied? })))
}

async fn shell(State(app): State<Arc<App>>, dev: Developer, Body_(b): Body_) -> ApiResult<Json<Value>> {
    need_shell(&app, &dev)?;
    let ask: crate::shell::Ask = serde_json::from_value(Value::Object(b)).map_err(|e| ApiError::invalid(e.to_string()))?;
    // Before it runs, so that it is written whatever the command does.
    dev.did(format!("ran in the shell: {}", ask.command.chars().take(500).collect::<String>().replace(['\n', '\r'], " ")));
    crate::shell::run(ask).await.map(Json)
}

async fn network(State(app): State<Arc<App>>, Query(q): Query<Last>, dev: Developer) -> Json<Value> {
    dev.did("read the incoming calls");
    Json(app.metrics.network.report(q.last.unwrap_or(50)))
}

async fn live(State(app): State<Arc<App>>, _dev: Developer) -> Json<Value> {
    use std::sync::atomic::Ordering::Relaxed;
    let (speed, first) = app.metrics.history();
    let groups = app.pool.groups();
    Json(json!({
        "tokens_per_second": speed, "first_token_ms": first,
        "generations": app.metrics.generations.load(Relaxed), "prompt_tokens": app.metrics.prompt_tokens.load(Relaxed),
        "cached_tokens": app.metrics.cached_tokens.load(Relaxed), "completion_tokens": app.metrics.completion_tokens.load(Relaxed),
        "models": groups.iter().map(|g| {
            let (busy, waiting) = g.load();
            json!({ "id": g.id, "state": g.state(), "busy": busy, "waiting": waiting, "replicas": g.replicas(), "cache": crate::admin::cache_json(g) })
        }).collect::<Vec<_>>(),
    }))
}

#[derive(Deserialize)]
struct Last {
    last: Option<usize>,
}

async fn logs(Query(q): Query<Last>, _dev: Developer) -> Json<Value> {
    // Never the access log: it names people.
    let lines = log::lines(None, 2000).into_iter().filter(|l| l.source != "access").collect::<Vec<_>>();
    let from = lines.len().saturating_sub(q.last.unwrap_or(200));
    Json(json!(lines[from..]))
}

async fn models(State(app): State<Arc<App>>, _dev: Developer) -> Json<Value> {
    Json(app.pool.groups().iter().map(|g| crate::openai::model_json(g)).collect())
}

fn group(app: &App, id: &str) -> ApiResult<Arc<crate::pool::Group>> {
    Ok(app.pool.resolve(Some(id), &Identity::default())?.group)
}

#[derive(Deserialize)]
struct All {
    all: Option<u8>,
}

async fn tensors(State(app): State<Arc<App>>, Path(id): Path<String>, Query(q): Query<All>, dev: Developer) -> ApiResult<Json<Value>> {
    let g = group(&app, &id)?;
    dev.did(format!("read the quantization of {}", g.id));
    if g.info.decision {
        return Err(ApiError::unsupported("this model is not a GGUF file"));
    }
    let out = tokio::task::spawn_blocking(move || gguf::report(&g.path, q.all == Some(1))).await;
    Ok(Json(out.map_err(|e| ApiError::internal(e.to_string()))??))
}

async fn load(State(app): State<Arc<App>>, Path(id): Path<String>, dev: Developer) -> ApiResult<Json<Value>> {
    let g = group(&app, &id)?;
    dev.did(format!("loaded {}", g.id));
    app.pool.load_all(&g).await?;
    Ok(Json(crate::openai::model_json(&g)))
}

async fn unload(State(app): State<Arc<App>>, Path(id): Path<String>, dev: Developer) -> ApiResult<Json<Value>> {
    let g = group(&app, &id)?;
    dev.did(format!("unloaded {}", g.id));
    app.pool.unload(&g).await?;
    Ok(Json(crate::openai::model_json(&g)))
}

async fn profile(_dev: Developer) -> ApiResult<Json<Value>> {
    let text = desireeia::profile_dump()?;
    Ok(Json(json!({ "profile": text })))
}

async fn profile_reset(dev: Developer) -> ApiResult<StatusCode> {
    dev.did("reset the profile");
    desireeia::profile_reset()?;
    Ok(StatusCode::NO_CONTENT)
}

/// Every setting can be changed here but these: where the server listens, which files of the machine it reads,
/// and where the searches of its users go.
const NOT_TUNABLE: [&str; 6] = ["host", "port", "model", "alias", "models_dir", "search_url"];

fn tunable(app: &App) -> Value {
    let mut all = serde_json::to_value(app.settings()).unwrap_or_default();
    if let Some(map) = all.as_object_mut() {
        map.retain(|k, _| !NOT_TUNABLE.contains(&k.as_str()));
    }
    all
}

async fn settings(State(app): State<Arc<App>>, _dev: Developer) -> Json<Value> {
    Json(tunable(&app))
}

fn change_tunable(app: &App, b: &serde_json::Map<String, Value>) -> ApiResult<()> {
    if let Some(k) = b.keys().find(|k| NOT_TUNABLE.contains(&k.as_str())) {
        return Err(ApiError::param(k, format!("'{k}' cannot be changed here")));
    }
    crate::admin::apply_settings(app, b).map(drop)
}

async fn change_settings(State(app): State<Arc<App>>, dev: Developer, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let previous = tunable(&app);
    change_tunable(&app, &b)?;
    dev.did(format!("changed settings: {}", Value::Object(b)));
    Ok(Json(json!({ "previous": previous, "now": tunable(&app) })))
}

fn engines_dir(app: &App) -> PathBuf {
    app.settings().data_dir().join("dev-engines")
}

fn engine_file(app: &App, name: &str) -> ApiResult<PathBuf> {
    let ok = crate::store::safe_component(name) && [".dll", ".so", ".dylib"].iter().any(|e| name.ends_with(e));
    if !ok {
        return Err(ApiError::invalid("an engine build is a .dll, .so or .dylib file name"));
    }
    if !app.settings().tuning_engine_upload {
        return Err(ApiError::forbidden("this server was not started with --dev-tuning-engine-upload"));
    }
    Ok(engines_dir(app).join(name))
}

async fn engines(State(app): State<Arc<App>>, _dev: Developer) -> Json<Value> {
    let list = std::fs::read_dir(engines_dir(&app)).into_iter().flatten().flatten().filter_map(|e| {
        let name = e.file_name().into_string().ok().filter(|n| !n.starts_with('.'))?;
        Some(json!({ "name": name, "bytes": e.metadata().ok()?.len() }))
    });
    Json(json!({ "upload_allowed": app.settings().tuning_engine_upload, "engines": list.collect::<Vec<_>>() }))
}

async fn put_engine(State(app): State<Arc<App>>, Path(name): Path<String>, dev: Developer, body: axum::body::Body) -> ApiResult<Json<Value>> {
    let path = engine_file(&app, &name)?;
    let mut up = crate::store::Incoming::blob(&engines_dir(&app), &name, 1 << 30)?;
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        up.write(&chunk.map_err(|e| ApiError::invalid(e.to_string()))?)?;
    }
    let bytes = up.written();
    let sha256 = up.sha256();
    up.finish(None)?;
    dev.did(format!("uploaded the engine build {name}, {bytes} bytes, sha256 {sha256}"));
    Ok(Json(json!({ "name": name, "bytes": bytes, "sha256": sha256, "stored": path.is_file() })))
}

async fn delete_engine(State(app): State<Arc<App>>, Path(name): Path<String>, dev: Developer) -> ApiResult<StatusCode> {
    let path = engine_file(&app, &name)?;
    std::fs::remove_file(path).map_err(|_| ApiError::not_found("no such engine build"))?;
    dev.did(format!("deleted the engine build {name}"));
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchRequest {
    model: Option<String>,
    /// How many times the whole list is measured, in alternated order, so that a warm machine favours nobody.
    #[serde(default = "one")]
    rounds: usize,
    /// Free the memory of the server first. The people using it wait for the end.
    #[serde(default)]
    unload: bool,
    #[serde(default)]
    variants: Vec<Spec>,
}

fn one() -> usize {
    1
}

async fn start_bench(State(app): State<Arc<App>>, dev: Developer, Body_(b): Body_) -> ApiResult<(StatusCode, Json<Value>)> {
    let request = Value::Object(b);
    let mut r: BenchRequest = serde_json::from_value(request.clone()).map_err(|e| ApiError::invalid(e.to_string()))?;
    if r.variants.is_empty() {
        r.variants.push(Spec::default());
    }
    if r.variants.len() > 16 || !(1..=10).contains(&r.rounds) {
        return Err(ApiError::invalid("at most 16 variants and 10 rounds"));
    }
    let target = app.pool.resolve(r.model.as_deref(), &Identity::default())?;
    if target.group.info.embedding || target.group.info.decision {
        return Err(ApiError::unsupported("only models that write text are measured here"));
    }
    let mut runs = Vec::new();
    for (i, mut v) in r.variants.into_iter().enumerate() {
        v.check()?;
        v.path = std::path::absolute(&target.group.path)?;
        if v.name.is_empty() {
            v.name = format!("variant {}", i + 1);
        }
        let engine = v.engine.as_deref().map(|n| engine_file(&app, n)).transpose()?;
        if engine.as_ref().is_some_and(|e| !e.is_file()) {
            return Err(ApiError::not_found("no such engine build"));
        }
        runs.push((v, engine));
    }
    let id = {
        let mut jobs = lock(&app.tuning.jobs);
        while jobs.len() >= JOBS_KEPT {
            let old = jobs.iter().find(|j| j.1.ended.is_some()).map(|j| *j.0);
            jobs.remove(&old.ok_or_else(|| ApiError::unavailable("too_many_jobs", "too many measurements are waiting"))?);
        }
        let id = jobs.keys().last().map_or(1, |k| k + 1);
        let total = runs.len() * r.rounds;
        jobs.insert(id, Job { state: "waiting", started: unix_now(), ended: None, request, results: Vec::new(), total, task: None });
        id
    };
    dev.did(format!("started measurement {id} on {}", target.id));
    let app2 = app.clone();
    let task = tokio::spawn(async move {
        let one = app2.tuning.one.clone();
        let _one = one.lock().await;
        let set = |f: &dyn Fn(&mut Job)| {
            if let Some(j) = lock(&app2.tuning.jobs).get_mut(&id) {
                f(j);
            }
        };
        set(&|j| j.state = "running");
        if r.unload {
            for g in app2.pool.groups().into_iter().filter(|g| g.loaded() > 0) {
                let _ = app2.pool.unload(&g).await;
            }
        }
        for round in 0..r.rounds {
            for i in 0..runs.len() {
                // Forward, then backward.
                let (spec, engine) = &runs[if round % 2 == 0 { i } else { runs.len() - 1 - i }];
                let mut result = bench::run(spec, engine.clone(), Duration::from_secs(1800)).await;
                result["round"] = json!(round + 1);
                set(&|j| j.results.push(result.clone()));
            }
        }
        set(&|j| (j.state, j.ended, j.task) = ("done", Some(unix_now()), None));
    });
    if let Some(j) = lock(&app.tuning.jobs).get_mut(&id).filter(|j| j.ended.is_none()) {
        j.task = Some(task.abort_handle());
    }
    Ok((StatusCode::ACCEPTED, Json(json!({ "id": id, "state": "waiting", "result": format!("/dev-tuning-engine/jobs/{id}") }))))
}

/// Per variant, the median over its rounds, and each one against the first.
fn summary(results: &[Value]) -> Value {
    let mut names: Vec<&str> = Vec::new();
    for n in results.iter().filter_map(|r| r["name"].as_str()) {
        if !names.contains(&n) {
            names.push(n);
        }
    }
    let middle = |name: &str, f: &dyn Fn(&Value) -> Option<f64>| {
        let mut v: Vec<f64> = results.iter().filter(|r| r["name"] == name).filter_map(f).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let first = results.iter().find(|r| r["error"].is_null());
    let mut base: Option<(Option<f64>, Option<f64>)> = None;
    names
        .iter()
        .map(|n| {
            let read = middle(n, &|r| r["read_tokens_per_second"]["median"].as_f64());
            let write = middle(n, &|r| r["write_tokens_per_second"]["median"].as_f64());
            let b = *base.get_or_insert((read, write));
            let gain = |x: Option<f64>, b: Option<f64>| x.zip(b).filter(|p| p.1 > 0.0).map(|(x, b)| ((x / b - 1.0) * 1000.0).round() / 10.0);
            let mine = results.iter().find(|r| r["name"] == *n);
            json!({
                "name": n, "read": read, "write": write, "read_gain_percent": gain(read, b.0), "write_gain_percent": gain(write, b.1),
                "first_token_ms": middle(n, &|r| r["first_token_ms"]["median"].as_f64()),
                "perplexity": middle(n, &|r| r["quality"]["perplexity"].as_f64()),
                "same_output_as_first": mine.zip(first).map(|(a, b)| a["output_tokens"] == b["output_tokens"] && a["output_tokens"].is_array()),
                "error": mine.map(|r| r["error"].clone()),
            })
        })
        .collect()
}

fn job_json(id: u64, j: &Job, whole: bool) -> Value {
    let mut out = json!({ "id": id, "state": j.state, "started": j.started, "ended": j.ended, "done": j.results.len(), "total": j.total, "summary": summary(&j.results) });
    if whole {
        out["request"] = j.request.clone();
        out["results"] = json!(j.results);
    }
    out
}

async fn jobs(State(app): State<Arc<App>>, _dev: Developer) -> Json<Value> {
    Json(lock(&app.tuning.jobs).iter().map(|(id, j)| job_json(*id, j, false)).collect())
}

async fn job(State(app): State<Arc<App>>, Path(id): Path<u64>, _dev: Developer) -> ApiResult<Json<Value>> {
    let jobs = lock(&app.tuning.jobs);
    jobs.get(&id).map(|j| Json(job_json(id, j, true))).ok_or_else(|| ApiError::not_found("no such measurement"))
}

async fn cancel_job(State(app): State<Arc<App>>, Path(id): Path<u64>, dev: Developer) -> ApiResult<StatusCode> {
    let mut jobs = lock(&app.tuning.jobs);
    let j = jobs.get_mut(&id).ok_or_else(|| ApiError::not_found("no such measurement"))?;
    if let Some(t) = j.task.take() {
        t.abort();
        (j.state, j.ended) = ("cancelled", Some(unix_now()));
        dev.did(format!("stopped measurement {id}"));
    }
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advice_follows_the_figures() {
        let devices = json!([{ "kind": "gpu", "used": true, "name": "A" }, { "kind": "npu", "used": false, "name": "B" }]);
        let copy = json!({ "placement": { "file_mb": 2400, "ssd_mb": 0, "ram_mb": 0, "load_ms": 12000, "backend": "cuda" }, "speculation": { "proposed": 0 } });
        let areas = |s: &Settings, loads, profile: &str| {
            let p = points(s, &devices, &[("m".into(), copy.clone())], &json!([]), loads, profile);
            p.iter().map(|p| p["area"].as_str().unwrap().to_string()).collect::<Vec<_>>()
        };
        assert_eq!(areas(&Settings::default(), 1, ""), ["loading", "speculation", "devices"]);
        let on = Settings { speculation: 8, ..Default::default() };
        assert_eq!(areas(&on, 9, "x f32_fallback=12.50ms(3c)"), ["loading", "speculation", "memory", "kernels", "devices"]);
    }

    #[test]
    fn it_opens_with_its_own_password() {
        let file = |n: u32| std::env::temp_dir().join(format!("desireeia-door-{}-{n}.json", std::process::id()));
        let t = Tuning::load(file(1)).unwrap();
        let password = |t: &Tuning| t.credentials()["password"].as_str().unwrap_or("").to_string();
        let first = password(&t);
        assert!(first.len() == 32 && t.check(USER, &first), "open from the first start");
        assert_ne!(first, password(&Tuning::load(file(2)).unwrap()), "two installations never share a password");
        assert!(!t.check("admin", &first) && !t.check(USER, "") && !t.check(USER, "guess"));
        assert!(!t.status().to_string().contains(&first));
        assert!(Tuning::load(file(1)).unwrap().check(USER, &first), "kept over a restart");
        t.close("test").unwrap();
        assert!(!t.check(USER, &first) && !t.check(USER, "") && !Tuning::load(file(1)).unwrap().check(USER, &first), "closed stays closed");
        t.open(30, "admin").unwrap();
        assert!(!t.check(USER, &first) && t.check(USER, &password(&t)));
        lock(&t.door).until = Some(1);
        assert!(!t.check(USER, &password(&t)), "expired");
        (1..3).for_each(|n| std::fs::remove_file(file(n)).unwrap());
    }

    #[test]
    fn summaries_compare_with_the_first_variant() {
        let r = |n: &str, w: f64, out: i32| json!({ "name": n, "write_tokens_per_second": { "median": w }, "output_tokens": [out] });
        let s = summary(&[r("a", 10.0, 1), r("b", 12.0, 1), r("b", 12.0, 1), r("a", 10.0, 1), r("c", 5.0, 2)]);
        assert_eq!((&s[1]["write_gain_percent"], &s[1]["same_output_as_first"]), (&json!(20.0), &json!(true)));
        assert_eq!((&s[2]["write_gain_percent"], &s[2]["same_output_as_first"]), (&json!(-50.0), &json!(false)));
    }
}
