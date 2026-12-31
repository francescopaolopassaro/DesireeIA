// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The models in memory and the turns on them. Each model has `parallel` replicas; requests wait in one
//! queue per model, and a free replica goes to whoever has the fewest answers running, so that one busy
//! agent cannot keep everybody else waiting.
//!
//! On a graphics card one model works at a time, whatever the replicas: see `device`, taken before everything else.
//!
//! Locks: `loading` is always taken before a replica's `model`. A generation holds only its own replica.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};

use desireeia::{Backend, CancelHandle, ExecutionPlan, GgufValue, LocalModel, ModelTraits};
use serde::Serialize;
use tokio::sync::oneshot;

use serde_json::{json, Value};

use crate::access::Identity;
use crate::config::Settings;
use crate::error::{ApiError, ApiResult};
use crate::log;
use crate::state::{lock, unix_now};
use crate::store::{self, Variant};

/// What the file says about a model, read without loading it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ModelInfo {
    pub architecture: String,
    pub name: String,
    pub parameters: String,
    pub quantization: String,
    pub trained_context: u64,
    pub layers: u64,
    pub size_bytes: u64,
    pub vision: bool,
    pub tools: bool,
    pub thinking: bool,
    pub embedding: bool,
    pub decision: bool,
}

impl ModelInfo {
    pub fn read(path: &Path) -> Self {
        if path.is_dir() {
            let size_bytes = std::fs::metadata(path.join("model.safetensors")).map_or(0, |m| m.len());
            return Self { architecture: "decision".into(), decision: true, size_bytes, ..Default::default() };
        }
        let meta = desireeia::read_gguf_metadata(path).unwrap_or_default();
        let traits = ModelTraits::read(path).ok();
        let text = |k: &str| match meta.get(k) {
            Some(GgufValue::Text(s)) => s.clone(),
            _ => String::new(),
        };
        let architecture = text("general.architecture");
        let template = text("tokenizer.chat_template");
        let quantization = match meta.get("general.file_type") {
            Some(GgufValue::Int(t)) => file_type(*t).to_string(),
            _ => String::new(),
        };
        Self {
            name: text("general.name"),
            parameters: text("general.size_label"),
            quantization,
            trained_context: traits.as_ref().map_or(0, |t| t.trained_context_length),
            layers: traits.as_ref().map_or(0, |t| t.layer_count),
            size_bytes: store::model_bytes(path),
            vision: meta.keys().any(|k| k.starts_with("clip.vision.")),
            tools: template.contains("tools"),
            thinking: template.contains("<think>"),
            embedding: architecture.contains("bert"),
            decision: false,
            architecture,
        }
    }
}

/// Whether a model has room beside those already in memory, with a margin for its context: on the graphics card when
/// there is one, or else in RAM. A model that only half fits would be slow, and the others would slow it down.
fn fits(bytes: u64, s: &Settings) -> bool {
    let hw = desireeia::detect_hardware().unwrap_or_default();
    let needed = bytes + (bytes / 5).max(1 << 30);
    match hw.gpus.iter().map(|g| g.free_bytes).max() {
        Some(free) if s.backend.as_deref() != Some("cpu") => free >= needed,
        _ => hw.ram_free_mb << 20 >= needed + (2 << 30),
    }
}

fn file_type(t: i64) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        23 => "IQ3_XXS",
        30 => "IQ4_XS",
        32 => "BF16",
        _ => "",
    }
}

/// Where the weights of one loaded replica are. Video memory and RAM are measured around the load;
/// what neither holds is read from the disk when it is needed.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Placement {
    pub backend: String,
    pub file_mb: u64,
    pub gpu_mb: u64,
    pub ram_mb: u64,
    pub ssd_mb: u64,
    /// Everything the load took from the video memory, buffers included.
    pub gpu_total_mb: u64,
    /// The same for each graphics card that holds part of the model.
    pub cards: Vec<Card>,
    pub load_ms: u64,
    pub context: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Card {
    pub index: usize,
    pub name: String,
    pub mb: u64,
}

pub struct Loaded {
    pub model: LocalModel,
    /// Longest prompt plus reply accepted.
    pub context: usize,
}

#[derive(Default)]
struct Replica {
    model: Mutex<Option<Loaded>>,
    /// Kept outside `model` so that it can be read while the replica answers.
    status: Mutex<Status>,
}

#[derive(Clone, Default)]
struct Status {
    placement: Option<Placement>,
    cache: desireeia::PrefixCacheInfo,
    speculation: desireeia::SpeculationInfo,
    memory: desireeia::MemoryBreakdown,
    plan: Option<ExecutionPlan>,
    /// The last conversation served, whose K/V are still there.
    affinity: String,
}

struct Waiter {
    owner: String,
    affinity: String,
    send: oneshot::Sender<Lease>,
}

#[derive(Default)]
struct Turns {
    free: Vec<usize>,
    waiting: Vec<Waiter>,
    running: HashMap<String, usize>,
    /// When each owner last got a turn; breaks ties.
    served: HashMap<String, u64>,
    clock: u64,
}

pub struct Group {
    pub id: String,
    pub path: PathBuf,
    pub info: ModelInfo,
    replicas: Vec<Replica>,
    turns: Mutex<Turns>,
    loading: AtomicBool,
    last_used: AtomicU64,
    error: Mutex<Option<String>>,
}

/// The right to use one replica; dropping it passes the turn on.
pub struct Lease {
    group: Arc<Group>,
    replica: usize,
    owner: String,
    armed: bool,
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.armed {
            Group::release(&self.group, self.replica, &self.owner);
        }
    }
}

impl Group {
    fn new(id: String, path: PathBuf, parallel: usize) -> Self {
        Self {
            info: ModelInfo::read(&path),
            id,
            path,
            replicas: (0..parallel).map(|_| Replica::default()).collect(),
            turns: Mutex::new(Turns { free: (0..parallel).rev().collect(), ..Default::default() }),
            loading: AtomicBool::new(false),
            last_used: AtomicU64::new(0),
            error: Mutex::new(None),
        }
    }

    pub fn state(&self) -> &'static str {
        if self.loading.load(Ordering::Relaxed) {
            "loading"
        } else if self.loaded() > 0 {
            "loaded"
        } else if lock(&self.error).is_some() {
            "error"
        } else {
            "unloaded"
        }
    }

    pub fn error(&self) -> Option<String> {
        lock(&self.error).clone()
    }
    pub fn loaded(&self) -> usize {
        self.replicas.iter().filter(|r| lock(&r.status).placement.is_some()).count()
    }
    pub fn replicas(&self) -> usize {
        self.replicas.len()
    }
    pub fn placements(&self) -> Vec<Placement> {
        self.replicas.iter().filter_map(|r| lock(&r.status).placement.clone()).collect()
    }
    /// What the engine is doing with each loaded copy, as of its last answer.
    pub fn inference(&self) -> Vec<Value> {
        let copies = self.replicas.iter().map(|r| lock(&r.status).clone());
        let loaded = copies.filter_map(|s| {
            let p = s.plan?;
            let (d, m) = (s.speculation, s.memory);
            Some(json!({
                "placement": s.placement,
                "plan": {
                    "backend": format!("{:?}", p.backend), "format": format!("{:?}", p.format), "threads": p.thread_count, "ram_budget_mb": p.ram_budget_mb,
                    "kv_compression": p.kv_compression, "dense_quantization": format!("{:?}", p.dense_quantization), "expert_quantization": format!("{:?}", p.expert_quantization),
                    "expert_cache": p.expert_cache_size, "expert_prefetch": p.expert_prefetch, "prefetch_depth": p.prefetch_depth, "batch_union": p.batch_union,
                    "dual_ssd": p.dual_ssd, "ssd_tier": format!("{:?}", p.ssd_tier), "ssd_tier_cache_mb": p.ssd_tier_cache_mb,
                },
                "memory": { "device": m.device, "video_free_mb": m.video_free_mb, "video_used_mb": m.video_used_mb, "weights_mb": m.weights_mb, "kv_reserved_mb": m.kv_reserved_mb,
                            "reserved_positions": m.reserved_positions, "kv_bytes_per_token": m.kv_bytes_per_token },
                "speculation": { "rounds": d.rounds, "proposed": d.proposed, "accepted": d.accepted, "accepted_percent": (d.proposed > 0).then(|| d.accepted * 100 / d.proposed) },
                "prompt_cache": { "bytes": s.cache.bytes, "entries": s.cache.entries, "hits": s.cache.hits, "restored_tokens": s.cache.restored_tokens },
            }))
        });
        loaded.collect()
    }

    pub fn cache(&self) -> desireeia::PrefixCacheInfo {
        self.replicas.iter().fold(Default::default(), |mut sum: desireeia::PrefixCacheInfo, r| {
            let c = lock(&r.status).cache;
            sum.bytes += c.bytes;
            sum.entries += c.entries;
            sum.hits += c.hits;
            sum.restored_tokens += c.restored_tokens;
            sum
        })
    }
    pub fn last_used(&self) -> u64 {
        self.last_used.load(Ordering::Relaxed)
    }
    /// Answers running and requests waiting.
    pub fn load(&self) -> (usize, usize) {
        let t = lock(&self.turns);
        (self.replicas.len() - t.free.len(), t.waiting.len())
    }

    async fn turn(self: &Arc<Self>, owner: &str, affinity: &str, max_queue: usize) -> ApiResult<Lease> {
        let receive = {
            let mut t = lock(&self.turns);
            // The replica that already holds this conversation; otherwise one that holds none.
            let fits = |r: &usize, a: &str| lock(&self.replicas[*r].status).affinity == a;
            let best = t.free.iter().position(|r| !affinity.is_empty() && fits(r, affinity));
            let best = best.or_else(|| t.free.iter().position(|r| fits(r, ""))).or(t.free.len().checked_sub(1));
            if let Some(i) = best {
                let replica = t.free.remove(i);
                t.start(owner);
                return Ok(Lease { group: self.clone(), replica, owner: owner.into(), armed: true });
            }
            t.waiting.retain(|w| !w.send.is_closed());
            if t.waiting.len() >= max_queue {
                return Err(ApiError::unavailable("queue_full", format!("the queue of {:?} is full, try again shortly", self.id)));
            }
            let (send, receive) = oneshot::channel();
            t.waiting.push(Waiter { owner: owner.into(), affinity: affinity.into(), send });
            receive
        };
        receive.await.map_err(|_| ApiError::unavailable("model_unloaded", "the model was removed while waiting"))
    }

    fn release(group: &Arc<Self>, replica: usize, owner: &str) {
        let mut t = lock(&group.turns);
        if let Some(n) = t.running.get_mut(owner) {
            *n -= 1;
            if *n == 0 {
                t.running.remove(owner);
            }
        }
        loop {
            t.waiting.retain(|w| !w.send.is_closed());
            let warm = lock(&group.replicas[replica].status).affinity.clone();
            let next = (0..t.waiting.len()).min_by_key(|&i| {
                let w = &t.waiting[i];
                let running = t.running.get(&w.owner).copied().unwrap_or(0);
                (running, t.served.get(&w.owner).copied().unwrap_or(0), w.affinity != warm, i)
            });
            let Some(i) = next else {
                t.free.push(replica);
                t.served.clear();
                return;
            };
            let w = t.waiting.remove(i);
            t.start(&w.owner);
            let lease = Lease { group: group.clone(), replica, owner: w.owner, armed: true };
            match w.send.send(lease) {
                Ok(()) => return,
                Err(mut lease) => {
                    // It gave up in this very moment: the replica is still ours, serve the next one.
                    lease.armed = false;
                    if let Some(n) = t.running.get_mut(&lease.owner) {
                        *n -= 1;
                    }
                }
            }
        }
    }
}

impl Turns {
    fn start(&mut self, owner: &str) {
        self.clock += 1;
        *self.running.entry(owner.into()).or_default() += 1;
        self.served.insert(owner.into(), self.clock);
    }
}

/// Stops a generation from outside, whether it is waiting, reading the prompt or writing.
#[derive(Clone, Default)]
pub struct Cancel(Arc<(AtomicBool, Mutex<Option<CancelHandle>>)>);

impl Cancel {
    pub fn cancel(&self) {
        self.0 .0.store(true, Ordering::Relaxed);
        if let Some(h) = lock(&self.0 .1).as_ref() {
            h.cancel();
        }
    }
    pub fn is_cancelled(&self) -> bool {
        self.0 .0.load(Ordering::Relaxed)
    }
    fn set(&self, h: Option<CancelHandle>) {
        *lock(&self.0 .1) = h;
    }
}

/// Cancels when the client goes away and the handler is dropped.
pub struct CancelOnDrop(pub Cancel);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// A model name resolved to its file and, for a saved variant, its defaults.
#[derive(Clone)]
pub struct Target {
    pub id: String,
    pub group: Arc<Group>,
    pub variant: Option<Variant>,
}

pub struct Pool {
    settings: Arc<RwLock<Settings>>,
    groups: RwLock<Vec<Arc<Group>>>,
    variants: RwLock<Vec<(String, Variant)>>,
    loading: Mutex<()>,
    /// The engine shares buffers between the models on a graphics card: there one job at a time, in order of arrival.
    /// On the processor any number of them (readers).
    device: Arc<tokio::sync::RwLock<()>>,
    pub loads: AtomicUsize,
}

fn model_id(name: &str) -> &str {
    name.rsplit_once('.').filter(|(_, ext)| ["gguf", "safetensors"].contains(&ext.to_ascii_lowercase().as_str())).map_or(name, |p| p.0)
}

fn backend_of(s: &Settings) -> Backend {
    match s.backend.as_deref() {
        Some("cpu") => Backend::Cpu,
        // The engine reaches Radeon cards through the same backend as the others.
        Some("cuda" | "hip") => Backend::Cuda,
        Some("metal") => Backend::Metal,
        Some("vulkan") => Backend::Vulkan,
        Some("intel") => Backend::Intel,
        Some("axelera") => Backend::Axelera,
        _ if s.n_gpu_layers == Some(0) => Backend::Cpu,
        _ => Backend::Unconfigured,
    }
}

/// Memory in use on each graphics card the engine sees.
fn video_by_card() -> Vec<(String, u64)> {
    let cards = desireeia::gpus().unwrap_or_default();
    cards.into_iter().map(|g| (g.name, g.total_bytes.saturating_sub(g.free_bytes) >> 20)).collect()
}

/// Held while a model works or is loaded.
enum Turn {
    #[allow(dead_code)]
    Alone(tokio::sync::OwnedRwLockWriteGuard<()>),
    #[allow(dead_code)]
    Together(tokio::sync::OwnedRwLockReadGuard<()>),
}

fn on_processor(s: &Settings) -> bool {
    static CARDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cards = || desireeia::detect_hardware().map_or(true, |h| !h.gpus.is_empty() || h.metal || h.vulkan || h.intel_gpu_count > 0 || h.axelera_device_count > 0);
    matches!(backend_of(s), Backend::Cpu) || !*CARDS.get_or_init(cards)
}

fn used_video_mb() -> u64 {
    desireeia::gpus().map_or(0, |g| g.iter().map(|g| g.total_bytes.saturating_sub(g.free_bytes)).sum::<u64>() >> 20)
}

pub fn process_mb() -> u64 {
    let Ok(pid) = sysinfo::get_current_pid() else { return 0 };
    let mut s = sysinfo::System::new();
    s.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), false);
    s.process(pid).map_or(0, |p| p.memory() >> 20)
}

impl Pool {
    pub fn new(settings: Arc<RwLock<Settings>>) -> Self {
        let pool = Self {
            settings,
            groups: RwLock::default(),
            variants: RwLock::default(),
            loading: Mutex::new(()),
            device: Arc::default(),
            loads: AtomicUsize::new(0),
        };
        pool.refresh(false);
        pool
    }

    async fn device(&self) -> Turn {
        if on_processor(&self.settings()) {
            Turn::Together(self.device.clone().read_owned().await)
        } else {
            Turn::Alone(self.device.clone().write_owned().await)
        }
    }

    /// New replicas for every model; the old ones leave the memory as soon as nobody is answering, before the new are loaded.
    pub fn start_again(self: &Arc<Self>) {
        let old = self.groups();
        self.refresh(true);
        let pool = self.clone();
        tokio::spawn(async move {
            let device = pool.device.clone().write_owned().await;
            let _ = tokio::task::spawn_blocking(move || {
                for g in old {
                    pool.try_unload(&g);
                }
                drop(device);
            })
            .await;
        });
    }

    /// The same without waiting for more than `limit`, for work that is not a request.
    fn device_within(&self, limit: Duration) -> Option<Turn> {
        let start = Instant::now();
        loop {
            if let Ok(g) = self.device.clone().try_write_owned() {
                return Some(Turn::Alone(g));
            }
            if start.elapsed() >= limit {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn settings(&self) -> Settings {
        self.settings.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn groups(&self) -> Vec<Arc<Group>> {
        self.groups.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
    pub fn variants(&self) -> Vec<(String, Variant)> {
        self.variants.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Reads the models folder again. Models still there keep running, unless `restart` asks for new replicas.
    pub fn refresh(&self, restart: bool) {
        let s = self.settings();
        let mut found: Vec<(String, PathBuf)> = Vec::new();
        if let Some(m) = &s.model {
            let path = if Path::new(m).exists() { PathBuf::from(m) } else { s.models_dir().join(m) };
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            found.push((s.alias.clone().unwrap_or_else(|| model_id(&name).to_string()), path));
        } else {
            // The engine opens the other parts of a split model from the first one.
            let whole = |n: &str| crate::pull::part(n).is_none_or(|p| p.1 == 1);
            for f in store::list(&s.models_dir()).into_iter().filter(|f| f.valid && f.format != "safetensors" && whole(&f.name)) {
                found.push((model_id(&f.name).to_string(), s.models_dir().join(&f.name)));
            }
        }
        let old = if restart { Vec::new() } else { self.groups() };
        let next = found
            .into_iter()
            .map(|(id, path)| {
                old.iter().find(|g| g.id == id && g.path == path).cloned().unwrap_or_else(|| Arc::new(Group::new(id, path, s.parallel)))
            })
            .collect();
        *self.groups.write().unwrap_or_else(|e| e.into_inner()) = next;
        *self.variants.write().unwrap_or_else(|e| e.into_inner()) = store::variants(&s.models_dir());
    }

    /// Finds a model by name; without one, a model already in memory, or the first.
    pub fn resolve(&self, name: Option<&str>, who: &Identity) -> ApiResult<Target> {
        let groups = self.groups();
        let allowed: Vec<_> = groups.iter().filter(|g| who.allows(&g.id)).collect();
        let Some(name) = name.map(str::trim).filter(|n| !n.is_empty() && *n != "default") else {
            let chat = |g: &&&Arc<Group>| !g.info.embedding && !g.info.decision;
            let g = allowed.iter().filter(chat).max_by_key(|g| (g.loaded() > 0, g.last_used()));
            let g = g.or(allowed.first()).ok_or_else(|| ApiError::unavailable("no_model", "no model is installed: add one to the models folder"))?;
            return Ok(Target { id: g.id.clone(), group: (*g).clone(), variant: None });
        };
        let short = name.strip_suffix(":latest").unwrap_or(name);
        let find = |id: &str| {
            let id = model_id(id);
            groups.iter().find(|g| g.id == id).or_else(|| groups.iter().find(|g| g.id.eq_ignore_ascii_case(id))).cloned()
        };
        let variant = self.variants().into_iter().find(|v| v.0.eq_ignore_ascii_case(short));
        let base = variant.as_ref().map_or(short, |v| &v.1.from);
        let group = find(base)
            .filter(|g| who.allows(&g.id) || variant.as_ref().is_some_and(|v| who.allows(&v.0)))
            .ok_or_else(|| ApiError::new(404, "invalid_request_error", "model_not_found", format!("model {name:?} not found")).with("model"))?;
        Ok(match variant {
            Some((id, v)) => Target { id, group, variant: Some(v) },
            None => Target { id: group.id.clone(), group, variant: None },
        })
    }

    /// Waits for a turn on the model and runs `work` with it, loading it first when needed.
    /// `affinity` names the conversation: it prefers the replica that still remembers it.
    pub async fn run<T: Send + 'static>(
        self: &Arc<Self>,
        group: &Arc<Group>,
        owner: &str,
        affinity: &str,
        cancel: &Cancel,
        work: impl FnOnce(&mut Loaded) -> ApiResult<T> + Send + 'static,
    ) -> ApiResult<T> {
        let lease = group.turn(owner, affinity, self.settings().max_queue).await?;
        let device = self.device().await;
        let (pool, cancel, affinity) = (self.clone(), cancel.clone(), affinity.to_string());
        tokio::task::spawn_blocking(move || {
            let gone = || ApiError::new(499, "cancelled", "cancelled", "the request was cancelled");
            if cancel.is_cancelled() {
                return Err(gone());
            }
            let group = lease.group.clone();
            let replica = &group.replicas[lease.replica];
            let mut slot = pool.ready(&group, lease.replica)?;
            let loaded = slot.as_mut().expect("ready() loads the model");
            group.last_used.store(unix_now(), Ordering::Relaxed);
            cancel.set(Some(loaded.model.cancel_handle()));
            let result = if cancel.is_cancelled() { Err(gone()) } else { work(loaded) };
            cancel.set(None);
            let mut status = lock(&replica.status);
            status.cache = loaded.model.prefix_cache_info().unwrap_or_default();
            status.speculation = loaded.model.speculation_info().unwrap_or_default();
            status.memory = loaded.model.memory_breakdown();
            status.affinity = affinity;
            drop(status);
            drop(slot);
            drop(lease);
            drop(group);
            drop(device);
            result
        })
        .await
        .map_err(|e| ApiError::internal(format!("the generation stopped: {e}")))?
    }

    /// Loads every replica of a model.
    pub async fn load_all(self: &Arc<Self>, group: &Arc<Group>) -> ApiResult<()> {
        let (pool, group) = (self.clone(), group.clone());
        let device = self.device().await;
        tokio::task::spawn_blocking(move || {
            let _device = device;
            (0..group.replicas.len()).try_for_each(|r| pool.ready(&group, r).map(drop))
        })
            .await
            .map_err(|e| ApiError::internal(e.to_string()))?
    }

    fn ready<'a>(&self, group: &'a Arc<Group>, replica: usize) -> ApiResult<MutexGuard<'a, Option<Loaded>>> {
        let slot = &group.replicas[replica].model;
        let guard = lock(slot);
        if guard.is_some() {
            return Ok(guard);
        }
        drop(guard);
        let _one_at_a_time = lock(&self.loading);
        let mut guard = lock(slot);
        if guard.is_none() {
            let s = self.settings();
            self.make_room(group, &s);
            group.loading.store(true, Ordering::Relaxed);
            let result = self.load(group, &s);
            group.loading.store(false, Ordering::Relaxed);
            match result {
                Ok((loaded, placement)) => {
                    *lock(&group.error) = None;
                    *lock(&group.replicas[replica].status) =
                        Status { placement: Some(placement), plan: Some(loaded.model.plan().clone()), memory: loaded.model.memory_breakdown(), ..Default::default() };
                    *guard = Some(loaded);
                }
                Err(e) => {
                    log::warning(format!("{} could not be loaded: {}", group.id, e.message));
                    *lock(&group.error) = Some(e.message.clone());
                    return Err(e);
                }
            }
        }
        Ok(guard)
    }

    /// Unloads the least recently used models until one more fits: in `models_max`, or in memory when that is 0.
    /// Runs under `loading`.
    fn make_room(&self, wanted: &Arc<Group>, s: &Settings) {
        if wanted.loaded() > 0 {
            return;
        }
        loop {
            let mut others: Vec<_> = self.groups().into_iter().filter(|g| !Arc::ptr_eq(g, wanted) && g.loaded() > 0).collect();
            let room = if s.models_max > 0 { others.len() < s.models_max } else { others.is_empty() || fits(wanted.info.size_bytes, s) };
            if room {
                return;
            }
            others.sort_by_key(|g| g.last_used());
            if !others.iter().any(|g| self.try_unload(g)) {
                std::thread::sleep(Duration::from_millis(50)); // all of them are answering
            }
        }
    }

    /// Unloads the replicas that are not answering; true when none is left.
    fn try_unload(&self, group: &Group) -> bool {
        for r in &group.replicas {
            let Ok(mut slot) = r.model.try_lock() else { continue };
            if let Some(mut loaded) = slot.take() {
                self.save_cache(group, &mut loaded);
                drop(loaded);
                *lock(&r.status) = Status::default();
            }
        }
        let empty = group.loaded() == 0;
        if empty {
            log::info(format!("{} unloaded", group.id));
        }
        empty
    }

    pub async fn unload(self: &Arc<Self>, group: &Arc<Group>) -> ApiResult<()> {
        let (pool, group) = (self.clone(), group.clone());
        let done = tokio::task::spawn_blocking(move || {
            let until = Instant::now() + Duration::from_secs(30);
            let Some(_device) = pool.device_within(Duration::from_secs(30)) else { return false };
            while !pool.try_unload(&group) {
                if Instant::now() > until {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            true
        });
        if done.await.unwrap_or(false) {
            return Ok(());
        }
        Err(ApiError::new(409, "conflict_error", "model_busy", "the model is still answering, try again later"))
    }

    pub fn unload_idle(&self) {
        let idle = self.settings().sleep_idle_seconds;
        for g in self.groups() {
            if idle > 0 && g.loaded() > 0 && g.load() == (0, 0) && unix_now() > g.last_used() + idle {
                // Somebody is using the device: next time.
                if let Some(_device) = self.device_within(Duration::ZERO) {
                    self.try_unload(&g);
                }
            }
        }
    }

    /// Unloads everything that is not answering, saving the prompt caches.
    pub fn close(&self) {
        let Some(_device) = self.device_within(Duration::from_secs(5)) else { return };
        for g in self.groups() {
            self.try_unload(&g);
        }
    }

    fn cache_dir(&self, group: &Group) -> PathBuf {
        self.settings().data_dir().join("prompt-cache").join(group.id.replace(|c: char| !c.is_alphanumeric() && !"._-".contains(c), "_"))
    }

    fn save_cache(&self, group: &Group, loaded: &mut Loaded) {
        if self.settings().prompt_cache_disk && loaded.model.prefix_cache_info().is_ok_and(|i| i.entries > 0) {
            if let Err(e) = loaded.model.save_prefix_cache(self.cache_dir(group)) {
                log::warning(format!("prompt cache of {} not saved: {e}", group.id));
            }
        }
    }

    pub fn clear_cache(&self) -> ApiResult<()> {
        let s = self.settings();
        let busy = || ApiError::new(409, "conflict_error", "model_busy", "a model is still answering, try again later");
        let _device = self.device_within(Duration::from_secs(20)).ok_or_else(busy)?;
        for g in self.groups() {
            for r in &g.replicas {
                if let Some(loaded) = lock(&r.model).as_mut() {
                    let _ = loaded.model.set_prefix_cache(0, 64);
                    loaded.model.reset_session()?;
                    let _ = loaded.model.set_prefix_cache(s.prompt_cache_mb << 20, 64);
                    let mut status = lock(&r.status);
                    status.cache = Default::default();
                    status.affinity.clear();
                }
            }
        }
        match std::fs::remove_dir_all(s.data_dir().join("prompt-cache")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    fn load(&self, group: &Group, s: &Settings) -> ApiResult<(Loaded, Placement)> {
        log::info(format!("loading {}", group.id));
        let start = Instant::now();
        let wanted = ExecutionPlan {
            backend: backend_of(s),
            thread_count: s.threads.unwrap_or_else(|| ExecutionPlan::default().thread_count),
            ram_budget_mb: s.ram_budget_mb,
            ..Default::default()
        };
        let auto = if group.info.decision { None } else { desireeia::auto_configure(&group.path, Some(&wanted)).ok() };
        let plan = match &auto {
            Some(a) => a.plan.clone(),
            None => desireeia::build_plan(Some(&group.path), Some(&wanted))?,
        };
        let (video, ram, cards) = (used_video_mb(), process_mb(), video_by_card());
        let id = group.id.clone();
        let mut model = LocalModel::load_with_logger(&group.path, &plan, move |line| log::engine(&id, line))?;
        if !group.info.embedding && !group.info.decision {
            // Weights reach the device with the first use: measuring before it would miss them.
            model.warmup()?;
            if s.prompt_cache_mb > 0 && model.set_prefix_cache(s.prompt_cache_mb << 20, 64).is_ok() && s.prompt_cache_disk {
                let _ = model.load_prefix_cache(self.cache_dir(group));
            }
            if s.speculation > 0 {
                let _ = model.set_speculation(s.speculation);
            }
        }
        let gpu_total = used_video_mb().saturating_sub(video);
        let ram = process_mb().saturating_sub(ram);
        let file = group.info.size_bytes >> 20;
        let gpu = gpu_total.min(file);
        let ram = ram.min(file - gpu);
        let trained = model.trained_context_length() as usize;
        let fits = auto.as_ref().map_or(0, |a| a.max_context_size as usize);
        let context = [s.context_size, trained, fits].into_iter().filter(|&n| n > 0).min().unwrap_or(16_384);
        let placement = Placement {
            backend: format!("{:?}", plan.backend).to_lowercase(),
            file_mb: file,
            gpu_mb: gpu,
            ram_mb: ram,
            ssd_mb: file - gpu - ram,
            gpu_total_mb: gpu_total,
            // A few MB are only the driver waking a card up.
            cards: std::iter::zip(video_by_card(), cards)
                .enumerate()
                .map(|(index, ((name, now), (_, before)))| Card { index, name, mb: now.saturating_sub(before) })
                .filter(|c| c.mb >= 64)
                .collect(),
            load_ms: start.elapsed().as_millis() as u64,
            context: context as u64,
        };
        self.loads.fetch_add(1, Ordering::Relaxed);
        log::info(format!(
            "{} ready in {:.1} s on {}: {} MB on the GPU, {} MB in RAM, {} MB on disk, context {context}",
            group.id,
            start.elapsed().as_secs_f32(),
            placement.backend,
            placement.gpu_mb,
            placement.ram_mb,
            placement.ssd_mb
        ));
        Ok((Loaded { model, context }, placement))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(parallel: usize) -> Arc<Group> {
        Arc::new(Group::new("m".into(), PathBuf::from("missing.gguf"), parallel))
    }

    #[tokio::test]
    async fn a_flood_from_one_owner_does_not_block_the_others() {
        let g = group(1);
        let first = g.turn("agent", "", 100).await.unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        for owner in ["agent", "agent", "agent", "sara", "marco"] {
            let (g2, tx) = (g.clone(), tx.clone());
            tokio::spawn(async move {
                let lease = g2.turn(owner, "", 100).await.unwrap();
                tx.send(owner).unwrap();
                drop(lease);
            });
            tokio::task::yield_now().await;
        }
        while g.load().1 < 5 {
            tokio::task::yield_now().await;
        }
        drop(first);
        let mut order = Vec::new();
        for _ in 0..5 {
            order.push(rx.recv().await.unwrap());
        }
        assert_eq!(order, ["sara", "marco", "agent", "agent", "agent"]);
        assert_eq!(g.load(), (0, 0));
    }

    #[tokio::test]
    async fn the_queue_is_bounded_and_forgets_who_left() {
        let g = group(1);
        let lease = g.turn("a", "", 1).await.unwrap();
        let g2 = g.clone();
        let waiting = tokio::spawn(async move { g2.turn("b", "", 1).await.map(drop) });
        while g.load().1 == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(g.turn("c", "", 1).await.err().unwrap().status, 503);
        waiting.abort();
        let _ = waiting.await;
        drop(lease);
        assert_eq!(g.load(), (0, 0), "the turn is not lost with the client that left");
    }

    #[tokio::test]
    async fn a_conversation_returns_to_its_replica() {
        let g = group(3);
        lock(&g.replicas[1].status).affinity = "chat-7".into();
        assert_eq!(g.turn("a", "chat-7", 1).await.unwrap().replica, 1);
        assert_ne!(g.turn("a", "chat-8", 1).await.unwrap().replica, 1, "another chat takes an empty replica");
    }
}
