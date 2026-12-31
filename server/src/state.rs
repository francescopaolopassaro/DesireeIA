// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! What every route shares, and the counters behind `/metrics` and the administration pages.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Value};
use sysinfo::System;

use crate::access::{random_hex, Access, Identity};
use crate::config::Settings;
use crate::gen::Stats;
use crate::pool::Pool;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// A panic in one request must not stop the others.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
struct Requests {
    count: BTreeMap<(String, String, u16), u64>,
    seconds: BTreeMap<(String, String), (f64, u64)>,
}

#[derive(Default)]
pub struct Metrics {
    requests: Mutex<Requests>,
    pub generations: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub tool_calls: AtomicU64,
    /// Finished generations of the last minutes: end, seconds of writing, tokens, first-token wait in ms.
    recent: Mutex<VecDeque<(u64, f64, usize, f64)>>,
}

impl Metrics {
    pub fn request(&self, method: &str, route: &str, status: u16, seconds: f64) {
        let mut r = lock(&self.requests);
        *r.count.entry((method.into(), route.into(), status)).or_default() += 1;
        let s = r.seconds.entry((method.into(), route.into())).or_default();
        *s = (s.0 + seconds, s.1 + 1);
    }

    pub fn generation(&self, s: &Stats) {
        let add = |c: &AtomicU64, n: usize| drop(c.fetch_add(n as u64, Ordering::Relaxed));
        add(&self.generations, 1);
        add(&self.prompt_tokens, s.prompt);
        add(&self.cached_tokens, s.cached);
        add(&self.completion_tokens, s.completion);
        add(&self.tool_calls, usize::from(s.finish == "tool_calls"));
        let mut recent = lock(&self.recent);
        recent.push_back((unix_now(), s.completion_ms / 1000.0, s.completion, s.prompt_ms));
        while recent.len() > 5000 || recent.front().is_some_and(|r| r.0 + 300 < unix_now()) {
            recent.pop_front();
        }
    }

    /// Tokens per second in 60 steps over the last five minutes, spreading each answer over its duration,
    /// and the mean wait for the first token in ms.
    pub fn history(&self) -> (Vec<f64>, Option<f64>) {
        let (now, step) = (unix_now() as f64, 5.0);
        let recent = lock(&self.recent);
        let mut out = vec![0.0; 60];
        for &(end, seconds, tokens, _) in recent.iter() {
            let (seconds, end) = (seconds.max(0.1), end as f64);
            for (i, slot) in out.iter_mut().enumerate() {
                let from = now - 300.0 + i as f64 * step;
                let overlap = (end.min(from + step) - (end - seconds).max(from)).max(0.0);
                *slot += tokens as f64 * overlap / seconds / step;
            }
        }
        let n = recent.len();
        (out, (n > 0).then(|| recent.iter().map(|r| r.3).sum::<f64>() / n as f64))
    }

    pub fn render(&self, pool: &Pool) -> String {
        let mut out = String::new();
        let mut block = |name: &str, kind: &str, help: &str, rows: Vec<String>| {
            out += &format!("# HELP desireeia_{name} {help}\n# TYPE desireeia_{name} {kind}\n");
            rows.iter().for_each(|r| out += &format!("desireeia_{name}{r}\n"));
        };
        let quote = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
        let r = lock(&self.requests);
        let rows = r.count.iter().map(|((m, p, s), n)| format!("{{method=\"{m}\",route=\"{p}\",status=\"{s}\"}} {n}"));
        block("http_requests_total", "counter", "Total HTTP requests handled.", rows.collect());
        let rows = r.seconds.iter().map(|((m, p), v)| format!("{{method=\"{m}\",route=\"{p}\"}} {:.6}", v.0));
        block("http_request_duration_seconds_sum", "counter", "Cumulative request handling time.", rows.collect());
        let rows = r.seconds.iter().map(|((m, p), v)| format!("{{method=\"{m}\",route=\"{p}\"}} {}", v.1));
        block("http_request_duration_seconds_count", "counter", "Request count backing the sum above.", rows.collect());
        for (name, help, v) in [
            ("chat_requests_total", "Completed generations.", &self.generations),
            ("prompt_tokens_total", "Cumulative prompt tokens.", &self.prompt_tokens),
            ("cached_tokens_total", "Prompt tokens served from the cache.", &self.cached_tokens),
            ("completion_tokens_total", "Cumulative completion tokens generated.", &self.completion_tokens),
            ("tool_calls_total", "Answers that called a tool.", &self.tool_calls),
        ] {
            block(name, "counter", help, vec![format!(" {}", v.load(Ordering::Relaxed))]);
        }
        let groups = pool.groups();
        let per_model = |f: &dyn Fn(&crate::pool::Group) -> u64| {
            groups.iter().map(|g| format!("{{model=\"{}\"}} {}", quote(&g.id), f(g))).collect::<Vec<_>>()
        };
        block("model_loaded", "gauge", "Whether a model is loaded.", per_model(&|g| u64::from(g.loaded() > 0)));
        block("model_replicas_busy", "gauge", "Busy replicas per model.", per_model(&|g| g.load().0 as u64));
        block("model_queue", "gauge", "Requests waiting per model.", per_model(&|g| g.load().1 as u64));
        block("prompt_cache_bytes", "gauge", "Memory held by the prompt cache.", per_model(&|g| g.cache().bytes));
        out
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Running {
    pub name: String,
    pub user: String,
    pub web: bool,
    pub model: String,
    pub since: u64,
}

/// The generations running or waiting now.
#[derive(Default)]
pub struct Active {
    next: AtomicU64,
    list: Mutex<BTreeMap<u64, Running>>,
}

pub struct ActiveGuard {
    active: Arc<Active>,
    id: u64,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        lock(&self.active.list).remove(&self.id);
    }
}

impl Active {
    pub fn enter(self: &Arc<Self>, who: &Identity, model: &str) -> ActiveGuard {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let row = Running { name: who.name.clone(), user: who.user.clone(), web: who.web, model: model.into(), since: unix_now() };
        lock(&self.list).insert(id, row);
        ActiveGuard { active: self.clone(), id }
    }
    pub fn list(&self) -> Vec<Running> {
        lock(&self.list).values().cloned().collect()
    }
}

/// Answers of `/v1/responses` kept for `previous_response_id`, oldest dropped first.
#[derive(Default)]
pub struct Responses {
    order: VecDeque<String>,
    items: HashMap<String, StoredResponse>,
}

#[derive(Clone)]
pub struct StoredResponse {
    pub owner: String,
    pub body: Value,
    /// The conversation up to and including the answer, as chat messages.
    pub messages: Vec<Value>,
    pub input: Vec<Value>,
}

impl Responses {
    pub fn put(&mut self, id: String, r: StoredResponse) {
        while self.order.len() >= 1000 {
            if let Some(old) = self.order.pop_front() {
                self.items.remove(&old);
            }
        }
        self.order.push_back(id.clone());
        self.items.insert(id, r);
    }
    pub fn get(&self, id: &str, owner: &str) -> Option<&StoredResponse> {
        self.items.get(id).filter(|r| r.owner == owner)
    }
    pub fn remove(&mut self, id: &str, owner: &str) -> bool {
        if self.get(id, owner).is_none() {
            return false;
        }
        self.order.retain(|o| o != id);
        self.items.remove(id).is_some()
    }
}

pub struct App {
    settings: Arc<RwLock<Settings>>,
    pub access: Access,
    pub pool: Arc<Pool>,
    pub metrics: Metrics,
    pub active: Arc<Active>,
    pub responses: Mutex<Responses>,
    pub system: Mutex<System>,
    pub started: Instant,
    /// Lets the first administrator be created from another computer.
    pub setup_code: String,
}

impl App {
    pub fn new(settings: Settings) -> std::io::Result<Arc<Self>> {
        let access = Access::open(settings.data_dir().join("access.json"), &settings.api_keys)?;
        std::fs::create_dir_all(settings.models_dir())?;
        let settings = Arc::new(RwLock::new(settings));
        Ok(Arc::new(Self {
            pool: Arc::new(Pool::new(settings.clone())),
            settings,
            access,
            metrics: Metrics::default(),
            active: Arc::default(),
            responses: Mutex::default(),
            system: Mutex::new(System::new_all()),
            started: Instant::now(),
            setup_code: random_hex(4),
        }))
    }

    pub fn settings(&self) -> Settings {
        self.settings.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn change_settings(&self, next: Settings) {
        *self.settings.write().unwrap_or_else(|e| e.into_inner()) = next;
    }

    /// The machine and the models on it, read now.
    pub fn machine(&self) -> Value {
        let mut s = lock(&self.system);
        s.refresh_cpu_usage();
        s.refresh_memory();
        let hw = desireeia::detect_hardware().unwrap_or_default();
        let isa: Vec<&str> = [(hw.avx2, "AVX2"), (hw.avx512, "AVX-512"), (hw.neon, "NEON")].iter().filter(|i| i.0).map(|i| i.1).collect();
        let dir = self.settings().models_dir();
        let dir = std::path::absolute(&dir).unwrap_or(dir);
        let disks = sysinfo::Disks::new_with_refreshed_list();
        let disk = disks.iter().filter(|d| dir.starts_with(d.mount_point())).max_by_key(|d| d.mount_point().as_os_str().len());
        json!({
            "cpu_name": s.cpus().first().map(|c| c.brand().trim().to_string()),
            "cpu_threads": hw.cpu_threads,
            "cpu_percent": s.global_cpu_usage(),
            "isa": isa.join(", "),
            "ram_total_mb": s.total_memory() >> 20,
            "ram_used_mb": s.used_memory() >> 20,
            "gpus": hw.gpus.iter().map(|g| json!({
                "name": g.name, "total_mb": g.total_bytes >> 20, "used_mb": g.total_bytes.saturating_sub(g.free_bytes) >> 20,
            })).collect::<Vec<_>>(),
            "disk": disk.map(|d| json!({
                "name": d.mount_point().display().to_string(), "kind": d.kind().to_string(),
                "total_mb": d.total_space() >> 20, "used_mb": (d.total_space() - d.available_space()) >> 20,
            })),
            "engine": desireeia::version().ok(),
            "abi": desireeia::abi_version().ok(),
            "server": VERSION,
            "uptime_s": self.started.elapsed().as_secs(),
        })
    }
}
