// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The administration pages' own API, under `/admin/api`. Every route needs an administrator.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post, put};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::access::{check_password_rules, hash_password, Access, Key, Role, User};
use crate::error::{ApiError, ApiResult};
use crate::http::{Admin, Body_};
use crate::pool::Group;
use crate::update::Updates;
use crate::state::{lock, unix_now, App};
use crate::{log, openai, pull, store};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/admin/api/state", get(state))
        .route("/admin/api/logs", get(logs))
        .route("/admin/api/users", get(users).post(create_user))
        .route("/admin/api/users/{id}", put(update_user).delete(delete_user))
        .route("/admin/api/keys", get(keys).post(create_key))
        .route("/admin/api/keys/{id}", put(update_key).delete(delete_key))
        .route("/admin/api/settings", get(settings).patch(change_settings))
        .route("/admin/api/models/catalog", get(catalog))
        .route("/admin/api/models/pull", post(start_pull))
        .route("/admin/api/models/pull/{id}", delete(stop_pull))
        .route("/admin/api/models/file/{name}", put(upload))
        .route("/admin/api/models/{id}", delete(delete_model))
        .route("/admin/api/models/{id}/load", post(load))
        .route("/admin/api/models/{id}/unload", post(unload))
        .route("/admin/api/updates", post(update))
        .route("/admin/api/cache", delete(clear_cache))
        .route("/admin/api/tuning/shell", post(allow_shell))
        .route("/admin/api/tuning", get(tuning).post(open_tuning).delete(close_tuning))
}

pub fn cache_json(g: &Group) -> Value {
    let c = g.cache();
    json!({ "bytes": c.bytes, "entries": c.entries, "hits": c.hits, "restored_tokens": c.restored_tokens })
}

async fn state(State(app): State<Arc<App>>, _a: Admin) -> ApiResult<Json<Value>> {
    let app2 = app.clone();
    let machine = tokio::task::spawn_blocking(move || app2.machine()).await.map_err(|e| ApiError::internal(e.to_string()))?;
    let (speed, first) = app.metrics.history();
    let (writing, pace) = app.metrics.pace();
    let groups = app.pool.groups();
    let models = groups.iter().map(|g| {
        let mut m = openai::model_json(g)["meta"].take();
        let (busy, waiting) = g.load();
        m["id"] = json!(g.id);
        m["busy"] = json!(busy);
        m["waiting"] = json!(waiting);
        m["replicas"] = json!(g.replicas());
        m["cache"] = cache_json(g);
        m["last_used"] = json!(g.last_used());
        m
    });
    let count = |c: &AtomicU64| c.load(Ordering::Relaxed);
    Ok(Json(json!({
        "machine": machine, "now": unix_now(), "speed": speed, "writing": writing, "pace": pace, "first_token_ms": first, "network": app.metrics.network.report(12), "models": models.collect::<Vec<_>>(),
        "running": app.active.list(), "tuning": app.tuning.status(), "tuning_allowed": app.settings().allow_tuning,
        "secure": app.secure, "updates": app.updates.status(), "versions": app.updates.versions(), "pulls": app.pulls.list(),
        "tokens": { "generations": count(&app.metrics.generations), "prompt": count(&app.metrics.prompt_tokens),
                    "cached": count(&app.metrics.cached_tokens), "completion": count(&app.metrics.completion_tokens) },
    })))
}

#[derive(Deserialize)]
struct LogQuery {
    source: Option<String>,
    last: Option<usize>,
}

async fn logs(Query(q): Query<LogQuery>, _a: Admin) -> Json<Value> {
    Json(json!(log::lines(q.source.as_deref().filter(|s| !s.is_empty()), q.last.unwrap_or(500))))
}

// ---- users and keys ------------------------------------------------------------

fn user_json(access: &Access, u: &User) -> Value {
    json!({ "id": u.id, "login": u.login, "name": u.name, "group": u.group, "role": u.role, "web": u.web, "api": u.api, "agent": u.agent,
            "daily_tokens": u.daily_tokens, "models": u.models, "created": u.created, "last_seen": u.last_seen, "usage": access.usage(&u.id) })
}

fn key_json(access: &Access, k: &Key) -> Value {
    json!({ "id": k.id, "name": k.name, "user": k.user, "role": k.role, "hint": k.hint, "enabled": k.enabled, "models": k.models, "rate": k.rate,
            "daily_tokens": k.daily_tokens, "created": k.created, "expires": k.expires, "last_seen": k.last_seen, "usage": access.usage(&k.id) })
}

async fn users(State(app): State<Arc<App>>, _a: Admin) -> Json<Value> {
    Json(app.access.users().iter().map(|u| user_json(&app.access, u)).collect())
}

async fn keys(State(app): State<Arc<App>>, _a: Admin) -> Json<Value> {
    Json(app.access.keys().iter().map(|k| key_json(&app.access, k)).collect())
}

/// The value of a field when it is there, with the type its place has.
fn take<T: serde::de::DeserializeOwned>(b: &Map<String, Value>, key: &str, into: &mut T) -> ApiResult<()> {
    if let Some(v) = b.get(key) {
        *into = serde_json::from_value(v.clone()).map_err(|_| ApiError::param(key, format!("field '{key}' has the wrong type")))?;
    }
    Ok(())
}

async fn fill_user(b: &Map<String, Value>, u: &mut User) -> ApiResult<()> {
    take(b, "login", &mut u.login)?;
    take(b, "name", &mut u.name)?;
    take(b, "group", &mut u.group)?;
    take(b, "role", &mut u.role)?;
    take(b, "web", &mut u.web)?;
    take(b, "api", &mut u.api)?;
    take(b, "agent", &mut u.agent)?;
    take(b, "daily_tokens", &mut u.daily_tokens)?;
    take(b, "models", &mut u.models)?;
    let mut password = String::new();
    take(b, "password", &mut password)?;
    if !password.is_empty() {
        check_password_rules(&password)?;
        u.password = tokio::task::spawn_blocking(move || hash_password(&password)).await.map_err(|e| ApiError::internal(e.to_string()))?;
    }
    Ok(())
}

async fn create_user(State(app): State<Arc<App>>, Admin(who): Admin, Body_(b): Body_) -> ApiResult<Json<Value>> {
    if !app.access.enabled() {
        return Err(ApiError::invalid("create the first administrator on the sign-in page before adding users"));
    }
    let mut u = User { web: true, ..Default::default() };
    fill_user(&b, &mut u).await?;
    if u.password.is_empty() {
        return Err(ApiError::param("password", "a new user needs a password"));
    }
    let u = app.access.put_user(u)?;
    log::access(format!("{} added the user {}", who.name, u.login));
    Ok(Json(user_json(&app.access, &u)))
}

async fn update_user(State(app): State<Arc<App>>, Admin(who): Admin, Path(id): Path<String>, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let mut u = app.access.user(&id).ok_or_else(|| ApiError::not_found("no such user"))?;
    fill_user(&b, &mut u).await?;
    let u = app.access.put_user(u)?;
    log::access(format!("{} changed the user {}", who.name, u.login));
    Ok(Json(user_json(&app.access, &u)))
}

async fn delete_user(State(app): State<Arc<App>>, Admin(who): Admin, Path(id): Path<String>) -> ApiResult<StatusCode> {
    let name = app.access.user(&id).map_or_else(String::new, |u| u.login);
    app.access.delete_user(&id)?;
    app.chats.forget(&id)?;
    log::access(format!("{} deleted the user {name}", who.name));
    Ok(StatusCode::NO_CONTENT)
}

fn fill_key(b: &Map<String, Value>, k: &mut Key) -> ApiResult<()> {
    take(b, "name", &mut k.name)?;
    take(b, "enabled", &mut k.enabled)?;
    take(b, "models", &mut k.models)?;
    take(b, "rate", &mut k.rate)?;
    take(b, "daily_tokens", &mut k.daily_tokens)?;
    take(b, "expires", &mut k.expires)
}

async fn create_key(State(app): State<Arc<App>>, Admin(who): Admin, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let mut k = Key::default();
    fill_key(&b, &mut k)?;
    take(&b, "user", &mut k.user)?;
    take(&b, "role", &mut k.role)?;
    if k.role == Role::Admin && !k.user.is_empty() {
        return Err(ApiError::param("role", "an administrator key belongs to the server, not to a user"));
    }
    if app.access.user(&k.user).is_some_and(|u| !u.api) {
        return Err(ApiError::param("user", "this user may not use the API: turn it on first"));
    }
    let (k, secret) = app.access.create_key(k)?;
    log::access(format!("{} created the key \"{}\"", who.name, k.name));
    let mut out = key_json(&app.access, &k);
    out["key"] = json!(secret);
    Ok(Json(out))
}

async fn update_key(State(app): State<Arc<App>>, Admin(who): Admin, Path(id): Path<String>, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let mut checked = Key::default();
    fill_key(&b, &mut checked)?;
    let k = app.access.update_key(&id, |k| drop(fill_key(&b, k)))?;
    log::access(format!("{} changed the key \"{}\"{}", who.name, k.name, if k.enabled { "" } else { ", now off" }));
    Ok(Json(key_json(&app.access, &k)))
}

async fn delete_key(State(app): State<Arc<App>>, Admin(who): Admin, Path(id): Path<String>) -> ApiResult<StatusCode> {
    if app.access.delete_keys(|k| k.id == id)? == 0 {
        return Err(ApiError::not_found("no such key"));
    }
    log::access(format!("{} deleted a key", who.name));
    Ok(StatusCode::NO_CONTENT)
}

// ---- settings ------------------------------------------------------------------

/// Applies, keeps and reports what cannot be changed. Models restart only when their settings did.
pub fn apply_settings(app: &App, updates: &Map<String, Value>) -> ApiResult<()> {
    let old = app.settings();
    let mut next = old.clone();
    if let Some(k) = next.merge(updates).first() {
        return Err(ApiError::param(k, format!("'{k}' does not exist or has the wrong type")));
    }
    let bad = |k: &str, m: &str| Err(ApiError::param(k, m));
    if !(1..=64).contains(&next.parallel) {
        return bad("parallel", "'parallel' goes from 1 to 64");
    }
    if !(0..=64).contains(&next.models_max) {
        return bad("models_max", "'models_max' goes from 0 (automatic) to 64");
    }
    if !(0..=32).contains(&next.speculation) {
        return bad("speculation", "'speculation' goes from 0 to 32");
    }
    crate::bench::backend(next.backend.as_deref())?;
    next.save(&next.config_path())?;
    let restart = old.engine_changed(&next);
    app.change_settings(next);
    if restart {
        app.pool.close();
        app.pool.refresh(true);
    }
    Ok(())
}

async fn settings(State(app): State<Arc<App>>, _a: Admin) -> Json<Value> {
    Json(serde_json::to_value(app.settings()).unwrap_or_default())
}

async fn change_settings(State(app): State<Arc<App>>, Admin(who): Admin, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let names: Vec<&str> = b.keys().map(String::as_str).collect();
    let names = names.join(", ");
    let (app2, moved) = (app.clone(), b.contains_key("host") || b.contains_key("port"));
    tokio::task::spawn_blocking(move || apply_settings(&app2, &b)).await.map_err(|e| ApiError::internal(e.to_string()))??;
    log::access(format!("{} changed the settings: {names}", who.name));
    Ok(Json(json!({ "settings": app.settings(), "restart_needed": moved })))
}

// ---- models --------------------------------------------------------------------

fn group(app: &App, id: &str) -> ApiResult<Arc<Group>> {
    app.pool.groups().into_iter().find(|g| g.id == id).ok_or_else(|| ApiError::not_found(format!("model {id:?} not found")))
}

async fn load(State(app): State<Arc<App>>, _a: Admin, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let g = group(&app, &id)?;
    app.pool.load_all(&g).await?;
    Ok(Json(openai::model_json(&g)))
}

async fn unload(State(app): State<Arc<App>>, _a: Admin, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let g = group(&app, &id)?;
    app.pool.unload(&g).await?;
    Ok(Json(openai::model_json(&g)))
}

/// Deletes a model file or a saved variant.
pub async fn remove_model(app: &Arc<App>, id: &str) -> ApiResult<()> {
    let dir = app.settings().models_dir();
    if store::delete_variant(&dir, id) {
        app.pool.refresh(false);
        return Ok(());
    }
    let g = group(app, id)?;
    app.pool.unload(&g).await?;
    let name = g.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if g.path.parent() != Some(dir.as_path()) {
        return Err(ApiError::invalid("this model is outside the models folder"));
    }
    store::delete(&dir, &name)?;
    app.pool.refresh(false);
    Ok(())
}

async fn delete_model(State(app): State<Arc<App>>, Admin(who): Admin, Path(id): Path<String>) -> ApiResult<StatusCode> {
    remove_model(&app, &id).await?;
    log::access(format!("{} deleted the model {id}", who.name));
    Ok(StatusCode::NO_CONTENT)
}

async fn upload(State(app): State<Arc<App>>, Admin(who): Admin, Path(name): Path<String>, body: axum::body::Body) -> ApiResult<Json<Value>> {
    let s = app.settings();
    let mut up = store::Incoming::model(&s.models_dir(), &name, s.max_upload_mb << 20)?;
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| ApiError::invalid(format!("the upload stopped: {e}")))?;
        tokio::task::block_in_place(|| up.write(&chunk))?;
    }
    let bytes = up.written();
    tokio::task::block_in_place(|| up.finish(None))?;
    app.pool.refresh(false);
    log::access(format!("{} uploaded the model {name}", who.name));
    Ok(Json(json!({ "name": name, "bytes": bytes })))
}

/// Downloads started from the administration pages.
#[derive(Default)]
pub struct Pulls {
    next: AtomicU64,
    list: Mutex<BTreeMap<u64, PullRow>>,
}

struct PullRow {
    name: String,
    progress: pull::Progress,
    state: &'static str,
    error: Option<String>,
    task: Option<tokio::task::AbortHandle>,
}

impl Pulls {
    pub fn working(&self) -> bool {
        lock(&self.list).values().any(|p| p.progress.total() > p.progress.done() && p.error.is_none())
    }

    pub fn list(&self) -> Value {
        lock(&self.list)
            .iter()
            .map(|(id, p)| json!({ "id": id, "name": p.name, "state": p.state, "error": p.error, "done": p.progress.done(), "total": p.progress.total() }))
            .collect()
    }
}

/// `{"install": true}` also installs what it finds.
async fn update(State(app): State<Arc<App>>, _a: Admin, Body_(b): Body_) -> StatusCode {
    Updates::start(&app, b.get("install") == Some(&json!(true)));
    StatusCode::ACCEPTED
}

async fn catalog(_a: Admin) -> Json<Value> {
    Json(pull::CATALOG.iter().map(|k| json!({ "name": k.name, "source": k.source, "gb": k.gb })).collect())
}

async fn start_pull(State(app): State<Arc<App>>, Admin(who): Admin, Body_(b): Body_) -> ApiResult<Json<Value>> {
    pull_model(&app, &who.name, &b).await
}

pub async fn pull_model(app: &Arc<App>, who: &str, b: &Map<String, Value>) -> ApiResult<Json<Value>> {
    let name = openai::text(b, "name")?.map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| ApiError::param("name", "which model?"))?.to_string();
    let files = pull::find(&name).await?;
    let id = app.pulls.next.fetch_add(1, Ordering::Relaxed) + 1;
    let progress = pull::Progress::default();
    lock(&app.pulls.list).insert(id, PullRow { name: name.clone(), progress: progress.clone(), state: "running", error: None, task: None });
    log::access(format!("{who} started the download of {name}"));
    let app2 = app.clone();
    let task = tokio::spawn(async move {
        let s = app2.settings();
        let result = pull::download(&files, &s.models_dir(), s.max_upload_mb << 20, &progress).await;
        app2.pool.refresh(false);
        if let Some(row) = lock(&app2.pulls.list).get_mut(&id) {
            (row.state, row.error, row.task) = match result {
                Ok(()) => ("done", None, None),
                Err(e) => ("error", Some(e.message), None),
            };
        }
    });
    if let Some(row) = lock(&app.pulls.list).get_mut(&id).filter(|r| r.state == "running") {
        row.task = Some(task.abort_handle());
    }
    Ok(Json(json!({ "id": id, "name": name })))
}

async fn stop_pull(State(app): State<Arc<App>>, _a: Admin, Path(id): Path<u64>) -> ApiResult<StatusCode> {
    let row = lock(&app.pulls.list).remove(&id).ok_or_else(|| ApiError::not_found("no such download"))?;
    if let Some(t) = row.task {
        t.abort();
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn clear_cache(State(app): State<Arc<App>>, Admin(who): Admin) -> ApiResult<StatusCode> {
    let app2 = app.clone();
    tokio::task::spawn_blocking(move || app2.pool.clear_cache()).await.map_err(|e| ApiError::internal(e.to_string()))??;
    log::access(format!("{} emptied the prompt cache", who.name));
    Ok(StatusCode::NO_CONTENT)
}

// ---- dev-tuning-engine ---------------------------------------------------------

async fn tuning(State(app): State<Arc<App>>, _a: Admin) -> Json<Value> {
    let mut out = app.tuning.credentials();
    out["allowed"] = json!(app.settings().allow_tuning);
    out["secure"] = json!(app.secure);
    Json(out)
}

/// Opens it with a new password; `minutes` 0 = until somebody closes it.
async fn open_tuning(State(app): State<Arc<App>>, admin: Admin, Body_(b): Body_) -> ApiResult<Json<Value>> {
    if !app.settings().allow_tuning {
        return Err(ApiError::forbidden("this server was started with --no-dev-tuning-engine"));
    }
    app.tuning.open(openai::integer(&b, "minutes")?.unwrap_or(0).max(0) as u64, &admin.0.name)?;
    Ok(tuning(State(app), admin).await)
}

/// `hours` 0 turns it off.
async fn allow_shell(State(app): State<Arc<App>>, admin: Admin, Body_(b): Body_) -> ApiResult<Json<Value>> {
    app.tuning.allow_shell(openai::integer(&b, "hours")?.unwrap_or(0).max(0) as u64, &admin.0.name)?;
    Ok(tuning(State(app), admin).await)
}

async fn close_tuning(State(app): State<Arc<App>>, Admin(who): Admin) -> ApiResult<StatusCode> {
    app.tuning.close(&format!("by {}", who.name))?;
    Ok(StatusCode::NO_CONTENT)
}

/// Chats of the web pages, one file each, with a small index kept in memory.
pub struct Chats {
    dir: PathBuf,
    index: Mutex<BTreeMap<String, ChatMeta>>,
}

#[derive(Clone, Debug, serde::Serialize, Deserialize)]
pub struct ChatMeta {
    pub owner: String,
    pub title: String,
    pub updated: u64,
    /// Users who may read it.
    #[serde(default)]
    pub shared: Vec<String>,
}

impl Chats {
    pub fn open(dir: PathBuf) -> std::io::Result<Self> {
        let index = match std::fs::read(dir.join("index.json")) {
            Ok(raw) => serde_json::from_slice(&raw)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(e) => return Err(e),
        };
        Ok(Self { dir, index: Mutex::new(index) })
    }

    fn save(&self, index: &BTreeMap<String, ChatMeta>) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let partial = self.dir.join("index.tmp");
        std::fs::write(&partial, serde_json::to_vec(index)?)?;
        std::fs::rename(partial, self.dir.join("index.json"))
    }

    pub fn list(&self, owner: &str) -> Vec<(String, ChatMeta)> {
        let index = lock(&self.index);
        let mine = index.iter().filter(|(_, m)| m.owner == owner || m.shared.iter().any(|s| s == owner));
        let mut out: Vec<_> = mine.map(|(id, m)| (id.clone(), m.clone())).collect();
        out.sort_by_key(|c| std::cmp::Reverse(c.1.updated));
        out
    }

    pub fn read(&self, id: &str, reader: &str) -> ApiResult<(ChatMeta, Value)> {
        let meta = lock(&self.index).get(id).filter(|m| m.owner == reader || m.shared.iter().any(|s| s == reader)).cloned();
        let meta = meta.ok_or_else(|| ApiError::not_found("no such chat"))?;
        let body = serde_json::from_slice(&std::fs::read(self.dir.join(format!("{id}.json")))?).map_err(std::io::Error::from)?;
        Ok((meta, body))
    }

    /// Only the owner writes. Without `body` only the title or the sharing change.
    pub fn write(&self, id: &str, owner: &str, title: Option<&str>, shared: Option<Vec<String>>, body: Option<&Value>) -> ApiResult<ChatMeta> {
        if id.len() != 24 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ApiError::invalid("a chat id is 24 hexadecimal digits"));
        }
        let mut index = lock(&self.index);
        let mut meta = match index.get(id) {
            Some(m) if m.owner != owner => return Err(ApiError::not_found("no such chat")),
            Some(m) => m.clone(),
            None if body.is_none() => return Err(ApiError::not_found("no such chat")),
            None => ChatMeta { owner: owner.into(), title: String::new(), updated: 0, shared: Vec::new() },
        };
        if let Some(t) = title {
            meta.title = t.chars().take(120).collect();
        }
        if let Some(s) = shared {
            meta.shared = s;
        }
        if let Some(b) = body {
            meta.updated = unix_now();
            std::fs::create_dir_all(&self.dir)?;
            let partial = self.dir.join(format!("{id}.tmp"));
            std::fs::write(&partial, b.to_string())?;
            std::fs::rename(partial, self.dir.join(format!("{id}.json")))?;
        }
        index.insert(id.into(), meta.clone());
        self.save(&index)?;
        Ok(meta)
    }

    pub fn delete(&self, id: &str, owner: &str) -> ApiResult<()> {
        let mut index = lock(&self.index);
        if index.get(id).is_none_or(|m| m.owner != owner) {
            return Err(ApiError::not_found("no such chat"));
        }
        index.remove(id);
        let _ = std::fs::remove_file(self.dir.join(format!("{id}.json")));
        Ok(self.save(&index)?)
    }

    /// Everything of a deleted user.
    pub fn forget(&self, owner: &str) -> ApiResult<()> {
        let mine: Vec<String> = lock(&self.index).iter().filter(|(_, m)| m.owner == owner).map(|(id, _)| id.clone()).collect();
        mine.iter().try_for_each(|id| self.delete(id, owner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chats_belong_to_their_owner() {
        let dir = std::env::temp_dir().join(format!("desireeia-chats-{}", std::process::id()));
        let c = Chats::open(dir.clone()).unwrap();
        let id = "0123456789abcdef01234567";
        c.write(id, "anna", Some("Pump"), None, Some(&json!([1]))).unwrap();
        assert!(c.read(id, "bruno").is_err() && c.write(id, "bruno", Some("x"), None, None).is_err() && c.delete(id, "bruno").is_err());
        c.write(id, "anna", None, Some(vec!["bruno".into()]), None).unwrap();
        assert_eq!(c.read(id, "bruno").unwrap().1, json!([1]));
        assert!(c.write(id, "bruno", None, None, Some(&json!([]))).is_err(), "shared is read only");
        assert!(c.write("../../etc/passwd-0123456", "anna", None, None, Some(&json!([]))).is_err());
        assert_eq!(Chats::open(dir.clone()).unwrap().list("bruno").len(), 1);
        c.forget("anna").unwrap();
        assert!(c.list("bruno").is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
