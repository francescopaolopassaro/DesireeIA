// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The agent of the web chat: Stabia, run as `stabia serve`, thinking on the models of this server. Each person has
//! a folder of their own for its work and another for its memory. Whatever it wants to do beyond reading is asked in
//! the chat first. Commands run with the account of the server, so an administrator chooses who may use it.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;

use crate::access::{Identity, Role};
use crate::config::Settings;
use crate::error::{ApiError, ApiResult};
use crate::http::{sse, Body_};
use crate::openai::text;
use crate::state::{lock, unix_now, App};
use crate::{log, store};

/// An agent with nothing to do for this long is closed.
const IDLE_SECONDS: u64 = 1800;
const MAX_SESSIONS: usize = 16;

struct Session {
    owner: String,
    model: String,
    work: PathBuf,
    input: AsyncMutex<ChildStdin>,
    output: AsyncMutex<BufReader<ChildStdout>>,
    child: Mutex<Child>,
    /// The key it uses to reach this server; it ends with the session.
    token: String,
    think: Arc<AtomicBool>,
    used: AtomicU64,
}

#[derive(Default)]
pub struct Agents {
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    /// Address of this server for the agent; empty until it listens.
    pub address: Mutex<String>,
}

/// The program: the one given, the one the server installed, the one beside it, or the one of the machine.
pub fn program(s: &Settings) -> Option<PathBuf> {
    if let Some(p) = &s.agent_command {
        return Some(p.into()).filter(|p: &PathBuf| p.is_file());
    }
    let own = crate::update::agent_path(&s.data_dir());
    let name = if cfg!(windows) { "stabia.exe" } else { "stabia" };
    let beside = std::env::current_exe().ok().and_then(|e| Some(e.parent()?.join(name)));
    let path = std::env::var_os("PATH").unwrap_or_default();
    [own].into_iter().chain(beside).chain(std::env::split_paths(&path).filter(|d| d.is_absolute()).map(|d| d.join(name))).find(|p| p.is_file())
}

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/agent/{chat}", post(ask).delete(end))
        .route("/agent/{chat}/reply", post(reply))
        .route("/agent-files", get(files))
        .route("/agent-files/{*path}", get(file).put(write).delete(remove))
}

fn allowed(app: &App, who: &Identity) -> ApiResult<()> {
    if !app.may_use_agent(who) {
        return Err(ApiError::forbidden("an administrator has to let you use the agent"));
    }
    Ok(())
}

/// Where the agent works: the person's own folder, or a project on the server chosen by an administrator.
fn place(app: &App, who: &Identity, chosen: Option<&str>) -> ApiResult<PathBuf> {
    match chosen.map(str::trim).filter(|c| !c.is_empty()) {
        None => folder(app, who, "files"),
        Some(_) if who.role != Role::Admin => Err(ApiError::forbidden("only an administrator can work in a folder of the server")),
        Some(c) => Some(PathBuf::from(c)).filter(|p| p.is_absolute() && p.is_dir()).ok_or_else(|| ApiError::param("folder", "no such folder on the server")),
    }
}

fn folder(app: &App, who: &Identity, kind: &str) -> ApiResult<PathBuf> {
    let owner = if who.owner().is_empty() { "local" } else { who.owner() };
    if !store::safe_component(owner) {
        return Err(ApiError::internal("this user has no folder name"));
    }
    let dir = std::path::absolute(app.settings().data_dir())?.join("agent").join(owner).join(kind);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

impl Agents {
    fn get(&self, chat: &str, who: &Identity) -> Option<Arc<Session>> {
        lock(&self.sessions).get(chat).filter(|s| s.owner == who.owner()).cloned()
    }

    fn drop_session(&self, app: &App, chat: &str) {
        if let Some(s) = lock(&self.sessions).remove(chat) {
            app.access.take_back(&s.token);
            let _ = lock(&s.child).start_kill();
        }
    }

    /// Whether an agent is in the middle of an answer.
    pub fn working(&self) -> bool {
        lock(&self.sessions).values().any(|s| s.output.try_lock().is_err())
    }

    pub fn tick(&self, app: &App) {
        let old = |s: &Session| s.used.load(Ordering::Relaxed) + IDLE_SECONDS < unix_now();
        // A session answering holds its output.
        let idle: Vec<String> = lock(&self.sessions).iter().filter(|(_, s)| old(s) && s.output.try_lock().is_ok()).map(|(k, _)| k.clone()).collect();
        idle.iter().for_each(|k| self.drop_session(app, k));
    }

    pub fn close(&self, app: &App) {
        let all: Vec<String> = lock(&self.sessions).keys().cloned().collect();
        all.iter().for_each(|k| self.drop_session(app, k));
    }

    async fn open(&self, app: &App, chat: &str, who: &Identity, model: &str, work: PathBuf) -> ApiResult<Arc<Session>> {
        if lock(&self.sessions).len() >= MAX_SESSIONS {
            return Err(ApiError::unavailable("too_many_agents", "too many agents are working: try again later"));
        }
        let program = program(&app.settings()).ok_or_else(|| ApiError::unsupported("StabiaIA is not installed on the server"))?;
        let home = folder(app, who, "memory")?;
        let address = lock(&self.address).clone();
        let think = Arc::new(AtomicBool::new(false));
        let token = app.access.lend(who, think.clone());
        let failed = |e: String| ApiError::internal(format!("the agent did not start: {e}"));
        let child = Command::new(program)
            .args(["--provider", "openai", "--base-url", &format!("{address}/v1"), "--model", model, "serve"])
            .env("OPENAI_API_KEY", &token)
            .env("STABIA_API_KEY", &token)
            .env("STABIA_HOME", &home)
            .env_remove("DESIREEIA_API_KEY")
            .current_dir(&work)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        let started = async {
            let mut child = child.map_err(|e| failed(e.to_string()))?;
            let (input, output) = (child.stdin.take(), child.stdout.take());
            let (Some(input), Some(output)) = (input, output) else { return Err(failed("no input".into())) };
            let mut output = BufReader::new(output);
            let mut line = String::new();
            let read = tokio::time::timeout(Duration::from_secs(30), output.read_line(&mut line)).await;
            read.map_err(|_| failed("it does not answer".into()))?.map_err(|e| failed(e.to_string()))?;
            let ready: Value = serde_json::from_str(&line).map_err(|_| failed(line.trim().to_string()))?;
            // Older ones would keep the memory of everybody in one folder.
            if ready["home"].is_null() {
                return Err(ApiError::unsupported("this version of StabiaIA is too old: the one after 0.1.4 is needed"));
            }
            Ok((child, input, output))
        };
        let (child, input, output) = started.await.inspect_err(|_| app.access.take_back(&token))?;
        log::access(format!("{} started the agent", who.name));
        let session = Arc::new(Session {
            owner: who.owner().into(),
            model: model.into(),
            work,
            input: AsyncMutex::new(input),
            output: AsyncMutex::new(output),
            child: Mutex::new(child),
            token,
            think,
            used: unix_now().into(),
        });
        lock(&self.sessions).insert(chat.into(), session.clone());
        Ok(session)
    }
}

impl Session {
    async fn send(&self, message: &Value) -> ApiResult<()> {
        self.used.store(unix_now(), Ordering::Relaxed);
        let mut input = self.input.lock().await;
        let gone = |_| ApiError::internal("the agent stopped");
        input.write_all(format!("{message}\n").as_bytes()).await.map_err(gone)?;
        input.flush().await.map_err(gone)
    }
}

/// Stops the turn when the person leaves the page.
struct Turn {
    app: Arc<App>,
    chat: String,
    session: Arc<Session>,
    over: bool,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if !self.over {
            self.app.agents.drop_session(&self.app, &self.chat);
        }
    }
}

/// One request to the agent; the answer is what `stabia serve` says, an event a line, up to `result` or `error`.
async fn ask(State(app): State<Arc<App>>, who: Identity, Path(chat): Path<String>, Body_(b): Body_) -> ApiResult<Response> {
    allowed(&app, &who)?;
    let request = text(&b, "text")?.filter(|t| !t.trim().is_empty()).ok_or_else(|| ApiError::param("text", "what should it do?"))?.to_string();
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    if lock(&app.agents.sessions).get(&chat).is_some_and(|s| s.owner != who.owner()) {
        return Err(ApiError::not_found("no such chat"));
    }
    let work = place(&app, &who, text(&b, "folder")?)?;
    let session = match app.agents.get(&chat, &who) {
        Some(s) if s.model == target.id && s.work == work && matches!(lock(&s.child).try_wait(), Ok(None)) => s,
        _ => {
            app.agents.drop_session(&app, &chat);
            app.agents.open(&app, &chat, &who, &target.id, work).await?
        }
    };
    if session.output.try_lock().is_err() {
        return Err(ApiError::new(409, "invalid_request_error", "agent_busy", "the agent is still working on the last request"));
    }
    session.think.store(b.get("think") == Some(&Value::Bool(true)), Ordering::Relaxed);
    session.send(&json!({ "type": "prompt", "text": request })).await?;
    let turn = Turn { app, chat, session, over: false };
    let out = stream::unfold(turn, |mut turn| async move {
        if turn.over {
            return None;
        }
        let mut line = String::new();
        let read = turn.session.output.lock().await.read_line(&mut line).await;
        let mut event: Value = match read {
            Ok(n) if n > 0 => serde_json::from_str(&line).unwrap_or_else(|_| json!({ "type": "notice", "text": line.trim() })),
            _ => {
                turn.app.agents.drop_session(&turn.app, &turn.chat);
                json!({ "type": "error", "message": "the agent stopped" })
            }
        };
        if let Some(what) = event["what"].as_str() {
            event["what"] = json!(short(what, &turn.session.work));
        }
        turn.over = matches!(event["type"].as_str(), Some("result" | "error"));
        Some((crate::openai::event(&event), turn))
    });
    Ok(sse(out))
}

/// The same words without the folder of the work, which only the server needs.
fn short(what: &str, work: &std::path::Path) -> String {
    let work = work.display().to_string();
    what.replace(&format!(" (in {work})"), "").replace(&format!("{work}{}", std::path::MAIN_SEPARATOR), "")
}

/// The person's answer to a permission or a question, or a stop.
async fn reply(State(app): State<Arc<App>>, who: Identity, Path(chat): Path<String>, Body_(b): Body_) -> ApiResult<StatusCode> {
    allowed(&app, &who)?;
    let session = app.agents.get(&chat, &who).ok_or_else(|| ApiError::not_found("the agent is not working in this chat"))?;
    let message = match b.get("type").and_then(Value::as_str) {
        Some("permission") => {
            let allow = b.get("allow") == Some(&Value::Bool(true));
            log::access(format!("{} {} an action of the agent", who.name, if allow { "allowed" } else { "refused" }));
            json!({ "type": "permission", "id": b.get("id"), "allow": allow })
        }
        Some("answer") => json!({ "type": "answer", "id": b.get("id"), "text": text(&b, "text")? }),
        Some("interrupt") => json!({ "type": "interrupt" }),
        _ => return Err(ApiError::param("type", "expected permission, answer or interrupt")),
    };
    session.send(&message).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn end(State(app): State<Arc<App>>, who: Identity, Path(chat): Path<String>) -> StatusCode {
    if app.agents.get(&chat, &who).is_some() {
        app.agents.drop_session(&app, &chat);
    }
    StatusCode::NO_CONTENT
}

#[derive(serde::Deserialize)]
struct Where {
    folder: Option<String>,
}

/// The files the agent works on.
async fn files(State(app): State<Arc<App>>, who: Identity, Query(q): Query<Where>) -> ApiResult<Json<Value>> {
    allowed(&app, &who)?;
    let root = place(&app, &who, q.folder.as_deref())?;
    let mut out = Vec::new();
    let mut dirs = vec![root.clone()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(d)?.flatten() {
            let (Ok(kind), Ok(meta)) = (e.file_type(), e.metadata()) else { continue };
            let name = e.file_name().to_string_lossy().into_owned();
            let hidden = name.starts_with('.') || matches!(name.as_str(), "node_modules" | "target" | "__pycache__" | "bin" | "obj");
            // Links are not followed: they could lead outside.
            if kind.is_dir() && !hidden && dirs.len() < 1000 {
                dirs.push(e.path());
            } else if kind.is_file() && !hidden && out.len() < 2000 {
                let name = e.path().strip_prefix(&root).map(|p| p.to_string_lossy().replace('\\', "/")).unwrap_or_default();
                out.push(json!({ "name": name, "bytes": meta.len() }));
            }
        }
    }
    out.sort_by_key(|f| f["name"].as_str().unwrap_or("").to_string());
    Ok(Json(json!(out)))
}

/// A file inside `root`, once links and `..` are resolved.
fn inside(root: &std::path::Path, path: &str) -> ApiResult<PathBuf> {
    let missing = || ApiError::not_found("no such file");
    let root = root.canonicalize()?;
    let found = root.join(path).canonicalize().map_err(|_| missing())?;
    Some(found).filter(|f| f.starts_with(&root) && f.is_file()).ok_or_else(missing)
}

/// Where a new file may go: every part of its path is a plain name, and its folder is really inside `root`.
fn new_file(root: &std::path::Path, path: &str) -> ApiResult<PathBuf> {
    let bad = || ApiError::param("path", "this file name is not accepted");
    if !path.split('/').all(store::safe_component) {
        return Err(bad());
    }
    let root = root.canonicalize()?;
    let to = root.join(path);
    let parent = to.parent().ok_or_else(bad)?;
    // The nearest folder that exists is checked before anything is created below it.
    let near = parent.ancestors().find(|p| p.exists()).ok_or_else(bad)?.canonicalize()?;
    if !near.starts_with(&root) || std::fs::symlink_metadata(&to).is_ok_and(|m| !m.is_file()) {
        return Err(bad());
    }
    std::fs::create_dir_all(parent)?;
    Ok(to)
}

async fn write(State(app): State<Arc<App>>, who: Identity, Path(path): Path<String>, Query(q): Query<Where>, body: axum::body::Bytes) -> ApiResult<StatusCode> {
    allowed(&app, &who)?;
    std::fs::write(new_file(&place(&app, &who, q.folder.as_deref())?, &path)?, body)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn remove(State(app): State<Arc<App>>, who: Identity, Path(path): Path<String>, Query(q): Query<Where>) -> ApiResult<StatusCode> {
    allowed(&app, &who)?;
    std::fs::remove_file(inside(&place(&app, &who, q.folder.as_deref())?, &path)?)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn file(State(app): State<Arc<App>>, who: Identity, Path(path): Path<String>, Query(q): Query<Where>) -> ApiResult<Response> {
    use axum::http::header;
    use axum::response::IntoResponse;
    allowed(&app, &who)?;
    let raw = tokio::fs::read(inside(&place(&app, &who, q.folder.as_deref())?, &path)?).await?;
    // Always a download: a page written by the agent must not run as part of this site.
    Ok(([(header::CONTENT_TYPE, "application/octet-stream"), (header::CONTENT_DISPOSITION, "attachment")], raw).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permissions_read_well() {
        let work = PathBuf::from("/srv/w");
        assert_eq!(short("ls (in /srv/w)", &work), "ls");
        assert_eq!(short(&format!("/srv/w{}a.py", std::path::MAIN_SEPARATOR), &work), "a.py");
    }

    #[test]
    fn files_stay_inside() {
        let base = std::env::temp_dir().join(format!("desireeia-agent-{}", std::process::id()));
        let root = base.join("root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(base.join("secret.txt"), "x").unwrap();
        std::fs::write(new_file(&root, "src/a.py").unwrap(), "y").unwrap();
        assert!(inside(&root, "src/a.py").is_ok());
        let outside = base.join("secret.txt").display().to_string();
        for bad in ["../secret.txt", "src/../../secret.txt", outside.as_str(), "missing", "src"] {
            assert!(inside(&root, bad).is_err(), "{bad}");
        }
        for bad in ["../b", "a/../../b", "/etc/x", "C:/x", "a//b", "", "a\\..\\..\\b", "nul", "x:y"] {
            assert!(new_file(&root, bad).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(base).unwrap();
    }
}
