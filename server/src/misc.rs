// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Signing in, chats of the web pages, audio, health, and the engine's own functions: tokens, scores, decisions.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{FromRequestParts, Multipart, Path, State};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;

use crate::access::{check_password_rules, hash_password, random_hex, same, Identity, Role, User, SESSION_SECONDS};
use crate::error::{ApiError, ApiResult};
use crate::http::{self, Admin, Body_};
use crate::openai::{flag, text};
use crate::pool::{Cancel, Loaded, Target};
use crate::state::{App, VERSION};
use crate::{log, web};

pub fn routes() -> Router<Arc<App>> {
    Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/version", get(version))
        .route("/metrics", get(metrics))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/apply-template", post(apply_template))
        .route("/v1/score", post(score))
        .route("/v1/decide", post(decide))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/audio/speech", post(speech))
        .route("/web/search", post(search))
        .route("/documents/text", post(document))
        .route("/session", get(me).post(login).delete(logout))
        .route("/session/setup", post(setup))
        .route("/people", get(people))
        .route("/chats", get(chats))
        .route("/chats/{id}", get(chat).put(save_chat).delete(delete_chat))
}

// ---- health --------------------------------------------------------------------

async fn health(State(app): State<Arc<App>>) -> Json<Value> {
    Json(json!({ "status": "ok", "version": VERSION, "engine": desireeia::version().ok(), "uptime_s": app.started.elapsed().as_secs() }))
}

async fn version() -> Json<Value> {
    Json(json!({ "server": VERSION, "engine": desireeia::version().ok(), "abi": desireeia::abi_version().ok() }))
}

async fn metrics(State(app): State<Arc<App>>, _a: Admin) -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], app.metrics.render(&app.pool))
}

// ---- engine functions ----------------------------------------------------------

async fn with_model<T: Send + 'static>(
    app: &Arc<App>,
    who: &Identity,
    model: Option<&str>,
    work: impl FnOnce(&mut Loaded) -> ApiResult<T> + Send + 'static,
) -> ApiResult<(Target, T)> {
    app.access.admit(who)?;
    let target = app.pool.resolve(model, who)?;
    let out = app.pool.run(&target.group, who.owner(), "", &Cancel::default(), work).await?;
    Ok((target, out))
}

fn required(b: &serde_json::Map<String, Value>, key: &str) -> ApiResult<String> {
    text(b, key)?.map(String::from).ok_or_else(|| ApiError::param(key, format!("field '{key}' must be a string")))
}

async fn tokenize(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let (content, special, pieces) = (required(&b, "content")?, flag(&b, "add_special", true)?, flag(&b, "with_pieces", false)?);
    let (_, out) = with_model(&app, &who, text(&b, "model")?, move |l| {
        let ids = l.model.tokenize(&content, special)?;
        let mut out = json!({ "tokens": ids });
        if pieces {
            out["pieces"] = json!(ids.iter().map(|t| l.model.token_piece(*t)).collect::<Result<Vec<_>, _>>()?);
        }
        Ok(out)
    })
    .await?;
    Ok(Json(out))
}

async fn detokenize(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let bad = || ApiError::param("tokens", "field 'tokens' must be a list of token ids of this model");
    let ids: Vec<i32> = b.get("tokens").and_then(|t| serde_json::from_value(t.clone()).ok()).ok_or_else(bad)?;
    let (_, out) = with_model(&app, &who, text(&b, "model")?, move |l| {
        // Joined as bytes: one character may be split over several tokens.
        let mut raw = Vec::new();
        for t in ids {
            raw.extend(l.model.token_bytes(t).map_err(|_| bad())?);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    })
    .await?;
    Ok(Json(json!({ "text": out })))
}

async fn apply_template(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let list = b.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
    let messages = Value::Array(crate::openai::messages(&list, &mut Vec::new())?);
    let (tools, assistant) = (b.get("tools").filter(|t| t.is_array()).cloned(), flag(&b, "add_assistant", true)?);
    let (_, prompt) = with_model(&app, &who, text(&b, "model")?, move |l| Ok(l.model.apply_chat_template_json(&messages, tools.as_ref(), assistant)?)).await?;
    Ok(Json(json!({ "prompt": prompt })))
}

async fn score(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let prompt = text(&b, "prompt")?.unwrap_or("").to_string();
    let pieces = flag(&b, "with_pieces", false)?;
    let single = text(&b, "text")?.map(String::from);
    let texts: Vec<String> = match (&single, b.get("candidates")) {
        (Some(t), None) if !t.is_empty() => vec![t.clone()],
        (None, Some(c)) => {
            let c: Vec<String> = serde_json::from_value(c.clone()).unwrap_or_default();
            if c.is_empty() || c.len() > 64 || c.iter().any(String::is_empty) {
                return Err(ApiError::param("candidates", "field 'candidates' must be 1 to 64 non-empty strings"));
            }
            if prompt.is_empty() {
                return Err(ApiError::param("prompt", "ranking candidates needs a 'prompt' they continue"));
            }
            c
        }
        _ => return Err(ApiError::invalid("give exactly one of 'text' (score it) or 'candidates' (rank them)")),
    };
    let (target, mut items) = with_model(&app, &who, text(&b, "model")?, move |l| {
        let mut out = Vec::new();
        for t in &texts {
            let s = l.model.score_text(t, &prompt)?;
            // The first token of a text without a prompt has nothing before it.
            let known: Vec<f64> = s.logprobs.iter().filter(|x| x.is_finite()).map(|x| f64::from(*x)).collect();
            let total = known.iter().sum::<f64>();
            let mean = (!known.is_empty()).then(|| total / known.len() as f64);
            let mut row = json!({ "tokens": s.tokens, "logprobs": s.logprobs, "entropy": s.entropies, "total_logprob": mean.map(|_| total),
                                  "mean_logprob": mean, "perplexity": mean.map(|m| (-m).exp()) });
            if pieces {
                row["pieces"] = json!(s.tokens.iter().map(|t| l.model.token_piece(*t)).collect::<Result<Vec<_>, _>>()?);
            }
            out.push(row);
        }
        Ok(out)
    })
    .await?;
    if single.is_some() {
        let mut out = items.remove(0);
        out["object"] = json!("score");
        out["model"] = json!(target.id);
        return Ok(Json(out));
    }
    let rank = |i: &usize| items[*i]["total_logprob"].as_f64().unwrap_or(f64::MIN);
    let best = (0..items.len()).max_by(|a, b| rank(a).total_cmp(&rank(b)));
    Ok(Json(json!({ "object": "score.ranking", "model": target.id, "best": best, "candidates": items })))
}

async fn decide(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let state = b.get("state").filter(|s| !s.is_null()).cloned().ok_or_else(|| ApiError::param("state", "field 'state' is required"))?;
    let questions = b.get("questions").cloned().unwrap_or_default();
    let list = questions.as_array().filter(|q| (1..=32).contains(&q.len()));
    let list = list.ok_or_else(|| ApiError::param("questions", "field 'questions' must be a list of 1 to 32 questions"))?;
    for (i, q) in list.iter().enumerate() {
        let options = q.get("options").or(q.get("crit")).or(q.get("levels"));
        let ok = match q["type"].as_str().or(q["t"].as_str()) {
            Some("choice") => options.is_some_and(|o| o.is_object() || o.is_array()),
            Some("score") => options.is_some_and(Value::is_array),
            Some("noul") => true,
            _ => return Err(ApiError::param("questions", format!("questions[{i}].type must be choice, score or noul"))),
        };
        if !ok {
            return Err(ApiError::param("questions", format!("questions[{i}].options is missing or has the wrong type")));
        }
    }
    let (calibrate, left) = (flag(&b, "calibrate", true)?, flag(&b, "truncate_left", false)?);
    app.access.admit(&who)?;
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    if !target.group.info.decision {
        return Err(ApiError::unsupported("this is not a decision model; /v1/decide needs one (for example Laya)"));
    }
    let work = move |l: &mut Loaded| Ok(l.model.decide(&state, &questions, calibrate, left)?);
    let out = app.pool.run(&target.group, who.owner(), "", &Cancel::default(), work).await?;
    Ok(Json(json!({ "object": "decision", "model": target.id, "answers": out["answers"] })))
}

async fn search(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    app.access.admit(&who)?;
    Ok(Json(json!({ "results": web::search(&app.settings().search_url, &required(&b, "query")?).await? })))
}

/// The text of the document sent as the body.
async fn document(State(app): State<Arc<App>>, who: Identity, body: axum::body::Bytes) -> ApiResult<Json<Value>> {
    app.access.admit(&who)?;
    Ok(Json(json!({ "text": crate::documents::text(body.to_vec()).await? })))
}

// ---- audio ---------------------------------------------------------------------

/// A file that disappears with the request.
struct Temporary(PathBuf);

impl Temporary {
    fn new(extension: &str) -> Self {
        Self(std::env::temp_dir().join(format!("desireeia-{}.{extension}", random_hex(12))))
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Splits a command line on spaces outside double quotes, then fills in the placeholders,
/// so that a value never becomes several arguments.
fn arguments(command: &str, values: &[(&str, &str)]) -> Vec<String> {
    let (mut out, mut word, mut quoted, mut any) = (Vec::new(), String::new(), false, false);
    for c in command.chars() {
        match c {
            '"' => (quoted, any) = (!quoted, true),
            c if c.is_whitespace() && !quoted => {
                if any {
                    out.push(std::mem::take(&mut word));
                }
                any = false;
            }
            c => {
                word.push(c);
                any = true;
            }
        }
    }
    if any {
        out.push(word);
    }
    out.iter().map(|w| values.iter().fold(w.clone(), |w, (k, v)| w.replace(k, v))).collect()
}

async fn run(command: &str, values: &[(&str, &str)], input: &[u8]) -> ApiResult<Vec<u8>> {
    let args = arguments(command, values);
    let (program, args) = args.split_first().ok_or_else(|| ApiError::internal("the configured command is empty"))?;
    let fail = |e: String| ApiError::internal(format!("the audio program failed: {e}"));
    let mut child = tokio::process::Command::new(program)
        .args(args)
        .env_remove("DESIREEIA_API_KEY")
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| fail(e.to_string()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input).await;
    }
    let out = tokio::time::timeout(Duration::from_secs(600), child.wait_with_output()).await;
    let out = out.map_err(|_| fail("it did not finish in ten minutes".into()))?.map_err(|e| fail(e.to_string()))?;
    if !out.status.success() {
        log::warning(format!("audio program: {}", String::from_utf8_lossy(&out.stderr).trim()));
        return Err(fail(out.status.to_string()));
    }
    Ok(out.stdout)
}

/// Only a plain word may reach a command line.
fn word(s: &str) -> ApiResult<&str> {
    let ok = s.len() <= 64 && !s.starts_with('-') && s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    ok.then_some(s).ok_or_else(|| ApiError::invalid(format!("{s:?} is not accepted here")))
}

async fn transcribe(State(app): State<Arc<App>>, who: Identity, mut form: Multipart) -> ApiResult<Response> {
    app.access.admit(&who)?;
    let command = app.settings().transcribe_command;
    let command = command.ok_or_else(|| ApiError::unsupported("this server has no speech recognition: start it with --transcribe-command"))?;
    let bad = |e: axum::extract::multipart::MultipartError| ApiError::invalid(e.to_string());
    let (mut audio, mut language, mut format) = (None, "auto".to_string(), "json".to_string());
    while let Some(field) = form.next_field().await.map_err(bad)? {
        match field.name().unwrap_or("") {
            "file" => {
                let name = field.file_name().unwrap_or("").to_string();
                let extension = name.rsplit_once('.').map_or("wav", |n| n.1);
                let file = Temporary::new(word(extension)?);
                tokio::fs::write(&file.0, field.bytes().await.map_err(bad)?).await?;
                audio = Some(file);
            }
            "language" => language = word(&field.text().await.map_err(bad)?)?.to_string(),
            "response_format" => format = field.text().await.map_err(bad)?,
            _ => {}
        }
    }
    let audio = audio.ok_or_else(|| ApiError::param("file", "field 'file' is required"))?;
    let path = audio.0.to_string_lossy().into_owned();
    let out = run(&command, &[("{file}", &path), ("{language}", &language)], b"").await?;
    let said = String::from_utf8_lossy(&out).trim().to_string();
    Ok(match format.as_str() {
        "text" => said.into_response(),
        "json" => Json(json!({ "text": said })).into_response(),
        "verbose_json" => Json(json!({ "task": "transcribe", "language": language, "text": said, "segments": [] })).into_response(),
        other => return Err(ApiError::unsupported(format!("response_format {other:?} is not available")).with("response_format")),
    })
}

async fn speech(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Response> {
    app.access.admit(&who)?;
    let command = app.settings().speech_command;
    let command = command.ok_or_else(|| ApiError::unsupported("this server has no voice: start it with --speech-command"))?;
    let (input, voice) = (required(&b, "input")?, text(&b, "voice")?.unwrap_or("default"));
    if text(&b, "response_format")?.is_some_and(|f| f != "wav") {
        return Err(ApiError::unsupported("only response_format 'wav' is available").with("response_format"));
    }
    let file = Temporary::new("wav");
    run(&command, &[("{file}", &file.0.to_string_lossy()), ("{voice}", word(voice)?)], input.as_bytes()).await?;
    let wav = tokio::fs::read(&file.0).await.map_err(|_| ApiError::internal("the voice program wrote no file"))?;
    Ok(([(header::CONTENT_TYPE, "audio/wav")], wav).into_response())
}

// ---- signing in ----------------------------------------------------------------

/// Where a request comes from, for the routes that work before signing in.
struct Visitor {
    here: bool,
    from: String,
}

impl FromRequestParts<Arc<App>> for Visitor {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, app: &Arc<App>) -> Result<Self, ApiError> {
        if !http::origin_ok(app, &parts.headers) {
            return Err(ApiError::forbidden("this web page may not call the server"));
        }
        Ok(Self { here: http::from_here(parts), from: http::peer(parts) })
    }
}

fn session(app: &App, token: &str, seconds: u64) -> [(header::HeaderName, HeaderValue); 1] {
    let secure = if app.secure { "; Secure" } else { "" };
    let cookie = format!("{}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={seconds}{secure}", http::COOKIE);
    [(header::SET_COOKIE, HeaderValue::from_str(&cookie).expect("a token is hexadecimal"))]
}

async fn me(State(app): State<Arc<App>>, visitor: Visitor, who: Result<Identity, ApiError>) -> Json<Value> {
    let s = app.settings();
    let setup = json!({ "needed": !app.access.has_admin(), "code": !visitor.here });
    match who {
        Ok(who) => Json(json!({
            "signed_in": true, "name": who.name, "admin": who.role == Role::Admin, "account": !who.user.is_empty(), "usage": app.access.usage(who.owner()),
            "daily_tokens": app.access.user(&who.user).map_or(0, |u| u.daily_tokens), "setup": setup,
            "versions": app.updates.versions(),
            "agent": app.may_use_agent(&who), "transcribe": s.transcribe_command.is_some(), "speech": s.speech_command.is_some(), "max_request_mb": s.max_request_mb,
        })),
        Err(_) => Json(json!({ "signed_in": false, "setup": setup })),
    }
}

async fn login(State(app): State<Arc<App>>, visitor: Visitor, Body_(b): Body_) -> ApiResult<Response> {
    let (name, password) = (required(&b, "username")?, required(&b, "password")?);
    let app2 = app.clone();
    let (user, token) = match tokio::task::spawn_blocking(move || app2.access.login(&name, &password)).await.map_err(|e| ApiError::internal(e.to_string()))? {
        Ok(ok) => ok,
        Err(e) => {
            log::refused(format!("sign-in refused from {}", visitor.from));
            return Err(e);
        }
    };
    log::access(format!("{} signed in from {}", user.login, visitor.from));
    Ok((session(&app, &token, SESSION_SECONDS), Json(json!({ "name": user.name, "admin": user.role == Role::Admin }))).into_response())
}

async fn logout(State(app): State<Arc<App>>, _v: Visitor, headers: HeaderMap) -> Response {
    if let Some(token) = http::cookie(&headers) {
        app.access.logout(token);
    }
    (StatusCode::NO_CONTENT, session(&app, "", 0)).into_response()
}

/// Creates the first administrator: from this computer, or from another one with the code printed at the start.
async fn setup(State(app): State<Arc<App>>, visitor: Visitor, Body_(b): Body_) -> ApiResult<Response> {
    static ONE: tokio::sync::Mutex<u32> = tokio::sync::Mutex::const_new(0);
    let mut failures = ONE.lock().await;
    if app.access.has_admin() {
        return Err(ApiError::forbidden("an administrator already exists"));
    }
    if !visitor.here && (*failures >= 10 || !same(text(&b, "code")?.unwrap_or("").trim(), &app.setup_code)) {
        *failures += 1;
        log::refused(format!("wrong setup code from {}", visitor.from));
        return Err(ApiError::forbidden("wrong setup code: it is printed where the server was started"));
    }
    let (login, password) = (required(&b, "username")?, required(&b, "password")?);
    check_password_rules(&password)?;
    let name = text(&b, "name")?.unwrap_or(&login).to_string();
    let app2 = app.clone();
    let token = tokio::task::spawn_blocking(move || {
        let user = User { login: login.clone(), name, role: Role::Admin, web: true, api: true, password: hash_password(&password), ..Default::default() };
        app2.access.put_user(user)?;
        Ok::<_, ApiError>(app2.access.login(&login, &password)?.1)
    });
    let token = token.await.map_err(|e| ApiError::internal(e.to_string()))??;
    log::access(format!("first administrator created from {}", visitor.from));
    Ok((session(&app, &token, SESSION_SECONDS), Json(json!({ "admin": true }))).into_response())
}

// ---- chats ---------------------------------------------------------------------

/// Colleagues a chat can be shared with.
async fn people(State(app): State<Arc<App>>, who: Identity) -> Json<Value> {
    Json(app.access.users().iter().filter(|u| u.web && u.id != who.user).map(|u| json!({ "id": u.id, "name": u.name })).collect())
}

fn chat_row(app: &App, who: &Identity, id: &str, m: &crate::admin::ChatMeta) -> Value {
    let mine = m.owner == who.owner();
    let by = if mine { None } else { app.access.user(&m.owner).map(|u| u.name) };
    json!({ "id": id, "title": m.title, "updated": m.updated, "mine": mine, "by": by, "shared": if mine { json!(m.shared) } else { json!([]) } })
}

async fn chats(State(app): State<Arc<App>>, who: Identity) -> Json<Value> {
    Json(app.chats.list(who.owner()).iter().map(|(id, m)| chat_row(&app, &who, id, m)).collect())
}

async fn chat(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let (m, body) = app.chats.read(&id, who.owner())?;
    let mut out = chat_row(&app, &who, &id, &m);
    out["messages"] = body;
    Ok(Json(out))
}

async fn save_chat(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let shared: Option<Vec<String>> = match b.get("shared") {
        Some(v) => Some(serde_json::from_value(v.clone()).map_err(|_| ApiError::param("shared", "field 'shared' must be a list of user ids"))?),
        None => None,
    };
    if shared.iter().flatten().any(|u| app.access.user(u).is_none()) {
        return Err(ApiError::param("shared", "no such user"));
    }
    let body = b.get("messages");
    if body.is_some_and(|m| !m.is_array()) {
        return Err(ApiError::param("messages", "field 'messages' must be a list"));
    }
    let m = app.chats.write(&id, who.owner(), text(&b, "title")?, shared, body)?;
    Ok(Json(chat_row(&app, &who, &id, &m)))
}

async fn delete_chat(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>) -> ApiResult<StatusCode> {
    app.chats.delete(&id, who.owner())?;
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_stay_one_argument() {
        let a = arguments(r#""C:\Program Files\w.exe" -f {file}  -l {language} """#, &[("{file}", "a b.wav"), ("{language}", "it")]);
        assert_eq!(a, [r"C:\Program Files\w.exe", "-f", "a b.wav", "-l", "it", ""]);
        assert!(word("it-IT").is_ok() && word("-x").is_err() && word("a b").is_err());
    }
}
