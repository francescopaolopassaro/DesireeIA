// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The OpenAI-compatible routes under `/v1`.

use std::collections::HashMap;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::response::sse::Event as SseEvent;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine;
use futures_util::stream;
use serde_json::{json, Map, Value};

use crate::access::{random_hex, Identity};
use crate::error::{ApiError, ApiResult};
use crate::gen::{self, Answer, Event, Input, Request, Stats, ToolChoice};
use crate::http::{sse, Body_};
use crate::pool::{Group, Target};
use crate::state::{lock, unix_now, App, StoredResponse};
use crate::tools::{self, Call};
use crate::web;

type Fields = Map<String, Value>;

// ---- reading a request -------------------------------------------------------

fn field<'a>(b: &'a Fields, key: &str) -> Option<&'a Value> {
    b.get(key).filter(|v| !v.is_null())
}

pub fn text<'a>(b: &'a Fields, key: &str) -> ApiResult<Option<&'a str>> {
    field(b, key).map(|v| v.as_str().ok_or_else(|| ApiError::param(key, format!("field '{key}' must be a string")))).transpose()
}

pub fn flag(b: &Fields, key: &str, default: bool) -> ApiResult<bool> {
    field(b, key).map_or(Ok(default), |v| v.as_bool().ok_or_else(|| ApiError::param(key, format!("field '{key}' must be a boolean"))))
}

pub fn number(b: &Fields, key: &str, min: f64, max: f64) -> ApiResult<Option<f32>> {
    let Some(v) = field(b, key) else { return Ok(None) };
    let v = v.as_f64().ok_or_else(|| ApiError::param(key, format!("field '{key}' must be a number")))?;
    if !(min..=max).contains(&v) {
        return Err(ApiError::param(key, format!("field '{key}' must be between {min} and {max}")));
    }
    Ok(Some(v as f32))
}

pub fn integer(b: &Fields, key: &str) -> ApiResult<Option<i64>> {
    let Some(v) = field(b, key) else { return Ok(None) };
    v.as_i64().map(Some).ok_or_else(|| ApiError::param(key, format!("field '{key}' must be an integer")))
}

pub fn stops(v: Option<&Value>) -> ApiResult<Vec<String>> {
    let bad = || ApiError::param("stop", "field 'stop' must be a string or a list of strings");
    let list = match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(String::from).ok_or_else(bad)).collect::<ApiResult<_>>()?,
        _ => return Err(bad()),
    };
    Ok(list.into_iter().filter(|s| !s.is_empty()).collect())
}

/// The sampling fields every OpenAI route shares.
fn sampling(b: &Fields, r: &mut Request) -> ApiResult<()> {
    for key in ["mirostat", "mirostat_eta", "mirostat_tau", "typical_p"] {
        if field(b, key).is_some() {
            return Err(ApiError::unsupported(format!("sampling field '{key}' is not supported")).with(key));
        }
    }
    let int = |key: &str| integer(b, key).map(|v| v.map(|v| v.clamp(i32::MIN.into(), i32::MAX.into()) as i32));
    r.temperature = number(b, "temperature", 0.0, 100.0)?;
    r.top_p = number(b, "top_p", 0.0, 1.0)?;
    r.min_p = number(b, "min_p", 0.0, 1.0)?;
    r.top_k = int("top_k")?;
    r.frequency_penalty = number(b, "frequency_penalty", -2.0, 2.0)?;
    r.presence_penalty = number(b, "presence_penalty", -2.0, 2.0)?;
    r.repeat_penalty = number(b, "repeat_penalty", 0.0, 100.0)?;
    r.repeat_last_n = int("repeat_last_n")?;
    r.dry_multiplier = number(b, "dry_multiplier", 0.0, 100.0)?;
    r.seed = integer(b, "seed")?;
    r.stop = stops(b.get("stop"))?;
    for key in ["max_completion_tokens", "max_output_tokens", "max_tokens", "n_predict"] {
        if let Some(n) = integer(b, key)? {
            if n < 1 && key != "n_predict" {
                return Err(ApiError::param(key, format!("field '{key}' must be at least 1")));
            }
            r.max_tokens = Some(n.max(0) as usize);
            break;
        }
    }
    if let Some(v) = field(b, "logit_bias") {
        let map = v.as_object().ok_or_else(|| ApiError::param("logit_bias", "field 'logit_bias' must be an object of token id -> bias"))?;
        let mut bias = HashMap::new();
        for (k, v) in map {
            let id = k.parse::<i32>().ok().filter(|i| *i >= 0);
            let id = id.ok_or_else(|| ApiError::param("logit_bias", format!("logit_bias key {k:?} is not a token id")))?;
            let v = v.as_f64().filter(|v| (-100.0..=100.0).contains(v));
            bias.insert(id, v.ok_or_else(|| ApiError::param("logit_bias", "logit_bias values must be numbers from -100 to 100"))? as f32);
        }
        r.logit_bias = bias;
    }
    // One conversation keeps one key, so it goes back to the replica that has already read it.
    let key = text(b, "prompt_cache_key")?.or(text(b, "session_id")?).or(text(b, "user")?);
    r.cache_key = key.unwrap_or("").chars().take(200).collect();
    Ok(())
}

fn effort(level: Option<&str>, r: &mut Request) -> ApiResult<()> {
    (r.think, r.think_budget) = match level {
        None => return Ok(()),
        Some("none" | "minimal") => (Some(false), 0),
        Some("low") => (Some(true), 512),
        Some("medium") => (Some(true), 2048),
        Some("high" | "xhigh") => (Some(true), 0),
        Some(_) => return Err(ApiError::param("reasoning_effort", "expected none, minimal, low, medium, high or xhigh")),
    };
    Ok(())
}

fn schema(format: Option<&Value>) -> ApiResult<Option<String>> {
    let Some(f) = format.filter(|f| !f.is_null()) else { return Ok(None) };
    match f["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some("json".into())),
        Some("json_schema") => {
            // Nested in chat, flat in responses.
            let s = f.get("json_schema").unwrap_or(f).get("schema");
            Ok(Some(s.filter(|s| s.is_object()).map_or_else(|| "json".into(), Value::to_string)))
        }
        _ => Err(ApiError::unsupported("the format type must be 'text', 'json_object' or 'json_schema'").with("response_format")),
    }
}

fn tool_choice(v: Option<&Value>) -> ApiResult<ToolChoice> {
    Ok(match v {
        None | Some(Value::Null) => ToolChoice::Auto,
        Some(Value::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => return Err(ApiError::param("tool_choice", "expected auto, none, required or a function")),
        },
        Some(v) => match tools::function(v)["name"].as_str() {
            Some(name) => ToolChoice::Named(name.into()),
            None => return Err(ApiError::param("tool_choice", "expected auto, none, required or a function")),
        },
    })
}

fn tool_list(b: &Fields) -> ApiResult<Vec<Value>> {
    let Some(v) = field(b, "tools") else { return Ok(Vec::new()) };
    let list = v.as_array().ok_or_else(|| ApiError::param("tools", "field 'tools' must be a list"))?;
    let list: Vec<Value> = list.iter().filter(|t| !is_search(t)).cloned().collect();
    for t in &list {
        if t["type"].as_str().is_some_and(|k| k != "function") {
            return Err(ApiError::unsupported(format!("tool type {} is not supported: only functions and web search are", t["type"])).with("tools"));
        }
        if tools::function(t)["name"].as_str().is_none_or(str::is_empty) {
            return Err(ApiError::param("tools", "every tool needs a function name"));
        }
    }
    Ok(list)
}

fn is_search(tool: &Value) -> bool {
    tool["type"].as_str().is_some_and(|t| t.starts_with("web_search"))
}

/// Web search, asked for with `web_search_options` or with a tool of type `web_search`.
async fn searched(app: &App, who: &Identity, b: &Fields, r: &mut Request) -> ApiResult<Vec<web::Found>> {
    let tool = b.get("tools").and_then(Value::as_array).is_some_and(|t| t.iter().any(is_search));
    if !tool && field(b, "web_search_options").is_none() {
        return Ok(Vec::new());
    }
    app.access.admit(who)?;
    web::ground(&app.settings().search_url, r).await
}

/// `data:image/...;base64,` only: the server does not fetch addresses chosen by a client.
pub fn image(url: &str) -> ApiResult<Vec<u8>> {
    let data = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,"));
    let (_, data) = data.ok_or_else(|| ApiError::unsupported("images must be sent inside the request as a base64 data: URL"))?;
    base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|_| ApiError::invalid("an image is not valid base64"))
}

/// Flattens the content of a message, moving its images out.
fn content(v: &Value, images: &mut Vec<Vec<u8>>) -> ApiResult<String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("image_url") => images.push(image(p["image_url"]["url"].as_str().or(p["image_url"].as_str()).unwrap_or(""))?),
                    Some("input_image") => images.push(image(p["image_url"].as_str().unwrap_or(""))?),
                    Some("input_audio" | "file" | "input_file") => {
                        return Err(ApiError::unsupported("send audio to /v1/audio/transcriptions and documents as text").with("messages"))
                    }
                    _ => out += p["text"].as_str().or(p["refusal"].as_str()).or(p.as_str()).unwrap_or(""),
                }
            }
            Ok(out)
        }
        _ => Err(ApiError::param("messages", "message content must be a string or a list of parts")),
    }
}

/// Chat messages in the shape templates expect: text content, tool arguments as objects, tool results named.
pub fn messages(list: &[Value], images: &mut Vec<Vec<u8>>) -> ApiResult<Vec<Value>> {
    if list.is_empty() {
        return Err(ApiError::param("messages", "field 'messages' must be a non-empty list"));
    }
    let mut called: HashMap<String, String> = HashMap::new();
    let mut out = Vec::new();
    for (i, m) in list.iter().enumerate() {
        let role = match m["role"].as_str() {
            Some("developer") => "system",
            Some(r @ ("system" | "user" | "assistant" | "tool")) => r,
            Some("function") => "tool",
            _ => return Err(ApiError::param("messages", format!("messages[{i}].role must be system, developer, user, assistant or tool"))),
        };
        let mut item = json!({ "role": role, "content": content(&m["content"], images)? });
        if let Some(calls) = m["tool_calls"].as_array().filter(|c| !c.is_empty()) {
            let calls = calls.iter().map(|c| {
                let f = tools::function(c);
                let id = c["id"].as_str().unwrap_or("");
                called.insert(id.into(), f["name"].as_str().unwrap_or("").into());
                json!({ "id": id, "type": "function", "function": { "name": f["name"], "arguments": tools::as_object(&f["arguments"]) } })
            });
            item["tool_calls"] = calls.collect();
        }
        if role == "tool" {
            let id = m["tool_call_id"].as_str().unwrap_or("");
            item["tool_call_id"] = json!(id);
            item["name"] = m["name"].as_str().or(called.get(id).map(String::as_str)).unwrap_or("tool").into();
        }
        out.push(item);
    }
    Ok(out)
}

// ---- chat/completions --------------------------------------------------------

fn call_json(id: &str, c: &Call) -> Value {
    json!({ "id": id, "type": "function", "function": { "name": c.name, "arguments": c.arguments.to_string() } })
}

pub fn event(v: &Value) -> SseEvent {
    SseEvent::default().data(v.to_string())
}

fn failed(e: &ApiError) -> SseEvent {
    event(&e.body())
}

pub async fn chat(State(app): State<Arc<App>>, who: Identity, Body_(mut b): Body_) -> ApiResult<Response> {
    if let Some(list) = b.get_mut("messages").and_then(Value::as_array_mut) {
        crate::documents::inline(list).await?;
    }
    let list = field(&b, "messages").and_then(Value::as_array).ok_or_else(|| ApiError::param("messages", "field 'messages' must be a non-empty list"))?;
    let mut images = Vec::new();
    let mut r = Request::new(Input::Chat(messages(list, &mut images)?));
    r.images = images;
    sampling(&b, &mut r)?;
    r.schema = schema(b.get("response_format"))?;
    r.tools = tool_list(&b)?;
    r.tool_choice = tool_choice(b.get("tool_choice"))?;
    r.parallel_tools = flag(&b, "parallel_tool_calls", true)?;
    effort(text(&b, "reasoning_effort")?, &mut r)?;
    if let Some(n) = integer(&b, "reasoning_budget")? {
        r.think_budget = n.clamp(0, i32::MAX.into()) as i32;
    }
    if let Some(on) = field(&b, "think").and_then(Value::as_bool).or(b.get("chat_template_kwargs").and_then(|k| k["enable_thinking"].as_bool())) {
        r.think = Some(on);
    }
    if let Some(on) = &who.think {
        r.think = Some(on.load(std::sync::atomic::Ordering::Relaxed));
        // A whole file goes in one call.
        r.max_tokens.get_or_insert(16384);
    }
    let top = integer(&b, "top_logprobs")?;
    if top.is_some_and(|n| !(0..=16).contains(&n)) {
        return Err(ApiError::param("top_logprobs", "field 'top_logprobs' must be an integer from 0 to 16"));
    }
    if flag(&b, "logprobs", false)? {
        r.logprobs = Some(top.unwrap_or(0) as i32);
    } else if top.is_some_and(|n| n > 0) {
        return Err(ApiError::param("top_logprobs", "'top_logprobs' needs 'logprobs' to be true"));
    }
    let n = integer(&b, "n")?.unwrap_or(1);
    if !(1..=8).contains(&n) {
        return Err(ApiError::param("n", "field 'n' must be from 1 to 8"));
    }
    let raw = text(&b, "reasoning_format")? == Some("none");
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    let found = searched(&app, &who, &b, &mut r).await?;
    let (id, created) = (format!("chatcmpl-{}", random_hex(12)), unix_now());

    if flag(&b, "stream", false)? {
        if n > 1 {
            return Err(ApiError::unsupported("several choices ('n') cannot be streamed").with("n"));
        }
        let usage = b.get("stream_options").and_then(|o| o["include_usage"].as_bool()).unwrap_or(false);
        let events = gen::start(&app, &who, &target, r).await?;
        return Ok(sse(chat_stream(events, id, created, target.id, usage, raw, found)));
    }
    let mut choices = Vec::new();
    let mut total = Stats::default();
    for i in 0..n {
        let mut one = r.clone();
        one.seed = r.seed.map(|s| s + i);
        let a = gen::complete(&app, &who, &target, one).await?;
        let mut message = json!({ "role": "assistant", "content": a.text, "refusal": null });
        if raw && !a.reasoning.is_empty() {
            message["content"] = json!(format!("<think>{}</think>\n\n{}", a.reasoning, a.text));
        } else if !a.reasoning.is_empty() {
            message["reasoning_content"] = json!(a.reasoning);
        }
        if !found.is_empty() {
            message["annotations"] = web::annotations(&found);
        }
        if !a.calls.is_empty() {
            message["tool_calls"] = a.calls.iter().map(|(id, c)| call_json(id, c)).collect();
            if a.text.is_empty() {
                message["content"] = Value::Null;
            }
        }
        let logprobs = if r.logprobs.is_some() { json!({ "content": a.logprobs, "refusal": null }) } else { Value::Null };
        choices.push(json!({ "index": i, "message": message, "logprobs": logprobs, "finish_reason": a.stats.finish }));
        if i == 0 {
            total = a.stats;
        } else {
            total.completion += a.stats.completion;
            total.reasoning += a.stats.reasoning;
            total.completion_ms += a.stats.completion_ms;
        }
    }
    Ok(Json(json!({
        "id": id, "object": "chat.completion", "created": created, "model": target.id, "choices": choices,
        "usage": total.usage(), "timings": total.timings(), "system_fingerprint": fingerprint(),
    }))
    .into_response())
}

fn fingerprint() -> String {
    format!("desireeia-{}", desireeia::version().unwrap_or_default())
}

fn chat_stream(events: gen::Events, id: String, created: u64, model: String, usage: bool, raw: bool, found: Vec<web::Found>) -> impl futures_util::Stream<Item = SseEvent> {
    let chunk = move |delta: Value, finish: Value, logprobs: Value| {
        json!({ "id": id, "object": "chat.completion.chunk", "created": created, "model": model, "system_fingerprint": fingerprint(),
                "choices": [{ "index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish }] })
    };
    // Position in the stream: calls sent, whether a raw reasoning block is open, whether it ended.
    stream::unfold((events, 0, false, false), move |(mut events, mut calls, mut open, ended)| {
        let (chunk, found) = (chunk.clone(), found.clone());
        async move {
            if ended {
                return None;
            }
            let null = Value::Null;
            let out = match events.next().await? {
                Event::Started => {
                    let mut first = json!({ "role": "assistant", "content": "" });
                    if !found.is_empty() {
                        first["annotations"] = web::annotations(&found);
                    }
                    vec![event(&chunk(first, null.clone(), null))]
                }
                Event::Text(t, logprobs) => {
                    let t = if std::mem::take(&mut open) { format!("</think>\n\n{t}") } else { t };
                    let lp = if logprobs.is_empty() { Value::Null } else { json!({ "content": logprobs }) };
                    vec![event(&chunk(json!({ "content": t }), null, lp))]
                }
                Event::Reasoning(t) if raw => {
                    let t = if open { t } else { format!("<think>{t}") };
                    open = true;
                    vec![event(&chunk(json!({ "content": t }), null.clone(), null))]
                }
                Event::Reasoning(t) => vec![event(&chunk(json!({ "reasoning_content": t }), null.clone(), null))],
                Event::Call { id, call } => {
                    let mut c = call_json(&id, &call);
                    c["index"] = json!(calls);
                    calls += 1;
                    vec![event(&chunk(json!({ "tool_calls": [c] }), null.clone(), null))]
                }
                Event::Done(stats) => {
                    let mut last = chunk(json!({}), json!(stats.finish), null);
                    last["timings"] = stats.timings();
                    let mut out = vec![event(&last)];
                    if usage {
                        last["choices"] = json!([]);
                        last["usage"] = stats.usage();
                        out.push(event(&last));
                    }
                    out.push(SseEvent::default().data("[DONE]"));
                    return Some((stream::iter(out), (events, calls, open, true)));
                }
                Event::Failed(e) => return Some((stream::iter(vec![failed(&e)]), (events, calls, open, true))),
            };
            Some((stream::iter(out), (events, calls, open, false)))
        }
    })
    .flatten_()
}

trait Flatten_: futures_util::Stream + Sized {
    fn flatten_(self) -> futures_util::stream::Flatten<Self>
    where
        Self::Item: futures_util::Stream,
    {
        futures_util::StreamExt::flatten(self)
    }
}
impl<S: futures_util::Stream> Flatten_ for S {}

// ---- completions ---------------------------------------------------------------

pub async fn completions(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Response> {
    let bad = || ApiError::param("prompt", "field 'prompt' must be a string, a list of strings or a list of tokens");
    let token = |v: &Value| v.as_i64().and_then(|t| i32::try_from(t).ok()).filter(|t| *t >= 0);
    let prompts: Vec<Input> = match field(&b, "prompt").ok_or_else(bad)? {
        Value::String(s) => vec![Input::Raw(s.clone())],
        Value::Array(a) if a.iter().all(Value::is_i64) && !a.is_empty() => {
            vec![Input::Tokens(a.iter().map(|v| token(v).ok_or_else(bad)).collect::<ApiResult<_>>()?)]
        }
        Value::Array(a) if !a.is_empty() && a.len() <= 32 => {
            a.iter().map(|s| s.as_str().map(|s| Input::Raw(s.into())).ok_or_else(bad)).collect::<ApiResult<_>>()?
        }
        _ => return Err(bad()),
    };
    for key in ["suffix", "logprobs"] {
        if field(&b, key).is_some_and(|v| *v != json!(false) && *v != json!("")) {
            return Err(ApiError::unsupported(format!("'{key}' is not available on /v1/completions")).with(key));
        }
    }
    if integer(&b, "best_of")?.is_some_and(|n| n != 1) || integer(&b, "n")?.is_some_and(|n| n != 1) {
        return Err(ApiError::unsupported("this route gives one choice per prompt").with("n"));
    }
    let echo = flag(&b, "echo", false)?;
    let mut r = Request::new(prompts[0].clone());
    sampling(&b, &mut r)?;
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    let (id, created) = (format!("cmpl-{}", random_hex(12)), unix_now());
    let start_text = |p: &Input| if let (true, Input::Raw(s)) = (echo, p) { s.clone() } else { String::new() };

    if flag(&b, "stream", false)? {
        if prompts.len() > 1 {
            return Err(ApiError::unsupported("several prompts cannot be streamed").with("prompt"));
        }
        let usage = b.get("stream_options").and_then(|o| o["include_usage"].as_bool()).unwrap_or(false);
        let echoed = start_text(&prompts[0]);
        let events = gen::start(&app, &who, &target, r).await?;
        let chunk = move |text: &str, finish: Value| {
            json!({ "id": id, "object": "text_completion", "created": created, "model": target.id,
                    "choices": [{ "index": 0, "text": text, "logprobs": null, "finish_reason": finish }] })
        };
        let out = stream::unfold((events, false), move |(mut events, ended)| {
            let (chunk, echoed) = (chunk.clone(), echoed.clone());
            async move {
                if ended {
                    return None;
                }
                let (out, ended) = match events.next().await? {
                    Event::Started if !echoed.is_empty() => (vec![event(&chunk(&echoed, Value::Null))], false),
                    Event::Text(t, _) | Event::Reasoning(t) => (vec![event(&chunk(&t, Value::Null))], false),
                    Event::Done(stats) => {
                        let mut last = chunk("", json!(stats.finish));
                        last["timings"] = stats.timings();
                        let mut out = vec![event(&last)];
                        if usage {
                            last["choices"] = json!([]);
                            last["usage"] = stats.usage();
                            out.push(event(&last));
                        }
                        out.push(SseEvent::default().data("[DONE]"));
                        (out, true)
                    }
                    Event::Failed(e) => (vec![failed(&e)], true),
                    _ => (vec![], false),
                };
                Some((stream::iter(out), (events, ended)))
            }
        });
        return Ok(sse(out.flatten_()));
    }
    let mut choices = Vec::new();
    let mut total = Stats::default();
    for (i, p) in prompts.into_iter().enumerate() {
        let before = start_text(&p);
        let a = gen::complete(&app, &who, &target, Request { input: p, ..r.clone() }).await?;
        choices.push(json!({ "index": i, "text": format!("{before}{}{}", a.reasoning, a.text), "logprobs": null, "finish_reason": a.stats.finish }));
        total.prompt += a.stats.prompt;
        total.cached += a.stats.cached;
        total.completion += a.stats.completion;
        total.prompt_ms += a.stats.prompt_ms;
        total.completion_ms += a.stats.completion_ms;
    }
    Ok(Json(json!({ "id": id, "object": "text_completion", "created": created, "model": target.id, "choices": choices,
                    "usage": total.usage(), "timings": total.timings() }))
    .into_response())
}

// ---- embeddings ----------------------------------------------------------------

/// One normalised vector per text, and the tokens read.
pub async fn embed(app: &Arc<App>, who: &Identity, target: &Target, texts: Vec<String>) -> ApiResult<(Vec<Vec<f32>>, usize)> {
    app.access.admit(who)?;
    if !target.group.info.embedding {
        return Err(ApiError::unsupported(format!("{:?} does not make embeddings: use an encoder model", target.id)).with("model"));
    }
    let cancel = crate::pool::Cancel::default();
    let _stop = crate::pool::CancelOnDrop(cancel.clone());
    let stop = cancel.clone();
    let result = app
        .pool
        .run(&target.group, who.owner(), "", &cancel, move |loaded| {
            let mut tokens = 0;
            let mut out = Vec::new();
            for text in &texts {
                if stop.is_cancelled() {
                    break;
                }
                let ids = loaded.model.tokenize(text, true)?;
                if ids.len() > loaded.context {
                    let message = format!("a text has {} tokens and this model accepts {}", ids.len(), loaded.context);
                    return Err(ApiError::new(400, "invalid_request_error", "context_length_exceeded", message).with("input"));
                }
                tokens += ids.len();
                let rows = loaded.model.embed(&ids)?;
                let mut mean = vec![0f32; rows.first().map_or(0, Vec::len)];
                rows.iter().for_each(|r| mean.iter_mut().zip(r).for_each(|(m, v)| *m += v));
                let norm = mean.iter().map(|v| v * v).sum::<f32>().sqrt();
                if norm > 0.0 {
                    mean.iter_mut().for_each(|v| *v /= norm);
                }
                out.push(mean);
            }
            Ok((out, tokens))
        })
        .await?;
    app.access.used(who, result.1 as u64, 0, 0);
    Ok(result)
}

/// Cuts a vector to its first `n` values and normalises it again.
fn shorten(v: &mut Vec<f32>, n: usize) {
    v.truncate(n);
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

pub async fn embeddings(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let bad = || ApiError::param("input", "field 'input' must be a string or a list of strings");
    let texts: Vec<String> = match field(&b, "input").or(field(&b, "content")).ok_or_else(bad)? {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) if !a.is_empty() && a.len() <= 2048 => a.iter().map(|s| s.as_str().map(String::from).ok_or_else(bad)).collect::<ApiResult<_>>()?,
        _ => return Err(bad()),
    };
    let packed = match text(&b, "encoding_format")? {
        None | Some("float") => false,
        Some("base64") => true,
        _ => return Err(ApiError::param("encoding_format", "expected 'float' or 'base64'")),
    };
    let size = integer(&b, "dimensions")?;
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    let (mut vectors, tokens) = embed(&app, &who, &target, texts).await?;
    if let Some(n) = size {
        if n < 1 || vectors.first().is_some_and(|v| n as usize > v.len()) {
            return Err(ApiError::param("dimensions", "'dimensions' is out of range for this model"));
        }
        vectors.iter_mut().for_each(|v| shorten(v, n as usize));
    }
    let data = vectors.iter().enumerate().map(|(i, v)| {
        let value = if packed {
            let raw: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            json!(base64::engine::general_purpose::STANDARD.encode(raw))
        } else {
            json!(v)
        };
        json!({ "object": "embedding", "index": i, "embedding": value })
    });
    Ok(Json(json!({ "object": "list", "data": data.collect::<Vec<_>>(), "model": target.id,
                    "usage": { "prompt_tokens": tokens, "total_tokens": tokens } })))
}

// ---- models --------------------------------------------------------------------

pub fn model_json(g: &Group) -> Value {
    json!({
        "id": g.id, "object": "model", "created": created(g), "owned_by": "desireeia",
        "meta": { "state": g.state(), "error": g.error(), "info": g.info, "placement": g.placements() },
        "replicas": g.replicas(),
    })
}

fn created(g: &Group) -> u64 {
    let t = std::fs::metadata(&g.path).and_then(|m| m.modified()).ok();
    t.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())
}

pub async fn models(State(app): State<Arc<App>>, who: Identity) -> Json<Value> {
    let groups = app.pool.groups();
    let mut data: Vec<Value> = groups.iter().filter(|g| who.allows(&g.id)).map(|g| model_json(g)).collect();
    for (id, v) in app.pool.variants() {
        if let Some(g) = groups.iter().find(|g| g.id == v.from && (who.allows(&g.id) || who.allows(&id))) {
            data.push(json!({ "id": id, "object": "model", "created": created(g), "owned_by": "desireeia", "parent": g.id }));
        }
    }
    Json(json!({ "object": "list", "data": data }))
}

pub async fn model(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let t = app.pool.resolve(Some(&id), &who)?;
    let mut out = model_json(&t.group);
    out["id"] = json!(t.id);
    Ok(Json(out))
}

// ---- responses -----------------------------------------------------------------

/// Turns the items of a responses request into chat messages.
fn response_input(input: &Value, images: &mut Vec<Vec<u8>>) -> ApiResult<Vec<Value>> {
    let items = match input {
        Value::String(s) => return Ok(vec![json!({ "role": "user", "content": s })]),
        Value::Array(a) => a,
        _ => return Err(ApiError::param("input", "field 'input' must be a string or a list of items")),
    };
    let mut chat: Vec<Value> = Vec::new();
    for item in items {
        match item["type"].as_str().unwrap_or("message") {
            "message" => chat.push(json!({ "role": item["role"], "content": item["content"] })),
            "function_call" => {
                let call = json!({ "id": item["call_id"], "type": "function", "function": { "name": item["name"], "arguments": item["arguments"] } });
                match chat.last_mut().filter(|m| m["role"] == "assistant") {
                    Some(m) if m["tool_calls"].is_array() => m["tool_calls"].as_array_mut().expect("checked").push(call),
                    Some(m) => m["tool_calls"] = json!([call]),
                    None => chat.push(json!({ "role": "assistant", "content": "", "tool_calls": [call] })),
                }
            }
            "function_call_output" => {
                let out = &item["output"];
                let out = if out.is_string() || out.is_array() { out.clone() } else { json!(out.to_string()) };
                chat.push(json!({ "role": "tool", "tool_call_id": item["call_id"], "content": out }));
            }
            "reasoning" => {}
            other => return Err(ApiError::unsupported(format!("input item type '{other}' is not supported")).with("input")),
        }
    }
    messages(&chat, images)
}

struct Response_ {
    body: Value,
    owner: String,
    store: bool,
    history: Vec<Value>,
    input: Vec<Value>,
}

impl Response_ {
    fn output(a: &Answer, ids: &[String; 2]) -> Vec<Value> {
        let mut out = Vec::new();
        if !a.reasoning.is_empty() {
            out.push(json!({ "type": "reasoning", "id": ids[0], "status": "completed", "summary": [],
                             "content": [{ "type": "reasoning_text", "text": a.reasoning }] }));
        }
        if !a.text.is_empty() || a.calls.is_empty() {
            out.push(json!({ "type": "message", "id": ids[1], "status": "completed", "role": "assistant",
                             "content": [{ "type": "output_text", "text": a.text, "annotations": [] }] }));
        }
        out.extend(a.calls.iter().map(|(id, c)| json!({ "type": "function_call", "id": id.replace("call_", "fc_"), "call_id": id,
                                                        "status": "completed", "name": c.name, "arguments": c.arguments.to_string() })));
        out
    }

    fn finish(mut self, app: &App, a: &Answer, ids: &[String; 2]) -> Value {
        let s = &a.stats;
        let cut = s.finish == "length";
        self.body["status"] = json!(if cut { "incomplete" } else { "completed" });
        self.body["incomplete_details"] = if cut { json!({ "reason": "max_output_tokens" }) } else { Value::Null };
        self.body["output"] = json!(Self::output(a, ids));
        self.body["usage"] = json!({
            "input_tokens": s.prompt, "input_tokens_details": { "cached_tokens": s.cached },
            "output_tokens": s.completion, "output_tokens_details": { "reasoning_tokens": s.reasoning },
            "total_tokens": s.prompt + s.completion,
        });
        if self.store {
            let mut answer = json!({ "role": "assistant", "content": a.text });
            if !a.calls.is_empty() {
                answer["tool_calls"] = a.calls.iter().map(|(id, c)| call_json(id, c)).collect();
            }
            self.history.push(answer);
            let id = self.body["id"].as_str().unwrap_or("").to_string();
            let kept = StoredResponse { owner: self.owner, body: self.body.clone(), messages: self.history, input: self.input };
            lock(&app.responses).put(id, kept);
        }
        self.body
    }
}

pub async fn responses(State(app): State<Arc<App>>, who: Identity, Body_(mut b): Body_) -> ApiResult<Response> {
    if let Some(list) = b.get_mut("input").and_then(Value::as_array_mut) {
        crate::documents::inline(list).await?;
    }
    if flag(&b, "background", false)? {
        return Err(ApiError::unsupported("'background' is not available: stream the answer instead").with("background"));
    }
    let input = field(&b, "input").ok_or_else(|| ApiError::param("input", "field 'input' is required"))?;
    let mut images = Vec::new();
    let new = response_input(input, &mut images)?;
    let mut history = Vec::new();
    let previous = text(&b, "previous_response_id")?;
    if let Some(id) = previous {
        let kept = lock(&app.responses);
        let old = kept.get(id, who.owner()).ok_or_else(|| {
            ApiError::new(404, "invalid_request_error", "previous_response_not_found", format!("no stored response {id:?}")).with("previous_response_id")
        })?;
        history = old.messages.clone();
    }
    history.extend(new);
    let mut sent = history.clone();
    if let Some(i) = text(&b, "instructions")? {
        sent.insert(0, json!({ "role": "system", "content": i }));
    }
    let mut r = Request::new(Input::Chat(sent));
    r.images = images;
    sampling(&b, &mut r)?;
    r.schema = schema(b.get("text").map(|t| &t["format"]))?;
    r.tools = tool_list(&b)?;
    r.tool_choice = tool_choice(b.get("tool_choice"))?;
    r.parallel_tools = flag(&b, "parallel_tool_calls", true)?;
    effort(b.get("reasoning").and_then(|v| v["effort"].as_str()), &mut r)?;
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    searched(&app, &who, &b, &mut r).await?;
    let or = |k: &str, d: Value| field(&b, k).cloned().unwrap_or(d);
    let id = format!("resp_{}", random_hex(16));
    let input_items = match input {
        Value::Array(a) => a.clone(),
        _ => vec![json!({ "type": "message", "role": "user", "content": [{ "type": "input_text", "text": input }] })],
    };
    let made = Response_ {
        body: json!({
            "id": id, "object": "response", "created_at": unix_now(), "status": "in_progress", "error": null, "incomplete_details": null,
            "instructions": b.get("instructions"), "max_output_tokens": b.get("max_output_tokens"), "model": target.id, "output": [],
            "parallel_tool_calls": r.parallel_tools, "previous_response_id": previous, "reasoning": or("reasoning", json!({ "effort": null, "summary": null })),
            "store": or("store", json!(true)), "temperature": or("temperature", json!(app.settings().temperature)),
            "text": or("text", json!({ "format": { "type": "text" } })), "tool_choice": or("tool_choice", json!("auto")), "tools": r.tools,
            "top_p": or("top_p", json!(app.settings().top_p)), "truncation": "disabled", "usage": null, "metadata": or("metadata", json!({})),
            "prompt_cache_key": b.get("prompt_cache_key"),
        }),
        owner: who.owner().into(),
        store: flag(&b, "store", true)?,
        history,
        input: input_items,
    };
    let ids = [format!("rs_{}", random_hex(12)), format!("msg_{}", random_hex(12))];
    if !flag(&b, "stream", false)? {
        let a = gen::complete(&app, &who, &target, r).await?;
        return Ok(Json(made.finish(&app, &a, &ids)).into_response());
    }
    let events = gen::start(&app, &who, &target, r).await?;
    let state = ResponseStream { app, made: Some(made), ids, answer: Answer::default(), seq: 0, open: None, index: 0 };
    let out = stream::unfold((events, state), |(mut events, mut s)| async move {
        s.made.as_ref()?;
        let e = events.next().await?;
        let out = s.step(e);
        Some((stream::iter(out), (events, s)))
    });
    Ok(sse(out.flatten_()))
}

/// The tokens a request would read.
pub async fn count_input(State(app): State<Arc<App>>, who: Identity, Body_(b): Body_) -> ApiResult<Json<Value>> {
    let input = field(&b, "input").ok_or_else(|| ApiError::param("input", "field 'input' is required"))?;
    let mut list = response_input(input, &mut Vec::new())?;
    if let Some(i) = text(&b, "instructions")? {
        list.insert(0, json!({ "role": "system", "content": i }));
    }
    let mut r = Request::new(Input::Chat(list));
    r.tools = tool_list(&b)?;
    app.access.admit(&who)?;
    let target = app.pool.resolve(text(&b, "model")?, &who)?;
    let n = gen::count(&app, &who, &target, r).await?;
    Ok(Json(json!({ "object": "response.input_tokens", "input_tokens": n })))
}

struct ResponseStream {
    app: Arc<App>,
    made: Option<Response_>,
    ids: [String; 2],
    answer: Answer,
    seq: u32,
    /// The item being written: 0 = reasoning, 1 = message.
    open: Option<usize>,
    index: usize,
}

impl ResponseStream {
    fn event(&mut self, kind: &str, mut v: Value) -> SseEvent {
        v["type"] = json!(kind);
        v["sequence_number"] = json!(self.seq);
        self.seq += 1;
        SseEvent::default().event(kind).data(v.to_string())
    }

    fn close(&mut self, out: &mut Vec<SseEvent>) {
        let Some(which) = self.open.take() else { return };
        let (id, i) = (self.ids[which].clone(), self.index);
        let whole = Answer { text: String::new(), reasoning: String::new(), ..Default::default() };
        let (whole, name, part) = if which == 0 {
            (Answer { reasoning: self.answer.reasoning.clone(), calls: vec![(String::new(), Call { name: String::new(), arguments: json!({}) })], ..whole }, "reasoning_text", json!({ "type": "reasoning_text", "text": self.answer.reasoning }))
        } else {
            (Answer { text: self.answer.text.clone(), ..whole }, "output_text", json!({ "type": "output_text", "text": self.answer.text, "annotations": [] }))
        };
        let item = Response_::output(&whole, &self.ids).remove(0);
        out.push(self.event(&format!("response.{name}.done"), json!({ "item_id": id, "output_index": i, "content_index": 0, "text": part["text"] })));
        out.push(self.event("response.content_part.done", json!({ "item_id": id, "output_index": i, "content_index": 0, "part": part })));
        out.push(self.event("response.output_item.done", json!({ "output_index": i, "item": item })));
        self.index += 1;
    }

    fn write(&mut self, which: usize, t: &str, out: &mut Vec<SseEvent>) {
        if self.open != Some(which) {
            self.close(out);
            self.open = Some(which);
            let (id, i) = (self.ids[which].clone(), self.index);
            let (item, part) = if which == 0 {
                (json!({ "type": "reasoning", "id": id, "status": "in_progress", "summary": [], "content": [] }), json!({ "type": "reasoning_text", "text": "" }))
            } else {
                (json!({ "type": "message", "id": id, "status": "in_progress", "role": "assistant", "content": [] }), json!({ "type": "output_text", "text": "", "annotations": [] }))
            };
            out.push(self.event("response.output_item.added", json!({ "output_index": i, "item": item })));
            out.push(self.event("response.content_part.added", json!({ "item_id": id, "output_index": i, "content_index": 0, "part": part })));
        }
        let name = ["response.reasoning_text.delta", "response.output_text.delta"][which];
        let v = json!({ "item_id": self.ids[which], "output_index": self.index, "content_index": 0, "delta": t });
        out.push(self.event(name, v));
    }

    fn step(&mut self, e: Event) -> Vec<SseEvent> {
        let mut out = Vec::new();
        match e {
            Event::Started => {
                let body = self.made.as_ref().map_or(Value::Null, |m| m.body.clone());
                out.push(self.event("response.created", json!({ "response": body })));
                out.push(self.event("response.in_progress", json!({ "response": body })));
            }
            Event::Text(t, _) => {
                self.answer.text += &t;
                self.write(1, &t, &mut out);
            }
            Event::Reasoning(t) => {
                self.answer.reasoning += &t;
                self.write(0, &t, &mut out);
            }
            Event::Call { id, call } => {
                self.close(&mut out);
                let one = Answer { calls: vec![(id.clone(), call.clone())], ..Default::default() };
                let item = Response_::output(&one, &self.ids).remove(0);
                let (i, item_id, args) = (self.index, item["id"].clone(), item["arguments"].clone());
                let mut empty = item.clone();
                empty["arguments"] = json!("");
                empty["status"] = json!("in_progress");
                out.push(self.event("response.output_item.added", json!({ "output_index": i, "item": empty })));
                out.push(self.event("response.function_call_arguments.delta", json!({ "item_id": item_id, "output_index": i, "delta": args })));
                out.push(self.event("response.function_call_arguments.done", json!({ "item_id": item_id, "output_index": i, "arguments": args })));
                out.push(self.event("response.output_item.done", json!({ "output_index": i, "item": item })));
                self.index += 1;
                self.answer.calls.push((id, call));
            }
            Event::Done(stats) => {
                if self.answer.text.is_empty() && self.answer.calls.is_empty() {
                    self.write(1, "", &mut out);
                }
                self.close(&mut out);
                let kind = if stats.finish == "length" { "response.incomplete" } else { "response.completed" };
                self.answer.stats = stats;
                if let Some(made) = self.made.take() {
                    let body = made.finish(&self.app, &self.answer, &self.ids);
                    out.push(self.event(kind, json!({ "response": body })));
                }
            }
            Event::Failed(e) => {
                if let Some(mut made) = self.made.take() {
                    made.body["status"] = json!("failed");
                    made.body["error"] = json!({ "code": e.code, "message": e.message });
                    out.push(self.event("response.failed", json!({ "response": made.body })));
                }
            }
        }
        out
    }
}

fn no_response(id: &str) -> ApiError {
    ApiError::not_found(format!("no stored response {id:?}"))
}

pub async fn get_response(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    lock(&app.responses).get(&id, who.owner()).map(|r| Json(r.body.clone())).ok_or_else(|| no_response(&id))
}

pub async fn response_items(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    let kept = lock(&app.responses);
    let r = kept.get(&id, who.owner()).ok_or_else(|| no_response(&id))?;
    Ok(Json(json!({ "object": "list", "data": r.input, "has_more": false })))
}

pub async fn delete_response(State(app): State<Arc<App>>, who: Identity, Path(id): Path<String>) -> ApiResult<Json<Value>> {
    if !lock(&app.responses).remove(&id, who.owner()) {
        return Err(no_response(&id));
    }
    Ok(Json(json!({ "id": id, "object": "response.deleted", "deleted": true })))
}
