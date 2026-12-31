// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! One generation, shared by every API: prompt, sampling, reasoning, tool calls, limits and accounting.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use desireeia::{Image, LocalModel, SamplingExtras, SamplingOptions, StopSequenceScanner, Utf8Stream};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::access::{random_hex, Identity};
use crate::config::Settings;
use crate::error::{ApiError, ApiResult};
use crate::pool::{Cancel, CancelOnDrop, Loaded, ModelInfo, Target};
use crate::state::{App, Metrics};
use crate::tools::{self, Call};

const THINK: &str = "<think>";
const THINK_END: &str = "</think>";
const IMAGE: &str = "<image>";

#[derive(Clone, Debug)]
pub enum Input {
    /// OpenAI-shaped messages with plain text content.
    Chat(Vec<Value>),
    /// Text or tokens continued as they are.
    Raw(String),
    Tokens(Vec<i32>),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// What a request asks for; `None` = the setting of the server.
#[derive(Clone, Debug)]
pub struct Request {
    pub input: Input,
    pub images: Vec<Vec<u8>>,
    pub tools: Vec<Value>,
    pub tool_choice: ToolChoice,
    pub parallel_tools: bool,
    pub think: Option<bool>,
    pub think_budget: i32,
    /// `Some("json")` = any JSON value.
    pub schema: Option<String>,
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<i32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub dry_multiplier: Option<f32>,
    pub seed: Option<i64>,
    /// 0 = as long as the context allows.
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub logit_bias: HashMap<i32, f32>,
    pub logprobs: Option<i32>,
    /// Requests with the same key go to the same replica, where their prompt is already read.
    pub cache_key: String,
}

impl Request {
    pub fn new(input: Input) -> Self {
        Self {
            input,
            images: Vec::new(),
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tools: true,
            think: None,
            think_budget: 0,
            schema: None,
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repeat_penalty: None,
            repeat_last_n: None,
            frequency_penalty: None,
            presence_penalty: None,
            dry_multiplier: None,
            seed: None,
            max_tokens: None,
            stop: Vec::new(),
            logit_bias: HashMap::new(),
            logprobs: None,
            cache_key: String::new(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// All the tokens of the prompt, `cached` included.
    pub prompt: usize,
    pub cached: usize,
    pub completion: usize,
    pub reasoning: usize,
    pub prompt_ms: f64,
    pub completion_ms: f64,
    pub finish: &'static str,
    /// The stop sequence met, for the APIs that report it.
    pub stopped_by: Option<String>,
}

impl Stats {
    /// Tokens per second while writing: the first one comes with the reading of the prompt.
    pub fn speed(&self) -> f64 {
        self.completion.saturating_sub(1) as f64 / (self.completion_ms / 1000.0).max(0.001)
    }

    pub fn usage(&self) -> Value {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.prompt + self.completion,
            "prompt_tokens_details": { "cached_tokens": self.cached },
            "completion_tokens_details": { "reasoning_tokens": self.reasoning },
        })
    }
    pub fn timings(&self) -> Value {
        let read = self.prompt - self.cached;
        let per_second = |n: usize, ms: f64| if ms > 0.0 { (n as f64 / ms * 100_000.0).round() / 100.0 } else { 0.0 };
        let round = |v: f64| (v * 1000.0).round() / 1000.0;
        json!({
            "prompt_n": read,
            "predicted_n": self.completion,
            "prompt_ms": round(self.prompt_ms),
            "predicted_ms": round(self.completion_ms),
            "total_ms": round(self.prompt_ms + self.completion_ms),
            "prompt_per_second": per_second(read, self.prompt_ms),
            "predicted_per_second": per_second(self.completion, self.completion_ms),
        })
    }
}

#[derive(Clone, Debug)]
pub enum Event {
    /// The prompt was read.
    Started,
    Text(String, Vec<Value>),
    Reasoning(String),
    Call { id: String, call: Call },
    Done(Stats),
    Failed(ApiError),
}

/// Events of one generation. Dropping it stops the generation.
pub struct Events {
    receive: mpsc::Receiver<Event>,
    first: Option<Event>,
    _stop: CancelOnDrop,
}

impl Events {
    pub async fn next(&mut self) -> Option<Event> {
        match self.first.take() {
            Some(e) => Some(e),
            None => self.receive.recv().await,
        }
    }
}

/// The whole answer, for replies that are not streamed.
#[derive(Clone, Debug, Default)]
pub struct Answer {
    pub text: String,
    pub reasoning: String,
    pub calls: Vec<(String, Call)>,
    pub logprobs: Vec<Value>,
    pub stats: Stats,
}

/// Queues a generation and returns once the prompt was read, so that a refusal still has its HTTP status.
pub async fn start(app: &Arc<App>, who: &Identity, target: &Target, request: Request) -> ApiResult<Events> {
    app.access.admit(who)?;
    let (send, receive) = mpsc::channel(256);
    let cancel = Cancel::default();
    let mut events = Events { receive, first: None, _stop: CancelOnDrop(cancel.clone()) };
    let (app, who, target) = (app.clone(), who.clone(), target.clone());
    let settings = app.settings();
    tokio::spawn(async move {
        let _active = app.active.enter(&who, &target.id);
        let affinity = match request.cache_key.as_str() {
            "" => String::new(),
            key => format!("{}/{key}", who.owner()),
        };
        let (out, stop, info) = (send.clone(), cancel.clone(), target.group.info.clone());
        let (mut request, writer) = (request, app.clone());
        apply_variant(&mut request, &target);
        let result = app
            .pool
            .run(&target.group, who.owner(), &affinity, &cancel, move |loaded| {
                let mut stats = Stats::default();
                let result = generate(loaded, &info, &settings, request, &stop, &mut stats, &writer.metrics, &mut |e| out.blocking_send(e).is_ok());
                // What was already computed counts, also for a client that left.
                Ok((stats, result))
            })
            .await;
        let last = match result {
            Ok((stats, result)) => {
                app.access.used(&who, stats.prompt as u64, stats.cached as u64, stats.completion as u64);
                app.metrics.generation(&target.id, &stats);
                match result {
                    Ok(()) => Event::Done(stats),
                    Err(e) => Event::Failed(e),
                }
            }
            Err(e) => Event::Failed(e),
        };
        let _ = send.send(last).await;
    });
    match events.next().await {
        Some(Event::Failed(e)) => Err(e),
        Some(e) => {
            events.first = Some(e);
            Ok(events)
        }
        None => Err(ApiError::internal("the generation stopped")),
    }
}

pub async fn complete(app: &Arc<App>, who: &Identity, target: &Target, request: Request) -> ApiResult<Answer> {
    let mut events = start(app, who, target, request).await?;
    let mut answer = Answer::default();
    while let Some(e) = events.next().await {
        match e {
            Event::Started => {}
            Event::Text(t, logprobs) => {
                answer.text += &t;
                answer.logprobs.extend(logprobs);
            }
            Event::Reasoning(t) => answer.reasoning += &t,
            Event::Call { id, call } => answer.calls.push((id, call)),
            Event::Done(stats) => {
                answer.stats = stats;
                return Ok(answer);
            }
            Event::Failed(e) => return Err(e),
        }
    }
    Err(ApiError::internal("the generation stopped"))
}

/// The tokens a request would read, images excluded.
pub async fn count(app: &Arc<App>, who: &Identity, target: &Target, mut r: Request) -> ApiResult<usize> {
    apply_variant(&mut r, target);
    let info = target.group.info.clone();
    app.pool
        .run(&target.group, who.owner(), "", &Cancel::default(), move |loaded| match &r.input {
            Input::Chat(m) => {
                let p = prompt_of(&loaded.model, &info, &r, m)?;
                Ok(loaded.model.tokenize(&p.text, true)?.len())
            }
            Input::Raw(t) => Ok(loaded.model.tokenize(t, true)?.len()),
            Input::Tokens(t) => Ok(t.len()),
        })
        .await
}

/// A saved variant gives its system prompt and parameters where the request has none.
fn apply_variant(r: &mut Request, target: &Target) {
    let Some(v) = &target.variant else { return };
    if let (Some(system), Input::Chat(messages)) = (&v.system, &mut r.input) {
        if messages.first().is_none_or(|m| m["role"] != "system") {
            messages.insert(0, json!({ "role": "system", "content": system }));
        }
    }
    let float = |k: &str| v.parameters.get(k).and_then(Value::as_f64).map(|x| x as f32);
    let int = |k: &str| v.parameters.get(k).and_then(Value::as_i64);
    r.temperature = r.temperature.or(float("temperature"));
    r.top_p = r.top_p.or(float("top_p"));
    r.top_k = r.top_k.or(int("top_k").map(|x| x as i32));
    r.min_p = r.min_p.or(float("min_p"));
    r.repeat_penalty = r.repeat_penalty.or(float("repeat_penalty"));
    r.seed = r.seed.or(int("seed"));
    r.max_tokens = r.max_tokens.or(int("num_predict").map(|n| n.max(0) as usize));
    if r.stop.is_empty() {
        r.stop = match v.parameters.get("stop") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(a)) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
            _ => Vec::new(),
        };
    }
}

struct Prompt {
    text: String,
    /// The answer starts inside a `<think>` block.
    thinking: bool,
    /// The answer is the JSON of a call, whose opening tag is already in the prompt.
    forced: bool,
    schema: Option<String>,
}

fn add_system(messages: &mut Vec<Value>, text: &str) {
    match messages.iter_mut().find(|m| m["role"] == "system") {
        Some(m) => {
            let old = m["content"].as_str().unwrap_or("");
            m["content"] = json!(if old.is_empty() { text.to_string() } else { format!("{old}\n\n{text}") });
        }
        None => messages.insert(0, json!({ "role": "system", "content": text })),
    }
}

/// Messages for a template that only knows system, user and assistant.
fn fold(messages: &[Value]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for m in messages {
        let mut content = m["content"].as_str().unwrap_or("").to_string();
        let mut role = m["role"].as_str().unwrap_or("user");
        if role == "tool" {
            content = format!("[Tool result: {}]\n{content}", m["name"].as_str().unwrap_or("tool"));
            role = "user";
        }
        for call in m["tool_calls"].as_array().into_iter().flatten() {
            let f = tools::function(call);
            if !content.is_empty() {
                content.push('\n');
            }
            content += &tools::render(f["name"].as_str().unwrap_or(""), &f["arguments"]);
        }
        match out.last_mut() {
            // Two results in a row are one turn of the user.
            Some(last) if last.0 == role && role == "user" => last.1 += &format!("\n\n{content}"),
            _ => out.push((role.into(), content)),
        }
    }
    out
}

fn prompt_of(model: &LocalModel, info: &ModelInfo, r: &Request, messages: &[Value]) -> ApiResult<Prompt> {
    let mut messages = messages.to_vec();
    let use_tools = !r.tools.is_empty() && r.tool_choice != ToolChoice::None;
    let forced = use_tools && matches!(r.tool_choice, ToolChoice::Required | ToolChoice::Named(_));
    let offered: Vec<Value> = match &r.tool_choice {
        ToolChoice::Named(n) => r.tools.iter().filter(|t| tools::function(t)["name"] == n.as_str()).cloned().collect(),
        _ => r.tools.clone(),
    };
    if use_tools && offered.is_empty() {
        return Err(ApiError::param("tool_choice", "'tool_choice' names a tool that is not in 'tools'"));
    }
    if let Some(schema) = &r.schema {
        let schema = (schema != "json").then_some(schema.as_str());
        add_system(&mut messages, &desireeia::json_instruction(schema));
    }
    let render = |messages: &[Value], tools: Option<&Value>| -> desireeia::Result<String> {
        model.apply_chat_template_json(&json!(messages), tools, true)
    };
    let nested: Vec<Value> = offered.iter().map(|t| json!({ "type": "function", "function": tools::function(t) })).collect();
    // The model's own tool format when its template has one, otherwise an instruction in the system message.
    let native = (use_tools && info.tools).then(|| render(&messages, Some(&json!(nested))).ok()).flatten();
    let mut text = match native {
        Some(text) => text,
        None => {
            if use_tools {
                add_system(&mut messages, &tools::instruction(&offered));
            }
            let history = messages.iter().any(|m| m["role"] == "tool" || m["tool_calls"].is_array());
            let direct = (!history || info.tools).then(|| render(&messages, None).ok()).flatten();
            match direct {
                Some(text) => text,
                None => {
                    let folded = fold(&messages);
                    let pairs: Vec<(&str, &str)> = folded.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
                    model.apply_chat_template(&pairs, true).map_err(|e| ApiError::invalid(format!("chat template: {e}")))?
                }
            }
        }
    };

    let mut thinking = text.trim_end().ends_with(THINK);
    // A constrained answer has no room for reasoning.
    let think = if forced || r.schema.is_some() { Some(false) } else { r.think };
    if think == Some(false) && info.thinking {
        if thinking {
            text.truncate(text.trim_end().len());
            text += "\n\n</think>\n\n";
        } else if !text.trim_end().ends_with(THINK_END) {
            text += "<think>\n\n</think>\n\n";
        }
        thinking = false;
    }
    let mut schema = r.schema.clone();
    if forced {
        text += OPEN_LINE;
        let any: Vec<Value> = offered
            .iter()
            .map(|t| {
                let f = tools::function(t);
                let arguments = if f["parameters"].is_object() { f["parameters"].clone() } else { json!({ "type": "object" }) };
                json!({ "type": "object", "properties": { "name": { "const": f["name"] }, "arguments": arguments },
                        "required": ["name", "arguments"], "additionalProperties": false })
            })
            .collect();
        schema = Some(if any.len() == 1 { any[0].to_string() } else { json!({ "anyOf": any }).to_string() });
    }
    Ok(Prompt { text, thinking, forced, schema })
}

const OPEN_LINE: &str = "<tool_call>\n";

/// Puts the images in the first engine-readable form and their placeholders in the last user message.
fn encode_images(model: &mut LocalModel, images: &[Vec<u8>], messages: &mut [Value]) -> ApiResult<Vec<f32>> {
    if !model.has_vision() {
        return Err(ApiError::unsupported("this model does not read images"));
    }
    let n = model.vision_token_count()?;
    let mut all = Vec::new();
    for bytes in images {
        let ext = if bytes.starts_with(b"\x89PNG") { "png" } else { "jpg" };
        let path = std::env::temp_dir().join(format!("desireeia-{}.{ext}", random_hex(8)));
        std::fs::write(&path, bytes)?;
        let image = Image::load(&path, 3);
        let _ = std::fs::remove_file(&path);
        all.extend(model.encode_image(&image.map_err(|_| ApiError::invalid("an image could not be read (PNG and JPEG are accepted)"))?)?.0);
    }
    if let Some(m) = messages.iter_mut().rev().find(|m| m["role"] == "user") {
        let marks = vec![IMAGE.repeat(n); images.len()].join("\n");
        m["content"] = json!(format!("{marks}\n{}", m["content"].as_str().unwrap_or("")));
    }
    Ok(all)
}

/// Splits the raw text into reasoning, answer and tool calls while it arrives.
struct Splitter {
    thinking: bool,
    started: bool,
    tools: bool,
    held: String,
    in_call: bool,
    /// Some reasoning was given out: before that, blank lines are dropped.
    reasoned: bool,
}

enum Piece {
    Text(String),
    Reasoning(String),
}

impl Splitter {
    /// Bytes at the end of `s` that may be the start of one of `marks`.
    fn partial(s: &str, marks: &[&str]) -> usize {
        let longest = |m: &&str| (1..m.len()).rev().find(|&n| s.ends_with(&m[..n])).unwrap_or(0);
        marks.iter().map(longest).max().unwrap_or(0)
    }

    fn feed(&mut self, text: &str, out: &mut Vec<Piece>) {
        self.held += text;
        loop {
            if self.in_call {
                return;
            }
            if self.thinking {
                if let Some(at) = self.held.find(THINK_END) {
                    let rest = self.held.split_off(at + THINK_END.len());
                    self.held.truncate(at);
                    out.push(Piece::Reasoning(std::mem::replace(&mut self.held, rest)));
                    (self.thinking, self.started) = (false, false);
                    continue;
                }
                if !self.reasoned {
                    self.held = self.held.trim_start().into();
                    self.reasoned = !self.held.is_empty();
                }
                let keep = Self::partial(&self.held, &[THINK_END]);
                let rest = self.held.split_off(self.held.len() - keep);
                out.push(Piece::Reasoning(std::mem::replace(&mut self.held, rest)));
                return;
            }
            if !self.started {
                let s = self.held.trim_start();
                if let Some(rest) = s.strip_prefix(THINK) {
                    self.held = rest.into();
                    self.thinking = true;
                    continue;
                }
                if s.is_empty() || THINK.starts_with(s) {
                    return;
                }
                self.held = s.into();
                self.started = true;
            }
            let marks: &[&str] = if self.tools { &tools::MARKS } else { &[] };
            if let Some(at) = marks.iter().filter_map(|m| self.held.find(m)).min() {
                let rest = self.held.split_off(at);
                out.push(Piece::Text(std::mem::replace(&mut self.held, rest)));
                self.in_call = true;
                return;
            }
            let keep = Self::partial(&self.held, marks);
            let rest = self.held.split_off(self.held.len() - keep);
            out.push(Piece::Text(std::mem::replace(&mut self.held, rest)));
            return;
        }
    }

    fn finish(&mut self) -> (Option<Piece>, Vec<Call>) {
        let held = std::mem::take(&mut self.held);
        if self.thinking {
            return (Some(Piece::Reasoning(held)), Vec::new());
        }
        if !self.in_call {
            return (Some(Piece::Text(held)), Vec::new());
        }
        let (rest, calls) = tools::extract(&held);
        (Some(Piece::Text(rest)), calls)
    }
}

fn candidate(model: &mut LocalModel, id: i32, logprob: f32) -> Value {
    let bytes = model.token_bytes(id).unwrap_or_default();
    json!({ "token": String::from_utf8_lossy(&bytes), "logprob": logprob, "bytes": bytes })
}

fn sampling(s: &Settings, r: &Request) -> (SamplingOptions, SamplingExtras) {
    let seed = r.seed.unwrap_or(s.seed);
    let options = SamplingOptions {
        temperature: r.temperature.unwrap_or(s.temperature),
        top_k: r.top_k.unwrap_or(s.top_k),
        top_p: r.top_p.unwrap_or(s.top_p),
        penalty_repeat: r.repeat_penalty.unwrap_or(s.repeat_penalty),
        penalty_frequency: r.frequency_penalty.unwrap_or(s.frequency_penalty),
        penalty_presence: r.presence_penalty.unwrap_or(s.presence_penalty),
        penalty_last_n: r.repeat_last_n.unwrap_or(s.repeat_last_n),
        // 0 means random to the engine, so a requested 0 becomes another fixed seed.
        seed: if seed < 0 { 0 } else { (seed as u32).max(1) },
    };
    let extras = SamplingExtras {
        min_p: r.min_p.unwrap_or(0.0),
        dry_multiplier: r.dry_multiplier.unwrap_or(0.0),
        ..Default::default()
    };
    (options, extras)
}

fn generate(
    loaded: &mut Loaded,
    info: &ModelInfo,
    settings: &Settings,
    mut r: Request,
    cancel: &Cancel,
    stats: &mut Stats,
    metrics: &Metrics,
    emit: &mut dyn FnMut(Event) -> bool,
) -> ApiResult<()> {
    let context = loaded.context;
    let model = &mut loaded.model;
    if info.embedding || info.decision {
        return Err(ApiError::unsupported("this model does not write text"));
    }
    let mut vectors = Vec::new();
    if !r.images.is_empty() {
        let Input::Chat(messages) = &mut r.input else {
            return Err(ApiError::unsupported("images need chat messages"));
        };
        vectors = encode_images(model, &r.images, messages)?;
    }
    let (ids, prompt) = match &r.input {
        Input::Chat(messages) => {
            let p = prompt_of(model, info, &r, messages)?;
            (model.tokenize(&p.text, true)?, p)
        }
        Input::Raw(text) => {
            let p = Prompt { text: String::new(), thinking: false, forced: false, schema: r.schema.clone() };
            (model.tokenize(text, true)?, p)
        }
        Input::Tokens(ids) => {
            (ids.clone(), Prompt { text: String::new(), thinking: false, forced: false, schema: r.schema.clone() })
        }
    };
    if ids.is_empty() {
        return Err(ApiError::invalid("the prompt is empty"));
    }
    if ids.len() >= context {
        let message = format!("the prompt has {} tokens and this model accepts {context}, reply included", ids.len());
        return Err(ApiError::new(400, "invalid_request_error", "context_length_exceeded", message).with("messages"));
    }
    let wanted = r.max_tokens.unwrap_or(if settings.n_predict > 0 { settings.n_predict as usize } else { 0 });
    let room = context - ids.len();
    let limit = if wanted == 0 { room } else { wanted.min(room) };

    // Every constraint is set on every request: the one before may have left its own.
    let (options, extras) = sampling(settings, &r);
    model.set_sampling(&options)?;
    model.set_sampling_extras(&extras)?;
    model.set_logit_bias(&r.logit_bias)?;
    let schema = prompt.schema.as_deref();
    if let Err(e) = model.set_json_schema(schema) {
        if !prompt.forced {
            return Err(ApiError::param("response_format", format!("this schema cannot be enforced: {e}")));
        }
        model.set_json_schema(Some("json"))?;
    }
    let use_tools = !r.tools.is_empty() && r.tool_choice != ToolChoice::None;
    if use_tools && !prompt.forced {
        let names = tools::names(&r.tools);
        model.set_tool_constraint(&names.iter().map(String::as_str).collect::<Vec<_>>(), tools::OPEN, tools::CLOSE)?;
    } else {
        model.clear_tool_constraint()?;
    }
    model.set_reasoning_budget(if info.thinking { r.think_budget.max(0) } else { 0 }, THINK, THINK_END)?;
    model.set_confidence_tracking(r.logprobs.is_some())?;
    model.set_top_candidates(r.logprobs.unwrap_or(0).clamp(0, 16))?;

    let stopped = |e: desireeia::Error, cancel: &Cancel| {
        if cancel.is_cancelled() {
            ApiError::new(499, "cancelled", "cancelled", "the request was cancelled")
        } else {
            ApiError::from(e)
        }
    };
    let clock = Instant::now();
    let first = if vectors.is_empty() { model.predict(&ids) } else { model.predict_with_image(&ids, &vectors, None) };
    let mut token = first.map_err(|e| stopped(e, cancel))?;
    stats.prompt = ids.len();
    stats.cached = model.last_reused_tokens().min(ids.len());
    stats.prompt_ms = clock.elapsed().as_secs_f64() * 1000.0;
    emit(Event::Started);

    let clock = Instant::now();
    let mut ready = clock;
    let mut utf8 = Utf8Stream::default();
    let mut scanner = StopSequenceScanner::new(&r.stop);
    let mut split = Splitter {
        thinking: prompt.thinking,
        started: !info.thinking,
        tools: use_tools && !prompt.forced,
        held: String::new(),
        in_call: false,
        reasoned: false,
    };
    let mut forced_text = String::new();
    let mut whole = String::new();
    let mut logprobs = Vec::new();
    let mut pieces = Vec::new();
    stats.finish = "length";
    let mut result = Ok(());
    while stats.completion < limit {
        if model.is_end_of_generation(token) {
            stats.finish = "stop";
            break;
        }
        stats.completion += 1;
        if split.thinking {
            stats.reasoning += 1;
        }
        if r.logprobs.is_some() {
            let lp = model.token_stats().map_or(0.0, |s| s.logprob);
            let mut entry = candidate(model, token, lp);
            let top = model.top_candidates();
            entry["top_logprobs"] = top.into_iter().map(|(id, p)| candidate(model, id, p)).collect();
            logprobs.push(entry);
        }
        let text = utf8.push(&model.token_bytes(token).unwrap_or_default());
        if !r.stop.is_empty() {
            whole += &text;
        }
        let (text, stop) = scanner.feed(&text);
        if prompt.forced {
            forced_text += &text;
        } else {
            split.feed(&text, &mut pieces);
        }
        if !send(&mut pieces, &mut logprobs, emit) || cancel.is_cancelled() {
            result = Err(ApiError::new(499, "cancelled", "cancelled", "the request was cancelled"));
            break;
        }
        if stop {
            stats.finish = "stop";
            let met = r.stop.iter().filter_map(|s| whole.find(s.as_str()).map(|at| (at, s)));
            stats.stopped_by = met.min_by_key(|m| m.0).map(|m| m.1.clone());
            break;
        }
        if stats.completion < limit {
            match model.next_token() {
                Ok(t) => {
                    token = t;
                    metrics.token(ready);
                    ready = Instant::now();
                }
                Err(e) => {
                    result = Err(stopped(e, cancel));
                    break;
                }
            }
        }
    }
    stats.completion_ms = clock.elapsed().as_secs_f64() * 1000.0;
    result?;

    if stats.stopped_by.is_none() {
        // Nothing else comes: give out what was held back.
        let (mut rest, _) = scanner.feed(&utf8.finish());
        rest += &scanner.flush();
        if prompt.forced {
            forced_text += &rest;
        } else {
            split.feed(&rest, &mut pieces);
        }
    }
    let calls = if prompt.forced {
        tools::extract(&format!("{OPEN_LINE}{forced_text}")).1
    } else {
        let (piece, calls) = split.finish();
        pieces.extend(piece);
        calls
    };
    send(&mut pieces, &mut logprobs, emit);
    if !logprobs.is_empty() {
        emit(Event::Text(String::new(), std::mem::take(&mut logprobs)));
    }
    let most = if r.parallel_tools { usize::MAX } else { 1 };
    if !calls.is_empty() {
        stats.finish = "tool_calls";
    }
    for call in calls.into_iter().take(most) {
        emit(Event::Call { id: format!("call_{}", random_hex(12)), call });
    }
    Ok(())
}

fn send(pieces: &mut Vec<Piece>, logprobs: &mut Vec<Value>, emit: &mut dyn FnMut(Event) -> bool) -> bool {
    pieces.drain(..).all(|p| match p {
        Piece::Text(t) if !t.is_empty() => emit(Event::Text(t, std::mem::take(logprobs))),
        Piece::Reasoning(t) if !t.is_empty() => emit(Event::Reasoning(t)),
        _ => true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(thinking: bool, tools: bool, pieces: &[&str]) -> (String, String, Vec<Call>) {
        let mut s = Splitter { thinking, started: false, tools, held: String::new(), in_call: false, reasoned: false };
        let (mut text, mut why) = (String::new(), String::new());
        let mut out = Vec::new();
        pieces.iter().for_each(|p| s.feed(p, &mut out));
        let (last, calls) = s.finish();
        out.extend(last);
        for p in out {
            match p {
                Piece::Text(t) => text += &t,
                Piece::Reasoning(t) => why += &t,
            }
        }
        (text, why, calls)
    }

    #[test]
    fn reasoning_is_split_whatever_the_token_boundaries() {
        for cut in 1..12 {
            let whole = "<think>\n2+2 is 4</think>\n\nIt is 4 < 5.";
            let parts: Vec<String> = whole.chars().collect::<Vec<_>>().chunks(cut).map(|c| c.iter().collect()).collect();
            let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
            let (text, why, _) = run(false, true, &parts);
            assert_eq!((text.as_str(), why.trim_end()), ("It is 4 < 5.", "2+2 is 4"), "cut {cut}");
        }
        assert_eq!(run(true, false, &["why</thi", "nk>", "\n", "ok"]).0, "ok");
    }

    #[test]
    fn a_call_never_leaks_into_the_text() {
        let (text, _, calls) = run(false, true, &["Checking. <tool", "_call>{\"name\":\"f\",", "\"arguments\":{}}</tool_call>"]);
        assert_eq!(text, "Checking. ");
        assert_eq!(calls[0].name, "f");
        assert_eq!(run(false, false, &["<tool_call>x"]).0, "<tool_call>x", "without tools it is only text");
    }

    #[test]
    fn tool_history_folds_for_simple_templates() {
        let m = [
            json!({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\":1}"}}]}),
            json!({"role": "tool", "name": "f", "content": "one"}),
            json!({"role": "tool", "name": "f", "content": "two"}),
        ];
        let out = fold(&m);
        assert_eq!(out.len(), 2);
        assert!(out[0].1.contains(r#""arguments":{"a":1}"#) && out[1].1.contains("one") && out[1].1.contains("two"));
    }
}
