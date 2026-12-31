// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The commands for a person at the terminal: download, list, delete and talk to a model, without a server.

use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::Path;
use std::time::Duration;

use serde_json::json;

use crate::access::Identity;
use crate::error::{ApiError, ApiResult};
use crate::gen::{self, Event, Input, Request};
use crate::pull;
use crate::state::App;
use crate::store;

fn size(bytes: u64) -> String {
    if bytes < 1 << 30 {
        format!("{:.0} MB", bytes as f64 / f64::from(1 << 20))
    } else {
        format!("{:.1} GB", bytes as f64 / f64::from(1 << 30))
    }
}

pub async fn pull(dir: &Path, max: u64, name: &str) -> ApiResult<String> {
    let files = pull::find(name).await?;
    let id = files[0].name.trim_end_matches(".gguf").to_string();
    let progress = pull::Progress::default();
    let work = pull::download(&files, dir, max, &progress);
    tokio::pin!(work);
    let mut every = tokio::time::interval(Duration::from_millis(500));
    loop {
        tokio::select! {
            done = &mut work => {
                eprintln!("\r{id}: {}          ", size(progress.done()));
                return done.map(|()| id);
            }
            _ = every.tick() => {
                eprint!("\r{id}: {} of {}   ", size(progress.done()), size(progress.total()));
            }
        }
    }
}

pub fn list(dir: &Path) {
    let models: Vec<_> = store::list(dir).into_iter().filter(|m| m.valid && pull::part(&m.name).is_none_or(|p| p.1 == 1)).collect();
    if models.is_empty() {
        println!("No model in {}. Try: desireeia-server pull qwen3:4b", dir.display());
    }
    for m in models {
        println!("{:<52} {:>9}", m.name.trim_end_matches(".gguf"), size(store::model_bytes(&dir.join(&m.name))));
    }
}

pub fn updates(status: &serde_json::Value) {
    for p in status["parts"].as_array().into_iter().flatten() {
        let text = |k: &str| p[k].as_str().unwrap_or("-").to_string();
        println!("{:<8} installed {:<8} latest {:<8} {} {}", text("part"), text("installed"), text("latest"), text("state"), p["error"].as_str().unwrap_or(""));
    }
}

pub fn catalog() {
    for m in pull::CATALOG {
        println!("{:<14} {:>5} GB  {}", m.name, m.gb, m.source);
    }
}

pub fn remove(dir: &Path, name: &str) -> ApiResult<()> {
    let file = if name.ends_with(".gguf") { name.to_string() } else { format!("{name}.gguf") };
    let parts: Vec<String> = match pull::part(&file) {
        Some((stem, _)) => store::list(dir).into_iter().map(|m| m.name).filter(|n| pull::part(n).is_some_and(|p| p.0 == stem)).collect(),
        None => vec![file],
    };
    parts.iter().try_for_each(|f| store::delete(dir, f))
}

/// Talks to a model until the end of the input, or answers one question and stops.
pub async fn talk(app: &std::sync::Arc<App>, name: &str, question: Option<String>) -> ApiResult<()> {
    let who = Identity::local(crate::access::Role::Admin);
    let target = match app.pool.resolve(Some(name), &who) {
        Ok(t) => t,
        Err(_) => {
            let s = app.settings();
            let id = pull(&s.models_dir(), s.max_upload_mb << 20, name).await?;
            app.pool.refresh(false);
            app.pool.resolve(Some(&id), &who)?
        }
    };
    let typed = std::io::stdin().is_terminal();
    let mut once = question.or_else(|| {
        let mut all = String::new();
        (!typed).then(|| std::io::stdin().read_to_string(&mut all).map(|_| all).ok()).flatten()
    });
    let single = once.is_some();
    let mut chat = Vec::new();
    loop {
        let line = match once.take() {
            Some(q) => q,
            None if single => return Ok(()),
            None => {
                eprint!("> ");
                let mut line = String::new();
                if std::io::stdin().lock().read_line(&mut line)? == 0 {
                    return Ok(());
                }
                line
            }
        };
        match line.trim() {
            "" => continue,
            "/bye" | "/exit" => return Ok(()),
            "/clear" => {
                chat.clear();
                continue;
            }
            said => chat.push(json!({ "role": "user", "content": said })),
        }
        let mut events = gen::start(app, &who, &target, Request::new(Input::Chat(chat.clone()))).await?;
        let (mut answer, mut out) = (String::new(), std::io::stdout());
        while let Some(e) = events.next().await {
            match e {
                Event::Text(t, _) => {
                    print!("{t}");
                    out.flush()?;
                    answer += &t;
                }
                Event::Reasoning(t) => eprint!("{t}"),
                Event::Done(s) => {
                    println!();
                    if !single {
                        eprintln!("[{} tokens, {} per second]", s.completion, s.timings()["predicted_per_second"]);
                    }
                }
                Event::Failed(e) => return Err(e),
                _ => {}
            }
        }
        chat.push(json!({ "role": "assistant", "content": answer }));
    }
}

/// What a running server is doing.
pub async fn status(url: &str) -> ApiResult<()> {
    let fail = |e: reqwest::Error| ApiError::unavailable("no_server", format!("no server answers at {url}: {}", e.without_url()));
    let v: serde_json::Value = reqwest::get(format!("{url}/health")).await.map_err(fail)?.json().await.map_err(fail)?;
    println!("{url}: DesireeIA server {}, engine {}, running for {} s", v["version"].as_str().unwrap_or("?"), v["engine"].as_str().unwrap_or("?"), v["uptime_s"]);
    Ok(())
}
