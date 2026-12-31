// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! One command in the shell of the operating system, for dev-tuning-engine and only while an administrator of
//! this machine allows it: it runs with the rights of the server.

use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::error::{ApiError, ApiResult};
use crate::state::lock;

const MAX_OUTPUT: usize = 1 << 20;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ask {
    pub command: String,
    folder: Option<std::path::PathBuf>,
    #[serde(default = "minute")]
    timeout_seconds: u64,
}

fn minute() -> u64 {
    60
}

/// What this machine calls a shell.
pub const NAME: &str = if cfg!(windows) { "powershell" } else { "sh" };

fn command(text: &str) -> tokio::process::Command {
    let mut c = tokio::process::Command::new(NAME);
    #[cfg(windows)]
    {
        // The console speaks the old code page of the system otherwise.
        c.args(["-NoProfile", "-NonInteractive", "-Command"]).arg(format!("[Console]::OutputEncoding=[Text.Encoding]::UTF8; {text}"));
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    c.arg("-c").arg(text).process_group(0);
    c
}

/// Ends the command with what it started.
async fn end(child: &mut tokio::process::Child) {
    if let Some(pid) = child.id() {
        let mut killer = if cfg!(windows) { tokio::process::Command::new("taskkill") } else { tokio::process::Command::new("kill") };
        if cfg!(windows) {
            killer.args(["/T", "/F", "/PID", &pid.to_string()]);
        } else {
            killer.args(["-KILL", "--", &format!("-{pid}")]);
        }
        let _ = killer.stdout(Stdio::null()).stderr(Stdio::null()).status().await;
    }
    let _ = child.kill().await;
}

async fn keep(mut from: impl AsyncRead + Unpin, into: Arc<Mutex<Vec<u8>>>) {
    let mut part = [0u8; 8192];
    while let Ok(n @ 1..) = from.read(&mut part).await {
        let mut all = lock(&into);
        let room = MAX_OUTPUT.saturating_sub(all.len()).min(n);
        all.extend_from_slice(&part[..room]);
    }
}

pub async fn run(ask: Ask) -> ApiResult<Value> {
    if ask.command.trim().is_empty() || ask.command.len() > 30_000 {
        return Err(ApiError::param("command", "a command takes from 1 to 30000 characters"));
    }
    let limit = Duration::from_secs(ask.timeout_seconds.clamp(1, 1800));
    let mut c = command(&ask.command);
    if let Some(f) = &ask.folder {
        c.current_dir(f);
    }
    c.env_remove("DESIREEIA_API_KEY").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    let clock = Instant::now();
    let mut child = c.spawn().map_err(|e| ApiError::invalid(format!("the shell did not start: {e}")))?;
    let (out, err) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
    let mut readers = tokio::task::JoinSet::new();
    if let Some(o) = child.stdout.take() {
        readers.spawn(keep(o, out.clone()));
    }
    if let Some(e) = child.stderr.take() {
        readers.spawn(keep(e, err.clone()));
    }
    let status = tokio::time::timeout(limit, child.wait()).await;
    if status.is_err() {
        end(&mut child).await;
    }
    // A program left running in the background keeps these open: what is there is enough.
    let _ = tokio::time::timeout(Duration::from_secs(1), async { while readers.join_next().await.is_some() {} }).await;
    let text = |b: &Mutex<Vec<u8>>| String::from_utf8_lossy(&lock(b)).into_owned();
    Ok(json!({
        "shell": NAME, "exit_code": status.as_ref().ok().and_then(|s| s.as_ref().ok()?.code()), "timed_out": status.is_err(),
        "stdout": text(&out), "stderr": text(&err), "ms": clock.elapsed().as_millis() as u64,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(command: &str, timeout_seconds: u64) -> Ask {
        Ask { command: command.into(), folder: None, timeout_seconds }
    }

    #[tokio::test]
    async fn output_code_and_time() {
        let r = run(ask("echo perché; exit 3", 30)).await.unwrap();
        assert_eq!((r["stdout"].as_str().unwrap().trim(), &r["exit_code"], &r["timed_out"]), ("perché", &json!(3), &json!(false)));
        let r = run(ask("echo start; sleep 20", 4)).await.unwrap();
        assert_eq!((r["stdout"].as_str().unwrap().trim(), &r["timed_out"]), ("start", &json!(true)));
        assert!(r["ms"].as_u64().unwrap() < 12_000);
        assert!(run(ask("  ", 1)).await.is_err());
    }
}
