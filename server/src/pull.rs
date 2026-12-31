// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Downloads models: `owner/repository`, `owner/repository:Q4_K_M` or the https address of a file.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::Client;
use serde_json::Value;

use crate::error::{ApiError, ApiResult};
use crate::store::{validate_filename, Incoming};

const HUB: &str = "https://huggingface.co";

pub struct Known {
    pub name: &'static str,
    pub source: &'static str,
    pub gb: f32,
}

/// Short names of models that run on this engine.
pub const CATALOG: [Known; 7] = [
    Known { name: "qwen3:0.6b", source: "Qwen/Qwen3-0.6B-GGUF:Q8_0", gb: 0.6 },
    Known { name: "llama3.2:3b", source: "unsloth/Llama-3.2-3B-Instruct-GGUF:Q4_K_M", gb: 2.0 },
    Known { name: "qwen3:4b", source: "Qwen/Qwen3-4B-GGUF:Q4_K_M", gb: 2.5 },
    Known { name: "gemma3:4b", source: "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M", gb: 2.5 },
    Known { name: "qwen3:8b", source: "Qwen/Qwen3-8B-GGUF:Q4_K_M", gb: 5.0 },
    Known { name: "gemma3:12b", source: "ggml-org/gemma-3-12b-it-GGUF:Q4_K_M", gb: 7.3 },
    Known { name: "qwen4:35b", source: "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ3_XXS", gb: 28.8 },
];

pub static HTTP: LazyLock<Client> = LazyLock::new(|| {
    Client::builder()
        .user_agent(concat!("desireeia-server/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .https_only(true)
        .build()
        .expect("the TLS setup is valid")
});

#[derive(Clone, Default)]
pub struct Progress(Arc<(AtomicU64, AtomicU64)>);

impl Progress {
    pub fn done(&self) -> u64 {
        self.0 .0.load(Ordering::Relaxed)
    }
    pub fn total(&self) -> u64 {
        self.0 .1.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Remote {
    pub url: String,
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

fn network(e: reqwest::Error) -> ApiError {
    ApiError::new(502, "upstream_error", "download_failed", format!("download failed: {}", e.without_url()))
}

/// The files of a repository that make up the wanted quantization, all its parts included.
fn pick(files: &[(String, u64, Option<String>)], wanted: Option<&str>) -> Result<Vec<usize>, String> {
    let gguf: Vec<usize> = (0..files.len())
        .filter(|&i| {
            let n = files[i].0.to_lowercase();
            n.ends_with(".gguf") && !n.contains("mmproj") && !n.contains("imatrix")
        })
        .collect();
    if gguf.is_empty() {
        return Err("this repository has no GGUF file".into());
    }
    let has = |i: usize, q: &str| {
        let (name, q) = (files[i].0.to_lowercase(), q.to_lowercase());
        // Whole words: Q4_K must not match Q4_K_M.
        name.match_indices(&q).any(|(at, _)| {
            let edge = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric() && c != '_');
            edge(name[..at].chars().last()) && edge(name[at + q.len()..].chars().next())
        })
    };
    let choices = match wanted {
        Some(q) => vec![q],
        None => vec!["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0"],
    };
    let first = choices.iter().find_map(|q| gguf.iter().copied().find(|&i| has(i, q)));
    let first = match first {
        Some(i) => i,
        None if wanted.is_none() => gguf[0],
        None => {
            let names: Vec<&str> = gguf.iter().map(|&i| files[i].0.as_str()).collect();
            return Err(format!("no file for {}; available: {}", wanted.unwrap_or(""), names.join(", ")));
        }
    };
    // name-00001-of-00003.gguf
    let name = &files[first].0;
    let Some((stem, _)) = part(name) else { return Ok(vec![first]) };
    let mut all: Vec<usize> = gguf.into_iter().filter(|&i| part(&files[i].0).is_some_and(|p| p.0 == stem)).collect();
    all.sort_by_key(|&i| files[i].0.clone());
    Ok(all)
}

/// Stem and number of one part of a model split into several files.
pub fn part(name: &str) -> Option<(&str, u32)> {
    let base = name.strip_suffix(".gguf")?;
    let (rest, of) = base.rsplit_once("-of-")?;
    let (stem, number) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    (digits(of) && digits(number)).then(|| (stem, number.parse().unwrap_or(0)))
}

pub async fn find(name: &str) -> ApiResult<Vec<Remote>> {
    let name = CATALOG.iter().find(|k| k.name.eq_ignore_ascii_case(name)).map_or(name, |k| k.source);
    if name.contains("://") {
        let url = reqwest::Url::parse(name).map_err(|_| ApiError::param("name", "this address is not valid"))?;
        if url.scheme() != "https" {
            return Err(ApiError::param("name", "only https addresses are accepted"));
        }
        let file = url.path_segments().and_then(|mut s| s.next_back()).unwrap_or("").to_string();
        validate_filename(&file)?;
        return Ok(vec![Remote { url: name.replace("/blob/", "/resolve/"), name: file, size: 0, sha256: None }]);
    }
    let name = name.strip_prefix("hf.co/").or(name.strip_prefix("huggingface.co/")).unwrap_or(name);
    let (repo, wanted) = name.split_once(':').map_or((name, None), |(r, q)| (r, Some(q)));
    let ok = |s: &str| !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    if !repo.split_once('/').is_some_and(|(a, b)| ok(a) && ok(b)) {
        return Err(ApiError::param("name", "write a model as owner/repository:quantization, or the https address of a GGUF file"));
    }
    let answer = HTTP.get(format!("{HUB}/api/models/{repo}/tree/main?recursive=true")).send().await.map_err(network)?;
    if !answer.status().is_success() {
        return Err(ApiError::not_found(format!("the repository {repo} does not exist or is not public")));
    }
    let tree: Vec<Value> = answer.json().await.map_err(network)?;
    let files: Vec<_> = tree
        .iter()
        .filter(|f| f["type"] == "file")
        .map(|f| (f["path"].as_str().unwrap_or("").to_string(), f["size"].as_u64().unwrap_or(0), f["lfs"]["oid"].as_str().map(String::from)))
        .collect();
    let chosen = pick(&files, wanted.filter(|w| *w != "latest")).map_err(|e| ApiError::param("name", e))?;
    chosen
        .into_iter()
        .map(|i| {
            let (path, size, sha256) = files[i].clone();
            let name = path.rsplit('/').next().unwrap_or("").to_string();
            validate_filename(&name)?;
            Ok(Remote { url: format!("{HUB}/{repo}/resolve/main/{path}"), name, size, sha256 })
        })
        .collect()
}

pub async fn download(files: &[Remote], dir: &Path, max: u64, progress: &Progress) -> ApiResult<()> {
    let counters = &progress.0;
    counters.1.store(files.iter().map(|f| f.size).sum(), Ordering::Relaxed);
    for f in files {
        let before = progress.done();
        let mut to = Incoming::model(dir, &f.name, max)?;
        let mut failures = 0;
        loop {
            match transfer(f, &mut to, progress, before).await {
                Ok(()) => break,
                // A line that drops goes on from where it was.
                Err((true, _)) if failures < 5 => {
                    failures += 1;
                    tokio::time::sleep(Duration::from_secs(1 << failures)).await;
                }
                Err((_, e)) => return Err(e),
            }
        }
        tokio::task::block_in_place(|| to.finish(f.sha256.as_deref()))?;
    }
    Ok(())
}

/// The error says whether trying again may help.
async fn transfer(f: &Remote, to: &mut Incoming, progress: &Progress, before: u64) -> Result<(), (bool, ApiError)> {
    let mut request = HTTP.get(&f.url);
    if to.written() > 0 {
        request = request.header("range", format!("bytes={}-", to.written()));
    }
    let answer = request.send().await.map_err(|e| (true, network(e)))?;
    let status = answer.status().as_u16();
    if (to.written() > 0 && status != 206) || (to.written() == 0 && status != 200) {
        let e = ApiError::new(502, "upstream_error", "download_failed", format!("the download answered {status}"));
        return Err((status >= 500, e));
    }
    if f.size == 0 && to.written() == 0 {
        progress.0 .1.store(answer.content_length().unwrap_or(0), Ordering::Relaxed);
    }
    let mut stream = answer.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| (true, network(e)))?;
        tokio::task::block_in_place(|| to.write(&chunk)).map_err(|e| (false, e))?;
        progress.0 .0.store(before + to.written(), Ordering::Relaxed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_right_file_is_picked() {
        let f = |n: &[&str]| n.iter().map(|n| (n.to_string(), 1, None)).collect::<Vec<_>>();
        let files = f(&["README.md", "m-Q8_0.gguf", "m-Q4_K_M.gguf", "mmproj-m-Q4_K_M.gguf"]);
        assert_eq!(pick(&files, None), Ok(vec![2]));
        assert_eq!(pick(&files, Some("q8_0")), Ok(vec![1]));
        assert!(pick(&files, Some("Q4_K")).is_err(), "a part of a name is not enough");
        let split = f(&["m-Q4_K_M-00002-of-00002.gguf", "m-Q4_K_M-00001-of-00002.gguf", "m-Q8_0.gguf"]);
        assert_eq!(pick(&split, None), Ok(vec![1, 0]));
        assert!(pick(&f(&["a.bin"]), None).is_err());
    }
}
