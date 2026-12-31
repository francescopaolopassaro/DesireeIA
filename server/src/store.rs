// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The models folder: listing, validation, upload, deletion, and saved variants of a model.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::access::{hex, random_hex};
use crate::error::{ApiError, ApiResult};

const DECISION_FILES: [&str; 4] =
    ["rl_agent_config.json", "model.safetensors", "encoder/config.json", "tokenizer/tokenizer.json"];
/// Extension of a saved variant: a base model with its own system prompt and parameters.
pub const VARIANT_EXT: &str = "variant.json";

#[derive(Clone, Debug, Serialize)]
pub struct ModelFile {
    pub name: String,
    pub size_bytes: u64,
    pub modified_at: f64,
    pub format: &'static str,
    pub valid: bool,
}

/// A name for a base model with its own defaults.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Variant {
    pub from: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub parameters: Map<String, Value>,
    #[serde(default)]
    pub license: Option<String>,
}

/// A single path component that every system accepts, never hidden and never a Windows device.
pub fn safe_component(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")));
    !name.is_empty()
        && name.len() <= 200
        && !name.starts_with('.')
        && !name.ends_with(['.', ' '])
        && !device
        && !name.chars().any(|c| c.is_control() || r#"/\:*?"<>|"#.contains(c))
}

fn format_of(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        "gguf"
    } else if lower.ends_with(".safetensors") {
        "safetensors"
    } else {
        "unknown"
    }
}

pub fn validate_filename(name: &str) -> ApiResult<()> {
    if !safe_component(name) {
        return Err(ApiError::invalid(format!("{name:?} is not a valid filename (no path separators allowed)")));
    }
    if format_of(name) == "unknown" {
        return Err(ApiError::invalid("unsupported extension (expected .gguf or .safetensors)"));
    }
    Ok(())
}

/// GGUF starts with its name; safetensors with a header length and a JSON object.
fn magic_ok(format: &str, head: &[u8]) -> bool {
    match format {
        "gguf" => head.starts_with(b"GGUF"),
        "safetensors" => {
            let Some((len, rest)) = head.split_first_chunk::<8>() else { return false };
            let len = u64::from_le_bytes(*len);
            (1..=100 << 20).contains(&len) && rest.first() == Some(&b'{')
        }
        _ => false,
    }
}

fn check_file(path: &Path, format: &str) -> bool {
    let mut head = Vec::new();
    File::open(path).and_then(|f| f.take(9).read_to_end(&mut head)).is_ok() && magic_ok(format, &head)
}

pub fn is_decision_dir(path: &Path) -> bool {
    path.is_dir() && DECISION_FILES.iter().all(|f| path.join(f).is_file())
}

fn describe(path: &Path, name: String) -> Option<ModelFile> {
    let (file, format) = if path.is_dir() {
        (is_decision_dir(path).then(|| path.join("model.safetensors"))?, "decision")
    } else {
        (path.to_path_buf(), format_of(&name))
    };
    if format == "unknown" {
        return None;
    }
    let meta = fs::metadata(&file).ok()?;
    let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    Some(ModelFile {
        valid: check_file(&file, if format == "decision" { "safetensors" } else { format }),
        name,
        size_bytes: meta.len(),
        modified_at: modified.map_or(0.0, |d| d.as_secs_f64()),
        format,
    })
}

/// Models of the folder, by name. A damaged file is listed with `valid: false`.
pub fn list(dir: &Path) -> Vec<ModelFile> {
    let mut out: Vec<ModelFile> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| describe(&e.path(), e.file_name().into_string().ok()?))
        .collect();
    out.sort_by_key(|m| m.name.to_lowercase());
    out
}

pub fn variants(dir: &Path) -> Vec<(String, Variant)> {
    let mut out: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let id = name.strip_suffix(VARIANT_EXT)?.strip_suffix('.')?.to_string();
            Some((id, serde_json::from_slice(&fs::read(e.path()).ok()?).ok()?))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// The size of a model, all its parts included.
pub fn model_bytes(path: &Path) -> u64 {
    let size = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let Some((stem, _)) = crate::pull::part(&name) else { return size(path) };
    let dir = path.parent().into_iter().flat_map(|d| fs::read_dir(d).into_iter().flatten().flatten());
    dir.filter(|e| crate::pull::part(&e.file_name().to_string_lossy()).is_some_and(|p| p.0 == stem)).map(|e| size(&e.path())).sum()
}

pub fn delete_variant(dir: &Path, id: &str) -> bool {
    safe_component(id) && fs::remove_file(dir.join(format!("{id}.{VARIANT_EXT}"))).is_ok()
}

pub fn delete(dir: &Path, name: &str) -> ApiResult<()> {
    validate_filename(name)?;
    fs::remove_file(dir.join(name)).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => ApiError::not_found(format!("model {name:?} not found in the models folder")),
        _ => ApiError::new(409, "conflict_error", "file_in_use", format!("cannot delete {name:?}: {e}")),
    })
}

/// Writes a stream to a hidden file and gives it its name only when it is complete and valid.
pub struct Incoming {
    partial: PathBuf,
    target: PathBuf,
    format: &'static str,
    file: Option<File>,
    head: Vec<u8>,
    written: u64,
    max: u64,
    digest: Sha256,
}

impl Incoming {
    pub fn model(dir: &Path, name: &str, max: u64) -> ApiResult<Self> {
        validate_filename(name)?;
        Self::open(dir, name, format_of(name), max)
    }

    /// A raw upload named by its digest, checked by [`finish`](Self::finish).
    pub fn blob(dir: &Path, digest: &str, max: u64) -> ApiResult<Self> {
        Self::open(dir, digest, "blob", max)
    }

    fn open(dir: &Path, name: &str, format: &'static str, max: u64) -> ApiResult<Self> {
        fs::create_dir_all(dir)?;
        let partial = dir.join(format!(".upload-{}.partial", random_hex(8)));
        Ok(Self {
            file: Some(File::create(&partial)?),
            target: dir.join(name),
            partial,
            format,
            head: Vec::new(),
            written: 0,
            max,
            digest: Sha256::new(),
        })
    }

    pub fn write(&mut self, chunk: &[u8]) -> ApiResult<()> {
        self.written += chunk.len() as u64;
        if self.written > self.max {
            let message = format!("upload exceeds the {} MB limit", self.max >> 20);
            return Err(ApiError::new(413, "invalid_request_error", "file_too_large", message));
        }
        if self.format != "blob" && self.head.len() < 9 {
            self.head.extend_from_slice(&chunk[..chunk.len().min(9 - self.head.len())]);
            if self.head.len() == 9 && !magic_ok(self.format, &self.head) {
                return Err(ApiError::invalid(format!("the file does not start with a valid {} header", self.format)));
            }
        }
        self.digest.update(chunk);
        self.file.as_mut().expect("open until finish").write_all(chunk)?;
        Ok(())
    }

    pub fn written(&self) -> u64 {
        self.written
    }

    /// The digest of what was written so far.
    pub fn sha256(&self) -> String {
        hex(&self.digest.clone().finalize())
    }

    /// `sha256`: the digest the content must have, when known.
    pub fn finish(mut self, sha256: Option<&str>) -> ApiResult<PathBuf> {
        if self.format != "blob" && self.head.len() < 9 {
            return Err(ApiError::invalid(format!("the file is too small to be a valid {} file", self.format)));
        }
        let got = hex(&std::mem::take(&mut self.digest).finalize());
        if sha256.is_some_and(|want| !want.eq_ignore_ascii_case(&got)) {
            return Err(ApiError::invalid("the content does not match its SHA-256 digest"));
        }
        let file = self.file.take().expect("open until finish");
        file.sync_all()?;
        drop(file);
        fs::rename(&self.partial, &self.target)?;
        Ok(self.target.clone())
    }
}

impl Drop for Incoming {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = fs::remove_file(&self.partial); // gone already when finish() renamed it
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for bad in ["", "..", "../a.gguf", "a/b.gguf", r"a\b.gguf", "c:x.gguf", ".hidden.gguf", "nul.gguf", "a.txt"] {
            assert!(validate_filename(bad).is_err(), "{bad}");
        }
        assert!(validate_filename("Qwen2.5-0.5B-Q8_0.gguf").is_ok());
    }

    #[test]
    fn upload_is_atomic_and_checked() {
        let dir = std::env::temp_dir().join(format!("desireeia-store-{}", std::process::id()));
        let mut up = Incoming::model(&dir, "a.gguf", 100).unwrap();
        up.write(b"GG").unwrap();
        assert!(list(&dir).is_empty(), "nothing is visible before the end");
        up.write(b"UF-and-more").unwrap();
        up.finish(None).unwrap();
        assert_eq!(list(&dir)[0].name, "a.gguf");
        let mut bad = Incoming::model(&dir, "b.gguf", 100).unwrap();
        assert!(bad.write(b"not a model").is_err());
        drop(bad);
        let mut big = Incoming::model(&dir, "c.gguf", 10).unwrap();
        assert_eq!(big.write(b"GGUF........").unwrap_err().status, 413);
        drop(big);
        let mut wrong = Incoming::blob(&dir, "d", 100).unwrap();
        wrong.write(b"x").unwrap();
        assert!(wrong.finish(Some("00")).is_err());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "failed uploads leave nothing");
        fs::remove_dir_all(dir).unwrap();
    }
}
