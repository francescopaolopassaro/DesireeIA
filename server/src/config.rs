// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Settings. Precedence, lowest first: defaults, config file, environment, command line.

use std::path::{Path, PathBuf};

use clap::{Args, ValueEnum};
use crate::update::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Every setting that the config file and `/config` know. Unknown keys of an older file are ignored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub host: String,
    pub port: u16,
    pub model: Option<String>,
    pub alias: Option<String>,
    pub models_dir: Option<PathBuf>,
    /// Models kept in memory at once; the least recently used one makes room.
    pub models_max: usize,
    pub models_autoload: bool,
    pub sleep_idle_seconds: u64,
    /// New versions of the server, the engine and the agent.
    pub updates: Policy,
    #[serde(skip)]
    pub service: bool,
    pub parallel: usize,
    /// Requests that may wait for a free slot of one model before the server answers 503.
    pub max_queue: usize,
    pub threads: Option<i32>,
    pub n_gpu_layers: Option<i32>,
    pub backend: Option<String>,
    pub ram_budget_mb: u64,
    /// Longest prompt plus reply; 0 = what the model and this machine allow.
    pub context_size: usize,
    /// Host memory for the prompts already read, per replica; 0 = off.
    pub prompt_cache_mb: u64,
    /// Keep that cache on disk between restarts.
    pub prompt_cache_disk: bool,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: i32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: i64,
    pub n_predict: i64,
    pub system_prompt: String,
    pub log_level: String,
    pub max_upload_mb: u64,
    pub max_request_mb: usize,
    pub speculation: i32,
    /// SearXNG instance for web search; empty = DuckDuckGo.
    pub search_url: String,

    // Below: never written to the config file and never changed over HTTP.
    #[serde(skip)]
    pub data_dir: Option<PathBuf>,
    #[serde(skip)]
    pub config_path: Option<PathBuf>,
    #[serde(skip)]
    pub ui_dir: Option<PathBuf>,
    #[serde(skip)]
    pub log_file: Option<PathBuf>,
    #[serde(skip)]
    pub api_keys: Vec<String>,
    #[serde(skip)]
    pub no_auth: bool,
    #[serde(skip)]
    pub cors_origins: Vec<String>,
    #[serde(skip)]
    pub transcribe_command: Option<String>,
    #[serde(skip)]
    pub speech_command: Option<String>,
    #[serde(skip)]
    pub agent_command: Option<String>,
    #[serde(skip)]
    pub no_agent: bool,
    #[serde(skip)]
    pub tls_cert: Option<PathBuf>,
    #[serde(skip)]
    pub tls_key: Option<PathBuf>,
    #[serde(skip)]
    pub tls_self_signed: bool,
    #[serde(skip)]
    pub allow_tuning: bool,
    #[serde(skip)]
    pub tuning_engine_upload: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            model: None,
            alias: None,
            models_dir: None,
            models_max: 1,
            models_autoload: true,
            sleep_idle_seconds: 0,
            updates: Policy::default(),
            service: false,
            parallel: 1,
            max_queue: 512,
            threads: None,
            n_gpu_layers: None,
            backend: None,
            ram_budget_mb: 0,
            context_size: 0,
            prompt_cache_mb: 1024,
            prompt_cache_disk: true,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: -1,
            n_predict: 2048,
            system_prompt: String::new(),
            log_level: "info".into(),
            max_upload_mb: 100 * 1024,
            max_request_mb: 32,
            speculation: 15,
            search_url: String::new(),
            data_dir: None,
            config_path: None,
            ui_dir: None,
            log_file: None,
            api_keys: Vec::new(),
            no_auth: false,
            cors_origins: Vec::new(),
            transcribe_command: None,
            speech_command: None,
            agent_command: None,
            no_agent: false,
            tls_cert: None,
            tls_key: None,
            tls_self_signed: false,
            allow_tuning: true,
            tuning_engine_upload: false,
        }
    }
}

pub fn home() -> PathBuf {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).map_or_else(|| PathBuf::from("."), PathBuf::from)
}

impl Settings {
    pub fn data_dir(&self) -> PathBuf {
        self.data_dir.clone().unwrap_or_else(|| home().join(".desireeia"))
    }
    pub fn models_dir(&self) -> PathBuf {
        self.models_dir.clone().unwrap_or_else(|| self.data_dir().join("models"))
    }
    pub fn config_path(&self) -> PathBuf {
        self.config_path.clone().unwrap_or_else(|| self.data_dir().join("config.json"))
    }

    /// Applies the keys of `updates` that exist and have the right type; the names of the others are returned.
    pub fn merge(&mut self, updates: &Map<String, Value>) -> Vec<String> {
        let mut refused = Vec::new();
        for (key, value) in updates {
            let mut whole = serde_json::to_value(&*self).unwrap_or_default();
            let known = whole.get(key).is_some();
            whole[key] = value.clone();
            match serde_json::from_value::<Settings>(whole) {
                Ok(next) if known => self.copy_public(next),
                _ => refused.push(key.clone()),
            }
        }
        refused
    }

    fn copy_public(&mut self, next: Settings) {
        *self = Settings {
            data_dir: self.data_dir.take(),
            config_path: self.config_path.take(),
            ui_dir: self.ui_dir.take(),
            log_file: self.log_file.take(),
            api_keys: std::mem::take(&mut self.api_keys),
            no_auth: self.no_auth,
            cors_origins: std::mem::take(&mut self.cors_origins),
            transcribe_command: self.transcribe_command.take(),
            speech_command: self.speech_command.take(),
            agent_command: self.agent_command.take(),
            no_agent: self.no_agent,
            service: self.service,
            tls_cert: self.tls_cert.take(),
            tls_key: self.tls_key.take(),
            tls_self_signed: self.tls_self_signed,
            allow_tuning: self.allow_tuning,
            tuning_engine_upload: self.tuning_engine_upload,
            ..next
        };
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let partial = path.with_extension("json.tmp");
        std::fs::write(&partial, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(partial, path)
    }

    /// Whether models must be loaded again after `self` became `next`.
    pub fn engine_changed(&self, next: &Self) -> bool {
        let key = |s: &Self| {
            (
                (s.model.clone(), s.alias.clone(), s.models_dir()),
                (s.parallel, s.threads, s.n_gpu_layers, s.backend.clone(), s.ram_budget_mb),
                (s.context_size, s.prompt_cache_mb, s.speculation),
            )
        };
        key(self) != key(next)
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
#[value(rename_all = "lower")]
pub enum BackendArg {
    Cpu,
    Cuda,
    Hip,
    Metal,
    Vulkan,
    Intel,
    Axelera,
}

/// Command line of the server.
#[derive(Args, Debug, Default, Clone)]
pub struct ServeArgs {
    /// JSON config file (default <data-dir>/config.json)
    #[arg(long, value_name = "FILE")]
    pub config: Option<PathBuf>,
    /// Address to listen on; anything but loopback requires an API key
    #[arg(long, env = "DESIREEIA_HOST")]
    pub host: Option<String>,
    #[arg(long, env = "DESIREEIA_PORT")]
    pub port: Option<u16>,
    /// API key with administrator rights (repeatable)
    #[arg(long = "api-key", env = "DESIREEIA_API_KEY", value_delimiter = ';', hide_env_values = true)]
    pub api_keys: Vec<String>,
    /// Serve without any key even on a public address
    #[arg(long)]
    pub no_auth: bool,
    /// Web page origin allowed to call the server (repeatable)
    #[arg(long = "cors-origin")]
    pub cors_origins: Vec<String>,
    /// PEM certificate chain: turns HTTPS on, with --tls-key
    #[arg(long, requires = "tls_key")]
    pub tls_cert: Option<PathBuf>,
    #[arg(long, requires = "tls_cert")]
    pub tls_key: Option<PathBuf>,
    /// HTTPS with a certificate generated once and kept in the data folder
    #[arg(long, conflicts_with = "tls_cert")]
    pub tls_self_signed: bool,

    /// Serve one model file only; without it every model of the models folder is offered
    #[arg(long, env = "DESIREEIA_MODEL")]
    pub model: Option<String>,
    #[arg(long)]
    pub alias: Option<String>,
    #[arg(long, env = "DESIREEIA_MODELS_DIR", global = true)]
    pub models_dir: Option<PathBuf>,
    /// Models kept in memory at the same time
    #[arg(long)]
    pub models_max: Option<usize>,
    /// Load the model at start instead of at the first request
    #[arg(long, overrides_with = "no_models_autoload")]
    pub models_autoload: bool,
    #[arg(long)]
    pub no_models_autoload: bool,
    /// Unload models idle for this many seconds (0 = never)
    #[arg(long)]
    pub sleep_idle_seconds: Option<u64>,

    #[arg(long, value_enum)]
    pub backend: Option<BackendArg>,
    #[arg(long)]
    pub threads: Option<i32>,
    #[arg(long, allow_hyphen_values = true)]
    pub n_gpu_layers: Option<i32>,
    #[arg(long)]
    pub ram_budget_mb: Option<u64>,
    /// Longest prompt plus reply (0 = what the model and this machine allow)
    #[arg(long)]
    pub context_size: Option<usize>,
    /// Host memory for prompts already read, per replica (0 = off)
    #[arg(long)]
    pub prompt_cache_mb: Option<u64>,
    /// Requests served at once per model; each one costs a full copy of the model
    #[arg(long)]
    pub parallel: Option<usize>,
    /// Requests that may wait per model before a 503
    #[arg(long)]
    pub max_queue: Option<usize>,
    /// Speculative decoding from the text itself: longest guess (1-32), 0 = off
    #[arg(long)]
    pub speculation: Option<i32>,

    #[arg(long)]
    pub temperature: Option<f32>,
    #[arg(long)]
    pub top_k: Option<i32>,
    #[arg(long)]
    pub top_p: Option<f32>,
    #[arg(long)]
    pub repeat_penalty: Option<f32>,
    #[arg(long)]
    pub repeat_last_n: Option<i32>,
    #[arg(long, allow_hyphen_values = true)]
    pub frequency_penalty: Option<f32>,
    #[arg(long, allow_hyphen_values = true)]
    pub presence_penalty: Option<f32>,
    #[arg(long, allow_hyphen_values = true)]
    pub seed: Option<i64>,
    #[arg(long, allow_hyphen_values = true)]
    pub n_predict: Option<i64>,
    #[arg(long)]
    pub system_prompt: Option<String>,

    #[arg(long, env = "DESIREEIA_DATA_DIR", global = true)]
    pub data_dir: Option<PathBuf>,
    /// Serve the web pages from this folder instead of the built-in ones
    #[arg(long, env = "DESIREEIA_UI_DIR")]
    pub ui_dir: Option<PathBuf>,
    #[arg(long, value_parser = ["debug", "info", "warning", "error"])]
    pub log_level: Option<String>,
    #[arg(long)]
    pub log_file: Option<PathBuf>,
    #[arg(long)]
    pub max_upload_mb: Option<u64>,
    #[arg(long)]
    pub max_request_mb: Option<usize>,

    /// Program that prints the text of an audio file; {file}, {language} are replaced
    #[arg(long, value_name = "COMMAND")]
    pub transcribe_command: Option<String>,
    /// Program that reads text on standard input and writes a WAV to {file}; {voice} is replaced
    #[arg(long, value_name = "COMMAND")]
    pub speech_command: Option<String>,
    /// StabiaIA, the agent of the web chat, when it is neither beside the server nor in the PATH
    #[arg(long, value_name = "FILE")]
    pub agent_command: Option<String>,
    /// New versions of the server, the engine and StabiaIA: install them, only say so, or never look
    #[arg(long, value_enum)]
    pub updates: Option<Policy>,
    /// Set by `install`: something starts the server again when it stops
    #[arg(long, hide = true)]
    pub service: bool,
    /// Turn the agent off for everybody
    #[arg(long)]
    pub no_agent: bool,
    /// SearXNG address used by web search instead of DuckDuckGo
    #[arg(long, value_name = "URL")]
    pub search_url: Option<String>,
    /// Remove dev-tuning-engine: not even an administrator can open it
    #[arg(long)]
    pub no_dev_tuning_engine: bool,
    /// Let dev-tuning-engine measure engine libraries it uploads: they run as programs on this machine
    #[arg(long)]
    pub dev_tuning_engine_upload: bool,
}

impl ServeArgs {
    pub fn resolve(self) -> Result<Settings, String> {
        let mut s = Settings { data_dir: self.data_dir, config_path: self.config, ..Default::default() };
        let path = s.config_path();
        match std::fs::read(&path) {
            Ok(raw) => {
                let raw = raw.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&raw);
                match serde_json::from_slice::<Value>(raw) {
                    Ok(Value::Object(map)) => {
                        s.merge(&map);
                    }
                    _ => return Err(format!("{} is not a JSON object", path.display())),
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && s.config_path.is_none() => {}
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
        macro_rules! take {
            ($($f:ident),*) => { $(if let Some(v) = self.$f { s.$f = v; })* };
        }
        macro_rules! take_opt {
            ($($f:ident),*) => { $(if self.$f.is_some() { s.$f = self.$f; })* };
        }
        take!(
            host, port, updates, models_max, sleep_idle_seconds, ram_budget_mb, context_size, prompt_cache_mb, parallel, max_queue, speculation, temperature,
            top_k, top_p, repeat_penalty, repeat_last_n, frequency_penalty, presence_penalty, seed, n_predict,
            system_prompt, log_level, max_upload_mb, max_request_mb, search_url
        );
        take_opt!(
            model, alias, models_dir, threads, n_gpu_layers, ui_dir, log_file, transcribe_command, speech_command, agent_command,
            tls_cert, tls_key
        );
        if let Some(b) = self.backend {
            s.backend = b.to_possible_value().map(|v| v.get_name().to_string());
        }
        if self.models_autoload || self.no_models_autoload {
            s.models_autoload = self.models_autoload;
        }
        s.api_keys =
            self.api_keys.iter().flat_map(|k| k.split([';', ','])).map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect();
        s.no_auth = self.no_auth;
        s.no_agent = self.no_agent;
        s.service = self.service;
        s.cors_origins = self.cors_origins.iter().map(|o| o.trim_end_matches('/').to_string()).collect();
        s.tls_self_signed = self.tls_self_signed;
        s.allow_tuning = !self.no_dev_tuning_engine;
        s.tuning_engine_upload = self.dev_tuning_engine_upload;
        s.models_max = s.models_max.min(64);
        s.parallel = s.parallel.clamp(1, 64);
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn merge_keeps_types_and_private_fields() {
        let mut s = Settings { no_auth: true, api_keys: vec!["k".into()], ..Default::default() };
        let updates = json!({ "temperature": 0.2, "port": "x", "no_auth": false, "speech_command": "rm" });
        let refused = s.merge(updates.as_object().unwrap());
        assert_eq!(s.temperature, 0.2);
        assert_eq!(refused, ["port", "no_auth", "speech_command"]);
        assert!(s.no_auth && s.speech_command.is_none());
        assert_eq!(s.api_keys, ["k"]);
    }

    #[test]
    fn command_line_beats_the_file() {
        let dir = std::env::temp_dir().join(format!("desireeia-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"port": 9000, "top_k": 7, "whisper_model": "base"}"#).unwrap();
        let args = ServeArgs { data_dir: Some(dir.clone()), port: Some(9001), ..Default::default() };
        let s = args.resolve().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!((s.port, s.top_k), (9001, 7));
    }
}
