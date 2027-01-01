// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Keeps the server, the engine and the agent at their last version. The engine comes from crates.io, where its
//! library is published ready to run; the server and Stabia come ready made from npm, or are built by cargo when
//! cargo installed the server. Every download is checked against the digest of its registry, a new engine is tried
//! in a process of its own first, and the server restarts only when nobody is using it.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256, Sha512};
use tokio::process::Command;

use crate::error::{ApiError, ApiResult};
use crate::state::{lock, unix_now, App, VERSION};
use crate::{agent, log};

/// The engine built into this program: the version of the `desireeia` crate it depends on.
pub const ENGINE: &str = "0.5.3";
/// Older ones cannot keep the memory of each person apart.
const FIRST_AGENT: [u64; 3] = [0, 1, 5];
const EVERY_SECONDS: u64 = 24 * 3600;
const QUIET_SECONDS: u64 = 300;
const MOST_BYTES: usize = 1 << 30;
/// Told to whoever starts the server as a service: start it again.
pub const RESTART_CODE: i32 = 75;

const LIBRARY: &str = if cfg!(windows) { "DesireeIALocaleEngine.dll" } else { "DesireeIALocaleEngine.so" };

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    #[default]
    Auto,
    /// Only say that there is something new.
    Notify,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Part {
    Server,
    Engine,
    Agent,
}

#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub part: Part,
    pub installed: Option<String>,
    pub latest: Option<String>,
    /// `current`, `available`, `installing`, `restart` (ready, used from the next start) or `error`.
    pub state: &'static str,
    pub error: Option<String>,
}

#[derive(Default)]
pub struct Updates {
    rows: Mutex<Vec<Row>>,
    checked: Mutex<u64>,
    working: AtomicBool,
    restart: AtomicBool,
    restart_now: AtomicBool,
    /// Version of the agent, read from the program itself.
    agent: Mutex<Option<String>>,
    /// Last moment at which somebody was using the server.
    used: Mutex<u64>,
}

/// `major.minor.patch`; previews are never offered.
fn version(text: &str) -> Option<[u64; 3]> {
    let mut parts = text.trim().split('.').map(|p| p.parse().ok());
    let v = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(v)
}

fn newer(a: &str, than: &str) -> bool {
    matches!((version(a), version(than)), (Some(a), Some(b)) if a > b)
}

/// The same numbers before the last are what makes an engine fit this server.
fn fits(engine: &str) -> bool {
    matches!((version(engine), version(ENGINE)), (Some(a), Some(b)) if a[..2] == b[..2])
}

fn engine_crate() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Some("desireeia-native-win-x64"),
        ("linux", "x86_64") => Some("desireeia-native-linux-x64"),
        ("linux", "aarch64") => Some("desireeia-native-linux-arm64"),
        _ => None,
    }
}

/// npm package and program inside it.
fn server_package() -> Option<(&'static str, &'static str)> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Some(("desireeia-server-win32-x64", "package/desireeia-server.exe")),
        ("linux", "x86_64") => Some(("desireeia-server-linux-x64", "package/desireeia-server")),
        ("linux", "aarch64") => Some(("desireeia-server-linux-arm64", "package/desireeia-server")),
        ("macos", "aarch64") => Some(("desireeia-server-darwin-arm64", "package/desireeia-server")),
        _ => None,
    }
}

fn agent_package() -> Option<(&'static str, &'static str)> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Some(("@stabia/stabia", "package/native/stabia-windows-x86_64.exe")),
        ("linux", "x86_64") => Some(("@stabia/stabia", "package/native/stabia-linux-x86_64")),
        _ => None,
    }
}

fn client() -> ApiResult<reqwest::Client> {
    let c = reqwest::Client::builder().user_agent(concat!("desireeia-server/", env!("CARGO_PKG_VERSION"))).https_only(true);
    c.connect_timeout(Duration::from_secs(15)).read_timeout(Duration::from_secs(60)).build().map_err(net)
}

fn net(e: reqwest::Error) -> ApiError {
    ApiError::internal(e.without_url().to_string())
}

fn failed(what: &str) -> ApiError {
    ApiError::internal(what.to_string())
}

/// Something to download, with the digest its registry gives.
struct Release {
    version: String,
    url: String,
    digest: Vec<u8>,
}

/// The last version of a crate that is not withdrawn and that `accept` wants.
async fn on_crates(name: &str, accept: impl Fn(&str) -> bool) -> ApiResult<Option<Release>> {
    let url = format!("https://index.crates.io/{}/{}/{name}", &name[..2], &name[2..4]);
    let answer = client()?.get(url).send().await.map_err(net)?;
    if answer.status() == 404 {
        return Ok(None);
    }
    let lines = answer.error_for_status().map_err(net)?.text().await.map_err(net)?;
    let all = lines.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter(|v| v["yanked"] != true);
    let best = all.filter_map(|v| Some((version(v["vers"].as_str()?)?, v))).filter(|(_, v)| accept(v["vers"].as_str().unwrap_or(""))).max_by_key(|v| v.0);
    let Some((_, v)) = best else { return Ok(None) };
    let vers = v["vers"].as_str().unwrap_or_default().to_string();
    let digest = unhex(v["cksum"].as_str().unwrap_or("")).ok_or_else(|| failed("crates.io gave no checksum"))?;
    Ok(Some(Release { url: format!("https://static.crates.io/crates/{name}/{name}-{vers}.crate"), version: vers, digest }))
}

async fn on_npm(name: &str) -> ApiResult<Option<Release>> {
    let answer = client()?.get(format!("https://registry.npmjs.org/{name}/latest")).send().await.map_err(net)?;
    if answer.status() == 404 {
        return Ok(None);
    }
    let v: Value = answer.error_for_status().map_err(net)?.json().await.map_err(net)?;
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    let digest = text(&v["dist"]["integrity"]);
    let digest = digest.strip_prefix("sha512-").and_then(|d| base64::engine::general_purpose::STANDARD.decode(d).ok());
    let release = Release { version: text(&v["version"]), url: text(&v["dist"]["tarball"]), digest: digest.ok_or_else(|| failed("npm gave no checksum"))? };
    if version(&release.version).is_none() {
        return Ok(None);
    }
    Ok(Some(release))
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    (s.len() == 64 && s.is_ascii()).then(|| (0..64).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect())?
}

/// The whole archive, after its digest was compared.
async fn fetch(r: &Release) -> ApiResult<Vec<u8>> {
    let mut answer = client()?.get(&r.url).send().await.map_err(net)?.error_for_status().map_err(net)?;
    let mut out = Vec::new();
    while let Some(part) = answer.chunk().await.map_err(net)? {
        if out.len() + part.len() > MOST_BYTES {
            return Err(failed("the download is larger than expected"));
        }
        out.extend_from_slice(&part);
    }
    tokio::task::spawn_blocking({
        let digest = r.digest.clone();
        move || {
            let got = if digest.len() == 32 { Sha256::digest(&out).to_vec() } else { Sha512::digest(&out).to_vec() };
            if got == digest { Ok(out) } else { Err(failed("the download does not match its checksum")) }
        }
    })
    .await
    .map_err(|e| failed(&e.to_string()))?
}

/// Writes in `to` the plain files of a tar.gz that `pick` names; nothing else of the archive is used.
fn unpack(archive: &[u8], to: &Path, pick: impl Fn(&str) -> Option<String>) -> std::io::Result<usize> {
    std::fs::create_dir_all(to)?;
    let mut count = 0;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(archive));
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.to_string_lossy().replace('\\', "/");
        let Some(name) = pick(&path).filter(|n| entry.header().entry_type().is_file() && crate::store::safe_component(n)) else { continue };
        let mut file = std::fs::File::create(to.join(name))?;
        std::io::copy(&mut entry.by_ref().take(MOST_BYTES as u64 * 2), &mut file)?;
        file.flush()?;
        file.sync_all()?;
        count += 1;
    }
    Ok(count)
}

#[cfg(unix)]
fn executable(file: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o755))
}
#[cfg(not(unix))]
fn executable(_: &Path) -> std::io::Result<()> {
    Ok(())
}

/// What a program prints as its version.
async fn says(program: &Path, args: &[&str], library: Option<&Path>) -> Option<String> {
    let mut c = Command::new(program);
    c.args(args).stdin(Stdio::null()).stderr(Stdio::null()).kill_on_drop(true);
    if let Some(l) = library {
        c.env("DESIREEIA_NATIVE_LIB", l);
    }
    let out = tokio::time::timeout(Duration::from_secs(60), c.output()).await.ok()?.ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    out.status.success().then(|| text.split_whitespace().last().map(str::to_string))?
}

/// Puts `new` in the place of `old`, which may be running: a running program can be renamed but not written.
fn swap(new: &Path, old: &Path) -> std::io::Result<()> {
    let aside = old.with_extension("old");
    let _ = std::fs::remove_file(&aside);
    let had = old.exists();
    if had {
        std::fs::rename(old, &aside)?;
    }
    std::fs::rename(new, old).inspect_err(|_| {
        if had {
            let _ = std::fs::rename(&aside, old);
        }
    })
}

// ---- engine variables on trial ----------------------------------------------------

/// Engine variables, and perhaps an engine build, that dev-tuning-engine asked to run the whole server with.
#[derive(Default, Serialize, Deserialize)]
pub struct Trial {
    env: std::collections::BTreeMap<String, String>,
    library: Option<PathBuf>,
    /// Starts since the last time the server was seen working with them.
    starts: u32,
}

/// What this process received from a trial, to be taken back before the next start.
static TRIED: Mutex<Vec<String>> = Mutex::new(Vec::new());

impl Trial {
    fn file(data: &Path) -> PathBuf {
        data.join("dev-engine.json")
    }

    /// Nothing to try: the server goes back to normal.
    pub fn save(data: &Path, env: std::collections::BTreeMap<String, String>, library: Option<PathBuf>) -> std::io::Result<()> {
        if env.is_empty() && library.is_none() {
            return std::fs::remove_file(Self::file(data)).or_else(|e| if e.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(e) });
        }
        std::fs::write(Self::file(data), serde_json::to_vec(&Self { env, library, starts: 0 })?)
    }

    /// Sets the variables, unless the server already stopped twice with them. Before any thread starts.
    fn begin(data: &Path) {
        let Some(mut t) = std::fs::read(Self::file(data)).ok().and_then(|raw| serde_json::from_slice::<Self>(&raw).ok()) else { return };
        if t.starts >= 2 || crate::bench::check_env(&t.env).is_err() {
            eprintln!("desireeia-server: the engine variables on trial are dropped: the server stopped with them");
            let _ = std::fs::rename(Self::file(data), data.join("dev-engine.failed.json"));
            return;
        }
        t.starts += 1;
        let _ = serde_json::to_vec(&t).map(|raw| std::fs::write(Self::file(data), raw));
        let library = t.library.map(|l| ("DESIREEIA_NATIVE_LIB".to_string(), l.display().to_string()));
        for (k, v) in t.env.into_iter().chain(library) {
            std::env::set_var(&k, v);
            lock(&TRIED).push(k);
        }
    }

    /// The server has been working for a while: these variables are good.
    fn works(data: &Path) {
        let file = Self::file(data);
        if let Some(mut t) = std::fs::read(&file).ok().and_then(|raw| serde_json::from_slice::<Self>(&raw).ok()).filter(|t| t.starts > 0) {
            t.starts = 0;
            let _ = serde_json::to_vec(&t).map(|raw| std::fs::write(file, raw));
        }
    }
}

// ---- the engine ----------------------------------------------------------------

/// The newest engine downloaded that is better than the built-in one.
pub fn engine(data: &Path) -> Option<(String, PathBuf)> {
    let dirs = std::fs::read_dir(data.join("engine")).ok()?.flatten();
    let found = dirs.filter_map(|d| Some((version(d.file_name().to_str()?)?, d.file_name().to_str()?.to_string(), d.path().join(LIBRARY))));
    let good = found.filter(|(_, v, file)| fits(v) && newer(v, ENGINE) && file.is_file());
    good.max_by_key(|f| f.0).map(|f| (f.1, f.2))
}

/// This program, as it was called at the start: after an update the system may answer with its old name.
pub fn exe() -> PathBuf {
    static EXE: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    EXE.get_or_init(|| std::env::current_exe().unwrap_or_default()).clone()
}

/// Uses the downloaded engine, if there is one; before any thread starts, because children read it too.
pub fn choose_engine(data: &Path) {
    exe();
    Trial::begin(data);
    if std::env::var_os("DESIREEIA_NATIVE_LIB").is_some_and(|v| !v.is_empty()) {
        return;
    }
    if let Some((v, file)) = engine(data) {
        match desireeia::load_library(&file) {
            Ok(()) => std::env::set_var("DESIREEIA_NATIVE_LIB", &file),
            Err(e) => {
                eprintln!("desireeia-server: engine {v} does not start, the built-in one is used: {e}");
                let _ = std::fs::remove_dir_all(data.join("engine").join(&v));
            }
        }
    }
}

async fn install_engine(data: &Path, r: &Release) -> ApiResult<()> {
    let archive = fetch(r).await?;
    let root = data.join("engine");
    let (fresh, ready) = (root.join(format!("{}.new", r.version)), root.join(&r.version));
    let _ = std::fs::remove_dir_all(&fresh);
    let to = fresh.clone();
    let count = tokio::task::spawn_blocking(move || {
        unpack(&archive, &to, |p| p.split_once("/lib/").map(|x| x.1.to_string()))
    });
    count.await.map_err(|e| failed(&e.to_string()))??;
    let library = std::path::absolute(fresh.join(LIBRARY))?;
    // Loaded by a program that may crash: not this one.
    let answer = says(&exe(), &["engine-check"], Some(&library)).await;
    if answer.as_deref() != Some(r.version.as_str()) {
        let _ = std::fs::remove_dir_all(&fresh);
        return Err(failed("the new engine does not work on this machine"));
    }
    let _ = std::fs::remove_dir_all(&ready);
    std::fs::rename(&fresh, &ready)?;
    // Only the last one is kept, besides what is loaded now and cannot always be deleted.
    for d in std::fs::read_dir(&root)?.flatten().filter(|d| d.path() != ready) {
        let _ = std::fs::remove_dir_all(d.path());
    }
    Ok(())
}

// ---- the programs ----------------------------------------------------------------

/// Where the server keeps the agent it installs.
pub fn agent_path(data: &Path) -> PathBuf {
    data.join("bin").join(if cfg!(windows) { "stabia.exe" } else { "stabia" })
}

async fn install_program(r: &Release, inside: &str, to: &Path) -> ApiResult<()> {
    let archive = fetch(r).await?;
    let dir = to.parent().ok_or_else(|| failed("no folder for the program"))?;
    let name = format!("{}.new{}", to.file_stem().unwrap_or_default().to_string_lossy(), if cfg!(windows) { ".exe" } else { "" });
    let (folder, fresh, inside) = (dir.to_path_buf(), dir.join(&name), inside.to_string());
    let count = tokio::task::spawn_blocking(move || unpack(&archive, &folder, |p| (p == inside).then(|| name.clone())));
    if count.await.map_err(|e| failed(&e.to_string()))?? != 1 {
        return Err(failed("the package has no program for this machine"));
    }
    executable(&fresh)?;
    if says(&fresh, &["--version"], None).await.as_deref() != Some(r.version.as_str()) {
        let _ = std::fs::remove_file(&fresh);
        return Err(failed("the new program does not start on this machine"));
    }
    Ok(swap(&fresh, to)?)
}

/// Whether cargo put this program where it is.
fn by_cargo(exe: &Path) -> bool {
    let home = std::env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| Some(crate::config::home().join(".cargo")));
    home.is_some_and(|h| exe.parent() == Some(&h.join("bin")))
}

async fn cargo_install(version: &str, exe: &Path) -> ApiResult<()> {
    // Windows does not let cargo write over a running program.
    let aside = exe.with_extension("old");
    let _ = std::fs::remove_file(&aside);
    if cfg!(windows) {
        std::fs::rename(exe, &aside)?;
    }
    let work = Command::new("cargo").args(["install", "desireeia-server", "--locked", "--force", "--version", version]).stdin(Stdio::null()).kill_on_drop(true).output();
    let done = tokio::time::timeout(Duration::from_secs(3600), work).await;
    let error = match done {
        Ok(Ok(out)) if out.status.success() && exe.is_file() => return Ok(()),
        Ok(Ok(out)) => String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("cargo failed").to_string(),
        Ok(Err(e)) => format!("cargo: {e}"),
        Err(_) => "cargo took too long".into(),
    };
    if cfg!(windows) && !exe.is_file() {
        std::fs::rename(&aside, exe)?;
    }
    Err(failed(&error))
}

// ---- the work ----------------------------------------------------------------

impl Updates {
    /// Asks the agent which version it is; programs are not started at every page.
    pub async fn read_agent(&self, app: &App) {
        let program = if app.settings().no_agent { None } else { agent::program(&app.settings()) };
        let found = match program {
            Some(p) => says(&p, &["--version"], None).await,
            None => None,
        };
        *lock(&self.agent) = found;
    }

    /// What is running now.
    pub fn versions(&self) -> Value {
        json!({ "server": VERSION, "engine": desireeia::version().ok(), "agent": *lock(&self.agent) })
    }

    pub fn status(&self) -> Value {
        json!({ "parts": *lock(&self.rows), "checked": *lock(&self.checked), "working": self.working.load(Ordering::Relaxed),
                "restart": self.restart.load(Ordering::Relaxed) })
    }

    fn set(&self, part: Part, state: &'static str, error: Option<String>) {
        if let Some(r) = lock(&self.rows).iter_mut().find(|r| r.part == part) {
            (r.state, r.error) = (state, error);
        }
    }

    pub fn restart_now(&self) {
        self.restart_now.store(true, Ordering::SeqCst);
    }

    /// Whether the server should start again now: a developer asked, or something new is ready and nobody would notice.
    pub fn restart_due(&self, app: &App) -> bool {
        if self.restart_now.load(Ordering::SeqCst) {
            return true;
        }
        if app.started.elapsed().as_secs() >= 60 {
            // Once is enough, but reading one small file is nothing.
            Trial::works(&app.settings().data_dir());
        }
        let now = unix_now();
        let mut used = lock(&self.used);
        if *used == 0 || !app.active.list().is_empty() || app.agents.working() || app.tuning.busy() || app.pulls.working() {
            *used = now;
        }
        self.restart.load(Ordering::Relaxed) && !self.working.load(Ordering::Relaxed) && app.settings().updates == Policy::Auto && now - *used >= QUIET_SECONDS
    }

    /// Runs a check in the background, unless one is running or the last is recent.
    pub fn tick(app: &Arc<App>) {
        let policy = app.settings().updates;
        if policy != Policy::Off && unix_now() - *lock(&app.updates.checked) >= EVERY_SECONDS {
            Self::start(app, policy == Policy::Auto);
        }
    }

    pub fn start(app: &Arc<App>, install: bool) {
        if app.updates.working.swap(true, Ordering::SeqCst) {
            return;
        }
        let app = app.clone();
        tokio::spawn(async move {
            // Also after an error: a machine without Internet is not asked again every few seconds.
            *lock(&app.updates.checked) = unix_now();
            app.updates.work(&app, install).await;
            app.updates.working.store(false, Ordering::SeqCst);
        });
    }

    pub async fn work(&self, app: &App, install: bool) {
        let data = app.settings().data_dir();
        let exe = exe();
        let cargo = by_cargo(&exe);
        let mut rows = Vec::new();
        let mut found = Vec::new();
        let mut add = |part, installed: Option<String>, waiting: Option<String>, latest: ApiResult<Option<Release>>| {
            let have = waiting.as_deref().or(installed.as_deref()).unwrap_or("0.0.0").to_string();
            let (latest, error) = match latest {
                Ok(l) => (l, None),
                Err(e) => (None, Some(e.message)),
            };
            let better = latest.as_ref().is_some_and(|l| newer(&l.version, &have));
            let state = if error.is_some() { "error" } else if better { "available" } else if waiting.is_some() { "restart" } else { "current" };
            rows.push(Row { part, installed, latest: latest.as_ref().map(|l| l.version.clone()), state, error });
            if let Some(l) = latest.filter(|_| better) {
                found.push((part, l));
            }
        };

        let waiting = lock(&self.rows).iter().find(|r| r.part == Part::Server && r.state == "restart").and_then(|r| r.latest.clone());
        let latest = match (cargo, server_package()) {
            (true, _) => on_crates("desireeia-server", |_| true).await,
            (false, Some((name, _))) => on_npm(name).await,
            (false, None) => Ok(None),
        };
        add(Part::Server, Some(VERSION.into()), waiting, latest);

        let running = desireeia::version().ok();
        let waiting = engine(&data).map(|e| e.0).filter(|v| Some(v) != running.as_ref());
        let own = std::env::var_os("DESIREEIA_NATIVE_LIB").is_some_and(|p| !Path::new(&p).starts_with(data.join("engine")));
        if let Some(name) = engine_crate().filter(|_| !own) {
            add(Part::Engine, running, waiting, on_crates(name, fits).await);
        }

        let program = agent::program(&app.settings());
        let given = app.settings().agent_command.is_some();
        if let Some((name, _)) = agent_package().filter(|_| !given && !app.settings().no_agent) {
            let installed = match &program {
                Some(p) => says(p, &["--version"], None).await,
                None => None,
            };
            let latest = on_npm(name).await.map(|r| r.filter(|r| version(&r.version) >= Some(FIRST_AGENT)));
            add(Part::Agent, installed, None, latest);
        }
        *lock(&self.rows) = rows;
        if !install {
            return;
        }
        for (part, release) in found {
            self.set(part, "installing", None);
            let done = match part {
                Part::Engine => install_engine(&data, &release).await,
                Part::Agent => match agent_package() {
                    Some((_, inside)) => install_program(&release, inside, &agent_path(&data)).await,
                    None => continue,
                },
                Part::Server if cargo => cargo_install(&release.version, &exe).await,
                Part::Server => match server_package() {
                    Some((_, inside)) => install_program(&release, inside, &exe).await,
                    None => continue,
                },
            };
            match done {
                Ok(()) => {
                    log::info(format!("{} {} installed", serde_json::to_value(part).unwrap_or_default().as_str().unwrap_or(""), release.version));
                    if part == Part::Agent {
                        *lock(&self.agent) = Some(release.version.clone());
                        if let Some(r) = lock(&self.rows).iter_mut().find(|r| r.part == part) {
                            (r.state, r.installed) = ("current", Some(release.version));
                        }
                    } else {
                        self.set(part, "restart", None);
                        self.restart.store(true, Ordering::SeqCst);
                    }
                }
                Err(e) => {
                    log::warning(format!("update to {} failed: {}", release.version, e.message));
                    self.set(part, "error", Some(e.message));
                }
            }
        }
    }
}

/// Starts this program again, with the same arguments, once the server has closed.
pub fn again(service: bool) -> ! {
    let mut c = std::process::Command::new(exe());
    c.args(std::env::args_os().skip(1));
    // Chosen again: the newest may be another one.
    if std::env::var_os("DESIREEIA_NATIVE_LIB").is_some_and(|p| PathBuf::from(p).parent().and_then(Path::parent).is_some_and(|d| d.ends_with("engine"))) {
        c.env_remove("DESIREEIA_NATIVE_LIB");
    }
    for k in lock(&TRIED).iter() {
        c.env_remove(k);
    }
    // The npm launcher starts it again too.
    if (service || std::env::var_os("DESIREEIA_SUPERVISED").is_some()) && cfg!(windows) {
        std::process::exit(RESTART_CODE);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        eprintln!("desireeia-server: {}", c.exec());
        std::process::exit(RESTART_CODE)
    }
    #[cfg(not(unix))]
    std::process::exit(if c.spawn().is_ok() { 0 } else { RESTART_CODE })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert!(newer("0.10.0", "0.9.9") && newer("1.0.0", "0.99.0") && !newer("0.5.1", "0.5.1"));
        assert!(!newer("0.6.0-rc.1", "0.5.1") && !newer("", "0.5.1") && !newer("1.2.3.4", "0.5.1"));
        assert!(fits("0.5.9") && !fits("0.6.0"));
        let lockfile = include_str!("../Cargo.lock").replace('\r', "");
        assert!(lockfile.contains(&format!("name = \"desireeia\"\nversion = \"{ENGINE}\"")), "ENGINE is not the version of the crate");
    }

    #[test]
    fn only_the_wanted_files_leave_the_archive() {
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
        for (name, text) in [("x-1/lib/a.so", "engine"), ("x-1/src/lib.rs", "no"), ("x-1/lib/deep/b.so", "no")] {
            let mut h = tar::Header::new_gnu();
            h.set_size(text.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            tar.append_data(&mut h, name, text.as_bytes()).unwrap();
        }
        let archive = tar.into_inner().unwrap().finish().unwrap();
        let to = std::env::temp_dir().join(format!("desireeia-update-{}", std::process::id()));
        let n = unpack(&archive, &to, |p| p.split_once("/lib/").map(|x| x.1.to_string())).unwrap();
        assert_eq!((n, std::fs::read(to.join("a.so")).unwrap()), (1, b"engine".to_vec()));
        let (old, new) = (to.join("p.exe"), to.join("n.exe"));
        std::fs::write(&old, "1").unwrap();
        std::fs::write(&new, "2").unwrap();
        swap(&new, &old).unwrap();
        assert_eq!((std::fs::read(&old).unwrap(), new.exists()), (b"2".to_vec(), false));
        std::fs::remove_dir_all(to).unwrap();
    }

    #[test]
    fn a_trial_that_fails_twice_is_dropped() {
        let data = std::env::temp_dir().join(format!("desireeia-trial-{}", std::process::id()));
        std::fs::create_dir_all(&data).unwrap();
        let env = [("DESIREEIA_TEST_TRIAL".to_string(), "1".to_string())].into();
        Trial::save(&data, env, None).unwrap();
        for _ in 0..2 {
            std::env::remove_var("DESIREEIA_TEST_TRIAL");
            Trial::begin(&data);
            assert_eq!(std::env::var("DESIREEIA_TEST_TRIAL").as_deref(), Ok("1"));
        }
        std::env::remove_var("DESIREEIA_TEST_TRIAL");
        Trial::begin(&data);
        assert!(std::env::var("DESIREEIA_TEST_TRIAL").is_err() && data.join("dev-engine.failed.json").is_file());
        Trial::save(&data, Default::default(), None).unwrap();
        std::fs::remove_dir_all(data).unwrap();
    }

    /// Needs the Internet: `cargo test -- --ignored registries`.
    #[tokio::test]
    #[ignore]
    async fn registries() {
        let r = on_crates(engine_crate().unwrap(), fits).await.unwrap().unwrap();
        assert!(!newer(ENGINE, &r.version), "{}", r.version);
        let to = std::env::temp_dir().join(format!("desireeia-registry-{}", std::process::id()));
        let archive = fetch(&r).await.unwrap();
        assert!(unpack(&archive, &to, |p| p.split_once("/lib/").map(|x| x.1.to_string())).unwrap() > 0);
        assert!(to.join(LIBRARY).is_file());
        std::fs::remove_dir_all(to).unwrap();
        let wrong = Release { digest: vec![0; 32], ..r };
        assert!(fetch(&wrong).await.is_err());
        assert!(on_crates("desireeia-no-such-crate", |_| true).await.unwrap().is_none());
        let npm = on_npm("@stabia/stabia").await.unwrap().unwrap();
        assert!(version(&npm.version).is_some() && npm.digest.len() == 64);
    }
}
