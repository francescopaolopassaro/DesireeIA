// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Who may use the server: people with a password, API keys, their limits and what they used.
//! Passwords are stored as PBKDF2 and keys as SHA-256; a key is shown once, when it is created.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use ring::pbkdf2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{ApiError, ApiResult};
use crate::state::unix_now;

const ROUNDS: u32 = 600_000;
pub const SESSION_SECONDS: u64 = 12 * 3600;
const MAX_FAILURES: u32 = 5;
const LOCK_SECONDS: u64 = 60;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Inference only.
    #[default]
    User,
    Admin,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct User {
    pub id: String,
    pub login: String,
    pub name: String,
    pub group: String,
    pub role: Role,
    pub password: String,
    /// The password is one everybody knows: the pages ask to change it.
    pub must_change: bool,
    pub web: bool,
    pub api: bool,
    /// May use the agent, which works on the server itself.
    pub agent: bool,
    /// Tokens per day, 0 = no limit.
    pub daily_tokens: u64,
    /// Models allowed, empty = all.
    pub models: Vec<String>,
    pub created: u64,
    pub last_seen: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Key {
    pub id: String,
    pub name: String,
    /// The user it belongs to; empty = the server itself.
    pub user: String,
    pub role: Role,
    pub hash: String,
    /// First characters, to tell keys apart.
    pub hint: String,
    pub enabled: bool,
    pub models: Vec<String>,
    /// Requests per minute, 0 = no limit.
    pub rate: u32,
    pub daily_tokens: u64,
    pub created: u64,
    pub expires: Option<u64>,
    pub last_seen: u64,
}

/// Tokens of one person or key.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub day: u64,
    pub today: u64,
    pub requests: u64,
    pub prompt: u64,
    pub cached: u64,
    pub completion: u64,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct Data {
    users: Vec<User>,
    keys: Vec<Key>,
    usage: HashMap<String, Usage>,
    /// By the digest of their token: a restart signs nobody out.
    sessions: HashMap<String, Session>,
}

#[derive(Serialize, Deserialize)]
struct Session {
    user: String,
    expires: u64,
}

#[derive(Default)]
struct Inner {
    data: Data,
    dirty: bool,
    /// Keys lent to programs the server runs for somebody.
    lent: HashMap<String, Identity>,
    recent: HashMap<String, VecDeque<u64>>,
    failures: HashMap<String, (u32, u64)>,
}

/// The caller of a request, after its key or session was checked.
#[derive(Clone, Debug, Default)]
pub struct Identity {
    pub name: String,
    pub role: Role,
    pub user: String,
    pub key: String,
    /// Signed in on the web pages.
    pub web: bool,
    pub models: Vec<String>,
    /// Whether its answers think first, for the agent: the person chooses it at every request.
    pub think: Option<Arc<AtomicBool>>,
}

impl Identity {
    pub fn local(role: Role) -> Self {
        Self { name: "local".into(), role, ..Default::default() }
    }
    /// What the queue shares turns between.
    pub fn owner(&self) -> &str {
        if !self.user.is_empty() {
            &self.user
        } else if !self.key.is_empty() {
            &self.key
        } else {
            "local"
        }
    }
    pub fn allows(&self, model: &str) -> bool {
        self.models.is_empty() || self.models.iter().any(|m| m == model)
    }
    pub fn need(&self, role: Role) -> ApiResult<()> {
        if self.role >= role {
            return Ok(());
        }
        Err(ApiError::forbidden("only an administrator can do this"))
    }
}

pub struct Access {
    path: PathBuf,
    startup: Vec<String>,
    inner: Mutex<Inner>,
}

const DEFAULT_LOGIN: &str = "admin";
const DEFAULT_PASSWORD: &str = "admin";

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn random_hex(n: usize) -> String {
    let mut buf = vec![0u8; n];
    getrandom::fill(&mut buf).expect("the system random generator is available");
    hex(&buf)
}

pub fn digest(key: &str) -> String {
    hex(&Sha256::digest(key.as_bytes()))
}

/// Compares without stopping at the first difference.
pub fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

/// Slow on purpose: call it on a blocking thread.
pub fn hash_password(password: &str) -> String {
    let salt = random_hex(16);
    let mut out = [0u8; 32];
    let rounds = NonZeroU32::new(ROUNDS).expect("not zero");
    pbkdf2::derive(pbkdf2::PBKDF2_HMAC_SHA256, rounds, salt.as_bytes(), password.as_bytes(), &mut out);
    format!("{ROUNDS}${salt}${}", hex(&out))
}

fn password_ok(stored: &str, password: &str) -> bool {
    let mut parts = stored.split('$');
    let (Some(rounds), Some(salt), Some(want)) = (parts.next(), parts.next(), parts.next()) else { return false };
    let Some(rounds) = rounds.parse().ok().and_then(NonZeroU32::new) else { return false };
    let mut out = [0u8; 32];
    pbkdf2::derive(pbkdf2::PBKDF2_HMAC_SHA256, rounds, salt.as_bytes(), password.as_bytes(), &mut out);
    same(&hex(&out), want)
}

pub fn check_password_rules(password: &str) -> ApiResult<()> {
    if password.chars().count() < 10 {
        return Err(ApiError::param("password", "the password needs at least 10 characters"));
    }
    Ok(())
}

fn too_many(code: &'static str, message: impl Into<String>) -> ApiError {
    ApiError::new(429, "rate_limit_error", code, message)
}

/// Writes a file that only its owner may read.
pub fn write_private(path: &std::path::Path, content: &[u8]) -> std::io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path)?;
    std::io::Write::write_all(&mut file, content)?;
    file.sync_all()
}

impl Access {
    pub fn open(path: PathBuf, startup_keys: &[String]) -> std::io::Result<Self> {
        let data = match std::fs::read(&path) {
            Ok(raw) => serde_json::from_slice(&raw)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Data::default(),
            Err(e) => return Err(e),
        };
        let startup = startup_keys.iter().map(|k| digest(k)).collect();
        Ok(Self { path, startup, inner: Mutex::new(Inner { data, ..Default::default() }) })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether an administrator exists: from then on every request must say who it is.
    pub fn enabled(&self) -> bool {
        !self.startup.is_empty() || self.has_admin()
    }

    pub fn has_admin(&self) -> bool {
        let g = self.lock();
        g.data.users.iter().any(|u| u.role == Role::Admin)
            || g.data.keys.iter().any(|k| k.role == Role::Admin && k.enabled && k.expires.is_none())
    }

    /// The administrator every new server starts with.
    pub fn create_default_admin(&self) -> ApiResult<()> {
        if self.has_admin() { Ok(()) } else { self.reset_admin() }
    }

    /// Gives the user `admin` its first password back, creating it when missing. The others stay as they are.
    pub fn reset_admin(&self) -> ApiResult<()> {
        let old = self.lock().data.users.iter().find(|u| u.login == DEFAULT_LOGIN).cloned();
        if let Some(mut user) = old {
            (user.role, user.web, user.password) = (Role::Admin, true, hash_password(DEFAULT_PASSWORD));
            let mut user = self.put_user(user)?;
            user.must_change = true;
            return self.put_user(user).map(drop);
        }
        let user = User {
            login: DEFAULT_LOGIN.into(), name: "Admin".into(), role: Role::Admin, web: true, api: true, agent: true, password: hash_password(DEFAULT_PASSWORD), must_change: true,
            ..Default::default()
        };
        self.put_user(user).map(drop)
    }

    /// Whether the first administrator still has the password everybody knows.
    pub fn is_new(&self) -> bool {
        self.lock().data.users.iter().any(|u| u.must_change && u.login == DEFAULT_LOGIN)
    }

    /// Replaces a password after checking the old one. Slow on purpose, like `login`.
    pub fn change_password(&self, login: &str, old: &str, new: &str) -> ApiResult<()> {
        check_password_rules(new)?;
        let (mut user, token) = self.login(login, old)?;
        self.logout(&token);
        if new == old {
            return Err(ApiError::param("new_password", "the new password is the same as the old one"));
        }
        user.password = hash_password(new);
        self.put_user(user).map(drop)
    }

    // ---- who is calling -------------------------------------------------------

    pub fn by_key(&self, secret: &str) -> Option<Identity> {
        let h = digest(secret);
        if self.startup.iter().any(|k| same(k, &h)) {
            return Some(Identity { name: "startup key".into(), role: Role::Admin, key: "startup".into(), ..Default::default() });
        }
        let now = unix_now();
        let mut g = self.lock();
        if let Some(who) = g.lent.get(&h) {
            return Some(who.clone());
        }
        let data = &mut g.data;
        let k = data.keys.iter_mut().find(|k| same(&k.hash, &h))?;
        if !k.enabled || k.expires.is_some_and(|t| t <= now) {
            return None;
        }
        let mut models = k.models.clone();
        if !k.user.is_empty() {
            let u = data.users.iter().find(|u| u.id == k.user).filter(|u| u.api)?;
            // A key never opens more than its owner may use.
            if models.is_empty() {
                models = u.models.clone();
            } else if !u.models.is_empty() {
                models.retain(|m| u.models.contains(m));
                if models.is_empty() {
                    models.push(String::new());
                }
            }
        }
        k.last_seen = now;
        Some(Identity { name: k.name.clone(), role: k.role, user: k.user.clone(), key: k.id.clone(), web: false, models, think: None })
    }

    /// A key in memory only, for a program that acts for `who`. It never has more rights than a user.
    pub fn lend(&self, who: &Identity, think: Arc<AtomicBool>) -> String {
        let token = random_hex(32);
        self.lock().lent.insert(digest(&token), Identity { role: Role::User, web: false, think: Some(think), ..who.clone() });
        token
    }

    pub fn take_back(&self, token: &str) {
        self.lock().lent.remove(&digest(token));
    }

    pub fn by_session(&self, token: &str) -> Option<Identity> {
        let now = unix_now();
        let mut g = self.lock();
        let id = g.data.sessions.get(&digest(token)).filter(|s| s.expires > now)?.user.clone();
        let u = g.data.users.iter_mut().find(|u| u.id == id && u.web)?;
        u.last_seen = now;
        Some(Identity { name: u.name.clone(), role: u.role, user: id, key: String::new(), web: true, models: u.models.clone(), think: None })
    }

    /// Checks a password and opens a session. Slow on purpose: call it on a blocking thread.
    pub fn login(&self, login: &str, password: &str) -> ApiResult<(User, String)> {
        let now = unix_now();
        let name = login.trim().to_lowercase();
        let user = {
            let g = self.lock();
            if g.failures.get(&name).is_some_and(|f| f.0 >= MAX_FAILURES && now < f.1 + LOCK_SECONDS) {
                return Err(too_many("login_locked", "too many wrong passwords: wait a minute"));
            }
            g.data.users.iter().find(|u| u.login == name).cloned()
        };
        // An unknown name costs the same time as a wrong password.
        let stored = user.as_ref().map_or_else(|| format!("{ROUNDS}$none$none"), |u| u.password.clone());
        let ok = password_ok(&stored, password);
        let mut g = self.lock();
        let Some(user) = user.filter(|u| ok && u.web) else {
            g.failures.retain(|_, f| now < f.1 + LOCK_SECONDS);
            if g.failures.len() < 10_000 {
                let f = g.failures.entry(name).or_default();
                *f = (f.0 + 1, now);
            }
            return Err(ApiError::new(401, "authentication_error", "wrong_password", "wrong name or password"));
        };
        g.failures.remove(&name);
        g.data.sessions.retain(|_, s| s.expires > now);
        let token = random_hex(32);
        g.data.sessions.insert(digest(&token), Session { user: user.id.clone(), expires: now + SESSION_SECONDS });
        g.dirty = true;
        Ok((user, token))
    }

    pub fn logout(&self, token: &str) {
        let mut g = self.lock();
        g.data.sessions.remove(&digest(token));
        g.dirty = true;
    }

    // ---- limits ---------------------------------------------------------------

    /// Refuses a request over the limits of its key or user, and counts it otherwise.
    pub fn admit(&self, who: &Identity) -> ApiResult<()> {
        let now = unix_now();
        let day = now / 86_400;
        let mut g = self.lock();
        let used = |g: &Inner, id: &str| g.data.usage.get(id).filter(|u| u.day == day).map_or(0, |u| u.today);
        let limits = [
            (&who.user, g.data.users.iter().find(|u| u.id == who.user).map_or(0, |u| u.daily_tokens)),
            (&who.key, g.data.keys.iter().find(|k| k.id == who.key).map_or(0, |k| k.daily_tokens)),
        ];
        for (id, max) in limits {
            if max > 0 && used(&g, id) >= max {
                return Err(ApiError::new(429, "insufficient_quota", "insufficient_quota", format!("the daily limit of {max} tokens is used up")));
            }
        }
        let rate = g.data.keys.iter().find(|k| k.id == who.key).map_or(0, |k| k.rate) as usize;
        if rate > 0 {
            let recent = g.recent.entry(who.key.clone()).or_default();
            while recent.front().is_some_and(|t| t + 60 <= now) {
                recent.pop_front();
            }
            if recent.len() >= rate {
                return Err(too_many("rate_limit_exceeded", format!("this key allows {rate} requests per minute")));
            }
            recent.push_back(now);
        }
        Ok(())
    }

    pub fn used(&self, who: &Identity, prompt: u64, cached: u64, completion: u64) {
        let day = unix_now() / 86_400;
        let mut g = self.lock();
        for id in [&who.user, &who.key] {
            if id.is_empty() {
                continue;
            }
            let u = g.data.usage.entry(id.clone()).or_default();
            if u.day != day {
                (u.day, u.today) = (day, 0);
            }
            u.today += prompt + completion;
            u.requests += 1;
            u.prompt += prompt;
            u.cached += cached;
            u.completion += completion;
        }
        g.dirty = true;
    }

    pub fn usage(&self, id: &str) -> Usage {
        let day = unix_now() / 86_400;
        let mut u = self.lock().data.usage.get(id).cloned().unwrap_or_default();
        if u.day != day {
            (u.day, u.today) = (day, 0);
        }
        u
    }

    // ---- users ----------------------------------------------------------------

    pub fn users(&self) -> Vec<User> {
        self.lock().data.users.clone()
    }

    pub fn user(&self, id: &str) -> Option<User> {
        self.lock().data.users.iter().find(|u| u.id == id).cloned()
    }

    /// Adds a user, or replaces the one with the same id.
    pub fn put_user(&self, mut user: User) -> ApiResult<User> {
        user.login = user.login.trim().to_lowercase();
        user.name = user.name.trim().chars().take(80).collect();
        let valid = |c: char| c.is_ascii_alphanumeric() || "._-@".contains(c);
        if user.login.is_empty() || user.login.len() > 64 || !user.login.chars().all(valid) {
            return Err(ApiError::param("login", "a user name takes letters, digits and . _ - @"));
        }
        if user.name.is_empty() {
            user.name = user.login.clone();
        }
        let mut g = self.lock();
        if g.data.users.iter().any(|u| u.login == user.login && u.id != user.id) {
            return Err(ApiError::param("login", "this user name is taken"));
        }
        if user.id.is_empty() {
            user.id = format!("u-{}", random_hex(6));
            user.created = unix_now();
            g.data.users.push(user.clone());
        } else {
            let last = user.role != Role::Admin || !user.web;
            if last && !g.data.users.iter().any(|u| u.role == Role::Admin && u.web && u.id != user.id) {
                let was = g.data.users.iter().any(|u| u.id == user.id && u.role == Role::Admin);
                if was {
                    return Err(ApiError::invalid("this is the last administrator"));
                }
            }
            let old = g.data.users.iter_mut().find(|u| u.id == user.id).ok_or_else(|| ApiError::not_found("no such user"))?;
            let changed = old.password != user.password;
            if changed {
                user.must_change = false;
            }
            *old = user.clone();
            if changed {
                g.data.sessions.retain(|_, s| s.user != user.id);
            }
        }
        self.save(&mut g)?;
        Ok(user)
    }

    pub fn delete_user(&self, id: &str) -> ApiResult<()> {
        let mut g = self.lock();
        let Some(user) = g.data.users.iter().find(|u| u.id == id).cloned() else {
            return Err(ApiError::not_found("no such user"));
        };
        if user.role == Role::Admin && g.data.users.iter().filter(|u| u.role == Role::Admin).count() == 1 {
            return Err(ApiError::invalid("this is the last administrator"));
        }
        g.data.users.retain(|u| u.id != id);
        g.data.keys.retain(|k| k.user != id);
        g.data.usage.remove(id);
        g.data.sessions.retain(|_, s| s.user != id);
        self.save(&mut g)
    }

    // ---- keys -----------------------------------------------------------------

    pub fn keys(&self) -> Vec<Key> {
        let now = unix_now();
        self.lock().data.keys.iter().filter(|k| k.expires.is_none_or(|t| t > now)).cloned().collect()
    }

    /// Creates a key and returns it with its secret, which is not kept.
    pub fn create_key(&self, mut key: Key) -> ApiResult<(Key, String)> {
        let secret = format!("dsr-{}", random_hex(24));
        key.id = format!("k-{}", random_hex(6));
        key.name = key.name.trim().chars().take(80).collect();
        if key.name.is_empty() {
            return Err(ApiError::param("name", "a key needs a name"));
        }
        key.hash = digest(&secret);
        key.hint = secret[..10].to_string();
        key.enabled = true;
        key.created = unix_now();
        let now = key.created;
        let mut g = self.lock();
        if !key.user.is_empty() && !g.data.users.iter().any(|u| u.id == key.user) {
            return Err(ApiError::param("user", "no such user"));
        }
        g.data.keys.retain(|k| k.expires.is_none_or(|t| t > now));
        g.data.keys.push(key.clone());
        self.save(&mut g)?;
        Ok((key, secret))
    }

    pub fn update_key(&self, id: &str, change: impl FnOnce(&mut Key)) -> ApiResult<Key> {
        let mut g = self.lock();
        let key = g.data.keys.iter_mut().find(|k| k.id == id).ok_or_else(|| ApiError::not_found("no such key"))?;
        change(key);
        let key = key.clone();
        self.save(&mut g)?;
        Ok(key)
    }

    pub fn delete_keys(&self, which: impl Fn(&Key) -> bool) -> ApiResult<usize> {
        let mut g = self.lock();
        let before = g.data.keys.len();
        g.data.keys.retain(|k| !which(k));
        let gone = before - g.data.keys.len();
        if gone > 0 {
            self.save(&mut g)?;
        }
        Ok(gone)
    }

    /// Writes the usage counters if they changed.
    pub fn flush(&self) -> ApiResult<()> {
        let mut g = self.lock();
        if g.dirty {
            self.save(&mut g)?;
        }
        Ok(())
    }

    fn save(&self, g: &mut Inner) -> ApiResult<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let partial = self.path.with_extension("json.tmp");
        write_private(&partial, &serde_json::to_vec_pretty(&g.data).map_err(std::io::Error::from)?)?;
        std::fs::rename(partial, &self.path)?;
        g.dirty = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(name: &str) -> (Access, PathBuf) {
        let path = std::env::temp_dir().join(format!("desireeia-access-{name}-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        (Access::open(path.clone(), &[]).unwrap(), path)
    }

    fn person(login: &str, role: Role) -> User {
        User { login: login.into(), role, web: true, api: true, password: hash_password("correct horse"), ..Default::default() }
    }

    #[test]
    fn the_first_administrator_changes_password() {
        let (a, path) = open("first");
        a.create_default_admin().unwrap();
        a.create_default_admin().unwrap();
        assert_eq!((a.users().len(), a.is_new()), (1, true));
        assert!(a.change_password("admin", "wrong", "a-longer-one-1").is_err() && a.change_password("admin", "admin", "admin").is_err());
        a.change_password("admin", "admin", "a-longer-one-1").unwrap();
        assert!(a.login("admin", "admin").is_err() && !a.is_new());
        a.reset_admin().unwrap();
        assert!(a.is_new() && a.login("admin", "admin").is_ok());
        a.change_password("admin", "admin", "a-longer-one-1").unwrap();
        let token = a.login("admin", "a-longer-one-1").unwrap().1;
        a.flush().unwrap();
        let again = Access::open(path.clone(), &[]).unwrap();
        assert!(again.by_session(&token).is_some(), "a restart signs nobody out");
        assert!(!std::fs::read_to_string(&path).unwrap().contains(&token));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn passwords_sessions_and_the_last_administrator() {
        let (a, path) = open("users");
        assert!(!a.enabled());
        let boss = a.put_user(person("Boss", Role::Admin)).unwrap();
        assert!(a.enabled() && a.put_user(person("boss", Role::User)).is_err(), "names are unique");
        assert_eq!(a.login("boss", "wrong").unwrap_err().status, 401);
        let (_, token) = a.login("BOSS", "correct horse").unwrap();
        assert_eq!(a.by_session(&token).unwrap().role, Role::Admin);
        assert!(a.delete_user(&boss.id).is_err());
        assert!(a.put_user(User { role: Role::User, ..boss.clone() }).is_err());
        a.put_user(User { password: hash_password("another password"), ..boss }).unwrap();
        assert!(a.by_session(&token).is_none(), "a new password ends the open sessions");
        for _ in 0..MAX_FAILURES {
            let _ = a.login("boss", "wrong");
        }
        assert_eq!(a.login("boss", "another password").unwrap_err().status, 429);
        assert!(!std::fs::read_to_string(&path).unwrap().contains("another password"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn keys_follow_their_owner_and_their_limits() {
        let (a, path) = open("keys");
        let mut u = a.put_user(User { models: vec!["m1".into()], ..person("sara", Role::User) }).unwrap();
        let key = Key { name: "agent".into(), user: u.id.clone(), rate: 2, daily_tokens: 100, ..Default::default() };
        let (key, secret) = a.create_key(key).unwrap();
        let who = a.by_key(&secret).unwrap();
        assert!(who.allows("m1") && !who.allows("m2") && who.need(Role::Admin).is_err());
        assert!(!std::fs::read_to_string(&path).unwrap().contains(&secret));
        a.admit(&who).unwrap();
        a.admit(&who).unwrap();
        assert_eq!(a.admit(&who).unwrap_err().code, "rate_limit_exceeded");
        a.used(&who, 90, 50, 20);
        assert_eq!(a.usage(&u.id).today, 110);
        assert_eq!(a.admit(&who).unwrap_err().code, "insufficient_quota");
        u.api = false;
        a.put_user(u).unwrap();
        assert!(a.by_key(&secret).is_none(), "the owner lost API access");
        a.delete_keys(|k| k.id == key.id).unwrap();
        let (_, old) = a.create_key(Key { name: "d".into(), expires: Some(1), ..Default::default() }).unwrap();
        assert!(a.by_key(&old).is_none(), "an expired key is refused");
        let again = Access::open(path.clone(), &["fixed".into()]).unwrap();
        assert_eq!(again.by_key("fixed").unwrap().role, Role::Admin);
        std::fs::remove_file(path).unwrap();
    }
}
