// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Log lines: to the console or the log file, and the latest ones in memory for the administration pages.
//! Prompts and answers are never logged.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

use serde::Serialize;

use crate::state::{lock, unix_now};

const KEPT: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Debug,
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, Serialize)]
pub struct Line {
    pub time: u64,
    pub level: Level,
    /// `access` (people and keys), `engine` or `server`.
    pub source: &'static str,
    pub text: String,
}

struct Sink {
    min: Level,
    file: Option<std::fs::File>,
    lines: VecDeque<Line>,
}

static SINK: OnceLock<Mutex<Sink>> = OnceLock::new();

fn sink() -> &'static Mutex<Sink> {
    SINK.get_or_init(|| Mutex::new(Sink { min: Level::Info, file: None, lines: VecDeque::new() }))
}

pub fn init(level: &str, file: Option<std::fs::File>) {
    let mut s = lock(sink());
    s.min = match level {
        "debug" => Level::Debug,
        "warning" => Level::Warning,
        "error" => Level::Error,
        _ => Level::Info,
    };
    s.file = file;
}

fn write(level: Level, source: &'static str, text: String) {
    // One event is one line, whatever a client put in a name.
    let text: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let line = Line { time: unix_now(), level, source, text };
    let mut s = lock(sink());
    if level < s.min {
        return;
    }
    let shown = format!("{} {:?} [{}] {}\n", clock(line.time), level, line.source, line.text);
    match &mut s.file {
        Some(f) => drop(f.write_all(shown.as_bytes())),
        None => drop(std::io::stderr().write_all(shown.as_bytes())),
    }
    if s.lines.len() == KEPT {
        s.lines.pop_front();
    }
    s.lines.push_back(line);
}

/// UTC, `2026-12-31 17:05:09`.
pub fn clock(t: u64) -> String {
    let (days, s) = ((t / 86_400) as i64, t % 86_400);
    // Days to a date, counting years from March so that the leap day comes last.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

pub fn info(text: impl Into<String>) {
    write(Level::Info, "server", text.into());
}
pub fn warning(text: impl Into<String>) {
    write(Level::Warning, "server", text.into());
}
pub fn access(text: impl Into<String>) {
    write(Level::Info, "access", text.into());
}
pub fn refused(text: impl Into<String>) {
    write(Level::Warning, "access", text.into());
}
pub fn engine(model: &str, text: &str) {
    write(Level::Debug, "engine", format!("{model}: {text}"));
}

pub fn lines(source: Option<&str>, last: usize) -> Vec<Line> {
    let s = lock(sink());
    let mut out: Vec<Line> = s.lines.iter().rev().filter(|l| source.is_none_or(|w| w == l.source)).take(last).cloned().collect();
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn dates() {
        assert_eq!(super::clock(0), "1970-01-01 00:00:00");
        assert_eq!(super::clock(1_709_210_096), "2024-02-29 12:34:56");
        assert_eq!(super::clock(1_798_761_599), "2026-12-31 23:59:59");
    }
}
