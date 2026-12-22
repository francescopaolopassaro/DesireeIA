// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Text-side helpers: stop sequences, streaming UTF-8, prompt-based tool calls, JSON extraction.

use serde::Serialize;
use serde_json::Value;

/// Limits of a generation.
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub stop_sequences: Vec<String>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self { max_tokens: 512, stop_sequences: Vec::new() }
    }
}

/// Detects stop sequences split across token fragments.
#[derive(Clone, Debug, Default)]
pub struct StopSequenceScanner {
    stops: Vec<String>,
    tail: String,
}

impl StopSequenceScanner {
    pub fn new<S: AsRef<str>>(stops: &[S]) -> Self {
        let stops = stops.iter().map(|s| s.as_ref().to_string()).filter(|s| !s.is_empty()).collect();
        Self { stops, tail: String::new() }
    }

    /// Returns the text that is safe to emit and whether a stop sequence was reached.
    pub fn feed(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.tail.push_str(piece);
        // The earliest match wins, whatever the order of the list.
        if let Some(at) = self.stops.iter().filter_map(|s| self.tail.find(s.as_str())).min() {
            let before = self.tail[..at].to_string();
            self.tail.clear();
            return (before, true);
        }
        let keep = self.stops.iter().map(String::len).max().unwrap_or(1) - 1;
        let mut cut = self.tail.len().saturating_sub(keep);
        while !self.tail.is_char_boundary(cut) {
            cut -= 1;
        }
        let rest = self.tail.split_off(cut);
        (std::mem::replace(&mut self.tail, rest), false)
    }

    /// The text still held back, when generation ends without a stop.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.tail)
    }
}

/// Incremental UTF-8 decoder: a token may hold only part of a character.
#[derive(Clone, Debug, Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut used = 0;
        while used < self.pending.len() {
            match std::str::from_utf8(&self.pending[used..]) {
                Ok(s) => {
                    out.push_str(s);
                    used = self.pending.len();
                }
                Err(e) => {
                    let good = used + e.valid_up_to();
                    out.push_str(&String::from_utf8_lossy(&self.pending[used..good]));
                    used = good;
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            used += n;
                        }
                        None => break, // incomplete character: wait for the next token
                    }
                }
            }
        }
        self.pending.drain(..used);
        out
    }

    pub fn finish(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";

/// A tool offered to the model.
#[derive(Clone, Debug)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters_json_schema: String,
}

/// A call the model asked for.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments_json: String,
}

/// System prompt describing `tools` to a model without native tool support.
pub fn build_tool_system_prompt(tools: &[ToolDefinition]) -> String {
    let mut out = format!(
        "You can call tools to help answer the user. To call a tool, respond with ONLY this block and nothing else \
         (no other text before or after):\n{OPEN_TAG}\n{{\"name\": \"<tool name>\", \"arguments\": {{ ... }}}}\n\
         {CLOSE_TAG}\nIf no tool call is needed, answer normally in plain text instead. Available tools:\n"
    );
    for t in tools {
        out.push_str(&format!(
            "- {}: {}\n  parameters (JSON schema): {}\n",
            t.name, t.description, t.parameters_json_schema
        ));
    }
    out
}

/// Parses a `<tool_call>` block out of a reply.
pub fn parse_tool_call(reply: &str) -> Option<ToolCall> {
    let rest = &reply[reply.find(OPEN_TAG)? + OPEN_TAG.len()..];
    let body = rest.find(CLOSE_TAG).map_or(rest, |end| &rest[..end]).trim();
    let value: Value = serde_json::from_str(body).ok()?;
    let name = value.get("name")?.as_str().filter(|n| !n.is_empty())?;
    let arguments = value.get("arguments").map_or_else(|| "{}".to_string(), Value::to_string);
    Some(ToolCall { name: name.to_string(), arguments_json: arguments })
}

/// The message that returns a tool result to the model, as `(role, content)`.
pub fn tool_result_message(tool_name: &str, result_json: &str) -> (String, String) {
    ("user".to_string(), format!("[tool_result name=\"{tool_name}\"] {result_json}"))
}

/// Instruction asking for a bare JSON reply.
pub fn json_instruction(json_schema: Option<&str>) -> String {
    let mut out = "Respond with ONLY valid JSON and no other text: no markdown code fences, \
                   no explanation before or after."
        .to_string();
    if let Some(schema) = json_schema.filter(|s| !s.is_empty()) {
        out.push_str(" The JSON must conform to this schema:\n");
        out.push_str(schema);
    }
    out
}

/// The first complete JSON object or array inside free text.
pub fn extract_json(text: &str) -> Option<&str> {
    text.char_indices().filter(|&(_, c)| c == '{' || c == '[').find_map(|(at, _)| {
        let mut values = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        values.next()?.ok()?;
        Some(&text[at..at + values.byte_offset()])
    })
}
