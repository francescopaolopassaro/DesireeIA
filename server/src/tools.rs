// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Tool calls: the instruction for models without a tool template, and reading calls back from the text.
//! Local models often miss the exact format, so the other shapes they were seen to write are accepted too.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Map, Value};

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";
/// Text that starts a call in one of the known shapes.
pub const MARKS: [&str; 4] = [OPEN, "<function_call>", "<function=", "<function "];

static BLOCK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)<tool_call>.*?(?:</tool_call>|\z)|<function_call>.*?(?:</function_call>|\z)|<function\b[^>]*>.*?(?:</function\s*>|\z)"#)
        .unwrap()
});
static NAMED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?is)<function(?:\s*=\s*|\s+name\s*=\s*["']?)([\w.\-]+)["']?\s*>(.*?)(?:</function\s*>|\z)"#).unwrap()
});
static INLINE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?is)^<function>\s*([\w.\-]+)\s*(\{.*)").unwrap());
static NAME_FIRST: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?is)^<tool_call>\s*([\w.\-]+)(.*)").unwrap());
static PAIR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>").unwrap()
});
static PARAMETER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?is)<parameter\s*=\s*([\w.\-]+)\s*>\n?(.*?)\n?</parameter\s*>").unwrap());

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Value,
}

/// The function part of a tool, in the nested or the flat form.
pub fn function(tool: &Value) -> &Value {
    tool.get("function").filter(|f| f.is_object()).unwrap_or(tool)
}

pub fn names(tools: &[Value]) -> Vec<String> {
    tools.iter().filter_map(|t| function(t)["name"].as_str()).filter(|n| !n.is_empty()).map(String::from).collect()
}

pub fn instruction(tools: &[Value]) -> String {
    let mut out = format!(
        "You have access to tools. To call one, respond with ONLY the following and nothing else in the message \
         (no explanation, no markdown fences):\n{OPEN}\n{{\"name\": \"<tool name>\", \"arguments\": {{<arguments as a JSON \
         object>}}}}\n{CLOSE}\nTo call several, write one such block after the other. Only call a tool when the user's \
         request actually needs it. If no tool is needed, answer normally in plain text instead.\n\nAvailable tools:"
    );
    for tool in tools {
        let f = function(tool);
        out += &format!("\n- {}: {}", f["name"].as_str().unwrap_or(""), f["description"].as_str().unwrap_or(""));
        if f["parameters"].is_object() {
            out += &format!("\n  arguments schema: {}", f["parameters"]);
        }
    }
    out
}

/// A call as the model would have written it, to replay it as history.
pub fn render(name: &str, arguments: &Value) -> String {
    format!("{OPEN}\n{}\n{CLOSE}", json!({ "name": name, "arguments": as_object(arguments) }))
}

/// Arguments as an object, also when they come as JSON text.
pub fn as_object(arguments: &Value) -> Value {
    match arguments {
        Value::String(s) => serde_json::from_str::<Value>(s).ok().filter(Value::is_object).unwrap_or_else(|| json!({})),
        Value::Object(_) => arguments.clone(),
        _ => json!({}),
    }
}

/// The first JSON object of a text, closing what a small model left open.
fn object(text: &str) -> Option<Map<String, Value>> {
    let raw = &text[text.find('{')?..];
    let (mut open, mut quoted, mut escaped, mut end) = (Vec::new(), false, false, 0);
    for (i, c) in raw.char_indices() {
        if quoted {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => quoted = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => quoted = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' => {
                if open.pop() != Some(c) {
                    return None;
                }
                end = i + 1;
                if open.is_empty() {
                    return serde_json::from_str(&raw[..end]).ok();
                }
            }
            '<' if end > 0 => break,
            _ => {}
        }
    }
    let close: String = open.iter().rev().collect();
    (end > 0 && !quoted).then(|| serde_json::from_str(&format!("{}{close}", &raw[..end])).ok())?
}

fn named(o: &Map<String, Value>) -> Option<Call> {
    let name = o.get("name")?.as_str().filter(|n| !n.is_empty())?;
    let arguments = o.get("arguments").or(o.get("parameters")).cloned().unwrap_or_else(|| json!({}));
    let arguments = if arguments.is_string() { as_object(&arguments) } else { arguments };
    arguments.is_object().then(|| Call { name: name.into(), arguments })
}

fn pairs(re: &Regex, body: &str) -> Option<Value> {
    let map: Map<String, Value> = re
        .captures_iter(body)
        .map(|c| (c[1].to_string(), serde_json::from_str(&c[2]).unwrap_or_else(|_| json!(&c[2]))))
        .collect();
    (!map.is_empty()).then_some(Value::Object(map))
}

fn read_block(block: &str) -> Option<Call> {
    if let Some(c) = NAMED.captures(block) {
        let (name, body) = (c[1].to_string(), &c[2]);
        if let Some(arguments) = pairs(&PARAMETER, body) {
            return Some(Call { name, arguments });
        }
        let Some(o) = object(body) else {
            return body.trim().is_empty().then(|| Call { name, arguments: json!({}) });
        };
        let arguments = o.get("arguments").filter(|a| a.is_object()).cloned().unwrap_or(Value::Object(o));
        return Some(Call { name, arguments });
    }
    if let Some(call) = object(block).as_ref().and_then(named) {
        return Some(call);
    }
    if let Some(c) = INLINE.captures(block) {
        return Some(Call { name: c[1].into(), arguments: Value::Object(object(&c[2])?) });
    }
    let c = NAME_FIRST.captures(block)?;
    Some(Call { name: c[1].into(), arguments: pairs(&PAIR, &c[2])? })
}

/// Every call in the text, and the text without them.
pub fn extract(text: &str) -> (String, Vec<Call>) {
    let mut calls = Vec::new();
    let rest = BLOCK.replace_all(text, |c: &regex::Captures| match read_block(&c[0]) {
        Some(call) => {
            calls.push(call);
            String::new()
        }
        None => c[0].to_string(),
    });
    (rest.trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_known_shape() {
        let want = Call { name: "get_weather".into(), arguments: json!({ "city": "Rome" }) };
        for text in [
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#,
            r#"<function_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</function_call>"#,
            r#"<function=get_weather>{"city": "Rome"}</function>"#,
            r#"<function name="get_weather">{"arguments": {"city": "Rome"}}</function>"#,
            r#"<function>get_weather{"city": "Rome"}</function>"#,
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}"#,
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}</arg_value></tool_call>"#,
            r#"<tool_call>{"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}</tool_call>"#,
        ] {
            assert_eq!(extract(text).1, [want.clone()], "{text}");
        }
    }

    #[test]
    fn several_calls_and_the_text_around() {
        let (text, calls) = extract("Let me see.\n<tool_call>{\"name\":\"a\"}</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":{\"x\":\"}\"}}</tool_call>");
        assert_eq!(text, "Let me see.");
        assert_eq!(calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(calls[1].arguments, json!({ "x": "}" }));
    }

    #[test]
    fn plain_text_is_left_alone() {
        for text in ["2 < 3", "use <function> tags", "<tool_call>nothing here</tool_call>"] {
            assert_eq!(extract(text), (text.to_string(), vec![]));
        }
    }
}
