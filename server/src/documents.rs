// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The text inside PDF, Word, PowerPoint, Excel and OpenDocument files.

use std::io::{Cursor, Read};
use std::sync::LazyLock;

use base64::Engine;
use regex::Regex;
use serde_json::Value;
use zip::ZipArchive;

use crate::error::{ApiError, ApiResult};

const MAX_FILE: usize = 32 << 20;
/// A small archive can unpack to anything: reading stops here.
const MAX_PART: u64 = 32 << 20;
const MAX_TEXT: usize = 2 << 20;

fn plain(xml: &str) -> String {
    static BREAK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"</(w:p|a:p|text:p|text:h|row|table:table-row)>|<(w:br|text:line-break)\b[^>]*>").unwrap());
    static CELL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"</(w:tc|a:tc|c|table:table-cell)>|<(w:tab|text:tab)\b[^>]*/>").unwrap());
    static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new("<[^>]*>").unwrap());
    // Line breaks in the file itself mean nothing.
    let s = xml.replace(['\n', '\r'], "");
    let s = CELL.replace_all(&s, "\t");
    let s = BREAK.replace_all(&s, "\n");
    let mut s = TAG.replace_all(&s, "").replace("\t\n", "\n");
    for (a, b) in [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")] {
        s = s.replace(a, b);
    }
    s
}

fn office(raw: &[u8]) -> Result<String, String> {
    let mut zip = ZipArchive::new(Cursor::new(raw)).map_err(|e| e.to_string())?;
    let mut names: Vec<String> = zip.file_names().map(String::from).collect();
    // slide2 before slide10.
    names.sort_by_key(|n| (n.len(), n.clone()));
    let mut left = MAX_PART;
    let mut part = |name: &str| -> Option<String> {
        let mut out = Vec::new();
        zip.by_name(name).ok()?.take(left).read_to_end(&mut out).ok()?;
        left -= out.len() as u64;
        Some(String::from_utf8_lossy(&out).into_owned())
    };
    if let Some(x) = part("word/document.xml").or_else(|| part("content.xml")) {
        return Ok(plain(&x));
    }
    let shared: Vec<String> = part("xl/sharedStrings.xml").map_or_else(Vec::new, |x| x.split("</si>").map(|s| plain(s).trim().to_string()).collect());
    static CELL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"(?s)<c\b([^>]*)>(.*?)</c>"#).unwrap());
    static VALUE: LazyLock<Regex> = LazyLock::new(|| Regex::new("<v>([^<]*)</v>").unwrap());
    let mut out = String::new();
    for name in names.iter().filter(|n| n.ends_with(".xml") && (n.starts_with("ppt/slides/slide") || n.starts_with("xl/worksheets/sheet"))) {
        let Some(x) = part(name) else { continue };
        let x = CELL.replace_all(&x, |c: &regex::Captures| {
            // A cell of type `s` holds the number of a shared text.
            let value = VALUE.captures(&c[2]).map(|v| v[1].to_string());
            let text = value.as_deref().filter(|_| c[1].contains(r#"t="s""#)).and_then(|v| shared.get(v.parse::<usize>().ok()?)).cloned();
            format!("{}</c>", text.map_or_else(|| c[2].to_string(), |t| t.replace('&', "&amp;").replace('<', "&lt;")))
        });
        out += &format!("[{}]\n{}\n", name.rsplit('/').next().unwrap_or("").trim_end_matches(".xml"), plain(&x).trim());
    }
    if out.is_empty() {
        return Err("no text inside".into());
    }
    Ok(out)
}

/// The text of a document, whatever its name says. Slow: call it on a blocking thread.
fn read(raw: &[u8]) -> Result<String, String> {
    let text = if raw.starts_with(b"%PDF") {
        pdf_extract::extract_text_from_mem(raw).map_err(|e| e.to_string())?
    } else if raw.starts_with(b"PK\x03\x04") {
        office(raw)?
    } else if raw.contains(&0) {
        return Err("not a document or a text".into());
    } else {
        String::from_utf8_lossy(raw).into_owned()
    };
    // Layouts leave long runs of empty lines.
    static GAPS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]*\n([ \t]*\n)+").unwrap());
    let text = GAPS.replace_all(text.trim(), "\n\n").into_owned();
    if text.is_empty() {
        return Err("no text inside: it may be a scanned page".into());
    }
    if text.len() > MAX_TEXT {
        return Err("too much text".into());
    }
    Ok(text)
}

pub async fn text(raw: Vec<u8>) -> ApiResult<String> {
    if raw.len() > MAX_FILE {
        return Err(ApiError::new(413, "invalid_request_error", "file_too_large", "the document is larger than 32 MB"));
    }
    let fail = |e: String| ApiError::invalid(format!("this document cannot be read: {e}")).with("file");
    // A damaged PDF can make its reader panic; that ends this thread only.
    tokio::task::spawn_blocking(move || read(&raw)).await.map_err(|_| fail("the file is damaged".into()))?.map_err(fail)
}

/// Replaces the `file` parts of an OpenAI request with their text.
pub async fn inline(messages: &mut [Value]) -> ApiResult<()> {
    let parts: Vec<&mut Value> = messages.iter_mut().filter_map(|m| m.get_mut("content")?.as_array_mut()).flatten().collect();
    for part in parts {
        let file = match part["type"].as_str() {
            Some("file") => part["file"].clone(),
            Some("input_file") => part.clone(),
            _ => continue,
        };
        let data = file["file_data"].as_str().ok_or_else(|| ApiError::unsupported("send the document inside the request as 'file_data'").with("file"))?;
        let data = data.split_once(";base64,").map_or(data, |d| d.1);
        let raw = base64::engine::general_purpose::STANDARD.decode(data.trim()).map_err(|_| ApiError::param("file_data", "'file_data' is not valid base64"))?;
        let name = file["filename"].as_str().unwrap_or("document");
        *part = serde_json::json!({ "type": "text", "text": format!("[File \"{name}\"]\n{}\n\n", text(raw).await?) });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn archive(files: &[(&str, &str)]) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (n, t) in files {
            z.start_file(*n, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(t.as_bytes()).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn office_files() {
        let w = archive(&[("word/document.xml", "<w:p><w:r><w:t>Pump &amp; valve</w:t></w:r></w:p>\n<w:p><w:t>Two</w:t></w:p>")]);
        assert_eq!(read(&w).unwrap(), "Pump & valve\nTwo");
        let x = archive(&[
            ("xl/sharedStrings.xml", "<sst><si><t>Hour</t></si><si><t>Heat</t></si></sst>"),
            ("xl/worksheets/sheet1.xml", r#"<row><c r="A1" t="s"><v>0</v></c><c t="s"><v>1</v></c></row><row><c><v>8</v></c><c><v>41.5</v></c></row>"#),
        ]);
        assert_eq!(read(&x).unwrap(), "[sheet1]\nHour\tHeat\n8\t41.5");
        assert!(read(&archive(&[("a.txt", "x")])).is_err());
    }

    #[test]
    fn others() {
        assert_eq!(read("perché\n\n\n\nsì".as_bytes()).unwrap(), "perché\n\nsì");
        assert!(read(b"\0\x01").is_err() && read(b"%PDF-1.4 broken").is_err());
    }
}
