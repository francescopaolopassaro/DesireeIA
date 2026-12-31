// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The web pages. They are translated once, when the server starts: a browser receives a page already in its
//! language and downloads no dictionary. In the sources a text is written `{{English text}}`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use axum::extract::{Path as UrlPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;

use crate::access::digest;
use crate::state::App;

/// English first: it is the default, and the key of every translation.
const LANGUAGES: [&str; 4] = ["en", "it", "es", "fr"];
const PAGES: [(&str, &str); 3] = [
    ("index.html", include_str!("../ui/index.html")),
    ("login.html", include_str!("../ui/login.html")),
    ("admin.html", include_str!("../ui/admin.html")),
];
const FILES: [(&str, &str, &[u8]); 5] = [
    ("base.css", "text/css; charset=utf-8", include_bytes!("../ui/base.css")),
    ("logo.png", "image/png", include_bytes!("../ui/logo.png")),
    ("icon-96.png", "image/png", include_bytes!("../ui/icon-96.png")),
    ("icon-192.png", "image/png", include_bytes!("../ui/icon-192.png")),
    ("icon-512.png", "image/png", include_bytes!("../ui/icon-512.png")),
];

type Words = HashMap<String, [String; 3]>;

fn words(raw: &str) -> Words {
    serde_json::from_str(raw).unwrap_or_default()
}

fn translate(page: &str, words: &Words, language: usize) -> String {
    let mut out = String::with_capacity(page.len());
    let mut rest = page;
    while let Some((before, after)) = rest.split_once("{{") {
        let Some((key, next)) = after.split_once("}}") else { break };
        out += before;
        out += match (key, language) {
            ("lang", l) => LANGUAGES[l],
            (_, 0) => key,
            (_, l) => words.get(key).map_or(key, |w| &w[l - 1]),
        };
        rest = next;
    }
    out + rest
}

struct Served {
    body: Bytes,
    tag: HeaderValue,
}

fn served(body: Bytes) -> Served {
    let tag = format!("\"{}\"", &digest(&String::from_utf8_lossy(&body))[..16]);
    Served { body, tag: HeaderValue::from_str(&tag).expect("a digest is plain text") }
}

static READY: LazyLock<HashMap<(&str, usize), Served>> = LazyLock::new(|| {
    let words = words(include_str!("../ui/i18n.json"));
    let pages = PAGES.iter().flat_map(|(name, page)| (0..LANGUAGES.len()).map(|l| ((*name, l), served(translate(page, &words, l).into()))).collect::<Vec<_>>());
    pages.chain(FILES.iter().map(|(name, _, body)| ((*name, 0), served(Bytes::from_static(body))))).collect()
});

fn language(headers: &HeaderMap) -> usize {
    let cookies = headers.get(header::COOKIE).and_then(|c| c.to_str().ok()).unwrap_or("");
    let chosen = cookies.split(';').find_map(|c| c.trim().strip_prefix("desireeia_lang="));
    LANGUAGES.iter().position(|l| Some(*l) == chosen).unwrap_or(0)
}

fn send(headers: &HeaderMap, kind: &'static str, page: bool, s: &Served) -> Response {
    let same = headers.get(header::IF_NONE_MATCH).is_some_and(|t| t == s.tag);
    let mut r = if same { StatusCode::NOT_MODIFIED.into_response() } else { s.body.clone().into_response() };
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
    h.insert(header::ETAG, s.tag.clone());
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    if page {
        h.insert(header::VARY, HeaderValue::from_static("Cookie"));
        h.insert("x-frame-options", HeaderValue::from_static("DENY"));
        h.insert(header::REFERRER_POLICY, HeaderValue::from_static("same-origin"));
        // Nothing comes from, or goes to, another site: a text written by a model cannot make the browser call out.
        let policy = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; \
                      media-src 'self' data: blob:; connect-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";
        h.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(policy));
    }
    r
}

fn find(headers: &HeaderMap, dir: Option<&Path>, name: &str) -> Option<Response> {
    let page = PAGES.iter().find(|p| p.0 == name).map(|p| p.0);
    let file = FILES.iter().find(|f| f.0 == name);
    let kind = file.map_or("text/html; charset=utf-8", |f| f.1);
    let known = page.or(file.map(|f| f.0))?;
    let l = if page.is_some() { language(headers) } else { 0 };
    // Pages under development, or changed by whoever runs the server.
    if let Some(raw) = dir.and_then(|d| std::fs::read(d.join(known)).ok()) {
        let body = if page.is_some() {
            let own = dir.and_then(|d| std::fs::read_to_string(d.join("i18n.json")).ok());
            translate(&String::from_utf8_lossy(&raw), &words(own.as_deref().unwrap_or(include_str!("../ui/i18n.json"))), l).into()
        } else {
            raw.into()
        };
        return Some(send(headers, kind, page.is_some(), &served(body)));
    }
    Some(send(headers, kind, page.is_some(), READY.get(&(known, l))?))
}

pub async fn home(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    find(&headers, app.settings().ui_dir.as_deref(), "index.html").unwrap_or_else(|| StatusCode::NOT_FOUND.into_response())
}

pub async fn file(State(app): State<Arc<App>>, headers: HeaderMap, UrlPath(name): UrlPath<String>) -> Response {
    find(&headers, app.settings().ui_dir.as_deref(), &name)
        .unwrap_or_else(|| crate::error::ApiError::not_found("no such route").into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_text_has_its_translations() {
        let words: Words = serde_json::from_str(include_str!("../ui/i18n.json")).expect("i18n.json: English -> [it, es, fr]");
        let mut used = std::collections::BTreeSet::new();
        for (name, page) in PAGES {
            for part in page.split("{{").skip(1) {
                let key = part.split_once("}}").unwrap_or_else(|| panic!("{name}: a text is not closed")).0;
                used.insert(key);
                assert!(key == "lang" || words.contains_key(key), "{name}: no translation for {key:?}");
            }
        }
        for (key, list) in &words {
            assert!(used.contains(key.as_str()), "not used: {key:?}");
            for t in list.iter().chain([key]) {
                // Texts land inside HTML attributes and script strings.
                assert!(!t.is_empty() && !t.contains(['"', '\'', '`', '<', '\\', '\n', '{']), "{t:?}");
                for n in ["%1", "%2", "%3"] {
                    assert_eq!(t.contains(n), key.contains(n), "{key:?}: {t:?}");
                }
            }
        }
    }

    #[test]
    fn languages() {
        let w = words(r#"{"Send":["Invia","Enviar","Envoyer"]}"#);
        assert_eq!(translate("<b lang={{lang}}>{{Send}} {{x}}", &w, 1), "<b lang=it>Invia x");
        let mut h = HeaderMap::new();
        assert_eq!(language(&h), 0);
        h.insert(header::COOKIE, HeaderValue::from_static("a=1; desireeia_lang=fr"));
        assert_eq!(language(&h), 3);
    }
}
