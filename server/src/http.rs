// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Around every route: who is calling, which web pages may call, request counting, and reading JSON.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{ConnectInfo, FromRequest, FromRequestParts, MatchedPath, Request, State};
use axum::http::request::Parts;
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::Stream;
use serde_json::{Map, Value};

use crate::access::{Identity, Role};
use crate::error::ApiError;
use crate::log;
use crate::state::App;

pub const COOKIE: &str = "desireeia_session";

pub fn cookie(headers: &HeaderMap) -> Option<&str> {
    let all = headers.get(header::COOKIE)?.to_str().ok()?;
    all.split(';').find_map(|c| c.trim().strip_prefix(COOKIE)?.strip_prefix('='))
}

fn key(headers: &HeaderMap) -> Option<&str> {
    let bearer = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok());
    let bearer = bearer.and_then(|v| v.split_once(' ')).filter(|(k, _)| k.eq_ignore_ascii_case("bearer")).map(|(_, v)| v.trim());
    bearer.or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok())).filter(|k| !k.is_empty())
}

fn host_only(host: &str) -> &str {
    match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(v6),
        None => host.rsplit_once(':').map_or(host, |h| h.0),
    }
}

fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|a| a.is_loopback())
}

/// The connection was opened on this computer: by a program on it, a tunnel or a proxy.
pub fn is_local_peer(parts: &Parts) -> bool {
    parts.extensions.get::<ConnectInfo<SocketAddr>>().is_some_and(|c| c.0.ip().to_canonical().is_loopback())
}

/// The request comes from this computer, and not through a proxy on it.
pub fn from_here(parts: &Parts) -> bool {
    is_local_peer(parts) && !["x-forwarded-for", "forwarded", "x-real-ip"].iter().any(|h| parts.headers.contains_key(*h))
        // A page of another site whose name points here still sends its own name.
        && parts.headers.get(header::HOST).and_then(|h| h.to_str().ok()).is_some_and(|h| is_loopback(host_only(h)))
}

pub fn peer(parts: &Parts) -> String {
    parts.extensions.get::<ConnectInfo<SocketAddr>>().map_or_else(|| "?".into(), |c| c.0.ip().to_canonical().to_string())
}

/// Whether the browser page behind the request belongs to this server or to an allowed origin.
pub fn origin_ok(app: &App, headers: &HeaderMap) -> bool {
    let Some(origin) = headers.get(header::ORIGIN).and_then(|o| o.to_str().ok()) else { return true };
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok()).unwrap_or("");
    origin.split_once("://").is_some_and(|(_, h)| h == host) || app.settings().cors_origins.iter().any(|o| o == origin || o == "*")
}

fn identify(app: &App, parts: &Parts) -> Result<Identity, ApiError> {
    let wrong = |message: &str| ApiError::new(401, "authentication_error", "invalid_api_key", message);
    if let Some(k) = key(&parts.headers) {
        if let Some(who) = app.access.by_key(k) {
            return Ok(who);
        }
        if app.access.enabled() {
            return Err(wrong("this API key is not valid, or it was turned off"));
        }
    }
    if let Some(who) = cookie(&parts.headers).and_then(|c| app.access.by_session(c)) {
        // The cookie is sent by the browser on its own: a page of another site must not use it.
        let reads = matches!(parts.method, Method::GET | Method::HEAD);
        if origin_ok(app, &parts.headers) && (reads || parts.headers.contains_key(header::ORIGIN)) {
            return Ok(who);
        }
        return Err(ApiError::forbidden("this web page may not call the server"));
    }
    let here = from_here(parts) && origin_ok(app, &parts.headers);
    if !app.access.enabled() && here {
        return Ok(Identity::local(Role::Admin));
    }
    if app.settings().no_auth {
        return Ok(Identity::local(if here { Role::Admin } else { Role::User }));
    }
    Err(wrong("sign in, or send an API key as 'Authorization: Bearer <key>'"))
}

impl FromRequestParts<Arc<App>> for Identity {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, app: &Arc<App>) -> Result<Self, ApiError> {
        identify(app, parts)
    }
}

/// An identity that must be an administrator.
pub struct Admin(pub Identity);

impl FromRequestParts<Arc<App>> for Admin {
    type Rejection = ApiError;
    async fn from_request_parts(parts: &mut Parts, app: &Arc<App>) -> Result<Self, ApiError> {
        let who = identify(app, parts)?;
        if let Err(e) = who.need(Role::Admin) {
            log::refused(format!("{} asked for {} without being an administrator", who.name, parts.uri.path()));
            return Err(e);
        }
        Ok(Self(who))
    }
}

/// A JSON object, whatever the content type says.
pub struct Body_(pub Map<String, Value>);

impl FromRequest<Arc<App>> for Body_ {
    type Rejection = ApiError;
    async fn from_request(req: Request, app: &Arc<App>) -> Result<Self, ApiError> {
        let max = app.settings().max_request_mb << 20;
        let raw = axum::body::to_bytes(req.into_body(), max)
            .await
            .map_err(|_| ApiError::new(413, "invalid_request_error", "request_too_large", "the request is too large"))?;
        if raw.is_empty() {
            return Ok(Self(Map::new()));
        }
        match serde_json::from_slice(&raw) {
            Ok(Value::Object(map)) => Ok(Self(map)),
            Ok(_) => Err(ApiError::invalid("request body must be a JSON object")),
            Err(e) => Err(ApiError::invalid(format!("request body must be a valid JSON object: {e}"))),
        }
    }
}

pub async fn layer(State(app): State<Arc<App>>, req: Request, next: Next) -> Response {
    let clock = Instant::now();
    let method = req.method().clone();
    let route = req.extensions().get::<MatchedPath>().map_or_else(|| "unmatched".to_string(), |m| m.as_str().to_string());
    let origin = req.headers().get(header::ORIGIN).cloned();
    let allowed = origin.filter(|o| app.settings().cors_origins.iter().any(|a| a == "*" || a.as_bytes() == o.as_bytes()));
    let from = req.extensions().get::<ConnectInfo<SocketAddr>>().map_or_else(|| "?".into(), |c| c.0.ip().to_canonical().to_string());
    let call = app.metrics.network.arrived(from, method.as_str(), &route);
    let req = match &call {
        Some(c) => {
            let (parts, body) = req.into_parts();
            Request::from_parts(parts, c.count(body, false))
        }
        None => req,
    };
    let mut response = if method == Method::OPTIONS && allowed.is_some() {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    let status = response.status().as_u16();
    let h = response.headers_mut();
    if let Some(origin) = allowed {
        h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        h.insert(header::VARY, HeaderValue::from_static("Origin"));
        h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"));
        h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("*, Authorization, Content-Type, X-Api-Key"));
    }
    h.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    if let Ok(id) = HeaderValue::from_str(&format!("req_{}", crate::access::random_hex(12))) {
        h.insert("x-request-id", id);
    }
    app.metrics.request(method.as_str(), &route, status, clock.elapsed().as_secs_f64());
    let Some(call) = call else { return response };
    call.answered(status);
    let (parts, body) = response.into_parts();
    Response::from_parts(parts, call.count(body, true))
}

pub fn sse(stream: impl Stream<Item = SseEvent> + Send + 'static) -> Response {
    use futures_util::StreamExt;
    let mut r = Sse::new(stream.map(Ok::<_, Infallible>)).keep_alive(KeepAlive::default()).into_response();
    r.headers_mut().insert("x-accel-buffering", HeaderValue::from_static("no"));
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts() {
        for ok in ["localhost:8080", "127.0.0.1", "[::1]:80"] {
            assert!(is_loopback(host_only(ok)), "{ok}");
        }
        for bad in ["evil.example:8080", "127.0.0.1.evil.example", "192.168.1.4:80"] {
            assert!(!is_loopback(host_only(bad)), "{bad}");
        }
    }

    #[test]
    fn keys_and_cookies() {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("bearer abc"));
        h.insert(header::COOKIE, HeaderValue::from_static("a=b; desireeia_session=xyz"));
        assert_eq!((key(&h), cookie(&h)), (Some("abc"), Some("xyz")));
    }
}
