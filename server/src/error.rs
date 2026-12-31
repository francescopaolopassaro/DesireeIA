// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! The error every route answers with, in the OpenAI envelope (the Anthropic routes re-wrap it).

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

pub type ApiResult<T> = Result<T, ApiError>;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: &'static str,
    pub message: String,
    pub param: Option<String>,
}

impl ApiError {
    pub fn new(status: u16, kind: &'static str, code: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, code, message: message.into(), param: None }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", "invalid_request_error", message)
    }
    pub fn param(param: &str, message: impl Into<String>) -> Self {
        Self::invalid(message).with(param)
    }
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(400, "not_supported_error", "not_supported_error", message)
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, "not_found_error", "not_found_error", message)
    }
    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::new(403, "permission_error", "permission_error", message)
    }
    pub fn unavailable(code: &'static str, message: impl Into<String>) -> Self {
        Self::new(503, "unavailable_error", code, message)
    }
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(500, "server_error", "server_error", message)
    }
    pub fn with(mut self, param: &str) -> Self {
        self.param = Some(param.to_string());
        self
    }
    pub fn body(&self) -> Value {
        let mut error = json!({ "message": self.message, "type": self.kind, "code": self.code });
        if let Some(p) = &self.param {
            error["param"] = json!(p);
        }
        json!({ "error": error })
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut response = (status, Json(self.body())).into_response();
        if self.status == 503 {
            response.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("1"));
        }
        response
    }
}

/// What the engine refuses because of the request is a 400, the rest is a 500.
impl From<desireeia::Error> for ApiError {
    fn from(e: desireeia::Error) -> Self {
        use desireeia::ErrorCode::*;
        match e.code() {
            Some(NotSupported) => Self::unsupported(e.to_string()),
            Some(InvalidArg | Parse) => Self::invalid(e.to_string()),
            Some(NoMem) => Self::unavailable("out_of_memory", e.to_string()),
            _ if matches!(e, desireeia::Error::InvalidArgument(_)) => Self::invalid(e.to_string()),
            _ => Self::internal(e.to_string()),
        }
    }
}

impl From<std::io::Error> for ApiError {
    fn from(e: std::io::Error) -> Self {
        Self::internal(e.to_string())
    }
}
