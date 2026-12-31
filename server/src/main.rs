// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! DesireeIA server.

mod access;
mod config;
mod error;
mod gen;
mod http;
mod log;
mod openai;
mod pool;
mod state;
mod store;
mod tools;

use std::net::SocketAddr;
use std::sync::Arc;

use axum::routing::{get, post};
use axum::{middleware, Router};
use clap::Parser;

use state::App;

#[derive(Parser)]
#[command(name = "desireeia-server", version, about = "DesireeIA server")]
struct Cli {
    #[command(flatten)]
    serve: config::ServeArgs,
}

fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(openai::chat))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/embeddings", post(openai::embeddings))
        .route("/v1/models", get(openai::models))
        .route("/v1/models/{id}", get(openai::model))
        .route("/v1/responses", post(openai::responses))
        .route("/v1/responses/{id}", get(openai::get_response).delete(openai::delete_response))
        .route("/v1/responses/{id}/input_items", get(openai::response_items))
        .layer(middleware::from_fn_with_state(app.clone(), http::layer))
        .with_state(app)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let settings = Cli::parse().serve.resolve()?;
    log::init(&settings.log_level, None);
    let address = format!("{}:{}", settings.host, settings.port);
    let app = App::new(settings)?;
    let listener = tokio::net::TcpListener::bind(&address).await?;
    log::info(format!("listening on http://{}", listener.local_addr()?));
    axum::serve(listener, router(app).into_make_service_with_connect_info::<SocketAddr>()).await?;
    Ok(())
}
