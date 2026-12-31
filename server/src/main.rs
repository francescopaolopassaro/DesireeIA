// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! DesireeIA server.

mod access;
mod admin;
mod agent;
mod bench;
mod config;
mod devices;
mod documents;
mod error;
mod gen;
mod gguf;
mod http;
mod log;
mod misc;
mod network;
mod openai;
mod pages;
mod pool;
mod pull;
mod service;
mod shell;
mod state;
mod store;
mod terminal;
mod tools;
mod tuning;
mod update;
mod web;

use std::net::{SocketAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::DefaultBodyLimit;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{middleware, Router};
use axum_server::tls_rustls::RustlsConfig;
use clap::{Parser, Subcommand};

use state::App;

#[derive(Parser)]
#[command(name = "desireeia-server", version, about = "DesireeIA server: OpenAI-compatible API, chat and administration")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    serve: config::ServeArgs,
}

#[derive(Subcommand)]
enum Command {
    /// Start the server (the same as no command)
    Serve(Box<config::ServeArgs>),
    /// Talk to a model in the terminal, downloading it first when needed
    Run {
        model: String,
        /// One question; without it the conversation goes on until /bye
        question: Vec<String>,
    },
    /// Download a model: a short name, owner/repository:quantization, or an https address
    Pull { model: String },
    /// Models on this machine
    List,
    /// Models with a short name
    Catalog,
    /// Delete a model
    Rm { model: String },
    /// Ask a running server how it is
    Status {
        #[arg(default_value = "http://127.0.0.1:8080")]
        url: String,
    },
    /// Start the server with this machine; what follows is passed to it (for example --host 0.0.0.0)
    Install {
        /// Linux: let the service use sudo, so that the shell of dev-tuning-engine can install programs
        #[arg(long)]
        root_shell: bool,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        options: Vec<String>,
    },
    /// Remove the automatic start; models, users and chats stay
    Uninstall,
    /// Install the last version of the server, the engine and StabiaIA
    Update,
    /// Give the user admin the password admin back, with the server stopped
    ResetAdmin,
    /// Prints the version of the engine: a new one is tried this way before it is used
    #[command(hide = true)]
    EngineCheck,
    /// One measurement of the engine, read from standard input (used by dev-tuning-engine)
    #[command(hide = true)]
    EngineBench,
}

/// Whether no server is listening where these settings say.
fn stopped(s: &config::Settings) -> bool {
    std::net::TcpListener::bind((s.host.as_str(), s.port)).is_ok()
}

fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(openai::chat))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/embeddings", post(openai::embeddings))
        .route("/v1/models", get(openai::models))
        .route("/v1/models/{id}", get(openai::model))
        .route("/v1/responses", post(openai::responses))
        .route("/v1/responses/input_tokens", post(openai::count_input))
        .route("/v1/responses/{id}", get(openai::get_response).delete(openai::delete_response))
        .route("/v1/responses/{id}/input_items", get(openai::response_items))
        .merge(misc::routes())
        .merge(admin::routes())
        .merge(tuning::routes())
        .merge(agent::routes())
        .route("/", get(pages::home))
        .route("/{file}", get(pages::file))
        .fallback(|| async { error::ApiError::not_found("no such route").into_response() })
        // Only for forms: JSON and model files have their own limits.
        .layer(DefaultBodyLimit::max(100 << 20))
        .layer(middleware::from_fn_with_state(app.clone(), http::layer))
        .with_state(app)
}

/// The certificate given on the command line, or one made here once and kept.
async fn certificate(s: &config::Settings) -> Result<Option<RustlsConfig>, Box<dyn std::error::Error>> {
    let (cert, key) = match (&s.tls_cert, &s.tls_key) {
        (Some(c), Some(k)) => (c.clone(), k.clone()),
        _ if s.tls_self_signed => {
            let dir = s.data_dir();
            let (cert, key): (PathBuf, PathBuf) = (dir.join("server.pem"), dir.join("server.key"));
            if !cert.is_file() || !key.is_file() {
                let mut names = vec!["localhost".to_string(), "127.0.0.1".into(), "::1".into()];
                names.extend(sysinfo::System::host_name());
                if !matches!(s.host.as_str(), "0.0.0.0" | "::" | "127.0.0.1" | "localhost") {
                    names.push(s.host.clone());
                }
                let made = rcgen::generate_simple_self_signed(names)?;
                std::fs::create_dir_all(&dir)?;
                access::write_private(&key, made.key_pair.serialize_pem().as_bytes())?;
                std::fs::write(&cert, made.cert.pem())?;
            }
            (cert, key)
        }
        _ => return Ok(None),
    };
    // This provider needs no C compiler on any platform.
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    Ok(Some(RustlsConfig::from_pem_file(cert, key).await?))
}

async fn stop_signal() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signals are available");
        tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
    }
    #[cfg(windows)]
    if service::is_watched() {
        let (end, ended) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            service::wait_for_the_end();
            let _ = end.send(());
        });
        tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = ended => {} }
        return;
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

async fn serve(args: config::ServeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let settings = args.resolve()?;
    let file = match &settings.log_file {
        Some(p) => Some(std::fs::OpenOptions::new().create(true).append(true).open(p)?),
        None => None,
    };
    log::init(&settings.log_level, file);
    let tls = certificate(&settings).await?;
    let address = (settings.host.as_str(), settings.port).to_socket_addrs()?.next().ok_or("the address to listen on is not valid")?;
    // Taken first: a second server must stop before touching the data folder.
    let listener = std::net::TcpListener::bind(address).map_err(|e| format!("cannot listen on {address}: {e}"))?;
    listener.set_nonblocking(true)?;
    let app = App::new(settings.clone())?;
    let url = format!("{}://{}", if tls.is_some() { "https" } else { "http" }, listener.local_addr()?);
    log::info(format!("DesireeIA server {} listening on {url}", state::VERSION));
    if !settings.no_auth {
        app.access.create_default_admin().map_err(|e| e.message)?;
        if app.access.is_new() {
            log::warning("the user admin still has the password admin: anybody who reaches this server can use it, change it as soon as possible");
        }
    }

    let handle = axum_server::Handle::new();
    let (app2, handle2) = (app.clone(), handle.clone());
    tokio::spawn(async move {
        stop_signal().await;
        app2.tuning.stop();
        app2.agents.close(&app2);
        handle2.graceful_shutdown(Some(Duration::from_secs(5)));
    });
    let (app2, handle2) = (app.clone(), handle.clone());
    tokio::spawn(async move {
        let mut every = tokio::time::interval(Duration::from_secs(5));
        loop {
            every.tick().await;
            app2.tuning.tick();
            app2.agents.tick(&app2);
            update::Updates::tick(&app2);
            if app2.updates.restart_due(&app2) {
                log::info("restarting");
                app2.restarting.store(true, std::sync::atomic::Ordering::SeqCst);
                app2.agents.close(&app2);
                handle2.graceful_shutdown(Some(Duration::from_secs(5)));
                return;
            }
            let app3 = app2.clone();
            let _ = tokio::task::spawn_blocking(move || {
                app3.pool.unload_idle();
                if let Err(e) = app3.access.flush() {
                    log::warning(format!("cannot save users and keys: {}", e.message));
                }
            })
            .await;
        }
    });
    let app2 = app.clone();
    tokio::spawn(async move { app2.updates.read_agent(&app2).await });
    if settings.models_autoload && settings.model.is_some() {
        let app2 = app.clone();
        tokio::spawn(async move {
            if let Some(g) = app2.pool.groups().first() {
                if let Err(e) = app2.pool.load_all(g).await {
                    log::warning(format!("{} did not load: {}", g.id, e.message));
                }
            }
        });
    }

    // The agent reaches the server from this computer, where a certificate would only be in the way.
    let inside = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    *state::lock(&app.agents.address) = format!("http://{}", inside.local_addr()?);
    let own = Router::new().route("/v1/chat/completions", post(openai::chat)).route("/v1/models", get(openai::models));
    let own = own.layer(middleware::from_fn_with_state(app.clone(), http::layer)).with_state(app.clone());
    tokio::spawn(async move { axum::serve(inside, own.into_make_service_with_connect_info::<SocketAddr>()).await });

    let service = router(app.clone()).into_make_service_with_connect_info::<SocketAddr>();
    match tls {
        Some(tls) => axum_server::from_tcp_rustls(listener, tls).handle(handle).serve(service).await?,
        None => axum_server::from_tcp(listener).handle(handle).serve(service).await?,
    }
    let _ = app.access.flush();
    app.pool.close();
    if app.restarting.load(std::sync::atomic::Ordering::SeqCst) {
        update::again(settings.service);
    }
    Ok(())
}

async fn command(command: Command, args: config::ServeArgs) -> Result<(), Box<dyn std::error::Error>> {
    if let Command::Serve(args) = command {
        return serve(*args).await;
    }
    let s = args.resolve()?;
    let (dir, max) = (s.models_dir(), s.max_upload_mb << 20);
    let done = match command {
        Command::Pull { model } => terminal::pull(&dir, max, &model).await.map(drop),
        Command::Rm { model } => terminal::remove(&dir, &model),
        Command::Status { url } => terminal::status(url.trim_end_matches('/')).await,
        Command::Run { model, question } => {
            log::init("error", None);
            let app = App::new(s)?;
            let question = Some(question.join(" ")).filter(|q| !q.is_empty());
            let done = terminal::talk(&app, &model, question).await;
            app.pool.close();
            done
        }
        Command::List => {
            terminal::list(&dir);
            Ok(())
        }
        Command::Catalog => {
            terminal::catalog();
            Ok(())
        }
        Command::Install { root_shell, options } => {
            // Checked here, where the mistake can still be read.
            Cli::try_parse_from(std::iter::once("desireeia-server".to_string()).chain(options.clone()))?;
            return service::install(&options, root_shell).map_err(Into::into);
        }
        Command::Uninstall => return service::uninstall().map_err(Into::into),
        Command::ResetAdmin => {
            if !stopped(&s) {
                return Err("the server is running: stop it first, or it would write its own users over the change".into());
            }
            access::Access::open(s.data_dir().join("access.json"), &[])?.reset_admin().map(|()| println!("The user admin has the password admin: change it as soon as possible."))
        }
        Command::Update => {
            log::init("info", None);
            let app = App::new(s)?;
            app.updates.work(&app, true).await;
            terminal::updates(&app.updates.status());
            Ok(())
        }
        Command::Serve(_) | Command::EngineBench | Command::EngineCheck => Ok(()),
    };
    done.map_err(|e| e.message.into())
}

fn main() {
    let cli = Cli::parse();
    if matches!(cli.command, Some(Command::EngineBench)) {
        std::process::exit(bench::child());
    }
    if matches!(cli.command, Some(Command::EngineCheck)) {
        match desireeia::version() {
            Ok(v) => println!("{v}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        return;
    }
    #[cfg(windows)]
    if cli.command.is_none() && cli.serve.service && !service::is_watched() {
        service::watch();
    }
    let folder = match &cli.command {
        Some(Command::Serve(a)) if a.data_dir.is_some() => a.data_dir.clone(),
        _ => cli.serve.data_dir.clone(),
    };
    update::choose_engine(&folder.unwrap_or_else(|| config::home().join(".desireeia")));
    let result = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(Into::into).and_then(|r: tokio::runtime::Runtime| {
        r.block_on(async {
            match cli.command {
                Some(c) => command(c, cli.serve).await,
                None => serve(cli.serve).await,
            }
        })
    });
    if let Err(e) = result {
        eprintln!("desireeia-server: {e}");
        std::process::exit(1);
    }
}
