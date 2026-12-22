// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! `cargo run --example chat -- model.gguf "question"`, with `DESIREEIA_NATIVE_LIB` set.

use std::io::Write;

use desireeia::{GenerateOptions, LocalModel};

fn main() -> desireeia::Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: chat <model.gguf> [question]");
        std::process::exit(2);
    };
    let question = args.next().unwrap_or_else(|| "Hello!".to_string());
    let (mut model, config) = LocalModel::load_auto(&path, None)?;
    let options = GenerateOptions { max_tokens: config.max_tokens, ..Default::default() };
    model.chat_stream(&[("user", &question)], &options, |piece| {
        print!("{piece}");
        std::io::stdout().flush().is_ok()
    })?;
    println!();
    Ok(())
}
