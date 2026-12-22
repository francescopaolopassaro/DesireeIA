// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! End to end on the native engine. Skipped unless `DESIREEIA_NATIVE_LIB` and
//! `DESIREEIA_TEST_MODEL_PATH` are set. One test: the model is loaded once.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use desireeia::*;
use serde_json::json;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

#[test]
fn engine_round_trip() -> Result<()> {
    let (Some(_), Some(path)) = (env("DESIREEIA_NATIVE_LIB"), env("DESIREEIA_TEST_MODEL_PATH")) else {
        eprintln!("skipped: DESIREEIA_NATIVE_LIB and DESIREEIA_TEST_MODEL_PATH not set");
        return Ok(());
    };
    assert!(abi_version()? >= ffi::ABI_VERSION);
    println!("engine {} on {:?}", version()?, gpus()?.first().map(|g| g.name.clone()));
    let lines = Arc::new(AtomicUsize::new(0));
    let seen = lines.clone();
    set_logger(Some(Arc::new(move |_: &str| {
        seen.fetch_add(1, Ordering::Relaxed);
    })))?;

    let config = auto_configure(&path, None)?;
    println!("{}", config.notes.join("\n"));
    let mut model = LocalModel::load(&path, &config.plan)?;
    println!("log lines during load: {}", lines.load(Ordering::Relaxed));
    set_logger(None)?;
    model.set_sampling(&SamplingOptions::default())?;
    assert_eq!(model.sampling()?, SamplingOptions::default());

    // tokenizer and templates
    let ids = model.tokenize("The capital of France is", true)?;
    assert!(ids.len() > 2);
    assert!(model.special_token_id(SpecialToken::Eos).is_some());
    let prompt = model.apply_chat_template(&[("user", "Say hello.")], true)?;
    assert!(prompt.contains("Say hello."));
    let messages = json!([{"role": "user", "content": "Say hello."}]);
    assert!(model.apply_chat_template_json(&messages, None, true)?.contains("Say hello."));

    // generation, progress, session
    let layers = Arc::new(AtomicUsize::new(0));
    let count = layers.clone();
    model.set_prefill_progress(Some(Box::new(move |_, _| {
        count.fetch_add(1, Ordering::Relaxed);
    })))?;
    let options = GenerateOptions { max_tokens: 24, ..Default::default() };
    let reply = model.chat(&[("user", "What is the capital of France? One sentence.")], &options)?;
    println!("reply: {reply}");
    assert!(reply.contains("Paris"), "{reply}");
    assert!(layers.load(Ordering::Relaxed) > 0);
    model.set_prefill_progress(None)?;
    assert!(model.context_size() > 0);

    model.reset_session()?;
    let first = model.predict(&ids)?;
    let image = model.save_session_bytes(0)?;
    assert!(!image.is_empty());
    model.reset_session()?;
    assert!(model.load_session_bytes(&image)? > 0);
    assert_eq!(model.predict(&ids)?, first);
    assert!(model.last_reused_tokens() > 0);
    let dir = std::env::temp_dir().join(format!("desireeia-rs-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    model.save_session(dir.join("s.bin"), 0)?;
    assert!(model.load_session(dir.join("s.bin"))? > 0);
    assert!(model.load_session(dir.join("missing")).unwrap_err().code().is_some());

    // prefix store
    model.set_prefix_cache(64 << 20, 16)?;
    model.prefix_cache_info()?;
    model.save_prefix_cache(dir.join("prefix"))?;
    model.load_prefix_cache(dir.join("prefix"))?;
    model.set_prefix_cache(0, 64)?;

    // constraints
    model.set_json_schema(Some(r#"{"type":"object","properties":{"city":{"type":"string","maxLength":20}},"required":["city"],"additionalProperties":false}"#))?;
    let doc = model.chat(
        &[("user", "The capital of France, as JSON.")],
        &GenerateOptions { max_tokens: 48, ..Default::default() },
    )?;
    println!("json: {doc}");
    assert!(serde_json::from_str::<serde_json::Value>(&doc)?["city"].is_string());
    assert!(model.set_json_schema(Some("{nope")).is_err());
    model.set_json_schema(None)?;
    model.set_tool_constraint(&["read"], "<tool_call>", "</tool_call>")?;
    model.clear_tool_constraint()?;
    model.set_logit_bias(&HashMap::from([(ids[1], -100.0)]))?;
    model.set_logit_bias(&HashMap::new())?;
    model.set_sampling_extras(&SamplingExtras { min_p: 0.05, ..Default::default() })?;
    assert_eq!(model.sampling_extras()?.min_p, 0.05);
    model.set_sampling_extras(&SamplingExtras::default())?;
    model.set_reasoning_budget(16, "<think>", "</think>")?;
    model.set_reasoning_budget(0, "<think>", "</think>")?;
    model.set_speculation(8)?;
    model.speculation_info()?;
    model.set_speculation(0)?;

    // introspection
    let scores = model.score_text(" Paris.", "The capital of France is")?;
    assert_eq!(scores.tokens.len(), scores.logprobs.len());
    assert!(scores.logprobs.iter().all(|&p| p <= 0.0));
    assert!(!model.score_text("Hello there", "")?.tokens.is_empty());
    model.set_confidence_tracking(true)?;
    model.set_top_candidates(3)?;
    model.set_attention_probe(true)?;
    model.reset_session()?;
    model.predict(&ids)?;
    model.next_token()?;
    model.next_token()?;
    assert!(model.token_stats().is_some());
    assert_eq!(model.top_candidates().len(), 3);
    if let Some(shape) = model.attention_shape() {
        println!("attention: {shape:?}, weights: {:?}", model.attention(0, -1).map(|w| w.len()));
    }
    model.set_attention_probe(false)?;
    model.set_top_candidates(0)?;
    model.set_confidence_tracking(false)?;

    // cancel, cache sizing, adapters, errors
    let cancel = model.cancel_handle();
    cancel.cancel();
    model.reset_session()?;
    model.predict(&ids)?;
    let long = model.tokenize(&"the quick brown fox jumps over the lazy dog. ".repeat(100), true)?;
    let stopper = model.cancel_handle();
    model.set_prefill_progress(Some(Box::new(move |_, _| stopper.cancel())))?;
    model.reset_session()?;
    assert_eq!(model.predict(&long).unwrap_err().code(), Some(ErrorCode::Cancelled));
    model.set_prefill_progress(None)?;
    model.reserve_context(1024)?;
    model.trim_cache()?;
    println!("{:?}", model.memory_breakdown());
    model.warmup()?;
    assert!(model.load_lora_adapter(dir.join("missing.gguf"), 1.0).is_err());
    model.clear_lora_adapters()?;
    assert!(model.load_prerouter(dir.join("missing.gguf")).is_err());
    model.clear_prerouter().ok();
    model.set_prerouter_heuristic(false).ok();
    assert!(!model.has_vision());
    assert!(model.decide(&json!("x"), &json!([]), true, false).is_err());
    println!("embed on a causal model: {:?}", model.embed(&ids).map(|v| v.len()));
    assert!(!profile_dump()?.is_empty());
    profile_reset()?;

    // context memory
    let mut memory = ContextMemory::open(dir.join("memory"), 600.0)?;
    let put = memory.put_text("s", "notes.txt", "alpha\nbravo\ncharlie\n")?;
    let handle = put["handle"].as_str().expect("handle").to_string();
    memory.append("s", "notes.txt", "delta\n")?;
    assert!(memory.read("s", &handle, 1, 10)?.to_string().contains("bravo"));
    assert!(memory.search("s", "charlie", None, 3)?.to_string().contains("charlie"));
    memory.replace_lines("s", &handle, 2, 2, "BRAVO")?;
    memory.export("s", &handle, dir.join("out.txt"))?;
    assert!(std::fs::read_to_string(dir.join("out.txt"))?.contains("BRAVO"));
    memory.put_file("s", "copy.txt", dir.join("out.txt"))?;
    memory.list("s")?;
    memory.touch("s")?;
    memory.sweep()?;
    memory.set_embedder(Some(model))?;
    memory.drop_session("s")?;
    drop(memory);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
