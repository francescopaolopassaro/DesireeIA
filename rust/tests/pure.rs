// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

//! Logic that needs neither the engine nor a model.

use desireeia::*;

#[test]
fn stop_sequence_across_fragments() {
    let mut s = StopSequenceScanner::new(&["<end>"]);
    let (a, stop_a) = s.feed("hello <e");
    let (b, stop_b) = s.feed("nd> tail");
    assert_eq!(format!("{a}{b}"), "hello ");
    assert!(!stop_a && stop_b);
}

#[test]
fn held_back_text_respects_characters() {
    let mut s = StopSequenceScanner::new(&["xyz"]);
    let (a, _) = s.feed("perché");
    assert_eq!(a + &s.flush(), "perché");
}

#[test]
fn utf8_split_over_tokens() {
    let mut u = Utf8Stream::default();
    let e = "😀".as_bytes();
    assert_eq!(u.push(&e[..2]), "");
    assert_eq!(u.push(&e[2..]), "😀");
    assert_eq!(u.push(&[0xFF, b'a']), "\u{FFFD}a");
    assert_eq!(u.push(&e[..1]), "");
    assert_eq!(u.finish(), "\u{FFFD}");
}

#[test]
fn tool_calls_and_json() {
    let call = parse_tool_call("<tool_call>\n{\"name\":\"read\",\"arguments\":{\"p\":1}}\n</tool_call>").unwrap();
    assert_eq!((call.name.as_str(), call.arguments_json.as_str()), ("read", "{\"p\":1}"));
    assert!(parse_tool_call("plain").is_none());
    assert_eq!(extract_json("so { no } then {\"a\":[1,\"}\"]} end"), Some("{\"a\":[1,\"}\"]}"));
}

fn traits() -> ModelTraits {
    ModelTraits {
        layer_count: 36,
        head_count_kv: 8,
        key_length: 128,
        value_length: 128,
        sliding_window: 512,
        local_layer_count: 27,
        ..Default::default()
    }
}

#[test]
fn windowed_kv_grows_with_the_global_layers_only() {
    let t = traits();
    let small = t.kv_bytes_for(true, 16384);
    let big = t.kv_bytes_for(true, 65536);
    assert_eq!(big - small, (65536 - 16384) * 9 * 2176);
    let fit = t.max_positions_for(true, big);
    assert_eq!(fit, 65536);
}

#[test]
fn context_is_limited_by_the_trained_length() {
    let model = ModelTraits { trained_context_length: 8192, ..traits() };
    let c = compute_configuration(HardwareProfile::default(), ExecutionPlan::default(), model, TARGET_CONTEXT_SIZE);
    assert_eq!((c.context_size, c.max_context_size, c.max_tokens), (8192, 8192, 2048));
}
