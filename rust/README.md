# desireeia

Rust wrapper for [DesireeIA](https://github.com/francescopaolopassaro/DesireeIA), a local LLM inference engine
(GGUF models, CPU and CUDA). It covers the whole C interface of the engine (ABI 6): generation and streaming, chat
templates, JSON schema and tool constraints, session and prefix caches, scoring, attention probe, embeddings,
decision models, vision, context memory and automatic configuration.

## The native engine

Nothing to install: on Windows x64 and Linux (x64, ARM64) the default `bundled` feature puts the engine inside your
program, which writes it to the user's cache folder the first time it runs. Windows x64 and Linux x64 include CUDA
(an NVIDIA driver supporting CUDA 13 is needed to use the GPU); Linux ARM64 is CPU only.
Linux x64 also carries an engine for AMD GPUs (ROCm 7), used only on a machine that has one and no NVIDIA card. Linux x64 needs glibc 2.35 or
newer. With `default-features = false`, or on other platforms, provide the library yourself.

It is searched in this order:

1. the path given to `desireeia::load_library`;
2. the `DESIREEIA_NATIVE_LIB` environment variable;
3. the folder of the running executable;
4. the bundled engine;
5. the system search path.

## Platform packages

The engine ships as one crate per platform. You do not add them yourself: `desireeia` picks the one that matches the
target you build for.

| Target | Crate | GPU |
|---|---|---|
| Windows x64 | [`desireeia-native-win-x64`](https://crates.io/crates/desireeia-native-win-x64) | CUDA |
| Linux x64 (glibc) | [`desireeia-native-linux-x64`](https://crates.io/crates/desireeia-native-linux-x64) | CUDA |
| Linux x64 (glibc), AMD GPUs | [`desireeia-native-linux-x64-hip`](https://crates.io/crates/desireeia-native-linux-x64-hip) | ROCm 7 |
| Linux ARM64 (glibc) | [`desireeia-native-linux-arm64`](https://crates.io/crates/desireeia-native-linux-arm64) | CPU only |

The usual case, with the engine inside your program (`cargo add desireeia`):

```toml
[dependencies]
desireeia = "0.5"
```

Without the bundled engine (a smaller program, your own build of the engine, or macOS):

```toml
[dependencies]
desireeia = { version = "0.5", default-features = false }
```

and then point `DESIREEIA_NATIVE_LIB` to the library, or call `desireeia::load_library("path/to/library")` first.

## Use

```rust,no_run
use desireeia::{GenerateOptions, LocalModel};

fn main() -> desireeia::Result<()> {
    let (mut model, config) = LocalModel::load_auto("model.gguf", None)?;
    let options = GenerateOptions { max_tokens: config.max_tokens, ..Default::default() };
    model.chat_stream(&[("user", "Hello!")], &options, |piece| {
        print!("{piece}");
        true // false stops the generation
    })?;
    Ok(())
}
```

## Notes

- A `LocalModel` can move between threads but is used by one at a time (`&mut self`). To stop a long prefill from
  another thread, take a `cancel_handle()` first.
- Paths must be valid UTF-8, and text passed to the engine cannot contain NUL bytes.
- `desireeia::ffi` exposes the raw bindings.

## Tests

`cargo test` runs the offline tests. The end-to-end test also needs `DESIREEIA_NATIVE_LIB` and
`DESIREEIA_TEST_MODEL_PATH` (a small instruction-tuned GGUF model).

## Contributing

DesireeIA needs collaborators for its future development: testing this crate on Linux, ARM64 and macOS is a good
place to start. Open an [issue](https://github.com/francescopaolopassaro/DesireeIA/issues) or send a pull request.

## License

MIT, see `LICENSE`.
