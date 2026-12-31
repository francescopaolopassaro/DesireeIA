# Contributing to DesireeIA

DesireeIA needs collaborators. Bug reports, tests on hardware we do not have, documentation and code are all welcome.

## Before you start

For anything larger than a small fix, open an [issue](https://github.com/francescopaolopassaro/DesireeIA/issues) first,
so that the work is not duplicated and the direction is agreed.

## Repository layout

| Folder | Content |
|---|---|
| `src/DesireeIA.LocaleEngine` | The native engine (C++17, CUDA); its C interface is `include/desireeia/abi.h` |
| `src/DesireeIA` | .NET wrapper |
| `python` | Python wrapper |
| `rust` | Rust wrapper |
| `server` | OpenAI-compatible server, chat and administration, in Rust |
| `deprecated` | the former Python server, no longer built |
| `tests` | .NET tests |

## Build and test

Native engine (add `-DDESIREEIA_ENABLE_CUDA=ON` for the GPU backend):

```sh
cmake -S src/DesireeIA.LocaleEngine -B build -DDESIREEIA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release
```

Wrappers:

```sh
dotnet test tests/DesireeIA.Tests
python -m pytest python/tests
cargo test --manifest-path rust/Cargo.toml
```

Tests that need a model are skipped unless `DESIREEIA_TEST_MODEL_PATH` points to one. The Python and Rust tests find the
engine through `DESIREEIA_NATIVE_LIB`.

## Rules for changes

- Code comments are written in English.
- New source files start with the same license header as the existing ones.
- A change to `abi.h` raises `DESIREEIA_ABI_VERSION` when it adds functions, never changes an existing signature, and
  updates the three wrappers.
- Add or update a test for the behaviour you change, and describe it in `CHANGELOG.md`.
- For performance changes, report the model, the hardware and the numbers before and after.

## Pull requests

Keep each pull request to one subject, say what you tested and on which platform, and fill in the template.
Contributions are released under the [MIT License](LICENSE).
