<div align="center">

# DesireeIA

**Run powerful AI models on the laptop you already have.**

A native C++ inference engine, built from scratch for speed and for agents.
No cloud, no API bills, no data leaving the machine.

[![NuGet](https://img.shields.io/nuget/v/DesireeIA?label=NuGet)](https://www.nuget.org/packages/DesireeIA)
[![PyPI](https://img.shields.io/pypi/v/desireeia?label=PyPI)](https://pypi.org/project/desireeia/)
![Engine](https://img.shields.io/badge/engine-v0.5.3-blue)
[![crates.io](https://img.shields.io/crates/v/desireeia?label=crates.io)](https://crates.io/crates/desireeia)
[![Server on npm](https://img.shields.io/npm/v/desireeia-server?label=server%20npm)](https://www.npmjs.com/package/desireeia-server)
[![Server on crates.io](https://img.shields.io/crates/v/desireeia-server?label=server%20crates.io)](https://crates.io/crates/desireeia-server)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Qwen4 0.5.0](#-050-qwen4-35b-on-a-6-gb-laptop-gpu) · [Quick start](#-quick-start) · [Why DesireeIA](#-why-desireeia) · [Performance](#measured-performance) · [Agents](#agentic-engine) · [Models](#supported-architectures) · [Server](#server-web-chat-users-openai-compatible-api)

<img src="images/DesireIASponsor.png" />

<img src="images/desireeia-server.gif" alt="DesireeIA server with Qwen4 35B on a laptop with a 6 GB graphics card: chat with a file, two answers, administration with live charts" width="900" />

<sub>Qwen4 35B (28.8 GB of files) on a laptop with a 6 GB NVIDIA RTX 1000 Ada, Core Ultra 7 155H and 32 GB of RAM, 1 January 2027: 52 and 67 tokens per second in the two answers, shown in real time. The speed depends on the text: in the same chat server, other questions ran at 38 to 45.</sub>

</div>

> **0.5.3** writes faster with Qwen4 on a small GPU when speculation is on: the model drafts its own next words (57 tok/s instead of 45 after a 512-token prompt, 51 instead of 42 after 2,048, on a 6 GB laptop GPU); same API. The packages run on **NVIDIA GPUs (CUDA), on Radeon and Ryzen AI graphics on Linux (ROCm), or on the CPU**, and pick the right one by themselves.

## 🖥️ DesireeIA server: install and start

A web chat for the whole office, an administration panel and an OpenAI-compatible API, in one program with the engine inside.
Windows x64 and Linux x64 (Ubuntu 22.04, Debian 12 or newer).

**1. Install** with npm (nothing to compile) or with Cargo:

```sh
npm install -g desireeia-server
# or
cargo install desireeia-server --locked
```

**2. Download a model and start:**

```sh
desireeia-server pull qwen3:4b
desireeia-server
```

**3. Open <http://127.0.0.1:8080>** and sign in with user `admin`, password `admin`. Change that password at once: a red bar with
the button stays there until you do.

| To | Command |
|---|---|
| let the office in, over HTTPS | `desireeia-server --host 0.0.0.0 --tls-self-signed` |
| start with the computer (administrator terminal, or `sudo`) | `desireeia-server install --host 0.0.0.0 --tls-self-signed` |
| stop starting with the computer | `desireeia-server uninstall` |
| use another port | `desireeia-server --port 9000` |
| talk to a model in the terminal | `desireeia-server run qwen3:4b` |
| see the models, or delete one | `desireeia-server list`, `desireeia-server rm <model>` |
| update server, engine and agent now | `desireeia-server update` |
| recover the first password (server stopped) | `desireeia-server reset-admin` |

Programs and agents use `http://<computer>:8080/v1` as an OpenAI address, with a key made in **Users and access**.
Ports, features and options: [Server](#server-web-chat-users-openai-compatible-api) and [`server/README.md`](server/README.md).

## 🏁 0.5.0: Qwen4 35B on a 6 GB laptop GPU

A 35-billion-parameter Mixture-of-Experts model, split between GPU and CPU while it runs. Tokens per second, higher is better.

| Qwen4 35B-A3B (UD-IQ3_XXS) | DesireeIA 0.5.0 | llama.cpp | DesireeIA faster by |
|---|---:|---:|---:|
| Writing new text | **45.1** | 17.9 | **2.5x** |
| Reading a 2,048-token prompt | **1,226** | 520 | **2.4x** |
| Reading a 512-token prompt | **942** | 422 | **2.2x** |

| Qwen4 35B-A3B (UD-IQ3_XXS) | DesireeIA 0.5.0 | Strata | DesireeIA faster by |
|---|---:|---:|---:|
| Writing new text | **45.1** | 39.3 | **+15%** |
| Reading a 2,048-token prompt | **1,226** | 1,093 | **+12%** |
| Writing text that repeats the prompt | **139.5** | 132 | **+6%** |
| Reading a 512-token prompt | **942** | 885 | **+6%** |

**Hardware:** a business laptop with an NVIDIA RTX 1000 Ada Laptop GPU (6 GB, 20 SMs, 35 W), Intel Core Ultra 7 155H, 32 GB RAM,
PCIe 4.0 x8, Windows 11.

**How it was measured (26-27 December 2026):** the tables list the tests where DesireeIA is ahead. For DesireeIA, the median of five separate
runs with 28 seconds of rest between them; for llama.cpp and Strata, the best result of all our sessions on the same laptop, not repeated beside
the final DesireeIA runs. The laptop was rested, with nothing else running: when it is hot or short of RAM, our own figures drop too, by up to a
quarter. llama.cpp `bbc3aab` with CUDA, its own `llama-bench`
(`-ngl 99 -ncmoe 32`, writing = `tg128`). Strata `b931c30` with its converted model, `--lookup-max-t 16 --spec 2 --prefill 2048
--vram-reserve-mib 256`. Prompt tests use new random tokens (llama.cpp: llama-bench's own prompt test); writing is greedy,
128 tokens, and DesireeIA runs with `set_speculation(15)`. Laptop runs vary by about ±10%, so the smaller margins can change
from one run to the next.

## ⚡ Quick start

### Packages

The engine is inside every package: nothing to compile, no CUDA Toolkit to install. An NVIDIA GPU is found and used by itself on Windows
and Linux x64 (it needs a driver supporting CUDA 13); without one, the CPU is used.

**AMD graphics, Linux x64.** Radeon RX 6000, 7000 and 9000 and the graphics of recent Ryzen processors, Ryzen AI included (RDNA2 or newer:
gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200-1201), with the ROCm 7 runtime installed and the user in the `render` group. The
choice is automatic and follows the hardware: an NVIDIA card uses CUDA; otherwise a supported AMD GPU uses ROCm; otherwise, or when the ROCm
runtime is missing, the CPU is used. `DESIREEIA_AMD=0` turns ROCm off. The ROCm engine is new in 0.5.3: it is built and checked without an AMD
card, and there are no measurements on one yet. The NPU of Ryzen AI is not used.

| For | Download | Where | Needs |
|---|---|---|---|
| .NET | `dotnet add package DesireeIA` | [NuGet](https://www.nuget.org/packages/DesireeIA) | .NET 10 |
| Python | `pip install desireeia` | [PyPI](https://pypi.org/project/desireeia/) | Python 3.10 or newer |
| Rust | `cargo add desireeia` | [crates.io](https://crates.io/crates/desireeia) | a Rust toolchain (edition 2021) |
| Server, chat and administration | `npm install -g desireeia-server` or `cargo install desireeia-server --locked` | npm, crates.io | nothing to run it; Node 18 or Rust to install it |

Already installed? Move to the latest version with `dotnet add package DesireeIA` (again), `pip install -U desireeia` or,
for Rust, `cargo add desireeia@0.5`.

| Engine in the packages | GPU |
|---|---|
| Windows x64 | CUDA |
| Linux x64 (glibc 2.35 or newer) | CUDA, ROCm |
| Linux ARM64 | CPU only |
| macOS | not included: [build it from source](#building) |

### First program

Put a GGUF model next to it, or write its full path.

**Python**

```bash
pip install desireeia
```

```python
from desireeia import LocalModel

model, config = LocalModel.load_auto("model.gguf")     # picks GPU, threads and memory for your machine
for piece in model.chat_stream([("user", "Explain black holes in two sentences.")]):
    print(piece, end="", flush=True)
```

**C#**

```bash
dotnet add package DesireeIA
```

```csharp
using DesireeIA;

using var model = LocalModel.LoadAuto("model.gguf", out var config);
await foreach (var piece in model.ChatStreamAsync([("user", "Explain black holes in two sentences.")]))
    Console.Write(piece);
```

**Rust**

```bash
cargo new hello && cd hello
cargo add desireeia
```

```rust
// src/main.rs
use desireeia::{GenerateOptions, LocalModel};
use std::io::Write;

fn main() -> desireeia::Result<()> {
    // Picks GPU, threads and memory for your machine.
    let (mut model, config) = LocalModel::load_auto("model.gguf", None)?;
    let options = GenerateOptions { max_tokens: config.max_tokens, ..Default::default() };
    model.chat_stream(&[("user", "Explain black holes in two sentences.")], &options, |piece| {
        print!("{piece}");
        std::io::stdout().flush().is_ok() // false stops the generation
    })?;
    Ok(())
}
```

```bash
cargo run --release
```

**An OpenAI-compatible server with a web UI**

```bash
npm install -g desireeia-server
desireeia-server --model model.gguf --port 8080        # open http://127.0.0.1:8080
```

## 🚀 Why DesireeIA

- **Fast where it counts.** On a 6 GB laptop GPU it reads long prompts up to **28% faster** than llama.cpp on the same files, and runs
  Qwen4 35B about **twice as fast**. [See the numbers and how they were measured](#measured-performance).
- **Models bigger than your GPU.** Mixture-of-Experts models are split between GPU, CPU and SSD while they run: a
  35-billion-parameter Qwen4 works on a 6 GB laptop card.
- **Made for agents.** Files stay out of the prompt, tool calls cannot be malformed, JSON output follows your schema.
- **Remembers prompts.** Going back to a 7,600-token prompt takes **0.05 s instead of 3.3 s**.
- **One engine, every stack.** Official packages for .NET, Python and Rust, a stable C interface and a ready-made server.
- **Private by design.** Everything runs on your hardware, with no network calls.

### What it does that you usually have to build yourself

| | What the engine does | Measured |
|---|---|---|
| 🧠 **Context memory on SSD** | Files and big tool results never enter the prompt: the model searches them and reads only the lines it needs. Edits go straight to the real file. | A 1 MB source file worth **470,000 prompt tokens** analysed and fixed by a 4B model within **5,000** |
| 🎯 **Tool calls that cannot break** | Once the model opens a tool call, the engine lets it write only valid JSON naming a tool that exists. | Zero malformed calls in every agent run, at full speed |
| 📜 **The right prompt format, always** | The chat template inside the model file runs natively, tool roles included. | **Byte-identical to jinja2** on 23 real templates |
| ⚖️ **Typed decisions** | Runs [Laya](#decision-models--typed-answers-no-generated-text) models: a probability per option instead of text, in many languages. | About **17 ms** a decision on the GPU |

---

## Agentic engine

An agent spends most of its life not generating prose but moving data in and out of the model: reading files, getting tool results back, emitting tool calls, editing. On a local GPU that is exactly where things break — a pasted file fills the context and the KV cache next to the weights in VRAM, a small model drops a brace in its JSON, a prompt format the model wasn't trained on makes it ignore its tools. DesireeIA handles all three inside the engine.

### Context memory — the file stays on SSD, the model gets the part it needs

```
 read_file("gestionale.py")  ──►  engine streams it to SSD  ──►  model sees a stub:
 1 MB, 36k lines                  Brotli blocks of 40 lines        handle, size, outline,
                                  + term index (+ vectors)         first 20 lines (~1k tokens)

 memory_search(handle, "calcola_sconto")      → the 3 best line ranges (BM25 + embeddings)
 memory_read(handle, offset=18001, limit=10)  → exactly those lines, numbered
 memory_replace_lines(handle, 18003, 18003, "…")  → written to the real file, CRLF kept
```

- **Nothing big is held in VRAM or RAM.** Data lives on SSD in the engine's own format: each 40-line block is Brotli-compressed on its own (random access touches only the blocks it needs), next to an append-only term index and optional embedding rows. Search streams the index from disk with fixed buffers.
- **The real file is the source of truth.** The store is working memory, not a container: edits go straight to the file on disk (line endings kept, long lines never truncated); a change made outside is picked up on the next access; an edit based on line numbers the file no longer has is refused, so the model re-reads instead of corrupting code.
- **Uploads and streams.** A new upload with the same name replaces the item (version + 1); a stream appends to it, re-indexing only the tail.
- **Sessions clean themselves up.** Each chat has its own store; the engine deletes it from disk once the session has been idle longer than the TTL.
- **Prompt-cache friendly.** Stubs are derived from the content, so re-sending the same history yields byte-identical text and the engine's KV prefix reuse keeps working.

Measured on a 6 GB RTX 1000 Ada laptop GPU with Spark-X2.5 4B: the agent opens a 1 MB file, searches, reads the exact lines and fixes the bug in 3–5 tool calls, with the prompt never above ~5k tokens (the whole file would be 470k) and VRAM flat at the model's own footprint. A 10 MB file is indexed in under 3 s and searched in ~40 ms.

### Tool calls constrained at token level

When the generated text reaches `<tool_call>`, the sampler switches to a byte-level automaton: only tokens that keep the output a valid prefix of `{"name": <one of the declared tools>, "arguments": {...}}` can be drawn, then the closing tag, then end of generation. Free text before and after is untouched, and inside string values the mask takes a fast path, so generation keeps its normal speed. The CUDA pipeline that draws tokens ahead is paused only while a call is being written.

### Reasoning budget, min-p, DRY and token confidence (0.2.1)

Small reasoning models can spend the whole token allowance thinking, or repeat one sentence until the turn is cut. Three switches, all off by default:

- **Reasoning budget** — `SetReasoningBudget(60)` / `set_reasoning_budget(60)`: after 60 tokens inside `<think>` the engine writes `</think>` itself and the model answers. Spark-X2.5-4B, same prompt: 232 tokens unbounded against 110 with a budget of 60, same correct answer.
- **min-p and DRY** — `SetSamplingExt(minP: 0.05f, dryMultiplier: 0.3f)`. DRY penalises a token that would extend a sequence already written in this generation (not the prompt, and not while a constrained tool call is written). It also lowers the odds of digits and names that legitimately repeat, so use a small multiplier against loops.
- **Token confidence** — `SetConfidenceTracking(true)`, then `GetTokenStats()` after each token: log-probability, entropy of the whole distribution, probability of the most likely token. A flat distribution marks a guess (an invented file name, a made-up word).

`desireeia-server` reads `reasoning_budget`, `min_p` and `dry_multiplier` from the request body.

### What the model considered, and where it looked (0.3.0)

Two diagnostics, both off by default and free when off:

- **Top candidates** — `SetTopCandidates(5)` (needs `SetConfidenceTracking(true)`), then `GetTopCandidates()` after each token: the five most likely tokens of the distribution it was drawn from, with their log-probabilities.
- **Attention probe** — `SetAttentionProbe(true)`, then `GetAttentionShape()` and `GetAttention(layer, head)` after each decoded token: the normalised attention weights over the positions, per head or averaged (`head = -1`). Meant for inspection: it costs some speed while on, and the generated text is identical. Reading the weights back is cheap since 0.3.1 (only the positions in use cross from the GPU, not the whole 16k-position buffer): reading all 36 layers of MiniCPM5 after every token costs 62 → 54 tok/s, where in 0.3.0 it cost 62 → 26.

Python: `set_top_candidates` / `top_candidates`, `set_attention_probe` / `attention_shape` / `attention`.

### Several prompts kept warm — the prefix store (0.3.0)

The session cache remembers the last prompt only. `SetPrefixCache(1UL << 30)` keeps the prompts a new one replaces (up to that many bytes of host memory), so going back to another conversation, role or subagent that starts from the same long system prompt skips its prefill: 3.5 s become 0.27 s on a 7.6k-token prompt. Off by default; `GetPrefixCacheInfo()` says what it saved. Python: `set_prefix_cache` / `prefix_cache_info`.

`desireeia-server` now answers `logprobs` / `top_logprobs` on `/v1/chat/completions` (OpenAI shape, streaming included).

### Output you can count on, text you can measure, tokens you can steer (0.3.0)

Three calls that make the engine usable as a building block, not only as a chat backend. All of them are off or empty by default and cost nothing while unused.

- **JSON schema** — `SetJsonSchema(schema)` / `set_json_schema(schema)` makes the whole output a document valid against the schema. The sampler only draws tokens that keep the text a valid prefix of one, and only lets the generation end once the document is complete, so the answer always parses and always has the required keys and types, even from a 2B model that would not have managed it alone. Supported: `type` (also as a list), `properties` / `required` / `additionalProperties`, `items` / `minItems` / `maxItems`, `minLength` / `maxLength`, `enum` / `const`, `anyOf` / `oneOf`, `$ref` to `#` and `#/$defs/...` (recursive schemas included). `"json"` means any JSON value; `null` turns it off. An object that lists `properties` accepts only those keys unless `additionalProperties` says otherwise. Not enforced (accepted, ignored): `pattern`, `format`, `minimum` / `maximum`. The mask is computed from a byte-level automaton, so it does not depend on the tokenizer, and since 0.3.1 it walks the vocabulary as a byte trie (one automaton step per shared prefix, a whole branch dropped when the automaton dies on it) instead of testing every token. Measured on four models, every answer parsed with all required keys and **a schema costs no speed**: free text against schema-constrained, MiniCPM5 2B 65 → 64 tok/s, Spark-X2.5 4B 52 → 52, Qwen2.5-Coder 3B 48 → 48, Gemma 3 4B (262k-token vocabulary) 55 → 55 (0.3.0: 51, 40, 37 and 29).
- **Scoring** — `ScoreTokens(tokens, fromIndex)` / `score_tokens` / `score_text(text, prefix)` return the log-probability of each token of a text the model did not write, and the entropy of its distribution at that position, without generating anything. Compare two versions of a prompt, see which tokens surprise the model, pick a label by the likelihood of each option. The server exposes it as `POST /v1/score`: `{"prompt": "...", "text": "..."}` gives tokens, log-probabilities, entropy, total, mean and perplexity; `{"prompt": "...", "candidates": ["yes", "no"]}` ranks the candidates.
- **Logit bias** — `SetLogitBias({tokenId: bias})` / `set_logit_bias`: added to those tokens' logits before every draw (`-100` forbids a token). `desireeia-server` reads the OpenAI `logit_bias` field.

**Speculative decoding from the text itself (off by default in the libraries, on in the server).** `SetSpeculation(15)` (Python `set_speculation(15)`, server `--speculation 15`): when the last tokens of the answer already occur earlier in the context, the engine tries what followed them there as the next tokens. The guess goes through the model in one batched pass and is kept up to the first position where the model chose differently, so the text is the one the model would have written (a batched pass and a one-token decode add up in a different order, so at a near-tie they can pick differently, as a prefill and a decode already can). Since 0.5.2 it works with a temperature too: each token is drawn from the model's own distribution, and a guess is kept only when the draw equals it. Since 0.5.3, where the text does not repeat, Qwen4 files that carry a drafting block (MTP) use it on the GPU for the guesses, checked in the same way. It steps aside for a JSON schema, a logit bias, the attention probe and token probabilities. `GetSpeculationInfo()` says rounds, tokens guessed and tokens kept. Measured on the RTX 1000 Ada with Qwen3 4B Q4_K_M at temperature 0.7: rewriting a file 59 → 87 tok/s, a story 56 → 55 (no guess, no cost).

`desireeia-server` also honours `response_format` (`json_object` and `json_schema`) with the engine's schema constraint instead of a prompt instruction, and answers `n` > 1 (up to 8, not streamed): the prompt is prefilled once and the answers are drawn one after the other.

### Decision models — typed answers, no generated text

A decision model reads a *state* (an email, a ticket, a JSON record) and a list of typed *questions*, and returns a probability for every option you define. It never generates text, so there is nothing to parse and nothing to hallucinate. The engine runs [Laya](https://huggingface.co/convaiinnovations/laya) (a ModernBERT encoder with a typed decision head) from its Hugging Face folder as it is: `model.safetensors`, `tokenizer/tokenizer.json`, `encoder/config.json` and `rl_agent_config.json`. Point `--model`, `LocalModel.Load` or `LocalModel.load` at that folder, or drop the folder into the server's models directory.

Three question types: `choice` (one of N labelled options), `score` (an ordinal level 0..N-1) and `noul` (does the statement hold: false/true). The answer carries calibrated probabilities, the raw logits, the chosen option and a `confidence` (1 minus the normalized entropy; use it to decide when to escalate — the model's act/escalate head is reported by its authors as unreliable).

```
POST /v1/decide
{"state": "Subject: Server down in production ...",
 "questions": [{"type": "choice", "instruction": "Route this email.",
                "options": {"billing": "payments", "infra": "servers and outages", "sales": "pricing"}}]}
→ {"answers": [{"choice": "infra", "probabilities": [0.05, 0.88, 0.07], "confidence": 0.60, ...}]}
```

```csharp
var result = model.Decide(email, new[] { DecisionQuestion.Choice("Route this email.", "billing", "infra", "sales") });
Console.WriteLine(result!.Answers[0].Choice);
```

```python
result = model.decide(email, [{"type": "choice", "instruction": "Route this email.",
                               "options": {"billing": "", "infra": "", "sales": ""}}])
print(result["answers"][0]["choice"])
```

Checked against the reference implementation (Laya's own code on the same weights): the same tokens and the same decision in every case, with the largest difference in the logits at 1e-5 on the CPU and 4e-3 on the GPU (half-precision matrix products), for the English and the multilingual checkpoint, on Windows x64, Linux x64 and Linux ARM64 (the last one under emulation). Calls with a model that is not a decision model return `NOT_SUPPORTED` / `null`. Tokenization follows the checkpoint's own `tokenizer.json` (byte-level BPE for the English one, SentencePiece-style BPE with byte fallback for the multilingual one); Unicode NFC normalization is not applied, so text that is not already composed can tokenize differently.

**How fast is it?** The time for one question grows with the length of the input — the question, the options and the state together, in tokens. Measured on a laptop with an NVIDIA RTX 1000 Ada (6 GB) and an Intel Core Ultra CPU (22 logical cores), with other applications open:

| Input | NVIDIA GPU | CPU only |
|---|---|---|
| ~60 tokens (a short email) | 17 ms | 0.13 – 0.4 s |
| ~250 tokens | 21 ms | 0.5 – 1.6 s |
| ~500 tokens | 39 ms | 1.0 – 3.6 s |
| ~1000 tokens (the model's limit) | 99 ms | 2.6 – 9.5 s |

GPU figures are the median of 7 runs (C# and Python agree within 3 ms). The CPU figures are the spread between sessions: the same input took 2.6 s and 9.5 s on this machine hours apart, because the CPU path follows the laptop's thermal state and the GPU path does not.

**Where it runs.** Unless you ask for a backend, the encoder and the decision head run on the first NVIDIA GPU that has room for them (about 1.5 GB free) and otherwise on the CPU — any problem on the GPU falls back to the CPU by itself. `Backend = Cpu` in the plan, or the environment variable `DESIREEIA_DECISION_CPU=1`, keeps it on the CPU; on the CPU all logical cores are used unless you fix `ThreadCount`. The GPU path is in the Windows package (built with CUDA); the Linux packages are CPU builds. Both give the same decisions.

**Measure it on your machine** (the program loads the model, prints one decision of each type, then times the same question over inputs of growing length):

```bash
# Python
python python/examples/decide_benchmark.py laya/typed-decisions
# C# (from the repository root)
dotnet run -c Release --project bench/DesireeIA.Bench -- decide laya/typed-decisions
```

Options for both: `--lengths 64,256,1024` and `--runs 5`. The parity check against the reference lives in `tools/DecisionParity`.

#### Guide: get Laya from Hugging Face and use it

**1. Pick the checkpoint.** The repository [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) is about 2.4 GB and holds several checkpoints. Download only one folder:

| Folder | Size | Input window | Status |
|---|---|---|---|
| `typed-decisions/` | 843 MB | 1024 tokens | **recommended** (fine-tuned for typed decisions), tested |
| repository root | 843 MB | 512 tokens | English base checkpoint, tested |
| `multilingual/` | 644 MB | 1024 tokens | **supported**: questions, options and state in any language the model covers (tested in Italian, Chinese, Arabic, German, Spanish) |

Laya is released under Apache 2.0 by its authors; keep their license and attribution when you redistribute it.

**2. Download it.** You need Python only for this step (or any tool that can fetch the files with the same folder layout):

```bash
pip install -U huggingface_hub
hf download convaiinnovations/laya --include "typed-decisions/*" --local-dir laya
```

If the `hf` command is not on your PATH, run it as `python -m huggingface_hub.cli.hf download ...`. The same thing from Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("convaiinnovations/laya", allow_patterns=["typed-decisions/*"], local_dir="laya")
```

For the English base checkpoint use `--include "model.safetensors" --include "rl_agent_config.json" --include "encoder/*" --include "tokenizer/*"` instead.

**3. Check the folder.** The engine takes the folder as it is, with no conversion. It must contain these files (the hidden `.cache` folder Hugging Face leaves next to them can be deleted):

```
laya/typed-decisions/
├── model.safetensors
├── rl_agent_config.json
├── encoder/config.json
└── tokenizer/tokenizer.json
```

**4. Use it from C#.**

```bash
dotnet add package DesireeIA
```

```csharp
using DesireeIA;

// The folder, not a file. The weights (about 1 GB) are read once at load time.
using var model = LocalModel.Load("laya/typed-decisions", new ExecutionPlan());

var result = model.Decide(
    "Subject: Server down in production. The main API returns 500 errors.",
    new[]
    {
        DecisionQuestion.Choice("Route this email.", new Dictionary<string, string>
        {
            ["billing"] = "payments and invoices",
            ["infra"] = "servers and outages",
            ["sales"] = "new customers and pricing"
        })
    });

var answer = result!.Answers[0];
Console.WriteLine($"{answer.Choice} ({answer.Probabilities[answer.Index]:P0}, confidence {answer.Confidence:F2})");
```

**5. Use it from Python.**

```bash
pip install desireeia
```

```python
from desireeia import LocalModel, ExecutionPlan

with LocalModel.load("laya/typed-decisions", ExecutionPlan()) as model:
    result = model.decide(
        "Subject: Server down in production. The main API returns 500 errors.",
        [{"type": "choice", "instruction": "Route this email.",
          "options": {"billing": "payments and invoices",
                      "infra": "servers and outages",
                      "sales": "new customers and pricing"}}],
    )
    answer = result["answers"][0]
    print(answer["choice"], answer["probabilities"], answer["confidence"])
```

**6. Or through the server** (any language, OpenAI-style errors):

```bash
npm install -g desireeia-server
desireeia-server --model laya/typed-decisions --port 8080
curl http://127.0.0.1:8080/v1/decide -H "Content-Type: application/json" -d '{
  "state": "Subject: Server down in production. The main API returns 500 errors.",
  "questions": [{"type": "choice", "instruction": "Route this email.",
                 "options": {"billing": "payments", "infra": "servers and outages", "sales": "pricing"}}]}'
```

Putting the `typed-decisions` folder into the server's models directory works too: it is listed in `/v1/models` like a model file.
On Windows, send text that is not plain ASCII (Chinese, Arabic, accents…) from a file — `curl ... --data-binary @request.json` with the file saved as UTF-8 — because the command line does not carry it as UTF-8.

Each answer is a small object. For the example above you get, in essence:

```json
{"choice": "infra", "options": ["billing", "infra", "sales"],
 "probabilities": [0.06, 0.85, 0.09], "confidence": 0.52}
```

`choice` is the winner, `probabilities` has one value per option in the order you gave them (they add up to 1), and `confidence` goes from 0 (undecided) to 1 (certain): use it to decide when a person should look at the case instead of trusting the answer.

**If it does not load.** `Model load failed ... see the log` means one of the four files is missing or the folder is not a decision-model checkpoint. Pass a logger (`LocalModel.Load(path, plan, Console.WriteLine)` / `LocalModel.load(path, plan, logger=print)`) to read the reason. `Decide`/`decide` returns `null`/`None` when the loaded model is not a decision model, and a language model cannot answer `/v1/chat/completions` from this folder (the server says so with a 400).

### Every model's own chat template

The engine compiles the GGUF's `tokenizer.chat_template` at load time and renders it with a native Jinja interpreter — `if`/`for`/`set`/`namespace`/`macro`, filters such as `tojson`, `selectattr` and `map`, Python string and dict methods, Hugging Face's `trim_blocks`/`lstrip_blocks`. The test suite renders 23 real templates in 4 conversations each and compares them byte for byte with jinja2. A template that refuses a conversation (Gemma has no `tool` role) falls back to the engine's built-in formats.

### Using it

```csharp
using var model = LocalModel.LoadAuto("Spark-X2.5-4B-Q4_K_M.gguf", out var cfg);
model.SetToolConstraint(new[] { "open_file", "memory_search", "memory_read", "memory_replace_lines" });

using var memory = new ContextMemory(@"C:\agent\memory", ttlSeconds: 1800);
using var stub = memory.PutFile(sessionId, "gestionale.py", @"C:\repo\gestionale.py");
var handle = stub.RootElement.GetProperty("handle").GetString()!;
var hits   = memory.Search(sessionId, "calcola_sconto", handle);
var window = memory.Read(sessionId, handle, offset: 18001, limit: 10);
memory.ReplaceLines(sessionId, handle, 18003, 18003, "    return prezzo - prezzo * percentuale / 100");

// Full conversations, tool role and tool calls included, in the model's own format:
var prompt = model.ApplyChatTemplateJson(messagesJson, toolsJson);
```

```python
model, cfg = desireeia.LocalModel.load_auto("Spark-X2.5-4B-Q4_K_M.gguf")
model.set_tool_constraint(["open_file", "memory_search", "memory_read", "memory_replace_lines"])

mem = desireeia.ContextMemory(r"C:\agent\memory", ttl_seconds=1800)
stub = mem.put_file(session_id, "gestionale.py", path)
hits = mem.search(session_id, "calcola_sconto", stub["handle"])
mem.replace_lines(session_id, stub["handle"], 18003, 18003, "    return prezzo - prezzo * percentuale / 100")

prompt = model.apply_chat_template_messages(messages, tools)
```

In the deprecated Python server it is automatic: the web UI's file tools open files through the context memory, tool results longer than `context_spill_chars` are moved there on their own, and the tool constraint is switched on whenever a request declares tools.

Reasoning models now get their native generation prompt (often a `<think>` block): give them enough `max_tokens` for the reasoning *and* the call — 2000 is a sensible floor.

---

## Supported model formats

- **GGUF**
- **safetensors**, including models with Mixture-of-Experts weights streamed from disk

GGUF weights: F32, F16, BF16, Q8_0, Q8_1, Q4_0 to Q5_1, Q2_K to Q6_K, IQ1_S to IQ4_XS, IQ4_NL, TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4, NVFP4. Formats without a kernel of their own are rewritten while loading in one that has it: ternary, 1 and 2-bit and MXFP4 weights keep the same values; NVFP4, and 16 and 32-bit weights on a GPU, are rounded to 8 bits (`DESIREEIA_KEEP_FLOAT=1` keeps 16 and 32-bit weights as they are, on the CPU).

## Supported architectures

Dense causal transformers (RoPE, grouped-query attention, gated/non-gated feed-forward), with per-family behavior handled through a quirks system rather than one implementation per model:

- Gemma, Gemma 2, Gemma 3
- Qwen, Qwen 2, Qwen 3 (+ Qwen2-MoE)
- The dense GQA family and its relatives: Mistral, MiniCPM, InternLM2, Exaone, SmolLM3, Nanbeige, Baichuan, XVerse, PLaMo, Refact, PanGu-Embedded (adjacent-pair and split-half RoPE layouts both handled)
- SeedOss, StableLM, Orion
- Starcoder2 (+ CodeShell), Nemotron, Arcee
- Olmo2, Exaone4 (post-norm topology)
- Cohere2, Falcon (parallel attention/FFN topology, fused QKV)
- Gemma 4 (dense variants with per-layer embeddings and shared KV; the routed-experts variant is not implemented yet): **supported**; the automated test (`python/tests/test_gemma4.py`) needs a Gemma 4 file in `DESIREEIA_TEST_GEMMA4` and is skipped without it, so it is not part of the regular run. On a CUDA GPU the whole token runs on the device (about 39 tokens/s with the E4B Q2_K_XL file on a 6 GB laptop GPU); `DESIREEIA_G4_HOST=1` forces the host path
- Command-R, ERNIE 4.5 (dense), Mistral 3 (text only): **supported, not covered by the automated tests** (the layout matches an architecture that is tested; no model of these families is run in the test suite, so they are not claimed as tested)
- GPT-2, BLOOM, MPT (absolute position embeddings / ALiBi, no RoPE)
- Spark2_5 (hybrid sliding-window attention: per-layer flag array rather
  than a fixed period, dual RoPE — full rotation with one base on
  sliding-window layers, partial rotation with a different base on full
  layers — fused QKV, and a per-head sigmoid output gate)

Beyond the dense family:

- **DeepSeek2** — Multi-head Latent Attention (compressed KV cache, absorbed projections), Mixture-of-Experts with a shared-expert branch and sigmoid gating, YaRN rope scaling
- **Mamba2** — pure state-space model (selective scan, causal depthwise convolution, constant-size recurrent state instead of a growing KV cache)
- **BERT** — encoder-only, bidirectional attention, post-norm topology, per-token embedding output (no next-token generation)
- **Decision models (Laya)** — ModernBERT encoder (rotary positions, gated-GELU feed-forward, alternating global and sliding-window attention) plus a typed decision head; typed probabilities instead of text, see *Decision models* above. A separate backend: it changes nothing for the models above

Mixture-of-Experts models route through a tiered expert store (see below) rather than holding every expert in RAM at once.

## Multimodal (vision)

When the loaded GGUF carries `clip.vision.*` metadata, the CLIP-style vision
encoder (patch embedding, transformer layers, projection) is loaded
automatically at `LocalModel.Load()` time — no extra setup. Images are
understood, not generated: this covers vision *input* (an image is encoded
into embedding vectors and injected at the model's image placeholder token,
so the text model can answer questions about it), not image or video
generation, and not video understanding (no frame decoding is implemented).

```csharp
if (model.HasVision)
{
    using var image = LocalModel.LoadImage("photo.png");
    var embd = model.EncodeImage(image, out var dim);
    var token = model.PredictWithImage(promptTokens, embd!);
}
```

The CLI's `chat` command exposes this through `/image <path> [question]`.

## Engine architecture

Three layers:

1. **Native core** (C++17, C ABI) — hardware probe, execution planner, quantized matrix kernels, model forward paths, GGUF/safetensors readers, KV cache, tokenizers (SentencePiece Unigram and byte-level BPE), sampler, chat template formatting.
2. **Hardware adaptation layer** — probes the machine and builds an execution plan (thread count, RAM budget, quantization target, backend) before any model is loaded.
3. **.NET wrapper** — P/Invoke bindings plus idiomatic C# types over the native ABI.

### Startup flow

```
DetectHardware()  ->  BuildPlan(modelPath, overrides)  ->  LocalModel.Load(...)
       |                        |                                |
  native hw probe        execution plan                native context + reader
```

At load time the engine:

1. Detects hardware (physical CPU core count — hyperthread siblings are not
   counted as extra cores, since the AVX2 kernels here are memory-bound and
   two threads sharing a physical core's L1/L2 contend rather than add
   throughput —, AVX/AVX2/AVX512/NEON, CUDA/Intel Arc/Metal/NPU acceleration,
   RAM). NUMA topology is not currently detected.
2. Builds an execution plan automatically unless the caller overrides it (RAM budget, thread count, quantization, format).
3. Applies tiered caching for MoE experts:
   - experts streamed from disk with an LRU cache,
   - a learned hot-set (frequently used experts pinned, persisted alongside the model),
   - one-layer-ahead expert prefetch,
   - batch-union expert fetching (each unique expert read once per batch of positions),
   - optional dual-SSD mirroring.

Every part of the plan can be overridden by the caller.

### Storage tier

Models larger than the RAM budget can be served straight from disk instead of
being loaded whole. The tier is configurable per load:

| Mode | Behaviour |
| --- | --- |
| `Off` | Weights are served from RAM only. |
| `Auto` (default) | The tier engages only when the weights do not fit the budget. |
| `Always` | Weights are always streamed, even when they would fit. |

`Auto` decides from a real budget rather than a flat percentage: a system
reserve is left to the operating system, a runtime reserve covers the KV cache,
activations and per-layer dequantization scratch, and the weights are compared
against what remains. A model that fits stays entirely on the RAM path, and the
tier is not constructed at all — nothing sits on the tensor read path and
throughput is unchanged.

The tier never parses the model file itself; it serves misses through the same
reader the rest of the engine uses, so both paths see identical bytes.

```csharp
var plan = new ExecutionPlan
{
    SsdTier = SsdTierMode.Always,
    SsdTierCacheMb = 2048
};
```

`DESIREEIA_SSD_TIER=off|auto|always` overrides the mode for a single run.

### Weight requantization

Decode is bandwidth-bound: every weight is read once per token and the
arithmetic per byte is small, so time spent tracks bytes moved. Q6_K tensors
can optionally be rewritten as Q4_K while loading, which moves about 31% fewer
bytes for those tensors.

This is off by default. It is a quality trade, not a free win, and one the
model's author already weighed — a Q4_K_M file keeps the output projection at
Q6_K precisely because it is the tensor most sensitive to 4-bit. Enable it with
`DESIREEIA_REQUANT_Q6K=1` and measure on your own model.

The quantizer fits each sub-block by minimizing squared reconstruction error
(alternating nearest-level assignment with the closed-form least-squares
regression of the values on their levels, over several starting ranges) rather
than simply spanning min to max, and applies the same treatment to the shared
6-bit scales. The self-test asserts it beats a plain min/max fit.

### KV cache quantization

The KV cache can optionally be stored as Q8_0 (32-value sub-blocks, one fp16
scale each) instead of float32 — roughly 3.76x smaller. Only applies to the
classic (non-MLA) attention path; an MLA model's own compressed latent cache
is already far smaller than a classic per-head cache, so this doesn't touch it.

Off by default, and not just out of caution: measured at 48 and ~400 tokens
of context on this project's own benchmark, it was 15-24% *slower*, not
faster — at those lengths the float cache already fits comfortably in CPU
cache, so there's no real memory-bandwidth pressure to relieve, and every
read pays a real int8-to-float decode cost with nothing to show for it. The
crossover point where a smaller cache would start winning, if there is one
on typical hardware, needs a much longer context than what's been tested
here. Enable it with `DESIREEIA_KV_QUANT=1` to measure on your own
workload — long-context use is the case worth trying it on.

### Memory locking

The largest weight tensors (the token embedding, and the output head when a
model has a separate one) can optionally be locked resident with the OS —
`VirtualLock` on Windows, `mlock` on Linux/macOS, both with a best-effort
attempt to raise the platform's default quota first, since either API simply
fails outright on a multi-hundred-MB range under the out-of-the-box limit.
Failure is silent and non-fatal: an unprivileged process keeps its weights
either way, just without a guarantee against a swap stall mid-decode under
memory pressure.

This is deliberately partial: the per-layer weights are not locked (that
would mean walking every tensor across every layer, real additional work, not
done here), only the embedding/output head. Enable with `DESIREEIA_MLOCK=1`.

### Recover-LoRA adapters

DesireeIA can apply LoRA adapters at runtime on top of a frozen (quantized)
base model, without ever merging them into the base weights. This recovers
most of the quality lost to quantization when the adapter was trained for
that purpose (Recover-LoRA:
distillation from an FP teacher against the int4 base), but works with any
standard LoRA adapter converted to this format.

Applied per weight tensor, on top of the base matmul, base weight untouched:

```
out = base_mm(x, W) + scale * B @ (A @ x)          scale = user_scale * alpha / rank
```

**Adapter file format** — a separate GGUF file, desireeialmn's convention
(a PEFT checkpoint can be converted to it with desireeialmn's
`convert_lora_to_gguf.py`):

- for every fine-tuned base tensor `<name>`, two tensors:
  `<name>.lora_a` (`[rank, cols]`) and `<name>.lora_b` (`[rows, rank]`);
- optional metadata `adapter.lora.alpha` (f32) — classic PEFT `alpha/rank`
  scaling, multiplied by the caller-supplied scale;
- optional `adapter.type` (must be `"lora"` if present).

Multiple adapters can be loaded at once; their contributions simply add.

**Scope**: attention (`wq`/`wk`/`wv`/`wo`), dense/MLA FFN (`wff_*`,
`wq_a`/`wq_b`/`wq_lite`/`wkv_a_mqa`), shared-expert FFN, the router, and the
output head — covering every dense/MLA architecture this engine supports.
**Not yet covered**: routed MoE experts (a different code path/tensor
layout — see `expert_ffn`), the fused-QKV tensor (falcon), and MLA's
absorbed per-head `wk_b_h`/`wv_b_h` (a dedicated fast path that bypasses the
matmul dispatcher these deltas hook into). An adapter targeting those
tensors is simply a no-op there, not silently wrong.

```csharp
model.LoadLoraAdapter("path/to/adapter.gguf", scale: 1.0f);
// ... generate ...
model.ClearLoraAdapters();
```

CLI: `--lora <adapter.gguf>` / `--lora-scale <f>` on `generate`, `bench`,
and `chat`. `DESIREEIA_LORA_PATH` / `DESIREEIA_LORA_SCALE` set the default
when the flags aren't passed — same parametrization pattern as every other
`DESIREEIA_*` env var here.

```powershell
desireeia-cli chat model.gguf --lora adapter.gguf --lora-scale 1.0
```

### Real SSD-expert overlap and prerouter prediction

MoE models whose experts stream from disk (the fallback path used when a
layer's experts aren't fully resident/stacked in RAM — see "Storage tier"
above) fetch each selected expert's weights on a background worker thread
instead of blocking the calling thread inline. This is separate from —
and a prerequisite for — routing prediction:

- **Baseline overlap** (always on, no configuration needed): the instant a
  layer's own router resolves its selected experts, their weights start
  loading in the background while the engine finishes whatever compute
  came before that point; by the time each expert's matmul actually needs
  the data, it's often already resident instead of a cold blocking read.
- **Prerouter prediction** (opt-in): additionally predicts, from a
  trained per-layer head, which experts the *next* layer is likely to
  route to, and starts loading those a full layer earlier than the
  baseline case above. No trained head is published for any model
  supported here yet, so a documented heuristic fallback is available
  instead — "the next layer routes to the same experts this layer just
  used" — a naive placeholder, not a claim of real accuracy.

```csharp
model.LoadPrerouter("path/to/prerouter.gguf");  // trained heads, when one exists
model.SetPrerouterHeuristic(true);              // or: naive fallback, no file needed
```

CLI: `--prerouter <file.gguf>` / `--prerouter-heuristic` on
`generate`/`bench`/`chat`; `DESIREEIA_PREROUTER_PATH` /
`DESIREEIA_PREROUTER_HEURISTIC=1` env var defaults, same pattern as
`--lora`. A prerouter file uses this engine's own GGUF tensor-naming
convention (`prerouter.<owner_layer>.fc1.weight` / `.fc2.weight` /
`.linear_init.weight`) — there is no published external file in this
format to load; the mechanism exists so a head trained specifically for
this engine can be dropped in later.

Neither mechanism ever affects correctness: a missed or wrong prediction
simply means the pre-existing (still correct) fetch path runs when the
data is actually needed.

## Hardware backends

Backends are probed and the strongest available one is selected automatically, in priority order:

1. NPU acceleration (vendor SDK)
2. NVIDIA CUDA
3. Intel Arc (Level Zero)
4. Metal (Apple Silicon)
5. CPU (always available — scalar fallback if AVX2 isn't present)

### Repeatable answers from MoE models

When only part of the experts fits in VRAM, which ones are there follows the requests served so far, and CPU and GPU
round differently: the same prompt can get a different answer. `DESIREEIA_DETERMINISTIC=1` keeps the experts on the CPU
in that case (slower when the GPU is faster than the CPU).

### Text diffusion models

LLaDA, LLaDA-MoE, RND1 and Dream do not write one token after another: the prompt is followed by a block of masked
tokens, filled in over a number of steps. The usual API works (`predict`, then `next_token`), with the whole block
computed during `predict`.

| Variable | Meaning |
|---|---|
| `DESIREEIA_DIFFUSION_LENGTH` | tokens in the block (default 128) |
| `DESIREEIA_DIFFUSION_STEPS` | denoising steps (default 64) |

Attention runs without a causal mask and on the host: the GPU attention paths are not used yet, so these models are
slow. Tested on synthetic models only.

### Several GPUs

With more than one NVIDIA GPU the model is split by layers, as llama.cpp does: each GPU holds a run of consecutive
layers and their part of the KV cache, and the activation crosses the host once at each boundary.

| Variable | Meaning |
|---|---|
| `DESIREEIA_SPLIT_MODE` | `layer` (default) or `none` |
| `DESIREEIA_MAIN_GPU` | device used with `none` (default 0) |
| `DESIREEIA_TENSOR_SPLIT` | share of each GPU, e.g. `3,1` (default: in proportion to free memory) |
| `DESIREEIA_GPU_LOG` | print which share each GPU got |
| `DESIREEIA_GPU_VIRTUAL` | `N`: split into N slots on the main GPU, to test the split with one card |

Not there: splitting a single tensor across GPUs; pipelined decode is off when the model is split; the VRAM expert
slots stay on the main GPU. Tested with slots on one card only, not yet on two physical GPUs.

### CUDA backend

No external library is required to *use* CUDA acceleration — the whole
backend is compiled into `DesireeIALocaleEngine.dll`/`.so` itself
(`DESIREEIA_ENABLE_CUDA` build flag). Nothing needs to be installed beyond
an NVIDIA driver; the engine detects a compatible device at startup and
switches backend automatically, with the CPU path always kept as the
correct, always-available fallback.

**What it does, entirely on the GPU, per token:**

- Every quantized weight format used by real GGUF checkpoints has a direct
  device kernel — no dequantize-then-multiply detour: Q4_0, Q4_1, Q5_0,
  Q5_1, Q8_0, Q4_K, Q5_K, Q6_K.
- Weights are **device-resident**: uploaded once at load time, never
  re-transferred per token.
- The KV cache lives on the device (Q8_0-quantized), mirrored to the host
  only where the rest of the engine needs to read it.
- **One CUDA Graph per transformer layer** — attention, both projections,
  RoPE, the KV-cache write and the gated FFN captured as a single graph
  node chain. `x` crosses the whole stack of layers on device with a
  single host↔device round trip per generated token, instead of one per
  kernel.
- Multiple small matrix-vector products that share an activation (Q/K/V,
  the FFN's gate+up pair, a per-head attention gate where the architecture
  has one) are dispatched as **one grouped kernel launch** rather than
  several small ones — a small projection alone doesn't fill a modern GPU,
  grouping does.
- Every one of the above is validated against the CPU reference path in
  this project's self-test; a CUDA kernel that cannot be validated for a
  given shape falls back to CPU automatically rather than producing an
  unchecked result.

**Measured** (RTX 1000 Ada, 6 GB, 96-bit memory bus — a laptop-class GPU,
not a data-center card; streaming bandwidth measured directly at 164 GB/s
against a 192 GB/s spec sheet, which is the real ceiling decode speed is
bound by):

| Model | Quantization | CPU decode | CUDA decode | Speedup |
| --- | --- | --- | --- | --- |
| Gemma 3 4B | Q4_K_M | 17.4 tok/s | **~60 tok/s** | 3.4x |
| Spark-X2.5 4B | Q4_K_M | 16.5 tok/s | **~59 tok/s** | 3.6x |

Prompt processing (prefill) runs batched on the device as well — each
weight is read once for a tile of tokens rather than once per token, and
past about a thousand tokens the attention itself moves to the GPU too,
where it is worth +46% on a 1351-token prompt (48.5 → 70.9 tok/s,
measured by alternating the two paths pair by pair so thermal drift
cancels out).

To give you a sense of scale on this same laptop with the same Gemma 2B model: 
while other inference engines average around 30 tok/s—and one of their wrappers 
even dropped to 20 tok/s—we managed to reach nearly 80 tok/s.

This is a remarkable achievement, especially considering ours is still a very young version.
 The comparison was carefully controlled, and it should be noted that it was conducted on the exact same hardware, 
 strictly maintaining identical hardware settings and thermal curves.

**On measuring any of this yourself**: on a laptop these numbers move by
tens of percent with the machine's power state alone. On the development
machine the GPU sat in `SW Power Cap` at 25 W of an available 60 W with
its SM clock at 435 MHz instead of ~1700, which halved decode until the
vendor's thermal/power profile was set to performance — the Windows power
plan by itself was not enough. Run any comparison twice, alternating the
configurations, and re-check a pure bandwidth test if a result looks like
a regression.

Force a backend explicitly with `--backend cpu|cuda` on the CLI, or leave
it on auto-detection (the default).

```powershell
desireeia-cli bench model.gguf --backend cuda --tokens 32
```

## Generation features

Beyond plain `Predict`/`NextToken`, the .NET wrapper offers:

- **Async streaming** — `LocalModel.StreamAsync`/`ChatStreamAsync` return an
  `IAsyncEnumerable<string>` with `CancellationToken` support, instead of a
  blocking token loop. The native engine call itself stays synchronous (one
  mutex per context serializes it anyway); streaming here is cooperative
  (`await Task.Yield()` between tokens) so the caller can interleave other
  async work and observe cancellation token-by-token.
- **Stop sequences** — `GenerateOptions.StopSequences` stops generation the
  moment any of the given strings appears, trimming it out of the output,
  even when the sequence spans more than one decoded piece.
- **Tool calling** (`ToolCalling`) — builds a system prompt describing the
  available tools and parses the `<tool_call>{...}</tool_call>` block from
  the response. With `SetToolConstraint` the engine guarantees that block is
  valid JSON naming a declared tool (see "Agentic engine"); the parser also
  recovers truncated JSON and the `<arg_key>/<arg_value>` format some models
  emit natively. `ApplyChatTemplateJson` renders real `tool` roles and
  assistant `tool_calls` through the model's own template.
- **Structured/JSON output** (`StructuredOutput`) — a prompt instruction plus
  a tolerant extractor that recovers the first balanced, valid JSON block
  even if the model wrapped it in prose or a markdown fence. Best-effort,
  not grammar-constrained: a model producing no valid JSON anywhere yields
  `null`, with no automatic retry.

```csharp
await foreach (var piece in model.ChatStreamAsync(messages,
    new GenerateOptions { MaxTokens = 512, StopSequences = new[] { "\n\n" } }))
{
    Console.Write(piece);
}
```

## Download and run (no build required)

Pre-built, self-contained CLI bundles live in `Build/` — download, unzip,
run. No .NET install, no CUDA Toolkit install: everything needed is
inside the archive, and a compatible NVIDIA GPU is detected and used
automatically at startup (falls back to CPU cleanly when there isn't
one). See `Build/README.md` for exactly what's built for which platform
today and why the rest are placeholders.

| Platform | Archive | Run |
| --- | --- | --- |
| Windows x64 | `Build/dist/DesireeIA-<version>-win-x64.zip` | `desireeia-cli.exe chat model.gguf ...` |
| Linux x64 | `Build/dist/DesireeIA-<version>-linux-x64.zip` | `./desireeia-cli chat model.gguf ...` |
| Linux ARM64 | `Build/runtimes/linux-arm64/native` (inside the NuGet, PyPI and crates.io packages) | built by `Build\build.ps1` through Docker and tested on an emulated aarch64 container; not run on real hardware |
| macOS (x64 / Apple Silicon) | not built from this environment — the `native-macos` GitHub Actions workflow builds and self-tests it on Apple hardware (never run yet), or build from source (below) | — |

Building your own archives:

```powershell
Build\build.ps1     # builds the native engine + self-contained CLI for every platform this machine can produce
Build\pack.ps1      # zips the results into Build\dist\
```

`Build\build.ps1` auto-detects the CUDA Toolkit and MSVC on Windows and
builds with CUDA support when both are present (falling back to a
CPU-only build otherwise); it cross-builds linux-x64 through Docker
(with CUDA, in a container that carries the CUDA Toolkit) and linux-arm64 through a Docker cross-build that it then
runs on an emulated aarch64 container; macOS needs an actual macOS host with Xcode command line tools, which
this environment does not have (see `.github/workflows/native-macos.yml`). Full details, including what a from-scratch build needs on each OS,
are in `Build/README.md`.

## Requirements

- .NET 10 SDK
- C++17 compiler and CMake for the native core
- AVX2-capable CPU for the accelerated 64-bit build (scalar fallback otherwise)
- Optional, for CUDA acceleration: an NVIDIA GPU, the CUDA Toolkit at
  build time (nothing extra needed at *run* time beyond the driver — see
  "CUDA backend" above)

The managed GGUF reader and inspector are pure .NET and run without a native build on any platform.

### Per-OS build requirements

| OS | C++ toolchain | Notes |
| --- | --- | --- |
| **Windows** | MSVC (Visual Studio Build Tools, C++ workload) | CUDA build needs `nvcc` + MSVC's `cl.exe` together — nvcc cannot use MinGW as its host compiler. `Build\build.ps1` auto-detects both and picks the right generator. |
| **macOS** | clang (Xcode command line tools) | CPU-only — no CUDA on Apple hardware; the engine still auto-detects Metal at the probe level but has no Metal compute kernel yet (see `Build/README.md`). |
| **Linux** | gcc or clang | CUDA build needs the CUDA Toolkit installed in that same environment (the released linux-x64 library is built with it — see `.docker-linux-x64/`); without it, CMake produces a CPU-only `.so`. |

## Building

```powershell
# native core (CPU-only)
cmake -S src/DesireeIA.LocaleEngine -B native/out -DCMAKE_BUILD_TYPE=Release
cmake --build native/out --config Release

# native core, with CUDA (Windows: run from a "x64 Native Tools Command Prompt for VS", or vcvars64.bat first)
cmake -S src/DesireeIA.LocaleEngine -B native/out-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DDESIREEIA_ENABLE_CUDA=ON
cmake --build native/out-cuda --target DesireeIALocaleEngine

# .NET library
dotnet build DesireeIA.slnx
```

For a ready-to-run, self-contained CLI (no dotnet/cmake commands needed
at all — download, unzip, run) see "Download and run" above and
`Build/README.md`.

## Source policy

The full rules are in `docs/CONTRIBUTING.md`; the one that matters most
for anyone touching this codebase: **every comment, in every file, is
written in English** — never Italian, never any other language, no
exceptions, going forward as much as retroactively. The same document
also covers how design reasoning gets written down without citing or
copying another project's internals.

## Testing

```powershell
dotnet test DesireeIA.slnx
```

.NET tests detect whether the native library is present and skip automatically if it isn't.

## Tools

Model inspector (pure .NET, no native build required):

```powershell
dotnet run --project tools/DesireeIA.Inspect -- <model.gguf> [--tensors]
```

CLI for end-to-end testing and benchmarking:

```powershell
dotnet run --project cli/DesireeIA.Cli -- hw
dotnet run --project cli/DesireeIA.Cli -- info <model.gguf>
dotnet run --project cli/DesireeIA.Cli -- tokenize <model.gguf> "<text>"
dotnet run --project cli/DesireeIA.Cli -- generate <model.gguf> "<text>" [--max-tokens N] [--chat] [--temp T] [--top-k K] [--top-p P] [--stop "<s>"]... [--json [--schema "<json-schema>"]]
dotnet run --project cli/DesireeIA.Cli -- embed <model.gguf> "<text>"   (BERT encoders only)
dotnet run --project cli/DesireeIA.Cli -- bench <model.gguf> [--tokens N] [--warmup N] [--prompt "<text>"]
dotnet run --project cli/DesireeIA.Cli -- chat <model.gguf> [--temp T] [--top-k K] [--top-p P] [--max-tokens N] [--backend cpu|cuda]
                                          (in-session: /image <path> [question], /save <path>, /saveb64 <path>)
```

### Tested models — ready-to-run commands

These are the exact commands used to validate this engine end to end
(generation quality, self-test parity, and — where noted — the CUDA
backend), built as a self-contained CLI executable on Windows.
`<desireeia_source>` below is this repository's root on whatever machine
you're running from (e.g. `C:\path\to\DesireeIA`); `<path-to-model>` is
wherever you keep your own `.gguf` checkpoints:

```cmd
:: Gemma 3 (4B) — recommended chat sampling
<desireeia_source>\cli\DesireeIA.Cli\bin\Release\net10.0\desireeia-cli.exe chat "<path-to-model>\google_gemma-3-4b-it-Q4_K_M.gguf" --temp 0.7 --top-k 40 --top-p 0.9 --max-tokens 2048

:: Gemma 2B — same sampling, force the CUDA backend explicitly
<desireeia_source>\cli\DesireeIA.Cli\bin\Release\net10.0\desireeia-cli.exe chat "<path-to-model>\gemma-2b-it.Q4_K_M.gguf" --backend cuda --temp 0.7 --top-k 40 --top-p 0.9 --max-tokens 2048

:: Qwen2.5-Coder (3B, Q8_0) — coding-oriented sampling
<desireeia_source>\cli\DesireeIA.Cli\bin\Release\net10.0\desireeia-cli.exe chat "<path-to-model>\Qwen2.5-Coder-3B-Q8_0.gguf" --temp 0.3 --top-k 40 --top-p 0.9 --max-tokens 2048

:: MiniCPM5 (2B, Q8_0) — dense GQA family, adjacent-pair RoPE
<desireeia_source>\cli\DesireeIA.Cli\bin\Release\net10.0\desireeia-cli.exe chat "<path-to-model>\MiniCPM5-2B-Q8_0.gguf" --temp 0.7 --top-k 40 --top-p 0.9 --max-tokens 2048

:: Spark-X2.5 4B — hybrid sliding-window attention architecture
<desireeia_source>\cli\DesireeIA.Cli\bin\Release\net10.0\desireeia-cli.exe chat "<path-to-model>\Spark-X2.5-4B-Q4_K_M.gguf" --backend cuda --temp 0.7 --top-k 40 --top-p 0.9 --max-tokens 2048
```

`--backend` is optional on every command above — omitting it lets the
engine auto-detect the strongest hardware backend available, which is
CUDA whenever a compatible device is present. It's shown explicitly here
only to make it easy to force one side or the other for comparison.

## What DesireeIA has that llama.cpp does not

Checked against the llama.cpp source tree, not against its marketing: a row
appears here only when the feature is absent from their repository.

| | DesireeIA | llama.cpp |
|---|---|---|
| Official .NET package on NuGet, async C# API (`LocalModel`, `StreamAsync`) | yes | no (third-party bindings only) |
| Official Python package for inference on PyPI (`pip install desireeia`) | yes | no (their Python packages read and convert GGUF files; inference from Python needs third-party bindings) |
| Loads safetensors checkpoints directly, Mixture-of-Experts included | yes | no (conversion to GGUF first) |
| Mixture-of-Experts weights streamed from SSD, with prerouter prediction | yes | no |
| Server with users, keys, limits and administration pages | yes | no |
| One command to start the server with the machine, on Windows and Linux (`desireeia-server install`) | yes | no |
| Context memory in the engine: files and tool output kept on SSD outside the prompt and KV cache, searched and edited by line range, written back to the source file | yes | no |
| Attention weights of the token just decoded — per layer and head, normalised — through one library call (`GetAttention`), on the GPU and the CPU | yes (0.3.0) | no call in `llama.h`; the way in is a graph-evaluation callback (`cb_eval`) that has to know the graph's tensors |

Both ship an OpenAI-compatible HTTP server with a web UI; that is common
ground, not a difference.

## Measured performance

Measured with DesireeIA **0.5.0** on 27 December 2026 (the RustingStrata tables: **0.5.2**, 31 December, and **0.5.3**, 1 January 2027) on a deliberately **modest business laptop**: Intel Core Ultra 7 155H (16 cores,
hybrid P/E), **NVIDIA RTX 1000 Ada Laptop GPU with 6 GB** (20 SMs), 32 GB RAM, Windows 11. Laptop thermals make repeated runs vary by
roughly ±10%. GPUs with more SMs scale up accordingly. Qwen4 35B has [its own tables at the top](#-050-qwen4-35b-on-a-6-gb-laptop-gpu).

**GPU (CUDA)** — tokens per second, and the time to the first token of an 8,000-token system prompt.

| Model | Weights | Prefill 512 | Prefill 2048 | Prefill 8192 | Generation | 8,000-token prompt, first run | Same, from a saved session |
|---|---|---:|---:|---:|---:|---|---|
| Spark-X2.5 4B | Q4_K_M | 2334 | 2469 | 2498 | 59.5 | **3.9 s** | **0.7 s** (load + first token) |
| Gemma 3 4B | Q4_K_M | 2765 | 2960 | 3081 | 62.3 | **3.3 s** | **0.7 s** |
| Qwen2.5-Coder 3B | Q8_0 | 3272 | 3424 | 3270 | 44.0 | **2.9 s** | **0.3 s** |
| MiniCPM5 2B | Q8_0 | 4226 | 4338 | 3961 | 67.9 | **2.4 s** | **0.3 s** |

Both time columns are taken after one warm-up token: the first pass of a new process also pays a one-time GPU setup of a few seconds.

**DesireeIA vs llama.cpp on the same laptop** — same GGUF files, same GPU, llama.cpp `bbc3aab` built with CUDA and run through its own
`llama-bench` (`-ngl 99 -fa 1`). Both engines at working temperature, alternated, random tokens; DesireeIA is the mean of two or three
sessions of at least 8 runs before and after llama.cpp, which gets its best result between `-ub 512` and `-ub 2048`. The table lists the tests where
DesireeIA is ahead.

| Model | Test | DesireeIA 0.5.0 | llama.cpp | DesireeIA faster by |
|---|---|---:|---:|---:|
| MiniCPM5 2B Q8_0 | Prefill 8192 | **3961** | 3090 | **+28%** |
| Qwen2.5-Coder 3B Q8_0 | Prefill 8192 | **3270** | 2670 | **+22%** |
| OLMoE 1B-7B Q4_K_M (MoE) | Prefill 2048 | **6042** | 4968 | **+22%** |
| Spark-X2.5 4B Q4_K_M | Prefill 8192 | **2498** | 2062 | **+21%** |
| Spark-X2.5 4B Q4_K_M | Prefill 2048 | **2469** | 2077 | **+19%** |
| Qwen2.5-Coder 3B Q8_0 | Prefill 2048 | **3424** | 2959 | **+16%** |
| Gemma 3 4B Q4_K_M | Prefill 8192 | **3081** | 2673 | **+15%** |
| MiniCPM5 2B Q8_0 | Prefill 2048 | **4338** | 3790 | **+14%** |
| Spark-X2.5 4B Q4_K_M | Prefill 512 | **2334** | 2057 | **+13%** |
| Gemma 3 4B Q4_K_M | Prefill 2048 | **2960** | 2655 | **+11%** |
| Qwen2.5-Coder 3B Q8_0 | Prefill 512 | **3272** | 3040 | **+8%** |
| Gemma 3 4B Q4_K_M | Prefill 512 | **2765** | 2658 | **+4%** |
| OLMoE 1B-7B Q4_K_M (MoE) | Prefill 512 | **4478** | 4328 | **+3%** |

**Writing text, DesireeIA vs llama.cpp** — same setup, both engines alternated on a warm GPU; each figure is the mean of two sessions, and
DesireeIA was ahead in both. "After 2,048 tokens" means with that much context already read. Tokens per second.

| Model | Test | DesireeIA 0.5.0 | llama.cpp | DesireeIA faster by |
|---|---|---:|---:|---:|
| OLMoE 1B-7B Q4_K_M (MoE) | Generation, from the start | **200.7** | 172.1 | **+17%** |
| OLMoE 1B-7B Q4_K_M (MoE) | Generation, after 2,048 tokens | **148** | 131 | **+13%** |
| Spark-X2.5 4B Q4_K_M | Generation, from the start | **59.5** | 54.9 | **+8%** |
| Gemma 3 4B Q4_K_M | Generation, after 2,048 tokens | **58.5** | 54.4 | **+8%** |
| Gemma 3 4B Q4_K_M | Generation, from the start | **62.3** | 58.9 | **+6%** |
| Spark-X2.5 4B Q4_K_M | Generation, after 2,048 tokens | **55.7** | 53.1 | **+5%** |
| MiniCPM5 2B Q8_0 | Generation, after 2,048 tokens | **63.5** | 61.6 | **+3%** |
| MiniCPM5 2B Q8_0 | Generation, from the start | **67.7** | 65.9 | **+3%** |
| Qwen2.5-Coder 3B Q8_0 | Generation, after 2,048 tokens | **48.4** | 47.6 | **+2%** |
| Qwen2.5-Coder 3B Q8_0 | Generation, from the start | **50.5** | 49.7 | **+2%** |

OLMoE, every expert on the GPU: from the start, three alternated runs of 160 tokens (`llama-bench -p 0 -n 160`); after 2,048 tokens, our run
against llama.cpp's best from an earlier session. The table lists the tests
where DesireeIA is ahead.

**DesireeIA vs RustingStrata on the same laptop** — same GGUF file, whole model on the GPU, one engine after the other, 128 tokens written
after each prompt. Tokens per second.

| Model | Test | DesireeIA 0.5.2 | RustingStrata 1.9.5 | DesireeIA faster by |
|---|---|---:|---:|---:|
| Qwen3 4B Q4_K_M | Prefill 512 | **2519** | 1423 | **+77%** |
| Qwen3 4B Q4_K_M | Prefill 2048 | **2563** | 1503 | **+71%** |
| Qwen3 4B Q4_K_M | Generation, after 512 tokens | **60.0** | 45.4 | **+32%** |
| Qwen3 4B Q4_K_M | Generation, after 2,048 tokens | **54.2** | 46.7 | **+16%** |

Measured on 31 December 2026. RustingStrata: the figure its own `bench` command reports for 3 runs (`--backend cuda
--mtp 0 --ctx 4096`), built from source, default settings, without its optional `calibrate` step. DesireeIA: median of 8 runs on random
prompts through the Python package; for writing, only the 4 or 5 runs whose reply did not end early. One model on one machine: other
models and hardware can give different results. RustingStrata is an independent project, not connected with DesireeIA.

**With experts that do not fit on the GPU, and drafting on** — Qwen4 35B-A3B UD-IQ3_XXS, 6 GB of video memory, both engines drafting with the
model's own MTP block, same text, 128 tokens written after each prompt. Mean tokens per second, lowest and highest run in brackets.

| Test | DesireeIA 0.5.3 | RustingStrata 1.9.5 | DesireeIA faster by |
|---|---:|---:|---:|
| Prefill 512 | **721** (695-735) | 493 (452-514) | **+46%** |
| Prefill 2048 | **1083** (1040-1112) | 844 (759-907) | **+28%** |
| Generation, after 512 tokens | **57.2** (52.0-60.2) | 46.1 (41.7-49.1) | **+24%** |
| Generation, after 2,048 tokens | **50.9** (46.1-53.7) | 49.3 (47.0-50.8) | **+3%** |

DesireeIA 0.5.3: 1 January 2027, three series of 3 runs through the Python package with
`set_speculation(15)`; drafting is off unless you ask for it, and without it the same build writes 45.1 and 42.0 tokens per second.
RustingStrata: one series of 3 runs of its own `bench`, 31 December 2026, after its `calibrate` step, which chose one draft per step. After
2,048 tokens the single runs of the two engines overlap, so read that +3% as level or slightly ahead. How much drafting gains depends on the
text: this one is a page of RustingStrata's documentation, and we also used it while tuning DesireeIA.

**Mixture-of-Experts models that do not fit on the GPU** — OLMoE 1B-7B Q4_K_M with only 1.8 GB of VRAM for its experts, the rest in RAM
(`DESIREEIA_EXPERT_VRAM_MB=1800`), writing new text, 160 tokens, greedy, median of five starts on the same laptop:

| OLMoE 1B-7B Q4_K_M, 1.8 GB of experts on the GPU | Before | DesireeIA 0.5.0 | Faster by |
|---|---:|---:|---:|
| Writing new text (tok/s) | 97 | **165** | **+70%** |

The GPU no longer waits for an expert to cross the bus: it picks the experts it holds by itself and starts at once, the CPU computes the ones
that are missing, and those that earn a place in VRAM get there in the background, for the next token.

**Going back to a prompt** (prefix store with room for it — time to the first token of the second visit):

| Model | Prompt | Live session only | Prefix store | Faster by |
|---|---|---:|---:|---:|
| Spark-X2.5 4B | 1,169 tokens | 550 ms | **32 ms** | 17x |
| Spark-X2.5 4B | 7,629 tokens | 3,260 ms | **50 ms** | 65x |
| Gemma 3 4B | 7,629 tokens | 3,008 ms | **50 ms** | 60x |
| Qwen2.5-Coder 3B | 7,629 tokens | 2,428 ms | **57 ms** | 43x |
| MiniCPM5 2B | 7,629 tokens | 2,000 ms | **51 ms** | 39x |

A stored prompt of this length takes up to about 600 MB with these models, so give the store more than that.

**Long contexts** (prefix store off):

| Model | Context | Prefill | Decode |
|---|---:|---:|---:|
| Spark-X2.5 4B | 1,932 tokens | 869 ms (2,220 tok/s) | 53.2 tok/s |
| Spark-X2.5 4B | 7,632 tokens | 3,316 ms (2,300 tok/s) | 48.7 tok/s |
| MiniCPM5 2B | 1,824 tokens | 466 ms (3,920 tok/s) | 60.8 tok/s |
| MiniCPM5 2B | 7,224 tokens | 1,875 ms (3,850 tok/s) | 52.6 tok/s |
| Qwen2.5-Coder 3B | 7,245 tokens | 2,462 ms (2,940 tok/s) | 42.5 tok/s |

**CPU only** (no GPU used — the path every Mac and non-NVIDIA PC takes), 35 seconds of rest between runs:

| Model | Prefill, 500 tokens (tok/s) | Generation (tok/s) |
|---|---:|---:|
| Spark-X2.5 4B Q4_K_M | 134 | 16.5 |
| Gemma 3 4B Q4_K_M | 161 | 17.4 |
| Qwen2.5-Coder 3B Q8_0 | 215 | 11.8 |
| MiniCPM5 2B Q8_0 | 300 | 15.3 |

Output is checked against the previous engine path on every change: the answers either match token for token or differ only where two next
tokens are near-tied. A restored session produces exactly the same answer as a full prefill.

## Rust

The [`desireeia`](https://crates.io/crates/desireeia) crate wraps the whole C interface of the engine: chat and streaming, JSON schema and
tool constraints, session and prefix caches, embeddings, decision models, vision. A complete first program is in
[Quick start](#first-program).

`cargo add desireeia` also downloads the engine for the platform you build for, as a separate crate you never name yourself, and puts it
inside your program:

| Target | Engine crate | GPU |
|---|---|---|
| Windows x64 | [`desireeia-native-win-x64`](https://crates.io/crates/desireeia-native-win-x64) | CUDA |
| Linux x64 | [`desireeia-native-linux-x64`](https://crates.io/crates/desireeia-native-linux-x64) | CUDA |
| Linux x64, AMD GPUs | [`desireeia-native-linux-x64-hip`](https://crates.io/crates/desireeia-native-linux-x64-hip) | ROCm |
| Linux ARM64 | [`desireeia-native-linux-arm64`](https://crates.io/crates/desireeia-native-linux-arm64) | CPU only |

To use an engine you built yourself (or on macOS), leave the bundled one out and say where the library is:

```bash
cargo add desireeia --no-default-features
export DESIREEIA_NATIVE_LIB=/path/to/the/engine/library      # PowerShell: $env:DESIREEIA_NATIVE_LIB = "C:\path\to\DesireeIALocaleEngine.dll"
```

More in the [crate's guide](rust/README.md) and in the [chat example](rust/examples/chat.rs).

## Server (web chat, users, OpenAI-compatible API)

**The server moved from Python to Rust.** `server/` is a single program with the engine inside; the PyPI package
`desireeia-server` is deprecated and gets no further versions. The Python *library* `desireeia` goes on as before.

```sh
npm install -g desireeia-server            # or: cargo install desireeia-server --locked
desireeia-server pull qwen3:4b
desireeia-server                           # open http://127.0.0.1:8080, user admin, password admin (change it soon)
```

- **Chat** with images, documents, web search, sharing between users, in English, Italian, Spanish and French.
- **Administration**: users, API keys with limits, models, logs, live speed, and where the weights are (GPU, RAM, SSD).
- **OpenAI-compatible API** on `/v1`: chat, completions, responses, embeddings, tools, JSON Schema, prompt cache.
- **StabiaIA**, our coding agent, inside the chat: files, edits and commands, each approved by the person.
- **Updates by itself**: server, engine and agent, checked against their digest. It can be turned off.
- **Starts with the machine**: `desireeia-server install`.

### Ports to open

| Port | When |
|---|---|
| **TCP 8080** | always: pages, API and `dev-tuning-engine` share it. `--port` changes it; with `--tls-self-signed` or a certificate it speaks HTTPS |
| TCP 22 (SSH) | only if you administer the machine remotely; DesireeIA does not use it |

The server listens on this computer only until you start it with `--host 0.0.0.0`. Outgoing: TCP 443 to `huggingface.co`,
`crates.io`, `registry.npmjs.org` and the search engine.

### dev-tuning-engine

For the developers of DesireeIA only: a remote channel, with its own user and a random password, to measure the machine and
tune the engine. It never shows chats, users or keys. **It is open by default**; from other computers it answers only over
HTTPS. An administrator closes it in **Engine**, or `--no-dev-tuning-engine` removes it.

It can also restart the engine with other settings and `DESIREEIA_*` variables, dropping them if the server stops twice.
The **shell** of the computer is a separate permission, off by default: only an administrator of that machine turns it on, in
**Engine**, for 8 hours. It runs commands with the rights of the server, so whoever has it can read every file, chats included. On Linux the
service has few rights: installed with `sudo desireeia-server install --root-shell ...` it may use `sudo`, on Windows it already runs as the system.

Everything else is in [`server/README.md`](server/README.md).

## 🤝 Contributors wanted

DesireeIA needs collaborators for its future development. Help is welcome in particular with:

- testing on Linux, ARM64 and macOS;
- hardware backends and CPU kernels (Metal, Vulkan, AVX-512);
- continuous batching and a prefix tree for the prefix store;
- the wrappers (.NET, Python, Rust), documentation and deployment guides.

Open an [issue](https://github.com/francescopaolopassaro/DesireeIA/issues) to say what you would like to work on, or
send a pull request.

## Background

This project started in 2023, out of a simple need: a local inference engine we actually owned, built primarily for the .NET ecosystem and, from the outset, designed to be usable from other technologies too rather than locked into one runtime. Going straight to C++ for the core was a deliberate choice from day one — it's what gives the engine tight control over memory, the best achievable performance on ordinary hardware, and the broadest possible portability across platforms. That decision built on real prior experience with local AI: by that point we'd already evaluated and run thousands of GGUF models from the Hugging Face ecosystem, so the engine's design started from a working understanding of what actually mattered in practice, not from a blank slate.

The project was set aside for a while as other priorities took over, but it came back into focus with the development of a personal AI assistant — Kodinn IA, originally called Offgrid — which needed to run primarily on local models. Development resumed, running alongside the rest of that assistant's libraries rather than as the main focus, until it reached the point of being split out and developed as its own project in the shape it's in today.

## Third-party notices

`src/DesireeIA.LocaleEngine/src/vision/` bundles three single-file public-domain
libraries by Sean Barrett and contributors, unmodified, used as-is for image
decoding/resizing/encoding in the vision pipeline. They retain their own
public-domain declaration and are not covered by this project's license below:

- **stb_image.h** v2.28 — image loader — http://nothings.org/stb
- **stb_image_resize.h** v0.90 — image resizing — Jorge L. Rodriguez (@VinoBS), 2014 — http://github.com/nothings/stb
- **stb_image_write.h** v1.16 — PNG/BMP/TGA/JPEG/HDR writer — Sean Barrett, 2010–2015

## License

DesireeIA is released under the [MIT License](https://github.com/francescopaolopassaro/DesireeIA/blob/master/LICENSE).
Copyright (c) 2026 Passaro Francesco Paolo.
