# DesireeIA server

![DesireeIA server](https://raw.githubusercontent.com/francescopaolopassaro/DesireeIA/master/images/desireeia-server.gif)

Qwen4 35B (28.8 GB of files) on a laptop with a 6 GB NVIDIA RTX 1000 Ada, Core Ultra 7 155H and 32 GB of RAM, 1 January 2027: 52 and 67 tokens per second in the two answers, shown in real time. The speed depends on the text: in the same chat server, other questions ran at 38 to 45.

A private AI server for one computer or a whole office, in a single program: the inference engine, a web chat, users
and keys, administration, and an OpenAI-compatible API. Nothing leaves your network.

It replaces the Python package `desireeia-server`, which is no longer developed.

## Install

With npm, ready made:

```sh
npm install -g desireeia-server
```

With cargo, built on your computer:

```sh
cargo install desireeia-server --locked
```

| System | npm | cargo | Engine included |
|---|---|---|---|
| Windows x64 | yes | yes | CPU, NVIDIA CUDA |
| Linux x64 (glibc 2.35 or later: Ubuntu 22.04, Debian 12) | yes | yes | CPU, NVIDIA CUDA, AMD ROCm 7 |
| Linux arm64 | no | yes | CPU |
| macOS | not yet | server only | no: build the engine from the repository and set `DESIREEIA_NATIVE_LIB` |

## Start

```sh
desireeia-server pull qwen3:4b      # download a model
desireeia-server                    # then open http://127.0.0.1:8080
```

**First sign-in: user `admin`, password `admin`.** The pages show a warning until it is changed: do it before
sharing the server with the office. Password lost: stop the server and run `desireeia-server reset-admin`.

To share it, start it with:

```sh
desireeia-server --host 0.0.0.0 --tls-self-signed
```

Without `--host 0.0.0.0` only this computer reaches it.

To start it with the machine, from an administrator terminal (`sudo` on Linux):

```sh
desireeia-server install --host 0.0.0.0 --tls-self-signed
desireeia-server uninstall
```

Other commands: `run MODEL` (chat in the terminal), `list`, `catalog`, `rm MODEL`, `status`, `update`, `--help`.

## Ports to open

| Port | When | From where |
|---|---|---|
| TCP 8080 | always: web pages, API and `dev-tuning-engine` share it. Change it with `--port` | the computers that use the server |
| TCP 22 (SSH) | only if you administer the machine remotely; DesireeIA does not use it | the administrator |

Nothing else listens on the network. With `--tls-self-signed`, or `--tls-cert` and `--tls-key`, the same port speaks
HTTPS. Do not expose it to the Internet without HTTPS. Outgoing connections, all on TCP 443: `huggingface.co` for the
models, `crates.io` and `registry.npmjs.org` for the updates, and the search engine for web search.

## API

Base URL `http://SERVER:8080/v1`, with a key made by an administrator in **Users and access**. Any OpenAI client works.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="dsr-...")
print(client.chat.completions.create(model="Qwen3-4B-Q4_K_M", messages=[{"role": "user", "content": "Hello"}]))
```

`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`, tools, JSON Schema, streaming,
files, web search (`web_search_options`), and the prompt cache: `prompt_cache_key` in the request, `cached_tokens` in the
answer. Audio needs `--transcribe-command` and `--speech-command`.

## The agent

The **Agent** button of the chat hands the request to StabiaIA: it reads and writes files, runs commands and tests, and
asks before every action that changes something. Each person has a folder of their own; an administrator can also point it
to a project on the server. It runs with the account of the server, so it is off for users until an administrator turns it
on, and `--no-agent` removes it.

## Updates

Once a day the server looks for new versions of itself, of the engine and of StabiaIA, checks their digest, installs them,
and restarts when nobody has used it for five minutes. **Settings** or `--updates auto|notify|off` change this.

## dev-tuning-engine

**Only for the developers of DesireeIA.** A remote channel to measure this machine and tune the engine: hardware, speed of
GPU, RAM and SSD, where the weights are, quantization, engine profile and logs. It never shows chats, users or keys, and
every action is written in the log.

**It is open by default**, at `/dev-tuning-engine` on the same port, with the user `dev-tuning-engine` and a random password
made for each installation, which only an administrator can read, in **Engine**. From other computers it answers only over
HTTPS. Close it in **Engine**, or remove it with `--no-dev-tuning-engine`.

It can also restart the engine with other settings and `DESIREEIA_*` variables, dropping them if the server stops twice.
The **shell** of the computer is a separate permission, off by default: only an administrator of that machine turns it on, in
**Engine**, for 8 hours. It runs commands with the rights of the server, so whoever has it can read every file, chats included. On Linux the
service has few rights: installed with `sudo desireeia-server install --root-shell ...` it may use `sudo`, on Windows it already runs as the system.

## Data

Everything is in `~/.desireeia` (`/var/lib/desireeia` or `C:\ProgramData\DesireeIA` when installed as a service): models,
users, chats, settings. `--data-dir` moves it.

MIT License.
