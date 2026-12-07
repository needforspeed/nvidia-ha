# NVIDIA NIM for Home Assistant

[![HACS Custom](https://img.shields.io/badge/HACS-Custom-41BDF5.svg)](https://github.com/hacs/integration)
[![Home Assistant](https://img.shields.io/badge/Home%20Assistant-2026.12%2B-41BDF5)](https://www.home-assistant.io/)

Turn NVIDIA's **free** NIM API ([build.nvidia.com](https://build.nvidia.com)) into a
first-class Home Assistant voice assistant: a fully-featured **Assist conversation
agent** with smart-home control, streaming responses, vision input, and tool calling.

## Why this integration?

Home Assistant's built-in OpenAI integration only talks to the official OpenAI
endpoint — repeated requests to support custom base URLs were declined upstream
(see [home-assistant/core#137087](https://github.com/home-assistant/core/issues/137087)),
and the built-in integration has since moved to OpenAI's proprietary Responses API,
which third-party services don't implement.

NVIDIA NIM speaks the OpenAI **Chat Completions** protocol at
`https://integrate.api.nvidia.com/v1` (free tier, no credit card, Nemotron / Llama /
Qwen / Mistral and more). This integration implements that protocol directly on
Home Assistant's current conversation APIs.

## Features

- **UI setup** — paste your `nvapi-` key and pick a model from a live dropdown of
  your catalog (fetched via `GET /v1/models`; free text works too)
- **Full Assist control** — the model can control your home through HA's LLM API
  (same mechanism as the core OpenAI/Ollama agents), toggleable per agent
- **Streaming** — voice pipelines can start speaking before the answer completes
- **Vision** — image attachments are sent to vision-capable models as data URLs
- **Self-hosted NIM** — point the base URL at your own GPU box instead of the cloud
- **Tunable** — model, instructions (Jinja template), max tokens, temperature,
  top-p, request timeout; add the integration multiple times for multiple agents

## Requirements

| | |
|---|---|
| Home Assistant | 2026.12 or newer |
| NVIDIA account | Free — no credit card required |
| API key | [build.nvidia.com/settings](https://build.nvidia.com/settings) (starts with `nvapi-`) |
| Model | Any chat model from your catalog; **function calling** required for device control |

## Getting an API key

1. Sign in at [build.nvidia.com](https://build.nvidia.com) with a free NVIDIA
   account (GitHub or Google sign-in works)
2. Go to [build.nvidia.com/settings](https://build.nvidia.com/settings) →
   **Generate API Key** (also reachable from any model page via *Get API Key*)
3. Copy the key — it starts with `nvapi-` and is only shown once, so store it
   somewhere safe (a password manager works well)

The key is tied to your NVIDIA account, and the free trial tier is
rate-limited to roughly **40 requests/minute**.

### Verify your key before wiring into HA (optional)

The repository ships a standalone validator that uses only the Python
standard library — no packages to install:

```bash
cp config.example.py config.py   # then edit config.py and paste your key
python3 validate_config.py
```

`config.example.py` lists every field with comments (`NVIDIA_API_KEY`,
`BASE_URL`, `MODEL`, `TIMEOUT`). The validator then:

1. Checks the key is accepted against `GET /v1/models`
2. Lists the chat models visible to your account
3. Warns if your configured `MODEL` is not in the catalog
4. Sends a tiny test completion to confirm end-to-end

Your real key goes in `config.py`, which is git-ignored — never commit it or
paste it into `config.example.py`. Once the validator passes, paste the same
key into the Home Assistant setup dialog (step 2 below); the integration
itself is configured entirely through the UI and does not read this file.

## Installation

### HACS (custom repository)

1. Install [HACS](https://hacs.xyz) if you haven't (works on Docker installs too)
2. HACS → ⋮ → **Custom repositories**
3. Paste this repository's URL, set category to **Integration**
4. Download **NVIDIA NIM Conversation**, then restart Home Assistant

Installing via HACS (rather than copying files by hand) gives you **versioned
updates**: new GitHub releases of this repo show up as an update in
Settings → HACS, with the version listed in the release notes.

### Manual

Copy `custom_components/nvidia_nim/` into your Home Assistant configuration
directory and restart:

```bash
cp -r custom_components/nvidia_nim /path/to/ha-config/custom_components/
```

## Setup

1. **Settings → Devices & Services → Add Integration** → search for **NVIDIA NIM**
2. Paste your API key. The base URL defaults to NVIDIA's hosted catalog — change it
   for a self-hosted NIM (e.g. `http://gpu-box:8000/v1`)
3. Pick a model from the dropdown (you can change it later in the integration options)
4. **Settings → Voice Assistants** → edit your assistant → **Conversation agent** →
   select the NVIDIA NIM entity

### Recommended models

| Model | Best for |
|---|---|
| `nvidia/nemotron-3.5-lightning-30b-a3b` | Default — fast MoE, built for agentic/tool-calling work |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | Strongest reasoning + tools + vision |
| `nvidia/nemotron-3.5-bolt-e4b` | Compact and efficient |

Model availability on the free catalog changes over time — the setup
dropdown shows what your account can actually see, and the built-in
`validate_config.py` script lists them too.

For smart-home control, keep **Control Home Assistant** enabled in the integration's
*Configure* dialog (it defaults to the `Assist` LLM API), and expose the entities you
want controllable under **Settings → Voice assistants → Expose**.

## Options

Open the integration's **Configure** dialog:

| Option | Default | Notes |
|---|---|---|
| Model | `nvidia/nemotron-3.5-lightning-30b-a3b` | Any chat model id from the catalog |
| Instructions | HA default Assist prompt | Template-aware (Jinja), same as core agents |
| Control Home Assistant | `Assist` API on | Empty = chat-only agent |
| Max tokens | 1024 | Response length cap |
| Temperature | 0.3 | Lower = more deterministic tool calls |
| Top P | 1.0 | Nucleus sampling cutoff |
| Timeout | 30 s | Per-request timeout |

You can add the integration multiple times with the same key to run several agents
(e.g. a Nemotron agent for control, a small Llama for chat).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Rate limited by NVIDIA NIM` | Free tier allows ~40 requests/min; the agent makes at most 5 model calls per message with tools enabled. Wait a moment or pick a lighter model. |
| Model doesn't control devices | Use a function-calling model (Nemotron, Llama-3.x-instruct), keep **Control Home Assistant** set, and expose the target entities to Assist |
| `Invalid authentication` | Regenerate the key at [build.nvidia.com/settings](https://build.nvidia.com/settings) |
| Enable debug logging | Add `custom_components.nvidia_nim: debug` to your logger configuration |

## How it works & maintenance

- A `ConversationEntity` implementing `_async_handle_message`, delegating conversation
  history, system-prompt building, and tool execution to HA's `ChatLog`
  (`async_provide_llm_data`, `async_add_delta_content_stream`,
  `async_get_result_from_chat_log`)
- The OpenAI Python SDK pointed at the NVIDIA base URL, with a requirement floor
  matching core 2026.12 (`openai>=3.26.0`, as hassfest requires for packages HA
  depends on) so pip never fights core's own dependency
- No private/internal HA imports — only documented public APIs

This keeps the maintenance surface small: when HA evolves its conversation internals,
updates are typically small ports of a single file (deprecations in HA's chat-log
APIs warn in the logs long before anything breaks).

## Development

The toolchain is managed with [uv](https://docs.astral.sh/uv/), which pins
the Python version Home Assistant 2026.12 runs on (3.14.2) — independent of
whatever `python3` is on your system.

```bash
uv sync                        # .venv with Python 3.14.2 + dev dependencies
uv run ruff format .           # format
uv run ruff check .            # lint
uv run mypy custom_components validate_config.py
uv run pytest                  # 12 unit/integration tests
```

To try the integration against a local Home Assistant config:

```bash
ln -s "$(pwd)/custom_components/nvidia_nim" /path/to/ha-config/custom_components/nvidia_nim
```

CI (`.github/workflows/ci.yml`) runs ruff, pytest, and HA's own **hassfest**
manifest validation on every push.

Notes for contributors:

- Built and verified against **Home Assistant 2026.12.0**
- Tests run on `pytest-homeassistant-custom-component` **0.13.375**
  (targets HA 2026.10.4 — the newest harness release at the time of writing).
  When a harness release for a newer HA ships, bump the pin in
  `pyproject.toml` and drop the `type: ignore[arg-type]` comments guarding
  the httpx→httpx2 helper change.
- Runtime dependencies are deliberately *not* declared in `pyproject.toml`:
  the integration's `openai>=3.26.0` requirement lives in `manifest.json`
  and is installed by Home Assistant itself.
- This repository uses git's **SHA-256 object format** (`git init
  --object-format=sha256`); clone with git ≥ 2.29

## License

[AGPL-3.0](LICENSE) — strong copyleft: anyone who redistributes the code **or
runs a modified version as a network service** must share their source under
the same license. The NVIDIA logo/brand is not used in the integration
itself; the bundled icon is a neutral placeholder.
