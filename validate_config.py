#!/usr/bin/env python3
"""Validate your NVIDIA NIM API key and model before wiring into Home Assistant.

Usage::

    cp config.example.py config.py   # then edit config.py
    python3 validate_config.py

Checks that the API key is accepted, lists the chat models visible to
your account, warns if the configured model is missing, and sends a tiny
test completion. Uses only the Python standard library.
"""

import json
import sys
import urllib.error
import urllib.request

try:
    from config import BASE_URL, MODEL, NVIDIA_API_KEY, TIMEOUT
except ImportError:
    sys.exit("config.py not found — copy config.example.py to config.py first.")

# Model id substrings that suggest a non-chat model
# (mirrors the filtering used by the integration's config flow).
NON_CHAT_HINTS = (
    "embed",
    "rerank",
    "ranking",
    "asr",
    "tts",
    "speech",
    "transcri",
    "whisper",
    "parakeet",
    "magpie",
    "chatterbox",
    "riva",
    "ocr",
    "guard",
    "moderation",
    "safety",
    "nemoretriever",
    "diffusion",
    "image",
    "video",
    "pose",
    "lipsync",
    "body",
    "clip",
)


def main() -> None:
    """Run the validation."""
    base_url = BASE_URL.rstrip("/")
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
    }

    # 1. List models — validates authentication and connectivity.
    print(f"Listing models at {base_url} ...")
    request = urllib.request.Request(f"{base_url}/models", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            sys.exit(
                f"FAILED: authentication rejected (HTTP {err.code}). "
                "Check NVIDIA_API_KEY in config.py."
            )
        sys.exit(f"FAILED: HTTP {err.code} listing models: {err}")
    except urllib.error.URLError as err:
        sys.exit(f"FAILED: cannot reach {base_url}: {err.reason}")

    id_set = {str(m.get("id", "")) for m in payload.get("data", [])}
    id_set.discard("")
    ids = sorted(id_set)
    if not ids:
        sys.exit("FAILED: the catalog returned no models — is BASE_URL correct?")

    chat_ids = [
        model_id
        for model_id in ids
        if not any(hint in model_id.lower() for hint in NON_CHAT_HINTS)
    ]
    print(
        f"OK: catalog reachable — {len(ids)} models visible "
        f"({len(chat_ids)} look like chat models)."
    )
    print(
        "(Note: some catalogs list models without validating the key — "
        "the test completion below is the real auth check.)"
    )

    # 2. Check the configured model exists.
    model = MODEL
    if model not in ids:
        print(f"WARNING: configured model {model!r} is not in your catalog.")
        print("Chat models include:")
        for model_id in chat_ids[:15]:
            print(f"  - {model_id}")
        if len(chat_ids) > 15:
            print(f"  ... and {len(chat_ids) - 15} more")
        sys.exit("Set MODEL in config.py to one of the above and re-run.")

    # 3. Send a tiny test completion.
    print(f"Sending a test completion to {model} ...")
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            sys.exit(
                f"FAILED: authentication rejected (HTTP {err.code}) on the "
                "test completion — your API key is invalid or lacks access "
                "to this model. Check NVIDIA_API_KEY in config.py."
            )
        if err.code == 429:
            sys.exit(
                "FAILED: rate limited (HTTP 429) — the key works, retry in a minute."
            )
        sys.exit(f"FAILED: HTTP {err.code} from chat completions: {err}")
    except urllib.error.URLError as err:
        sys.exit(f"FAILED: chat completion request failed: {err.reason}")

    try:
        reply = payload["choices"][0]["message"]["content"]
    except KeyError, IndexError:
        sys.exit(f"FAILED: unexpected response shape: {json.dumps(payload)[:200]}")

    if reply:
        print(f"OK: model replied: {reply.strip()!r}")
    else:
        print(
            "OK: request succeeded (empty text reply — reasoning models "
            "can spend their first tokens on <arg_key> blocks)."
        )
    print(
        "Key and model verified — your NVIDIA NIM setup is ready for "
        "the Home Assistant integration."
    )


if __name__ == "__main__":
    main()
