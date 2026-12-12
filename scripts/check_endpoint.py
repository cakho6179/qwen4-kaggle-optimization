#!/usr/bin/env python3
"""Smoke-test a live Qwen4 Kaggle endpoint from your own machine (stdlib only).

Reads base URL + API key from the launcher state file (~/.qwen4-kaggle.json,
written by `python launch.py serve`), or takes --base-url/--key/--model.
Exercises GET /v1/models and one tiny chat completion, like the kernel self-test
but through the public tunnel.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


def call(method, url, key, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def load_state(state_path: Path) -> dict:
    """State from the given file; if it has no endpoint/key, fall back to the
    newest per-account state file beside it (~/.qwen4-kaggle-<acc>.json)."""
    def read(p: Path) -> dict:
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    cfg = read(state_path)
    if cfg.get("endpoint") and cfg.get("api_key"):
        return cfg
    try:
        cands = sorted(state_path.parent.glob(".qwen4-kaggle*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        cands = []
    for cand in cands:
        if cand != state_path:
            alt = read(cand)
            if alt.get("endpoint") and alt.get("api_key"):
                return alt
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", help="API base, e.g. https://abc.trycloudflare.com/v1")
    ap.add_argument("--key", help="API key")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--state", default=str(Path.home() / ".qwen4-kaggle.json"))
    ap.add_argument("--prompt", default="Hello! Reply with just OK.")
    args = ap.parse_args()

    base, key, model = args.base_url, args.key, args.model
    if not base or not key:
        state = load_state(Path(args.state))
        key = key or state.get("api_key", "")
        base = base or state.get("endpoint", "")
        model = state.get("model") or model
        if not base or not key:
            sys.exit("No endpoint/API key found: pass --base-url https://<tunnel>/v1 --key sk-..., "
                     "or run `python launch.py serve` and refresh state with `python launch.py status` first.")
    base = base.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"

    t0 = time.time()
    models = call("GET", base + "/models", key)
    ids = [m.get("id") for m in models.get("data", [])]
    print(f"models: {ids}")
    payload = {"model": model, "messages": [{"role": "user", "content": args.prompt}],
               "temperature": 0.0, "max_tokens": 32}
    reply = call("POST", base + "/chat/completions", key, payload)
    choices = reply.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") if choices else "") or ""
    print(f"reply ({time.time() - t0:.1f}s): {text.strip()!r}")
    print("OK" if text.strip() else "EMPTY REPLY - check server log via `launch.py status`")


if __name__ == "__main__":
    main()
