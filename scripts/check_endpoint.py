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
        state = json.loads(Path(args.state).read_text())
        key = key or state["api_key"]
        if not base:
            sys.exit("No --base-url given and the state file does not store one; "
                     "copy the endpoint from the READY banner / `launch.py status`.")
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
