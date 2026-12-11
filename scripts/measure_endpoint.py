#!/usr/bin/env python3
"""Measure a live Qwen4 Kaggle endpoint: 3 streaming runs + 1 non-stream timings call.

Usage:
  python scripts/measure_endpoint.py --base-url https://<tunnel>.trycloudflare.com/v1 --key sk-...
"""
import argparse
import json
import time

import requests

PROMPT = ("Write a 200-word explanation of how mixture-of-experts routing works. "
          "Be concise and do not use a list.")
CODE_PROMPT = ("Write a Python function merge_intervals(intervals) that merges overlapping "
               "intervals: signature, docstring, implementation and three assertions.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    h = {"Authorization": f"Bearer {args.key}"}
    mid = requests.get(base + "/models", headers=h, timeout=60).json()["data"][0]["id"]
    print("model:", mid[:80])
    for i in range(args.runs):
        body = {"model": mid, "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 0.0, "max_tokens": args.max_tokens,
                "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False}
        t0 = time.perf_counter()
        first = last = None
        usage = {}
        r = requests.post(base + "/chat/completions", json=body, headers=h, stream=True, timeout=(30, 600))
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            p = raw[5:].strip()
            if p == "[DONE]":
                break
            try:
                ev = json.loads(p)
            except Exception:
                continue
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
        end = time.perf_counter()
        ct = usage.get("completion_tokens")
        span = (last - first) if first and last else None
        ttft = f"{first-t0:.2f}s" if first else "n/a (no chunks - slot busy or error)"
        print(f"stream run{i+1}: ttft={ttft} wall={end-t0:.2f}s completion={ct} "
              f"tps={(ct / span if ct and span else None)}")
    body = {"model": mid, "messages": [{"role": "user", "content": CODE_PROMPT}],
            "temperature": 0, "max_tokens": 192, "stream": False, "cache_prompt": False}
    t0 = time.perf_counter()
    d = requests.post(base + "/chat/completions", json=body, headers=h, timeout=600).json()
    print("nonstream wall=%.1fs" % (time.perf_counter() - t0), "timings=", d.get("timings"))


if __name__ == "__main__":
    main()
