#!/usr/bin/env python3
"""Measure aggregate throughput with N concurrent streaming requests.

Usage:
  python scripts/measure_concurrent.py --base-url https://<tunnel>/v1 --key sk-... --streams 2
Prints per-stream TPS and aggregate (total completion tokens / concurrent wall time).
"""
import argparse
import concurrent.futures
import json
import time

import requests

PROMPT = ("Write a 200-word explanation of how mixture-of-experts routing works. "
          "Be concise and do not use a list.")


def one_stream(idx, base, headers, model_id, max_tokens):
    body = {"model": model_id, "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0.0, "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False}
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    r = requests.post(base + "/chat/completions", json=body, headers=headers, stream=True, timeout=(30, 900))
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
    ct = usage.get("completion_tokens") or 0
    span = (last - first) if first and last else None
    return {"stream": idx, "ttft_s": (first - t0) if first else None, "wall_s": end - t0,
            "completion_tokens": ct, "tps": (ct / span if ct and span else None)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.key}"}
    model_id = requests.get(base + "/models", headers=headers, timeout=60).json()["data"][0]["id"]
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.streams) as ex:
        futs = [ex.submit(one_stream, i, base, headers, model_id, args.max_tokens)
                for i in range(args.streams)]
        rows = [f.result() for f in futs]
    wall = time.perf_counter() - t_start
    total = sum(r["completion_tokens"] for r in rows)
    for r in rows:
        print(f"stream{r['stream']}: ttft={r['ttft_s']} wall={r['wall_s']:.2f}s "
              f"completion={r['completion_tokens']} tps={r['tps']}")
    print(f"AGGREGATE streams={args.streams} total_tokens={total} wall={wall:.2f}s "
          f"aggregate_tps={total / wall if wall else None}")


if __name__ == "__main__":
    main()
