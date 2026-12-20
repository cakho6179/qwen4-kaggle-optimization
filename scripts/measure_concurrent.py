#!/usr/bin/env python3
"""Measure aggregate throughput with N concurrent streaming requests.

Reuses qwen4kaggle.benchmark.parse_sse_event and qwen4kaggle.telemetry.percentiles.

Usage:
  python scripts/measure_concurrent.py --base-url https://<tunnel>/v1 --key sk-... --streams 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import requests

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qwen4kaggle.benchmark import parse_sse_event  # noqa: E402
from qwen4kaggle.telemetry import percentiles  # noqa: E402

PROMPT = (
    "Write a 200-word explanation of how mixture-of-experts routing works. "
    "Be concise and do not use a list."
)


def one_stream(idx: int, base: str, headers: dict[str, str], model_id: str, max_tokens: int) -> dict:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    first = last = None
    usage: dict = {}
    with requests.post(base + "/chat/completions", json=body, headers=headers, stream=True, timeout=(30, 900)) as r:
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            event = parse_sse_event(raw)
            if event is None:
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for ch in event.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
    end = time.perf_counter()
    ct = usage.get("completion_tokens") or 0
    span = (last - first) if first and last and last > first else None
    tps = (ct / span) if ct and span else None
    tpot_ms = (span * 1000.0 / ct) if ct and span else None
    return {
        "stream": idx,
        "ttft_s": round(first - t0, 4) if first else None,
        "wall_s": round(end - t0, 4),
        "completion_tokens": ct,
        "tps": round(tps, 2) if tps is not None else None,
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--json-out", default=None, help="optional path to write structured JSON results")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.key}"}
    model_id = requests.get(base + "/models", headers=headers, timeout=60).json()["data"][0]["id"]
    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.streams) as ex:
        futs = [ex.submit(one_stream, i, base, headers, model_id, args.max_tokens) for i in range(args.streams)]
        rows = [f.result() for f in futs]
    wall = time.perf_counter() - t_start
    total = sum(r["completion_tokens"] for r in rows)
    agg_tps = round(total / wall, 2) if wall > 0 else None
    for r in rows:
        print(
            f"stream{r['stream']}: ttft={r['ttft_s']}s wall={r['wall_s']}s "
            f"completion={r['completion_tokens']} tps={r['tps']} tpot={r['tpot_ms']}ms"
        )
    print(f"AGGREGATE streams={args.streams} total_tokens={total} wall={wall:.2f}s aggregate_tps={agg_tps}")
    if args.json_out:
        out = {
            "model": model_id,
            "streams": args.streams,
            "max_tokens": args.max_tokens,
            "total_tokens": total,
            "wall_s": round(wall, 4),
            "aggregate_tps": agg_tps,
            "ttft_s": percentiles([r["ttft_s"] for r in rows if r["ttft_s"] is not None]),
            "rows": rows,
        }
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
