#!/usr/bin/env python3
"""Measure a live Qwen4 OpenAI-compatible endpoint: TTFT, TPOT, ITL quantiles, and TPS.

Reuses qwen4kaggle.benchmark.parse_sse_event and qwen4kaggle.telemetry.percentiles.

Usage:
  python scripts/measure_endpoint.py --base-url https://<tunnel>/v1 --key sk-... --runs 3 \
      --label b13146-tensor-mtp2 --json-out benchmarks/runs/latest.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

# Allow running directly from a checkout without editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from qwen4kaggle.benchmark import parse_sse_event  # noqa: E402
from qwen4kaggle.telemetry import percentiles  # noqa: E402

PROMPTS = {
    "prose": (
        "Write a 200-word explanation of how mixture-of-experts routing works. "
        "Be concise and do not use a list."
    ),
    "code": (
        "Write a Python function merge_intervals(intervals) that merges overlapping "
        "intervals: signature, docstring, implementation and three assertions."
    ),
}


def run_stream_once(
    base: str,
    headers: dict[str, str],
    model_id: str,
    prompt: str,
    max_tokens: int,
) -> dict:
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    first = prev = last = None
    itls_ms: list[float] = []
    usage: dict = {}
    with requests.post(base + "/chat/completions", json=body, headers=headers, stream=True, timeout=(30, 600)) as r:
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
                    elif prev is not None:
                        itls_ms.append((now - prev) * 1000.0)
                    prev = last = now
    end = time.perf_counter()
    ct = usage.get("completion_tokens")
    pt = usage.get("prompt_tokens")
    span = (last - first) if first and last and last > first else None
    tps = (ct / span) if ct and span else None
    tpot_ms = (span * 1000.0 / ct) if ct and span else None
    return {
        "ttft_s": round(first - t0, 4) if first else None,
        "wall_s": round(end - t0, 4),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "decode_tps": round(tps, 2) if tps is not None else None,
        "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
        "itl_ms": percentiles(itls_ms),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt-mode", choices=sorted(PROMPTS), default="prose")
    ap.add_argument("--label", default="default", help="configuration label saved in JSON output")
    ap.add_argument("--json-out", default=None, help="optional path to write structured JSON results")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.key}"}
    model_id = requests.get(base + "/models", headers=headers, timeout=60).json()["data"][0]["id"]
    print(f"model={model_id[:80]} label={args.label} prompt_mode={args.prompt_mode}")

    prompt = PROMPTS[args.prompt_mode]
    for w in range(args.warmup):
        run_stream_once(base, headers, model_id, prompt, min(64, args.max_tokens))
        print(f"warmup {w + 1}/{args.warmup} done")

    runs = []
    for i in range(args.runs):
        row = run_stream_once(base, headers, model_id, prompt, args.max_tokens)
        row["run"] = i + 1
        runs.append(row)
        print(
            f"stream run{i + 1}: ttft={row['ttft_s']}s wall={row['wall_s']}s "
            f"completion={row['completion_tokens']} tps={row['decode_tps']} "
            f"tpot={row['tpot_ms']}ms itl_p95={row['itl_ms']['p95']}ms"
        )

    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": PROMPTS["code"]}],
        "temperature": 0,
        "max_tokens": 192,
        "stream": False,
        "cache_prompt": False,
    }
    t0 = time.perf_counter()
    nonstream = requests.post(base + "/chat/completions", json=body, headers=headers, timeout=600).json()
    nonstream_wall = round(time.perf_counter() - t0, 3)
    timings = nonstream.get("timings")
    print(f"nonstream wall={nonstream_wall}s timings={timings}")

    summary = {
        "label": args.label,
        "model": model_id,
        "prompt_mode": args.prompt_mode,
        "max_tokens": args.max_tokens,
        "runs": runs,
        "ttft_s": percentiles([r["ttft_s"] for r in runs if r["ttft_s"] is not None]),
        "decode_tps": percentiles([r["decode_tps"] for r in runs if r["decode_tps"] is not None]),
        "tpot_ms": percentiles([r["tpot_ms"] for r in runs if r["tpot_ms"] is not None]),
        "nonstream_wall_s": nonstream_wall,
        "server_timings": timings,
    }
    print(
        f"SUMMARY label={args.label} tps_p50={summary['decode_tps']['p50']} "
        f"ttft_p50={summary['ttft_s']['p50']}s ttft_p95={summary['ttft_s']['p95']}s "
        f"tpot_p50={summary['tpot_ms']['p50']}ms"
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
