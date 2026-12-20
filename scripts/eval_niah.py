#!/usr/bin/env python3
"""Needle-in-a-Haystack (NIAH) long-context recall + latency gate for Qwen4 endpoints.

Pairs speed measurements with factual long-context recall verification so KV-cache
quantization (f16 vs q8_0 vs q4_0) and weight quantization choices are never made blind.

Usage:
  python scripts/eval_niah.py --base-url https://<tunnel>/v1 --key sk-... \
      --lengths 4096,32768,61440,131072,196608 --depths 0.1,0.5,0.9 \
      --json-out benchmarks/runs/niah.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import requests

_FILLER_SENTENCES = (
    "Regional transit planners reviewed quarterly maintenance budgets and station lighting schedules.",
    "Botanical gardens cataloged perennial specimens after autumn rainfall shifted seasonal bloom windows.",
    "Coastal observatories calibrated tide gauges alongside routine buoy telemetry inspections.",
    "Municipal archivists digitized ledger volumes using flatbed scanners and checksum manifests.",
    "Independent bakeries adjusted sourdough fermentation curves as ambient kitchen humidity declined.",
    "Geodesy teams compared satellite altimetry passes against ground benchmark monuments.",
    "Library volunteers repaired cloth bindings and reorganized cartographic drawers by latitude.",
    "Hydrology engineers modeled snowpack runoff across tributary basins prior to spring thaw.",
)


def build_needle_prompt(target_tokens: int, depth: float, seed: int = 42) -> tuple[str, str]:
    """Build a deterministic NIAH prompt (~4 chars/token) containing one unique sentinel."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if not 0.0 <= depth <= 1.0:
        raise ValueError("depth must be within [0.0, 1.0]")
    rng = random.Random(f"{seed}:{target_tokens}:{depth:.3f}")
    sentinel = f"PASSKEY-{rng.randint(100000, 999999)}-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
    needle = f"RECORD NOTE: The archived verification code for this document is {sentinel}. Keep it confidential."
    target_chars = max(512, int(target_tokens * 4.0))
    chunks: list[str] = []
    char_count = 0
    while char_count < target_chars:
        sent = rng.choice(_FILLER_SENTENCES)
        chunks.append(sent)
        char_count += len(sent) + 1
    insert_at = max(0, min(len(chunks), int(len(chunks) * depth)))
    chunks.insert(insert_at, needle)
    body = " ".join(chunks)
    prompt = (
        f"{body}\n\n"
        "Question: What is the exact archived verification code mentioned in the text above? "
        "Reply with ONLY the code."
    )
    return prompt, sentinel


def check_recall(reply_text: str, sentinel: str) -> bool:
    """Case-sensitive exact substring check for the injected sentinel."""
    return sentinel in (reply_text or "")


def summarize_niah(rows: list[dict]) -> dict:
    total = len(rows)
    passed = sum(1 for r in rows if r.get("passed"))
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--lengths", default="4096,32768,61440", help="comma-separated approx prompt token budgets")
    ap.add_argument("--depths", default="0.1,0.5,0.9", help="comma-separated relative insertion depths in [0,1]")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--label", default="default")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]
    base = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.key}"}
    model_id = requests.get(base + "/models", headers=headers, timeout=60).json()["data"][0]["id"]

    rows: list[dict] = []
    for length in lengths:
        for depth in depths:
            prompt, sentinel = build_needle_prompt(length, depth, seed=args.seed)
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": False,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t0 = time.perf_counter()
            resp = requests.post(base + "/chat/completions", json=payload, headers=headers, timeout=1800)
            wall = round(time.perf_counter() - t0, 2)
            resp.raise_for_status()
            data = resp.json()
            text = ""
            choices = data.get("choices") or []
            if choices:
                text = (choices[0].get("message") or {}).get("content") or ""
            timings = data.get("timings") or {}
            ok = check_recall(text, sentinel)
            row = {
                "target_tokens": length,
                "depth": depth,
                "actual_prompt_tokens": timings.get("prompt_n") or (data.get("usage") or {}).get("prompt_tokens"),
                "passed": ok,
                "wall_s": wall,
                "prompt_tps": timings.get("prompt_per_second"),
                "decode_tps": timings.get("predicted_per_second"),
                "reply_preview": text.strip()[:80],
            }
            rows.append(row)
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] len~{length} depth={depth:.1f} actual_tok={row['actual_prompt_tokens']} "
                f"pp={row['prompt_tps']} tg={row['decode_tps']} wall={wall}s"
            )

    summary = {"label": args.label, "model": model_id, "seed": args.seed, **summarize_niah(rows)}
    print(f"NIAH SUMMARY label={args.label} passed={summary['passed']}/{summary['total']} ({summary['pass_rate']*100:.1f}%)")
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
