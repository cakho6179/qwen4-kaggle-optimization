from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import requests


def parse_sse_event(line: str) -> dict[str, Any] | None:
    """Parse one SSE line from a streaming chat response (pure).

    Returns the JSON event for ``data: {...}`` lines; None for [DONE],
    keep-alives, blank lines and malformed JSON.
    """
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None
    payload = stripped[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        event = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return event if isinstance(event, dict) else None


def should_retry_without_stream_options(status_code: int, body_text: str) -> bool:
    """True only when a 400 actually complains about stream_options/include_usage.

    v1 checked ``"stream_options" in body`` on the request we had just built,
    which is always true and retried every 400 blindly.
    """
    return status_code == 400 and ("stream_options" in body_text or "include_usage" in body_text)


def parse_nvidia_smi_csv(text: str) -> list[dict[str, float | int]]:
    """Parse ``nvidia-smi --query-gpu=index,memory.used,utilization.gpu`` CSV (pure)."""
    rows: list[dict[str, float | int]] = []
    for line in text.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            rows.append({"index": int(parts[0]), "memory_mib": float(parts[1]), "util_pct": float(parts[2])})
        except ValueError:
            continue
    return rows


class ResourceMonitor:
    """Samples server RSS and all visible GPU memory/utilization while a request runs."""
    def __init__(self, pid: int | None = None, interval: float = 0.5):
        self.pid = pid
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            import psutil
            proc = psutil.Process(self.pid) if self.pid else None
        except Exception:
            proc = None
        while not self._stop.is_set():
            row: dict[str, Any] = {"time": time.time()}
            if proc:
                try:
                    rss = proc.memory_info().rss
                    for child in proc.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except Exception:
                            pass
                    row["server_rss_gib"] = rss / 1024**3
                except Exception:
                    pass
            try:
                import subprocess
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2,
                )
                for gpu in parse_nvidia_smi_csv(result.stdout):
                    row[f"gpu{gpu['index']}_memory_mib"] = gpu["memory_mib"]
                    row[f"gpu{gpu['index']}_util_pct"] = gpu["util_pct"]
            except Exception:
                pass
            self.samples.append(row)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def summary(self) -> dict[str, float | None]:
        summary: dict[str, float | None] = {}
        keys = sorted({k for s in self.samples for k in s if k != "time"})
        for key in keys:
            vals = [float(s[key]) for s in self.samples if key in s]
            if vals:
                summary[f"peak_{key}"] = max(vals)
                if key.endswith("util_pct"):
                    summary[f"mean_{key}"] = sum(vals) / len(vals)
        return summary


def _tokenize_count(base_url: str, text: str) -> int | None:
    try:
        response = requests.post(f"{base_url}/tokenize", json={"content": text}, timeout=30)
        response.raise_for_status()
        body = response.json()
        tokens = body.get("tokens")
        return len(tokens) if isinstance(tokens, list) else None
    except Exception:
        return None


def stream_chat_benchmark(base_url: str, *, prompt: str, max_new_tokens: int = 128, temperature: float = 0.0, monitor: ResourceMonitor | None = None) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first_token_at: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    response = requests.post(url, json=body, stream=True, timeout=(30, 1200))
    if should_retry_without_stream_options(response.status_code, response.text):
        response.close()
        body.pop("stream_options", None)
        response = requests.post(url, json=body, stream=True, timeout=(30, 1200))
    with response:
        response.raise_for_status()
        for raw in response.iter_lines(decode_unicode=True):
            if not raw:
                continue
            if raw.strip() == "data: [DONE]":
                break
            event = parse_sse_event(raw)
            if event is None:
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices", []):
                content = (choice.get("delta") or {}).get("content")
                if content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunks.append(content)
    end = time.perf_counter()
    output = "".join(chunks)
    ttft = (first_token_at - start) if first_token_at is not None else None
    total_time = end - start
    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    exact_tokens = completion_tokens is not None
    if completion_tokens is None and output:
        completion_tokens = _tokenize_count(base_url.rstrip("/"), output)
        exact_tokens = completion_tokens is not None
    decode_time = (total_time - ttft) if ttft is not None else None
    tps = (completion_tokens / decode_time) if completion_tokens and decode_time and decode_time > 0 else None
    return {
        "prompt": prompt,
        "output_text": output,
        "ttft_s": ttft,
        "wall_time_s": total_time,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_exact": exact_tokens,
        "decode_tokens_per_s": tps,
        "usage": usage,
        **(monitor.summary() if monitor else {}),
    }


def benchmark_repetitions(base_url: str, *, prompt: str, repeats: int = 3, max_new_tokens: int = 128, warmup: int = 2, warmup_tokens: int | None = None, server_pid: int | None = None) -> list[dict[str, Any]]:
    # Two full-length warmups by default: the first generation on a fresh
    # server pays buffer allocation and is not a measurement (Kaggle T4x2
    # prior art measured 0.11 tok/s unwarmed vs ~50 tok/s warmed).
    for _ in range(warmup):
        stream_chat_benchmark(base_url, prompt=prompt, max_new_tokens=warmup_tokens or max_new_tokens)
    results = []
    for run_idx in range(repeats):
        with ResourceMonitor(pid=server_pid) as monitor:
            result = stream_chat_benchmark(base_url, prompt=prompt, max_new_tokens=max_new_tokens, monitor=monitor)
        result["repeat"] = run_idx + 1
        results.append(result)
    return results


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
