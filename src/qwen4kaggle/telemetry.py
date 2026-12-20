"""Thread-safe inference telemetry and Prometheus exposition (stdlib only)."""
from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable


def percentiles(values: Iterable[float], qs: tuple[float, ...] = (0.5, 0.95, 0.99)) -> dict[str, float | None]:
    """Compute linear-interpolated quantiles (pure helper reused by benchmarks and telemetry)."""
    xs = sorted(float(v) for v in values if v is not None and not math.isnan(float(v)))
    if not xs:
        return {f"p{int(round(q * 100))}": None for q in qs}
    n = len(xs)
    out: dict[str, float | None] = {}
    for q in qs:
        pos = max(0.0, min(1.0, q)) * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        val = xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
        out[f"p{int(round(q * 100))}"] = round(val, 6)
    return out


def _prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", " ").replace('"', '\\"')


class InferenceMetrics:
    """In-memory metrics collector with bounded latency windows and optional JSONL event log."""

    def __init__(self, *, window_size: int = 2048, log_path: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._requests: Counter[tuple[str, str]] = Counter()
        self._errors: Counter[tuple[str, str]] = Counter()
        self._completion_tokens: Counter[str] = Counter()
        self._prompt_tokens: Counter[str] = Counter()
        self._inflight = 0
        self._backend_up: dict[str, int] = {}
        self._ttft: deque[float] = deque(maxlen=window_size)
        self._tpot: deque[float] = deque(maxlen=window_size)
        self._duration: deque[float] = deque(maxlen=window_size)
        self._log_path = Path(log_path) if log_path else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def set_backend_up(self, backend: str, up: bool) -> None:
        with self._lock:
            self._backend_up[backend] = 1 if up else 0

    def enter_request(self) -> None:
        with self._lock:
            self._inflight += 1

    def leave_request(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)

    def record_request(
        self,
        *,
        backend: str,
        status: int,
        duration_s: float,
        ttft_s: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        error_kind: str | None = None,
    ) -> None:
        """Record one completed (or failed) inference request without storing prompts or secrets."""
        tpot_s: float | None = None
        if completion_tokens and completion_tokens > 0 and ttft_s is not None and duration_s > ttft_s:
            tpot_s = (duration_s - ttft_s) / completion_tokens
        with self._lock:
            self._requests[(backend, str(status))] += 1
            if error_kind:
                self._errors[(backend, error_kind)] += 1
            if prompt_tokens and prompt_tokens > 0:
                self._prompt_tokens[backend] += int(prompt_tokens)
            if completion_tokens and completion_tokens > 0:
                self._completion_tokens[backend] += int(completion_tokens)
            self._duration.append(float(duration_s))
            if ttft_s is not None:
                self._ttft.append(float(ttft_s))
            if tpot_s is not None:
                self._tpot.append(float(tpot_s))
        if self._log_path is not None:
            event: dict[str, Any] = {
                "ts": round(time.time(), 3),
                "backend": backend,
                "status": status,
                "duration_s": round(duration_s, 4),
                "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
                "tpot_s": round(tpot_s, 6) if tpot_s is not None else None,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "error_kind": error_kind,
            }
            try:
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            except OSError:
                pass

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_s": round(time.time() - self._started_at, 2),
                "inflight": self._inflight,
                "backend_up": dict(self._backend_up),
                "requests_total": sum(self._requests.values()),
                "errors_total": sum(self._errors.values()),
                "prompt_tokens_total": sum(self._prompt_tokens.values()),
                "completion_tokens_total": sum(self._completion_tokens.values()),
                "ttft_s": percentiles(self._ttft),
                "tpot_s": percentiles(self._tpot),
                "duration_s": percentiles(self._duration),
            }

    def render_prometheus(self) -> str:
        """Render current counters, gauges, and rolling quantiles in Prometheus text format."""
        lines: list[str] = []
        with self._lock:
            uptime = max(0.0, time.time() - self._started_at)
            lines += [
                "# HELP qwen4_gateway_uptime_seconds Gateway process uptime in seconds.",
                "# TYPE qwen4_gateway_uptime_seconds gauge",
                f"qwen4_gateway_uptime_seconds {uptime:.2f}",
                "# HELP qwen4_inflight_requests Currently executing requests.",
                "# TYPE qwen4_inflight_requests gauge",
                f"qwen4_inflight_requests {self._inflight}",
                "# HELP qwen4_backend_up Upstream circuit availability (1=up, 0=open).",
                "# TYPE qwen4_backend_up gauge",
            ]
            for name, val in sorted(self._backend_up.items()):
                lines.append(f'qwen4_backend_up{{backend="{_prom_label(name)}"}} {val}')

            lines += [
                "# HELP qwen4_requests_total Total proxied inference requests.",
                "# TYPE qwen4_requests_total counter",
            ]
            for (backend, status), count in sorted(self._requests.items()):
                lines.append(
                    f'qwen4_requests_total{{backend="{_prom_label(backend)}",status="{_prom_label(status)}"}} {count}'
                )

            lines += [
                "# HELP qwen4_errors_total Total upstream errors by kind.",
                "# TYPE qwen4_errors_total counter",
            ]
            for (backend, kind), count in sorted(self._errors.items()):
                lines.append(
                    f'qwen4_errors_total{{backend="{_prom_label(backend)}",kind="{_prom_label(kind)}"}} {count}'
                )

            lines += [
                "# HELP qwen4_prompt_tokens_total Total prompt tokens reported by upstream usage.",
                "# TYPE qwen4_prompt_tokens_total counter",
            ]
            for backend, count in sorted(self._prompt_tokens.items()):
                lines.append(f'qwen4_prompt_tokens_total{{backend="{_prom_label(backend)}"}} {count}')

            lines += [
                "# HELP qwen4_tokens_generated_total Total completion tokens generated.",
                "# TYPE qwen4_tokens_generated_total counter",
            ]
            for backend, count in sorted(self._completion_tokens.items()):
                lines.append(f'qwen4_tokens_generated_total{{backend="{_prom_label(backend)}"}} {count}')

            for metric_name, help_text, buf in (
                ("qwen4_ttft_seconds", "Rolling time-to-first-token quantiles in seconds.", self._ttft),
                ("qwen4_tpot_seconds", "Rolling time-per-output-token quantiles in seconds.", self._tpot),
                ("qwen4_request_duration_seconds", "Rolling end-to-end request latency quantiles in seconds.", self._duration),
            ):
                lines += [f"# HELP {metric_name} {help_text}", f"# TYPE {metric_name} summary"]
                qs = percentiles(buf, (0.5, 0.95, 0.99))
                for q_label, q_val in (("0.5", qs["p50"]), ("0.95", qs["p95"]), ("0.99", qs["p99"])):
                    if q_val is not None:
                        lines.append(f'{metric_name}{{quantile="{q_label}"}} {q_val:.6f}')
                lines.append(f"{metric_name}_sum {sum(buf):.6f}")
                lines.append(f"{metric_name}_count {len(buf)}")
        return "\n".join(lines) + "\n"
