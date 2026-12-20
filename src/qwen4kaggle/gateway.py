"""Resilient OpenAI-compatible inference gateway with circuit breaker and Prometheus /metrics."""
from __future__ import annotations

import hmac
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .benchmark import parse_sse_event
from .telemetry import InferenceMetrics

_RETRYABLE_STATUS = {502, 503, 504}


@dataclass
class UpstreamTarget:
    name: str
    base_url: str
    api_key: str = ""
    model: str = ""
    failure_threshold: int = 3
    recovery_timeout_s: float = 30.0
    _failures: int = field(default=0, init=False, repr=False)
    _opened_at: float | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def normalized_base(self) -> str:
        base = self.base_url.rstrip("/")
        return base if base.endswith("/v1") else base + "/v1"

    def state(self, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if now - self._opened_at >= self.recovery_timeout_s:
                return "half_open"
            return "open"

    def allow_request(self, now: float | None = None) -> bool:
        return self.state(now) != "open"

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self, now: float | None = None) -> str:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._failures += 1
            if self._failures >= max(1, self.failure_threshold):
                self._opened_at = now
                return "open"
            return "closed"

    def public_status(self) -> dict[str, Any]:
        st = self.state()
        with self._lock:
            return {
                "name": self.name,
                "base_url": self.normalized_base,
                "model": self.model or "(auto)",
                "circuit_state": st,
                "consecutive_failures": self._failures,
            }


def parse_upstream_spec(spec: str, *, default_key: str = "", idx: int = 1) -> UpstreamTarget:
    """Parse ``[name=]https://host/v1`` into an UpstreamTarget."""
    raw = spec.strip()
    if "=" in raw and not raw.startswith(("http://", "https://")):
        name, url = raw.split("=", 1)
    else:
        name, url = f"upstream-{idx}", raw
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Upstream URL must start with http:// or https://: {url!r}")
    return UpstreamTarget(name=name.strip() or f"upstream-{idx}", base_url=url, api_key=default_key)


class GatewayRouter:
    """Selects eligible upstreams honoring circuit-breaker state and updates metrics."""

    def __init__(self, upstreams: list[UpstreamTarget], metrics: InferenceMetrics | None = None) -> None:
        if not upstreams:
            raise ValueError("GatewayRouter requires at least one upstream")
        self.upstreams = list(upstreams)
        self.metrics = metrics or InferenceMetrics()
        for up in self.upstreams:
            self.metrics.set_backend_up(up.name, True)

    def candidates(self) -> list[UpstreamTarget]:
        alive = [u for u in self.upstreams if u.allow_request()]
        return alive if alive else list(self.upstreams)  # fallback probe avoids total blackout

    def mark_success(self, upstream: UpstreamTarget) -> None:
        upstream.record_success()
        self.metrics.set_backend_up(upstream.name, True)

    def mark_failure(self, upstream: UpstreamTarget) -> None:
        state = upstream.record_failure()
        self.metrics.set_backend_up(upstream.name, state != "open")

    def health_payload(self) -> dict[str, Any]:
        statuses = [u.public_status() for u in self.upstreams]
        healthy = any(s["circuit_state"] != "open" for s in statuses)
        return {
            "status": "ok" if healthy else "degraded",
            "upstreams": statuses,
            "metrics": self.metrics.snapshot(),
        }


def _check_bearer(auth_header: str, expected_key: str) -> bool:
    if not expected_key:
        return True
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        return False
    return hmac.compare_digest(auth_header[len(prefix):], expected_key)


def _extract_stream_metrics(raw_line: str) -> tuple[bool, int | None, int | None]:
    """Return (has_token, prompt_tokens, completion_tokens) for one SSE line."""
    event = parse_sse_event(raw_line)
    if event is None:
        return False, None, None
    usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
    prompt_t = usage.get("prompt_tokens")
    comp_t = usage.get("completion_tokens")
    has_tok = False
    for ch in event.get("choices") or []:
        if isinstance(ch, dict):
            delta = ch.get("delta") or {}
            if isinstance(delta, dict) and (delta.get("content") or delta.get("reasoning_content")):
                has_tok = True
                break
    return has_tok, prompt_t, comp_t


def make_gateway_handler(
    router: GatewayRouter,
    *,
    api_key: str = "",
    upstream_timeout_s: float = 300.0,
):
    """Create a ThreadingHTTPServer handler exposing /healthz, /metrics, and /v1/* proxy."""

    class GatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _authorized(self) -> bool:
            if _check_bearer(self.headers.get("Authorization", ""), api_key):
                return True
            self._send_json(401, {"error": {"message": "unauthorized", "type": "auth_error"}})
            return False

        def _proxy(self, method: str) -> None:
            if not self._authorized():
                return
            length = int(self.headers.get("Content-Length") or 0)
            req_body = self.rfile.read(length) if length > 0 else None
            rel_path = self.path
            if rel_path != "/v1" and not rel_path.startswith("/v1/"):
                self._send_json(404, {"error": {"message": f"unknown path: {rel_path}"}})
                return
            suffix = rel_path[3:] or "/"
            is_stream = False
            if req_body:
                try:
                    parsed = json.loads(req_body.decode("utf-8"))
                    is_stream = bool(isinstance(parsed, dict) and parsed.get("stream"))
                except (ValueError, UnicodeDecodeError):
                    pass

            t0 = time.perf_counter()
            router.metrics.enter_request()
            last_error = "no upstream available"
            last_status = 502
            try:
                for upstream in router.candidates():
                    target_url = upstream.normalized_base + suffix
                    headers = {"Accept": "text/event-stream" if is_stream else "application/json"}
                    if req_body is not None:
                        headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
                    if upstream.api_key:
                        headers["Authorization"] = f"Bearer {upstream.api_key}"
                    req = urllib.request.Request(target_url, data=req_body, headers=headers, method=method)
                    try:
                        resp = urllib.request.urlopen(req, timeout=upstream_timeout_s)
                    except urllib.error.HTTPError as err:
                        err_body = err.read()
                        if err.code in _RETRYABLE_STATUS:
                            router.mark_failure(upstream)
                            router.metrics.record_request(
                                backend=upstream.name,
                                status=err.code,
                                duration_s=time.perf_counter() - t0,
                                error_kind=f"http_{err.code}",
                            )
                            last_status = err.code
                            last_error = f"{upstream.name} returned HTTP {err.code}"
                            continue
                        router.mark_success(upstream)
                        router.metrics.record_request(
                            backend=upstream.name,
                            status=err.code,
                            duration_s=time.perf_counter() - t0,
                            error_kind="client_error" if err.code < 500 else f"http_{err.code}",
                        )
                        ctype = err.headers.get("Content-Type", "application/json")
                        self._send_bytes(err.code, err_body, ctype)
                        return
                    except (urllib.error.URLError, TimeoutError, OSError) as err:
                        router.mark_failure(upstream)
                        router.metrics.record_request(
                            backend=upstream.name,
                            status=502,
                            duration_s=time.perf_counter() - t0,
                            error_kind=type(err).__name__,
                        )
                        last_status = 502
                        last_error = f"{upstream.name}: {type(err).__name__}"
                        continue

                    with resp:
                        ctype = resp.headers.get("Content-Type", "application/json")
                        if is_stream or "text/event-stream" in ctype:
                            self.send_response(resp.status)
                            self.send_header("Content-Type", ctype)
                            self.send_header("Cache-Control", "no-cache")
                            self.send_header("X-Qwen4-Backend", upstream.name)
                            self.end_headers()
                            ttft_s: float | None = None
                            prompt_t: int | None = None
                            comp_t: int | None = None
                            for raw in resp:
                                self.wfile.write(raw)
                                self.wfile.flush()
                                has_tok, p_tok, c_tok = _extract_stream_metrics(raw.decode("utf-8", errors="replace"))
                                if has_tok and ttft_s is None:
                                    ttft_s = time.perf_counter() - t0
                                if p_tok is not None:
                                    prompt_t = int(p_tok)
                                if c_tok is not None:
                                    comp_t = int(c_tok)
                            router.mark_success(upstream)
                            router.metrics.record_request(
                                backend=upstream.name,
                                status=resp.status,
                                duration_s=time.perf_counter() - t0,
                                ttft_s=ttft_s,
                                prompt_tokens=prompt_t,
                                completion_tokens=comp_t,
                            )
                            return

                        data = resp.read()
                        prompt_t = comp_t = None
                        try:
                            obj = json.loads(data.decode("utf-8"))
                            usage = obj.get("usage") if isinstance(obj, dict) else None
                            if isinstance(usage, dict):
                                prompt_t = usage.get("prompt_tokens")
                                comp_t = usage.get("completion_tokens")
                        except (ValueError, UnicodeDecodeError):
                            pass
                        router.mark_success(upstream)
                        router.metrics.record_request(
                            backend=upstream.name,
                            status=resp.status,
                            duration_s=time.perf_counter() - t0,
                            prompt_tokens=prompt_t,
                            completion_tokens=comp_t,
                        )
                        self.send_response(resp.status)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("X-Qwen4-Backend", upstream.name)
                        self.end_headers()
                        self.wfile.write(data)
                        return

                self._send_json(last_status, {"error": {"message": last_error, "type": "bad_gateway"}})
            finally:
                router.metrics.leave_request()

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/healthz":
                payload = router.health_payload()
                code = 200 if payload["status"] == "ok" else 503
                self._send_json(code, payload)
                return
            if self.path == "/metrics":
                body = router.metrics.render_prometheus().encode("utf-8")
                self._send_bytes(200, body, "text/plain; version=0.0.4; charset=utf-8")
                return
            self._proxy("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._proxy("POST")

    return GatewayHandler


def create_gateway_server(
    upstreams: list[UpstreamTarget],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    api_key: str = "",
    metrics_log: str | Path | None = None,
    upstream_timeout_s: float = 300.0,
) -> tuple[ThreadingHTTPServer, GatewayRouter]:
    """Build a configured gateway server and router without starting the event loop."""
    metrics = InferenceMetrics(log_path=metrics_log)
    router = GatewayRouter(upstreams, metrics=metrics)
    handler = make_gateway_handler(router, api_key=api_key, upstream_timeout_s=upstream_timeout_s)
    server = ThreadingHTTPServer((host, port), handler)
    return server, router
