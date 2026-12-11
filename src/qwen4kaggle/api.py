from __future__ import annotations

import json
import re
import secrets
import time
import urllib.request
import uuid
from typing import Any

import requests

# Public-API serving helpers, modelled on kaggle-tpu-lab
# (qwen38-27b/kernel/serve_qwen38.py + launch.py): generate a per-run API key,
# publish phase events to a random ntfy topic, open a Cloudflare quick tunnel
# to the local llama-server, and print a READY banner with endpoint + key.
# Improvement over the reference: the ready event does NOT carry the API key
# (the launcher that generated it already holds it in its state file), so the
# ntfy topic never leaks the secret.

CLOUDFLARED_LATEST_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TUNNEL_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def generate_api_key(prefix: str = "sk-") -> str:
    return prefix + secrets.token_hex(16)


def make_ntfy_topic(prefix: str = "q4k-") -> str:
    return prefix + uuid.uuid4().hex[:20]


def auth_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def parse_tunnel_url(line: str) -> str | None:
    match = TUNNEL_URL_RE.search(line)
    return match.group(0).rstrip("/") if match else None


def cloudflared_release_url(asset: str = "cloudflared-linux-amd64") -> str:
    return f"https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}"


def tunnel_command(cloudflared: str, port: int, *, protocol: str = "http2") -> list[str]:
    """cloudflared quick-tunnel command. http2 is the default because QUIC
    frequently fails to obtain an address from Kaggle GPU sessions
    (jaykayelo/qwen4-35b-a3b-free-gpu); pass protocol='quic' to override."""
    return [str(cloudflared), "tunnel", "--url", f"http://127.0.0.1:{port}",
            "--no-autoupdate", "--protocol", protocol]


def format_event_log(phase: str, extra: dict[str, Any] | None = None) -> str:
    suffix = f" {json.dumps(extra, ensure_ascii=False)}" if extra else ""
    return f"PHASE {phase}{suffix}"


def publish_event(topic: str, phase: str, *, timeout: int = 10, **extra: Any) -> bool:
    """Publish one progress event to ntfy.sh/<topic>; never raises."""
    print(format_event_log(phase, extra), flush=True)
    if not topic:
        return False
    try:
        body = {"topic": topic, "title": f"qwen4-kaggle {phase}",
                "message": json.dumps({"phase": phase, **extra})}
        req = urllib.request.Request("https://ntfy.sh", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=timeout)
        return True
    except Exception as exc:  # progress publishing must never kill serving
        print(f"(ntfy publish failed: {exc})", flush=True)
        return False


def parse_ntfy_lines(lines) -> list[tuple[int, dict[str, Any]]]:
    events: list[tuple[int, dict[str, Any]]] = []
    for line in lines:
        try:
            entry = json.loads(line)
        except Exception:
            continue
        if entry.get("event") != "message":
            continue
        try:
            events.append((int(entry["time"]), json.loads(entry.get("message", "{}"))))
        except Exception:
            continue
    return events


def read_events(topic: str, since: int, *, timeout: int = 15) -> list[tuple[int, dict[str, Any]]]:
    if not topic:
        return []
    try:
        with urllib.request.urlopen(f"https://ntfy.sh/{topic}/json?poll=1&since={since}", timeout=timeout) as r:
            body = r.read().decode()
    except Exception:
        return []
    return parse_ntfy_lines(body.splitlines())


def endpoint_record(base_url: str, api_key: str, model: str, context_size: int,
                    config_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    base = base_url.rstrip("/")
    api_base = base if base.endswith("/v1") else base + "/v1"
    return {"base_url": base, "api_base": api_base, "api_key": api_key,
            "model": model, "context_size": context_size,
            "config": config_summary or {}}


def banner_text(record: dict[str, Any]) -> str:
    api_base = record["api_base"]
    return "\n".join([
        "=" * 70,
        "  READY - the server is live",
        f"  ENDPOINT : {api_base}",
        f"  API KEY  : {record['api_key']}",
        f"  MODEL    : {record['model']}   (context: {record.get('context_size', '?')})",
        "=" * 70,
        "Try it:",
        f"  curl {api_base}/chat/completions \\",
        f"    -H 'Authorization: Bearer {record['api_key']}' -H 'Content-Type: application/json' \\",
        "    -d '{\"model\": \"" + record["model"] + "\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello!\"}]}'",
        "",
    ])


def check_endpoint(api_base: str, api_key: str, model: str, *, prompt: str = "Hello! Reply with just OK.",
                   max_tokens: int = 32, timeout: float = 120.0) -> dict[str, Any]:
    """Smoke-test a (possibly public) endpoint: /v1/models + one tiny chat call."""
    base = api_base.rstrip("/")
    headers = auth_headers(api_key)
    start = time.perf_counter()
    models_resp = requests.get(base + "/models", headers=headers, timeout=timeout)
    models_resp.raise_for_status()
    model_ids = [m.get("id") for m in models_resp.json().get("data", []) if isinstance(m, dict)]
    chat_resp = requests.post(
        base + "/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.0, "max_tokens": max_tokens},
        headers=headers, timeout=timeout)
    chat_resp.raise_for_status()
    choices = chat_resp.json().get("choices", [])
    text = ""
    if choices:
        text = (choices[0].get("message") or {}).get("content") or ""
    return {"ok": True, "models": model_ids, "sample_text": text,
            "elapsed_s": round(time.perf_counter() - start, 3)}
