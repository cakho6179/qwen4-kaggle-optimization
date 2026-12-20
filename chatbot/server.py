#!/usr/bin/env python3
"""Local web chatbot with a basic agentic tool loop (stdlib only).

The API key stays server-side; the model can call calculator / current_time /
fetch_url tools executed locally. Personal-local use only (fetch_url runs on
this machine). Configuration via flags, env vars, or ~/.qwen4-kaggle.json.
"""
from __future__ import annotations

import argparse
import ast
import ipaddress
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression (numbers, + - * / // % ** and parentheses).",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. 123*456"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "current_time",
        "description": "Get the current local date and time (ISO format).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "fetch_url",
        "description": "Fetch a public http(s) URL and return its text content (truncated).",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "http(s) URL to fetch"}},
            "required": ["url"]}}},
]

SYSTEM_PROMPT = (
    "You are a helpful assistant running on a local Qwen4 model. "
    "Use the available tools when arithmetic, the current time, or web content is needed. "
    "Answer concisely in the user's language."
)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARY = (ast.UAdd, ast.USub)


def eval_calculator(expression: str) -> str:
    """Evaluate a pure arithmetic expression via AST whitelist (no eval())."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        return f"error: cannot parse expression ({e})"

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric constants are allowed")
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINOPS):
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError("exponent too large")
            ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                   ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
                   ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
                   ast.Pow: lambda a, b: a ** b}
            return ops[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, _ALLOWED_UNARY):
            value = walk(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        raise ValueError(f"disallowed expression element: {type(node).__name__}")

    try:
        result = walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError) as e:
        return f"error: {e}"
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return str(result)


ALLOW_PRIVATE_FETCH = False


def _is_public_ip(ip_str: str) -> bool:
    """True only for globally routable unicast IP addresses (SSRF guard)."""
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_global and not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_fetch_url(url: str, *, allow_private: bool | None = None) -> tuple[bool, str]:
    """Validate an http(s) URL before fetching to block SSRF to internal networks."""
    if allow_private is None:
        allow_private = ALLOW_PRIVATE_FETCH
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False, "only http:// and https:// URLs are allowed"
    if not parsed.hostname:
        return False, "URL is missing a hostname"
    if parsed.username or parsed.password:
        return False, "URLs with embedded credentials are not allowed"
    if allow_private:
        return True, ""
    host = parsed.hostname.strip("[]")
    try:
        # Handle literal IPs directly (including integer/hex forms rejected below).
        ipaddress.ip_address(host)
        if not _is_public_ip(host):
            return False, f"blocked non-public IP address ({host})"
        return True, ""
    except ValueError:
        pass
    if host.lower() in ("localhost", "metadata.google.internal"):
        return False, f"blocked internal hostname ({host})"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   type=socket.SOCK_STREAM)
    except OSError as e:
        return False, f"cannot resolve host {host!r} ({type(e).__name__}: {e})"
    if not infos:
        return False, f"host {host!r} resolved to no addresses"
    for info in infos:
        ip_str = info[4][0]
        if not _is_public_ip(ip_str):
            return False, f"blocked non-public destination IP ({ip_str}) for {host}"
    return True, ""


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        ok, reason = validate_fetch_url(newurl)
        if not ok:
            raise urllib.error.URLError(f"redirect blocked: {reason}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def run_tool(name: str, arguments: dict) -> str:
    """Execute one local tool call; always returns text (errors as text)."""
    arguments = arguments or {}
    if name == "calculator":
        return eval_calculator(str(arguments.get("expression", "")))
    if name == "current_time":
        return datetime.now().astimezone().isoformat(timespec="seconds")
    if name == "fetch_url":
        url = str(arguments.get("url", "")).strip()
        ok, reason = validate_fetch_url(url)
        if not ok:
            return f"error: {reason}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qwen4-chatbot/1.0"})
            opener = urllib.request.build_opener(_SafeRedirectHandler())
            with opener.open(req, timeout=15) as resp:
                raw = resp.read(200_000)
            return raw.decode("utf-8", errors="replace")[:8000]
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return f"error: fetch failed ({type(e).__name__}: {e})"
    return f"error: unknown tool {name!r}"


class Upstream:
    def __init__(self, base_url: str, api_key: str, model: str = ""):
        self.base = base_url.rstrip("/")
        self.key = api_key
        self.model = model

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        return h

    def resolve_model(self) -> str:
        if self.model:
            return self.model
        req = urllib.request.Request(self.base + "/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        ids = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
        if not ids:
            raise RuntimeError("upstream /models returned no models")
        self.model = ids[0]
        return self.model

    def chat_once(self, messages, use_tools: bool, temperature: float, max_tokens: int) -> dict:
        body = {"model": self.resolve_model(), "messages": messages,
                "temperature": temperature}
        if max_tokens and max_tokens > 0:
            body["max_tokens"] = max_tokens  # 0/None = no per-round limit (model/context bound)
        if use_tools:
            body["tools"] = TOOLS
            body["tool_choice"] = "auto"
        req = urllib.request.Request(self.base + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=self._headers())
        with urllib.request.urlopen(req, timeout=1800) as resp:
            return json.loads(resp.read().decode())

    def chat_stream(self, messages, use_tools: bool, temperature: float, max_tokens: int):
        """Stream one completion; yields {"type": "delta", "text": ...} chunks
        and a final {"type": "final", "content", "tool_calls", "finish_reason",
        "usage"} event. Streaming matters beyond liveness: through a tunnel a
        long non-streamed reply dies with a proxy timeout (HTTP 524)."""
        body = {"model": self.resolve_model(), "messages": messages,
                "temperature": temperature, "stream": True,
                "stream_options": {"include_usage": True}}
        if max_tokens and max_tokens > 0:
            body["max_tokens"] = max_tokens
        if use_tools:
            body["tools"] = TOOLS
            body["tool_choice"] = "auto"
        req = urllib.request.Request(self.base + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=self._headers())
        content_parts = []
        tool_map = {}
        finish_reason = None
        usage = {}
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                for ch in ev.get("choices", []) or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    text = delta.get("content") or ""
                    if text:
                        content_parts.append(text)
                        yield {"type": "delta", "text": text}
                    for tc in delta.get("tool_calls") or []:
                        slot = tool_map.setdefault(
                            tc.get("index", 0),
                            {"id": "", "type": "function",
                             "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
        yield {"type": "final", "content": "".join(content_parts),
               "tool_calls": [tool_map[k] for k in sorted(tool_map)],
               "finish_reason": finish_reason, "usage": usage}


CONTINUE_PROMPT = ("Continue exactly where you left off, without repeating anything "
                   "and without commentary. Output only the continuation.")


def _stream_round(upstream, history, use_tools, temperature, max_tokens):
    """Yield delta/final events for one model round. Falls back to the
    non-streaming chat_once for upstreams without chat_stream."""
    streamer = getattr(upstream, "chat_stream", None)
    if streamer is not None:
        yield from streamer(history, use_tools, temperature, max_tokens)
        return
    resp = upstream.chat_once(history, use_tools, temperature, max_tokens)
    choices = resp.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    yield {"type": "final", "content": msg.get("content") or "",
           "tool_calls": msg.get("tool_calls") or [],
           "finish_reason": choices[0].get("finish_reason") if choices else None,
           "usage": resp.get("usage") or {}}


def agentic_loop(upstream: Upstream, messages, *, use_tools=True, temperature=0.7,
                 max_tokens=16384, max_rounds=5, max_continuations=None, emit):
    """Run model/tool rounds; emit(event_dict) streams progress to the client.

    Output is not artificially capped: each round may emit up to max_tokens
    (0 = no per-round limit) and a reply cut off by that limit
    (finish_reason == "length", common for long code) is automatically
    continued until the model finishes — bounded only by the model context
    — unless max_continuations is set explicitly. The only safeguards are
    stopping after repeated empty continuations or an upstream failure
    mid-reply, both keeping the text already emitted."""
    history = [{"role": "system", "content": SYSTEM_PROMPT}] + list(messages)
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    tool_rounds = 0
    continuations = 0
    empty_streak = 0
    emitted_content = False

    def _finish_truncated(note):
        emit({"type": "delta", "text": note})
        emit({"type": "done", "usage": usage_total, "finish_reason": "length"})

    while True:
        content = ""
        tool_calls = []
        finish_reason = None
        try:
            for ev in _stream_round(upstream, history, use_tools, temperature, max_tokens):
                if ev.get("type") == "delta":
                    text = ev.get("text") or ""
                    if text:
                        content += text
                        emitted_content = True
                        emit({"type": "delta", "text": text})
                elif ev.get("type") == "final":
                    finish_reason = ev.get("finish_reason")
                    tool_calls = ev.get("tool_calls") or []
                    usage = ev.get("usage") or {}
                    for k in usage_total:
                        if isinstance(usage.get(k), int):
                            usage_total[k] += usage[k]
                    if not content and ev.get("content"):
                        content = ev["content"]
                        emitted_content = True
                        emit({"type": "delta", "text": content})
        except Exception:
            if not emitted_content:
                raise
            _finish_truncated("\n\n…(stopped: model/context limit reached)…")
            return
        if finish_reason is None and not content and not tool_calls:
            emit({"type": "error", "message": "upstream returned no choices"})
            return
        if tool_calls and use_tools:
            tool_rounds += 1
            if tool_rounds > max_rounds:
                emit({"type": "error",
                      "message": f"stopped after {max_rounds} tool rounds without a final answer"})
                return
            history.append({"role": "assistant", "content": content or None, "tool_calls": tool_calls})
            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name", "")
                try:
                    arguments = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                result = run_tool(name, arguments)
                emit({"type": "tool", "name": name, "args": arguments, "result": result[:500]})
                history.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
            continue
        if finish_reason == "length":
            empty_streak = empty_streak + 1 if not content else 0
            capped = max_continuations is not None and continuations >= max_continuations
            if not capped and empty_streak < 3:
                continuations += 1
                history.append({"role": "assistant", "content": content})
                history.append({"role": "user", "content": CONTINUE_PROMPT})
                continue
            _finish_truncated("\n\n…(truncated: output limit reached — ask me to continue)…")
            return
        emit({"type": "done", "usage": usage_total, "finish_reason": finish_reason})
        return


INDEX_HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>Qwen4 Chat (Kaggle)</title>
<style>
 body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;display:flex;flex-direction:column;height:100vh}
 header{padding:10px 16px;background:#1b1b1b;border-bottom:1px solid #333;font-size:14px}
 #log{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px}
 .msg{max-width:80%;padding:10px 14px;border-radius:12px;white-space:pre-wrap;line-height:1.45}
 .user{background:#2456a6;align-self:flex-end}.bot{background:#262626;align-self:flex-start}
 .tool{background:#3a331f;color:#e8d9a0;font-size:12px;align-self:flex-start;font-family:monospace}
 form{display:flex;gap:8px;padding:12px;background:#1b1b1b}
 textarea{flex:1;background:#000;color:#eee;border:1px solid #444;border-radius:8px;padding:10px;resize:none;height:44px}
 button{background:#2456a6;color:#fff;border:0;border-radius:8px;padding:0 18px;cursor:pointer}
 label{font-size:13px;display:flex;align-items:center;gap:4px}
</style>
<header><b>Qwen4 Chat</b> <span id="model"></span></header>
<div id="log"></div>
<form id="f">
 <label><input type="checkbox" id="tools" checked> tools</label>
 <textarea id="inp" placeholder="Type a message... (Enter to send)"></textarea>
 <button type="submit">Send</button>
</form>
<script>
const log=document.getElementById('log'), form=document.getElementById('f'),
      inp=document.getElementById('inp'), tools=document.getElementById('tools');
let history=[];
function add(cls,text){const d=document.createElement('div');d.className='msg '+cls;d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}
form.addEventListener('submit',async e=>{
  e.preventDefault();
  const text=inp.value.trim(); if(!text) return;
  inp.value=''; add('user',text); history.push({role:'user',content:text});
  const bot=add('bot','');
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:history,tools_enabled:tools.checked})});
    const reader=r.body.getReader(), dec=new TextDecoder(); let buf='',full='';
    while(true){
      const {done,value}=await reader.read(); if(done) break;
      buf+=dec.decode(value,{stream:true});
      let i; while((i=buf.indexOf('\n\n'))>=0){
        const line=buf.slice(0,i).trim(); buf=buf.slice(i+2);
        if(!line.startsWith('data:')) continue;
        const ev=JSON.parse(line.slice(5));
        if(ev.type==='delta'){full+=ev.text;bot.textContent=full;}
        else if(ev.type==='tool'){add('tool',ev.name+'('+JSON.stringify(ev.args)+') -> '+String(ev.result).slice(0,300));}
        else if(ev.type==='error'){bot.textContent='Error: '+ev.message;}
        else if(ev.type==='done'){history.push({role:'assistant',content:full});}
      }
      log.scrollTop=log.scrollHeight;
    }
  }catch(err){bot.textContent='Error: '+err;}
});
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit();}});
fetch('/healthz').then(r=>r.json()).then(j=>{document.getElementById('model').textContent=j.model||j.upstream;});
</script>
"""


def make_handler(upstream: Upstream, use_tools_default: bool = True, log_dir=None, default_max_tokens=16384):
    log_fh = None
    log_path = None
    lock = threading.Lock()
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"chatbot-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)

    def _log(record):
        if log_fh is None:
            return
        entry = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"), **record}
        with lock:
            log_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _proxy(self, method):
            """OpenAI-compatible /v1 passthrough to the current tunnel upstream.

            This is what makes a fixed hostname (e.g. a DuckDNS name pointed
            at this machine via router port-forward) stable across restarts:
            the tunnel URL rotates underneath, clients always call this
            host. The pinned API key is required at this door and replaced
            with the upstream key; bodies are streamed, never logged."""
            if upstream.key and self.headers.get("Authorization") != f"Bearer {upstream.key}":
                self._send(401, json.dumps({"error": {"message": "invalid api key",
                                                      "type": "invalid_request_error"}}))
                return
            path = self.path.split("?", 1)[0]
            query = ("?" + self.path.split("?", 1)[1]) if "?" in self.path else ""
            suffix = path[3:] if path.startswith("/v1") else path
            base = upstream.base.rstrip("/")
            target = base + suffix + query if base.endswith("/v1") else base + path + query
            body = None
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
            headers = {"Authorization": f"Bearer {upstream.key}" if upstream.key else "",
                       "Content-Type": self.headers.get("Content-Type", "application/json")}
            if self.headers.get("Accept"):
                headers["Accept"] = self.headers["Accept"]
            req = urllib.request.Request(target, data=body, method=method, headers=headers)
            try:
                resp = urllib.request.urlopen(req, timeout=1800)
            except urllib.error.HTTPError as e:
                data = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                _log({"type": "proxy", "method": method, "path": path, "status": e.code})
                return
            except Exception as e:
                self._send(502, json.dumps({"error": {"message": f"upstream unreachable: {type(e).__name__}",
                                                      "type": "upstream_error"}}))
                return
            with resp:
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                if resp.headers.get("Content-Length"):
                    self.send_header("Content-Length", resp.headers["Content-Length"])
                self.end_headers()
                _log({"type": "proxy", "method": method, "path": path, "status": resp.status})
                try:
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_GET(self):
            if self.path == "/":
                self._send(200, INDEX_HTML, "text/html; charset=utf-8")
            elif self.path == "/healthz":
                self._send(200, json.dumps({"ok": True, "upstream": upstream.base, "model": upstream.model}))
            elif self.path.split("?", 1)[0].startswith("/v1"):
                self._proxy("GET")
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if self.path.split("?", 1)[0].startswith("/v1"):
                self._proxy("POST")
                return
            if self.path != "/api/chat":
                self._send(404, json.dumps({"error": "not found"}))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode() or "{}")
            except Exception as e:
                self._send(400, json.dumps({"error": f"bad request: {e}"}))
                return
            messages = payload.get("messages") or []
            if not isinstance(messages, list) or not messages:
                self._send(400, json.dumps({"error": "messages must be a non-empty list"}))
                return
            use_tools = bool(payload.get("tools_enabled", use_tools_default))
            _log({"type": "user", "messages": messages, "tools_enabled": use_tools})

            def emit(event):
                _log({"type": "event", "event": event})
                line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                self.wfile.write(line.encode())
                self.wfile.flush()

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                agentic_loop(upstream, messages, use_tools=use_tools,
                             temperature=float(payload.get("temperature", 0.7)),
                             max_tokens=int(payload.get("max_tokens", default_max_tokens) or 0),
                             emit=emit)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                _log({"type": "error_traceback", "traceback": tb})
                print(tb, flush=True)
                emit({"type": "error", "message": f"{type(e).__name__}: {e}"})

    Handler.log_path = log_path
    Handler.log_fh = log_fh
    return Handler


def load_state_config(state_path: Path) -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text())
        except Exception:
            return {}
    return {}


def find_state_config(state_path: Path):
    """State config plus the file it came from. Falls back to the newest
    per-account state file (~/.qwen4-kaggle-<acc>.json) with an endpoint when
    the default file has none (e.g. after `serve --acc acc3`)."""
    state_path = Path(state_path)
    primary = load_state_config(state_path)
    if primary.get("endpoint"):
        return primary, state_path
    try:
        cands = sorted(state_path.parent.glob(".qwen4-kaggle*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        cands = []
    for cand in cands:
        if cand == state_path:
            continue
        cfg = load_state_config(cand)
        if cfg.get("endpoint"):
            return cfg, cand
    return primary, state_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", default=os.environ.get("QWEN4_API_BASE", ""))
    ap.add_argument("--key", default=os.environ.get("QWEN4_API_KEY", ""))
    ap.add_argument("--model", default=os.environ.get("QWEN4_MODEL", ""))
    ap.add_argument("--state", default=str(Path.home() / ".qwen4-kaggle.json"),
                    help="launcher state file used when --upstream/--key are omitted")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (0.0.0.0 exposes the /v1 proxy beyond this machine, "
                         "e.g. behind a DuckDNS + router port-forward setup)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-tools", action="store_true", help="disable tool calling by default")
    ap.add_argument("--allow-private-fetch", action="store_true",
                    help="allow fetch_url tool to reach localhost/private LAN IPs (unsafe if exposed)")
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="output tokens per model round (default 16384; 0 = no per-round limit, "
                         "bounded only by model context; cut-off replies auto-continue until finished)")
    ap.add_argument("--log-dir", default=None,
                    help="directory for per-run JSONL conversation logs (default: env QWEN4_LOG_DIR or ./logs)")
    args = ap.parse_args()

    upstream_url, key, model = args.upstream, args.key, args.model
    state_path_used = Path(args.state)
    if not upstream_url or not key:
        state, state_path_used = find_state_config(Path(args.state))
        upstream_url = upstream_url or state.get("endpoint", "")
        key = key or state.get("api_key", "")
        model = model or state.get("model", "")
    if not upstream_url:
        ap.error("no upstream endpoint found. Run `python launch.py serve` "
                 "(the chatbot UI starts with it automatically), refresh the "
                 "state with `python launch.py status`, or pass "
                 "--upstream https://<tunnel>/v1 --key sk-... "
                 f"(looked in {state_path_used} and per-account state files beside it)")
    global ALLOW_PRIVATE_FETCH
    ALLOW_PRIVATE_FETCH = bool(args.allow_private_fetch)
    upstream = Upstream(upstream_url, key, model)
    log_dir = Path(args.log_dir or os.environ.get("QWEN4_LOG_DIR") or "logs")
    handler_cls = make_handler(upstream, not args.no_tools, log_dir=log_dir,
                               default_max_tokens=args.max_tokens)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"Qwen4 chatbot on http://{args.host}:{args.port}/  upstream={upstream.base} model={upstream.model or '(auto)'}")
    print(f"Conversation log: {handler_cls.log_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
