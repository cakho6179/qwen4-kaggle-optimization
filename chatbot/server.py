#!/usr/bin/env python3
"""Local web chatbot with a basic agentic tool loop (stdlib only).

The API key stays server-side; the model can call calculator / current_time /
fetch_url tools executed locally. Personal-local use only (fetch_url runs on
this machine). Configuration via flags, env vars, or ~/.qwen4-kaggle.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import threading
import time
import urllib.error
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


def run_tool(name: str, arguments: dict) -> str:
    """Execute one local tool call; always returns text (errors as text)."""
    arguments = arguments or {}
    if name == "calculator":
        return eval_calculator(str(arguments.get("expression", "")))
    if name == "current_time":
        return datetime.now().astimezone().isoformat(timespec="seconds")
    if name == "fetch_url":
        url = str(arguments.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            return "error: only http:// and https:// URLs are allowed"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "qwen4-chatbot/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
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
                "temperature": temperature, "max_tokens": max_tokens}
        if use_tools:
            body["tools"] = TOOLS
            body["tool_choice"] = "auto"
        req = urllib.request.Request(self.base + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=self._headers())
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode())


CONTINUE_PROMPT = ("Continue exactly where you left off, without repeating anything "
                   "and without commentary. Output only the continuation.")


def agentic_loop(upstream: Upstream, messages, *, use_tools=True, temperature=0.7,
                 max_tokens=4096, max_rounds=5, max_continuations=3, emit):
    """Run model/tool rounds; emit(event_dict) streams progress to the client.

    A reply cut off by the output-token limit (finish_reason == "length",
    common for long code) is automatically continued up to max_continuations
    times instead of being shown truncated."""
    history = [{"role": "system", "content": SYSTEM_PROMPT}] + list(messages)
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    tool_rounds = 0
    continuations = 0
    while tool_rounds <= max_rounds and continuations <= max_continuations:
        resp = upstream.chat_once(history, use_tools, temperature, max_tokens)
        usage = resp.get("usage") or {}
        for k in usage_total:
            if isinstance(usage.get(k), int):
                usage_total[k] += usage[k]
        choices = resp.get("choices") or []
        if not choices:
            emit({"type": "error", "message": "upstream returned no choices"})
            return
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        if tool_calls and use_tools:
            tool_rounds += 1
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
        if content:
            emit({"type": "delta", "text": content})
        finish_reason = choices[0].get("finish_reason")
        if finish_reason == "length":
            if continuations < max_continuations:
                continuations += 1
                history.append({"role": "assistant", "content": content})
                history.append({"role": "user", "content": CONTINUE_PROMPT})
                continue
            emit({"type": "delta",
                  "text": "\n\n…(truncated: reached the output limit — ask me to continue)…"})
        emit({"type": "done", "usage": usage_total, "finish_reason": finish_reason})
        return
    emit({"type": "error", "message": f"stopped after {max_rounds} tool rounds without a final answer"})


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


def make_handler(upstream: Upstream, use_tools_default: bool = True, log_dir=None):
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

        def do_GET(self):
            if self.path == "/":
                self._send(200, INDEX_HTML, "text/html; charset=utf-8")
            elif self.path == "/healthz":
                self._send(200, json.dumps({"ok": True, "upstream": upstream.base, "model": upstream.model}))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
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
                             max_tokens=int(payload.get("max_tokens", 4096)),
                             emit=emit)
            except Exception as e:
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
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-tools", action="store_true", help="disable tool calling by default")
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
    upstream = Upstream(upstream_url, key, model)
    log_dir = Path(args.log_dir or os.environ.get("QWEN4_LOG_DIR") or "logs")
    handler_cls = make_handler(upstream, not args.no_tools, log_dir=log_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"Qwen4 chatbot on http://{args.host}:{args.port}/  upstream={upstream.base} model={upstream.model or '(auto)'}")
    print(f"Conversation log: {handler_cls.log_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
