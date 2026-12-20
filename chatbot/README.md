# Qwen4 Chatbot (local UI + basic agentic loop)

A stdlib-only web chat front-end for a running Qwen4 Kaggle endpoint. The
browser never sees the upstream API key: this server holds it and proxies
chat completions (OpenAI format), streaming replies back as SSE.

## Run

```bash
# Option A: after `python launch.py serve` (reads endpoint/key from ~/.qwen4-kaggle.json)
python chatbot/server.py

# Option B: explicit endpoint
python chatbot/server.py --upstream https://<tunnel>.trycloudflare.com/v1 --key sk-... --port 7860
# then open http://127.0.0.1:7860/
```

Direct API use remains the norm for coding agents (Claude Code / Codex /
opencode point straight at the tunnel); this UI is for interactive chat.

## Basic agentic tools (executed on the machine running this server)

| Tool | What it does |
|---|---|
| `calculator` | Arithmetic only (AST-whitelisted expression evaluator, no `eval`) |
| `current_time` | Current local date/time (ISO) |
| `fetch_url` | GET an http(s) URL (15s timeout, 200KB cap, 8k chars returned) |

The loop runs model -> tool -> model for up to 5 rounds. Untick
**tools** in the UI (or pass `--no-tools`) to disable.

Security note: `fetch_url` includes a built-in SSRF guard by default — it
allows only `http`/`https`, rejects embedded credentials, resolves DNS prior
to connecting, blocks loopback, RFC1918 private, link-local, cloud metadata
(`169.254.169.254`), and IPv4-mapped IPv6 addresses, and re-validates HTTP
redirects. Pass `--allow-private-fetch` only on a trusted localhost machine.
The server binds `127.0.0.1` by default.

## Config (env equivalents)

`QWEN4_API_BASE`, `QWEN4_API_KEY`, `QWEN4_MODEL` — CLI flags take precedence,
then the launcher state file (`--state`, default `~/.qwen4-kaggle.json`).
