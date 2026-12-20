# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for suspected security vulnerabilities. Instead, use GitHub's private Security Advisories on this repository.

## Threat Model & Built-in Safeguards

- **Public tunnel endpoints:** Cloudflare tunnels created by `kernel/serve_qwen4.py` are internet-reachable by design. Every server requires `--api-key` authentication (generated per run or operator-pinned via `QWEN4_API_KEY` / gitignored `kaggle/api-key.txt`). The kernel refuses to serve unauthenticated if `--api-key` is absent.
- **ntfy progress channel:** Phase events published to `ntfy.sh/<topic>` never contain the API key. Topics are random 20-hex identifiers.
- **Gateway auth:** `src/qwen4kaggle/gateway.py` verifies Bearer tokens with constant-time `hmac.compare_digest` and never exposes upstream keys in `/healthz` or `/metrics`.
- **Chatbot `fetch_url` SSRF guard:** `chatbot/server.py` validates schemes (`http`/`https`), rejects embedded credentials, resolves hostnames before connecting, blocks loopback / RFC1918 / link-local / cloud metadata (`169.254.169.254`) / IPv4-mapped IPv6 addresses, and re-validates every HTTP redirect target. Use `--allow-private-fetch` only on a trusted localhost machine.
- **Credentials & logs:** `.gitignore` blocks `.env`, `*.key`, `kaggle.json`, `access_token*`, `.qwen4-kaggle*.json`, `logs/`, and `temp/`. CI runs a regex secret scan on tracked files.
