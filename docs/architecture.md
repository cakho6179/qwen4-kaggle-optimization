# Architecture

`qwen4-kaggle-optimization` separates the **control plane** (local CLI, multi-backend specs, resilient OpenAI-compatible gateway, telemetry) from the **ephemeral GPU data plane** (Kaggle 2× Tesla T4 or Colab 1× T4 running upstream `llama.cpp`).

![System Architecture](../assets/architecture.svg)

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Control Plane | `launch.py`, `src/qwen4kaggle/cli.py` | Push private serving kernels, follow `ntfy` phase events, auto-save logs & delete kernels on exit, integrate OpenCode |
| Backend Abstraction | `src/qwen4kaggle/backends.py` | Pluggable `ComputeBackend` definitions (`kaggle-t4x2`, `colab-t4`, `local-llama`), non-secret account config (`accounts.toml` / `accounts.json`), cache-aware failover selector |
| Gateway & Telemetry | `src/qwen4kaggle/gateway.py`, `src/qwen4kaggle/telemetry.py` | OpenAI-compatible reverse proxy, per-upstream circuit breaker (`closed`/`open`/`half_open`), constant-time Bearer auth, rolling `p50`/`p95`/`p99` TTFT/TPOT quantiles, `/healthz`, Prometheus `/metrics` |
| Data Plane | `kernel/serve_qwen4.py` | Self-contained Kaggle script: hardware & scratch probe, pinned CUDA 12.8 runtime + cudart `.so.12` placement, Cloudflare tunnel, HF/cache-mount weight resolution, `llama-server`, warm-up JIT before `ready`, idle/keepalive shutdown |
| Evaluation | `scripts/measure_endpoint.py`, `scripts/measure_concurrent.py`, `scripts/eval_niah.py` | Streaming TTFT/TPOT/ITL benchmarks, concurrent aggregate scaling, deterministic long-context Needle-in-a-Haystack recall gate |
| Local UI | `chatbot/server.py` | Stdlib-only web chat front-end + agentic loop (`calculator`, `current_time`, SSRF-guarded `fetch_url`) + optional `/v1` proxy |

## Serving Lifecycle & Readiness Ordering

1. **Preflight (`env`)**: Probe `/tmp`, `/kaggle/tmp`, `/kaggle/temp`, and `/kaggle/working` (20 GB autosaved area is too small for the ~30 GB GGUF pair); hard-fail unless exactly 2× Tesla T4 GPUs are visible.
2. **Runtime (`runtime-ready`)**: Fetch pinned prebuilt `llama.cpp` CUDA 12.8 (`b13146`) or auto-detect a mounted `sm75` tarball under `/kaggle/input`. Copy the complete `lib*.so.12*` family beside `libggml-cuda.so` and assert `--list-devices` reports CUDA devices.
3. **Edge Tunnel (`tunnel-url`)**: Start `cloudflared` over `--protocol http2` (QUIC frequently stalls on Kaggle GPU sessions) before downloading weights.
4. **Weights (`weights-downloaded`)**: Mount cached chunks (`<= 8 GiB` each from `cache/fetch_weights.py`) when available, otherwise download backbone + Engram PLE sidecar + external MTP draft from Hugging Face into scratch.
5. **Load & Warm-up (`server-launch` → `warming-up` → `ready`)**: Start `llama-server` with backbone split across both T4s and the 20.5B PLE table kept on CPU (`-ot per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU`). Run a warm-up generation (`self_test`) **before** emitting `ready`, absorbing the ~163 s first-shape CUDA JIT on prebuilt binaries so external clients never stall on a cold request.
6. **Guardrails**: Heartbeats, configurable `--idle-stop-min` (default `30`), hard `--keepalive-min` cap (default `480`), Ctrl-C stops and deletes the kernel (unless `--detach`), and kernel logs are saved locally before cleanup.

## Security Boundaries

- API keys are never sent over `ntfy.sh` and never exposed in `/healthz`, `/metrics`, or browser JavaScript.
- Multi-account configs read only non-secret alias/username metadata (`accounts.toml` / `accounts.json`); credential files stay isolated under per-account fake `HOME` directories outside this repository.
- `chatbot/server.py` blocks private, loopback, link-local, metadata (`169.254.169.254`), and IPv4-mapped IPv6 targets across DNS resolution and HTTP redirects.
