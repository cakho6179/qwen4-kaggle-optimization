# Qwen4-35B-A3B on Kaggle T4×2

[![CI](https://github.com/cakho6179/qwen4-kaggle-optimization/actions/workflows/ci.yml/badge.svg)](https://github.com/cakho6179/qwen4-kaggle-optimization/actions/workflows/ci.yml)
![License MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![llama.cpp b13146](https://img.shields.io/badge/llama.cpp-b13146-informational)
![Platform Kaggle GPU T4x2](https://img.shields.io/badge/platform-Kaggle%20T4x2-lightgrey)

Run, benchmark, evaluate, and serve **Qwen4-35B-A3B** (35B MoE, ~3B active + a 20.5B-parameter PLE/Engram n-gram table) at up to **204,800-token context** on Kaggle's free **2× Tesla T4 (32 GB VRAM)**. Built on upstream `llama.cpp` (`b13146`, CUDA 12.8) with a pluggable backend layer, a resilient OpenAI-compatible gateway (circuit breaker + Prometheus `/metrics`), long-context Needle-in-a-Haystack (NIAH) evaluation, reproducible latency benchmarking, weight-caching kernels, and an SSRF-guarded local chat UI.

> **Engineering highlights:** fixed a silent CPU fallback caused by missing `libcublas.so.12` (`3.5 → 56.4 tok/s`), eliminated cold-request stalls by moving the `163 s` first-shape CUDA JIT warm-up ahead of `ready`, verified a `16%` HBM roofline ceiling on Turing `sm75`, and packaged a zero-dependency control plane with constant-time Bearer auth and strict 3-way profile drift tests. See [Engineering Notes](docs/engineering-notes.md).

![Qwen4 Kaggle T4x2 Serving Architecture](assets/architecture.svg)

## Quick Start

### 1. Install

```bash
git clone https://github.com/cakho6179/qwen4-kaggle-optimization.git
cd qwen4-kaggle-optimization
pip install -e ".[dev]"
```

### 2. Serve a public OpenAI-compatible API (Kaggle T4×2)

```bash
pip install kaggle               # + API token in ./kaggle/kaggle.json or ~/.kaggle/kaggle.json
qwen4-kaggle serve               # default: 204800 ctx, unsloth-iq4xs, tensor, MTP-2, idle-stop 30m
qwen4-kaggle serve --acc auto    # automatic quota/slot failover across configured accounts
qwen4-kaggle doctor              # auth + state + endpoint health check in one screen
qwen4-kaggle check               # smoke-test /v1/models + one chat call
qwen4-kaggle stop                # terminate GPU session & save kernel log locally
```

*(Standalone `python launch.py serve ...` remains fully supported. Add `--acc <alias>` for a specific account or `--acc auto` for quota failover with cache-locality preference, `--weights uncensored` for `sc117-abliterated-iq4xs`, or `--idle-stop-min 0` to disable idle shutdown.)*

### 3. Run the resilient Gateway (`/healthz`, `/metrics`, failover)

```bash
# Auto-discover live upstreams from ~/.qwen4-kaggle*.json state files:
qwen4-kaggle gateway --api-key "$QWEN4_GATEWAY_KEY" --port 8000

# Or specify explicit upstreams:
qwen4-kaggle gateway \
  --upstream primary=https://<tunnel-a>.trycloudflare.com/v1 \
  --upstream backup=https://<tunnel-b>.trycloudflare.com/v1 \
  --upstream-key "$QWEN4_UPSTREAM_KEY" \
  --api-key "$QWEN4_GATEWAY_KEY" \
  --port 8000
```

Exposes `/v1/*` with automatic failover on connection errors / HTTP `502`/`503`/`504`, per-upstream circuit breakers (`closed` → `open` → `half_open`), constant-time Bearer auth, JSON health at `/healthz`, and Prometheus summaries (`qwen4_ttft_seconds`, `qwen4_tpot_seconds`, `qwen4_requests_total`, `qwen4_tokens_generated_total`) at `/metrics`.

### 4. Benchmark & Long-Context Evaluation

```bash
# Streaming TTFT / TPOT / ITL (p50/p95/p99) + server predicted timings
qwen4-kaggle bench --base-url https://<host>/v1 --key "$KEY" --runs 5 --json-out results/default.json

# Concurrent aggregate scaling
python scripts/measure_concurrent.py --base-url https://<host>/v1 --key "$KEY" --streams 2 --json-out results/concurrent_2.json

# Needle-in-a-Haystack (NIAH) recall + prefill/decode latency gate
qwen4-kaggle niah --base-url https://<host>/v1 --key "$KEY" --lengths 4096,32768,61440,131072,196608 --depths 0.1,0.5,0.9 --json-out results/niah.json

# Regenerate vector/PNG charts from the versioned benchmark dataset
python scripts/plot_benchmarks.py --data benchmarks/t4x2_baseline.json --out-dir assets

# Local chat UI (auto-started by `serve` on http://127.0.0.1:7860/)
python chatbot/server.py
```

### 5. Notebook Route

Open `notebooks/Qwen4_Kaggle_Serve_API.ipynb` (generated from `kernel/serve_qwen4.py` via `python tools/pack_notebook.py`) or `notebooks/Qwen4_Kaggle_M0_M4.ipynb` (M0–M4 audit/build/sweep/report) with **Accelerator = GPU T4 x2** and **Internet = ON**.

## Measured Results (Kaggle T4×2)

![Throughput and Cold-Start Breakdown](assets/benchmarks_t4x2.png)

Same-session measurements (`2026-12-11`, streaming 256-token prose / server `predicted_per_second` on code prompt):

| Config | Stream tok/s | Predicted tok/s | Notes |
|---|---:|---:|---|
| **tensor · UD-IQ4_XS · MTP-ext depth 2 · b13146** | **56.4** | **48.7** | Packaged default |
| tensor · UD-IQ4_XS · MTP-ext depth 2 · ctx `204800` | 54.9 short / **35.7 @ 61K** | 43.1 short | Prefill 515 tok/s, sentinel recall OK |
| Self-built `sm75` binary (same packaged config) | 54.6 | 49.4 | Warm-up ~2 s vs ~163 s on prebuilt |
| tensor · UD-IQ4_XS · MTP off · b12977 | 54.6 | 42.3 | — |
| layer · UD-IQ4_XS · MTP off · b13146 | 53.5 | 41.4 | — |
| tensor · UD-IQ3_S · MTP-ext depth 2 · b13146 | 49.9 | 47.8 | — |
| layer · UD-IQ4_XS · MTP off · b12977 | 49.6 | 40.0 | — |
| DFlash block 15 · layer · UD-IQ4_XS | 26–35 | 26.2 | Rejected (34% acceptance) |
| Missing `libcublas.so.12` (fixed bug) | 3.5–5.0 | n/a | Silent CPU fallback |

Prior-art reference on identical hardware: `mainaamos` measured `50.6 tok/s` `predicted_per_second` at `204800` ctx. Measured `sm75` CUDA primitive microbenchmarks (`2026-12-20`, [benchmarks/sm75_microbench.json](benchmarks/sm75_microbench.json)): **2.88 µs** launch overhead, **231.9 GB/s** naive row-sharded fp32 GEMV, **0.379 µs** GPU vs **5.361 µs** CPU-pinned 64 KiB gather (**14.1×** slower), and **16.91 µs** P2P all-reduce (~1.89 ms across 112 reductions). See [Engineering Notes](docs/engineering-notes.md) for the roofline chart (`assets/roofline_t4x2.png`) and rejected hypotheses.

## Compute Backends & Weight Profiles

| Backend | Hardware | Default Context | Default Profile | Entrypoint |
|---|---|---:|---|---|
| `kaggle-t4x2` | 2× Tesla T4 (32 GB) | `204800` | `unsloth-iq4xs` | `kernel/serve_qwen4.py` |
| `colab-t4` | 1× Tesla T4 (16 GB) | `32768` | `sc117-abliterated-iq2xs` | `opt/colab/serve_colab.py` |
| `local-llama` | Host-managed | `32768` | `unsloth-iq4xs` | `llama-server` |

Run `qwen4-kaggle backends` to inspect registered backends and non-secret account pool metadata (`~/.config/qwen4/accounts.toml` or `~/.kaggle_accounts/accounts.json`).

## Project Layout

```text
src/qwen4kaggle/
  cli.py             console entrypoint (qwen4-kaggle)
  backends.py        ComputeBackend adapters + cache-aware account selector
  gateway.py         OpenAI-compatible proxy, circuit breaker, failover, /healthz, /metrics
  telemetry.py       thread-safe latency histograms (p50/p95/p99), Prometheus, JSONL
  profiles.py        canonical GGUF weight profiles (3-way parity tested)
  benchmark.py       SSE streaming harness & nvidia-smi/RSS ResourceMonitor
  runtime.py         prebuilt CUDA 12.8 download, cudart placement, capability gates
  system.py          hardware audit & scratch-disk prober
  config.py          default YAML loader & sweep normalizer
  optimization.py    pinned-memory transfer & LRU/LFU cache simulations
  report.py          CSV/JSON/Markdown report & plot writer
launch.py            standalone terminal launcher (serve/status/doctor/stop/setup-opencode)
kernel/serve_qwen4.py  self-contained Kaggle serving kernel (pure ASCII)
chatbot/server.py    local web chat UI + agentic tools (SSRF-guarded, stdlib only)
cache/fetch_weights.py  chunked (<=8 GiB) HF-to-Kaggle weight caching kernel
opt/                 sm75 microbench (v3 P2P-safe) & Colab single-T4 prep
fork/                llama.cpp b13146 A/B bench & sm75 AOT build kernels
scripts/             measure_endpoint, measure_concurrent, eval_niah, plot_benchmarks, validate
benchmarks/          structured measured dataset JSONs (t4x2_baseline.json)
tools/pack_notebook.py  generates notebooks/Qwen4_Kaggle_Serve_API.ipynb from kernel/
assets/              vector architecture diagram + Okabe-Ito benchmark & roofline figures
docs/                public architecture & engineering notes (internal inventory gitignored)
```

## Documentation

- [Architecture](docs/architecture.md) — control/data plane, readiness ordering, security boundaries
- [Engineering Notes](docs/engineering-notes.md) — root-cause write-ups, roofline analysis, rejected experiments
- [Running Guide](RUNNING.md) — step-by-step Kaggle setup, stable tunnels, OpenCode, troubleshooting
- [Fork Plan](fork/README.md) — `sm75` bench-gated milestones
- [Chatbot Guide](chatbot/README.md) — local UI, tools, SSRF safety notes
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## Limitations

- Inference runs upstream `llama.cpp`; no custom fused CUDA kernel is claimed as merged. Synthetic PLE cache simulations and microbenchmarks are labelled as such and never reported as model TPS.
- MTP depth ≥2 + FlashAttention has an open CUDA crash report (`llama.cpp #33673`); failures are recorded, not hidden.
- Single-stream decode on Turing `sm75` is launch/PLE/sync-bound (~16% of raw HBM roofline at `UD-IQ4_XS`).
- Cold-start breakdown in Panel B is a single observed run (`n = 1`, `2026-12-16`); treat as indicative, not a multi-run confidence interval.

## License

Code: [MIT](LICENSE). Model weights remain under their respective upstream licenses.
