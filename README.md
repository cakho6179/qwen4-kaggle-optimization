# Qwen4-35B-A3B on Kaggle T4x2

![License MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![llama.cpp b13146](https://img.shields.io/badge/llama.cpp-b13146-informational)
![Platform Kaggle GPU T4x2](https://img.shields.io/badge/platform-Kaggle%20T4x2-lightgrey)

Run, benchmark, and serve **Qwen4-35B-A3B** (35B MoE, ~3B active + a 20.5B
PLE n-gram table) on Kaggle's free **2× Tesla T4** — as a reproducible
M0–M4 benchmark sweep, or as a public OpenAI-compatible API with a local
chat UI in front of it. Everything runs upstream `llama.cpp`; this repo adds
measurement, serving, caching and sm75 fork experiments around it.

## Quick start

### Serve a public API (terminal, ~15 min to a live URL)

```bash
pip install kaggle            # + API token from kaggle.com/settings
python launch.py serve --context 32768    # quick test; add --acc accN to spread across accounts
python launch.py doctor                   # auth + state + endpoint health in one screen
python scripts/check_endpoint.py          # smoke-test models + one chat call
python launch.py stop
```

The launcher pushes a private Kaggle kernel, streams progress via ntfy
events, prints a READY banner with endpoint + API key, and auto-stops after
`--keepalive-min` (default 480) so a forgotten session cannot burn quota.
Optional stability across restarts: `--api-key`/`QWEN4_API_KEY` reuses a key,
and `--tunnel-token`/`--tunnel-domain` (or `CLOUDFLARE_TUNNEL_TOKEN` +
`QWEN4_TUNNEL_DOMAIN`) pins a named Cloudflare tunnel hostname instead of a
random quick-tunnel URL. Treat URL+key like a secret.

### Serve from a notebook

Open `notebooks/Qwen4_Kaggle_Serve_API.ipynb`, set **GPU T4 x2** + **Internet
ON**, Run All — the last cell is the server.

### Chat UI

```bash
python chatbot/server.py        # reads endpoint/key from ~/.qwen4-kaggle.json
# open http://127.0.0.1:7860/
```

Direct API access remains the primary path for coding agents; the chatbot
adds a basic agentic loop (calculator / time / fetch tools executed locally).

### Benchmark route

Open `notebooks/Qwen4_Kaggle_M0_M4.ipynb` (M0 audit → M1 runtime → M2 load +
smoke → M3 sweep → M4 report). Pressing gates: exactly 2×T4 visible, scratch
filesystem probed (`/tmp`, `/kaggle/tmp`, `/kaggle/temp`, `/kaggle/working`;
the 20 GB autosaved area is too small), CUDA devices verified (otherwise
ggml silently falls back to ~3–5 tok/s CPU).

## Recommended configurations

| Use | Weights (`--weights`) | Measured (streaming / predicted) |
|---|---|---|
| **Normal (default)** | `unsloth-iq4xs` — UD-IQ4_XS + engram IQ4_NL | **56.4 / 48.7 tok/s** (tensor × b13146 × external MTP depth2) |
| **Uncensored** | `uncensored` (= `sc117-abliterated-iq4xs`) | same quant tier as default; IQ2_XS sibling measured 49.0 / 43.3 |
| Golden 8GB tiered | `golden-8gb` (Da7em, 4.852 bpw mixed Q8/Q6/Q5/Q4_K) | 46.7–51.2 stream / 51.3 predicted on T4x2 via llama.cpp after warmup; ~100 tok/s claim is SlenderEngine on RTX 4070-class hardware |

Uncensored/abliterated profiles are third-party derivatives of the same
Apache-2.0 base weights; their behavior is the operator's responsibility.
All other profiles (IQ3_S, dymoo SG, AtomicChat AD, custom repo/files) are
listed in `launch.py --help`.

## Measured results (Kaggle T4x2, 2026-12-11)

Highlights from same-session measurements:
(streaming 256-token prose / server `predicted_per_second` on code prompt):

| Config | Streaming | Predicted |
|---|---|---|
| layer, UD-IQ4_XS, MTP off, b12977 | 49.6 | 40.0 |
| tensor, UD-IQ4_XS, MTP off, b12977 | 54.6 | 42.3 |
| layer, UD-IQ4_XS, MTP off, b13146 | 53.5 | 41.4 |
| **tensor, UD-IQ4_XS, MTP-ext depth2, b13146 (packaged default)** | **56.4** | **48.7** |
| tensor, UD-IQ3_S, MTP-ext depth2, b13146 | 49.9 | 47.8 |
| tensor, UD-IQ4_XS, MTP-ext depth2, b13146, **ctx 204800** | 54.9 short prompt; **35.7 at 61K-token depth** (prefill 515 tok/s, sentinel recall OK) | 43.1 short prompt |
| Self-built sm75 binary, same packaged config | 54.6 | 49.4 |
| DFlash block15 | 26–35 | 26.2 (rejected) |

Reference on identical hardware: mainaamos measured 50.6 tok/s
`predicted_per_second` @204800 ctx. The 100 tok/s target was **not** reached
by configuration alone; the remaining path is the bench-gated sm75 fork
program in `fork/README.md`.

## How it works

```mermaid
flowchart LR
    subgraph Local["Local machine"]
        CLI["launch.py<br/>serve · status · doctor · stop"]
        Chat["chatbot/server.py<br/>Web UI + agentic tools"]
        Client["Coding agents / SDK / curl"]
    end
    subgraph Kaggle["Kaggle GPU T4x2"]
        Kernel["kernel/serve_qwen4.py<br/>env → runtime → tunnel → weights → llama-server"]
        Cache["CPU cache kernels<br/>weights stay on Kaggle"]
    end
    subgraph Net["Internet"]
        CF["Cloudflare Tunnel<br/>quick or named domain"]
        NTFY["ntfy.sh<br/>progress events"]
        HF["Hugging Face<br/>GGUF weights"]
    end
    CLI -->|"Kaggle CLI push"| Kernel
    Cache -.->|"mount /kaggle/input"| Kernel
    HF -.->|"download once, then cached"| Cache
    HF -.->|"fallback download"| Kernel
    Kernel -->|"register tunnel<br/>127.0.0.1:8080"| CF
    Client -->|"HTTPS + API key"| CF
    Chat -->|"HTTPS + API key"| CF
    Kernel -.->|"phase events (no key)"| NTFY
    NTFY -.->|"status / doctor"| CLI
```

- Runtime: pinned prebuilt llama.cpp CUDA 12.8 (default tag `b13146`), or a
  self-built sm75 tarball mounted from a cache kernel. The whole cudart
  `lib*.so.12*` family is placed beside `libggml-cuda.so` — missing it is
  the proven silent-CPU-fallback bug.
- Weights: backbone split across both T4s; PLE table on CPU via `-ot`
  (or on GPU for small quants). Weights can be pre-cached per account by
  parallel CPU kernels (`cache/fetch_weights.py`, plan in `cache/plan.json`)
  and mounted via `kernel_sources` — they never leave Kaggle.
- Multi-account: `--acc accN` routes every Kaggle CLI call through the
  optional multi-account helper (`KAGGLE_ACC_SCRIPT`) with fake-HOME routing.

## Configuration

| Env / flag | Default | Purpose |
|---|---|---|
| `QWEN4_ROOT` | auto-probed scratch | Working root (benchmark notebook) |
| `QWEN4_LLAMA_TAG` / `--llama-tag` | `b13146` | Pinned llama.cpp prebuilt release |
| `--weights` | `unsloth-iq4xs` | Weight profile (`uncensored` alias included) |
| `--split` | `tensor` | `tensor` (auto-fallback to `layer`) or `layer` |
| `--mtp` / `--mtp-file` | `2` / `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | External MTP draft depth + file |
| `--parallel` | `1` | Server slots (2 = aggregate-throughput mode) |
| `--api-key` / `QWEN4_API_KEY` | generated | Stable key across restarts (opt-in) |
| `--tunnel-token` / `--tunnel-domain` | quick tunnel | Named-tunnel mode with fixed hostname |
| `QWEN4_MAIN_GGUF` / `QWEN4_PLE_GGUF` | unset | Local GGUF paths (benchmark route) |

## Project layout

```
launch.py                  terminal launcher: serve / status / doctor / stop
kernel/serve_qwen4.py      self-contained Kaggle serving kernel (CFG injected)
chatbot/server.py          local chat UI + basic agentic tool loop (stdlib only)
src/qwen4kaggle/           reusable library: system, runtime, benchmark,
                           optimization, report, config, api
notebooks/                 M0-M4 benchmark + serve-api notebooks (generated)
cache/                     parallel weight-cache kernels + plan
fork/                      sm75 fork experiments (bench/build kernels, notes)
scripts/                   notebook generator, endpoint measures, validation
tools/pack_notebook.py     generates the serve notebook from the kernel
configs/default.yaml       benchmark/serve defaults (mirrored in code)
tests/                     PYTHONPATH=src python -m pytest tests -q
RUNNING.md                 step-by-step run guide (serve, chatbot, benchmark, troubleshooting)
docs/                      internal spec / inventory / review (local only, gitignored)
```

## Documentation

- [Running guide](RUNNING.md) — prerequisites, serve/chatbot/benchmark steps, troubleshooting
- [Fork plan](fork/README.md) — sm75 milestones with bench gates
- [Chatbot](chatbot/README.md) — UI, tools, safety notes

The full technical specification, resource inventory and internal review are
kept locally under `docs/` (gitignored, not published).

## Limitations

- Inference is upstream `llama.cpp`; no custom PLE cache or kernel is claimed
  as integrated. Synthetic cache simulations and microbenchmarks are labelled
  as such and never presented as model throughput.
- MTP depth ≥2 + FlashAttention has an open CUDA crash report
  (llama.cpp #33673); depth is swept and failures are recorded, not hidden.
- No BF16 quality claim: quant quality figures cited from prior art
  (lifeidle matrix) are labelled by source and not re-measured here.
- Single-stream decode on sm75 is latency-bound; further gains require the
  fork kernel program above, each step gated on measured A/B.

## License

Code: MIT (see `LICENSE`). Model weights remain under their upstream licenses.
