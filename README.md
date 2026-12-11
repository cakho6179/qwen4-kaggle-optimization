# Qwen4-35B-A3B on Kaggle T4x2 — benchmark (M0–M4) + public API serving

A reproducible Kaggle experiment kit for loading Qwen4-35B-A3B with two Tesla T4 GPUs, then profiling/tuning inference — and (v2) serving it as a public OpenAI-compatible API from the same free session. It combines upstream `llama.cpp` with custom measurement utilities. Serving layout is modelled on `kaggle-tpu-lab` (kernel script + terminal launcher + ntfy progress events + Cloudflare tunnel).

## Two entry points

| Route | File | Use it for |
|---|---|---|
| **Benchmark** | `notebooks/Qwen4_Kaggle_M0_M4.ipynb` | M0 audit → M1 runtime → M2 load+smoke → M3 optimization sweep → M4 report |
| **Serve API** | `notebooks/Qwen4_Kaggle_Serve_API.ipynb` (generated from `kernel/serve_qwen4.py` by `tools/pack_notebook.py`) | Notebook route: upload, set GPU T4 x2 + Internet ON, Run All; last cell is the server |
| **Serve API (terminal)** | `launch.py serve/status/stop` | Pushes the same `kernel/serve_qwen4.py` as a private Kaggle script kernel via the Kaggle CLI and streams progress from your machine |

### Terminal route (fastest to a public endpoint)

```bash
pip install kaggle   # + token in ~/.kaggle/kaggle.json (kaggle.com → Settings → API)
python launch.py serve --context 32768     # quick test (~15 min to URL at full 204800)
python launch.py status                    # re-attach / show endpoint + key
python scripts/check_endpoint.py           # smoke-test /v1/models + one chat call through the tunnel
python launch.py stop                      # kill the GPU session
```

`launch.py` generates a fresh API key (`sk-…`, kept only in `~/.qwen4-kaggle.json` on your machine — published ntfy events never carry it) and a random ntfy topic (`q4k-…`) for progress. The kernel publishes phases (`env → runtime-ready → tunnel-url → weights-downloaded → serving → ready → heartbeat → auto-shutdown/failed`), each with diagnostics on failure. The server auto-stops after `--keepalive-min` (default 480) so a forgotten session does not eat quota. **Treat the tunnel URL + API key like a secret** — it is a public URL protected only by that key.

Note: a CLI-pushed GPU kernel may not inherit the notebook UI's "GPU T4 x2" accelerator choice. Verify it in the kernel UI after push; the serving kernel fails loudly (`phase=failed, step=no-t4x2`) if fewer than two T4s are visible.

Multi-account: pass `--acc accN` (skill `kaggle-multi-account`, fake-HOME per account) — e.g. `python launch.py serve --acc acc3` runs as noskaiser. Accounts that exhaust the 30 h/week GPU quota reject the push immediately; switch alias and retry.

Stable endpoint/key across restarts (so saved client configs keep working): reuse an API key with `--api-key` or env `QWEN4_API_KEY`, and pin a public hostname with a Cloudflare named tunnel — set env `CLOUDFLARE_TUNNEL_TOKEN` + `QWEN4_TUNNEL_DOMAIN=qwen4.example.com` (or the `--tunnel-token/--tunnel-domain` flags) and the kernel runs `cloudflared tunnel run` instead of a random quick-tunnel URL. Diagnose any state with `python launch.py doctor` (Kaggle auth, kernel file, launch state, live endpoint health in one screen). For interactive use, `python chatbot/server.py` serves a local chat UI with a basic agentic tool loop in front of the endpoint (see `chatbot/README.md`); direct API access remains the primary integration path.

### Weight profiles (`launch.py serve --weights ...`)

Explicit backbone + PLE-sidecar pairs (layouts verified on the HF tree API; shard 2 of split repos is the 10.73 GiB PLE table passed via `--ple`):

| Profile | Weights | Size (core) | Notes |
|---|---|---|---|
| `unsloth-iq4xs` (default serve) | unsloth UD-IQ4_XS + engram IQ4_NL | 19.1 GiB | Measured 50.6 tok/s @200K by prior art |
| `unsloth-iq3s` | unsloth UD-IQ3_S + engram | 17.0 GiB | Smaller; ~equal speed on 16 GB cards in prior art |
| `dymoo-iq3s` | dymoo SG-IQ3_S + engram | 17.0 GiB | Sensitivity-guided; benchmark-route default |
| `sc117-abliterated-iq4xs` / `-iq2xs` | SC117 abliterated UD packs | 19.1 / 12.1 GiB | Uncensored derivative; the pack mainaamos measured |
| `atomicchat-uncensored-iq3s` / `-iq2xs` | AtomicChat uncensored AD packs | 18.2 / 11.8 GiB | Largest uncensored GGUF family on HF |
| custom | `--weights-repo/--weights-main/--weights-ple` | any | Any split/single-file GGUF pair |

Uncensored/abliterated profiles are third-party derivatives of the same Apache-2.0 base weights; their behavior and outputs are the operator's responsibility. Served model id follows the profile (`qwen4-35b-a3b-abliterated`, `qwen4-35b-a3b-uncensored`, …).

### Speed knobs, ranked by measured effect on T4x2-class hardware

1. **Batch size** — 512→1024 measured +45% decode (no-MTP, 200K ctx). Default serve stays b512/MTP2 (the measured winner *with* MTP); try `--batch 1024 --ubatch 256 --mtp 0` for max raw decode.
2. **MTP depth** — depth 2 ≈ +45–64% on NVIDIA (sudoingX), depth 3 no better there and depth ≥2 + FlashAttention has an open CUDA crash (llama.cpp #33673). Sweep `--mtp 0/1/2`; kernel now publishes the build's `--spec*` flags at startup for diagnosis.
3. **KV type** — f16 is the measured winner at long context here (q8_0 KV collapsed to 16.8 tok/s in one MTP@200K measurement); q8_0 only wins on memory.
4. **Split mode** — `layer` proven; `--split tensor` is the next A/B (experimental upstream, targets decode latency).
5. **Runtime** — pinned CUDA 12.8 prebuilt avoids both the CUDA 13 PTX abort and source-build variance; kernel persists the SM75 JIT cache (`CUDA_CACHE_PATH`) across restarts in-session.
6. **PLE placement** — table on CPU via `-ot` (DRAM/mmap + OS page cache ≈ SSD-lazy upstream measurements); `--load-mode none` avoids double-buffering weights.

Next research step: DFlash2 external drafter (unsloth ships `MTP/dflash-…Q4_K_M.gguf`; a dual-V100 lab measured 2.4× over no speculation on Qwen4 where MTP didn't fit long context) — gated on confirming the spec flags on the T4 build first.

### Measured results on Kaggle T4x2 (2026-12-11, streaming tok/s / server `predicted_per_second`)

| Config | Stream | Predicted |
|---|---|---|
| layer, UD-IQ4_XS, MTP off, b12977 | 49.6 | 40.0 |
| layer, UD-IQ4_XS, MTP-ext depth2, b12977 | 53.3 | 43.4 |
| tensor, UD-IQ4_XS, MTP off, b12977 | 54.6 | 42.3 |
| tensor + vendored NCCL + P2P, b12977 | 52.6 | 42.0 |
| layer, IQ2_XS, PLE-on-GPU, b12977 | 49.0 | 43.3 |
| tensor, IQ2_XS, PLE-on-GPU, b13146 | 48.9 | 41.6 |
| layer, UD-IQ4_XS, MTP off, b13146 | 53.5 | 41.4 |
| **tensor, UD-IQ4_XS, MTP-ext depth2, b13146 (packaged default)** | **56.4** | **48.7** |
| tensor, UD-IQ3_S, MTP-ext depth2, b13146 | 49.9 | 47.8 |
| tensor, UD-IQ4_XS, MTP off, parallel=2 (aggregate 2 streams) | 53.2 single / 59.9 aggregate | 42.9 |
| DFlash block15, layer | 26–35 | 26.2 (rejected) |

Packaged serve defaults are now exactly the winning row: `--split tensor` (kernel auto-falls back to layer on startup failure), `--llama-tag b13146`, `--mtp 2 --mtp-file MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, threads 4, ctx 32768 for tests (204800 for full serve). 100 tok/s was **not** reached by configuration alone — the remaining path is the sm75 fork program in `fork/README.md` (source+NCCL build bench running on acc8). Two hard-won correctness fixes are baked in: copy the whole cudart `lib*.so.12*` family (libcublas included) beside `libggml-cuda.so`, and verify `--list-devices` shows CUDA devices before serving (otherwise ggml silently falls back to ~3–5 tok/s CPU).

## What the benchmark route does (M0–M4)

- **M0 — Environment audit:** verify accelerator, VRAM, RAM, CUDA, and free disk on *every* scratch candidate before downloading large assets.
- **M1 — Runtime:** download the **pinned prebuilt CUDA 12.8** llama.cpp release (default tag `b12977`, main + cudart tarballs). CUDA 13.x builds abort on T4 (driver 580 PTX error) — a from-source build remains only as fallback. Record tag/source, check Qwen4/external-PLE CLI support.
- **M2 — Model loading:** fetch the IQ3_S backbone (dymoo) + IQ4_NL PLE sidecar (unsloth), launch with the PLE table on CPU, one-request smoke test.
- **M3 — Optimization sweep (v2):** `layer` vs `tensor` split (`row` is deprecated upstream), FlashAttention on/off, context 1024/2048, **MTP depth 0/1/2**, and the **batch-size axis** (512/1024 — the biggest lever in prior Kaggle art), plus pinned-transfer and async-overlap microbenchmarks.
- **M4 — Report:** raw CSV/JSON, median/IQR latency-TPS-memory aggregates (no `tabulate` dependency), plots.

Prior-art anchors: mainaamos measured **50.6 tok/s decode @204,800 context** on Kaggle T4x2 with UD-IQ4_XS + f16 KV + MTP depth 2 + `-b512 -ub128` (the serve defaults); jaykayelo/AfroPK report the same prebuilt-CUDA-12.8 recipe working on free T4x2. MTP depth ≥2 + FlashAttention has an open CUDA crash report (llama.cpp #33673) — depth is swept (0/1/2), never assumed, and failed configs are kept as failed rows.

## Hardware and storage caveats (v2)

Kaggle T4x2 = two independent 16 GB GPUs (never one 32 GB pool) + 29 GB RAM; `/kaggle/working` autosaves only ~20 GB. On the current image `/kaggle/temp` may not even exist, while `/tmp` and `/kaggle/tmp` are large — so both notebook and kernel **probe** `/tmp`, `/kaggle/tmp`, `/kaggle/temp`, `/kaggle/working` and pick the first with ≥32–35 GiB free (`src/qwen4kaggle/system.py:choose_scratch_root`). Default benchmark assets: IQ3_S ~18.27 GB + IQ4_NL PLE ~11.52 GB ≈ 29.8 GB; downloads stop before starting if free space is insufficient. Dataset mounts via `QWEN4_MAIN_GGUF`/`QWEN4_PLE_GGUF` skip downloads entirely.

## Configuration

`configs/default.yaml` is loaded by `qwen4kaggle.config.load_config` (built-in identical defaults if PyYAML/file missing). Notebook env vars:

| Variable | Default | Purpose |
|---|---|---|
| `QWEN4_ROOT` | auto-probed scratch | Workspace root |
| `QWEN4_LLAMA_TAG` | `b12977` | Pinned prebuilt llama.cpp release (CUDA 12.8) |
| `QWEN4_QUANT` | `IQ3_S` | Backbone quantization in the dymoo repo |
| `QWEN4_MAIN_GGUF` / `QWEN4_PLE_GGUF` | unset | Local GGUF paths; skip downloads |
| `QWEN4_PLE_REPO` | auto-discovery | HF repo with the IQ4_NL PLE sidecar |
| `QWEN4_PORT` | `8080` | Local llama-server port |
| `QWEN4_MAX_NEW_TOKENS` | `128` | Tokens per benchmark request |
| `QWEN4_REPEATS` / `QWEN4_WARMUP` | `3` / `2` | Timed repeats (winner: re-run ≥5) / full-length warm-ups |

## Layout

```
src/qwen4kaggle/   system (env+scratch) · runtime (prebuilt/build, server cmd v2)
                   benchmark (SSE parse, monitor) · optimization (transfer/cache sims)
                   report (md tables w/o tabulate) · config (yaml loader) · api (tunnel/ntfy/key helpers)
kernel/serve_qwen4.py        self-contained Kaggle serving kernel (CFG injected by launch.py)
launch.py                    terminal launcher: serve / status / stop (stdlib only)
tools/pack_notebook.py       generates notebooks/Qwen4_Kaggle_Serve_API.ipynb from the kernel
scripts/build_notebook.py    generates notebooks/Qwen4_Kaggle_M0_M4.ipynb
scripts/check_endpoint.py    post-launch smoke test through the public tunnel
configs/default.yaml · tests/ (run: PYTHONPATH=src python -m pytest tests -q)
```

## Scope and limitations

This kit does **not** claim a custom PLE cache/kernel is integrated into the runtime. Upstream already ships `TENSOR_READ_LAZY` + batched readahead for PLE (llama.cpp #27794/#27837, discussion #27864) with a measured-negative smart-cache result; the included LRU/LFU simulator is for use with a *real* traced lookup stream only. Live inference is always upstream `llama.cpp`; synthetic results are reported separately from measured ones. No BF16 quality claim is made (see lifeidle's KLD benchmark matrix for that prior art). A successful M2 smoke test is the first gate — retain the exact runtime tag and server log on failure. Design details in `TECHNICAL_SPEC.md`.
