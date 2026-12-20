# Engineering Notes & Root-Cause Write-Ups

These notes capture the concrete systems failures, performance ceilings, and measured decisions behind `qwen4-kaggle-optimization` on Kaggle free **2× Tesla T4 (sm75, 2×16 GB VRAM, 4 vCPU, ~29 GB RAM)**.

## 1. Silent CPU Fallback (`3.5–5.0 tok/s` → `56.4 tok/s`)

- **Symptom:** `llama-server` started cleanly, returned HTTP 200, and generated text at ~3.5–5.0 tok/s with idle GPUs.
- **Root cause:** The upstream `cudart` tarball unpacks beside the `llama` archive, while `libggml-cuda.so` lives inside `lib/`. Missing `libcublas.so.12` / `libcudart.so.12` caused `ggml` to silently drop the CUDA backend and fall back to 4 vCPUs.
- **Fix:** Copy the full `lib*.so.12*` family (`libcudart`, `libcublas`, `libcublasLt`) next to both `llama-server` and every `libggml*.so*`, prepend all directories to `LD_LIBRARY_PATH`, and hard-fail at startup if `llama-server --list-devices` reports zero `CUDA\d+:` devices.

## 2. CUDA 13 Toolchain PTX Failure on T4 (Driver 580)

- **Symptom:** Building or running CUDA 13.x `llama.cpp` releases aborted on Kaggle Tesla T4 with unsupported PTX / insufficient driver errors.
- **Fix:** Pin the prebuilt CUDA 12.8 release (`b13146`). Source builds in `fork/build_artifact_kernel.py` remain opt-in via `--cache-kernel` and must ship compatible runtime `.so.12` libs inside the tarball.

## 3. Cold-Start JIT vs. AOT `sm75` Artifact

From the observed `2026-12-16` cold run (UD-IQ4_XS, prebuilt `b13146`, `n = 1`):

| Phase | Observed Duration | Notes |
|---|---:|---|
| Weights HF download | ~3.0 min | Eliminable with same-account cache kernels (`cache/fetch_weights.py`) |
| Model load (`2×T4` + CPU PLE) | ~4.0 min | Splits backbone onto VRAM, mmaps 20.5B PLE on host RAM |
| First-shape CUDA JIT (`self-test`) | **163 s (~2.7 min)** | Drops to ~2 s with self-built `sm75` AOT artifact (`fork/README.md`) |

That finding triggered the `v0.3.0` lifecycle change: `kernel/serve_qwen4.py` now runs `self_test()` during a `warming-up` phase *before* emitting `ready`, so OpenCode and downstream clients never stall on the first request.

## 4. Roofline Analysis: Why Config Flags Stop Around ~56 tok/s

Two Tesla T4 cards provide `2 × 320 GB/s = 640 GB/s` aggregate HBM bandwidth. For ~3B active parameters/token:

| Quant | Active Bytes / Token | Target-Pass HBM Ceiling | Measured Streaming | % of Ceiling |
|---|---:|---:|---:|---:|
| UD-IQ4_XS (~4.8 bpw) | 1.80 GB | 356 tok/s | 56.4 tok/s | **16%** |
| UD-IQ3_S (~3.9 bpw) | 1.46 GB | 438 tok/s | 49.9 tok/s | **11%** |
| UD-IQ2_XS (~2.7 bpw, PLE GPU) | 1.01 GB | 632 tok/s | 48.9 tok/s | **8%** |

![Roofline Ceiling vs Measured](../assets/roofline_t4x2.png)

Shrinking quantization from IQ4_XS to IQ2_XS barely moves decode speed because single-stream decode on Turing `sm75` is **latency / launch / sync-bound** rather than pure HBM-bandwidth bound. The remaining 84% gap splits across:

1. Host-side PLE/Engram n-gram gathers over PCIe per token.
2. Per-layer kernel launch and synchronization latency.
3. Tensor-split reductions over PCIe (prebuilt binaries lack compiled-in NCCL; even a source build with NCCL matched prebuilt at 52.6 vs 53.7 tok/s `tg128`).

## 5. Rejected Hypotheses (Kept for Scientific Honesty)

| Hypothesis | Measured Result | Verdict |
|---|---|---|
| DFlash block-15 speculative draft | 26–35 tok/s stream, 26.2 predicted (34% acceptance) | Rejected |
| Runtime-vendored `libnccl` + `GGML_CUDA_P2P=1` on prebuilt | 52.6 vs 54.6 tok/s stream | Rejected (prebuilt lacks NCCL build) |
| Source build `sm75` + NCCL (`llama-bench tg128`) | 52.64 vs 53.74 tok/s prebuilt (`pp512`: 1172 vs 1210) | Not promoted (parity speed; kept opt-in for ~2 s warmup) |
| `GGML_CUDA_DISABLE_GRAPHS=1` | −10% vs CUDA graphs enabled | Rejected |

## 6. Measured `sm75` Hardware Microbenchmarks (`2026-12-20`)

Executed via `opt/microbench_kernel.py` (`v3-p2p-safe`, `benchmarks/sm75_microbench.json`) on Kaggle **2× Tesla T4 (15,360 MiB each, driver 580.178.04, CUDA 13.0 `nvcc`)**. These measure individual CUDA primitives, **not** end-to-end model TPS:

| Primitive | Measured Value | Interpretation |
|---|---:|---|
| P2P peer access (`0 ↔ 1`) | Enabled (`can_access=1/1`) | Direct device-to-device transfers available on this pair |
| Empty kernel launch overhead | **2.88 µs** | Launch cost alone becomes material without CUDA graphs |
| Naive grouped GEMV (`8192×2048` fp32, 2-GPU row-sharded) | **231.9 GB/s** (0.289 ms/iter) | ~36% of 640 GB/s nominal HBM aggregate |
| Random 64 KiB gather — GPU-resident | **0.379 µs** | Baseline resident lookup |
| Random 64 KiB gather — CPU-pinned (PLE path model) | **5.361 µs** | **14.1× slower** than GPU-resident lookup |
| 2-GPU P2P all-reduce (2,048 floats) | **16.907 µs** | **~1.89 ms/token** extrapolated across 112 reductions |

## 7. Next Bench-Gated Experiments

1. **Prebuilt flag A/B (`fork/ab_bench_kernel.py`)**: `base-f16` vs `mtp2-f16` vs `mtp2-q8_0` (`pp2048`) vs `ngram-mod-f16` on identical hardware.
2. **Long-context KV + NIAH sweep (`scripts/eval_niah.py`)**: Compare `f16` vs `q8_0` vs `q4_0` at 32K, 61K, 128K, and 200K tokens pairing decode tok/s with exact sentinel recall.
3. **Resident / partial-GPU PLE gather (`fork/README.md` M3)**: Justified by the measured 14.1× CPU-pinned vs GPU gather gap for configurations that fit VRAM (`IQ2_XS` / `IQ3_S`).
