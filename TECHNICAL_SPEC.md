# Technical Specification — Qwen4-35B-A3B Kaggle T4x2

**Project:** Qwen4 Kaggle Optimization  
**Target platform:** Kaggle Notebook, GPU T4x2  
**Optimization target:** maximize measured single-request decoding throughput while preserving stable inference  
**Implementation scope:** open-source runtime integration + custom profiling / optimization research  
**Specification date:** 2026-12-10

---

## 1. Verified platform and model facts

### 1.1 Kaggle T4x2

The Kaggle notebook documentation lists T4x2 as:

- 2 × NVIDIA Tesla T4, each with 16 GB VRAM.
- 4 CPU cores.
- 29 GB system RAM.
- 12 hours execution time for GPU notebook sessions.
- 20 GB automatically saved `/kaggle/working` storage; additional scratch storage is session-only.

The Kaggle product announcement confirms T4x2 remains an accelerator option with two 16 GB devices. The runtime **must inspect actual devices and free disk** rather than rely on these nominal limits.

### 1.2 Qwen4-35B-A3B architecture and weights

The selected model is `Qwen/Qwen4-35B-A3B`, a hybrid model with:

- 40 layers.
- Hybrid Gated DeltaNet + Qwen Sparse Attention.
- 4-stream Hyper-Connections.
- 256-expert MoE, plus shared expert(s) as described by the model card.
- A large PLE / Engram N-gram table: `per_layer_token_embd.weight`, approximately `128 × 160,003,584 = 20.5B` values.
- One native MTP layer (`blk.40`).

The shorthand **35B-A3B** describes the backbone / MoE active-parameter designation, not the total storage requirement including the PLE table. Do not size the model based only on 3B active parameters.

### 1.3 Default GGUF artifact pair

Default experiment:

| Artifact | Repository | Expected size | Role |
|---|---|---:|---|
| `Qwen4-35B-A3B-SG-IQ3_S.gguf` | `dymoo/Qwen4-35B-A3B-GGUF` | ~18.27 GB | Quantized model backbone, MoE, MTP |
| `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | `unsloth/Qwen4-35B-A3B-GGUF` (`engram/` folder) | ~11.52 GB | External PLE table |

The two files total approximately 29.8 GB. The IQ3_S model and IQ4_NL PLE are selected as a first-load configuration because they have a smaller footprint than the IQ4_XS backbone. A later IQ4_XS experiment requires additional disk space and a separate model download.

**Important:** Model repository layouts can change. The notebook queries the Hugging Face repository file list and searches for the expected filenames instead of assuming an undocumented path. If discovery fails, it prints the available matching files and stops rather than silently loading an incomplete model.

---

## 2. Goals and non-goals

### Goals

1. Run a real Qwen4-35B-A3B inference request on Kaggle T4x2.
2. Put the backbone on both GPUs where the runtime can do so; keep the PLE table on CPU RAM / memory-mapped storage.
3. Benchmark decode throughput, time-to-first-token, wall latency, GPU memory, host RAM, and GPU utilization.
4. Compare runtime placement and inference settings with controlled experiments.
5. Provide a reusable experiment harness and raw result files.
6. Evaluate custom optimization hypotheses with measured microbenchmarks before attempting deep runtime patches.

### Non-goals for the first implementation

- Training or fine-tuning the 35B model.
- Claiming 32 GB of T4 VRAM behaves as one unified memory pool.
- Claiming MTP improves speed on T4x2 without local measurements.
- Claiming a synthetic cache trace represents the actual Qwen4 PLE access distribution.
- Claiming quality retention against BF16 without a matched BF16 reference evaluation.

---

## 3. System architecture

```text
Prompt / API client
        |
        v
llama-server (OpenAI-compatible endpoint)
        |
        +----------------------------+
        |                            |
        v                            v
Backbone / MoE / MTP             PLE / Engram table
GGUF IQ3_S                       GGUF IQ4_NL sidecar
        |                            |
        v                            v
GPU 0: T4 16 GB                 CPU memory map / RAM
GPU 1: T4 16 GB                 per_layer_token_embd=CPU
        |                            |
        +-------------+--------------+
                      |
                      v
              Qwen4 generation
                      |
                      v
              telemetry + benchmark
                      |
                      v
              CSV / JSON / plots
```

### Runtime choice

`llama.cpp` is the primary runtime because its current model support includes Qwen4 and external PLE loading. The upstream PLE mechanism accepts `--ple` as an alias of `--shard`. The expected runtime placement override is:

```bash
-ot per_layer_token_embd=CPU
```

The first multi-GPU mode is `layer`, because it pipelines layer groups and avoids assuming fast peer-to-peer GPU links. `row` is an experimental comparison. `tensor` mode is intentionally not part of the default sweep because it is experimental and can require FlashAttention, compatible architecture support, and efficient inter-GPU communication.

---

## 4. M0–M4 implementation plan

### M0 — Environment audit

**Inputs:** active Kaggle session.  
**Actions:** inspect `nvidia-smi`, GPU count and memory, CPU/RAM, Python/PyTorch/CUDA, NVCC/CMake/Git, disk free.  
**Pass criteria:** 2 GPUs are visible; each is a T4 with approximately 16 GB memory; CUDA toolchain exists; free space is enough for model assets plus build/cache overhead, or local model paths are supplied.  
**Outputs:** `artifacts/environment.json`.

### M1 — Runtime build and capability check

**Actions:** clone upstream `ggml-org/llama.cpp`, build CUDA backend targeting SM 7.5, save Git commit, inspect runtime help and device list.  
**Build configuration:**

```bash
cmake -S llama.cpp -B llama.cpp/build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_NATIVE=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --config Release -j2 --target llama-server
```

**Pass criteria:** `llama-server` executable exists, device listing contains two CUDA GPUs, and CLI help contains external PLE/shard and multi-GPU options. A successful compile does not prove model compatibility; M2 is the actual load test.  
**Outputs:** build log, Git SHA, executable path, device list.

### M2 — Asset acquisition, model loading, smoke test

**Actions:** resolve/download the IQ3_S backbone and IQ4_NL sidecar, validate file existence and size, launch `llama-server` with PLE on CPU and layer split across both T4s, wait for `/health`, generate one deterministic response.  
**Initial settings:**

- `--n-gpu-layers all`
- `--split-mode layer`
- `--tensor-split 1,1`
- `--ctx-size 1024`
- `--parallel 1`
- `--flash-attn on` (only if exposed by the build)
- `--override-tensor per_layer_token_embd=CPU`
- keep `mmap` enabled; do not pin the entire PLE into RAM

**Pass criteria:** server reaches healthy status and returns non-empty text; both GPUs are visible to `llama.cpp`; logs show PLE sidecar was loaded.  
**Outputs:** model manifest, server log, smoke-test JSON.

### M3 — Optimization experiments

**Primary sweep:**

1. `layer`, FlashAttention on, context 1024.
2. `row`, FlashAttention on, context 1024.
3. `layer`, FlashAttention off, context 1024.
4. `layer`, FlashAttention on, context 2048.
5. Optional native MTP draft mode with 3 draft tokens if the binary exposes those flags and model loading succeeds.

Each configuration is reloaded from a clean server process. The notebook uses the same prompt, generation length, temperature, and request count for each configuration. Failed configurations are recorded with a failure reason; they are not silently dropped.

**Custom microbenchmarks:**

- CUDA pinned vs pageable host-to-device transfer on each visible GPU.
- Trace-driven LRU/LFU cache simulation for PLE-style lookup traces. Synthetic Zipf traces are labelled synthetic; only externally captured real lookup traces may be used for a claim about model PLE locality.

**Pass criteria:** output metrics exist for each successful configuration; resource samples and logs are preserved.  
**Outputs:** runtime CSV, transfer CSV, optional cache-policy CSV.

### M4 — Benchmark and analysis report

**Metrics:**

- TTFT (time-to-first-token, seconds).
- Completion tokens (server-reported where available).
- Decode tokens/s (`completion_tokens / (total_time - TTFT)`).
- Total wall time.
- Prompt and completion token counts.
- Peak GPU memory per device.
- Peak server-process RSS.
- Mean sampled GPU utilization.
- OOM / failed-request indicator.

**Decision rule:** choose the fastest *successful* configuration only after checking it does not exceed available VRAM/RAM and is stable for repeated requests. Report median and interquartile range across repetitions; do not select based on a single run.

**Outputs:** `runtime_benchmark.csv`, `benchmark_summary.json`, `benchmark_report.md`, latency/TPS plots.

---

## 5. Benchmark protocol

1. Use the same GGUF files and PLE sidecar for each runtime configuration.
2. Keep batch/parallelism at one request initially (`--parallel 1`).
3. Use deterministic generation (`temperature=0`, fixed prompt, fixed max tokens).
4. Run one warm-up request before timed measurements.
5. Perform at least three timed repetitions where time permits.
6. Monitor GPU memory/utilization and server RSS throughout a request.
7. Separate compile/download time from model inference time.
8. Record exact Git SHA, model repository/filename, size, and configuration for every result.
9. Re-run the winning configuration at least five times before reporting the final number.
10. Report hardware/driver and Kaggle environment values alongside results.

### Token counting

The OpenAI-compatible streaming endpoint may return a final `usage` event when `stream_options.include_usage` is enabled. If it does not, the benchmark attempts llama.cpp's `/tokenize` endpoint. If neither works, the report marks token count/TPS as approximate rather than presenting it as an exact model-token rate.

---

## 6. Optimization hypotheses

| Hypothesis | Measurement | Expected decision |
|---|---|---|
| Layer split outperforms row split on T4 PCIe interconnect | Decode TPS, TTFT, GPU utilization | Choose only from measured runs |
| FlashAttention reduces prompt/prefill latency | TTFT and prompt processing time | Keep if stable and faster |
| Larger context increases activation/KV pressure | Peak VRAM and OOM | Use smallest context fitting target workload |
| PLE CPU placement avoids GPU OOM | GPU memory, RSS, token rate | Keep CPU PLE if runtime stable |
| Pinned host memory improves DMA throughput | GB/s microbenchmark | Helps justify async transfer research, not direct model TPS claim |
| MTP improves decode throughput | Matched MTP off/on runtime tests | Enable only if measured gain exceeds overhead |
| PLE cache policy reduces random lookup misses | Trace hit-rate / replay latency | Requires real access trace before model-level conclusion |

---

## 7. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Less than ~32–35 GB free scratch disk | Download failure | M0 preflight; attach model assets through Kaggle Dataset or choose larger scratch path |
| 29 GB RAM is tight for 11.52 GB PLE + OS + mappings | OOM / swapping | Memory-map; avoid `--mlock`; context 1024; monitor RSS; close other processes |
| Two T4 GPUs are not unified VRAM | CUDA OOM | Explicit multi-GPU layer split; verify `nvidia-smi` on both devices |
| llama.cpp HEAD changes | Non-reproducible compile | Record Git SHA; pin a tested SHA after first successful run |
| External PLE path or option changes | Load failure | Query repository files; inspect `--help`; use logs and explicit path |
| Custom CUDA feature unsupported | Build/runtime failure | Keep custom microbenchmark independent from inference path |
| MTP flags or MTP tensor unsupported | Server startup failure | Optional experiment only; record and continue baseline |
| Kaggle time/quota limits | Incomplete sweep | Run M0–M2 first, save quick version, then M3/M4 |

---

## 8. Acceptance criteria

### Minimum success

- M0 identifies two T4 GPUs.
- M1 builds CUDA `llama-server` and lists both devices.
- M2 loads backbone + PLE and generates one response.
- M4 writes a CSV and a report with at least one valid runtime benchmark.

### Research-quality success

- At least three successful runtime configurations.
- At least three timed repeats per configuration.
- Peak GPU memory and host RSS captured.
- Exact artifact and llama.cpp revision recorded.
- Best configuration re-run five times.
- Any improvement reported with baseline, median, variance, and limitations.

---

## 9. References

1. Hugging Face, *Welcome Qwen 4: Cutting-edge intelligence on-device*, published 2026-12-04: https://huggingface.co/blog/qwen4
2. `ggml-org/Qwen4-35B-A3B-GGUF` model card: https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
3. `dymoo/Qwen4-35B-A3B-GGUF` sensitivity-guided quantizations: https://huggingface.co/dymoo/Qwen4-35B-A3B-GGUF
4. `unsloth/Qwen4-35B-A3B-GGUF` Engram sidecar notes: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md
5. llama.cpp external PLE / shard documentation: https://github.com/ggml-org/llama.cpp/blob/master/docs/models.md
6. llama.cpp multi-GPU documentation: https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md
7. Kaggle Notebooks documentation: https://www.kaggle.com/docs/notebooks
8. Kaggle announcement: T4x2 availability after P100 retirement: https://www.kaggle.com/product-announcements/735239

The model artifact sizes, architecture, and runtime flags are time-sensitive. Re-check the linked model cards and `llama.cpp --help` when rerunning this project.

---

## 10. Addendum — v2 (prior-art-driven corrections + public API serving)

Researched 2026-12-10/11 against upstream llama.cpp, Hugging Face, GitHub and X. Four v1 assumptions were wrong and are corrected in v2:

1. **Scratch path.** `/kaggle/temp` does not exist on the current Kaggle image (mainaamos) and `/kaggle/working` is ~20GB; measured-working scratch is `/tmp` / `/kaggle/tmp` (~70GB, X @analogalok). v2 probes all candidates (`system.choose_scratch_root`) instead of defaulting to `/kaggle/temp`.
2. **Runtime build.** CUDA 13.x llama.cpp builds abort on T4/driver 580 (PTX unsupported toolchain); every measured T4x2 success uses the **prebuilt CUDA 12.8** release (mainaamos b12977: 50.6 tok/s decode @204,800 ctx, UD-IQ4_XS, MTP2, b512/ub128, f16 KV; jaykayelo b13004). v2 M1 downloads pinned prebuilt main+cudart tarballs (`runtime.download_prebuilt_llama`, tag `b12977` default); source build is fallback only. First-run SM75 JIT is slow — cache matters.
3. **Sweep axes.** `row` split is deprecated upstream (docs/multi-gpu.md) → replaced by `tensor`. Batch size 512→1024 measured +45% decode (mainaamos) → batch axis added; v1's fixed b128 was the single biggest missed lever. MTP depth ≥2 + FlashAttention has an open CUDA illegal-access crash (ggml-org/llama.cpp#33673, sm86/sm89 reproduced, T4 untested) → depth swept 0/1/2 with failures recorded; depth 1 costs ~4–15% vs depth 3 as the safe mitigation. sudoingX measured depth 2 > depth 3 on both test NVIDIA cards (legacy `use_mtp=True` now maps to depth 2).
4. **PLE residency.** Upstream merged external-PLE loading (#31185, b12233) and `TENSOR_READ_LAZY` + follow-up (#27794/#27837); discussion #27864 measured SSD-read PLE ≈ resident for decode (prefill ~halved) and a smart cache no better than OS page cache. The v2 cache simulator (heap LFU, O(log n) eviction, verified against a brute-force oracle) is therefore only meaningful on a real CUDA access trace vs that lazy baseline.

Additional v2 engineering: `configs/default.yaml` is actually loaded (`config.load_config`, built-in fallback); reports render markdown without the optional `tabulate` dependency and include IQR; SSE/nvidia-smi parsing extracted to pure, tested helpers; the 400-retry path checks the error body instead of the request dict; warmups are 2 full-length generations (first-gen buffer allocation measured at 0.11 tok/s unwarmed by prior art).

### 10.1 Public API serving (modelled on kaggle-tpu-lab)

Layout mirrors `kaggle-tpu-lab` (ARahim3): a self-contained kernel script, a stdlib terminal launcher that injects `CFG` via the `__LAUNCHER_CONFIG__` marker line and pushes it with the Kaggle CLI, a notebook packed from the same kernel (`tools/pack_notebook.py`), ntfy phase events (`env/runtime-ready/tunnel-url/weights-downloaded/serving/ready/heartbeat/failed/auto-shutdown`), a Cloudflare quick tunnel opened before weights finish downloading (URL reserved, 502 until READY), a printed READY banner, a self-test generation, and a keepalive loop with heartbeat + auto-shutdown at `keepalive_min` so a forgotten session cannot burn the weekly GPU quota.

Qwen4/T4x2 adaptations: pinned prebuilt CUDA 12.8 runtime; weights `unsloth` (UD-IQ4_XS part1 + engram IQ4_NL sidecar, the measured 200K recipe) or `dymoo` (SG-IQ3_S + same sidecar); server flags `-ot per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU`, f16 KV, `--load-mode none`, MTP depth 2, `--api-key` required (launcher refuses nothing — rather, the kernel refuses to serve unauthenticated through a public tunnel if the build lacks `--api-key`); tunnel protocol `http2` (QUIC frequently fails on Kaggle GPU sessions, jaykayelo); the API key is generated by the launcher, stored only in `~/.qwen4-kaggle.json`, and deliberately excluded from published ntfy events (improvement over the reference, which publishes it).

Prior art consulted: HF blog "Welcome Qwen 4" (2026-12-04; ~3.8B active, 20.5B PLE in layer 2, 10/40 full-attention layers, MTP +22% on M5); ggml-org PR #31185, discussions #27864, issue #33673; github.com/mainaamos/qwen4-35b-200k-kaggle-t4x2, jaykayelo/qwen4-35b-a3b-free-gpu, AfroPK/qwen4-kaggle-2xt4, sudoingX/qwen4-35b-mtp, lifeidle/Qwen4-35B-A3B-Benchmarks (BF16 KLD matrix — quality prior art, not repeated here); X @Alibaba_Qwen launch thread and @analogalok Kaggle scratch/bypass posts. Third-party "Strata-class" engines claim 2–3× llama.cpp speeds on faster cards; they are segregated as a different engine family in the lifeidle matrix and are not treated as T4x2/llama.cpp baselines.

### 10.2 Measured results (2026-12-11, Kaggle T4x2, streaming 256-token prose / server predicted_per_second on code prompt)

| Config | Stream tok/s | Predicted tok/s |
|---|---|---|
| layer, UD-IQ4_XS, MTP off, b12977 | 49.6 | 40.0 |
| layer, UD-IQ4_XS, MTP-ext depth2, b12977 | 53.3 | 43.4 |
| tensor, UD-IQ4_XS, MTP off, b12977 | 54.6 | 42.3 |
| tensor + vendored NCCL + P2P, b12977 | 52.6 | 42.0 |
| layer, IQ2_XS, PLE-on-GPU, b12977 | 49.0 | 43.3 |
| tensor, IQ2_XS, PLE-on-GPU, b13146 | 48.9 | 41.6 |
| layer, UD-IQ4_XS, MTP off, b13146 | 53.5 | 41.4 |
| tensor, UD-IQ4_XS, MTP-ext depth2, b13146 (packaged default) | 56.4 | 48.7 |
| tensor, UD-IQ3_S, MTP-ext depth2, b13146 | 49.9 | 47.8 |
| tensor, UD-IQ4_XS, MTP off, parallel=2 | 53.2 single / 59.9 aggregate (2 streams) | 42.9 |
| DFlash block15, layer, b12977 | 26–35 | 26.2 (rejected: 34% acceptance) |

Root-cause findings: (1) missing `libcublas.so.12` beside `libggml-cuda.so` made ggml silently fall back to the CPU backend (3.5–5.0 tok/s) — fixed by copying the whole cudart `lib*.so.12*` family, setting `LD_LIBRARY_PATH`, and hard-failing when `--list-devices` shows 0 CUDA devices; (2) prebuilt llama.cpp has no usable NCCL (`NCCL not compiled in; falling back to internal AllReduce`), which caps tensor-mode gains at ~+10% — vendoring libnccl at runtime does not help a binary built without it, hence the source-build milestone in `fork/README.md`; (3) decode on sm75 is latency/launch-bound rather than pure bandwidth (IQ2_XS + PLE-on-GPU ≈ IQ4_XS), and MTP-ext acceptance was 88% (prose) / 80% (code) for only +8–20% end-to-end. Writing a replacement engine from scratch was assessed and rejected: the fork-and-specialize path in `fork/README.md` (M1 source+NCCL bench, M2 graph/fusion A/B via `GGML_CUDA_DISABLE_GRAPHS`/`GGML_CUDA_DISABLE_FUSION`, M3 fused PLE gather, M4 MoE GEMV tuning) is the measurable route toward and beyond 100 tok/s. No git commits/pushes/PRs are made in the fork without explicit user confirmation (per fork AGENTS.md).
