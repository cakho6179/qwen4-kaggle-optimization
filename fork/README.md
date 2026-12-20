# Fork: llama.cpp specialized for Kaggle T4x2 (sm75)

Local clone of ggml-org/llama.cpp at tag b13146 (ade3100), cloned 2026-12-11
into `fork/llama.cpp` (shallow, unmodified upstream tree). Goal: beat the
measured llama.cpp prebuilt ceiling on Kaggle GPU T4x2 for Qwen4-35B-A3B
through targeted sm75 work, not a from-scratch engine rewrite.

Status: no commits yet. Per fork/llama.cpp/AGENTS.md, any git commit/push/PR
needs explicit user confirmation first. Changes stay as working-tree patches
plus A/B evidence from Kaggle bench kernels.

## Measured baseline on Kaggle T4x2 (this project, 2026-12-11)

Streaming tok/s over a tunnel (256-token prose generation, median of stable
runs) and server-side `predicted_per_second` (192-token code generation):

| Config | Stream tok/s | Predicted tok/s |
|---|---|---|
| layer, UD-IQ4_XS, MTP off, b12977 | 49.6 | 40.0 |
| layer, UD-IQ4_XS, MTP-ext depth2, b12977 | 53.3 | 43.4 |
| tensor, UD-IQ4_XS, MTP off, b12977 | 54.6 | 42.3 |
| tensor + NCCL-vendored + P2P, b12977 | 52.6 | 42.0 |
| layer, IQ2_XS, PLE-on-GPU, b12977 | 49.0 | 43.3 |
| tensor, IQ2_XS, PLE-on-GPU, b13146 | 48.9 | 41.6 |
| layer, UD-IQ4_XS, MTP off, b13146 | 53.5 | 41.4 |
| tensor, UD-IQ4_XS, MTP-ext depth2, b13146 (packaged default) | 56.4 | 48.7 |
| DFlash block15, layer, UD-IQ4_XS | 26-35 | 26.2 (rejected) |
| CPU fallback (missing libcublas.so.12), any config | 3.5-5.0 | n/a (bug, fixed in packaging) |

Prior-art reference on the same hardware class: mainaamos/qwen4-35b-200k-kaggle-t4x2
measured 50.6 tok/s decode (server timings, 204800 ctx, UD-IQ4_XS, MTP2, b512).
Our packaged default is in that class; 100 tok/s was not reached with
configuration-only changes. Tensor only gained ~10% because the prebuilt
binary has no usable NCCL (`NCCL not compiled in; falling back to internal
AllReduce`, ggml-cuda.cu) and reductions go through the host.

## Milestones (each gated on measured A/B, ASCII-only code)

M1. Source build vs prebuilt (DONE 2026-12-11, fork/bench_kernel.py on Kaggle T4x2):
    built b13146 sm75-only + NCCL (GGML_CUDA_NO_VMM=ON fallback: apt toolkit
    lacks the CUDA::cuda_driver stub target; built binary also needs a
    <=12.8 runtime - apt CUDA 13.0 fails with "driver version insufficient"
    on the Kaggle driver, pip cu12 wheels are the reliable toolkit path).
    llama-bench tg128: prebuilt tensor 53.74 vs built tensor 52.64 tok/s
    (pp512: 1210 vs 1172) - gate FAILED, no adoption on tensor evidence.
    built layer 51.86 vs prebuilt layer 32.74 is anomalous (prebuilt layer
    bench contradicts its own 49-54 tok/s server measurements) and is NOT
    adopted without a server-level A/B. M1b (DONE): build_artifact_kernel
    packages the sm75 build as llama-sm75.tar.gz (1.11GB incl. CUDA libs) in
    a cache kernel output; serve kernels auto-detect it under /kaggle/input.
    Server A/B (tensor x MTP-ext2, ctx32768): built 54.6 stream / 49.4
    predicted vs prebuilt 56.4 / 48.7 - parity on speed, but built binary
    skips first-run JIT (self-test 2s vs ~145s). Prebuilt remains the
    packaged default; built tarball stays available via --cache-kernel.
    Note: apt CUDA 13.0 toolkit binaries need their runtime libs shipped in
    the tarball (libcudart.so.12) or the serve VM fails to load them; pip
    cu12 toolkit assembly is preferred when PyPI DNS cooperates.

M2. CUDA-graph / fusion A/B on prebuilt (first datapoint pending):
    same packaged config with GGML_CUDA_DISABLE_GRAPHS=1. Result decides
    whether persistent-graph work is worth anything on sm75.

M3. PLE fused gather (only for PLE-on-GPU configs): today the n-gram hash
    runs host-side in llm_graph_input_qwen4exp_ple::set_input and rows are
    uploaded + ggml_get_rows per step (src/models/qwen4exp.cpp). A fused
    CUDA path needs a new ggml op with CPU reference + test-backend-ops
    cases per upstream conventions; gate on greedy-parity vs upstream and
    bench. Only start if M1/M2 data shows launch/sync overhead matters.

M4. MoE GEMV sm75 tuning (mmvq variants for IQ2/IQ4 expert types): only
    with llama-bench + test-backend-ops perf data per shape. No new ggml
    types without the full justification package (perplexity/KLD vs
    similar sizes) - reuse existing IQ types.

## How to run the M1 bench

    S="${KAGGLE_ACC_SCRIPT:-<path-to-your-multi-account-helper>}"
    python $S wrap fork/bench_kernel.py <alias> qwen4-forkbench --gpu -- --out {working}
    python $S push kaggle/kernels_generic/qwen4-forkbench-<alias> --acc <alias> --gpu
    # results: kernel output results.json (weights stay in /tmp, never relayed local)

Output discipline: bench kernels write only results.json to /kaggle/working;
model files live in /tmp scratch and are never downloaded to the local machine.
