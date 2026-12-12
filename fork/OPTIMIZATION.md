# Optimization path beyond the packaged serve (separate from the running system)

Status: microbench (`opt/microbench_kernel.py`) pushed to an idle bench
account and waiting for a GPU slot; flag A/B kernel
(`fork/ab_bench_kernel.py`: base vs MTP2 vs KV-q8_0 vs ngram-mod on prebuilt
b13146) written and ready to push next slot. Nothing here replaces the packaged
default (`tensor x UD-IQ4_XS x b13146 x external MTP depth2`, 56.4 tok/s
streaming measured) until a change beats it on the same bench and is
promoted deliberately. The live serve (acc1, uncensored) is untouched.

## Roofline: why 1000 tok/s decode is not a config problem

Decode is memory-bandwidth bound. Qwen4-35B-A3B activates ~3B params/token.
2x T4 aggregate HBM bandwidth is 2 x 320 GB/s = 640 GB/s (tensor-split reads
shard weights from both cards). Active bytes/token and ceilings:

| Quant | Active bytes/token | Target-pass ceiling | With ideal MTP x1.74 |
|-------|-------------------|---------------------|----------------------|
| UD-IQ4_XS (~4.8 bit) | 1.80 GB | 356 tok/s | ~619 tok/s |
| UD-IQ3_S (~3.9 bit) | 1.46 GB | 438 tok/s | ~761 tok/s |
| UD-IQ2_XS (~2.7 bit) | 1.01 GB | 632 tok/s | ~1100 tok/s |

Measured packaged IQ4_XS: 56.4 tok/s streaming = **16% of the bandwidth
ceiling** (17.7 ms/token vs a 1.0 ms/token budget at 1000 tok/s). Conclusions:

- Sustained general-purpose 1000 tok/s decode is **above the IQ4/IQ3
  roofline for any engine on 2x T4**, and only borderline-theoretical at
  IQ2_XS with near-zero overhead. It is not reachable by flags.
- The exploitable gap is the other 84%: overheads between memory reads —
  PLE/Engram gathers served from CPU RAM (lazy-read table), per-layer
  kernel-launch and synchronisation latency, tensor-split all-reduce over
  PCIe, attention + sampling + server overhead. Realistic optimized target:
  **150-300 tok/s decode** (3-5x) at IQ4/IQ3, more at IQ2_XS.
- **Effective** tok/s can exceed 1000 on repetitive output (code edits,
  log lines) with n-gram speculative drafting: near-free draft tokens from
  context matches multiply tokens per target pass. This is workload
  dependent and must be reported as such.
- **Prefill** 1000+ tok/s is a separate, credible target: prefill is a
  batched-GEMM problem (measured ~515 tok/s at 61K tokens today).

## Ranked attack list (bench-gated, in order)

1. **Measure where the 17.7 ms goes** (`opt/microbench_kernel.py`, sm75):
   PLE random gather CPU-pinned vs GPU-resident vs peer-GPU; grouped-GEMV
   achieved GB/s per GPU; 2-GPU all-reduce latency for one hidden vector;
   empty-kernel launch overhead. No fork changes until these numbers exist.
2. **PLE/Engram gather on GPU** (fork M3): shard the 11.52 GiB table across
   both T4s (fits at IQ2_XS/IQ3_S alongside sharded weights; at IQ4_XS only
   with layer split + partial residency). Today the table is CPU-resident
   and read lazily per token — a serial PCIe latency chain in every layer.
3. **Fused MoE GEMV for sm75** (fork M4): one kernel over top-k experts
   instead of per-expert launches; vectorised IQ4/IQ2 dequant in-register.
4. **N-gram speculative A/B on serve** (no fork work): `--spec-type ngram-mod`
   (b13146 supports ngram-simple/mod/map-k/map-k4v/cache; kernel now exposes
   ngram-mod/ngram-simple, no draft download). Expect wins on repetitive
   coding text, neutral-to-negative on prose. Measure both.
5. **KV cache q8_0 deep-context A/B** (`--kv q8_0`): decode at 61K depth was
   35.7 tok/s (f16) vs 54.9 short-prompt — re-measure depth with halved KV
   traffic. One flag on the packaged serve.
6. **MTP depth sweep** (`--mtp 1/3/4` vs default 2) and **newer draft types**
   visible in b13146 (`draft-eagle3`, `draft-dspark`, `ngram-cache`): only
   when matching draft weights for Qwen4 are published.
7. **Prefill tuning**: larger `-ub` (2048) and batch for long prompts;
   target >=1000 tok/s prefill at 61K.

Already measured and rejected (do not revisit without new evidence):
CUDA graphs off (-10%), NCCL/P2P on tensor mode (slower), DFlash
(26-35 tok/s, 34% acceptance at depth 7).

## Gates

- Microbench numbers first (this doc's table gets measured columns).
- Each fork change: llama-bench tg128 + pp512 and a live serve A/B at
  ctx 204800, short and ~61K depth, before promotion.
- Promotion means changing the packaged default in `launch.py` +
  `kernel/serve_qwen4.py` together, with the measured table in README.
- The IQ2_XS + PLE-on-GPU configuration trades quality for speed; any
  default change toward it must state the quality trade explicitly.
