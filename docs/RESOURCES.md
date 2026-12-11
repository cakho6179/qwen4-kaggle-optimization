# Resources inventory — accounts, Kaggle kernels, links

This project on GitHub: https://github.com/cakho6179/qwen4-kaggle-optimization

Compiled 2026-12-11. Ground rule (per user instruction): model weights and
built artifacts live **only on Kaggle** (kernel outputs / datasets mounts);
nothing model-sized is relayed to this local machine. Only small JSON
results/manifests and logs are downloaded for diagnosis.

## Accounts (skill kaggle-multi-account, `~/.kaggle_accounts/`)

| Alias | Kaggle user | Profile | GPU quota note (2026-12-11) |
|---|---|---|---|
| main (=acc5) | snnguynvnk19hl | https://www.kaggle.com/snnguynvnk19hl | Exhausted (30 h/week) |
| acc1 | hytahy | https://www.kaggle.com/hytahy | OK |
| acc2 | tthiutoko | https://www.kaggle.com/tthiutoko | OK |
| acc3 | noskaiser | https://www.kaggle.com/noskaiser | Exhausted (30 h/week) |
| acc4 | lanpana | https://www.kaggle.com/lanpana | OK |
| acc6 | lcdngth | https://www.kaggle.com/lcdngth | OK |
| acc7 | tthiutdkd | https://www.kaggle.com/tthiutdkd | Exhausted (push rejected) |
| acc8 | chutrntrnhhong | https://www.kaggle.com/chutrntrnhhong | **No GPU entitlement observed 2026-12-11** (two sessions without nvidia-smi/GPU + DNS dead) — removed from this project's GPU rotation; account retained in the skill registry for CPU/other projects. Its 5 qwen4 kernels created here were deleted 2026-12-11; unrelated pre-existing kernels (climx/st2/cp/s26/tweet-*) untouched. |
| acc9 | honchau | https://www.kaggle.com/honchau | Exhausted (push rejected) |

Credentials live in `~/.kaggle_accounts/home<N>/.kaggle/kaggle.json` (per
account, fake HOME) and `~/.kaggle/kaggle.json` (main). Never print/copy keys.
Check all: `python ~/.claude/skills/kaggle-multi-account/scripts/kaggle_acc.py accounts --check`

## Serve kernels (`qwen4-t4x2-serve`, GPU T4x2, via launch.py)

| Account | Link | Last config measured |
|---|---|---|
| acc1 hytahy | https://www.kaggle.com/code/hytahy/qwen4-t4x2-serve | layer, IQ4_XS, MTP off, b13146 -> 53.5 tok/s stream (ended keepalive) |
| acc2 tthiutoko | https://www.kaggle.com/code/tthiutoko/qwen4-t4x2-serve | layer, IQ4_XS, MTP-ext2, b12977 -> 53.3 / 43.4 |
| acc4 lanpana | https://www.kaggle.com/code/lanpana/qwen4-t4x2-serve | tensor, graphs-off A/B -> 47.1 / 44.4 (ended) |
| acc6 lcdngth | https://www.kaggle.com/code/lcdngth/qwen4-t4x2-serve | **current: self-built sm75 binary, tensor+MTP-ext2 -> 54.6 / 49.4** |

Best packaged config (prebuilt): tensor x b13146 x MTP-ext2 = **56.4 stream / 48.7 predicted** tok/s.

## Cache kernels (CPU, weights stored as kernel output ON Kaggle; serve mounts via kernel_sources)

Plan + ledger: `cache/plan.json`, `cache/jobs.json` (refs only, no keys).
Local mirror of scripts: `cache/fetch_weights.py`.

| Account kernel | Link | Content | Status |
|---|---|---|---|
| acc1 hytahy/qwen4-cache-engram | https://www.kaggle.com/code/hytahy/qwen4-cache-engram | engram IQ4_NL 11.52GB | COMPLETE |
| acc2 tthiutoko/qwen4-cache-unsloth-iq3s | https://www.kaggle.com/code/tthiutoko/qwen4-cache-unsloth-iq3s | UD-IQ3_S core 18.28GB | COMPLETE |
| acc3 noskaiser/qwen4-cache-dymoo-iq3s | https://www.kaggle.com/code/noskaiser/qwen4-cache-dymoo-iq3s | SG-IQ3_S 18.28GB | COMPLETE |
| acc4 lanpana/qwen4-cache-sc117-iq2xs | https://www.kaggle.com/code/lanpana/qwen4-cache-sc117-iq2xs | SC117 IQ2_XS core 12.95GB | COMPLETE |
| acc6 lcdngth/qwen4-cache-atomicchat-iq3s | https://www.kaggle.com/code/lcdngth/qwen4-cache-atomicchat-iq3s | AtomicChat AD-IQ3_S core (chunked) | COMPLETE |
| acc7 tthiutdkd/qwen4-cache-unsloth-iq4xs | https://www.kaggle.com/code/tthiutdkd/qwen4-cache-unsloth-iq4xs | UD-IQ4_XS core (chunked) | COMPLETE |
| acc8 chutrntrnhhong/qwen4-cache-sc117-iq4xs | (deleted 2026-12-11) | SC117 IQ4_XS core | ERROR x3 (HF egress from that VM) — kernel deleted with acc8 removal from rotation; redundant with acc7 unsloth-iq4xs |
| acc9 honchau/qwen4-cache-atomicchat-iq2xs | https://www.kaggle.com/code/honchau/qwen4-cache-atomicchat-iq2xs | AtomicChat AD-IQ2_XS core | COMPLETE |

Serve-side mount: `launch.py serve --cache-kernel <user>/<slug>` (same account
only) or notebook env; kernel searches /kaggle/input/** first, reassembles
*.partNNN chunks, falls back to HF download.

## Fork build kernels (CPU build -> tarball artifact on Kaggle)

| Account kernel | Link | Status / result |
|---|---|---|
| acc8 chutrntrnhhong/qwen4-forkbench | (deleted 2026-12-11) | ERROR v3 (nvcc missing / PyPI DNS) - superseded by acc6 run, deleted with acc8 removal |
| acc6 lcdngth/qwen4-forkbench | https://www.kaggle.com/code/lcdngth/qwen4-forkbench | COMPLETE: prebuilt tensor tg128 53.74 vs built tensor 52.64 tok/s (M1 gate failed) |
| acc8 chutrntrnhhong/qwen4-build-sm75 | (deleted 2026-12-11) | ERROR v1 (apt timeout) - superseded by acc6 v3 artifact, deleted with acc8 removal |
| acc6 lcdngth/qwen4-build-sm75 | https://www.kaggle.com/code/lcdngth/qwen4-build-sm75 | COMPLETE v3: llama-sm75.tar.gz 1.11GB (built binary + CUDA libs) - currently mounted by acc6 serve |
| acc8 chutrntrnhhong/qwen4-diag | (deleted 2026-12-11) | ERROR after printing env diag (no nvcc anywhere in image) - purpose served, deleted with acc8 removal |

Scripts: `fork/bench_kernel.py`, `fork/build_artifact_kernel.py`, `fork/diag/`.
Fork source clone (local, unmodified upstream +0 patches so far):
`fork/llama.cpp` @ b13146 = https://github.com/ggml-org/llama.cpp/commit/ade310008647ae40fd48287d0eab6563c061fc31
Build logs/outputs are retrieved with `kernels logs` / `kernels output`
(results.json + manifest.json only; model files stay in Kaggle /tmp).

## External sources

- llama.cpp releases: https://github.com/ggml-org/llama.cpp/releases/tag/b13146 (CUDA 12.8 assets used)
- Weights: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF ·
  https://huggingface.co/dymoo/Qwen4-35B-A3B-GGUF ·
  https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF ·
  https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF ·
  https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF
- Issues/PRs: llama.cpp#31185 (external PLE), #27794/#27837 (TENSOR_READ_LAZY),
  discussion #27864 (PLE SSD offload), issue #33673 (MTP crash), #27833 (DFlash+tensor)
- Prior art: https://github.com/mainaamos/qwen4-35b-200k-kaggle-t4x2 ·
  https://github.com/jaykayelo/qwen4-35b-a3b-free-gpu ·
  https://github.com/AfroPK/qwen4-kaggle-2xt4 ·
  https://github.com/lifeidle/Qwen4-35B-A3B-Benchmarks ·
  https://github.com/ARahim3/kaggle-tpu-lab (local copy: D:\05_Resources\kaggle-tpu-lab)

## Local state (ephemeral, recreate anytime)

- `~/.qwen4-kaggle.json` — launcher state (kernel ref, ntfy topic, API key, acc) for the most recent `launch.py serve`; overwritten each launch.
- `cache/jobs.json` — kaggle-multi-account ledger for cache/fork kernels (refs + status only).
- Ephemeral tunnel endpoints are printed by each serve kernel READY banner and in `launch.py status` output while the kernel lives (keepalive <=120 min by default); they expire with the session by design.

## What changed vs the original kit, and measured effect

| Change | Before | After (measured) |
|---|---|---|
| Runtime: source-build only, HEAD unpinned | compile-or-fail, CUDA13 PTX risk | pinned prebuilt b13146 (or mounted sm75 build); 49.6 -> 53.5 tok/s layer |
| Missing cublas fix + CUDA device gate | silent CPU fallback 3.5-5 tok/s | copy full lib*.so.12* family + fail if 0 CUDA devs -> correct GPU path |
| Scratch default `/kaggle/temp` (nonexistent) | M0/M2 fail on current image | probe /tmp, /kaggle/tmp, /kaggle/temp, /kaggle/working |
| Sweep: layer/row, b128, MTP bool depth3 | row deprecated upstream; batch lever missed | tensor tested (+10%), batch axis, MTP depth sweep 0/1/2 + external -md best combo 56.4/48.7 |
| Warmup 1x32tok, repeats 2 (notebook) vs 3 (src) | first-gen nonsense (0.11 tok/s class) | 2 full warmups, repeats>=3 (winner >=5) |
| config yaml unused; tabulate crash risk; stream_options retry bug; LFU O(n*cap) | orphan config, fragile report, blind retry | config loaded w/ fallback, manual md tables + IQR, body-checked retry, heap LFU (oracle-tested) |
| No serving story | localhost only | kernel+launcher+ntfy+tunnel+keepalive (kaggle-tpu-lab pattern), API-key auth, tensor->layer fallback |
| Weights re-downloaded every run | HF download ~3 min/run, rate-limit risk | CPU cache kernels per account on Kaggle only; serve mounts via kernel_sources |
| Fork path | none | fork/ clone + bench/artifact kernels; M1 gate measured (built≈prebuilt tensor), M1b artifact live A/B 54.6/49.4 |
