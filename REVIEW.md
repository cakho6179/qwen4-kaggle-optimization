# Review — Qwen4 Kaggle T4x2 system (2026-12-11)

Measured review of the packaged system. All speed figures are tok/s on
Kaggle GPU T4x2, streaming unless noted as server `predicted_per_second`.

## Architecture in one paragraph

Benchmark route (notebook M0-M4) and serve route (kernel + launcher) share
the same pinned llama.cpp runtime and GGUF weights. Serving: Kaggle script
kernel downloads pinned prebuilt (or mounts a self-built sm75 tarball /
cached weights via kernel_sources), launches llama-server with the PLE
table on CPU, opens a Cloudflare tunnel early, publishes ntfy phase events,
prints a READY banner, self-tests, then keepalives with heartbeats and
auto-shutdown. Locally, `launch.py` (serve/status/stop/doctor) and the
optional chatbot UI (`chatbot/server.py`) sit in front of the tunnel.

## What is strong

- Correctness gates that fail loudly: CUDA device count (catches the silent
  CPU fallback that cost 3.5 tok/s), 2xT4 check with torch fallback, disk
  preflight, capability checks on `--help`.
- Measured configuration discipline: every packaged default traces to a
  same-session A/B on the target hardware (see README results table).
- Honest separation of measured vs synthetic results (cache simulator,
  microbenchmarks are labelled and never presented as model TPS).
- Weights/artifacts stay on Kaggle; local disk only ever sees small JSON.

## Weaknesses found in this review (fixed in this pass marked FIXED)

Terminal/UX:
- `launch.py status` re-rendered the last 8 events on every call (noise
  repeated). FIXED: dedupe by last-rendered timestamp persisted in state.
- No way to ask "is everything healthy?" in one command. FIXED: `launch.py doctor`.
- Quick tunnels rotate the hostname every restart, breaking saved client
  configs. FIXED (opt-in): named Cloudflare tunnel via
  `--tunnel-token`/`--tunnel-domain` (or env), endpoint stable across restarts.
- API key rotated every launch, forcing client reconfiguration. FIXED
  (opt-in): stable key via `--api-key` or `QWEN4_API_KEY` env.
- Kernel/watcher banners do not deduplicate (kernel READY banner + launcher
  banner) — cosmetic, left as is (different audiences).

Core/performance (measured ceilings, not regressions):
- Single-stream decode is latency/launch-bound on sm75: quant bits
  (IQ2/IQ3/IQ4), PLE placement, NCCL-vendored tensor, and DFlash all failed
  to move past ~56 tok/s streaming. Upstream b13146 already contains the
  major fusions (gate/up MMVQ, GDN prologue, SSM conv, hyper-connections)
  and CUDA graphs (+10% measured). Remaining fork levers are custom
  tensor-path/MoE fusion work (fork/README M3/M4) — multi-hour, bench-gated.
- Tensor mode gains only ~10% despite correct MoE sharding in llama-model;
  reductions/meta-backend overhead eats the parallelism. NCCL-linked source
  build measured parity (52.6 vs 53.7 tg128), so comms are not the limiter.

Code hygiene:
- Three copies of core logic (src package, benchmark notebook cells,
  serve kernel) — drift risk mitigated by tests only for profiles/commands;
  kernel remains a deliberate self-contained snapshot (Kaggle pushes one file).
- `scripts/measure_endpoint.py` and `scripts/measure_concurrent.py` share
  streaming-loop logic (small duplication, accepted for script simplicity).
- `launch.py` is ~520 lines single file: serve/status/stop/doctor/config in
  one module. Acceptable for a launcher; split only if it grows further.

Security:
- Tunnel endpoint is public by design; protection is the per-run API key
  (never published to ntfy; ready events carry no key). Stable-key reuse is
  opt-in and should stay on trusted tunnels only.
- Chatbot `fetch_url` tool executes on the host running the chatbot;
  documented as personal-localhost use, binds 127.0.0.1 by default.
- No secrets in git: `.gitignore` covers state files, ledgers, bundles,
  fork clone, weights and artifacts; pre-commit scan found no real tokens.

## Recommendation

Keep the packaged default (tensor x b13146 x external MTP depth2, 56.4/48.7)
for serving, UD-IQ4_XS as the normal pick and SC117 abliterated UD-IQ4_XS
(`--weights uncensored`) as the uncensored pick. Spend further performance
effort only via bench-gated fork kernels (fork/README M3/M4); spend UX
effort on named tunnels + stable keys (done) rather than more config sweeps.
