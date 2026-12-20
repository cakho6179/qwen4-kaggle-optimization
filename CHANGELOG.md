# Changelog

All notable changes to `qwen4-kaggle-optimization` are documented here.

## [0.3.0] - 2026-12-19

### Added
- Unified console entrypoint `qwen4-kaggle` (`[project.scripts]`) covering `version`, `backends`, `gateway` (with `--upstream` optional auto-discovery from `~/.qwen4-kaggle*.json`), and delegating `serve`/`status`/`doctor`/`stop`/`setup-opencode` (`launch.py`), `check` (`scripts/check_endpoint.py`), `bench` (`scripts/measure_endpoint.py`), and `niah` (`scripts/eval_niah.py`).
- Quota/slot auto-failover via `launch.py serve --acc auto` (deduplicates Kaggle users, respects `skip_auto`/`internet`, prefers accounts matching `cached_profiles`).
- Versioned benchmark dataset (`benchmarks/t4x2_baseline.json`) powering data-driven `scripts/plot_benchmarks.py --data ...`.
- Measured Kaggle 2× Tesla T4 `sm75` CUDA microbenchmark dataset (`benchmarks/sm75_microbench.json`, `2026-12-20`): 2.88 µs launch, 231.9 GB/s naive row-sharded GEMV, 0.379 µs GPU vs 5.361 µs CPU-pinned 64 KiB gather (14.1×), 16.91 µs P2P all-reduce.
- Pluggable compute backend layer (`src/qwen4kaggle/backends.py`): `KaggleT4x2Backend`, `ColabT4Backend`, `LocalLlamaBackend`, TOML/JSON account metadata loader, and quota/cache-locality-aware `select_account`.
- Resilient OpenAI-compatible inference gateway (`src/qwen4kaggle/gateway.py`) with per-upstream circuit breaker (`closed`/`open`/`half_open`), automatic failover on connection errors and HTTP 502/503/504, constant-time Bearer auth, `/healthz`, and Prometheus `/metrics`.
- Thread-safe telemetry collector (`src/qwen4kaggle/telemetry.py`) with bounded rolling windows for TTFT, TPOT, and end-to-end latency quantiles (`p50`/`p95`/`p99`) plus optional JSONL request logging (no prompts or secrets).
- Canonical profile module (`src/qwen4kaggle/profiles.py`) with strict 3-way parity tests against `launch.py` and `kernel/serve_qwen4.py`.
- Long-context Needle-in-a-Haystack (NIAH) recall + latency gate (`scripts/eval_niah.py`).
- Publication-quality vector SVG/PDF/PNG benchmark and roofline plot generator (`scripts/plot_benchmarks.py`) plus pure-vector architecture diagram (`assets/architecture.svg`).
- GitHub Actions CI (`.github/workflows/ci.yml`: Python 3.10–3.13 pytest, AST/notebook validator, ruff, serve-notebook sync check, secret scan), issue/PR templates, `CONTRIBUTING.md`, `SECURITY.md`, and public `docs/architecture.md` + `docs/engineering-notes.md`.

### Changed
- `scripts/measure_endpoint.py` and `scripts/measure_concurrent.py` now reuse `qwen4kaggle.benchmark.parse_sse_event` and `qwen4kaggle.telemetry.percentiles`, add TTFT/TPOT/ITL quantile reporting, and support `--json-out`.
- `launch.py serve --idle-stop-min` now defaults to `30` minutes (pass `0` to disable) to protect weekly GPU quota.
- `launch.py` `_find_kaggle_acc()` now checks `~/.gemini/config/skills/kaggle/scripts/kaggle_acc.py` before `~/.claude/skills/`.
- `opt/microbench_kernel.py` now probes `cudaDeviceCanAccessPeer` before enabling peer access and falls back to host-staged all-reduce when P2P is unavailable (v3-p2p-safe).
- Updated `pyproject.toml` with `[tool.pytest.ini_options]` and `[tool.ruff]` so bare `pytest` runs cleanly without descending into `fork/llama.cpp`.
- `scripts/validate_project.py` now checks syntax across `chatbot/`, `cache/`, `opt/`, and top-level `fork/*.py`, plus enforces pure-ASCII purity on Kaggle kernel scripts.
- `.github/workflows/ci.yml` expands `ruff check` to Kaggle kernel scripts and adds local absolute-path checks alongside secret regex scanning.
- Sanitized machine-specific WSL path in `opt/colab/README.md` and updated SSRF guard notes in `chatbot/README.md`.

### Fixed
- `kernel/serve_qwen4.py` now runs warm-up `self_test()` *before* emitting `ready` (adds `warming-up` phase and reports `self_test_ok` / `self_test_secs`), preventing clients from stalling on the 2–3 minute first-shape CUDA JIT.
- `launch.py` no longer prints contradictory Ctrl-C guidance on `ready` and waits until `ready` (not `tunnel-url`) before starting the local Chatbot UI.
- `chatbot/server.py` `fetch_url` tool now enforces SSRF protection (blocks loopback, RFC1918, link-local, metadata, IPv4-mapped IPv6, credentials, and unsafe HTTP redirects by default).
- Removed a real account username example from `RUNNING.md`.

## [0.2.0] - 2026-12-11
- Measured serving defaults on Kaggle T4×2 (`tensor` × `UD-IQ4_XS` × `b13146` × external MTP depth 2: 56.4 tok/s streaming / 48.7 predicted).
- Added terminal launcher, Cloudflare tunnel, ntfy progress channel, local chatbot UI, OpenCode auto-config, weight cache kernels, and sm75 fork benchmark kernels.
