# Running guide

Everything runs on Kaggle's free GPU T4x2 tier; this machine only needs
Python + the Kaggle CLI. The server auto-stops after `--keepalive-min`
(default 480 min) so a forgotten session does not burn quota.

## 0. Prerequisites

### 0.1 Kaggle account + API token (`kaggle.json`)

1. Create/access your Kaggle account and complete **phone verification**
   (Settings → Phone Verification). Without it, GPU sessions and Internet
   access in kernels are disabled — pushes fail or sessions start CPU-only.
2. Install the CLI: `pip install kaggle`
3. On kaggle.com go to **Settings → API → Create New Token**. Your browser
   downloads `kaggle.json` containing `{"username": "...", "key": "..."}`.
   **Treat that file as a password**: never commit it, never paste it into
   chats/issues, never `cat` it into logs.
4. Place it where the launcher looks — **recommended: inside this project**
   in the `kaggle/` folder (`kaggle/kaggle.json`, gitignored so it can never
   be committed). The launcher auto-detects it before the home directory:
   ```powershell
   # Windows (PowerShell), from the project root
   Copy-Item "$env:USERPROFILE\Downloads\kaggle.json" ".\kaggle\kaggle.json"
   ```
   ```bash
   # Linux/macOS, from the project root
   cp ~/Downloads/kaggle.json ./kaggle/kaggle.json
   ```
   Standard home locations also work and remain the fallback:
   `%USERPROFILE%\.kaggle\kaggle.json` (Windows) or `~/.kaggle/kaggle.json`
   (Linux/macOS), or anywhere via the `KAGGLE_CONFIG_DIR` environment variable.
   Resolution order: `KAGGLE_CONFIG_DIR` -> `./kaggle/kaggle.json` -> `~/.kaggle/kaggle.json`.
5. Verify (prints your username; do not print the key itself):
   ```bash
   python -m kaggle config view
   python -m kaggle kernels list -m --page-size 1   # should list your kernels without auth errors
   ```

This repo's `.gitignore` already excludes `kaggle.json`, `access_token*`
and `.kaggle/` so credentials cannot be committed by accident.

### 0.2 Runtime prerequisites

- Python 3.10+ and `git`.
- Optional, for a stable public hostname: a domain on Cloudflare with a
  named tunnel token (see "Stable hostname + key" in section 1).

### 0.3 Optional: multiple Kaggle accounts

Each account has its own weekly GPU quota (~30 h). To spread load, keep one
`kaggle.json` per account under a per-account fake HOME and point the
launcher at your multi-account helper script:

```bash
export KAGGLE_ACC_SCRIPT=/path/to/your/kaggle_acc.py   # optional helper, not bundled
python launch.py serve --acc <alias>                    # e.g. --acc acc3
```

Without the helper, `--acc` fails with a clear message and the main account
(`~/.kaggle/kaggle.json`) is used. Never store account keys inside this repo.

## 1. Serve a public API (terminal — recommended)

```bash
git clone https://github.com/cakho6179/qwen4-kaggle-optimization.git
cd qwen4-kaggle-optimization

python launch.py serve --context 32768     # quick test first (~15 min to READY)
python launch.py status                    # progress + endpoint (only new events)
python launch.py doctor                    # auth / state / endpoint health in one screen
python scripts/check_endpoint.py           # smoke-test /v1/models + one chat call
python launch.py stop                      # terminate the GPU session when done
```

Healthy startup prints phase progress (`env -> runtime-ready -> tunnel-url
-> weights-downloaded -> serving -> ready`) and ends with a READY banner
containing the endpoint URL and API key. **No account setup is needed for
normal use**: without `--acc`, the launcher simply uses your single
`~/.kaggle/kaggle.json` (section 0.1) via the Kaggle CLI, at the default
204800-token context (use `--context 32768` only for a quick smoke test).
When the kernel finishes (idle
timeout, keepalive cap, failure, or Ctrl-C), the launcher first saves the
full kernel log to `./logs/` on this machine and then **deletes the kernel**
so nothing keeps billing quota (`--keep-on-exit` disables the auto-delete;
`--log-dir` / `QWEN4_LOG_DIR` relocates logs). Notes:

- **GPU quota:** each account allows ~30 GPU-hours/week. Two protections:
  Ctrl-C during `serve` now **stops the kernel** (use `--detach` to only
  detach the watcher), and the kernel itself auto-stops after
  `--idle-stop-min` minutes without requests (default 15, `0` disables) —
  in addition to the `--keepalive-min` hard cap. If push fails with
  "Maximum weekly GPU quota reached", retry with another account alias:
  `python launch.py serve --acc accN` (multi-account skill setup).
- **Accelerator check:** after the first push, verify in the kernel UI that
  the accelerator is **GPU T4 x2**. The kernel fails loudly
  (`step=no-t4x2`) if fewer than two T4s are visible.
- **Full context:** drop `--context 32768` for the default 204800-token serve.

### Stable hostname + key (optional, avoids client reconfig per restart)

```bash
# in Cloudflare: create a named tunnel, route your hostname to it, copy its token
export CLOUDFLARE_TUNNEL_TOKEN=<token>
export QWEN4_TUNNEL_DOMAIN=qwen4.example.com
export QWEN4_API_KEY=<choose-a-stable-secret>
python launch.py serve
```

Clients then always use `https://qwen4.example.com/v1` with the same key.

## 2. Serve from a notebook

1. Upload `notebooks/Qwen4_Kaggle_Serve_API.ipynb` to Kaggle.
2. Settings: **Accelerator = GPU T4 x2**, **Internet = ON**.
3. Edit the config cell if needed (context, weights profile, keepalive).
4. Run All. The last cell is the server — leave it running; the READY banner
   in its output shows endpoint + API key. Re-running the cell after a
   timeout resumes serving; weights download only the first time per session.

## 3. Chatbot UI

After a serve is up (state file written by the launcher):

```bash
python chatbot/server.py            # auto-detects endpoint/key from ~/.qwen4-kaggle.json
# open http://127.0.0.1:7860/
```

Or point it anywhere explicitly:
`python chatbot/server.py --upstream https://<host>/v1 --key sk-... --port 7860`.
The browser never sees the API key. The model can call local tools
(calculator, current time, URL fetch) — untick **tools** to disable.
Every run appends a timestamped JSONL conversation log (prompts, tool
calls/results, replies, usage) under `./logs/` (`--log-dir` / `QWEN4_LOG_DIR`
to relocate). See `chatbot/README.md` for details and safety notes.

## 4. Benchmark route (M0-M4)

Open `notebooks/Qwen4_Kaggle_M0_M4.ipynb`, set GPU T4 x2 + Internet ON, run
top to bottom. Gates: M0 must see exactly two T4s and enough scratch space
(probed across `/tmp`, `/kaggle/tmp`, `/kaggle/temp`, `/kaggle/working`);
M2 smoke test must return text. Results land in the session workspace
(`results/runtime_benchmark.csv`, `benchmark_report.md`, plots). In the
setup cell you can set env vars such as `QWEN4_LLAMA_TAG`, `QWEN4_QUANT`,
`QWEN4_MAIN_GGUF`/`QWEN4_PLE_GGUF` (attach files as a Kaggle Dataset instead
of downloading), `QWEN4_REPEATS`, `QWEN4_WARMUP`.

## 5. Verify performance

```bash
python scripts/measure_endpoint.py --base-url https://<host>/v1 --key sk-...
python scripts/measure_concurrent.py --base-url https://<host>/v1 --key sk-... --streams 2
```

Reference (packaged default: tensor x b13146 x external MTP depth2,
UD-IQ4_XS): ~56 tok/s streaming at ctx 32768 with short prompts; at the
default ctx 204800 short prompts measure the same (~55 tok/s), while
decode after a ~61K-token prompt drops to ~36 tok/s (prefill ~515 tok/s,
long-context recall verified). Uncensored equivalent: `--weights uncensored`.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Maximum weekly GPU quota reached` at push | That account is out of GPU hours; use another `--acc` alias |
| `FAILED step=no-t4x2` | Session has no 2xT4: set Accelerator = GPU T4 x2 and restart the session |
| `tunnel-failed` event | Quick tunnel could not get a URL (network); just run serve again (tunnel now retries 3x); server still works locally inside the kernel |
| Endpoint answers 502 | Tunnel is up but server not READY yet — wait for the READY banner |
| `401` from clients | Wrong/rotated key: take it from `launch.py status` (or reuse a stable `--api-key`) |
| Very slow generation (~3-5 tok/s) | CPU fallback: check the `runtime-diag` event (`ldd unresolved`) — must not happen with the packaged kernel |
| Empty/short replies | Reasoning tokens consume `max_tokens`; raise it, or ask for a one-sentence answer |
| `launch.py doctor` endpoint FAIL | Serve not ready yet, keepalive ended, or endpoint in state is stale — re-run serve |
| CUDA OOM at startup | Lower `--context` and `--batch`; keep PLE on CPU (default) |

## 7. Maintainers: publishing open-source updates

The repo is public at https://github.com/cakho6179/qwen4-kaggle-optimization
(code MIT; weights under their own upstream licenses). Internal notes live in
`docs/` and `temp/`, both gitignored — they are never published.

Release checklist:

1. Run the full test suite and validator:
   `PYTHONPATH=src python -m pytest tests -q` and `python scripts/validate_project.py`.
2. Scan tracked files for secrets before committing (API keys, tokens,
   absolute local paths). `.gitignore` already excludes `kaggle.json`,
   `access_token*`, `~/.qwen4-kaggle.json` state, ledgers, bundles and
   weights/artifacts — verify with `git status` before every commit.
3. Regenerate notebooks after kernel/code changes:
   `python scripts/build_notebook.py && python tools/pack_notebook.py`, then
   refresh `SHA256SUMS.txt` for both notebooks.
4. Commit with a concise message, push `main`, and tag releases:
   ```bash
   git tag -a v0.2.0 -m "v0.2.0: measured serving defaults + chatbot + fork bench"
   git push origin main --tags
   ```

First-time GitHub setup on a new machine: install Git, clone the repo, and
authenticate git over HTTPS (Git Credential Manager sign-in on first push)
or install the GitHub CLI (`gh auth login`). Never commit the Kaggle token
file (`kaggle.json`) — it belongs only in `~/.kaggle/` on the operator machine.
