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
python launch.py serve --acc auto                       # automatic quota/slot failover across pool
python launch.py serve --acc <alias>                    # e.g. --acc acc3
```

`launch.py` auto-detects `kaggle_acc.py` from `KAGGLE_ACC_SCRIPT`, `~/.gemini/config/skills/kaggle/scripts/kaggle_acc.py`, or `~/.claude/skills/*/scripts/kaggle_acc.py`. Without the helper, `--acc` fails with a clear message and the main account (`~/.kaggle/kaggle.json`) is used. Never store account keys inside this repo.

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

- **GPU quota:** each account allows ~30 GPU-hours/week. Protections:
  Ctrl-C during `serve` **stops the kernel** (use `--detach` to only detach
  the watcher); when the kernel finishes on its own (keepalive cap or
  failure) the launcher automatically saves its log locally and deletes the
  kernel (`--keep-on-exit` disables the auto-delete). Idle auto-stop defaults
  to **30 minutes** (`--idle-stop-min 30`; pass `0` to disable). If push fails with
  "Maximum weekly GPU quota reached", retry with another account alias or let
  the launcher fail over automatically: `python launch.py serve --acc auto`
  (reads `~/.config/qwen4/accounts.toml` or `~/.kaggle_accounts/accounts.json`).
- **Accelerator check:** after the first push, verify in the kernel UI that
  the accelerator is **GPU T4 x2**. The kernel fails loudly
  (`step=no-t4x2`) if fewer than two T4s are visible.
- **Full context:** drop `--context 32768` for the default 204800-token serve.

### Stable hostname + key (optional, avoids client reconfig per restart)

Flags/env work as before:

```bash
# in Cloudflare: create a named tunnel, route your hostname to it, copy its token
export CLOUDFLARE_TUNNEL_TOKEN=<token>
export QWEN4_TUNNEL_DOMAIN=qwen4.example.com
export QWEN4_API_KEY=<choose-a-stable-secret>
python launch.py serve
```

Or pin both **locally in the project** (both files are gitignored and never
committed — do not put real values in tracked files):

- `kaggle/api-key.txt` — one line, your stable `sk-...` key. The launcher
  uses it automatically when `--api-key`/`QWEN4_API_KEY` are not set.
- `kaggle/tunnel.json` — `{"domain": "qwen4.example.com", "token": "..."}`.
  With it, every serve comes up at the same `https://<domain>/v1` URL
  (without it, quick-tunnel URLs are random per restart).

Clients then always use `https://qwen4.example.com/v1` with the same key.

#### Fixed DuckDNS hostname via this machine's chatbot proxy

DuckDNS subdomains cannot be delegated to Cloudflare, so they cannot be
named-tunnel hostnames — but the chatbot doubles as an OpenAI-compatible
`/v1` reverse proxy, which makes a DuckDNS name stable across restarts
(the rotating tunnel URL stays an internal detail):

1. Serve with the chatbot bound externally:
   `python launch.py serve --chatbot-host 0.0.0.0`
2. On your router, port-forward TCP `80` (plain HTTP) to this PC's
   `7860` (or forward `8080 -> 7860` and use `http://<name>.duckdns.org:8080/v1`).
   DuckDNS keeps `<name>.duckdns.org` pointing at your current public IP.
3. Clients use `http://<name>.duckdns.org/v1` with `Authorization: Bearer <pinned key>`
   forever; wrong keys get `401`. The chatbot UI/API on the same port stay
   local-facing only in the sense that anyone reaching the forwarded port
   can open the chat UI — forward only if you accept that, ideally on a
   non-standard port. HTTPS needs a certificate for the DuckDNS name
   (e.g. Let's Encrypt DNS-01); plain HTTP exposes requests and the key
   in transit.

## 2. Serve from a notebook

1. Upload `notebooks/Qwen4_Kaggle_Serve_API.ipynb` to Kaggle.
2. Settings: **Accelerator = GPU T4 x2**, **Internet = ON**.
3. Edit the config cell if needed (context, weights profile, keepalive).
4. Run All. The last cell is the server — leave it running; the READY banner
   in its output shows endpoint + API key. Re-running the cell after a
   timeout resumes serving; weights download only the first time per session.

### Startup time: where it goes and how to cut it

Measured breakdown after a GPU slot is granted (queue wait excluded):
provisioning ~1 min, runtime download ~1 min, weights download ~3 min
(HF) or ~seconds (cache mount), model load + first-shape JIT ~2–4 min.
Cut the weights leg by mounting that account's cache kernel(s), e.g.:

```bash
# If AtomicChat IQ3_S core is cached on your account: weights mount instantly, only the PLE sidecar downloads
python launch.py serve --acc <alias> --weights atomicchat-uncensored-iq3s \
    --cache-kernel <your-username>/qwen4-cache-atomicchat-iq3s
```

Known cache mounts per account are inventoried in `cache/plan.json`.
If a slot is slow to arrive on one account, push the same serve on a second
account in parallel and keep whichever becomes READY first (delete the other).

## 3. Chatbot UI

**One command is enough:** `python launch.py serve` starts the kernel
**and** the local chatbot — as soon as the endpoint goes live the launcher
prints `Chatbot UI: http://127.0.0.1:7860/` and opens the UI for you to
chat in (type, Enter; leave **tools** ticked for calculator/time/fetch).
The chatbot stops together with the watcher when the kernel stops or you
Ctrl-C; with `--detach` it keeps running because the kernel keeps serving.
Options: `--no-chatbot` to skip the UI, `--chatbot-port 8000` to move it.
Re-attach later with `python launch.py status --follow --with-chatbot`.
Every exchange is appended to a fresh `logs/chatbot-<timestamp>.jsonl`
on this machine (prompts, tool calls, replies, usage).

Running the chatbot on its own still works — it auto-detects
endpoint/key/model from the launcher state (`~/.qwen4-kaggle.json`, or the
newest `~/.qwen4-kaggle-<acc>.json` after a `--acc` serve; refresh with
`python launch.py status` if it says no endpoint was found):

```bash
python chatbot/server.py
# open http://127.0.0.1:7860/
```

Or point it anywhere explicitly:
`python chatbot/server.py --upstream https://<host>/v1 --key sk-... --port 7860`.
The browser never sees the API key. The model can call local tools
(calculator, current time, URL fetch) — untick **tools** to disable.
Every run appends a timestamped JSONL conversation log (prompts, tool
calls/results, replies, usage) under `./logs/` (`--log-dir` / `QWEN4_LOG_DIR`
to relocate). See `chatbot/README.md` for details and safety notes.

### Use from OpenCode (auto-setup)

`serve` automatically writes this endpoint into your **global** OpenCode
config (`~/.config/opencode/opencode.json`, provider id `qwen4`) as soon as
it goes live — the rotating tunnel URL and key are filled in for you, every
restart, no manual editing (`--no-opencode` to skip). Existing providers and
settings are preserved and the previous file is backed up next to it
(`opencode.json.bak-<timestamp>`). For an already-running serve:

```bash
python launch.py setup-opencode            # from state, current endpoint/key/model
python launch.py setup-opencode --acc acc3 # a specific account's serve
```

OpenCode reloads config automatically (or run `/reload`). The model appears
as `qwen4/<model-id>` in the model picker and is set as the default
(`--no-set-default` on the subcommand keeps your previous default). Thinking
is enabled at maximum effort by default: the Qwen4 chat template accepts
`low`/`high`/`xhigh` and rejects `max` with HTTP 400 (verified against the
live server's `/props`), so the `#max` variant maps to `xhigh` and arbitrary
thinking budget is already the server default. Variants `low`, `high`,
`xhigh`, `max` and `none` (thinking off) are selectable per run, e.g.
`opencode run --model qwen4/qwen4-35b-a3b-abliterated#max "..."`.

### Speed experiments worth trying

Packaged defaults (tensor split, external MTP depth 2, flash attention,
CUDA graphs on) are the measured best so far. Remaining candidates, each a
one-flag A/B against the default — measure with `scripts/measure_endpoint.py`:

- **KV cache q8_0** (`--kv q8_0`): halves KV bandwidth; decode at 61K depth
  was 35.7 tok/s on f16 vs 54.9 short-prompt — the deep-context drop is the
  thing to re-measure.
- **N-gram speculative decoding** (`--spec-type ngram-mod`, `--mtp 0`):
  no draft weights to download, exploits repeated text (good for coding
  sessions); acceptance is workload-dependent.
- **MTP depth sweep** (`--mtp 1` / `--mtp 3` / `--mtp 4` vs default 2).

Already measured and rejected: CUDA graphs off (−10%), NCCL/P2P on tensor
mode (slower), DFlash (26–35 tok/s, 34% acceptance).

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
