# Colab CLI research + Qwen4 on Colab (prep work, not yet run on a VM)

Researched 2026-12-14 against the official sources below. Nothing in this
folder touches the running Kaggle serve.

## What it is

- **Official CLI**: [googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)
  (Apache-2.0), PyPI package `google-colab-cli` (v0.8.1 tested), binary `colab`.
  Python >= 3.12. Install: `uv tool install google-colab-cli` or `pip install google-colab-cli`.
- **Platform**: docs say Linux/macOS only. Empirically on this Windows box a
  plain venv install works for `colab version`/`--help` (v0.8.1); interactive
  auth/end-to-end session use on Windows is **untested** — verify with
  `colab sessions` before relying on it. The supported route on Windows is
  WSL2 Ubuntu (this machine's Ubuntu-24.04 WSL registration currently has a
  missing VHDX at `D:\wsl\Ubuntu-24.04\ext4.vhdx`; reinstall with
  `wsl --unregister Ubuntu-24.04` + `wsl --install -d Ubuntu-24.04` if wanted).
- Related official project: [Colab MCP Server](https://github.com/googlecolab/colab-mcp)
  for in-notebook agent-assisted work (alternative to CLI for interactive use).

## Mental model (from the bundled SKILL.md in the wheel)

- A **session** = a live Jupyter kernel on a rented VM. `colab new` allocates,
  `colab stop` releases. Kernel state **persists** across `exec` calls in the
  same session; each `exec` reattaches to the same kernel.
- Working directory on the VM is `/content`.
- Commands are fire-and-forget: authenticate, do one thing, exit.

## Commands we need

| Command | Purpose |
|---|---|
| `colab new -s qwen4 --gpu T4` | allocate VM (CPU if no accelerator flag) |
| `colab exec -s qwen4 -f script.py` | run local script on the VM kernel |
| `colab run [--gpu T4] [--keep] script.py` | fresh VM + run + release (unless `--keep`) |
| `colab status -s qwen4` | hardware, IDLE/BUSY, last execution |
| `colab sessions` | list backend assignments (also the auth smoke test) |
| `colab log -s qwen4 [-o out.ipynb]` | session history / export |
| `colab stop -s qwen4` | release the VM — **always run when done** |
| `colab upload/download/ls/rm` | file ops (`/content/...` paths) |
| `colab install -s pkg...` | install packages on VM (`uv pip`, fallback pip) |
| `colab usage` | compute-unit usage/balance |

GPU values for `--gpu`: `T4`, `L4`, `G4`, `H100`, `A100` — **tier-gated**;
most accounts only get CPU. A `400` on `new` means no entitlement/capacity
for that accelerator; fall back to `--gpu T4` or CPU. Unrecognized `--gpu`
values silently fall back to A100 — only use the documented spellings.
`--high-mem` needs Colab Pro/Pro+.

## Authentication

- Default `--auth=oauth2`: browser consent on first use, token cached in the
  OS keyring; optional client config at `~/.colab-cli-oauth-config.json`
  (bundled fallback exists). Needs a human at the browser.
- `--auth=adc` (recommended for agents/headless): Application Default
  Credentials with **all four scopes**:
  `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory`
- Verify in one shot: `colab sessions` (read-only) or hidden `colab whoami`.
- `colab auth` is a different thing: it injects VM-side GCP credentials into
  the kernel. It does not fix CLI 401/403s.
- Never share `~/.config/colab-cli/`, ADC files, or OAuth tokens.

## Running Qwen4 here — what changes vs Kaggle

Free Colab gives **one** T4 (16 GiB) — there is no T4x2, so the Kaggle serve
kernel (which requires 2 GPUs) cannot run as-is. The prepared
`serve_colab.py` adapts:

- Quant **IQ2_XS uncensored** only: UD-IQ4_XS main shard is ~20.5 GiB, larger
  than the 16 GiB card. IQ2_XS (~12 GiB) + q8_0 KV at ctx 32768 fits with
  PLE kept on CPU (`-ot ...=CPU`), flash-attention on.
- No draft model (VRAM); `ngram-mod` speculation if the build supports it,
  with a partial-offload retry (`-ngl 16`, ctx 16384) if full offload OOMs.
- Public URL via `cloudflared` quick tunnel started inside the VM; endpoint
  and key saved to `/content/qwen4-colab/endpoint.json`.
- Session limits apply: idle disconnects and a ~12 h cap on free tier;
 RAM (~15 GB) is tight next to the PLE table. Expect it to be a stopgap /
  experiment platform, not a replacement for the 2xT4 serve. Colab Pro
  tiers (L4/A100, high-mem) change the math substantially if ever needed.

Run it (after authenticating):

```bash
colab new -s qwen4 --gpu T4
colab exec -s qwen4 -f opt/colab/serve_colab.py
colab download -s qwen4 /content/qwen4-colab/endpoint.json ./endpoint.json
colab stop -s qwen4   # when done
```
