#!/usr/bin/env python3
"""Generate the run-all serve notebook from kernel/serve_qwen4.py, so the
notebook and the pushed kernel always ship the same serving code
(modelled on kaggle-tpu-lab/tools/pack_notebook.py).

    python tools/pack_notebook.py      # writes notebooks/Qwen4_Kaggle_Serve_API.ipynb

The notebook: an intro, a config cell (serve_config.json, which the kernel
loads when CFG is None), the serving script written verbatim, and the launch
cell that is the server.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "Qwen4_Kaggle_Serve_API.ipynb"

INTRO = """# Qwen4-35B-A3B on Kaggle GPU T4x2 — public API

This notebook serves **Qwen4-35B-A3B** (35B MoE, ~3B active + a 20.5B-parameter
PLE n-gram table kept on CPU) on Kaggle's free **GPU T4 x2** with upstream
llama.cpp (pinned CUDA 12.8 prebuilt), and gives you a public
OpenAI-compatible endpoint through a Cloudflare tunnel — usable from your own
machine with curl, the OpenAI Python SDK, opencode, or anything else that
speaks the OpenAI API.

## Before you run: three clicks in the right sidebar
1. **Accelerator → GPU T4 x2**
2. **Internet → ON** (weights, llama.cpp and the tunnel all need it; the account must be phone-verified)
3. Nothing else to attach — weights download from Hugging Face to scratch
   (`/tmp`, probed at runtime; `/kaggle/working` at 20GB is too small)

Then run all cells. The last cell *is* the server and keeps running on
purpose (up to `keepalive_min`, default 480 min). The endpoint URL and API
key appear in its READY banner after roughly 10–15 minutes. Treat the
URL+key pair like a secret: it is a public URL protected only by that key.

Reference configuration measured working on this hardware
(mainaamos/qwen4-35b-200k-kaggle-t4x2): UD-IQ4_XS, 204,800 context,
f16 KV, MTP depth 2, batch 512 — about 50 tok/s decode. MTP depth >= 2 with
FlashAttention has an open CUDA crash report (llama.cpp #33673); if the
server dies mid-generation, relaunch with `mtp_depth: 1` or `0`.
"""

CONFIG_NOTES = """### Configuration
The defaults in the cell above are what gets served. Things you might change:
- `context_size`: 204800 by default (measured). Use 32768 for a quick smoke test.
- `weights_repo` / `weights_main` / `weights_ple_repo` / `weights_ple`: which GGUF
  backbone + PLE sidecar to download. Defaults are unsloth UD-IQ4_XS. Other
  profiles via `launch.py --weights` (terminal route): `unsloth-iq3s`,
  `dymoo-iq3s`, `sc117-abliterated-iq4xs` / `-iq2xs`, `atomicchat-uncensored-iq3s` /
  `-iq2xs`, or any custom repo+files. Uncensored/abliterated builds are
  third-party derivatives of the same Apache-2.0 base weights; outputs are
  your responsibility.
- `mtp_depth`: speculative draft tokens. `2` measured best on NVIDIA;
  `0` disables. See the crash-report note in the intro.
- `batch_size` / `ubatch_size`: 512/128 by default. Batch size is a bigger
  lever than quantization on this hardware (prior art: +45% decode 512→1024).
- `kv_type`: `"f16"` default; `"q8_0"` halves KV memory but measured much
  slower at long context in prior art.
- `keepalive_min`: the server shuts itself down after this long so a forgotten
  session does not eat your GPU quota. Kaggle GPU sessions cap around 12h.
- `api_key`: set your own, or leave empty to generate one per run (printed in the banner).
- `ntfy_topic`: optional; the script posts progress (`ready`, `heartbeat`, `failed`, ...)
  to `ntfy.sh/<topic>` so the terminal launcher (`launch.py`) can follow it.
  Keep the topic secret — events include the endpoint URL.
"""

LAUNCH_NOTES = """### Launch (leave this cell running: it is the server)
What you will see:
1. **Environment**: scratch filesystem probed, 2x T4 verified
2. **Runtime**: pinned prebuilt llama.cpp CUDA 12.8 (main + cudart tarballs, ~1 min)
3. **Public URL**: Cloudflare tunnel opened early; the URL answers 502 until READY
4. **Weights**: GGUF backbone + PLE engram from Hugging Face (~5–10 min first run)
5. **Server**: llama-server on both T4s (PLE on CPU), MTP as configured
6. **READY banner** with ENDPOINT / API KEY / MODEL, then a short self-test

Use the endpoint from anywhere:
```bash
curl <ENDPOINT>/chat/completions \\
  -H "Authorization: Bearer <API_KEY>" -H "Content-Type: application/json" \\
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Prefer a terminal? From a clone of this repo, `python launch.py serve` pushes
the same kernel script to your Kaggle account and streams ntfy progress
(`status` / `stop` included), mirroring kaggle-tpu-lab.
"""


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


def main():
    kernel = (ROOT / "kernel" / "serve_qwen4.py").read_text(encoding="utf-8")
    config = {"context_size": 204800, "mtp_depth": 2, "batch_size": 512, "ubatch_size": 128,
              "kv_type": "f16", "split_mode": "tensor", "llama_tag": "b13146",
              "mtp_file": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "extra_args": [],
              "weights_label": "unsloth-iq4xs", "weights_repo": "unsloth/Qwen4-35B-A3B-GGUF",
              "weights_main": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
              "weights_ple_repo": "unsloth/Qwen4-35B-A3B-GGUF",
              "weights_ple": "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
              "keepalive_min": 480, "api_key": "", "ntfy_topic": ""}
    cells = [
        cell("markdown", INTRO),
        cell("code", "%%writefile serve_config.json\n" + json.dumps(config, indent=2) + "\n"),
        cell("markdown", CONFIG_NOTES),
        cell("markdown", "### The serving script\nThe next cell writes `serve_qwen4.py` — the exact script `launch.py` pushes as a Kaggle kernel. Source of truth is `kernel/serve_qwen4.py` in the repo; regenerate this notebook with `python tools/pack_notebook.py` after editing it.\n"),
        cell("code", "%%writefile serve_qwen4.py\n" + kernel),
        cell("markdown", LAUNCH_NOTES),
        cell("code", "!python serve_qwen4.py\n"),
    ]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.10+"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(cells)} cells, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
