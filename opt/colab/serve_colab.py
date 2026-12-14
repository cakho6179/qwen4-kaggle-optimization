#!/usr/bin/env python3
"""Run Qwen4-35B-A3B (uncensored IQ2_XS) on a single Colab GPU via Colab CLI.

Usage (from your machine, after `colab new -s qwen4 --gpu T4`):
    colab exec -s qwen4 -f opt/colab/serve_colab.py

The script runs ON the Colab VM: downloads prebuilt llama.cpp b13146 +
IQ2_XS weights, starts llama-server on 127.0.0.1:8080 (single GPU, PLE on
CPU, q8_0 KV, ctx 32768, ngram-mod drafting if the build supports it) and a
cloudflared quick tunnel. Endpoint + API key are printed and saved to
/content/qwen4-colab/endpoint.json (fetch later with `colab download`).
The server keeps running detached inside the session after exec returns;
`colab stop -s qwen4` ends everything. ASCII only.
"""
import json
import os
import re
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path

WORK = Path("/content/qwen4-colab")
LLAMA_TAG = "b13146"
REPO = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
MAIN_FILE = "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf"
PLE_FILE = "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf"
MODEL_ID = "qwen4-35b-a3b-abliterated"
PORT = 8080


def run(cmd, timeout=1800, label=""):
    print(f"+ {' '.join(map(str, cmd))}", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-2000:], flush=True)
    print(f"rc={r.returncode} label={label}", flush=True)
    return r.returncode, out


def healthy(api_key):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/health",
        headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        timeout=60, label="gpu")
    api_key = os.environ.get("QWEN4_API_KEY", "").strip()
    key_file = WORK / "api_key.txt"
    if not api_key and key_file.exists():
        api_key = key_file.read_text().strip()
    if not api_key:
        api_key = "sk-" + secrets.token_hex(24)
        key_file.write_text(api_key + "\n")

    # Runtime: prebuilt llama.cpp + cudart (same placement fix as serve kernel).
    rt = WORK / "llama"
    rt.mkdir(parents=True, exist_ok=True)
    for name in (f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                 f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
        archive = rt / name
        if not archive.exists():
            run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(archive),
                 f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}"],
                timeout=1800, label=f"dl-{name}")
        run(["tar", "-xzf", str(archive), "-C", str(rt)], timeout=600, label=f"tar-{name}")
    binaries = sorted(p for p in rt.rglob("llama-server") if p.is_file())
    if not binaries:
        print("FATAL llama-server binary not found after extract")
        return 2
    binary = binaries[0]
    binary.chmod(0o755)
    bench_like_dirs = [binary.parent, binary.parent / "lib"]
    for d in bench_like_dirs:
        if not d.is_dir():
            continue
        for lib in sorted(rt.rglob("lib*.so.12*")):
            if not lib.is_file():
                continue
            target = d / lib.name
            if not target.exists():
                import shutil
                shutil.copy2(lib, target)
            soname12 = re.sub(r"\.so\.\d+.*$", ".so.12", lib.name)
            if soname12 != lib.name and not (d / soname12).exists():
                import shutil
                shutil.copy2(lib, d / soname12)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        str(d) for d in bench_like_dirs if d.is_dir()) + ":" + env.get("LD_LIBRARY_PATH", "")
    _, help_out = run([str(binary), "--help"], timeout=120, label="server-help")
    has_spec = "--spec-type" in help_out

    # Weights (IQ2_XS: the only quant tier that fits a 16 GiB T4 with KV cache).
    from huggingface_hub import hf_hub_download
    main_gguf = Path(hf_hub_download(repo_id=REPO, filename=MAIN_FILE,
                                     local_dir=str(WORK / "models")))
    ple_gguf = Path(hf_hub_download(repo_id=REPO, filename=PLE_FILE,
                                    local_dir=str(WORK / "models")))

    def start_server(ngl, ctx):
        cmd = [str(binary), "-m", str(main_gguf), "--ple", str(ple_gguf),
               "-ngl", str(ngl), "-c", str(ctx),
               "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
               "--flash-attn", "on", "-b", "512", "-ub", "128", "-t", "4", "-tb", "4",
               "--jinja", "-ot", "per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU",
               "--host", "127.0.0.1", "--port", str(PORT), "--api-key", api_key]
        if has_spec:
            cmd += ["--spec-type", "ngram-mod"]
        log_path = WORK / "llama_server.log"
        proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                                cwd=str(binary.parent), env=env, start_new_session=True)
        deadline = time.time() + 600
        while time.time() < deadline:
            if proc.poll() is not None:
                return None, f"server exited rc={proc.poll()}; tail: " + \
                    log_path.read_text(errors="replace")[-800:]
            if healthy(api_key):
                return proc, "healthy"
            time.sleep(5)
        return None, "healthy timeout; tail: " + log_path.read_text(errors="replace")[-800:]

    proc, note = start_server(999, 32768)
    if proc is None:
        print("full offload failed:", note, flush=True)
        print("retrying with partial offload (16 layers, ctx 16384)...", flush=True)
        proc, note = start_server(16, 16384)
    if proc is None:
        print("FATAL server did not come up:", note, flush=True)
        return 3
    print("server pid:", proc.pid, note, flush=True)

    # Public URL: cloudflared quick tunnel (random host per run, like Kaggle).
    cf = WORK / "cloudflared"
    if not cf.exists():
        run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(cf),
             "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"],
            timeout=600, label="dl-cloudflared")
        cf.chmod(0o755)
    cf_log = WORK / "cloudflared.log"
    subprocess.Popen([str(cf), "tunnel", "--url", f"http://127.0.0.1:{PORT}",
                      "--no-autoupdate"],
                     stdout=open(cf_log, "w"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    tunnel_url = None
    deadline = time.time() + 180
    while time.time() < deadline and not tunnel_url:
        if cf_log.exists():
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", cf_log.read_text(errors="replace"))
            if m:
                tunnel_url = m.group(0)
        time.sleep(3)
    if not tunnel_url:
        print("FATAL tunnel URL not found; see cloudflared.log")
        return 4
    info = {"base_url": tunnel_url + "/v1", "api_key": api_key, "model": MODEL_ID,
            "llama_pid": proc.pid}
    (WORK / "endpoint.json").write_text(json.dumps(info, indent=1))
    print("ENDPOINT_JSON", json.dumps({**info, "api_key": "***"}), flush=True)
    print(f"base_url={info['base_url']}")
    print(f"api_key saved to {key_file} and endpoint.json (not printed here)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
