#!/usr/bin/env python3
"""Serve Qwen4-35B-A3B on Kaggle GPU T4x2 as a public OpenAI-compatible API.

Flow: env -> runtime -> tunnel -> weights -> llama-server -> READY ->
self-test -> keepalive -> auto-shutdown. Progress is published as ntfy
events (never carrying the API key); see launch.py / notebooks route.
"""
import glob
import json
import os
import re
import sysconfig
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

CFG = None  # __LAUNCHER_CONFIG__
DEFAULT_CFG = {
    "context_size": 204800,     # measured working on Kaggle T4x2 (mainaamos, UD-IQ4_XS)
    "mtp_depth": 2,             # depth 2 measured best on NVIDIA; depth>=2+FA has open crash reports (#33673) - self-test + keepalive guard below
    "spec_type": "draft-mtp",   # draft-mtp | draft-dflash | ngram-mod | ngram-simple (only one; combining crashes at init, llama.cpp#27839)
    "cuda_p2p": False,          # GGML_CUDA_P2P=1 (tensor mode on PCIe; may crash on some boards - see upstream docs)
    "nccl": False,              # pip-vendor libnccl (nvidia-nccl-cu12) onto LD_LIBRARY_PATH for tensor reductions
    "env_extra": {},            # extra env vars for llama-server, e.g. {"GGML_CUDA_DISABLE_GRAPHS": "1"} for A/B
    "mtp_file": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",  # external draft GGUF via -md (measured best combo); "" = internal head
    "mtp_repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "batch_size": 512,
    "ubatch_size": 128,
    "kv_type": "f16",
    "flash_attention": True,
    "load_mode": "none",
    "split_mode": "tensor",     # tensor measured fastest single-stream; auto-fallback to layer on startup failure
    "parallel": 1,              # server slots; 2 = aggregate-throughput mode (two concurrent streams share both GPUs)
    "threads": 4,               # Kaggle GPU sessions have 4 vCPU; default (host core count) oversubscribes badly
    "thread_batch": 4,
    "ple_cpu": True,            # False = keep PLE table on GPU (only fits small quants, e.g. IQ2_XS whole-model)
    "extra_args": [],           # extra llama-server args appended verbatim, e.g. ["--cache-ram", "0"]
    "keepalive_min": 480,       # hard auto-shutdown cap; Kaggle GPU sessions cap at ~12h
    "idle_stop_min": 0,         # stop after this many idle minutes (0 = disabled, the default)
    # Weight fields injected by launch.py (MODEL_PROFILES below is the notebook fallback).
    "weights_label": "unsloth-iq4xs",
    "weights_repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "weights_main": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "weights_ple_repo": "unsloth/Qwen4-35B-A3B-GGUF",
    "weights_ple": "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
    "llama_tag": "b13146",      # pinned prebuilt; CUDA 13.x builds abort on T4/driver 580; measured fastest tag
    "cuda_version": "12.8",
    "port": 8080,
    "model_name": "qwen4-35b-a3b",
    "api_key": "",              # generated if empty
    "ntfy_topic": "",           # optional: publish progress to ntfy.sh/<topic>
    "tunnel_protocol": "http2", # QUIC often fails to get an address on Kaggle GPU sessions
    "tunnel_token": "",         # Cloudflare named-tunnel token (remote-managed); "" = quick tunnel (random URL per run)
    "tunnel_domain": "",        # public hostname for the named tunnel, e.g. qwen4.example.com
}
if CFG is None:
    _cfg_file = Path(__file__).resolve().parent / "serve_config.json"
    CFG = json.loads(_cfg_file.read_text()) if _cfg_file.exists() else {}
_USER_CFG_KEYS = set(CFG)
CFG = {**DEFAULT_CFG, **CFG}

# Mirror of launch.py MODEL_PROFILES (drift-checked by tests/test_profiles.py).
_U = "unsloth/Qwen4-35B-A3B-GGUF"
_E = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
MODEL_PROFILES = {
    "unsloth-iq4xs": (_U, "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", _U, _E, "qwen4-35b-a3b"),
    "unsloth-iq3s": (_U, "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf", _U, _E, "qwen4-35b-a3b"),
    "dymoo-iq3s": ("dymoo/Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-SG-IQ3_S.gguf", _U, _E, "qwen4-35b-a3b"),
    "sc117-abliterated-iq4xs": ("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf", "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf", "qwen4-35b-a3b-abliterated"),
    "sc117-abliterated-iq2xs": ("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf", "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf", "qwen4-35b-a3b-abliterated"),
    "atomicchat-uncensored-iq3s": ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf", "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf", "qwen4-35b-a3b-uncensored"),
    "atomicchat-uncensored-iq2xs": ("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf", "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf", "qwen4-35b-a3b-uncensored"),
    "golden-8gb": ("Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF", "Golden-Qwen4-35B-A3B-8GB-Q4.gguf", _U, _E, "golden-qwen4-8gb"),
}
_LEGACY_WEIGHTS = {"unsloth": "unsloth-iq4xs", "dymoo": "dymoo-iq3s"}


def _resolve_weight_fields():
    if "weights" in _USER_CFG_KEYS and "weights_repo" not in _USER_CFG_KEYS:
        name = _LEGACY_WEIGHTS.get(CFG["weights"], CFG["weights"])
        repo, main, ple_repo, ple, model_name = MODEL_PROFILES[name]
        if "model_name" not in _USER_CFG_KEYS:
            CFG["model_name"] = model_name
        return repo, main, ple_repo, ple
    return CFG["weights_repo"], CFG["weights_main"], CFG.get("weights_ple_repo") or CFG["weights_repo"], CFG.get("weights_ple")


if not CFG["api_key"]:
    CFG["api_key"] = "sk-" + secrets.token_hex(16)

PORT = int(CFG["port"])
T0 = time.time()
LOG_FH = None
CLOUDFLARED = Path("/tmp/cloudflared")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG_FH is not None:
        try:
            LOG_FH.write(line + "\n")
            LOG_FH.flush()
        except Exception:
            pass


def elapsed():
    mins, secs = divmod(int(time.time() - T0), 60)
    return f"{mins}m{secs:02d}s"


def banner(step, title, note=""):
    log("")
    log("=" * 70)
    log(f" STEP {step}/6  {title}" + (f"   ({note})" if note else "") + f"   [{elapsed()} so far]")
    log("=" * 70)


def publish(phase, **extra):
    """Progress event: always logged; also pushed to ntfy if a topic is set."""
    log(f"PHASE {phase}" + (f" {json.dumps(extra)}" if extra else ""))
    if not CFG["ntfy_topic"]:
        return
    try:
        body = {"topic": CFG["ntfy_topic"], "title": f"qwen4-kaggle {phase}",
                "message": json.dumps({"phase": phase, **extra})}
        req = urllib.request.Request("https://ntfy.sh", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
    except Exception as e:
        log(f"(ntfy publish failed: {e})")


def tail_of(path, lines=15):
    try:
        return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])
    except Exception:
        return ""


def fail(step, exc=None, hint=None, tail_path=None):
    extra = {"step": step}
    if exc is not None:
        extra["cause"] = f"{type(exc).__name__}: {exc}"
    if hint:
        extra["hint"] = hint
    if tail_path:
        extra["tail"] = tail_of(tail_path)
    publish("failed", **extra)
    log(f"FAILED at step {step}: {extra.get('cause', '')}")
    if hint:
        log(f"Hint: {hint}")
    if tail_path:
        log("--- last server output ---")
        log(extra.get("tail", ""))
    sys.exit(1)


def run_capture(cmd, timeout=120, env=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except (FileNotFoundError, PermissionError) as e:
        return 127, f"missing executable: {cmd[0]} ({e})"
    return r.returncode, (r.stdout or "") + (r.stderr or "")


# ---------------- 0. scratch + GPU check ----------------

def choose_scratch():
    candidates = [Path("/tmp/qwen4-serve"), Path("/kaggle/tmp/qwen4-serve"),
                  Path("/kaggle/temp/qwen4-serve"), Path("/kaggle/working/qwen4-serve")]
    best = None
    for cand in candidates:
        try:
            parent = cand if cand.exists() else cand.parent
            free_gib = shutil.disk_usage(parent).free / 1024**3
        except OSError:
            continue
        if best is None or free_gib > best[1]:
            best = (cand, free_gib)
        if free_gib >= 35:
            return cand, free_gib
    if best is None:
        raise RuntimeError("no usable scratch filesystem found")
    return best


def fetch_cloudflared():
    if CLOUDFLARED.exists():
        return
    try:
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            CLOUDFLARED)
        CLOUDFLARED.chmod(0o755)
    except Exception as e:
        log(f"(cloudflared download failed: {e})")


def _find_mounted(filename):
    """Find a cached copy of filename under /kaggle/input (dataset or
    kernel_sources output from a cache kernel on this account)."""
    base = Path(filename).name
    for hit in sorted(glob.glob(f"/kaggle/input/**/{base}", recursive=True)):
        try:
            if Path(hit).stat().st_size > 1024**3:
                return Path(hit)
        except OSError:
            continue
    return None


def _assemble_mounted_chunks(filename, dest_dir):
    """Reassemble <name>.partNNN chunks cached by cache/fetch_weights.py."""
    base = Path(filename).name
    parts = sorted(glob.glob(f"/kaggle/input/**/{base}.part*", recursive=True))
    if not parts:
        return None
    dest = Path(dest_dir) / base
    log(f"  assembling {len(parts)} cached chunks -> {dest}")
    with open(dest, "wb") as out_f:
        for part in parts:
            with open(part, "rb") as in_f:
                shutil.copyfileobj(in_f, out_f, 8 * 1024 * 1024)
    return dest


def hf_download(repo, filename, dest_dir):
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local = dest_dir / Path(filename).name
    if local.exists() and local.stat().st_size > 1024**3:
        return local
    mounted = _find_mounted(filename)
    if mounted is not None:
        log(f"  using mounted cache {mounted}")
        return mounted
    assembled = _assemble_mounted_chunks(filename, dest_dir)
    if assembled is not None:
        return assembled
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=repo, filename=filename, cache_dir=str(dest_dir.parent / "hf-cache")))
    except Exception:
        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        log(f"  downloading {url}")
        tmp = local.with_suffix(local.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(local)
        return local


def download_prebuilt(dest):
    tag, cuda = CFG["llama_tag"], CFG["cuda_version"]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = [f"llama-{tag}-bin-ubuntu-cuda-{cuda}-x64.tar.gz",
             f"cudart-llama-{tag}-bin-ubuntu-cuda-{cuda}-x64.tar.gz"]
    for name in names:
        archive = dest / name
        if not archive.exists():
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}"
            log(f"  downloading {url}")
            urllib.request.urlretrieve(url, archive)
        r = subprocess.run(["tar", "-xzf", str(archive), "-C", str(dest)], capture_output=True, text=True)
        if r.returncode != 0:  # fall back to tarfile if system tar is unavailable
            with tarfile.open(archive) as tf:
                try:
                    tf.extractall(dest, filter="data")
                except TypeError:
                    tf.extractall(dest)
    binary = next((p for p in sorted(dest.rglob("llama-server")) if p.is_file()), None)
    if binary is None:
        raise RuntimeError(f"llama-server binary not found under {dest} after extracting {tag}")
    binary.chmod(0o755)
    # Ship the full .so.12 family (cudart+cublas) beside libggml-cuda.so;
    # without it ggml silently falls back to CPU (~3-5 tok/s).
    lib_dirs = {binary.parent} | {p.parent for p in dest.rglob("libggml*.so*")}
    # Copy every lib*.so.12* from the cudart tarball (cudart + cublas family).
    cudart_libs = sorted({p for pat in ("lib*.so.12*", "libcudart.so*", "libcublas*.so*")
                          for p in dest.rglob(pat) if p.is_file()}, key=lambda p: p.name)
    for d in lib_dirs:
        for lib in cudart_libs:
            if lib.parent == d:
                continue
            target = d / lib.name
            if not target.exists():
                shutil.copy2(lib, target)
            soname12 = re.sub(r"\.so\.\d+.*$", ".so.12", lib.name)
            if soname12 != lib.name:
                alias = d / soname12
                if not alias.exists():
                    shutil.copy2(lib, alias)
    return binary


def _llama_env(binary, dest):
    dirs = {str(binary.parent)} | {str(p.parent) for p in Path(dest).rglob("libggml*.so*")}
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    joined = ":".join(sorted(dirs) + ([existing] if existing else []))
    return {**os.environ, "LD_LIBRARY_PATH": joined}


def resolve_weights(models_dir):
    repo, main_name, ple_repo, ple_name = _resolve_weight_fields()
    main = hf_download(repo, main_name, models_dir)
    ple = hf_download(ple_repo, ple_name, models_dir) if ple_name else main
    for label, path in (("backbone", main), ("PLE", ple)):
        if not Path(path).is_file() or Path(path).stat().st_size < 1024**3:
            raise RuntimeError(f"{label} GGUF missing or unexpectedly small: {path}")
    return Path(main), Path(ple)


def server_command(binary, main, ple, help_text, draft_file=None, split_override=None):
    ple_flag = "--ple" if "--ple" in help_text else "--shard"
    split = split_override or CFG.get("split_mode") or "layer"
    if split not in ("layer", "tensor", "row", "none"):
        split = "layer"
    cmd = [str(binary), "-m", str(main), ple_flag, str(ple)]
    if CFG.get("ple_cpu", True):
        cmd += ["-ot", "per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU"]
    cmd += ["-ngl", "all", "-sm", split,
           "-c", str(CFG["context_size"]), "-np", str(int(CFG.get("parallel") or 1)),
           "-b", str(CFG["batch_size"]), "-ub", str(CFG["ubatch_size"]),
           "--host", "127.0.0.1", "--port", str(PORT), "--jinja"]
    if split != "none":
        cmd += ["-ts", "1,1"]
    if split == "tensor":
        cmd += ["--fit", "off"]  # auto-fit is unsupported with tensor mode (upstream docs)
    if int(CFG.get("threads") or 0) > 0 and "--threads" in help_text:
        cmd += ["-t", str(int(CFG["threads"]))]
    if int(CFG.get("thread_batch") or 0) > 0 and "--threads-batch" in help_text:
        cmd += ["-tb", str(int(CFG["thread_batch"]))]
    if "--flash-attn" in help_text:
        cmd += ["--flash-attn", "on" if CFG["flash_attention"] else "off"]
    if CFG.get("kv_type") and "--cache-type-k" in help_text:
        cmd += ["--cache-type-k", CFG["kv_type"], "--cache-type-v", CFG["kv_type"]]
    if CFG.get("load_mode") and "--load-mode" in help_text:
        cmd += ["--load-mode", CFG["load_mode"]]
    depth = int(CFG.get("mtp_depth") or 0)
    spec_type = CFG.get("spec_type") or "draft-mtp"
    is_ngram = spec_type.startswith("ngram")
    if depth > 0 or is_ngram:
        if "--spec-type" in help_text and "--spec-draft-n-max" in help_text:
            if is_ngram:
                # n-gram drafting needs no draft weights and uses its own
                # length presets (--spec-ngram-*-n-max); depth does not apply.
                if spec_type not in ("ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v"):
                    spec_type = "ngram-mod"
                cmd += ["--spec-type", spec_type]
            else:
                if draft_file:
                    cmd += ["-md", str(draft_file)]
                if spec_type not in ("draft-mtp", "draft-dflash"):
                    spec_type = "draft-mtp"
                cmd += ["--spec-type", spec_type, "--spec-draft-n-max", str(depth)]
        else:
            publish("mtp-unsupported", note="this build has no draft-mtp flags; serving without MTP")
    cmd += [str(a) for a in (CFG.get("extra_args") or [])]
    if "--api-key" not in help_text:
        raise RuntimeError("this llama-server build has no --api-key; refusing to serve unauthenticated through a public tunnel")
    cmd += ["--api-key", CFG["api_key"]]
    return cmd


def wait_healthy(proc, log_path, timeout=900):
    deadline = time.time() + timeout
    headers = {"Authorization": f"Bearer {CFG['api_key']}"}
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}. Tail:\n{tail_of(log_path)}")
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/health", headers=headers)
            with urllib.request.urlopen(req, timeout=3) as r:
                if r.status == 200:
                    return int(time.time() - T0)
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"llama-server not healthy within {timeout}s. Tail:\n{tail_of(log_path)}")


def _idle_expired(last_active: float, now: float, idle_stop_min: int) -> bool:
    return idle_stop_min > 0 and (now - last_active) >= idle_stop_min * 60


def _slots_state():
    """(any_processing, max_id_task) from GET /slots, or None when unavailable."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/slots",
                                     headers={"Authorization": f"Bearer {CFG['api_key']}"})
        with urllib.request.urlopen(req, timeout=10) as r:
            slots = json.loads(r.read().decode())
        processing = any(s.get("is_processing") for s in slots)
        task = max((int(s.get("id_task", 0)) for s in slots), default=0)
        return processing, task
    except Exception:
        return None


def self_test():
    body = {"model": CFG["model_name"], "messages": [{"role": "user", "content": "Hello! Reply with just OK."}],
            "temperature": 0.0, "max_tokens": 32}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {CFG['api_key']}",
                                          "Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        payload = json.loads(r.read().decode())
    text = ""
    choices = payload.get("choices") or []
    if choices:
        text = (choices[0].get("message") or {}).get("content") or ""
    log(f"  self-test OK in {time.time() - t:.1f}s: {text[:80]!r}")
    publish("self-test", ok=True, secs=int(time.time() - t))


def start_tunnel(protocol=None):
    if CFG.get("tunnel_token"):
        # Named tunnel: hostname fixed by Cloudflare config, survives restarts.
        tunnel = subprocess.Popen([str(CLOUDFLARED), "tunnel", "run", "--token", CFG["tunnel_token"]],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if CFG.get("tunnel_domain"):
            threading.Thread(target=lambda: [log(f"[cloudflared] {ln.rstrip()}") for ln in tunnel.stdout],
                             daemon=True).start()
            return tunnel, f"https://{CFG['tunnel_domain'].strip('/')}"
    else:
        tunnel = subprocess.Popen([str(CLOUDFLARED), "tunnel", "--url", f"http://127.0.0.1:{PORT}",
                                   "--no-autoupdate", "--protocol", protocol or CFG.get("tunnel_protocol", "http2")],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pat = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    lines = []

    def pump():
        for line in tunnel.stdout:
            lines.append(line.rstrip())
            log(f"[cloudflared] {line.rstrip()}")

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.time() + 180
    url = None
    while time.time() < deadline and url is None:
        for ln in lines:
            m = pat.search(ln)
            if m:
                url = m.group(0).rstrip("/")
                break
        if url is None:
            time.sleep(1)
    return tunnel, url


def main():
    global LOG_FH
    threading.Thread(target=fetch_cloudflared, daemon=True).start()

    # 1. environment: scratch + exactly the T4x2 accelerator the recipe needs
    banner(1, "Environment")
    try:
        root, free_gib = choose_scratch()
        root.mkdir(parents=True, exist_ok=True)
        for sub in ("logs", "models", "llama"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        LOG_FH = (root / "logs" / "serve.log").open("a", encoding="utf-8")
        _, smi = run_capture(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], timeout=30)
        t4s = [ln for ln in smi.splitlines() if "T4" in ln.upper()]
        if len(t4s) != 2:
            try:
                import torch
                names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            except Exception:
                names = []
            t4s = [n for n in names if "T4" in n.upper()]
            if t4s:
                log(f"  nvidia-smi unavailable; torch sees GPUs: {names}")
        if len(t4s) != 2:
            fail("no-t4x2", RuntimeError(f"expected 2x Tesla T4, nvidia-smi shows: {smi.strip()[:200]!r}"),
                 hint="Set Accelerator = GPU T4 x2 in the notebook sidebar, restart the session, run again.")
        log(f"  scratch={root} ({free_gib:.1f} GiB free); GPUs: {'; '.join(t.strip() for t in t4s)}")
        publish("env", scratch=str(root), free_gib=round(free_gib, 1), gpus=len(t4s), cpu_count=os.cpu_count())
    except SystemExit:
        raise
    except Exception as e:
        fail("env", e, hint="Check scratch paths /tmp and /kaggle/tmp exist and are writable.")

    # 2. runtime: self-built sm75 tarball from a mounted cache kernel if
    # present, else pinned prebuilt CUDA 12.8 llama.cpp (main + cudart tarballs)
    banner(2, "Runtime", "prebuilt llama.cpp, no source compile")
    try:
        publish("install", tag=CFG["llama_tag"])
        built_tar = next((Path(p) for p in sorted(glob.glob("/kaggle/input/**/llama-sm75.tar.gz", recursive=True))
                          if Path(p).is_file()), None)
        if built_tar is not None:
            dest = root / "llama-built"
            dest.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["tar", "-xzf", str(built_tar), "-C", str(dest)], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"extracting built tarball {built_tar} failed: {(r.stderr or r.stdout)[-400:]}")
            binary = next((p for p in sorted(dest.rglob("llama-server")) if p.is_file()), None)
            if binary is None:
                raise RuntimeError(f"llama-server not found in built tarball {built_tar}")
            binary.chmod(0o755)
            llama_env = _llama_env(binary, dest)
            publish("runtime-built", tarball=str(built_tar), binary=str(binary))
        else:
            binary = download_prebuilt(root / "llama")
            llama_env = _llama_env(binary, root / "llama")
        if CFG.get("nccl"):
            # Vendor libnccl from pip (Kaggle images ship none).
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-nccl-cu12"],
                               capture_output=True, text=True, timeout=900)
            nccl_libs = [p for p in Path(sysconfig.get_paths()["purelib"]).rglob("libnccl.so.2") if p.is_file()]
            if r.returncode == 0 and nccl_libs:
                llama_env["LD_LIBRARY_PATH"] = str(nccl_libs[0].parent) + ":" + llama_env.get("LD_LIBRARY_PATH", "")
                publish("nccl-ready", lib=str(nccl_libs[0]))
            else:
                publish("nccl-failed", rc=r.returncode, tail=(r.stderr or r.stdout or "")[-300:])
        _, dev_out = run_capture([str(binary), "--list-devices"], timeout=60, env=llama_env)
        cuda_devs = len(re.findall(r"CUDA\d+:", dev_out))
        if cuda_devs == 0:
            lib = next((p for p in sorted(binary.parent.glob("libggml-cuda.so*")) if p.is_file()), None)
            unresolved = []
            if lib is not None:
                _, ldd_out = run_capture(["ldd", str(lib)], timeout=60, env=llama_env)
                unresolved = [ln.strip() for ln in ldd_out.splitlines() if "not found" in ln]
            listing = sorted(p.name for p in binary.parent.iterdir())[:25] if binary.parent.exists() else []
            publish("runtime-diag", binary_dir=str(binary.parent), dir_listing=listing,
                    libggml_cuda=str(lib) if lib else None, ldd_unresolved=unresolved,
                    ld_library_path=llama_env.get("LD_LIBRARY_PATH", "")[:300])
            raise RuntimeError("llama-server sees 0 CUDA devices and would silently fall back to CPU "
                               f"(~3-5 tok/s). ldd unresolved: {unresolved}; --list-devices: {dev_out.strip()[:200]!r}")
        _, help_text = run_capture([str(binary), "--help"], timeout=60, env=llama_env)
        missing = [f for f in ("--split-mode", "--tensor-split") if f not in help_text]
        if missing or ("--ple" not in help_text and "--shard" not in help_text):
            raise RuntimeError(f"llama-server {CFG['llama_tag']} is missing required options: {missing}")
        spec_flags = " ".join(ln.strip() for ln in help_text.splitlines() if "--spec" in ln)[:2500]
        publish("runtime-ready", tag=CFG["llama_tag"], binary=str(binary), cuda_devs=cuda_devs, spec_flags=spec_flags)
    except SystemExit:
        raise
    except Exception as e:
        fail("runtime", e, hint="CUDA 12.8 prebuilt required on T4. If ldd shows .so.12 unresolved, the whole cudart lib family (libcudart+libcublas+libcublasLt) must sit beside libggml-cuda.so - see runtime-diag event.")

    # 3. tunnel early (URL reserved while weights download; 502 until READY)
    banner(3, "Public URL")
    tunnel, url = None, None
    for _ in range(60):
        if CLOUDFLARED.exists():
            break
        time.sleep(2)
    if not CLOUDFLARED.exists():
        fetch_cloudflared()  # one synchronous retry
    _named = bool(CFG.get("tunnel_token") and CFG.get("tunnel_domain"))
    _protos = [None] if _named else list(dict.fromkeys([CFG.get("tunnel_protocol", "http2"), "quic", "http2"]))
    for attempt, proto in enumerate(_protos):
        if not CLOUDFLARED.exists():
            break
        try:
            tunnel, url = start_tunnel(proto)
        except Exception as e:
            log(f"(tunnel attempt {attempt + 1} [{proto}] failed: {e})")
            tunnel, url = None, None
        if url:
            break
        publish("tunnel-retry", attempt=attempt + 1, protocol=proto)
        if tunnel is not None:
            tunnel.terminate()
        tunnel = None
        time.sleep(3)
    if url:
        log(f"   your endpoint will be  {url}/v1   (not live yet - answers 502 until READY)")
        publish("tunnel-url", endpoint=f"{url}/v1", mode="named" if _named else "quick")
    else:
        publish("tunnel-failed", note=f"server still reachable inside the kernel on :{PORT}")

    # 4. weights
    banner(4, "Weights", f"{CFG.get('weights_label', 'custom')} GGUF pack from Hugging Face")
    try:
        publish("weights-download", weights=CFG.get("weights_label", "custom"), model=CFG["model_name"])
        main_gguf, ple_gguf = resolve_weights(root / "models")
        publish("weights-downloaded",
                main_gib=round(main_gguf.stat().st_size / 1024**3, 2),
                ple_gib=round(ple_gguf.stat().st_size / 1024**3, 2))
        draft_file = None
        if int(CFG.get("mtp_depth") or 0) > 0 and CFG.get("mtp_file") \
                and not str(CFG.get("spec_type") or "").startswith("ngram"):
            try:
                draft_file = hf_download(CFG.get("mtp_repo") or CFG["weights_repo"], CFG["mtp_file"], root / "models")
                publish("mtp-file-ready", file=CFG["mtp_file"], gib=round(draft_file.stat().st_size / 1024**3, 2))
            except Exception as e:
                publish("mtp-file-failed", cause=f"{type(e).__name__}: {e}"[:300],
                        note="falling back to internal MTP head")
    except SystemExit:
        raise
    except Exception as e:
        fail("weights", e, hint="Check Internet is ON (phone-verified Kaggle account) and scratch space >= 35 GiB.")

    # 5. server
    banner(5, "Server", f"llama-server on both T4s, PLE table on {'CPU' if CFG.get('ple_cpu', True) else 'GPU'}")
    log_path = root / "logs" / "llama_server.log"
    server = None
    startup = None
    server_env = {**llama_env,
                  "CUDA_CACHE_PATH": os.environ.get("CUDA_CACHE_PATH", str(root / "nv-cache")),
                  "CUDA_CACHE_MAXSIZE": os.environ.get("CUDA_CACHE_MAXSIZE", "4294967296")}
    if CFG.get("cuda_p2p"):
        server_env["GGML_CUDA_P2P"] = "1"
    for k, v in (CFG.get("env_extra") or {}).items():
        server_env[str(k)] = str(v)
    # Experimental tensor mode: fall back to layer once on startup failure.
    split_attempts = [CFG.get("split_mode") or "layer"]
    if split_attempts[0] == "tensor":
        split_attempts.append("layer")
    for split_try in split_attempts:
        try:
            publish("server-launch", context=CFG["context_size"], mtp_depth=int(CFG.get("mtp_depth") or 0),
                    split_mode=split_try)
            cmd = server_command(binary, main_gguf, ple_gguf, help_text, draft_file=draft_file, split_override=split_try)
            log("  " + " ".join(cmd).replace(CFG["api_key"], "***"))
            with log_path.open("w", encoding="utf-8") as log_fh:
                server = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, env=server_env, cwd=str(binary.parent))
                startup = wait_healthy(server, log_path)
            break
        except SystemExit:
            raise
        except Exception as e:
            if server is not None and server.poll() is None:
                server.terminate()
            server = None
            if split_try != split_attempts[-1]:
                publish("server-fallback", from_split=split_try, to_split="layer",
                        cause=f"{type(e).__name__}: {e}"[:300])
                continue
            fail("server-launch", e, tail_path=root / "logs" / "llama_server.log",
                 hint="OOM at startup: lower context_size / batch_size, confirm PLE is on CPU in the log.")
    publish("serving", startup_secs=startup)

    # 6. Warm-up / self-test -> READY -> keepalive (the last cell keeps running on purpose)
    # Run the first-shape CUDA JIT warm-up BEFORE signalling `ready` so external
    # clients (OpenCode, chatbot, health checks) do not block on a cold 2-3 min pass.
    endpoint = f"{url}/v1" if url else f"http://127.0.0.1:{PORT}/v1 (tunnel failed)"
    publish("warming-up", startup_secs=startup)
    self_test_ok = False
    t_warmup = time.time()
    try:
        banner(6, "Self-test", "warm-up generation (first-shape CUDA JIT) through the local API")
        self_test()
        self_test_ok = True
    except Exception as e:
        log(f"  (self-test failed, server may still work: {e})")
        publish("self-test-failed", cause=str(e)[:300])
    self_test_secs = int(time.time() - t_warmup)

    log("")
    log("#" * 70)
    log(f"#  READY - the server is live ({elapsed()} after start)")
    log(f"#  ENDPOINT : {endpoint}")
    log(f"#  API KEY  : {CFG['api_key']}   (treat URL+key like a secret)")
    log(f"#  MODEL    : {CFG['model_name']}   (context {CFG['context_size']}, MTP depth {int(CFG.get('mtp_depth') or 0)})")
    log(f"#  WARM-UP  : {'ok' if self_test_ok else 'failed'} ({self_test_secs}s)")
    log("#" * 70)
    log(f"#  curl {endpoint}/chat/completions \\")
    log(f"#    -H 'Authorization: Bearer {CFG['api_key']}' -H 'Content-Type: application/json' \\")
    log("#    -d '{\"model\": \"" + CFG["model_name"] + "\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello!\"}]}'")
    log(f"#  Serving for up to {CFG['keepalive_min']} min, then this cell exits on its own.")
    log("#" * 70)
    publish("ready", endpoint=(f"{url}/v1" if url else None), model=CFG["model_name"],
            max_model_len=CFG["context_size"], keepalive_min=CFG["keepalive_min"],
            startup_secs=startup, self_test_ok=self_test_ok, self_test_secs=self_test_secs)

    t_serve = time.time()
    last_active = time.time()
    last_task = -1
    last_heartbeat_up = -1
    idle_min = int(CFG.get("idle_stop_min") or 0)
    while time.time() - t_serve < CFG["keepalive_min"] * 60:
        time.sleep(60)
        if server.poll() is not None:
            tail = tail_of(root / "logs" / "llama_server.log")
            publish("stopped", cause="server-exit", tail=tail[-1500:])
            log("Server exited unexpectedly. Last output:")
            log(tail)
            if tunnel is not None:
                tunnel.terminate()
            sys.exit(1)
        now = time.time()
        state = _slots_state()
        if state is not None:
            processing, task = state
            if processing or task != last_task:
                last_active = now
                last_task = task
        if _idle_expired(last_active, now, idle_min):
            publish("idle-shutdown", idle_min=idle_min, served_min=int((now - t_serve) // 60))
            log(f"   idle for {idle_min} min - shutting down to save GPU quota")
            server.terminate()
            if tunnel is not None:
                tunnel.terminate()
            sys.exit(0)
        up = int((now - t_serve) / 60)
        if up - last_heartbeat_up >= 10:
            last_heartbeat_up = up
            publish("heartbeat", up_min=up, endpoint=(f"{url}/v1" if url else None))
            log(f"   still serving ({up} min) - {endpoint}")
    publish("auto-shutdown", served_min=CFG["keepalive_min"])
    server.terminate()
    if tunnel is not None:
        tunnel.terminate()
    sys.exit(0)


if __name__ == "__main__":
    main()
