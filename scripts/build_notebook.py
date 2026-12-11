from pathlib import Path
import nbformat as nbf

out = Path(__file__).resolve().parents[1] / "notebooks" / "Qwen4_Kaggle_M0_M4.ipynb"
nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(r'''# Qwen4-35B-A3B on Kaggle T4x2 — M0 to M4

**Objective:** get a real Qwen4-35B-A3B inference run, then optimize and benchmark it on Kaggle's two T4 GPUs.

## Run order

1. Select **GPU T4 x2** in Kaggle Settings.
2. Enable Internet for Hugging Face / GitHub downloads.
3. Run cells top to bottom. M0 audits the live runtime before any large download.
4. M1 fetches pinned prebuilt `llama.cpp` (CUDA 12.8; source build is only a fallback); M2 downloads the backbone + PLE sidecar and performs a smoke test; M3 runs optimization experiments; M4 writes a report.

For serving this model as a **public API** instead of benchmarking, use `notebooks/Qwen4_Kaggle_Serve_API.ipynb` (or `python launch.py serve` from a clone) — same pinned runtime, plus Cloudflare tunnel, API key and keepalive.

**Storage warning:** default IQ3_S backbone (~18.27 GB) + IQ4_NL PLE (~11.52 GB) is approximately 29.8 GB. Kaggle's `/kaggle/working` autosaved area is documented as 20 GB, and `/kaggle/temp` may not exist on the current image, so the setup cell probes scratch candidates (`/tmp`, `/kaggle/tmp`, `/kaggle/temp`, `/kaggle/working`) and picks the first with >=32 GiB free. If insufficient, attach a Kaggle Dataset containing both GGUF files and set `QWEN4_MAIN_GGUF` and `QWEN4_PLE_GGUF` before M2.

**Do not treat T4x2 as one unified 32 GB GPU.** The runtime explicitly splits the backbone across two devices and places the PLE table on CPU. The experiment only counts as successful after the server loads and returns text.'''))

cells.append(nbf.v4.new_code_cell(r'''# Setup — lightweight Python dependencies only; the model itself is not loaded by PyTorch.
%pip -q install -U huggingface_hub requests psutil pandas matplotlib

import os, sys, json, time, math, shutil, signal, subprocess, threading, statistics, textwrap, tarfile, urllib.request
from pathlib import Path
from datetime import datetime, timezone
import requests
import pandas as pd
import psutil

# Probe scratch (v2): /kaggle/temp may not exist on the current image and
# /kaggle/working is only ~20GB. Prefer the first candidate with >=32 GiB free.
def _probe_free(p):
    try:
        return shutil.disk_usage(p if Path(p).exists() else Path(p).parent).free / 1024**3
    except OSError:
        return -1.0

def _choose_root():
    override = os.environ.get("QWEN4_ROOT")
    if override:
        return Path(override)
    candidates = [Path("/tmp/qwen4-kaggle"), Path("/kaggle/tmp/qwen4-kaggle"),
                  Path("/kaggle/temp/qwen4-kaggle"), Path("/kaggle/working/qwen4-kaggle")]
    probes = [(c, _probe_free(c)) for c in candidates]
    print("Scratch probes:", [(str(c), round(f, 1)) for c, f in probes])
    for c, f in probes:
        if f >= 32:
            return c
    return max(probes, key=lambda x: x[1])[0]

ROOT = _choose_root()
try:
    ROOT.mkdir(parents=True, exist_ok=True)
except OSError:
    ROOT = Path("/tmp/qwen4-kaggle")
    ROOT.mkdir(parents=True, exist_ok=True)

for name in ("logs", "artifacts", "models", "results"):
    (ROOT / name).mkdir(parents=True, exist_ok=True)

MODEL_REPO = os.environ.get("QWEN4_MODEL_REPO", "dymoo/Qwen4-35B-A3B-GGUF")
PLE_REPO_OVERRIDE = os.environ.get("QWEN4_PLE_REPO")
QUANT = os.environ.get("QWEN4_QUANT", "IQ3_S").upper()
PORT = int(os.environ.get("QWEN4_PORT", "8080"))
MAX_NEW_TOKENS = int(os.environ.get("QWEN4_MAX_NEW_TOKENS", "128"))
BASE_URL = f"http://127.0.0.1:{PORT}"

LLAMA_TAG = os.environ.get("QWEN4_LLAMA_TAG", "b13146")
REPEATS = int(os.environ.get("QWEN4_REPEATS", "3"))
WARMUP_RUNS = int(os.environ.get("QWEN4_WARMUP", "2"))
LLAMA_REPO = ROOT / "llama.cpp"
LLAMA_BIN = ROOT / "llama-prebuilt" / LLAMA_TAG / "llama-server"  # resolved properly in M1
SERVER_PROC = None
SERVER_LOG_HANDLE = None
MAIN_GGUF = None
PLE_GGUF = None
ENV_REPORT = None
MODEL_MANIFEST = None
RUNTIME_ROWS = []
TRANSFER_ROWS = []

print("Workspace:", ROOT)
print("Quant:", QUANT, "| server port:", PORT)
print("UTC start:", datetime.now(timezone.utc).isoformat())'''))

cells.append(nbf.v4.new_markdown_cell(r'''---
## M0 — Environment and resource audit

This phase is intentionally non-destructive. It checks actual hardware, memory and disk free before downloading multi-GB artifacts.'''))

cells.append(nbf.v4.new_code_cell(r'''def run_capture(command, timeout=120, check=False):
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        if check:
            raise RuntimeError(f"Missing executable: {command[0]}") from exc
        return None, f"missing executable: {command[0]}"
    except subprocess.TimeoutExpired as exc:
        if check:
            raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(map(str, command))}") from exc
        return None, f"timeout after {timeout}s: {' '.join(map(str, command))}"
    output = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(map(str, command))}\n{output[-8000:]}")
    return result, output.strip()


def disk_info(path):
    usage = shutil.disk_usage(path)
    return {"path": str(path), "total_gib": round(usage.total / 1024**3, 2), "free_gib": round(usage.free / 1024**3, 2)}

ENV_REPORT = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version,
    "platform": sys.platform,
    "cpu_count": os.cpu_count(),
    "ram_total_gib": round(psutil.virtual_memory().total / 1024**3, 2),
    "ram_available_gib": round(psutil.virtual_memory().available / 1024**3, 2),
    "workspace": str(ROOT),
    "disk": {"workspace": disk_info(ROOT)},
}
for key, path in {"tmp": Path("/tmp"), "kaggle_tmp": Path("/kaggle/tmp"), "kaggle_working": Path("/kaggle/working"), "kaggle_temp": Path("/kaggle/temp")}.items():
    if path.exists():
        ENV_REPORT["disk"][key] = disk_info(path)

_, nvidia_text = run_capture(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader"])
ENV_REPORT["nvidia_smi"] = nvidia_text
_, nvcc_text = run_capture(["nvcc", "--version"])
_, cmake_text = run_capture(["cmake", "--version"])
_, git_text = run_capture(["git", "--version"])
ENV_REPORT["nvcc"] = nvcc_text
ENV_REPORT["cmake"] = cmake_text
ENV_REPORT["git"] = git_text

try:
    import torch
    ENV_REPORT["torch"] = {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "devices": [
            {"index": i, "name": torch.cuda.get_device_name(i), "total_vram_gib": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2)}
            for i in range(torch.cuda.device_count())
        ],
    }
except Exception as exc:
    ENV_REPORT["torch_error"] = repr(exc)

(ROOT / "artifacts" / "environment.json").write_text(json.dumps(ENV_REPORT, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(ENV_REPORT, indent=2, ensure_ascii=False))

visible_t4 = [d for d in ENV_REPORT.get("torch", {}).get("devices", []) if "T4" in d["name"].upper()]
M0_GPU_OK = len(visible_t4) == 2 and ENV_REPORT.get("torch", {}).get("cuda_available", False)
free_gib = shutil.disk_usage(ROOT).free / 1024**3
print(f"\nM0 GPU check: {'PASS' if M0_GPU_OK else 'CHECK REQUIRED'}")
print(f"Scratch free space: {free_gib:.1f} GiB; default model pair needs ~29.8 GB plus headroom.")
if not M0_GPU_OK:
    raise RuntimeError("M0 gate failed: expected exactly two visible Tesla T4 GPUs. Verify Kaggle Settings → Accelerator → GPU T4 x2, then restart the notebook session.")
if free_gib < 32:
    print("WARNING: scratch space may be insufficient for direct downloads. Use attached GGUF files and set QWEN4_MAIN_GGUF / QWEN4_PLE_GGUF.")'''))

cells.append(nbf.v4.new_markdown_cell(r'''---
## M1 — Runtime: pinned prebuilt llama.cpp (CUDA 12.8), source build as fallback

CUDA 13.x llama.cpp builds abort on Kaggle T4 (driver 580: PTX compiled with an unsupported toolchain), and a from-source build also pays a slow SM75 JIT on first use. The measured-working path on Kaggle T4x2 is the pinned **prebuilt CUDA 12.8** release (default tag `b12977`, override with `QWEN4_LLAMA_TAG`): download the main + cudart tarballs, extract both, and place `libcudart.so.12` beside the binary. A successful runtime check is not yet proof that Qwen4 + external PLE loads; M2 performs that real compatibility test.'''))

cells.append(nbf.v4.new_code_cell(r'''# Pinned prebuilt llama.cpp (CUDA 12.8 main + cudart tarballs). Source build kept as fallback.
def _find_server(root):
    matches = [p for p in Path(root).rglob("llama-server") if p.is_file()]
    return matches[0] if matches else None

def _download_prebuilt():
    dest = ROOT / "llama-prebuilt" / LLAMA_TAG
    dest.mkdir(parents=True, exist_ok=True)
    for name in (f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                 f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
        archive = dest / name
        if not archive.exists():
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}"
            print("Downloading", url)
            urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:
                tf.extractall(dest)
    binary = _find_server(dest)
    if binary is None:
        raise FileNotFoundError(f"llama-server not found under {dest} after extracting {LLAMA_TAG}")
    binary.chmod(0o755)
    for lib in sorted(dest.rglob("libcudart.so*")):  # cudart unpacks beside the tree; server looks beside the binary
        target = binary.parent / lib.name
        if lib.is_file() and not target.exists():
            shutil.copy2(lib, target)
    return binary, LLAMA_TAG, f"prebuilt-cuda12.8-{LLAMA_TAG}"

def _build_from_source():
    if shutil.which("nvcc") is None:
        raise RuntimeError("nvcc is unavailable in this Kaggle session; confirm GPU runtime / CUDA development toolchain.")
    if not LLAMA_REPO.exists():
        _, clone_text = run_capture(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_REPO)], timeout=900, check=True)
        print(clone_text[-2000:])
    build_log = ROOT / "logs" / "llama_cpp_build.log"
    configure = ["cmake", "-S", str(LLAMA_REPO), "-B", str(LLAMA_REPO / "build"),
                 "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF", "-DCMAKE_BUILD_TYPE=Release"]
    with build_log.open("w", encoding="utf-8") as log:
        proc = subprocess.run(configure, text=True, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError("CMake configure failed. See " + str(build_log))
        proc = subprocess.run(["cmake", "--build", str(LLAMA_REPO / "build"), "--config", "Release", "-j2", "--target", "llama-server"], text=True, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError("llama.cpp build failed. Log tail:\n" + build_log.read_text(encoding="utf-8", errors="replace")[-12000:])
    binary = _find_server(LLAMA_REPO / "build")
    if binary is None:
        raise FileNotFoundError("llama-server executable not found after build")
    _, sha = run_capture(["git", "-C", str(LLAMA_REPO), "rev-parse", "HEAD"], check=True)
    return binary, sha, "source-build"

try:
    LLAMA_BIN, LLAMA_SHA, LLAMA_SOURCE = _download_prebuilt()
    print("Using prebuilt llama.cpp:", LLAMA_BIN)
except Exception as exc:
    print(f"Prebuilt download failed ({exc!r}); falling back to source build (CUDA 13 toolchains abort on T4 - check nvcc version).")
    LLAMA_BIN, LLAMA_SHA, LLAMA_SOURCE = _build_from_source()

_, LLAMA_HELP = run_capture([str(LLAMA_BIN), "--help"], timeout=60)
_, LLAMA_DEVICES = run_capture([str(LLAMA_BIN), "--list-devices"], timeout=60)
missing_options = [x for x in ("--split-mode", "--tensor-split") if x not in LLAMA_HELP]
if "--ple" not in LLAMA_HELP and "--shard" not in LLAMA_HELP:
    missing_options.append("--ple/--shard")
if missing_options:
    raise RuntimeError(f"llama-server missing required options {missing_options}")

BUILD_INFO = {"binary": str(LLAMA_BIN), "git_sha": LLAMA_SHA, "source": LLAMA_SOURCE, "devices": LLAMA_DEVICES}
(ROOT / "artifacts" / "llama_cpp_build.json").write_text(json.dumps(BUILD_INFO, indent=2), encoding="utf-8")
print(json.dumps(BUILD_INFO, indent=2))'''))

cells.append(nbf.v4.new_markdown_cell(r'''---
## M2 — Download / attach GGUF assets, start server, and smoke-test inference

Default candidate: sensitivity-guided IQ3_S backbone + IQ4_NL Engram/PLE sidecar. Repository contents are discovered through the Hugging Face API so a changed filename fails loudly instead of loading a wrong file.'''))

cells.append(nbf.v4.new_code_cell(r'''from huggingface_hub import HfApi, hf_hub_download


def discover_hf_file(repo_id, predicate):
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    matches = [f for f in files if predicate(f)]
    return sorted(matches, key=lambda x: ("part" in x.lower(), len(x)))[0] if matches else None


def resolve_model_assets():
    main_override = os.environ.get("QWEN4_MAIN_GGUF")
    ple_override = os.environ.get("QWEN4_PLE_GGUF")
    model_cache = ROOT / "hf-cache"
    model_cache.mkdir(parents=True, exist_ok=True)

    if main_override:
        main_path = Path(main_override)
        if not main_path.is_file():
            raise FileNotFoundError(f"QWEN4_MAIN_GGUF does not exist: {main_path}")
        main_repo, main_filename = "local", str(main_path)
    else:
        main_filename = discover_hf_file(MODEL_REPO, lambda f: f.lower().endswith(f"sg-{QUANT.lower()}.gguf"))
        if not main_filename:
            raise FileNotFoundError(f"Could not discover SG-{QUANT} GGUF in {MODEL_REPO}; inspect the repo files and set QWEN4_MAIN_GGUF.")
        main_repo = MODEL_REPO
        main_path = None

    if ple_override:
        ple_path = Path(ple_override)
        if not ple_path.is_file():
            raise FileNotFoundError(f"QWEN4_PLE_GGUF does not exist: {ple_path}")
        ple_repo, ple_filename = "local", str(ple_path)
    else:
        candidates = [PLE_REPO_OVERRIDE] if PLE_REPO_OVERRIDE else ["unsloth/Qwen4-35B-A3B-GGUF", "dymoo/Qwen4-35B-A3B-GGUF"]
        ple_path = None
        ple_repo, ple_filename = None, None
        for candidate in candidates:
            try:
                found = discover_hf_file(candidate, lambda f: ("engram" in f.lower() or "ple" in f.lower()) and "iq4_nl" in f.lower() and f.lower().endswith((".gguf_file", ".gguf")))
            except Exception as exc:
                print(f"PLE discovery failed for {candidate}: {exc}")
                found = None
            if found:
                ple_repo, ple_filename = candidate, found
                break
        if not ple_filename:
            raise FileNotFoundError("IQ4_NL PLE sidecar not found. Set QWEN4_PLE_REPO or attach a local PLE GGUF and set QWEN4_PLE_GGUF.")

    free_gib = shutil.disk_usage(ROOT).free / 1024**3
    required_gib = (18.3 if main_path is None and QUANT == "IQ3_S" else 20.6 if main_path is None else 0.0) + (11.6 if ple_path is None else 0.0) + 2.0
    if free_gib < required_gib:
        raise OSError(
            f"Only {free_gib:.1f} GiB free in {ROOT}; about {required_gib:.1f} GiB is required for the missing GGUF download(s) plus headroom. "
            "Attach the GGUFs as a Kaggle Dataset and set QWEN4_MAIN_GGUF and QWEN4_PLE_GGUF before rerunning M2."
        )

    if main_path is None:
        print(f"Downloading backbone: {main_repo}/{main_filename}")
        main_path = Path(hf_hub_download(repo_id=main_repo, filename=main_filename, cache_dir=str(model_cache)))
    if ple_path is None:
        print(f"Downloading PLE: {ple_repo}/{ple_filename}")
        ple_path = Path(hf_hub_download(repo_id=ple_repo, filename=ple_filename, cache_dir=str(model_cache)))

    for label, path in (("backbone", main_path), ("PLE", ple_path)):
        if not path.exists() or path.stat().st_size < 1024**3:
            raise RuntimeError(f"{label} GGUF missing or too small: {path}")

    return {
        "main_file": str(main_path), "ple_file": str(ple_path),
        "main_repo": main_repo, "main_filename": main_filename,
        "ple_repo": ple_repo, "ple_filename": ple_filename,
        "main_size_gib": round(main_path.stat().st_size / 1024**3, 3),
        "ple_size_gib": round(ple_path.stat().st_size / 1024**3, 3),
    }

MODEL_MANIFEST = resolve_model_assets()
MAIN_GGUF = Path(MODEL_MANIFEST["main_file"])
PLE_GGUF = Path(MODEL_MANIFEST["ple_file"])
(ROOT / "artifacts" / "model_manifest.json").write_text(json.dumps(MODEL_MANIFEST, indent=2), encoding="utf-8")
print(json.dumps(MODEL_MANIFEST, indent=2))
print("Total asset GiB:", round(MODEL_MANIFEST["main_size_gib"] + MODEL_MANIFEST["ple_size_gib"], 2))'''))

cells.append(nbf.v4.new_code_cell(r'''def make_server_command(*, context_size=1024, split_mode="layer", flash_attention=True, mtp_depth=0,
                        batch_size=512, ubatch_size=128, kv_type="f16", load_mode="none", api_key=None):
    ple_flag = "--ple" if "--ple" in LLAMA_HELP else "--shard"
    cmd = [
        str(LLAMA_BIN), "-m", str(MAIN_GGUF), ple_flag, str(PLE_GGUF),
        "-ot", "per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU",
        "-ngl", "all", "-sm", split_mode, "-c", str(context_size), "-np", "1",
        "-b", str(batch_size), "-ub", str(ubatch_size),
        "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
    ]
    if split_mode != "none":
        cmd += ["-ts", "1,1"]
    if "--flash-attn" in LLAMA_HELP:
        cmd += ["--flash-attn", "on" if flash_attention else "off"]
    if kv_type and "--cache-type-k" in LLAMA_HELP:
        cmd += ["--cache-type-k", kv_type, "--cache-type-v", kv_type]
    if load_mode and "--load-mode" in LLAMA_HELP:
        cmd += ["--load-mode", load_mode]
    if mtp_depth and int(mtp_depth) > 0:
        if "--spec-type" not in LLAMA_HELP or "--spec-draft-n-max" not in LLAMA_HELP:
            raise RuntimeError("This llama-server build does not expose MTP speculative decoding flags")
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(int(mtp_depth))]
    if api_key:
        if "--api-key" not in LLAMA_HELP:
            raise RuntimeError("An API key was requested but this build does not expose --api-key; refusing unauthenticated public serving")
        cmd += ["--api-key", api_key]
    return cmd


def stop_server():
    global SERVER_PROC, SERVER_LOG_HANDLE
    if SERVER_PROC is not None:
        if SERVER_PROC.poll() is None:
            SERVER_PROC.terminate()
            try:
                SERVER_PROC.wait(timeout=30)
            except subprocess.TimeoutExpired:
                SERVER_PROC.kill()
                SERVER_PROC.wait(timeout=10)
        SERVER_PROC = None
    if SERVER_LOG_HANDLE is not None:
        SERVER_LOG_HANDLE.close()
        SERVER_LOG_HANDLE = None


def start_server(*, context_size=1024, split_mode="layer", flash_attention=True, mtp_depth=0,
                 batch_size=512, ubatch_size=128, kv_type="f16", load_mode="none", api_key=None):
    global SERVER_PROC, SERVER_LOG_HANDLE
    stop_server()
    cmd = make_server_command(context_size=context_size, split_mode=split_mode, flash_attention=flash_attention,
                              mtp_depth=mtp_depth, batch_size=batch_size, ubatch_size=ubatch_size,
                              kv_type=kv_type, load_mode=load_mode, api_key=api_key)
    tag = f"{split_mode}_fa{int(flash_attention)}_ctx{context_size}_mtp{int(mtp_depth)}_b{batch_size}"
    log_path = ROOT / "logs" / f"llama_server_{tag}.log"
    SERVER_LOG_HANDLE = log_path.open("w", encoding="utf-8")
    SERVER_PROC = subprocess.Popen(cmd, stdout=SERVER_LOG_HANDLE, stderr=subprocess.STDOUT, text=True)
    print("Started:", " ".join(cmd))
    deadline = time.time() + 900
    while time.time() < deadline:
        if SERVER_PROC.poll() is not None:
            SERVER_LOG_HANDLE.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            raise RuntimeError(f"llama-server exited with code {SERVER_PROC.returncode}. Log tail:\n{tail}")
        try:
            health = requests.get(BASE_URL + "/health", timeout=3)
            if health.status_code == 200:
                print("Server healthy:", health.text[:500])
                return cmd, str(log_path)
        except requests.RequestException:
            pass
        time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
    stop_server()
    raise TimeoutError("llama-server did not become healthy within 15 minutes. Log tail:\n" + tail)


def tokenize_count(text):
    try:
        response = requests.post(BASE_URL + "/tokenize", json={"content": text}, timeout=30)
        response.raise_for_status()
        tokens = response.json().get("tokens")
        return len(tokens) if isinstance(tokens, list) else None
    except Exception:
        return None


def stream_chat(prompt, max_tokens=128, monitor_pid=None):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first_at = None
    chunks, usage = [], {}
    response = requests.post(BASE_URL + "/v1/chat/completions", json=body, stream=True, timeout=(30, 1200))
    _err = response.text if response.status_code == 400 else ""
    if response.status_code == 400 and ("stream_options" in _err or "include_usage" in _err):
        response.close()
        body.pop("stream_options", None)
        response = requests.post(BASE_URL + "/v1/chat/completions", json=body, stream=True, timeout=(30, 1200))
    with response:
        response.raise_for_status()
        for raw in response.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            payload = raw[5:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices", []):
                content = (choice.get("delta") or {}).get("content")
                if content:
                    if first_at is None:
                        first_at = time.perf_counter()
                    chunks.append(content)
    end = time.perf_counter()
    output = "".join(chunks)
    ttft = first_at - start if first_at is not None else None
    completion_tokens = usage.get("completion_tokens")
    exact_tokens = completion_tokens is not None
    if completion_tokens is None and output:
        completion_tokens = tokenize_count(output)
        exact_tokens = completion_tokens is not None
    decode_s = end - first_at if first_at is not None else None
    return {
        "output_text": output,
        "ttft_s": ttft,
        "wall_time_s": end - start,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion_tokens,
        "tokens_exact": exact_tokens,
        "decode_tokens_per_s": completion_tokens / decode_s if completion_tokens and decode_s and decode_s > 0 else None,
    }

SMOKE_PROMPT = "Explain why placing a large embedding table on CPU can reduce GPU memory pressure, and give two limitations. Keep the answer concise."
server_cmd, smoke_log = start_server(context_size=1024, split_mode="layer", flash_attention=True)
smoke_result = stream_chat(SMOKE_PROMPT, max_tokens=96)
if not smoke_result["output_text"].strip():
    raise RuntimeError("Smoke test returned empty output. Inspect " + smoke_log)
SMOKE_RESULT = {k: v for k, v in smoke_result.items() if k != "output_text"}
SMOKE_RESULT["output_preview"] = smoke_result["output_text"][:1200]
(ROOT / "artifacts" / "m2_smoke_test.json").write_text(json.dumps(SMOKE_RESULT, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(SMOKE_RESULT, indent=2, ensure_ascii=False))'''))

cells.append(nbf.v4.new_markdown_cell(r'''---
## M3 — Optimization experiments

We measure (1) host↔GPU transfer with pageable vs pinned memory and (2) real model inference under controlled runtime configurations. `layer` is the default multi-GPU strategy; `tensor` is the experimental comparison (`row` is deprecated upstream); batch size and MTP depth are swept because prior Kaggle T4x2 art measured them as the biggest levers (batch 512→1024: +45% decode; MTP depth must be swept 0/1/2 because depth>=2 + FlashAttention has an open CUDA crash report, #33673). A failed configuration is retained as a failed row.'''))

cells.append(nbf.v4.new_code_cell(r'''# CUDA transfer microbenchmark. This measures DMA transfer behavior, not end-to-end model tokens/s.
import torch

def benchmark_transfer(device_index, size_mib=64, repeats=20):
    if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device_index} not available")
    device = torch.device(f"cuda:{device_index}")
    count = size_mib * 1024 * 1024
    gpu = torch.empty(count, dtype=torch.uint8, device=device)
    rows = []
    for pinned in (False, True):
        host = torch.empty(count, dtype=torch.uint8, pin_memory=pinned)
        host.fill_(3)
        for _ in range(3):
            gpu.copy_(host, non_blocking=pinned)
        torch.cuda.synchronize(device)
        stream = torch.cuda.Stream(device=device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for _ in range(repeats):
            gpu.copy_(host, non_blocking=pinned)
        end.record(stream)
        end.synchronize()
        h2d_ms = start.elapsed_time(end) / repeats
        host_out = torch.empty(count, dtype=torch.uint8, pin_memory=pinned)
        start.record(stream)
        for _ in range(repeats):
            host_out.copy_(gpu, non_blocking=pinned)
        end.record(stream)
        end.synchronize()
        d2h_ms = start.elapsed_time(end) / repeats
        rows.append({
            "gpu_index": device_index, "gpu_name": torch.cuda.get_device_name(device_index),
            "size_mib": size_mib, "repeats": repeats, "host_pinned": pinned,
            "h2d_ms_per_copy": h2d_ms, "h2d_gib_s": (size_mib / 1024) / (h2d_ms / 1000),
            "d2h_ms_per_copy": d2h_ms, "d2h_gib_s": (size_mib / 1024) / (d2h_ms / 1000),
        })
        del host, host_out
    del gpu
    torch.cuda.empty_cache()
    return rows

TRANSFER_ROWS = []
# Run transfer tests with no model-side experiment in progress.
stop_server()
for gpu_index in range(torch.cuda.device_count()):
    try:
        TRANSFER_ROWS.extend(benchmark_transfer(gpu_index, size_mib=64, repeats=20))
    except Exception as exc:
        TRANSFER_ROWS.append({"gpu_index": gpu_index, "error": repr(exc)})
pd.DataFrame(TRANSFER_ROWS).to_csv(ROOT / "results" / "transfer_benchmark.csv", index=False)
print(pd.DataFrame(TRANSFER_ROWS).to_string(index=False))'''))

cells.append(nbf.v4.new_code_cell(r'''# Async-copy / compute-overlap prototype. This is not wired into llama.cpp's PLE loader.
def benchmark_async_overlap(device_index, size_mib=32, iterations=20, matmul_dim=768):
    device = torch.device(f"cuda:{device_index}")
    n = size_mib * 1024 * 1024
    host = [torch.empty(n, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    device_buffers = [torch.empty(n, dtype=torch.uint8, device=device) for _ in range(2)]
    a = torch.randn((matmul_dim, matmul_dim), device=device, dtype=torch.float16)
    b = torch.randn((matmul_dim, matmul_dim), device=device, dtype=torch.float16)
    copy_stream, compute_stream = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    with torch.cuda.stream(copy_stream): device_buffers[0].copy_(host[0], non_blocking=True)
    with torch.cuda.stream(compute_stream): _ = a @ b
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for i in range(iterations):
        slot = i % 2
        device_buffers[slot].copy_(host[slot], non_blocking=True)
        _ = a @ b
    torch.cuda.synchronize(device)
    sequential_s = time.perf_counter() - start
    start = time.perf_counter()
    for i in range(iterations):
        slot = i % 2
        with torch.cuda.stream(copy_stream): device_buffers[slot].copy_(host[slot], non_blocking=True)
        with torch.cuda.stream(compute_stream): _ = a @ b
    torch.cuda.synchronize(device)
    overlapped_s = time.perf_counter() - start
    return {"gpu_index": device_index, "gpu_name": torch.cuda.get_device_name(device_index), "size_mib_per_copy": size_mib, "iterations": iterations, "sequential_s": sequential_s, "overlapped_s": overlapped_s, "overlap_speedup": sequential_s / overlapped_s if overlapped_s else None, "note": "independent transfer+GEMM prototype; not model-integrated PLE prefetch"}

ASYNC_OVERLAP_ROWS = []
for gpu_index in range(torch.cuda.device_count()):
    try: ASYNC_OVERLAP_ROWS.append(benchmark_async_overlap(gpu_index))
    except Exception as exc: ASYNC_OVERLAP_ROWS.append({"gpu_index": gpu_index, "error": repr(exc)})
pd.DataFrame(ASYNC_OVERLAP_ROWS).to_csv(ROOT / "results" / "async_overlap_benchmark.csv", index=False)
print(pd.DataFrame(ASYNC_OVERLAP_ROWS).to_string(index=False))''' ))

cells.append(nbf.v4.new_code_cell(r'''# Resource monitor for the server process and both visible GPUs.
class ResourceMonitor:
    def __init__(self, pid, interval=0.5):
        self.pid, self.interval = pid, interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None
    def _loop(self):
        try:
            process = psutil.Process(self.pid)
        except Exception:
            process = None
        while not self.stop_event.is_set():
            row = {"time": time.time()}
            if process:
                try:
                    rss = process.memory_info().rss
                    for child in process.children(recursive=True):
                        try: rss += child.memory_info().rss
                        except Exception: pass
                    row["server_rss_gib"] = rss / 1024**3
                except Exception: pass
            try:
                result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
                for line in result.stdout.splitlines():
                    idx, mem, util = [v.strip() for v in line.split(",")]
                    row[f"gpu{idx}_memory_mib"] = float(mem)
                    row[f"gpu{idx}_util_pct"] = float(util)
            except Exception: pass
            self.samples.append(row)
            self.stop_event.wait(self.interval)
    def __enter__(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self
    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread: self.thread.join(timeout=3)
    def summary(self):
        result = {}
        keys = sorted({k for row in self.samples for k in row if k != "time"})
        for key in keys:
            values = [row[key] for row in self.samples if key in row]
            if values:
                result["peak_" + key] = max(values)
                if key.endswith("util_pct"):
                    result["mean_" + key] = sum(values) / len(values)
        return result


def benchmark_repeats(prompt, repeats=3, max_tokens=128):
    # Two full-length warm-ups, not counted: the first generation on a fresh
    # server pays buffer allocation and is not a measurement (prior Kaggle art).
    for _ in range(WARMUP_RUNS):
        stream_chat(prompt, max_tokens=max_tokens)
    rows = []
    for repeat_idx in range(repeats):
        with ResourceMonitor(SERVER_PROC.pid) as monitor:
            measured = stream_chat(prompt, max_tokens=max_tokens)
        measured.update(monitor.summary())
        measured["repeat"] = repeat_idx + 1
        rows.append(measured)
    return rows

BENCH_PROMPT = (
    "You are evaluating an inference runtime. Explain the trade-offs among layer-wise multi-GPU splitting, "
    "row-wise splitting, and CPU offloading for a mixture-of-experts language model. Use a numbered list, "
    "then give a recommendation for two PCIe-connected 16 GB GPUs. Be precise and concise."
)

SWEEP = [
    {"name": "layer_fa_b512_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
    {"name": "tensor_fa_b512_ctx1024", "split_mode": "tensor", "flash_attention": True, "context_size": 1024, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
    {"name": "layer_fa_b512_mtp2_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 2, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
    {"name": "layer_fa_b512_mtp1_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 1, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
    {"name": "layer_fa_b1024_mtp2_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 2, "batch_size": 1024, "ubatch_size": 256, "kv_type": "f16", "load_mode": "none"},
    {"name": "layer_nofa_b512_ctx1024", "split_mode": "layer", "flash_attention": False, "context_size": 1024, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
    {"name": "layer_fa_b512_ctx2048", "split_mode": "layer", "flash_attention": True, "context_size": 2048, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
]
# MTP entries fail individually (recorded as failed rows) if flags are missing or the #33673 crash triggers.

RUNTIME_ROWS = []
for cfg in SWEEP:
    print("\n=== Experiment:", cfg["name"], "===")
    try:
        _, log_path = start_server(
            context_size=cfg["context_size"],
            split_mode=cfg["split_mode"],
            flash_attention=cfg["flash_attention"],
            mtp_depth=cfg["mtp_depth"],
            batch_size=cfg["batch_size"],
            ubatch_size=cfg["ubatch_size"],
            kv_type=cfg["kv_type"],
            load_mode=cfg["load_mode"],
        )
        measurements = benchmark_repeats(BENCH_PROMPT, repeats=REPEATS, max_tokens=MAX_NEW_TOKENS)
        for row in measurements:
            row.update(cfg)
            row["config_name"] = cfg["name"]
            row["status"] = "ok"
            row["server_log"] = log_path
            RUNTIME_ROWS.append(row)
        measured_tps = [r["decode_tokens_per_s"] for r in measurements if r.get("decode_tokens_per_s") is not None]
        print("median TPS:", statistics.median(measured_tps) if measured_tps else "unavailable (token usage/tokenizer endpoint not returned)")
    except Exception as exc:
        print("FAILED:", repr(exc))
        RUNTIME_ROWS.append({**cfg, "config_name": cfg["name"], "status": "failed", "error": repr(exc)})
    finally:
        stop_server()

pd.DataFrame(RUNTIME_ROWS).to_csv(ROOT / "results" / "runtime_benchmark.csv", index=False)
print("\nRuntime rows:", len(RUNTIME_ROWS))
display_cols = [c for c in ["config_name", "status", "ttft_s", "decode_tokens_per_s", "error"] if c in pd.DataFrame(RUNTIME_ROWS).columns]
print(pd.DataFrame(RUNTIME_ROWS)[display_cols].to_string(index=False) if display_cols else "No runtime rows")'''))

cells.append(nbf.v4.new_markdown_cell(r'''### M3 research utility — PLE cache-policy simulation

This is deliberately trace-driven. A synthetic Zipf trace is useful for testing the simulator, but **is not evidence** of Qwen4's actual PLE lookup locality. To make a model-level claim, instrument `llama.cpp` to export real PLE row IDs or lookup events and rerun this cell with that trace.'''))

cells.append(nbf.v4.new_code_cell(r'''from collections import Counter, OrderedDict
import random

def synthetic_zipf_trace(n_requests=100_000, vocabulary=1_000_000, alpha=1.1, seed=42):
    rng = random.Random(seed)
    weights = [1.0 / ((rank + 1) ** alpha) for rank in range(vocabulary)]
    total = sum(weights)
    cdf, acc = [], 0.0
    for weight in weights:
        acc += weight / total
        cdf.append(acc)
    trace = []
    for _ in range(n_requests):
        x, lo, hi = rng.random(), 0, vocabulary - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < x: lo = mid + 1
            else: hi = mid
        trace.append(lo)
    return trace

def cache_simulate(trace, capacities):
    rows = []
    for cap in capacities:
        lru, lru_hits = OrderedDict(), 0
        cache, freq, last_seen, lfu_hits = set(), Counter(), {}, 0
        for i, key in enumerate(trace):
            if key in lru:
                lru_hits += 1
                lru.move_to_end(key)
            else:
                if len(lru) >= cap: lru.popitem(last=False)
                lru[key] = None
            if key in cache:
                lfu_hits += 1
            else:
                if len(cache) >= cap:
                    victim = min(cache, key=lambda k: (freq[k], last_seen.get(k, -1)))
                    cache.remove(victim)
                cache.add(key)
            freq[key] += 1
            last_seen[key] = i
        rows.extend([
            {"trace_type": "synthetic_zipf", "policy": "LRU", "capacity": cap, "requests": len(trace), "hit_rate": lru_hits / max(1, len(trace))},
            {"trace_type": "synthetic_zipf", "policy": "LFU", "capacity": cap, "requests": len(trace), "hit_rate": lfu_hits / max(1, len(trace))},
        ])
    return rows

CACHE_ROWS = cache_simulate(synthetic_zipf_trace(), capacities=[1_000, 5_000, 10_000, 25_000])
pd.DataFrame(CACHE_ROWS).to_csv(ROOT / "results" / "ple_cache_simulation_synthetic.csv", index=False)
print(pd.DataFrame(CACHE_ROWS).to_string(index=False))'''))

cells.append(nbf.v4.new_markdown_cell(r'''---
## M4 — Aggregate, select, and export results

The report selects the fastest successful configuration by median measured decode TPS. It also preserves every run, including failed configurations. This sweep uses three repeats per configuration (plus two warm-ups); a final claim should be based on at least five repeated runs of the winning configuration.'''))

cells.append(nbf.v4.new_code_cell(r'''from pathlib import Path

def md_table(df):
    cols = list(df.columns)
    def cell(v):
        return str(v).replace("|", "\\|").replace("\n", " ")
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(cell(row[c]) for c in cols) + " |")
    return "\n".join(out)

results_dir = ROOT / "results"
results_dir.mkdir(parents=True, exist_ok=True)
results_df = pd.DataFrame(RUNTIME_ROWS)
results_csv = results_dir / "runtime_benchmark.csv"
results_df.to_csv(results_csv, index=False)

successful = results_df[results_df.get("status", pd.Series(index=results_df.index, dtype=str)) == "ok"].copy() if not results_df.empty else pd.DataFrame()
if not successful.empty and "decode_tokens_per_s" in successful:
    summary_df = successful.groupby("config_name", dropna=False).agg(
        median_tps=("decode_tokens_per_s", "median"),
        min_tps=("decode_tokens_per_s", "min"),
        max_tps=("decode_tokens_per_s", "max"),
        median_ttft_s=("ttft_s", "median"),
        runs=("decode_tokens_per_s", "count"),
    ).reset_index().sort_values("median_tps", ascending=False)
else:
    summary_df = pd.DataFrame()

summary_payload = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "environment": ENV_REPORT,
    "build": BUILD_INFO,
    "model": MODEL_MANIFEST,
    "successful_runs": int(len(successful)),
    "failed_runs": int((results_df.get("status", pd.Series(dtype=str)) == "failed").sum()) if not results_df.empty else 0,
    "best_config": summary_df.iloc[0].to_dict() if not summary_df.empty else None,
}
(results_dir / "benchmark_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

report_lines = [
    "# Qwen4-35B-A3B Kaggle T4x2 benchmark report", "",
    f"Generated: {summary_payload['generated_utc']}",
    f"Successful measured rows: {len(successful)}",
    f"Failed configuration rows: {summary_payload['failed_runs']}", "",
]
if not summary_df.empty:
    report_lines += ["## Throughput summary", "", md_table(summary_df), ""]
    best = summary_df.iloc[0]
    report_lines += [f"## Best observed configuration", "", f"`{best['config_name']}` — median {best['median_tps']:.3f} tokens/s across {int(best['runs'])} run(s).", ""]
else:
    report_lines += ["No successful timed inference rows. Inspect `logs/llama_server_*.log` and the `error` column in `runtime_benchmark.csv`.", ""]
report_lines += [
    "## Interpretation and limitations", "",
    "- Use only exact token counts for definitive tokens/s comparisons; inspect the `tokens_exact` column.",
    "- TTFT includes HTTP/request overhead and should be interpreted as an end-to-end first-token measure.",
    "- The synthetic PLE cache trace is a simulator validation workload, not a real Qwen PLE access trace.",
    "- No BF16 reference logits were evaluated; therefore this report does not claim quality retention or perplexity parity.",
    "- Re-run the best configuration at least five times before publishing a speed claim.", "",
]
report_path = results_dir / "benchmark_report.md"
report_path.write_text("\n".join(report_lines), encoding="utf-8")

if not summary_df.empty:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.bar(summary_df["config_name"].astype(str), summary_df["median_tps"])
    plt.ylabel("Median decode tokens/s")
    plt.xlabel("Configuration")
    plt.title("Qwen4 T4x2 — median decode throughput")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(results_dir / "decode_tps_by_config.png", dpi=160)
    plt.show()

if TRANSFER_ROWS:
    pd.DataFrame(TRANSFER_ROWS).to_csv(results_dir / "transfer_benchmark.csv", index=False)
if 'CACHE_ROWS' in globals():
    pd.DataFrame(CACHE_ROWS).to_csv(results_dir / "ple_cache_simulation_synthetic.csv", index=False)

print("\n--- Summary ---")
print(summary_df.to_string(index=False) if not summary_df.empty else "No successful benchmark summary")
print("\nReport:", report_path)
print("All outputs:", results_dir)
stop_server()'''))

cells.append(nbf.v4.new_markdown_cell(r'''## Next research iteration

1. Pin the exact successful prebuilt tag (`QWEN4_LLAMA_TAG`, default `b12977`) and rerun M0–M2 from a clean Kaggle session.
2. Repeat the best configuration five or more times; compare median and IQR.
3. Add IQ4_XS backbone only if the scratch filesystem can hold the second model pair. Compare quality using matched BF16 reference logits / KLD or a fixed task set; do not infer quality from quant name.
4. Instrument actual PLE row lookups inside the runtime before using the LRU/LFU cache simulation to justify a PLE cache policy. Upstream already has TENSOR_READ_LAZY + batched readahead (llama.cpp #27794/#27837, discussion #27864) with a measured-negative smart-cache result — a custom cache must beat that baseline on a real CUDA trace.
5. Only then prototype an upstream C++ async-prefetch patch. The pinned-memory microbenchmark is a prerequisite signal, not proof of an end-to-end gain.
6. To serve publicly, switch to `notebooks/Qwen4_Kaggle_Serve_API.ipynb` or `python launch.py serve` (Cloudflare tunnel + API key + keepalive, modelled on kaggle-tpu-lab).

### Troubleshooting checkpoints

- **CUDA OOM at startup:** lower context size / batch size, ensure PLE is placed on CPU, verify both CUDA devices were detected, then inspect the server log.
- **Only one GPU gets memory:** inspect `--list-devices`, `nvidia-smi`, and `--split-mode`; do not assume the runtime inferred both devices.
- **External PLE not found:** inspect `--help` for `--ple` or `--shard`; verify the IQ4_NL sidecar file and tensor name.
- **Disk preflight fails:** the setup cell probes `/tmp`, `/kaggle/tmp`, `/kaggle/temp`, `/kaggle/working`; or mount the model files in a Kaggle Dataset and set `QWEN4_MAIN_GGUF` / `QWEN4_PLE_GGUF` to their mounted paths.
- **MTP crashes mid-generation (illegal memory access):** known open bug with depth>=2 + FlashAttention (llama.cpp #33673). Fall back to `mtp_depth=1` or `0`; the failed config row is kept as evidence.
- **PTX/toolchain error at server start:** you are on a CUDA 13.x build. Use the pinned CUDA 12.8 prebuilt (`QWEN4_LLAMA_TAG`), not a source build with a CUDA 13 nvcc.

'''))

nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10+"},
    "colab": {"name": "Qwen4_Kaggle_M0_M4.ipynb", "provenance": []},
}
nbf.write(nb, out)
print(out)
