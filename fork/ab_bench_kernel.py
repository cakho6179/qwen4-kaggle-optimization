#!/usr/bin/env python3
"""Kaggle GPU A/B bench kernel (optimization track): prebuilt b13146
llama-bench over the packaged-default flag set vs optimisation candidates,
all on one T4x2 session. Does not touch any running serve.

Variants (tensor split, flash-attn on, PLE on CPU like serve):
  base-f16       no speculation, f16 KV (reference)
  mtp2-f16       external MTP draft depth 2 (packaged default)
  mtp2-q8_0      mtp2 + q8_0 KV cache, pp2048 (KV-bandwidth probe)
  ngram-mod-f16  ngram-mod speculation, no draft weights

Run via your Kaggle kernel wrapper/pusher, e.g.:
  python $S wrap fork/ab_bench_kernel.py acc4 qwen4-ab-bench --gpu -- --out {working}
  python $S push kaggle/kernels_generic/qwen4-ab-bench-acc4 --acc acc4 --gpu
ASCII only. Results land in {working}/results.json (kernel output, stays on Kaggle).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/tmp/abbench")
TAG_DEFAULT = "b13146"
MAIN_FILE = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE_FILE = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
MTP_FILE = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
REPO = "unsloth/Qwen4-35B-A3B-GGUF"


def run(cmd, env=None, timeout=3600, label="", cwd=None):
    print(f"+ {' '.join(map(str, cmd))}", flush=True)
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=env, cwd=cwd)
    except FileNotFoundError as e:
        print(f"NOT FOUND {cmd[0]}: {e}", flush=True)
        return 127, f"FileNotFoundError: {e}"
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes)
               else (e.stdout or "")) + \
              ((e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes)
               else (e.stderr or ""))
        print(f"TIMEOUT label={label} secs={time.time() - t:.0f}", flush=True)
        return 124, out
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-2500:], flush=True)
    print(f"rc={r.returncode} secs={time.time() - t:.0f} label={label}", flush=True)
    return r.returncode, out


def find_exe(root, name):
    hits = [p for p in sorted(root.rglob(name)) if p.is_file()]
    return hits[0] if hits else None


def lib_dirs_for(binary):
    dirs = []
    for cand in (binary.parent, binary.parent / "lib",
                 binary.parent.parent / "lib"):
        if cand.is_dir() and str(cand) not in dirs:
            dirs.append(str(cand))
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=TAG_DEFAULT)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    results = {"tag": args.tag, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

    rc, smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total",
                   "--format=csv,noheader"], timeout=60, label="smi")
    results["nvidia_smi"] = smi[-500:]

    # Prebuilt runtime (main + cudart tarballs, same placement as serve kernel).
    pre_dir = WORK / "prebuilt"
    pre_dir.mkdir(parents=True, exist_ok=True)
    for name in (f"llama-{args.tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                 f"cudart-llama-{args.tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"):
        archive = pre_dir / name
        if not archive.exists():
            run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(archive),
                 f"https://github.com/ggml-org/llama.cpp/releases/download/{args.tag}/{name}"],
                timeout=1800, label=f"dl-{name}")
        run(["tar", "-xzf", str(archive), "-C", str(pre_dir)], timeout=600, label=f"tar-{name}")
    bench_bin = find_exe(pre_dir, "llama-bench")
    results["llama_bench"] = str(bench_bin) if bench_bin else None
    if bench_bin is None:
        results["error"] = "llama-bench not found in prebuilt tarballs"
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        print("FATAL no llama-bench", flush=True)
        return
    bench_bin.chmod(0o755)
    # Copy the full cudart family beside libggml-cuda.so (serve-kernel fix).
    for d in lib_dirs_for(bench_bin):
        for lib in sorted(pre_dir.rglob("lib*.so.12*")):
            if not lib.is_file():
                continue
            target = Path(d) / lib.name
            if not target.exists():
                shutil.copy2(lib, target)
            soname12 = re.sub(r"\.so\.\d+.*$", ".so.12", lib.name)
            if soname12 != lib.name:
                alias = Path(d) / soname12
                if not alias.exists():
                    shutil.copy2(lib, alias)
    env = dict(os.environ)
    lib_dirs = lib_dirs_for(bench_bin)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    rc, devout = run([str(bench_bin), "--list-devices"], env=env, timeout=180,
                     label="list-devices", cwd=str(bench_bin.parent))
    results["devices_tail"] = devout[-600:]
    if "CUDA" not in devout:
        results["error"] = "no CUDA devices listed; refusing to bench on CPU"
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        print("FATAL no CUDA devices", flush=True)
        return
    rc, help_out = run([str(bench_bin), "--help"], env=env, timeout=120,
                       label="bench-help", cwd=str(bench_bin.parent))
    results["help_has"] = {f: (f in help_out) for f in
                           ("--ple", "--spec-type", "--spec-draft-n-max", "-md", "-ot")}

    # Weights: main shard + PLE sidecar + external MTP draft.
    from huggingface_hub import hf_hub_download
    model_dir = WORK / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, fname in (("main", MAIN_FILE), ("ple", PLE_FILE), ("mtp", MTP_FILE)):
        paths[label] = str(Path(hf_hub_download(
            repo_id=REPO, filename=fname, local_dir=str(model_dir))))
    results["weights"] = paths

    ple_cpu_ot = "per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU"

    def bench(label, extra, pp=512):
        cmd = [str(bench_bin), "-m", paths["main"], "-sm", "tensor", "-ngl", "999",
               "-fa", "on", "-p", str(pp), "-n", "128", "-r", "3", "-o", "json"]
        if results["help_has"].get("--ple"):
            cmd += ["--ple", paths["ple"]]
        if results["help_has"].get("-ot"):
            cmd += ["-ot", ple_cpu_ot]
        cmd += extra
        rc_b, out = run(cmd, env=env, timeout=3600, label=label, cwd=str(bench_bin.parent))
        entries = []
        try:
            entries = json.loads(out[out.index("["):])
        except Exception:
            pass
        results[label] = {"rc": rc_b, "entries": entries, "tail": out[-1200:]}
        for e in entries:
            if isinstance(e, dict) and "128" in str(e.get("test", "")):
                print(f"SUMMARY {label} test={e.get('test')} avg_ts={e.get('avg_ts')}",
                      flush=True)
        return rc_b

    spec_ok = results["help_has"].get("--spec-type") and results["help_has"].get("--spec-draft-n-max")
    bench("base-f16", ["-ctk", "f16", "-ctv", "f16"])
    if spec_ok:
        bench("mtp2-f16", ["-ctk", "f16", "-ctv", "f16", "-md", paths["mtp"],
                           "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"])
        bench("mtp2-q8_0", ["-ctk", "q8_0", "-ctv", "q8_0", "-md", paths["mtp"],
                            "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], pp=2048)
        bench("ngram-mod-f16", ["-ctk", "f16", "-ctv", "f16",
                                "--spec-type", "ngram-mod"])
    else:
        results["spec_variants_skipped"] = "llama-bench lacks --spec-type/--spec-draft-n-max"

    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("DONE abbench", flush=True)


if __name__ == "__main__":
    main()
