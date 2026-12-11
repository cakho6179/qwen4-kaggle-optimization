#!/usr/bin/env python3
"""Kaggle GPU bench kernel (fork milestone 1): build pinned llama.cpp from
source for sm75 only, with NCCL vendored from the pip wheel, then bench
llama-bench (pp512/tg128, layer vs tensor) against the official prebuilt
b13146 binaries on the same T4x2 session and model.

Run via your Kaggle kernel wrapper/pusher, e.g.:
  python $S wrap fork/bench_kernel.py acc7 qwen4-forkbench --gpu -- --out {working}
  python $S push kaggle/kernels_generic/qwen4-forkbench-acc7 --acc acc7 --gpu
ASCII only. Results land in {working}/results.json (kernel output, stays on Kaggle).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/tmp/forkbench")


def run(cmd, env=None, timeout=3600, label="", cwd=None):
    print(f"+ {' '.join(map(str, cmd))}", flush=True)
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd)
    except FileNotFoundError as e:
        print(f"NOT FOUND {cmd[0]}: {e}", flush=True)
        return 127, f"FileNotFoundError: {e}"
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + \
              ((e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
        print(f"TIMEOUT label={label} secs={time.time()-t:.0f}", flush=True)
        return 124, out
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-2500:], flush=True)
    print(f"rc={r.returncode} secs={time.time()-t:.0f} label={label}", flush=True)
    return r.returncode, out


def find_nvcc():
    import glob as _glob
    import sysconfig as _sc
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    purelib = _sc.get_paths()["purelib"]
    patterns = ("/usr/local/cuda*/bin/nvcc", "/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc",
                "/opt/conda/bin/nvcc", f"{purelib}/nvidia/cuda_nvcc/bin/nvcc",
                f"{purelib}/nvidia/cuda_nvcc_cu12/bin/nvcc")
    for pat in patterns:
        hits = sorted(_glob.glob(pat))
        if hits:
            return Path(hits[0])
    return None


def assemble_pip_toolkit(pipdir):
    """Assemble a CUDA_HOME tree from pip wheels (nvcc/runtime/cublas/cusparse)."""
    home = WORK / "cuda-home"
    (home / "bin").mkdir(parents=True, exist_ok=True)
    (home / "include").mkdir(parents=True, exist_ok=True)
    (home / "lib64").mkdir(parents=True, exist_ok=True)
    nvcc_pkg = pipdir / "nvidia" / "cuda_nvcc"
    # Copy (not symlink) the nvcc bin dir so relative resource lookup uses CUDA_HOME.
    if (nvcc_pkg / "bin").exists():
        shutil.copytree(nvcc_pkg / "bin", home / "bin", dirs_exist_ok=True)
    if (nvcc_pkg / "nvvm").exists():
        shutil.copytree(nvcc_pkg / "nvvm", home / "nvvm", dirs_exist_ok=True)
    for pkg in ("cuda_runtime", "cublas", "cusparse", "cufft", "curand", "cusolver"):
        inc = pipdir / "nvidia" / pkg / "include"
        if inc.exists():
            for h in inc.iterdir():
                target = home / "include" / h.name
                if not target.exists():
                    os.symlink(h, target)
        lib = pipdir / "nvidia" / pkg / "lib"
        if lib.exists():
            for so in lib.rglob("*.so*"):
                if so.is_file():
                    target = home / "lib64" / so.name
                    if not target.exists():
                        os.symlink(so, target)
    nvcc = home / "bin" / "nvcc"
    return nvcc if nvcc.exists() else None


def find_exe(root, name):
    hits = sorted(p for p in Path(root).rglob(name) if p.is_file())
    return hits[0] if hits else None


def lib_dirs_for(binary, root):
    dirs = {str(binary.parent)}
    for p in Path(root).rglob("libggml*.so*"):
        dirs.add(str(p.parent))
    return sorted(dirs)


def bench(binary, env, model, split_mode, label, results):
    out_file = WORK / f"bench-{label}.json"
    rc, out = run([str(binary), "-m", str(model), "-sm", split_mode, "-ngl", "999",
                   "-fa", "on", "-ctk", "f16", "-ctv", "f16",
                   "-p", "512", "-n", "128", "-r", "3", "-o", "json"],
                  env=env, timeout=1800, label=label, cwd=str(binary.parent))
    entries = []
    try:
        entries = json.loads(out[out.index("["):])
    except Exception:
        try:
            entries = json.loads(out_file.read_text()) if out_file.exists() else []
        except Exception:
            entries = []
    results[label] = {"rc": rc, "entries": entries, "tail": out[-1200:]}
    for e in entries:
        if isinstance(e, dict) and "128" in str(e.get("test", "")):
            print(f"SUMMARY {label} test={e.get('test')} avg_ts={e.get('avg_ts')} std_ts={e.get('std_ts')}", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="b13146")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-repo", default="unsloth/Qwen4-35B-A3B-GGUF")
    ap.add_argument("--model-files", default="UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf,UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    results = {"tag": args.tag, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rc_smi, smi_out = run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                          timeout=60, label="diag-nvidia-smi")
    results["nvidia_smi"] = smi_out[-500:]
    rc_torch, torch_out = run([sys.executable, "-c",
                               "import torch; print(torch.cuda.is_available(), torch.cuda.device_count(), "
                               "[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"],
                              timeout=180, label="diag-torch")
    results["torch_cuda"] = torch_out[-300:]

    nvcc_bin = find_nvcc()
    cuda_home = None
    import sysconfig as _sc
    purelib = Path(_sc.get_paths()["purelib"])
    if nvcc_bin is not None and "dist-packages" in str(nvcc_bin) or "site-packages" in str(nvcc_bin):
        # nvcc wheel already installed (e.g. as a torch dependency): merge its
        # sibling runtime/cublas packages into a CUDA_HOME tree, no download.
        print("nvcc found in site-packages; assembling CUDA_HOME from installed wheels...", flush=True)
        nvcc_bin = assemble_pip_toolkit(purelib) or nvcc_bin
        cuda_home = str(WORK / "cuda-home")
    elif nvcc_bin is None:
        print("nvcc not found; assembling CUDA 12.8 toolkit from pip wheels (with retry)...", flush=True)
        # NOTE: apt CUDA 13.0 toolkit builds binaries whose runtime the Kaggle
        # driver rejects ("driver version is insufficient"), so pip cu12 first.
        for attempt in range(2):
            rc_pip, _ = run([sys.executable, "-m", "pip", "install", "-q", "--retries", "8", "--timeout", "120",
                             "--target", str(WORK / "pylibs"),
                             "nvidia-cuda-nvcc-cu12", "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12",
                             "nvidia-cusparse-cu12", "nvidia-cufft-cu12", "nvidia-curand-cu12", "nvidia-cusolver-cu12"],
                            timeout=2400, label=f"pip-toolkit-{attempt}")
            if rc_pip == 0:
                break
            time.sleep(20)
        nvcc_bin = assemble_pip_toolkit(WORK / "pylibs")
        cuda_home = str(WORK / "cuda-home")
        if nvcc_bin is None and shutil.which("apt-get"):
            print("pip toolkit failed; trying apt nvidia-cuda-toolkit...", flush=True)
            run(["apt-get", "update", "-qq"], timeout=900, label="apt-update")
            run(["apt-get", "install", "-y", "-qq", "nvidia-cuda-toolkit", "nvidia-cuda-dev"], timeout=2400, label="apt-toolkit")
            nvcc_bin = find_nvcc()
            if nvcc_bin is not None:
                cuda_home = str(nvcc_bin.parent.parent)
    results["nvcc_path"] = str(nvcc_bin) if nvcc_bin else None
    if nvcc_bin is None:
        results["error"] = "nvcc missing everywhere and pip toolkit assembly failed"
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))
        print("FATAL nvcc missing", flush=True)
        return
    env_extra = {"PATH": str(nvcc_bin.parent) + os.pathsep + os.environ.get("PATH", "")}
    if cuda_home:
        env_extra["CUDA_PATH"] = cuda_home
    rc, nvcc_text = run([str(nvcc_bin), "--version"], timeout=60, label="nvcc")
    results["nvcc"] = nvcc_text[-400:]
    # gcc/g++ and cmake diag for the record
    for tool in ("gcc", "g++", "cmake", "tar"):
        rc_t, out_t = run([tool, "--version"], timeout=60, label=f"ver-{tool}")
        results[f"ver_{tool}"] = out_t[:200]

    src = WORK / "llama.cpp"
    if not (src / ".git").exists():
        run(["git", "clone", "--depth", "1", "--branch", args.tag,
             "https://github.com/ggml-org/llama.cpp.git", str(src)], timeout=1800, label="clone")

    # NCCL from pip wheel (prebuilt release has no usable libnccl on Kaggle).
    pipdir = WORK / "pylibs"
    run([sys.executable, "-m", "pip", "install", "-q", "--target", str(pipdir), "nvidia-nccl-cu12"],
        timeout=1200, label="pip-nccl")
    nccl_root = pipdir / "nvidia" / "nccl"
    nccl_lib = next((p for p in sorted((nccl_root / "lib").rglob("libnccl.so.2")) if p.is_file()), None) \
        if (nccl_root / "lib").exists() else None
    results["nccl_root"] = str(nccl_root)
    results["nccl_lib"] = str(nccl_lib) if nccl_lib else None
    print(f"NCCL root={nccl_root} lib={nccl_lib}", flush=True)

    # Source build: sm75 only, NCCL linked from the wheel.
    build = src / "build-sm75"
    cmake_cmd = ["cmake", "-S", str(src), "-B", str(build),
                 "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF",
                 "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF", "-DGGML_CUDA_NCCL=ON"]
    if nccl_root.exists():
        cmake_cmd.append(f"-DNCCL_ROOT={nccl_root}")
    build_env = {**os.environ, **env_extra}
    rc_conf, conf_out = run(cmake_cmd, env=build_env, timeout=1800, label="cmake-configure")
    if rc_conf != 0 and "cuda_driver" in conf_out:
        # apt toolkit lacks the libcuda stub target; VMM off drops that link dep.
        print("configure failed on CUDA::cuda_driver; retrying with GGML_CUDA_NO_VMM=ON", flush=True)
        build = src / "build-sm75-novmm"
        cmake_cmd = [c if not c.startswith("-B") else "-B" for c in cmake_cmd]
        cmake_cmd = ["cmake", "-S", str(src), "-B", str(build),
                     "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF",
                     "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF", "-DGGML_CUDA_NCCL=ON",
                     "-DGGML_CUDA_NO_VMM=ON"]
        if nccl_root.exists():
            cmake_cmd.append(f"-DNCCL_ROOT={nccl_root}")
        rc_conf, _ = run(cmake_cmd, env=build_env, timeout=1800, label="cmake-configure-novmm")
    built_bench = None
    if rc_conf == 0:
        rc_build, _ = run(["cmake", "--build", str(build), "-j", "4", "--target", "llama-bench", "llama-server"],
                          env=build_env, timeout=7200, label="cmake-build")
        if rc_build == 0:
            built_bench = find_exe(build, "llama-bench")
    results["built_bench"] = str(built_bench) if built_bench else None

    # Prebuilt b13146 (main + cudart tarballs, same placement as serve kernel).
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
    pre_bench = find_exe(pre_dir, "llama-bench")
    if pre_bench is not None:
        pre_bench.chmod(0o755)
        import re as _re
        for d in lib_dirs_for(pre_bench, pre_dir):
            for lib in sorted(pre_dir.rglob("lib*.so.12*")):
                if lib.is_file():
                    target = Path(d) / lib.name
                    if not target.exists():
                        shutil.copy2(lib, target)
                    soname12 = _re.sub(r"\.so\.\d+.*$", ".so.12", lib.name)
                    if soname12 != lib.name:
                        alias = Path(d) / soname12
                        if not alias.exists():
                            shutil.copy2(lib, alias)
    results["prebuilt_bench"] = str(pre_bench) if pre_bench else None

    # Model files (full split pack so llama-bench loads both shards).
    model_dir = WORK / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download
    model_path = None
    for f in [x.strip() for x in args.model_files.split(",") if x.strip()]:
        p = Path(hf_hub_download(repo_id=args.model_repo, filename=f, local_dir=str(model_dir)))
        if model_path is None:
            model_path = p
    results["model"] = str(model_path)

    def env_for(binary, root, extra_nccl=False):
        dirs = lib_dirs_for(binary, root)
        if extra_nccl and nccl_lib is not None:
            dirs = [str(nccl_lib.parent)] + dirs
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        env = {**os.environ, "LD_LIBRARY_PATH": ":".join(dirs + ([existing] if existing else []))}
        return env

    if pre_bench is not None:
        cuda_lib = next((p for p in sorted(pre_dir.rglob("libggml-cuda.so*")) if p.is_file()), None)
        if cuda_lib is not None:
            rc_ldd, ldd_out = run(["ldd", str(cuda_lib)], env=env_for(pre_bench, pre_dir),
                                  timeout=60, label="prebuilt-ldd")
            results["prebuilt_ldd_unresolved"] = [ln.strip() for ln in ldd_out.splitlines() if "not found" in ln]
        rc, devout = run([str(pre_bench), "--list-devices"], env=env_for(pre_bench, pre_dir),
                         timeout=120, label="prebuilt-list-devices", cwd=str(pre_bench.parent))
        results["prebuilt_devices_tail"] = devout[-600:]
    if built_bench is not None:
        rc, devout = run([str(built_bench), "--list-devices"], env=env_for(built_bench, build, extra_nccl=True),
                         timeout=120, label="built-list-devices", cwd=str(built_bench.parent))
        results["built_devices_tail"] = devout[-600:]

    if model_path is not None:
        if pre_bench is not None:
            for sm in ("layer", "tensor"):
                bench(pre_bench, env_for(pre_bench, pre_dir), model_path, sm, f"prebuilt-{sm}", results)
        if built_bench is not None:
            for sm in ("layer", "tensor"):
                bench(built_bench, env_for(built_bench, build, extra_nccl=True), model_path, sm, f"built-{sm}", results)

    results["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print("DONE forkbench", flush=True)


if __name__ == "__main__":
    main()
