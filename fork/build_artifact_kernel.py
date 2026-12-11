#!/usr/bin/env python3
"""Kaggle CPU kernel (fork milestone 1b): build pinned llama.cpp for sm75
with NCCL linked, tar the binaries + libnccl into the working dir as
llama-sm75.tar.gz (+ manifest.json). The tarball stays on Kaggle as this
kernel's output; serve kernels mount it via kernel_sources and run the
built llama-server instead of downloading the prebuilt release.

Run via your Kaggle kernel wrapper/pusher (CPU is enough: compile-bound):
  python $S wrap fork/build_artifact_kernel.py acc8 qwen4-build-sm75 -- --out {working}
  python $S push kaggle/kernels_generic/qwen4-build-sm75-acc8 --acc acc8
ASCII only. Reuses the toolkit acquisition ladder from bench_kernel.py.
"""
import argparse
import glob as _glob
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

WORK = Path("/tmp/forkbuild")


def run(cmd, env=None, timeout=3600, label=""):
    print(f"+ {' '.join(map(str, cmd))}", flush=True)
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except FileNotFoundError as e:
        print(f"NOT FOUND {cmd[0]}: {e}", flush=True)
        return 127, f"FileNotFoundError: {e}"
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + \
              ((e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
        print(f"TIMEOUT label={label} secs={time.time()-t:.0f}", flush=True)
        print(out[-2000:], flush=True)
        return 124, out
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-2000:], flush=True)
    print(f"rc={r.returncode} secs={time.time()-t:.0f} label={label}", flush=True)
    return r.returncode, out


def find_nvcc():
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    purelib = sysconfig.get_paths()["purelib"]
    for pat in ("/usr/local/cuda*/bin/nvcc", "/opt/cuda/bin/nvcc", "/opt/conda/bin/nvcc",
                f"{purelib}/nvidia/cuda_nvcc/bin/nvcc", f"{purelib}/nvidia/cuda_nvcc_cu12/bin/nvcc"):
        hits = sorted(_glob.glob(pat))
        if hits:
            return Path(hits[0])
    return None


def assemble_pip_toolkit(pipdir):
    home = WORK / "cuda-home"
    (home / "bin").mkdir(parents=True, exist_ok=True)
    (home / "include").mkdir(parents=True, exist_ok=True)
    (home / "lib64").mkdir(parents=True, exist_ok=True)
    nvcc_pkg = pipdir / "nvidia" / "cuda_nvcc"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="b13146")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = {"tag": args.tag, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

    nvcc_bin = find_nvcc()
    cuda_home = None
    purelib = Path(sysconfig.get_paths()["purelib"])
    if nvcc_bin is not None and ("dist-packages" in str(nvcc_bin) or "site-packages" in str(nvcc_bin)):
        print("nvcc in site-packages; assembling CUDA_HOME from installed wheels...", flush=True)
        nvcc_bin = assemble_pip_toolkit(purelib) or nvcc_bin
        cuda_home = str(WORK / "cuda-home")
    elif nvcc_bin is None:
        print("nvcc not found; assembling CUDA 12.8 toolkit from pip wheels (with retry)...", flush=True)
        for attempt in range(3):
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
            run(["apt-get", "install", "-y", "-qq", "nvidia-cuda-toolkit", "nvidia-cuda-dev"], timeout=5400, label="apt-toolkit")
            nvcc_bin = find_nvcc()
            if nvcc_bin is not None:
                cuda_home = str(nvcc_bin.parent.parent)
    manifest["nvcc_path"] = str(nvcc_bin) if nvcc_bin else None
    if nvcc_bin is None:
        manifest["error"] = "nvcc missing everywhere"
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("FATAL nvcc missing", flush=True)
        return
    env_extra = {"PATH": str(nvcc_bin.parent) + os.pathsep + os.environ.get("PATH", "")}
    if cuda_home:
        env_extra["CUDA_PATH"] = cuda_home
    build_env = {**os.environ, **env_extra}
    rc, nvcc_text = run([str(nvcc_bin), "--version"], timeout=60, label="nvcc")
    manifest["nvcc"] = nvcc_text[:300]

    # NCCL wheel (runtime lib for the built binary + headers for the link).
    pipdir = WORK / "pylibs"
    run([sys.executable, "-m", "pip", "install", "-q", "--retries", "8", "--timeout", "120",
         "--target", str(pipdir), "nvidia-nccl-cu12"], timeout=1800, label="pip-nccl")
    nccl_root = pipdir / "nvidia" / "nccl"
    nccl_libs = [p for p in sorted((nccl_root / "lib").rglob("libnccl.so*")) if p.is_file()] \
        if (nccl_root / "lib").exists() else []
    manifest["nccl_root"] = str(nccl_root)
    manifest["nccl_libs"] = [p.name for p in nccl_libs]

    src = WORK / "llama.cpp"
    if not (src / ".git").exists():
        run(["git", "clone", "--depth", "1", "--branch", args.tag,
             "https://github.com/ggml-org/llama.cpp.git", str(src)], timeout=1800, label="clone")

    def configure(build_dir, extra):
        cmd = ["cmake", "-S", str(src), "-B", str(build_dir),
               "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF",
               "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF", "-DGGML_CUDA_NCCL=ON"]
        if nccl_root.exists():
            cmd.append(f"-DNCCL_ROOT={nccl_root}")
        cmd += extra
        return run(cmd, env=build_env, timeout=1800, label="cmake-configure")

    build = src / "build-sm75"
    rc_conf, conf_out = configure(build, [])
    if rc_conf != 0 and "cuda_driver" in conf_out:
        print("configure failed on CUDA::cuda_driver; retrying with GGML_CUDA_NO_VMM=ON", flush=True)
        build = src / "build-sm75-novmm"
        rc_conf, _ = configure(build, ["-DGGML_CUDA_NO_VMM=ON"])
    manifest["build_dir"] = str(build)
    if rc_conf != 0:
        manifest["error"] = "cmake configure failed"
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("FATAL configure failed", flush=True)
        return
    rc_build, build_out = run(["cmake", "--build", str(build), "-j", "4", "--target", "llama-server", "llama-bench"],
                              env=build_env, timeout=7200, label="cmake-build")
    if rc_build != 0:
        manifest["error"] = "cmake build failed"
        manifest["build_tail"] = build_out[-1500:]
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("FATAL build failed", flush=True)
        return

    bin_dir = build / "bin"
    server_bin = next((p for p in sorted(bin_dir.rglob("llama-server")) if p.is_file()), None)
    if server_bin is None:
        manifest["error"] = "llama-server not found in build output"
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("FATAL no llama-server", flush=True)
        return
    staging = WORK / "artifact"
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bin_dir, staging / "bin", dirs_exist_ok=True)
    for lib in nccl_libs:
        shutil.copy2(lib, staging / "bin" / lib.name)
    # The built binaries link the BUILD machine's CUDA runtime (libcudart /
    # libcublas .so.12), which does not exist on a clean serve VM. Ship the
    # toolkit libraries inside the tarball, with .so.12 soname aliases.
    import re as _re
    toolkit_lib_dirs = [Path(cuda_home) / "lib64" if cuda_home else None,
                        Path("/usr/local/cuda/lib64"),
                        Path("/usr/local/cuda/targets/x86_64-linux/lib"),
                        Path("/usr/lib/x86_64-linux-gnu")]
    copied_toolkit_libs = []
    for ld in toolkit_lib_dirs:
        if ld is None or not ld.exists():
            continue
        for pat in ("libcudart.so*", "libcublas.so*", "libcublasLt.so*"):
            for lib in sorted(ld.rglob(pat)):
                if lib.is_file() and (staging / "bin" / lib.name) not in copied_toolkit_libs:
                    shutil.copy2(lib, staging / "bin" / lib.name)
                    copied_toolkit_libs.append(lib.name)
                    soname12 = _re.sub(r"\.so\.\d+.*$", ".so.12", lib.name)
                    if soname12 != lib.name:
                        alias = staging / "bin" / soname12
                        if not alias.exists():
                            shutil.copy2(lib, alias)
        if copied_toolkit_libs:
            break
    manifest["toolkit_libs_copied"] = copied_toolkit_libs
    print(f"toolkit libs copied: {copied_toolkit_libs}", flush=True)
    if not copied_toolkit_libs:
        manifest["error"] = "no CUDA toolkit libraries found to ship (libcudart/libcublas)"
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("FATAL no toolkit libs to ship", flush=True)
        return
    tarball = out_dir / "llama-sm75.tar.gz"
    run(["tar", "-czf", str(tarball), "-C", str(staging), "bin"], timeout=1200, label="tar-artifact")
    manifest["tarball"] = tarball.name
    manifest["tarball_bytes"] = tarball.stat().st_size
    manifest["server_relpath"] = "bin/llama-server"
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"DONE artifact={tarball} bytes={tarball.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
