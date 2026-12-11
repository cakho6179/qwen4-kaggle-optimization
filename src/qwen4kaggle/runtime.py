from __future__ import annotations

import os
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

from .system import run_command


LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp.git"
DEFAULT_MODEL_REPO = "dymoo/Qwen4-35B-A3B-GGUF"
DEFAULT_PLE_REPOS = ["unsloth/Qwen4-35B-A3B-GGUF", "dymoo/Qwen4-35B-A3B-GGUF"]

# Pinned prebuilt track (v2). CUDA 13.x llama.cpp builds abort on Kaggle T4
# (driver 580: "PTX was compiled with an unsupported toolchain"); the CUDA 12.8
# prebuilt releases are the configuration measured working on Kaggle T4x2
# (mainaamos: b12977, 50.6 tok/s decode @204800 ctx; jaykayelo: b13004).
DEFAULT_LLAMA_TAG = "b13146"
DEFAULT_CUDA_VERSION = "12.8"
LLAMA_RELEASE_DOWNLOAD = "https://github.com/ggml-org/llama.cpp/releases/download"

# Expanded vs v1: also keep token_embd / ngram tables on CPU (measured winner
# on Kaggle T4x2), not just per_layer_token_embd.
DEFAULT_PLE_OVERRIDE = "per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU"

SPLIT_MODES = ("layer", "tensor", "row", "none")


def verify_capabilities(help_text: str) -> list[str]:
    """Return required llama-server options missing from --help output (pure)."""
    missing = [flag for flag in ("--split-mode", "--tensor-split") if flag not in help_text]
    if "--ple" not in help_text and "--shard" not in help_text:
        missing.append("--ple/--shard (external PLE)")
    if "-ot" not in help_text and "--override-tensor" not in help_text:
        missing.append("-ot/--override-tensor (PLE CPU placement)")
    return missing


def prebuilt_assets(tag: str = DEFAULT_LLAMA_TAG, *, cuda_version: str = DEFAULT_CUDA_VERSION,
                    arch: str = "x64", os_name: str = "ubuntu") -> dict[str, str]:
    """Release asset names/URLs for the pinned prebuilt track (pure)."""
    main_name = f"llama-{tag}-bin-{os_name}-cuda-{cuda_version}-{arch}.tar.gz"
    cudart_name = f"cudart-llama-{tag}-bin-{os_name}-cuda-{cuda_version}-{arch}.tar.gz"
    base = f"{LLAMA_RELEASE_DOWNLOAD}/{tag}"
    return {"main_name": main_name, "main_url": f"{base}/{main_name}",
            "cudart_name": cudart_name, "cudart_url": f"{base}/{cudart_name}"}


def find_llama_server(search_root: str | Path) -> Path | None:
    root = Path(search_root)
    if not root.exists():
        return None
    direct = root / "llama-server"
    if direct.is_file():
        return direct
    matches = sorted(p for p in root.rglob("llama-server") if p.is_file())
    exe = sorted(p for p in root.rglob("llama-server.exe") if p.is_file())
    return (matches or exe or [None])[0]


def _extract_tarball(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    # Prefer system tar: preserves symlinks/permissions exactly as release
    # tarballs intend (measured-working path in prior Kaggle T4x2 notebooks).
    r = run_command(["tar", "-xzf", str(archive), "-C", str(dest)], timeout=600, check=False)
    if r.returncode != 0:
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:  # Python <3.12 has no filter= in extractall
                tf.extractall(dest)


def _place_cudart_beside_binary(binary: Path, search_root: Path) -> list[Path]:
    """Place libcudart.so.12 everywhere libggml-cuda.so can find it.

    The cudart tarball unpacks into a sibling tree; libggml-cuda.so lives in
    .../lib/ (not bin/), so copying only beside the binary is not enough —
    missing libcudart makes ggml silently fall back to the CPU backend
    (~3-5 tok/s instead of ~50). Returns the dirs now holding the library.
    """
    lib_dirs = {binary.parent} | {p.parent for p in search_root.rglob("libggml*.so*")}
    # Copy the whole .so.12 family (libcudart + libcublas + libcublasLt), not
    # just libcudart: missing libcublas.so.12 leaves libggml-cuda.so unloadable
    # and ggml silently falls back to CPU. Verified via ldd on Kaggle T4x2.
    libs = sorted({p for pat in ("lib*.so.12*", "libcudart.so*", "libcublas*.so*")
                   for p in search_root.rglob(pat) if p.is_file()}, key=lambda p: p.name)
    for d in lib_dirs:
        for lib in libs:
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
    return sorted(lib_dirs)


def download_prebuilt_llama(root: str | Path, *, tag: str = DEFAULT_LLAMA_TAG,
                            cuda_version: str = DEFAULT_CUDA_VERSION) -> dict[str, str]:
    """Download pinned CUDA prebuilt llama.cpp (main + cudart tarballs).

    Preferred M1 path on Kaggle T4x2: avoids a long source compile and the
    CUDA 13 toolchain PTX failure on T4 / driver 580.
    """
    root = Path(root)
    dest = root / "llama-prebuilt" / tag
    dest.mkdir(parents=True, exist_ok=True)
    assets = prebuilt_assets(tag, cuda_version=cuda_version)
    for name, url in ((assets["main_name"], assets["main_url"]), (assets["cudart_name"], assets["cudart_url"])):
        archive = dest / name
        if not archive.exists():
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, archive)
        _extract_tarball(archive, dest)
    binary = find_llama_server(dest) or find_llama_server(root / "llama-prebuilt")
    if binary is None:
        raise FileNotFoundError(f"llama-server not found after extracting prebuilt {tag} under {dest}")
    lib_dirs = _place_cudart_beside_binary(binary, root / "llama-prebuilt")
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join([str(d) for d in lib_dirs] + ([existing] if existing else []))
    devices = run_command([str(binary), "--list-devices"], timeout=60, check=False)
    devices_text = devices.stdout + devices.stderr
    if not re.search(r"CUDA\d+:", devices_text):
        raise RuntimeError("llama-server sees 0 CUDA devices and would silently fall back to CPU "
                           f"(~3-5 tok/s). --list-devices: {devices_text.strip()[:300]!r}. "
                           "Cause is almost always libcudart.so.12 not findable by libggml-cuda.so "
                           "(check it sits in the lib/ dir next to libggml-cuda.so, and LD_LIBRARY_PATH).")
    help_result = run_command([str(binary), "--help"], timeout=60, check=False)
    help_text = (help_result.stdout or "") + "\n" + (help_result.stderr or "")
    missing = verify_capabilities(help_text)
    if missing:
        raise RuntimeError(f"llama-server {tag} lacks required options: {missing}")
    return {"repo": str(dest), "binary": str(binary), "git_sha": tag, "tag": tag,
            "source": f"prebuilt-cuda{cuda_version}",
            "devices": devices.stdout + devices.stderr, "help": help_text}


def build_llama_cpp(root: str | Path, *, jobs: int = 2, cuda_arch: str = "75", repo_url: str = LLAMA_CPP_URL) -> dict[str, str]:
    """Fallback source build. Prefer download_prebuilt_llama on Kaggle T4:
    a CUDA 13.x toolchain fails on T4 (PTX unsupported, driver 580)."""
    root = Path(root)
    repo = root / "llama.cpp"
    if not repo.exists():
        run_command(["git", "clone", "--depth", "1", repo_url, str(repo)], timeout=600)
    else:
        print(f"Reusing existing checkout: {repo}")

    build = repo / "build"
    configure = [
        "cmake", "-S", str(repo), "-B", str(build),
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
        "-DGGML_NATIVE=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    run_command(configure, timeout=900)
    run_command(["cmake", "--build", str(build), "--config", "Release", f"-j{jobs}", "--target", "llama-server"], timeout=7200)

    binary = find_llama_server(build)
    if binary is None:
        raise FileNotFoundError("llama-server binary not found after successful CMake build")

    sha = run_command(["git", "-C", str(repo), "rev-parse", "HEAD"], timeout=30).stdout.strip()
    help_text = run_command([str(binary), "--help"], timeout=60, check=False)
    help_text = (help_text.stdout or "") + "\n" + (help_text.stderr or "")
    missing = verify_capabilities(help_text)
    if missing:
        raise RuntimeError(f"llama-server build lacks required options: {missing}")
    devices = run_command([str(binary), "--list-devices"], timeout=60, check=False)
    return {"repo": str(repo), "binary": str(binary), "git_sha": sha, "devices": devices.stdout + devices.stderr, "help": help_text}


def _discover_file(repo_id: str, matcher) -> str | None:
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    except Exception as exc:
        print(f"Could not list {repo_id}: {exc}")
        return None
    matches = [name for name in files if matcher(name)]
    if not matches:
        return None
    # Prefer the expected artifact filename, then shortest path.
    return sorted(matches, key=lambda x: ("part" in x.lower(), len(x)))[0]


def download_model_assets(root: str | Path, *, quant: str = "IQ3_S", main_path: str | None = None, ple_path: str | None = None, ple_repo: str | None = None) -> dict[str, Any]:
    """Download a backbone GGUF and separate IQ4_NL PLE shard after a disk preflight."""
    from huggingface_hub import hf_hub_download

    root = Path(root)
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    if main_path:
        main_file = Path(main_path)
        if not main_file.is_file():
            raise FileNotFoundError(f"QWEN4_MAIN_GGUF does not exist: {main_file}")
        main_repo, main_name = "local", str(main_file)
    else:
        main_repo = DEFAULT_MODEL_REPO
        q = quant.upper()
        main_name = _discover_file(main_repo, lambda f: f.lower().endswith(f"sg-{q.lower()}.gguf"))
        if not main_name:
            available = _discover_file(main_repo, lambda f: "qwen4-35b-a3b" in f.lower() and f.lower().endswith(".gguf"))
            raise FileNotFoundError(f"Could not find SG-{q} GGUF in {main_repo}. Example available match: {available}")
        main_file = None

    if ple_path:
        ple_file = Path(ple_path)
        if not ple_file.is_file():
            raise FileNotFoundError(f"QWEN4_PLE_GGUF does not exist: {ple_file}")
        selected_ple_repo, ple_name = "local", str(ple_file)
    else:
        candidates = [ple_repo] if ple_repo else DEFAULT_PLE_REPOS
        selected_ple_repo, ple_name = None, None
        for candidate in candidates:
            found = _discover_file(candidate, lambda f: ("engram" in f.lower() or "ple" in f.lower()) and "iq4_nl" in f.lower() and f.lower().endswith((".gguf_file", ".gguf")))
            if found:
                selected_ple_repo, ple_name = candidate, found
                break
        if not ple_name:
            raise FileNotFoundError(
                "Could not discover the IQ4_NL PLE sidecar in candidate repositories. "
                "Set QWEN4_PLE_REPO or supply QWEN4_PLE_GGUF."
            )
        ple_file = None

    # Default asset pair is ~29.8 GB; retain 2 GB headroom for temporary/metadata files.
    try:
        free_gib = shutil.disk_usage(model_dir).free / 1024**3
    except OSError:
        free_gib = 0.0
    required_gib = (18.3 if main_file is None and quant.upper() == "IQ3_S" else 20.6 if main_file is None else 0.0) + (11.6 if ple_file is None else 0.0) + 2.0
    if free_gib < required_gib:
        raise OSError(
            f"Only {free_gib:.1f} GiB free under {model_dir}; approximately {required_gib:.1f} GiB is required for missing asset(s) plus headroom. "
            "Attach the GGUF files as a Kaggle Dataset and set QWEN4_MAIN_GGUF / QWEN4_PLE_GGUF, "
            "or select a scratch filesystem with adequate free space."
        )

    if main_file is None:
        print(f"Downloading backbone: {main_repo}/{main_name}")
        main_file = Path(hf_hub_download(repo_id=main_repo, filename=main_name, cache_dir=str(root / "hf-cache")))
    if ple_file is None:
        print(f"Downloading PLE: {selected_ple_repo}/{ple_name}")
        ple_file = Path(hf_hub_download(repo_id=selected_ple_repo, filename=ple_name, cache_dir=str(root / "hf-cache")))

    for label, path in {"backbone": main_file, "ple": ple_file}.items():
        if not path.is_file() or path.stat().st_size < 1024**3:
            raise RuntimeError(f"{label} file missing or unexpectedly small: {path}")

    return {
        "main_file": str(main_file), "ple_file": str(ple_file),
        "main_repo": main_repo, "main_filename": main_name,
        "ple_repo": selected_ple_repo, "ple_filename": ple_name,
        "main_size_gib": round(main_file.stat().st_size / 1024**3, 3),
        "ple_size_gib": round(ple_file.stat().st_size / 1024**3, 3),
    }


def resolve_mtp_depth(mtp_depth: int | None = None, *, use_mtp: bool = False) -> int:
    """Resolve MTP draft depth. Legacy use_mtp=True maps to depth 2 (measured
    best on NVIDIA in sudoingX/qwen4-35b-mtp; depth >=2 + FA has an open CUDA
    crash report, ggml-org/llama.cpp#33673, so depth is swept, not assumed)."""
    depth = (2 if use_mtp else 0) if mtp_depth is None else int(mtp_depth)
    if isinstance(mtp_depth, bool) or not 0 <= depth <= 16:
        raise ValueError(f"mtp_depth must be an int in [0, 16], got {mtp_depth!r} (16 = DFlash block draft)")
    return depth


def make_server_command(binary: str | Path, main_file: str | Path, ple_file: str | Path, *, port: int = 8080,
                        context_size: int = 1024, split_mode: str = "layer", flash_attention: bool = True,
                        batch_size: int = 512, ubatch_size: int = 128, parallel: int = 1,
                        use_mtp: bool = False, mtp_depth: int | None = None,
                        kv_type: str | None = None, load_mode: str | None = "none",
                        ple_override: str = DEFAULT_PLE_OVERRIDE, backend_sampling: bool = False,
                        api_key: str | None = None, mtp_file: str | Path | None = None,
                        help_text: str | None = None) -> list[str]:
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"split_mode must be one of {SPLIT_MODES}, got {split_mode!r} "
                         "(note: 'row' is deprecated upstream; prefer 'layer' or 'tensor')")
    if batch_size <= 0 or ubatch_size <= 0:
        raise ValueError(f"batch_size/ubatch_size must be positive, got {batch_size}/{ubatch_size}")
    depth = resolve_mtp_depth(mtp_depth, use_mtp=use_mtp)

    if help_text is None:
        help_result = run_command([str(binary), "--help"], timeout=30, check=False)
        help_text = help_result.stdout + help_result.stderr
    if "--ple" in help_text:
        ple_flag = "--ple"
    elif "--shard" in help_text:
        ple_flag = "--shard"
    else:
        raise RuntimeError("This llama-server build exposes neither --ple nor --shard; cannot load the PLE sidecar")
    if "-ot" not in help_text and "--override-tensor" not in help_text:
        raise RuntimeError("This llama-server build does not expose tensor override; cannot guarantee PLE CPU placement")

    cmd = [str(binary), "-m", str(main_file), ple_flag, str(ple_file), "-ot", ple_override,
           "-ngl", "all", "-sm", split_mode, "-c", str(context_size), "-np", str(parallel),
           "-b", str(batch_size), "-ub", str(ubatch_size),
           "--host", "127.0.0.1", "--port", str(port), "--jinja"]
    if split_mode != "none":
        cmd += ["-ts", "1,1"]
    if "--flash-attn" in help_text:
        cmd += ["--flash-attn", "on" if flash_attention else "off"]
    if kv_type and "--cache-type-k" in help_text:
        cmd += ["--cache-type-k", kv_type, "--cache-type-v", kv_type]
    if load_mode and "--load-mode" in help_text:
        cmd += ["--load-mode", load_mode]
    if backend_sampling:
        if "--backend-sampling" in help_text:
            cmd += ["--backend-sampling"]
        elif re.search(r"(?<![\w-])-bs(?![\w-])", help_text):
            cmd += ["-bs"]
    if depth > 0:
        if "--spec-type" not in help_text or "--spec-draft-n-max" not in help_text:
            raise RuntimeError("MTP was requested but this llama-server build does not expose --spec-type / --spec-draft-n-max")
        if mtp_file:
            cmd += ["-md", str(mtp_file)]
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(depth)]
    if api_key:
        # Public serving (tunnel) must never silently fall back to no-auth.
        if "--api-key" not in help_text:
            raise RuntimeError("An API key was requested for public serving but this llama-server build "
                               "does not expose --api-key; refusing to serve unauthenticated")
        cmd += ["--api-key", api_key]
    return cmd
