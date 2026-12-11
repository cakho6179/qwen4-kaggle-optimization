from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def run_command(command: list[str], *, timeout: int = 120, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a command with captured text output and useful error context."""
    try:
        result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Executable not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(command)}") from exc
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(command)}\n"
            f"STDOUT:\n{result.stdout[-6000:]}\nSTDERR:\n{result.stderr[-6000:]}"
        )
    return result


def collect_environment(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "root": str(root),
        "disk": {},
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        report["ram"] = {"total_gib": round(vm.total / 1024**3, 2), "available_gib": round(vm.available / 1024**3, 2)}
    except Exception as exc:  # optional on minimal images
        report["ram_error"] = str(exc)

    for label, path in {"root": root, "tmp": Path("/tmp"), "kaggle_tmp": Path("/kaggle/tmp"),
                        "working": Path("/kaggle/working"), "temp": Path("/kaggle/temp")}.items():
        try:
            usage = shutil.disk_usage(path if path.exists() else path.parent)
            report["disk"][label] = {
                "path": str(path),
                "total_gib": round(usage.total / 1024**3, 2),
                "free_gib": round(usage.free / 1024**3, 2),
            }
        except OSError as exc:
            report["disk"][label] = {"error": str(exc)}

    for command, args in {
        "nvidia-smi": ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
        "nvcc": ["nvcc", "--version"],
        "cmake": ["cmake", "--version"],
        "git": ["git", "--version"],
    }.items():
        if shutil.which(command):
            result = run_command(args, timeout=30, check=False)
            report[command] = (result.stdout or result.stderr).strip()
        else:
            report[command] = None

    try:
        import torch
        report["torch"] = {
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
        report["torch_error"] = str(exc)
    return report


SCRATCH_DIRNAME = "qwen4-kaggle"


def default_scratch_candidates() -> list[Path]:
    """Scratch locations in preference order.

    Prior Kaggle T4x2 reports (mainaamos/qwen4-35b-200k-kaggle-t4x2, jaykayelo)
    show /kaggle/temp may not exist on the current image while /tmp and
    /kaggle/tmp are large; /kaggle/working is autosaved but only ~20GB, too
    small for the ~30GB GGUF pair. Probe all of them instead of assuming.
    """
    return [
        Path("/tmp") / SCRATCH_DIRNAME,
        Path("/kaggle/tmp") / SCRATCH_DIRNAME,
        Path("/kaggle/temp") / SCRATCH_DIRNAME,
        Path("/kaggle/working") / SCRATCH_DIRNAME,
    ]


def probe_scratch_paths(candidates: list[Path] | None = None) -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []
    for path in candidates or default_scratch_candidates():
        probe_path = path if path.exists() else path.parent
        try:
            usage = shutil.disk_usage(probe_path)
            probes.append({"path": str(path), "exists": path.exists(),
                           "free_gib": round(usage.free / 1024**3, 2),
                           "total_gib": round(usage.total / 1024**3, 2)})
        except OSError:
            probes.append({"path": str(path), "exists": path.exists(), "free_gib": None, "total_gib": None})
    return probes


def select_scratch_candidate(probes: list[dict[str, Any]], *, min_free_gib: float = 32.0) -> Path:
    for probe in probes:
        free = probe.get("free_gib")
        if free is not None and free >= min_free_gib:
            return Path(str(probe["path"]))
    usable = [p for p in probes if p.get("free_gib") is not None]
    if usable:
        return Path(str(max(usable, key=lambda p: float(p["free_gib"]))["path"]))
    return Path(str(probes[0]["path"]))


def choose_scratch_root(candidates: list[Path] | None = None, *, min_free_gib: float = 32.0) -> Path:
    return select_scratch_candidate(probe_scratch_paths(candidates), min_free_gib=min_free_gib)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
