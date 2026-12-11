from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

# Single source of truth for defaults (v2). configs/default.yaml mirrors this
# and is loaded when PyYAML is available; without yaml the defaults below are
# used so the notebook still runs on a minimal image.
DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"name": "qwen4-kaggle-optimization", "seed": 42, "root": "/tmp/qwen4-kaggle"},
    "model": {
        "repo_id": "dymoo/Qwen4-35B-A3B-GGUF",
        "quant": "IQ3_S",
        "ple_repo_candidates": ["unsloth/Qwen4-35B-A3B-GGUF", "dymoo/Qwen4-35B-A3B-GGUF"],
        "ple_quant": "IQ4_NL",
        "context_size": 1024,
        "max_new_tokens": 128,
    },
    "runtime": {
        "llama_tag": "b13146",
        "cuda_version": "12.8",
        "cuda_arch": "75",
        "build_jobs": 2,
        "gpu_layers": "all",
        "split_mode": "layer",
        "tensor_split": "1,1",
        "parallel": 1,
        "batch_size": 512,
        "ubatch_size": 128,
        "flash_attention": True,
        "kv_type": "f16",
        "load_mode": "none",
        "mtp_depth": 2,
        "ple_override": "per_layer_token_embd=CPU,token_embd.*=CPU,ngram.*=CPU",
    },
    "benchmark": {
        "warmup_runs": 2,
        "repeats": 3,
        "sweep": [
            {"name": "layer_fa_b512_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
            {"name": "tensor_fa_b512_ctx1024", "split_mode": "tensor", "flash_attention": True, "context_size": 1024, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
            {"name": "layer_fa_b512_mtp2_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 2, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
            {"name": "layer_fa_b512_mtp1_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 1, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
            {"name": "layer_fa_b1024_mtp2_ctx1024", "split_mode": "layer", "flash_attention": True, "context_size": 1024, "mtp_depth": 2, "batch_size": 1024, "ubatch_size": 256, "kv_type": "f16", "load_mode": "none"},
            {"name": "layer_nofa_b512_ctx1024", "split_mode": "layer", "flash_attention": False, "context_size": 1024, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
            {"name": "layer_fa_b512_ctx2048", "split_mode": "layer", "flash_attention": True, "context_size": 2048, "mtp_depth": 0, "batch_size": 512, "ubatch_size": 128, "kv_type": "f16", "load_mode": "none"},
        ],
    },
    # Public-API serving (kernel/serve_qwen4.py + launch.py, modelled on
    # kaggle-tpu-lab). Context 204800 is the configuration measured on
    # Kaggle T4x2 by mainaamos/qwen4-35b-200k-kaggle-t4x2 (UD-IQ4_XS).
    "serve": {
        "context_size": 204800,
        "keepalive_min": 480,
        "weights_label": "unsloth-iq4xs",
        "weights_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "weights_main": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "weights_ple_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "weights_ple": "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        "split_mode": "tensor",
        "mtp_file": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "port": 8080,
        "mtp_depth": 2,
        "batch_size": 512,
        "ubatch_size": 128,
        "kv_type": "f16",
    },
}

SWEEP_ENTRY_DEFAULTS: dict[str, Any] = {
    "split_mode": "layer",
    "flash_attention": True,
    "context_size": 1024,
    "mtp_depth": 0,
    "batch_size": 512,
    "ubatch_size": 128,
    "kv_type": "f16",
    "load_mode": "none",
}

VALID_SPLIT_MODES = ("layer", "tensor", "row", "none")


def normalize_sweep_entry(entry: dict[str, Any]) -> dict[str, Any]:
    normalized = {**SWEEP_ENTRY_DEFAULTS, **{k: v for k, v in entry.items() if v is not None}}
    if "mtp_depth" not in entry and entry.get("use_mtp"):
        normalized["mtp_depth"] = 2  # legacy flag; depth 2 measured best on NVIDIA, depth 3 has open CUDA crash reports
    if normalized["split_mode"] not in VALID_SPLIT_MODES:
        raise ValueError(f"sweep entry {entry.get('name')!r}: split_mode must be one of {VALID_SPLIT_MODES}, "
                         f"got {normalized['split_mode']!r} (prefer 'layer'/'tensor'; 'row' is deprecated upstream)")
    depth = normalized["mtp_depth"]
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 16:
        raise ValueError(f"sweep entry {entry.get('name')!r}: mtp_depth must be an int in [0, 16], got {depth!r}")
    if int(normalized["batch_size"]) <= 0 or int(normalized["ubatch_size"]) <= 0:
        raise ValueError(f"sweep entry {entry.get('name')!r}: batch_size/ubatch_size must be positive")
    return normalized


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load configs/default.yaml over DEFAULT_CONFIG (normalizing the sweep).

    Falls back to built-in defaults when the file or PyYAML is unavailable,
    so a minimal Kaggle image still runs with v2 settings.
    """
    cfg_path = Path(path) if path else default_config_path()
    overrides: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            import yaml  # optional dependency, present on Kaggle images
            overrides = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except ImportError:
            print(f"PyYAML unavailable; using built-in defaults instead of {cfg_path}")
    cfg = _deep_merge(DEFAULT_CONFIG, overrides)
    sweep = cfg.get("benchmark", {}).get("sweep") or []
    cfg["benchmark"]["sweep"] = [normalize_sweep_entry(dict(e)) for e in sweep]
    return cfg


def get_sweep(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = config or load_config()
    return [normalize_sweep_entry(dict(e)) for e in cfg["benchmark"]["sweep"]]
