"""Canonical Qwen4 GGUF weight profiles (single source of truth for the package)."""
from __future__ import annotations

from typing import Any

UNSLOTH_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
ENGRAM_IQ4_NL = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "unsloth-iq4xs": {
        "repo": UNSLOTH_REPO,
        "main": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "ple_repo": UNSLOTH_REPO,
        "ple": ENGRAM_IQ4_NL,
        "model_name": "qwen4-35b-a3b",
    },
    "unsloth-iq3s": {
        "repo": UNSLOTH_REPO,
        "main": "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        "ple_repo": UNSLOTH_REPO,
        "ple": ENGRAM_IQ4_NL,
        "model_name": "qwen4-35b-a3b",
    },
    "dymoo-iq3s": {
        "repo": "dymoo/Qwen4-35B-A3B-GGUF",
        "main": "Qwen4-35B-A3B-SG-IQ3_S.gguf",
        "ple_repo": UNSLOTH_REPO,
        "ple": ENGRAM_IQ4_NL,
        "model_name": "qwen4-35b-a3b",
    },
    "sc117-abliterated-iq4xs": {
        "repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "main": "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
        "ple_repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "ple": "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf",
        "model_name": "qwen4-35b-a3b-abliterated",
    },
    "sc117-abliterated-iq2xs": {
        "repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "main": "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf",
        "ple_repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "ple": "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf",
        "model_name": "qwen4-35b-a3b-abliterated",
    },
    "atomicchat-uncensored-iq3s": {
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "main": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
        "ple_repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "ple": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf",
        "model_name": "qwen4-35b-a3b-uncensored",
    },
    "atomicchat-uncensored-iq2xs": {
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "main": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf",
        "ple_repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "ple": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf",
        "model_name": "qwen4-35b-a3b-uncensored",
    },
    "golden-8gb": {
        "repo": "Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF",
        "main": "Golden-Qwen4-35B-A3B-8GB-Q4.gguf",
        "ple_repo": UNSLOTH_REPO,
        "ple": ENGRAM_IQ4_NL,
        "model_name": "golden-qwen4-8gb",
    },
}

PROFILE_ALIASES: dict[str, str] = {
    "unsloth": "unsloth-iq4xs",
    "dymoo": "dymoo-iq3s",
    "sc117": "sc117-abliterated-iq4xs",
    "atomicchat": "atomicchat-uncensored-iq3s",
    "uncensored": "sc117-abliterated-iq4xs",
}


def resolve_profile(
    weights: str = "unsloth-iq4xs",
    *,
    custom_repo: str | None = None,
    custom_main: str | None = None,
    custom_ple: str | None = None,
    custom_ple_repo: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Resolve a profile label (or custom HF repo/files) to explicit artifact fields."""
    if custom_repo or custom_main:
        if not (custom_repo and custom_main):
            raise ValueError("Custom weights require both custom_repo and custom_main")
        if not custom_ple:
            raise ValueError("Custom weights require custom_ple (the PLE/engram sidecar file)")
        return {
            "label": "custom",
            "repo": custom_repo,
            "main": custom_main,
            "ple_repo": custom_ple_repo or custom_repo,
            "ple": custom_ple,
            "model_name": model_name or "qwen4-35b-a3b",
        }
    key = PROFILE_ALIASES.get(weights, weights)
    if key not in MODEL_PROFILES:
        choices = ", ".join(sorted(MODEL_PROFILES))
        raise ValueError(f"Unknown weights profile {weights!r}; choices: {choices}")
    resolved: dict[str, Any] = {"label": key, **MODEL_PROFILES[key]}
    if model_name:
        resolved["model_name"] = model_name
    return resolved
