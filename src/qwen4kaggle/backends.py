"""Pluggable compute backends and quota/cache-aware account selection."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .profiles import resolve_profile


@dataclass(frozen=True)
class AccountEntry:
    """Non-secret metadata for a Kaggle compute account slot."""

    alias: str
    username: str
    skip_auto: bool = False
    internet: bool = True
    cached_profiles: tuple[str, ...] = ()
    note: str = ""


class ComputeBackend(ABC):
    """Abstract interface for serving backends (Kaggle T4x2, Colab T4, local llama-server)."""

    name: str
    kind: str
    max_context: int
    default_profile: str
    vram_gib: int

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return non-secret backend capability metadata."""

    @abstractmethod
    def build_launch_spec(self, *, weights: str | None = None, context_size: int | None = None, **opts: Any) -> dict[str, Any]:
        """Produce a declarative launch specification without triggering remote calls."""


@dataclass(frozen=True)
class KaggleT4x2Backend(ComputeBackend):
    name: str = "kaggle-t4x2"
    kind: str = "kaggle"
    max_context: int = 204800
    default_profile: str = "unsloth-iq4xs"
    vram_gib: int = 32
    split_mode: str = "tensor"
    kv_type: str = "f16"
    mtp_depth: int = 2

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "gpus": "2x Tesla T4",
            "vram_gib": self.vram_gib,
            "max_context": self.max_context,
            "default_profile": self.default_profile,
            "split_mode": self.split_mode,
            "kv_type": self.kv_type,
            "mtp_depth": self.mtp_depth,
            "entrypoint": "kernel/serve_qwen4.py",
        }

    def build_launch_spec(self, *, weights: str | None = None, context_size: int | None = None, **opts: Any) -> dict[str, Any]:
        profile = resolve_profile(weights or self.default_profile)
        return {
            "backend": self.name,
            "accelerator": "NvidiaTeslaT4",
            "context_size": int(context_size or self.max_context),
            "split_mode": opts.get("split_mode", self.split_mode),
            "kv_type": opts.get("kv_type", self.kv_type),
            "mtp_depth": int(opts.get("mtp_depth", self.mtp_depth)),
            "ple_cpu": bool(opts.get("ple_cpu", True)),
            "profile": profile,
            "idle_stop_min": int(opts.get("idle_stop_min", 30)),
        }


@dataclass(frozen=True)
class ColabT4Backend(ComputeBackend):
    name: str = "colab-t4"
    kind: str = "colab"
    max_context: int = 32768
    default_profile: str = "sc117-abliterated-iq2xs"
    vram_gib: int = 16
    kv_type: str = "q8_0"

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "gpus": "1x Tesla T4",
            "vram_gib": self.vram_gib,
            "max_context": self.max_context,
            "default_profile": self.default_profile,
            "kv_type": self.kv_type,
            "spec_type": "ngram-mod",
            "entrypoint": "opt/colab/serve_colab.py",
        }

    def build_launch_spec(self, *, weights: str | None = None, context_size: int | None = None, **opts: Any) -> dict[str, Any]:
        profile = resolve_profile(weights or self.default_profile)
        return {
            "backend": self.name,
            "accelerator": "T4",
            "context_size": min(int(context_size or self.max_context), self.max_context),
            "split_mode": "none",
            "kv_type": opts.get("kv_type", self.kv_type),
            "spec_type": opts.get("spec_type", "ngram-mod"),
            "ple_cpu": True,
            "profile": profile,
        }


@dataclass(frozen=True)
class LocalLlamaBackend(ComputeBackend):
    name: str = "local-llama"
    kind: str = "local"
    max_context: int = 32768
    default_profile: str = "unsloth-iq4xs"
    vram_gib: int = 0
    base_url: str = "http://127.0.0.1:8080/v1"

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "gpus": "host-managed",
            "vram_gib": self.vram_gib,
            "max_context": self.max_context,
            "base_url": self.base_url,
            "entrypoint": "llama-server",
        }

    def build_launch_spec(self, *, weights: str | None = None, context_size: int | None = None, **opts: Any) -> dict[str, Any]:
        return {
            "backend": self.name,
            "base_url": opts.get("base_url", self.base_url),
            "context_size": int(context_size or self.max_context),
        }


BACKEND_REGISTRY: dict[str, ComputeBackend] = {
    "kaggle-t4x2": KaggleT4x2Backend(),
    "colab-t4": ColabT4Backend(),
    "local-llama": LocalLlamaBackend(),
}


def get_backend(name: str) -> ComputeBackend:
    if name not in BACKEND_REGISTRY:
        raise ValueError(f"Unknown backend {name!r}; available: {', '.join(sorted(BACKEND_REGISTRY))}")
    return BACKEND_REGISTRY[name]


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:
        return {}
    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_accounts_config(path: str | Path | None = None) -> list[AccountEntry]:
    """Load non-secret account metadata from accounts.toml or ~/.kaggle_accounts/accounts.json."""
    candidates: list[Path]
    if path is not None:
        candidates = [Path(path)]
    else:
        candidates = [
            Path.home() / ".config" / "qwen4" / "accounts.toml",
            Path.home() / ".kaggle_accounts" / "accounts.json",
        ]
    for cand in candidates:
        if not cand.is_file():
            continue
        if cand.suffix == ".toml":
            data = _load_toml(cand)
            raw = data.get("accounts") or {}
        else:
            raw = json.loads(cand.read_text(encoding="utf-8"))
        entries: list[AccountEntry] = []
        if isinstance(raw, dict):
            for alias, info in raw.items():
                if not isinstance(info, dict):
                    continue
                user = str(info.get("user") or info.get("username") or "")
                if not user:
                    continue
                entries.append(
                    AccountEntry(
                        alias=str(alias),
                        username=user,
                        skip_auto=bool(info.get("skip_auto", False)),
                        internet=bool(info.get("internet", True)),
                        cached_profiles=tuple(str(x) for x in (info.get("cached_profiles") or ())),
                        note=str(info.get("note") or ""),
                    )
                )
        return entries
    return []


@dataclass(frozen=True)
class SelectionResult:
    selected: AccountEntry | None
    skipped: dict[str, str] = field(default_factory=dict)


def select_account(
    accounts: list[AccountEntry],
    *,
    preferred_profile: str | None = None,
    busy_users: set[str] | None = None,
    exhausted_users: set[str] | None = None,
    skip_aliases: set[str] | None = None,
    require_internet: bool = True,
) -> SelectionResult:
    """Pick the best eligible account with user deduplication and cache-locality preference."""
    busy = set(busy_users or ())
    exhausted = set(exhausted_users or ())
    skip = set(skip_aliases or ())
    skipped: dict[str, str] = {}
    seen_users: set[str] = set()
    eligible: list[AccountEntry] = []

    for entry in accounts:
        if entry.alias in skip:
            skipped[entry.alias] = "explicitly skipped"
        elif entry.skip_auto:
            skipped[entry.alias] = "skip_auto enabled"
        elif require_internet and not entry.internet:
            skipped[entry.alias] = "internet disabled"
        elif entry.username in exhausted:
            skipped[entry.alias] = "quota exhausted"
        elif entry.username in busy:
            skipped[entry.alias] = "slot busy"
        elif entry.username in seen_users:
            skipped[entry.alias] = "duplicate Kaggle user"
        else:
            seen_users.add(entry.username)
            eligible.append(entry)

    if not eligible:
        return SelectionResult(selected=None, skipped=skipped)

    if preferred_profile:
        eligible.sort(key=lambda e: (0 if preferred_profile in e.cached_profiles else 1, e.alias))
    return SelectionResult(selected=eligible[0], skipped=skipped)
