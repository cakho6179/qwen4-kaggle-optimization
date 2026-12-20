"""Unified console entrypoint (`qwen4-kaggle`) for serving, gateway, backends, evals, and version."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from . import __version__
from .backends import BACKEND_REGISTRY, load_accounts_config
from .gateway import UpstreamTarget, create_gateway_server, parse_upstream_spec

_DELEGATED_SCRIPTS: dict[str, str] = {
    "serve": "launch.py",
    "status": "launch.py",
    "doctor": "launch.py",
    "stop": "launch.py",
    "setup-opencode": "launch.py",
    "check": "scripts/check_endpoint.py",
    "bench": "scripts/measure_endpoint.py",
    "niah": "scripts/eval_niah.py",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _delegate_script(rel_path: str, argv: list[str]) -> int:
    script_path = _repo_root() / rel_path
    if not script_path.is_file():
        print(f"{rel_path} not found at {script_path}; run from a repository checkout.", file=sys.stderr)
        return 2
    spec = importlib.util.spec_from_file_location(f"qwen4_delegate_{script_path.stem}", script_path)
    if spec is None or spec.loader is None:
        return 2
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old_argv = sys.argv
    sys.argv = [str(script_path), *argv]
    try:
        mod.main()
        return 0
    finally:
        sys.argv = old_argv


def discover_upstreams_from_state(state_path: str | Path, *, default_key: str = "") -> list[UpstreamTarget]:
    """Discover unique live upstreams from ~/.qwen4-kaggle.json and sibling per-account state files."""
    primary = Path(state_path).expanduser()
    candidates: list[Path] = []
    if primary.is_file():
        candidates.append(primary)
    if primary.parent.is_dir():
        try:
            siblings = sorted(
                (p for p in primary.parent.glob(".qwen4-kaggle-*.json") if p.is_file() and p != primary),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            candidates.extend(siblings)
        except OSError:
            pass

    targets: list[UpstreamTarget] = []
    seen_urls: set[str] = set()
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        endpoint = str(data.get("endpoint") or "").strip()
        if not endpoint:
            continue
        norm = endpoint.rstrip("/")
        if not norm.endswith("/v1"):
            norm += "/v1"
        if norm in seen_urls:
            continue
        seen_urls.add(norm)
        alias = str(data.get("acc") or "").strip()
        if not alias:
            stem = path.stem
            alias = stem.removeprefix(".qwen4-kaggle-") if stem.startswith(".qwen4-kaggle-") else "default"
        targets.append(
            UpstreamTarget(
                name=alias or f"upstream-{len(targets) + 1}",
                base_url=norm,
                api_key=str(data.get("api_key") or default_key),
                model=str(data.get("model") or ""),
            )
        )
    return targets


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in _DELEGATED_SCRIPTS:
        cmd = args_list[0]
        target_script = _DELEGATED_SCRIPTS[cmd]
        # launch.py keeps its subcommand name; standalone scripts take the remaining flags directly.
        forwarded = args_list if target_script == "launch.py" else args_list[1:]
        return _delegate_script(target_script, forwarded)

    ap = argparse.ArgumentParser(
        prog="qwen4-kaggle",
        description="Qwen4-35B-A3B Kaggle T4x2 serving, benchmarking, NIAH eval, and gateway toolkit.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version", help="print package version")

    b = sub.add_parser("backends", help="list registered compute backends and non-secret account pool metadata")
    b.add_argument("--accounts-file", default=None, help="optional path to accounts.toml or accounts.json")
    b.add_argument("--json", action="store_true", help="emit JSON output")

    g = sub.add_parser("gateway", help="run resilient OpenAI-compatible gateway with circuit breaker and /metrics")
    g.add_argument("--upstream", action="append", default=None, metavar="[NAME=]URL",
                   help="upstream OpenAI-compatible endpoint (repeatable; omit to auto-discover from launch state)")
    g.add_argument("--state", default=str(Path.home() / ".qwen4-kaggle.json"),
                   help="launcher state file used for auto-discovery when --upstream is omitted")
    g.add_argument("--upstream-key", default=os.environ.get("QWEN4_UPSTREAM_KEY", ""),
                   help="Bearer API key sent to upstream endpoints")
    g.add_argument("--api-key", default=os.environ.get("QWEN4_GATEWAY_KEY", ""),
                   help="optional Bearer API key required from gateway clients")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8000)
    g.add_argument("--metrics-log", default=None, help="optional JSONL path for request latency metrics")
    g.add_argument("--timeout", type=float, default=300.0, help="upstream timeout in seconds")

    # Document delegated subcommands in --help without duplicating their flags.
    for name, desc in (
        ("serve", "push serving kernel to Kaggle T4x2 and follow readiness (delegates to launch.py)"),
        ("status", "show Kaggle kernel status and new ntfy events"),
        ("doctor", "run auth, config, state, and endpoint health checks"),
        ("stop", "terminate the active Kaggle GPU session"),
        ("setup-opencode", "register live endpoint into OpenCode global config"),
        ("check", "smoke-test /v1/models and one chat call (delegates to scripts/check_endpoint.py)"),
        ("bench", "measure streaming TTFT/TPOT/ITL quantiles (delegates to scripts/measure_endpoint.py)"),
        ("niah", "run Needle-in-a-Haystack long-context recall eval (delegates to scripts/eval_niah.py)"),
    ):
        sub.add_parser(name, help=desc)

    args = ap.parse_args(args_list)
    if args.cmd == "version":
        print(__version__)
        return 0

    if args.cmd == "backends":
        accounts = load_accounts_config(args.accounts_file)
        payload = {
            "backends": [be.describe() for be in BACKEND_REGISTRY.values()],
            "accounts": [
                {
                    "alias": a.alias,
                    "username": a.username,
                    "skip_auto": a.skip_auto,
                    "internet": a.internet,
                    "cached_profiles": list(a.cached_profiles),
                }
                for a in accounts
            ],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("Compute backends:")
            for be in payload["backends"]:
                print(f"  - {be['name']} ({be['gpus']}, max_ctx={be['max_context']}, entry={be['entrypoint']})")
            print(f"Account slots configured: {len(payload['accounts'])}")
            for a in payload["accounts"]:
                flags = []
                if a["skip_auto"]:
                    flags.append("skip_auto")
                if not a["internet"]:
                    flags.append("no-internet")
                suffix = f" [{', '.join(flags)}]" if flags else ""
                print(f"  - {a['alias']}: {a['username']}{suffix}")
        return 0

    if args.cmd == "gateway":
        if args.upstream:
            targets = [
                parse_upstream_spec(spec, default_key=args.upstream_key, idx=i + 1)
                for i, spec in enumerate(args.upstream)
            ]
        else:
            targets = discover_upstreams_from_state(args.state, default_key=args.upstream_key)
            if not targets:
                print(
                    f"No live endpoints found in {args.state} or sibling .qwen4-kaggle-*.json files. "
                    "Pass --upstream [NAME=]URL or run `qwen4-kaggle serve` first.",
                    file=sys.stderr,
                )
                return 2
        server, _ = create_gateway_server(
            targets,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            metrics_log=args.metrics_log,
            upstream_timeout_s=args.timeout,
        )
        print(
            f"Qwen4 gateway listening on http://{args.host}:{args.port}/  "
            f"upstreams={len(targets)} ({', '.join(t.name for t in targets)})  "
            "metrics=/metrics  health=/healthz"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
        finally:
            server.server_close()
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
