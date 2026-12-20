#!/usr/bin/env python3
"""Terminal launcher: push kernel/serve_qwen4.py to Kaggle and follow it via ntfy events.

    python launch.py serve [--acc accN] [--context 32768] [--weights uncensored]
    python launch.py status | doctor | stop

Requires the Kaggle CLI (`pip install kaggle`, authenticated). Stdlib only.
"""
import argparse
import atexit
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

# Force UTF-8 for child processes (the account helper crashes on cp1252 with non-ASCII titles).
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

HERE = Path(__file__).resolve().parent
KERNEL_SRC = HERE / "kernel" / "serve_qwen4.py"
STATE_FILE = Path.home() / ".qwen4-kaggle.json"
DEFAULT_SLUG = "qwen4-t4x2-serve"
# With --acc, Kaggle CLI calls go through an optional multi-account helper
# script (fake-HOME routing; CLI 2.x reads access_token first, so config-dir
# alone cannot switch identity). Set KAGGLE_ACC_SCRIPT to its path; otherwise
# a helper is searched for under the home directory's skills folder.
def _find_kaggle_acc() -> Path:
    envp = os.environ.get("KAGGLE_ACC_SCRIPT", "")
    if envp:
        return Path(envp)
    gemini_helper = Path.home() / ".gemini" / "config" / "skills" / "kaggle" / "scripts" / "kaggle_acc.py"
    if gemini_helper.exists():
        return gemini_helper
    skills_dir = Path.home() / ".claude" / "skills"
    hits = sorted(skills_dir.glob("*/scripts/kaggle_acc.py")) if skills_dir.exists() else []
    return hits[0] if hits else Path("")


KAGGLE_ACC = _find_kaggle_acc()
ACC = None

# Weight profiles: (repo, main GGUF, ple repo, ple file, served model id).
# Shard 2 of split repos is the PLE table, passed via --ple. Kernel mirrors
# this table; tests/test_profiles.py fails if the two drift apart.
UNSLOTH_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
ENGRAM_IQ4_NL = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
MODEL_PROFILES = {
    "unsloth-iq4xs": {"repo": UNSLOTH_REPO, "main": "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                      "ple_repo": UNSLOTH_REPO, "ple": ENGRAM_IQ4_NL, "model_name": "qwen4-35b-a3b"},
    "unsloth-iq3s": {"repo": UNSLOTH_REPO, "main": "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                     "ple_repo": UNSLOTH_REPO, "ple": ENGRAM_IQ4_NL, "model_name": "qwen4-35b-a3b"},
    "dymoo-iq3s": {"repo": "dymoo/Qwen4-35B-A3B-GGUF", "main": "Qwen4-35B-A3B-SG-IQ3_S.gguf",
                   "ple_repo": UNSLOTH_REPO, "ple": ENGRAM_IQ4_NL, "model_name": "qwen4-35b-a3b"},
    "sc117-abliterated-iq4xs": {"repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                                "main": "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
                                "ple_repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                                "ple": "UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf",
                                "model_name": "qwen4-35b-a3b-abliterated"},
    "sc117-abliterated-iq2xs": {"repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                                "main": "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf",
                                "ple_repo": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
                                "ple": "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf",
                                "model_name": "qwen4-35b-a3b-abliterated"},
    "atomicchat-uncensored-iq3s": {"repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                                   "main": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf",
                                   "ple_repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                                   "ple": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf",
                                   "model_name": "qwen4-35b-a3b-uncensored"},
    "atomicchat-uncensored-iq2xs": {"repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                                    "main": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf",
                                    "ple_repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                                    "ple": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf",
                                    "model_name": "qwen4-35b-a3b-uncensored"},
    "golden-8gb": {"repo": "Da7em/Golden-Qwen4-35B-A3B-8GB-GGUF",
                   "main": "Golden-Qwen4-35B-A3B-8GB-Q4.gguf",
                   "ple_repo": UNSLOTH_REPO, "ple": ENGRAM_IQ4_NL, "model_name": "golden-qwen4-8gb"},
}
PROFILE_ALIASES = {"unsloth": "unsloth-iq4xs", "dymoo": "dymoo-iq3s", "sc117": "sc117-abliterated-iq4xs",
                   "atomicchat": "atomicchat-uncensored-iq3s",
                   # Recommended uncensored pick: same UD-IQ4_XS quant tier as the
                   # normal default, abliterated transplant (PLE/MTP untouched).
                   "uncensored": "sc117-abliterated-iq4xs"}


def resolve_profile(weights="unsloth-iq4xs", *, custom_repo=None, custom_main=None, custom_ple=None,
                    custom_ple_repo=None, model_name=None):
    """Resolve a weight profile (or custom repo/file override) to explicit fields."""
    if custom_repo or custom_main:
        if not (custom_repo and custom_main):
            sys.exit("Custom weights need both --weights-repo and --weights-main")
        resolved = {"label": "custom", "repo": custom_repo, "main": custom_main,
                    "ple_repo": custom_ple_repo or custom_repo, "ple": custom_ple,
                    "model_name": model_name or "qwen4-35b-a3b"}
        if not resolved["ple"]:
            sys.exit("Custom weights need --weights-ple (the PLE/engram sidecar file), "
                     "or point --weights-repo/--weights-main at a single-file GGUF and pass it as both")
        return resolved
    key = PROFILE_ALIASES.get(weights, weights)
    if key not in MODEL_PROFILES:
        sys.exit(f"Unknown weights profile {weights!r}; choices: {sorted(MODEL_PROFILES)} or custom via --weights-repo/--weights-main/--weights-ple")
    resolved = {"label": key, **MODEL_PROFILES[key]}
    if model_name:
        resolved["model_name"] = model_name
    return resolved

PHASE_TEXT = {
    "install": "Downloading pinned prebuilt llama.cpp (CUDA 12.8, main + cudart)...",
    "runtime-ready": "llama.cpp ready.",
    "weights-download": "Downloading GGUF weights from Hugging Face (~5-10 min)...",
    "weights-downloaded": "Weights downloaded.",
    "server-launch": "Starting llama-server — loading weights onto both T4s (PLE table stays on CPU)...",
    "warming-up": "Server is healthy — running warm-up / first-shape CUDA JIT (~2-3 min on prebuilt)...",
    "self-test-failed": "Warm-up self-test failed; server may still accept requests.",
    "serving": "Server is HEALTHY.",
    "mtp-unsupported": "This build has no draft-mtp flags — serving without MTP.",
    "auto-shutdown": "Keepalive window ended — kernel shut down cleanly.",
    "idle-shutdown": "Idle timeout — kernel shut down to save GPU quota.",
    "stopped": "Server exited unexpectedly.",
}


def _resolve_kaggle_json() -> Path:
    """Credential resolution: $KAGGLE_CONFIG_DIR, else project-local
    ./kaggle/kaggle.json, else ~/.kaggle/kaggle.json (CLI default)."""
    env_dir = os.environ.get("KAGGLE_CONFIG_DIR", "")
    if env_dir:
        return Path(env_dir) / "kaggle.json"
    local = HERE / "kaggle" / "kaggle.json"
    if local.exists():
        return local
    return Path.home() / ".kaggle" / "kaggle.json"


def kaggle(*args, capture=True, input_data=None):
    env = None
    if ACC:
        if not KAGGLE_ACC.exists():
            sys.exit("Multi-account helper not found. Set KAGGLE_ACC_SCRIPT to your kaggle_acc.py path, "
                     "or run without --acc on the main account.")
        cmd = [sys.executable, str(KAGGLE_ACC), "run", ACC, *args]
    else:
        cmd = [sys.executable, "-m", "kaggle", *args]
        kj = _resolve_kaggle_json()
        if kj.exists():
            env = {**os.environ, "KAGGLE_CONFIG_DIR": str(kj.parent)}
    return subprocess.run(cmd, capture_output=capture, text=True, input=input_data, env=env)


_RUN_LOG_FH = None


def say(msg):
    line = time.strftime("[%H:%M] ") + msg
    print(line, flush=True)
    if _RUN_LOG_FH is not None:
        try:
            _RUN_LOG_FH.write(line + "\n")
            _RUN_LOG_FH.flush()
        except Exception:
            pass


def stop_kernel(kernel_ref) -> bool:
    """Delete a Kaggle kernel (terminates its GPU session, saving quota)."""
    r = kaggle("kernels", "delete", kernel_ref, input_data="yes\n")
    text = ((r.stdout or "") + (r.stderr or "")).strip()
    if text:
        say(text)
    return r.returncode == 0


def decode_kernel_log(raw: str) -> str:
    """Decode a `kernels logs` payload (JSON stream list or raw text) to plain text."""
    raw = (raw or "").strip()
    if not raw:
        return ""
    try:
        entries = json.loads(raw)
        if isinstance(entries, list):
            def _t(e):
                try:
                    return float(e.get("time", 0))
                except Exception:
                    return 0.0
            return "".join((e.get("data", "") or "") for e in sorted(
                (e for e in entries if isinstance(e, dict)), key=_t))
    except Exception:
        pass
    return raw


def fetch_kernel_log(kernel_ref, log_dir: Path) -> Path | None:
    """Download a finished/stopped kernel's log into log_dir (raw .log + decoded .txt)."""
    r = kaggle("kernels", "logs", kernel_ref)
    raw = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0 or raw.strip() in ("", "[]", "null"):
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = kernel_ref.replace("/", "_")
    (log_dir / f"{stamp}-{safe}.log").write_text(raw, encoding="utf-8", errors="replace")
    txt_path = log_dir / f"{stamp}-{safe}.txt"
    txt_path.write_text(decode_kernel_log(raw), encoding="utf-8", errors="replace")
    say(f"Saved kernel log: {txt_path}")
    return txt_path


def cleanup_kernel(kernel_ref, log_dir: Path, *, delete: bool = True):
    """Save the kernel log locally first, then optionally delete the kernel."""
    saved = fetch_kernel_log(kernel_ref, log_dir)
    if delete:
        stop_kernel(kernel_ref)
        say("Kernel deleted (session and slug removed).")
    return saved


def check_auth():
    r = kaggle("kernels", "list", "-m", "--page-size", "1")
    if r.returncode != 0:
        sys.exit("Kaggle CLI is not working or not authenticated.\n"
                 "Install with `pip install kaggle`, then put your API token in place\n"
                 "(https://www.kaggle.com/settings -> Create New Token).\n\n"
                 f"Error was:\n{(r.stderr or r.stdout).strip()}")


def _load_stable_api_key() -> str:
    """Stable API key from the project-local, gitignored kaggle/api-key.txt
    (one `sk-...` line). Keeps client configs valid across restarts without
    passing --api-key every time. Never logs or commits the value."""
    try:
        return (HERE / "kaggle" / "api-key.txt").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _load_tunnel_config() -> dict:
    """Optional project-local named-tunnel config (gitignored
    kaggle/tunnel.json: {"domain": "...", "token": "..."}). With it the
    public URL stays the same across restarts instead of a random
    trycloudflare.com address. Never logs the token."""
    try:
        cfg = json.loads((HERE / "kaggle" / "tunnel.json").read_text(encoding="utf-8"))
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def kaggle_username(cli_arg):
    if cli_arg:
        return cli_arg
    r = kaggle("config", "view")
    m = re.search(r"username[:=]\s*(\S+)", (r.stdout or "") + (r.stderr or ""))
    if m and m.group(1) not in ("None", "-"):
        return m.group(1).strip("'\"")
    sys.exit("Could not detect your Kaggle username — pass it with --user <name>.")


def read_events(topic, since):
    try:
        with urllib.request.urlopen(f"https://ntfy.sh/{topic}/json?poll=1&since={since}", timeout=15) as r:
            body = r.read().decode()
    except Exception:
        return []
    events = []
    for line in body.splitlines():
        try:
            entry = json.loads(line)
        except Exception:
            continue
        if entry.get("event") != "message":
            continue
        try:
            events.append((entry["time"], json.loads(entry.get("message", "{}"))))
        except Exception:
            continue
    return events


def render_event(ev, api_key="", *, stop_on_interrupt=False):
    phase = ev.get("phase", "?")
    if phase == "env":
        say(f"Scratch {ev.get('scratch')} ({ev.get('free_gib')} GiB free), {ev.get('gpus')}x T4 visible.")
    elif phase == "tunnel-url":
        say(f"Endpoint URL reserved: {ev.get('endpoint')}  (not live yet — wait for READY)")
    elif phase == "serving":
        say(f"Server is HEALTHY after {ev.get('startup_secs', 0) // 60} min.")
    elif phase == "ready":
        print("\n" + "=" * 66)
        print("  YOUR ENDPOINT IS LIVE" if ev.get("endpoint") else "  SERVER UP (local only - tunnel failed, see tunnel-failed event)")
        print(f"  base URL : {ev.get('endpoint')}")
        print(f"  API key  : {api_key}")
        print(f"  model    : {ev['model']}   (context: {ev.get('max_model_len', '?')})")
        if "self_test_secs" in ev:
            status_lbl = "ok" if ev.get("self_test_ok") else "failed"
            print(f"  warm-up  : {status_lbl} ({ev.get('self_test_secs')}s)")
        print("=" * 66)
        if not ev.get("endpoint"):
            say("No public URL this run (tunnel failed inside the kernel). "
                "Re-run serve to retry the tunnel; the server itself is up on the kernel's :8080.")
            return
        base = ev["endpoint"] if ev["endpoint"].endswith("/v1") else ev["endpoint"] + "/v1"
        print(f"""
Try it:
  curl {base}/chat/completions -H "Authorization: Bearer $KEY" \\
    -H "Content-Type: application/json" -d '{{
      "model": "{ev['model']}",
      "messages": [{{"role": "user", "content": "Hello!"}}]
    }}'

Or verify with:  python scripts/check_endpoint.py
""")
        if stop_on_interrupt:
            say(f"The kernel keeps serving for up to {ev.get('keepalive_min', '?')} min. "
                "Ctrl-C here stops the kernel to save GPU quota (use --detach to only detach).")
        else:
            say(f"The kernel keeps serving for up to {ev.get('keepalive_min', '?')} min. "
                "Ctrl-C here detaches only; use `python launch.py stop` to terminate it.")
    elif phase == "heartbeat":
        say(f"Still serving ({ev.get('up_min', '?')} min up) — {ev.get('endpoint', '')}")
    elif phase == "stopped" and (ev.get("cause") or ev.get("tail")):
        say("Server exited unexpectedly." + (f" Cause: {ev['cause']}" if ev.get("cause") else ""))
        if ev.get("tail"):
            print("--- server error ---\n" + ev["tail"])
    elif phase == "failed":
        say(f"FAILED at step {ev.get('step', '?')}.")
        if ev.get("step") == "no-t4x2":
            say("Kaggle started this session without 2x T4. Nothing in the kernel can fix that: "
                "set Accelerator = GPU T4 x2 in the kernel UI, then `launch.py stop` + `serve` again.")
        if ev.get("cause"):
            say(f"Root cause: {ev['cause']}")
        if ev.get("hint"):
            say(f"Hint: {ev['hint']}")
        if ev.get("tail"):
            print("--- last server output ---\n" + ev["tail"])
        say("Full log: `python launch.py status` after the kernel exits, or the kernel page on kaggle.com.")
    else:
        text = PHASE_TEXT.get(phase)
        say(text if text else f"{phase} {json.dumps({k: v for k, v in ev.items() if k != 'phase'})}")


def _state_file_for(acc=None) -> Path:
    """Per-account state file (default ~/.qwen4-kaggle.json). Parallel serves
    on different accounts must not clobber each other's endpoint/key."""
    if acc:
        return STATE_FILE.parent / f".qwen4-kaggle-{acc}.json"
    return STATE_FILE


def _remember_endpoint(endpoint, model):
    """Persist the live endpoint into the state file so local tools
    (chatbot/server.py) can find it after the watcher exits."""
    try:
        path = _state_file_for(ACC)
        st = json.loads(path.read_text()) if path.exists() else {}
        st["endpoint"] = endpoint
        st["model"] = model
        path.write_text(json.dumps(st))
    except Exception:
        pass


def _spawn_chatbot(endpoint, api_key, port, log_dir, host="127.0.0.1"):
    """Start the local chatbot UI against a live endpoint; returns Popen or None."""
    if not port or not endpoint:
        return None
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = log_dir / f"chatbot-{time.strftime('%Y%m%d-%H%M%S')}.out"
    out_fh = open(out_path, "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            [sys.executable, str(HERE / "chatbot" / "server.py"),
             "--upstream", endpoint, "--key", api_key or "",
             "--host", host,
             "--port", str(port), "--log-dir", str(log_dir)],
            stdout=out_fh, stderr=subprocess.STDOUT)
    except OSError as e:
        out_fh.close()
        say(f"Could not start chatbot UI ({type(e).__name__}: {e}). "
            "Start it manually later: python chatbot/server.py")
        return None
    out_fh.close()  # child holds its own duplicated handle; parent must not leak it
    say(f"Chatbot UI: http://{host}:{port}/ (log: {out_path})")
    return proc


def _terminate_proc(proc, timeout=5):
    """Terminate a child process if still running (escalates to kill)."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=timeout)
    except Exception:
        pass


def _opencode_config_path() -> Path:
    """Global OpenCode config to merge into. $OPENCODE_CONFIG wins; otherwise
    the strict-JSON ~/.config/opencode/opencode.json (created if missing) —
    an existing opencode.jsonc is left untouched so its comments survive."""
    envp = os.environ.get("OPENCODE_CONFIG", "").strip()
    if envp:
        return Path(envp).expanduser()
    env_dir = os.environ.get("OPENCODE_CONFIG_DIR", "").strip()
    cfg_dir = Path(env_dir).expanduser() if env_dir else Path.home() / ".config" / "opencode"
    return cfg_dir / "opencode.json"


def _parse_jsonc(text: str):
    """Minimal JSONC reader (comments + trailing commas) for configs that
    explicitly point $OPENCODE_CONFIG at a .jsonc file."""
    out = []
    i = 0
    in_str = False
    esc = False
    while i < len(text):
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
            i += 2
            while i + 1 < len(text) and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    stripped = re.sub(r",(\s*[}\]])", r"\1", "".join(out))
    return json.loads(stripped)


def _setup_opencode(endpoint, api_key, model_id, *, context=204800, provider_id="qwen4",
                    set_default=True, config_path=None):
    """Merge a V2 OpenAI-compatible provider for this serve into the global
    OpenCode config, preserving everything else. Backs up the previous file
    content next to it before writing. Returns dict(path, backup, model_ref)."""
    path = Path(config_path).expanduser() if config_path else _opencode_config_path()
    endpoint = (endpoint or "").rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"
    model_id = model_id or "qwen4-35b-a3b"
    cfg = {}
    raw = None
    backup = None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        try:
            cfg = _parse_jsonc(raw) if path.suffix.lower() == ".jsonc" else json.loads(raw)
        except Exception:
            backup = path.with_name(f"{path.name}.bak-{stamp}")
            backup.write_text(raw, encoding="utf-8")
            cfg = {}
        if not isinstance(cfg, dict):
            cfg = {}
    cfg.setdefault("$schema", "https://opencode.ai/config.json")
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers
    entry = providers.get(provider_id)
    if not isinstance(entry, dict):
        entry = {}
    models = entry.get("models")
    if not isinstance(models, dict):
        models = {}
    display = ("Qwen4 35B A3B Abliterated (Kaggle T4x2)" if "abliterated" in model_id
               else "Qwen4 35B A3B (Kaggle T4x2)")
    existing_model = models.get(model_id) if isinstance(models.get(model_id), dict) else {}
    # Thinking is on by default at maximum effort. The Qwen4 template levels
    # are low/high/xhigh ("max" is rejected with HTTP 400 by llama.cpp), so
    # the user-facing "max" variant maps to xhigh. Verified live against
    # /props (reasoning_effort_levels) and /v1/chat/completions.
    max_thinking_body = {"chat_template_kwargs": {"enable_thinking": True},
                         "reasoning_effort": "xhigh"}
    existing_body = existing_model.get("body") if isinstance(existing_model.get("body"), dict) else {}
    existing_caps = existing_model.get("capabilities") \
        if isinstance(existing_model.get("capabilities"), dict) else {}
    existing_variants = [v for v in (existing_model.get("variants") or [])
                         if isinstance(v, dict) and v.get("id") != "max"]
    models[model_id] = {
        **existing_model,
        "name": display,
        "limit": {"context": int(context or 204800), "output": 16384},
        "capabilities": {**existing_caps, "tools": True,
                         "reasoning": {"supported": True, "toggle": True,
                                       "effort": ["low", "high", "xhigh"]}},
        "compatibility": {"reasoningField": "reasoning_content",
                          "maxTokensField": "max_tokens"},
        "body": {**existing_body, **max_thinking_body},
        "variants": [{"id": "max", "body": dict(max_thinking_body)}, *existing_variants],
    }
    settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
    settings.update({"baseURL": endpoint, "apiKey": api_key or "", "headerTimeout": 1200000})
    entry.update({"name": "Qwen4 (Kaggle T4x2)",
                  "package": "@opencode/ai/providers/openai-compatible",
                  "settings": settings, "models": models})
    providers[provider_id] = entry
    if set_default:
        cfg["model"] = f"{provider_id}/{model_id}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw is not None and backup is None:
        backup = path.with_name(f"{path.name}.bak-{stamp}")
        backup.write_text(raw, encoding="utf-8")
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return {"path": path, "backup": backup, "model_ref": f"{provider_id}/{model_id}"}


def _ensure_chatbot(proc, endpoint, api_key, port, log_dir, host="127.0.0.1"):
    """Return a running chatbot process for endpoint, (re)starting if needed."""
    if not port or not endpoint:
        return proc
    if proc is not None:
        try:
            if proc.poll() is None:
                return proc
        except Exception:
            pass
    return _spawn_chatbot(endpoint, api_key, port, log_dir or Path("logs"), host=host)


def watch(kernel, topic, api_key="", stop_on_interrupt=False, cleanup=False, log_dir=None,
          chatbot_port=None, chatbot_host="127.0.0.1", opencode_setup=False):
    since = int(time.time()) - 600
    last_status = None
    seen_boot = False
    cleaned = False
    chatbot_proc = None
    detached = False
    opencode_written = None

    def _cleanup():
        nonlocal cleaned
        if cleanup and not cleaned:
            cleaned = True
            say("Saving kernel log locally and deleting the kernel...")
            cleanup_kernel(kernel, log_dir or Path("logs"), delete=True)

    try:
        while True:
            for ts, ev in read_events(topic, since):
                since = max(since, ts)
                seen_boot = True
                if ev.get("phase") == "ready" and ev.get("endpoint"):
                    _remember_endpoint(ev["endpoint"], ev.get("model", ""))
                render_event(ev, api_key, stop_on_interrupt=stop_on_interrupt)
                if ev.get("phase") in ("ready", "heartbeat") and ev.get("endpoint"):
                    chatbot_proc = _ensure_chatbot(chatbot_proc, ev["endpoint"], api_key,
                                                   chatbot_port, log_dir, host=chatbot_host)
                if opencode_setup and ev.get("phase") == "ready" and ev.get("endpoint"):
                    oc_key = (ev["endpoint"], ev.get("model", ""))
                    if oc_key != opencode_written:
                        try:
                            res = _setup_opencode(
                                ev["endpoint"], api_key, ev.get("model") or "qwen4-35b-a3b",
                                context=int(ev.get("max_model_len") or 204800))
                            say(f"OpenCode configured: model {res['model_ref']} -> {res['path']}"
                                + (f" (backup: {res['backup']})" if res["backup"] else "")
                                + ". Pick it in the model picker (config reloads automatically).")
                            opencode_written = oc_key
                        except Exception as e:
                            say(f"OpenCode auto-setup failed ({type(e).__name__}: {e}); "
                                "run `python launch.py setup-opencode` manually.")
                if ev.get("phase") in ("failed", "auto-shutdown", "idle-shutdown", "stopped"):
                    _cleanup()
                    return
            since = max(since, int(time.time()) - 1) if seen_boot else since
            r = kaggle("kernels", "status", kernel)
            out = (r.stdout or "") + (r.stderr or "")
            m = re.search(r'"KernelWorkerStatus\.(\w+)"', out)
            status = m.group(1) if m else "UNKNOWN"
            if status != last_status:
                if status == "QUEUED":
                    say("Kaggle: queued — waiting for a GPU T4 x2 slot...")
                elif status == "RUNNING" and not seen_boot:
                    say("Kaggle: provisioning the VM (a few minutes)...")
                elif status in ("ERROR", "CANCELACKNOWLEDGED", "COMPLETE"):
                    say(f"Kernel finished with status {status}.")
                    _cleanup()
                    return
                last_status = status
            time.sleep(30)
    except KeyboardInterrupt:
        if stop_on_interrupt:
            say("Interrupted — saving log and stopping the kernel to save GPU quota (use --detach to only detach)...")
            cleanup_kernel(kernel, log_dir or Path("logs"), delete=True)
        else:
            detached = True
            say("Detached. The kernel keeps running — `python launch.py status` re-attaches, "
                "`python launch.py stop` kills it.")
    finally:
        # Chatbot lives with the watcher: stopped when the kernel stops or the
        # watcher stops it, but left running when detached (kernel still up).
        if not detached and chatbot_proc is not None:
            try:
                alive = chatbot_proc.poll() is None
            except Exception:
                alive = False
            if alive:
                say("Stopping local chatbot UI.")
            _terminate_proc(chatbot_proc)


_QUOTA_OR_SLOT_RE = re.compile(r"maximum weekly gpu quota|maximum batch|quota", re.I)


def _is_quota_or_slot_error(text: str) -> bool:
    return bool(_QUOTA_OR_SLOT_RE.search(text or ""))


def _resolve_auto_accounts(preferred_profile: str | None = None) -> list[str]:
    """Return ordered, deduplicated account aliases eligible for GPU auto-failover."""
    try:
        from qwen4kaggle.backends import load_accounts_config, select_account

        entries = load_accounts_config()
        if not entries:
            return []
        ordered: list[str] = []
        skip: set[str] = set()
        seen_users: set[str] = set()
        while True:
            res = select_account(
                entries,
                preferred_profile=preferred_profile,
                busy_users=seen_users,
                skip_aliases=skip,
                require_internet=True,
            )
            if res.selected is None:
                break
            ordered.append(res.selected.alias)
            skip.add(res.selected.alias)
            seen_users.add(res.selected.username)
        return ordered
    except Exception:
        # Stdlib fallback when src/ is not installed alongside launch.py.
        acc_file = Path.home() / ".kaggle_accounts" / "accounts.json"
        if not acc_file.is_file():
            return []
        try:
            raw = json.loads(acc_file.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(raw, dict):
            return []
        ordered: list[str] = []
        seen_users: set[str] = set()
        for alias, info in raw.items():
            if not isinstance(info, dict):
                continue
            if info.get("skip_auto") or info.get("internet") is False:
                continue
            user = str(info.get("user") or info.get("username") or "")
            if not user or user in seen_users:
                continue
            seen_users.add(user)
            ordered.append(str(alias))
        return ordered


def _push_serve_kernel(user: str, slug: str, src: str, cache_kernels: list[str]) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "serve_qwen4.py").write_text(src)
        (td / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{slug}",
            "title": slug,
            "code_file": "serve_qwen4.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [], "kernel_sources": cache_kernels,
            "model_sources": [],
        }, indent=1))
        say(f"Pushing kernel {user}/{slug} (needs GPU T4 x2 — verify the accelerator in the "
            "kernel UI after push; the kernel fails loudly if it gets fewer than 2 T4s)...")
        # Pin GPU T4 explicitly: without --accelerator a fresh slug may fall
        # back to the account default (TPU/CPU), which cannot run the CUDA build.
        r = kaggle("kernels", "push", "-p", str(td), "--accelerator", "NvidiaTeslaT4")
        out = (r.stdout or "") + (r.stderr or "")
        return ("successfully pushed" in out), out


def cmd_serve(args):
    global ACC, _RUN_LOG_FH
    auto_mode = args.acc == "auto"
    ACC = None if auto_mode else args.acc
    log_dir = Path(args.log_dir or os.environ.get("QWEN4_LOG_DIR") or "logs")
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        _RUN_LOG_FH = (log_dir / f"serve-{time.strftime('%Y%m%d-%H%M%S')}-{args.acc or 'main'}.log").open("a", encoding="utf-8")
        atexit.register(_RUN_LOG_FH.close)
        say(f"Run log: {_RUN_LOG_FH.name}")
    except Exception:
        _RUN_LOG_FH = None
    slug = args.slug or DEFAULT_SLUG
    topic = "q4k-" + uuid.uuid4().hex[:20]
    # Stable key via --api-key/QWEN4_API_KEY/project-local kaggle/api-key.txt
    # keeps client configs valid across restarts.
    tunnel_cfg = _load_tunnel_config()
    api_key = args.api_key or os.environ.get("QWEN4_API_KEY") or _load_stable_api_key() \
        or ("sk-" + secrets.token_hex(16))
    if not args.api_key and not os.environ.get("QWEN4_API_KEY") and _load_stable_api_key():
        say("Using stable API key from kaggle/api-key.txt (local, gitignored).")
    if tunnel_cfg.get("domain") and tunnel_cfg.get("token"):
        say(f"Using fixed tunnel domain from kaggle/tunnel.json: {tunnel_cfg['domain']}")
    profile = resolve_profile(args.weights, custom_repo=args.weights_repo, custom_main=args.weights_main,
                              custom_ple=args.weights_ple, custom_ple_repo=args.weights_ple_repo,
                              model_name=args.model_name)
    cfg = {
        "context_size": args.context,
        "mtp_depth": args.mtp,
        "spec_type": args.spec_type,
        "cuda_p2p": args.p2p,
        "nccl": args.nccl,
        "env_extra": dict(kv.split("=", 1) for kv in (args.env or []) if "=" in kv),
        "mtp_file": args.mtp_file or "",
        "mtp_repo": args.mtp_repo,
        "batch_size": args.batch,
        "ubatch_size": args.ubatch,
        "kv_type": args.kv,
        "load_mode": "none",
        "split_mode": args.split,
        "parallel": args.parallel,
        "threads": args.threads,
        "thread_batch": args.threads,
        "ple_cpu": not args.ple_on_gpu,
        "extra_args": shlex.split(args.extra_args or ""),
        "keepalive_min": args.keepalive_min,
        "idle_stop_min": args.idle_stop_min,
        "weights_label": profile["label"],
        "weights_repo": profile["repo"],
        "weights_main": profile["main"],
        "weights_ple_repo": profile["ple_repo"],
        "weights_ple": profile["ple"],
        "model_name": profile["model_name"],
        "llama_tag": args.llama_tag,
        "api_key": api_key,
        "ntfy_topic": topic,
        "tunnel_token": args.tunnel_token or os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "")
        or str(tunnel_cfg.get("token", "")),
        "tunnel_domain": args.tunnel_domain or os.environ.get("QWEN4_TUNNEL_DOMAIN", "")
        or str(tunnel_cfg.get("domain", "")),
    }
    src = KERNEL_SRC.read_text()
    src, n = re.subn(r"^CFG = None  # __LAUNCHER_CONFIG__.*$",
                     f"CFG = {cfg!r}", src, count=1, flags=re.M)
    if n != 1:
        sys.exit(f"{KERNEL_SRC} is missing the __LAUNCHER_CONFIG__ line")

    cache_kernels = list(args.cache_kernel or [])
    if auto_mode:
        candidates = _resolve_auto_accounts(preferred_profile=profile["label"])
        if not candidates:
            sys.exit("No eligible accounts found for --acc auto (check ~/.config/qwen4/accounts.toml "
                     "or ~/.kaggle_accounts/accounts.json).")
        user = ""
        pushed = False
        errors: list[str] = []
        for alias in candidates:
            ACC = None if alias == "main" else alias
            auth_r = kaggle("kernels", "list", "-m", "--page-size", "1")
            if auth_r.returncode != 0:
                msg = (auth_r.stderr or auth_r.stdout).strip()
                say(f"Auto-failover: skipping {alias} (auth failed).")
                errors.append(f"{alias}: auth failed ({msg[:120]})")
                continue
            u_r = kaggle("config", "view")
            m = re.search(r"username[:=]\s*(\S+)", (u_r.stdout or "") + (u_r.stderr or ""))
            cand_user = m.group(1).strip("'\"") if (m and m.group(1) not in ("None", "-")) else ""
            if not cand_user:
                say(f"Auto-failover: skipping {alias} (could not detect username).")
                errors.append(f"{alias}: username detection failed")
                continue
            ok, out = _push_serve_kernel(cand_user, slug, src, cache_kernels)
            if ok:
                user = cand_user
                pushed = True
                say(f"Auto-failover: selected {alias} ({user}).")
                break
            if _is_quota_or_slot_error(out):
                say(f"Auto-failover: {alias} ({cand_user}) quota/slot exhausted — trying next account...")
                errors.append(f"{alias} ({cand_user}): {out.strip()[:160]}")
                continue
            sys.exit(f"Push failed on {alias} ({cand_user}):\n{out.strip()}")
        if not pushed:
            sys.exit("All candidate accounts exhausted for --acc auto:\n" + "\n".join(errors))
    else:
        check_auth()
        user = kaggle_username(args.user)
        ok, out = _push_serve_kernel(user, slug, src, cache_kernels)
        if not ok:
            sys.exit(f"Push failed:\n{out.strip()}")

    _state_file_for(ACC).write_text(json.dumps(
        {"kernel": f"{user}/{slug}", "topic": topic, "api_key": api_key, "slug": slug, "acc": ACC}))
    say("Pushed. Kaggle takes a few minutes to provision; the endpoint is usually live "
        f"~15 min after the kernel starts ({args.context}-token context, "
        f"{profile['label']} weights).")
    if getattr(args, "with_chatbot", True):
        say(f"Local chatbot UI will start at http://{args.chatbot_host}:{args.chatbot_port}/ "
            "once the endpoint is live (--no-chatbot to disable).")
    if getattr(args, "opencode_setup", True):
        say("OpenCode will be auto-configured with this endpoint/model once live "
            "(--no-opencode to disable).")
    say("Watching progress (Ctrl-C stops the kernel to save quota; "
        "use --detach to only detach. `launch.py status` re-attaches, `... stop` kills it).")
    watch(f"{user}/{slug}", topic, api_key, stop_on_interrupt=not args.detach,
          cleanup=not args.keep_on_exit, log_dir=log_dir,
          chatbot_port=(args.chatbot_port if getattr(args, "with_chatbot", True) else None),
          chatbot_host=getattr(args, "chatbot_host", "127.0.0.1"),
          opencode_setup=getattr(args, "opencode_setup", True))


def _resolve_state_file(acc=None) -> Path:
    """Resolve the state file to read: the per-account file when acc is given
    (falling back to a legacy default file written for that account), else the
    default file, else the newest per-account file (single-serve UX)."""
    if acc:
        path = _state_file_for(acc)
        if path.exists():
            return path
        if STATE_FILE.exists():
            try:
                if json.loads(STATE_FILE.read_text()).get("acc") == acc:
                    return STATE_FILE
            except Exception:
                pass
        return path
    if STATE_FILE.exists():
        return STATE_FILE
    try:
        cands = sorted(STATE_FILE.parent.glob(".qwen4-kaggle-*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        cands = []
    return cands[0] if cands else STATE_FILE


def _load_state_and_path(acc=None):
    path = _resolve_state_file(acc)
    if not path.exists():
        sys.exit(f"No launch state found at {path} — run `python launch.py serve` first.")
    return json.loads(path.read_text()), path


def load_state(acc=None):
    return _load_state_and_path(acc)[0]


def _new_events(events, since_ts):
    """Events strictly newer than since_ts (status dedupe across calls)."""
    return [(ts, ev) for ts, ev in events if ts > since_ts]


def cmd_status(args):
    global ACC
    st, state_path = _load_state_and_path(getattr(args, "acc", None))
    ACC = getattr(args, "acc", None) or st.get("acc")
    say(f"Kernel: {st['kernel']}")
    r = kaggle("kernels", "status", st["kernel"])
    say(((r.stdout or "") + (r.stderr or "")).strip())
    since = int(st.get("last_event_ts") or 0)
    fetched = read_events(st["topic"], (since - 3600) if since else int(time.time()) - 24 * 3600)
    fresh = _new_events(fetched, since) if since else fetched[-8:]
    for _, ev in fresh[-20:]:
        render_event(ev, st.get("api_key", ""))
    if fresh:
        st["last_event_ts"] = max(ts for ts, _ in fresh)
        try:
            state_path.write_text(json.dumps(st))
        except Exception:
            pass
    ready_evs = [ev for _, ev in fetched if ev.get("phase") == "ready" and ev.get("endpoint")]
    if ready_evs and not st.get("endpoint"):
        _remember_endpoint(ready_evs[-1]["endpoint"], ready_evs[-1].get("model", ""))
        st, state_path = _load_state_and_path(ACC)
    if st.get("endpoint"):
        say(f"Endpoint: {st['endpoint']}")
        say(f"API key: {st.get('api_key', '')}")
    elif any(ev.get("phase") == "ready" for _, ev in fetched):
        say(f"API key: {st.get('api_key', '')}")
    if args.follow:
        watch(st["kernel"], st["topic"], st.get("api_key", ""),
              log_dir=Path(os.environ.get("QWEN4_LOG_DIR") or "logs"),
              chatbot_port=(args.chatbot_port if getattr(args, "with_chatbot", False) else None),
              opencode_setup=getattr(args, "opencode", False))


def _read_kaggle_username(path: Path) -> str:
    """Username from a kaggle.json file (the key itself is never read or printed)."""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("username", ""))
    except Exception:
        return ""


def cmd_doctor(args):
    """One-shot environment check: Kaggle auth, kernel file, launch state, endpoint health."""
    global ACC
    ACC = args.acc
    failures = []

    def check(name, ok, detail=""):
        print(f"[{'OK' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    kj_path = _resolve_kaggle_json()
    file_user = _read_kaggle_username(kj_path)
    r = kaggle("config", "view")
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"username:\s*(\S+)", out)
    cli_user = m.group(1) if m else ""
    check("kaggle credentials (kaggle.json or CLI login)",
          bool(file_user or cli_user),
          f"file={kj_path} user={file_user or '-'}; cli user={cli_user or '-'}"
          + ("" if (file_user or cli_user) else " - see RUNNING.md section 0.1"))
    check("serve kernel file", KERNEL_SRC.exists(), str(KERNEL_SRC))
    check("default config", (HERE / "configs" / "default.yaml").exists(), str(HERE / "configs" / "default.yaml"))
    state_path = _resolve_state_file(args.acc)
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text())
        except Exception as e:
            check("launch state", False, f"unreadable state at {state_path} ({type(e).__name__})")
            st = None
        if st is not None:
            check("launch state", True, f"kernel={st.get('kernel')} acc={st.get('acc') or 'main'} state={state_path}")
            endpoint = st.get("endpoint", "")
            if endpoint:
                try:
                    req = urllib.request.Request(endpoint.rstrip("/") + "/models",
                                                 headers={"Authorization": f"Bearer {st.get('api_key', '')}"})
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        models = json.loads(resp.read().decode()).get("data", [])
                    check("endpoint health", resp.status == 200, f"{endpoint} models={len(models)}")
                except Exception as e:
                    check("endpoint health", False, f"{endpoint} -> {type(e).__name__}: {e}")
            else:
                check("endpoint health", False, "no endpoint in state yet (serve not ready, or watcher has not seen READY)")
    else:
        check("launch state", False, f"no state file at {state_path} - run `launch.py serve` first")
    print("DOCTOR", "ALL OK" if not failures else f"FAILURES: {', '.join(failures)}")
    if failures:
        sys.exit(1)


def cmd_stop(args):
    global ACC
    st = load_state(getattr(args, "acc", None))
    ACC = getattr(args, "acc", None) or st.get("acc")
    say(f"Deleting kernel {st['kernel']} (terminates the GPU session)...")
    log_dir = Path(os.environ.get("QWEN4_LOG_DIR") or "logs")
    if fetch_kernel_log(st["kernel"], log_dir) is None:
        # `kernels logs` is empty while a kernel is still running; persist the
        # ntfy phase events instead so the run is still fully traceable locally.
        try:
            evs = read_events(st["topic"], 0)
            if evs:
                log_dir.mkdir(parents=True, exist_ok=True)
                p = log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{st['kernel'].replace('/', '_')}-events.txt"
                p.write_text("\n".join(f"{ts} {json.dumps(ev, ensure_ascii=False)}" for ts, ev in evs),
                              encoding="utf-8")
                say(f"Saved kernel events (live log unavailable): {p}")
        except Exception:
            pass
    if not stop_kernel(st["kernel"]):
        say("done (or already gone)")


def cmd_setup_opencode(args):
    """Write the current serve's endpoint/key/model into the global OpenCode
    config (merging, with backup) so new sessions can use it directly."""
    global ACC
    st, _state_path = _load_state_and_path(getattr(args, "acc", None))
    ACC = getattr(args, "acc", None) or st.get("acc")
    endpoint = st.get("endpoint", "")
    if not endpoint:
        sys.exit("No endpoint in state yet — wait for the serve to reach READY, "
                 "or run `python launch.py status` to refresh it, then retry.")
    res = _setup_opencode(endpoint, st.get("api_key", ""), st.get("model") or "qwen4-35b-a3b",
                          context=args.context, provider_id=args.provider,
                          set_default=not args.no_set_default)
    say(f"OpenCode configured: model {res['model_ref']} -> {res['path']}"
        + (f" (backup: {res['backup']})" if res["backup"] else "")
        + ". OpenCode reloads config automatically; pick the Qwen4 model "
          "in the model picker (or it is already the default).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="push the serving kernel and watch it come up")
    s.add_argument("--user", help="Kaggle username (auto-detected if possible)")
    s.add_argument("--acc", default=None, help="multi-account alias (e.g. acc3) or 'auto' for quota failover; default: main account (auto-detects kaggle_acc.py or KAGGLE_ACC_SCRIPT)")
    s.add_argument("--slug", default=None, help=f"kernel name (default: {DEFAULT_SLUG})")
    s.add_argument("--context", type=int, default=204800,
                   help="context length (default 204800, measured on T4x2; use 32768 for a quick test)")
    s.add_argument("--mtp", type=int, default=2, choices=list(range(0, 17)),
                   help="MTP draft depth (0 disables; depth>=2 + FlashAttention has open CUDA crash reports #33673)")
    s.add_argument("--batch", type=int, default=512)
    s.add_argument("--ubatch", type=int, default=128)
    s.add_argument("--kv", default="f16", choices=["f16", "q8_0", "q4_0"], help="KV cache type")
    s.add_argument("--keepalive-min", type=int, default=480, help="hard auto-shutdown cap after this many minutes of serving")
    s.add_argument("--idle-stop-min", type=int, default=30,
                   help="stop the kernel after this many idle minutes with no requests (default 30 to save quota; 0 disables)")
    s.add_argument("--detach", action="store_true",
                   help="Ctrl-C during serve only detaches the watcher (default: Ctrl-C also stops the kernel)")
    s.add_argument("--keep-on-exit", action="store_true",
                   help="do not auto-delete the kernel when it finishes (default: save its log locally, then delete it)")
    s.add_argument("--log-dir", default=None,
                   help="local log directory for serve transcripts, kernel logs and chatbot logs (default: env QWEN4_LOG_DIR or ./logs)")
    s.add_argument("--with-chatbot", dest="with_chatbot", action="store_true", default=True,
                   help="auto-start the local chatbot UI when the endpoint goes live (default on)")
    s.add_argument("--no-chatbot", dest="with_chatbot", action="store_false",
                   help="do not auto-start the local chatbot UI")
    s.add_argument("--chatbot-port", type=int, default=7860,
                   help="local chatbot UI port (default 7860)")
    s.add_argument("--chatbot-host", default="127.0.0.1",
                   help="chatbot UI bind address (default 127.0.0.1; use 0.0.0.0 to also expose "
                        "the /v1 proxy for a fixed DuckDNS hostname via router port-forward)")
    s.add_argument("--opencode", dest="opencode_setup", action="store_true", default=True,
                   help="auto-configure OpenCode (global config) with this endpoint/model when live (default on)")
    s.add_argument("--no-opencode", dest="opencode_setup", action="store_false",
                   help="do not touch the OpenCode config")
    s.add_argument("--weights", default="unsloth-iq4xs",
                   help="weight profile: " + ", ".join(sorted(MODEL_PROFILES)) +
                        " (aliases: unsloth, dymoo, sc117, atomicchat); or use --weights-repo/--weights-main/--weights-ple")
    s.add_argument("--weights-repo", default=None, help="custom GGUF repo (with --weights-main)")
    s.add_argument("--weights-main", default=None, help="custom backbone GGUF filename in --weights-repo")
    s.add_argument("--weights-ple", default=None, help="custom PLE/engram sidecar filename")
    s.add_argument("--weights-ple-repo", default=None, help="PLE sidecar repo (default: --weights-repo)")
    s.add_argument("--model-name", default=None, help="served model id (default: from profile)")
    s.add_argument("--split", default="tensor", choices=["layer", "tensor", "none"],
                   help="multi-GPU split mode (tensor measured fastest; kernel auto-falls back to layer if unsupported)")
    s.add_argument("--extra-args", default="",
                   help="extra llama-server args appended verbatim, e.g. '--cache-ram 0 -bs'")
    s.add_argument("--parallel", type=int, default=1,
                   help="server slots (1 = single-stream latency; 2 = aggregate throughput across concurrent streams)")
    s.add_argument("--threads", type=int, default=4,
                   help="llama.cpp threads / threads-batch (Kaggle GPU = 4 vCPU; host-count default oversubscribes)")
    s.add_argument("--ple-on-gpu", action="store_true",
                   help="keep the PLE table on GPU instead of CPU (only fits small quants like IQ2_XS whole-model)")
    s.add_argument("--llama-tag", default="b13146", help="pinned prebuilt llama.cpp release (CUDA 12.8); b13146 measured fastest on T4x2")
    s.add_argument("--mtp-file", default="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                   help="external MTP draft GGUF path in --mtp-repo, passed via -md (default Q8_0 measured best combo)")
    s.add_argument("--mtp-repo", default="unsloth/Qwen4-35B-A3B-GGUF", help="repo holding --mtp-file")
    s.add_argument("--p2p", action="store_true", help="set GGML_CUDA_P2P=1 for the server (tensor mode on PCIe; unset if unstable)")
    s.add_argument("--nccl", action="store_true", help="pip-vendor libnccl (nvidia-nccl-cu12) so tensor reductions can use NCCL")
    s.add_argument("--env", action="append", default=None, metavar="KEY=VAL",
                   help="extra env var for llama-server (repeatable), e.g. --env GGML_CUDA_DISABLE_GRAPHS=1")
    s.add_argument("--spec-type", default="draft-mtp",
                   choices=["draft-mtp", "draft-dflash", "ngram-mod", "ngram-simple"],
                   help="speculative backend: draft-mtp (external/internal draft model), "
                        "draft-dflash (needs --mtp-file dflash gguf and --mtp 7..15), or ngram-* "
                        "(no draft weights; exploits repeated text — good for coding). Never combine types")
    s.add_argument("--cache-kernel", action="append", default=None,
                   help="user/slug of a completed cache kernel ON THE SAME ACCOUNT whose output "
                        "(GGUF + manifest from cache/fetch_weights.py) mounts under /kaggle/input, "
                        "so weights load instantly instead of downloading from HF (repeatable)")
    s.add_argument("--api-key", default=None,
                   help="stable API key to reuse across restarts (default: env QWEN4_API_KEY or generated)")
    s.add_argument("--tunnel-token", default=None,
                   help="Cloudflare named-tunnel token (default: env CLOUDFLARE_TUNNEL_TOKEN); "
                        "with --tunnel-domain the endpoint stays on your own domain instead of a random URL")
    s.add_argument("--tunnel-domain", default=None,
                   help="public hostname routed by the named tunnel, e.g. qwen4.example.com "
                        "(default: env QWEN4_TUNNEL_DOMAIN)")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("doctor", help="check Kaggle auth, local files, launch state and endpoint health")
    s.add_argument("--acc", default=None, help="multi-account alias (default: main account)")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("status", help="show current kernel status + any events since the last status call")
    s.add_argument("--follow", "-f", action="store_true", help="keep watching")
    s.add_argument("--with-chatbot", dest="with_chatbot", action="store_true", default=False,
                   help="with --follow, also start the local chatbot UI when the endpoint is live (default off)")
    s.add_argument("--no-chatbot", dest="with_chatbot", action="store_false",
                   help="do not start the local chatbot UI")
    s.add_argument("--chatbot-port", type=int, default=7860, help="local chatbot UI port (default 7860)")
    s.add_argument("--opencode", action="store_true",
                   help="with --follow, also (re)write the OpenCode global config when the endpoint is live (default off)")
    s.add_argument("--acc", default=None, help="override account alias stored in state (default: from state file)")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("setup-opencode",
                       help="write the current serve's endpoint/key/model into the global OpenCode config")
    s.add_argument("--acc", default=None, help="multi-account alias (default: from state file)")
    s.add_argument("--context", type=int, default=204800,
                   help="context limit to declare for the model (default 204800)")
    s.add_argument("--provider", default="qwen4", help="OpenCode provider id (default: qwen4)")
    s.add_argument("--no-set-default", action="store_true",
                   help="keep the existing default model (only add the provider/model)")
    s.set_defaults(fn=cmd_setup_opencode)

    s = sub.add_parser("stop", help="terminate the GPU session")
    s.add_argument("--acc", default=None, help="override account alias stored in state (default: from state file)")
    s.set_defaults(fn=cmd_stop)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
