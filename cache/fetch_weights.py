#!/usr/bin/env python3
"""Download one open-weights GGUF file from Hugging Face into the kernel
working dir, optionally splitting it into <=8 GiB chunks (Kaggle kernel
output is capped ~20 GB), and write a manifest.json next to the payload.

Run on Kaggle via kaggle-multi-account wrap/push (one kernel per file per
account, many accounts in parallel). ASCII only. Args after `--` when wrapped:
  --repo <hf repo> --file <path in repo> --out {working} [--chunk-gib 8] [--no-hash]
"""
import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", required=True, help="output dir (wrap placeholder {working})")
    ap.add_argument("--chunk-gib", type=float, default=8.0)
    ap.add_argument("--split-above-gib", type=float, default=17.5,
                    help="split payloads larger than this (kernel output cap ~20 GB, keep margin for log/manifest)")
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.file).name
    target = out / name
    t0 = time.time()

    # Download into /tmp scratch first: splitting a >18 GiB file in-place in
    # /kaggle/working momentarily doubles usage and blows the ~20 GB output cap.
    dl_dir = Path("/tmp/qwen4-cache-dl")
    dl_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download
    local = None
    for attempt in range(3):
        try:
            local = Path(hf_hub_download(repo_id=args.repo, filename=args.file, local_dir=str(dl_dir)))
            break
        except Exception as e:
            print(f"HF download attempt {attempt + 1} failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(30 * (attempt + 1))
    if local is None:
        # Direct resolve-URL fallback (HEAD-based hub calls failed repeatedly
        # for some repos from Kaggle egress; a plain GET download works).
        url = f"https://huggingface.co/{args.repo}/resolve/main/{args.file}"
        print(f"Direct resolve download: {url}", flush=True)
        dest = dl_dir / Path(args.file).name
        req = urllib.request.Request(url, headers={"User-Agent": "qwen4-cache/1.0"})
        with urllib.request.urlopen(req, timeout=1800) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, 8 * 1024 * 1024)
        local = dest
    size = local.stat().st_size
    print(f"DOWNLOADED repo={args.repo} file={args.file} bytes={size} secs={time.time()-t0:.0f}", flush=True)

    manifest = {"repo": args.repo, "file": args.file, "size_bytes": size,
                "created_utc": datetime.now(timezone.utc).isoformat(), "chunks": []}
    if not args.no_hash:
        manifest["sha256"] = sha256_of(local)
        print("HASHED sha256=" + manifest["sha256"], flush=True)

    if size / 1024**3 > args.split_above_gib:
        chunk_bytes = int(args.chunk_gib * 1024**3)
        idx = 0
        with open(local, "rb") as src:
            while True:
                part = out / f"{name}.part{idx:03d}"
                h = hashlib.sha256() if not args.no_hash else None
                written = 0
                with open(part, "wb") as dst:
                    while written < chunk_bytes:
                        block = src.read(min(8 * 1024 * 1024, chunk_bytes - written))
                        if not block:
                            break
                        dst.write(block)
                        written += len(block)
                        if h is not None:
                            h.update(block)
                entry = {"name": part.name, "size_bytes": written}
                if h is not None:
                    entry["sha256"] = h.hexdigest()
                manifest["chunks"].append(entry)
                print(f"CHUNK {part.name} bytes={written}", flush=True)
                idx += 1
                if written < chunk_bytes:
                    break
        local.unlink()
        manifest["stored_as"] = "chunks"
    else:
        manifest["stored_as"] = "single"
        manifest["chunks"] = [{"name": name, "size_bytes": size,
                                **({"sha256": manifest["sha256"]} if not args.no_hash else {})}]
        shutil.move(str(local), str(out / name))  # /tmp scratch -> working output (stays on Kaggle)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("MANIFEST " + json.dumps({k: manifest[k] for k in ("repo", "file", "size_bytes", "stored_as")}), flush=True)
    print(f"DONE secs={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
