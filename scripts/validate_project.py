from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PY_FILES: list[Path] = (
    list((ROOT / "src").rglob("*.py"))
    + list((ROOT / "scripts").glob("*.py"))
    + [ROOT / "launch.py"]
)
for _extra_dir in ("kernel", "tools", "chatbot", "cache"):
    d = ROOT / _extra_dir
    if d.exists():
        PY_FILES += list(d.glob("*.py"))
if (ROOT / "opt").exists():
    PY_FILES += list((ROOT / "opt").rglob("*.py"))
if (ROOT / "fork").exists():
    # Validate top-level fork kernel scripts only; never walk fork/llama.cpp/.
    PY_FILES += list((ROOT / "fork").glob("*.py"))

for path in sorted(set(PY_FILES)):
    if path.exists():
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

ASCII_KERNELS = [
    ROOT / "kernel" / "serve_qwen4.py",
    ROOT / "opt" / "microbench_kernel.py",
    ROOT / "fork" / "ab_bench_kernel.py",
    ROOT / "cache" / "fetch_weights.py",
]
for kpath in ASCII_KERNELS:
    if not kpath.exists():
        continue
    raw = kpath.read_bytes()
    non_ascii = [b for b in raw if b > 127]
    if non_ascii:
        raise ValueError(f"{kpath} contains {len(non_ascii)} non-ASCII byte(s); Kaggle wrappers require pure ASCII.")

for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
    data = json.loads(notebook.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4, notebook
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell.get("source", []))
            # Ignore IPython magics and shell lines for syntax validation.
            lines = [line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))]
            ast.parse("\n".join(lines), filename=f"{notebook.name}-cell")

print("Project Python syntax, ASCII kernel purity, and notebook structure look valid.")
