from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_FILES = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")) + [ROOT / "launch.py"]
for _extra_dir in ("kernel", "tools"):
    if (ROOT / _extra_dir).exists():
        PY_FILES += list((ROOT / _extra_dir).glob("*.py"))
for path in PY_FILES:
    if path.exists():
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
    data = json.loads(notebook.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4, notebook
    for cell in data["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell.get("source", []))
            # Ignore IPython magics and shell lines for syntax validation.
            lines = [line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))]
            ast.parse("\n".join(lines), filename=f"{notebook.name}-cell")
print("Project Python syntax and notebook structure look valid.")
