## Summary
- What changed and why.

## Checklist
- [ ] `pytest -q` passes
- [ ] `python scripts/validate_project.py` passes
- [ ] `ruff check src tests scripts chatbot tools launch.py kernel/serve_qwen4.py` passes
- [ ] If `kernel/serve_qwen4.py` changed, regenerated `notebooks/Qwen4_Kaggle_Serve_API.ipynb` via `python tools/pack_notebook.py`
- [ ] No secrets, tokens, API keys, personal usernames, or local absolute paths committed
- [ ] Any new performance claim cites exact hardware, flags, and measured JSON/log output
