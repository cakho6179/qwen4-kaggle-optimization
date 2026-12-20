# Contributing

Contributions are welcome — especially reproducible benchmark measurements on Turing/Ampere GPUs, reliability improvements, and clean open-source documentation.

## Ground Rules

1. **Evidence over claims:** Every speed or quality claim must come with the exact hardware, `llama.cpp` tag/commit, weight profile, flags, repeat count `n`, and raw JSON output from `scripts/measure_endpoint.py` / `scripts/eval_niah.py`. Synthetic simulations and microbenchmarks must stay clearly labelled as such.
2. **Never commit secrets or large artifacts:** Do not commit `kaggle.json`, `access_token`, `KGAT_*` / `sk-*` tokens, live tunnel URLs, personal usernames, logs, or GGUF weights.
3. **Pure ASCII in Kaggle kernels:** Files wrapped/pushed to Kaggle (`kernel/serve_qwen4.py`, `opt/microbench_kernel.py`, `fork/*.py`, `cache/fetch_weights.py`) must remain pure ASCII to avoid Windows/Kaggle encoding failures.

## Development Setup

```bash
pip install -e ".[dev]"
python scripts/validate_project.py
pytest -q
ruff check src tests scripts chatbot tools launch.py kernel/serve_qwen4.py
```

## Keeping Generated Artifacts in Sync

- `src/qwen4kaggle/profiles.py`, `launch.py`, and `kernel/serve_qwen4.py` mirror `MODEL_PROFILES`; `tests/test_profiles.py` and `tests/test_platform.py` fail on any field-level drift.
- After editing `kernel/serve_qwen4.py`, regenerate the serve notebook:
  ```bash
  python tools/pack_notebook.py
  ```
- Regenerate architecture & benchmark visuals:
  ```bash
  python scripts/plot_benchmarks.py --out-dir assets
  ```
