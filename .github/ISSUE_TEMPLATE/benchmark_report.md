---
name: Benchmark Report
about: Submit a measured A/B throughput, cold-start, or NIAH result
labels: benchmark
---

## Configuration
- Hardware / Accelerator (e.g. `2x Tesla T4 16GB`, driver version):
- `llama.cpp` tag or commit SHA:
- Weight profile + PLE sidecar:
- Context / KV type / split mode / spec type / MTP depth / batch / ubatch:

## Measurements
- Warm-up count & timed repeats (`n`):
- Streaming TPS (p50, min, max):
- Server `predicted_per_second` / `prompt_per_second`:
- TTFT (p50, p95) & TPOT (p50):
- NIAH pass rate (if evaluated):

## Reproducibility Command & Raw JSON
(Attach sanitized JSON output from `scripts/measure_endpoint.py` or `scripts/eval_niah.py`.)
