from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd


def markdown_table(rows, columns: list[str] | None = None) -> str:
    """Render records (or a DataFrame) as a GitHub markdown table.

    Replaces DataFrame.to_markdown(), which needs the optional ``tabulate``
    package that is not in requirements-kaggle.txt.
    """
    if isinstance(rows, pd.DataFrame):
        columns = columns or list(rows.columns)
        records = rows.to_dict("records")
    else:
        records = list(rows)
        columns = columns or (list(records[0].keys()) if records else [])
    if not columns:
        return ""

    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")

    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for record in records:
        lines.append("| " + " | ".join(cell(record.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def _add_iqr(by_group: pd.DataFrame, grouped_series, group_col: str = "config_name") -> pd.DataFrame:
    iqr = (grouped_series.quantile(0.75) - grouped_series.quantile(0.25)).rename("iqr").reset_index()
    return by_group.merge(iqr, on=group_col, how="left")


def summarize_runtime(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    numeric = [c for c in ["ttft_s", "wall_time_s", "completion_tokens", "decode_tokens_per_s", "peak_gpu0_memory_mib", "peak_gpu1_memory_mib", "peak_server_rss_gib"] if c in df]
    group_cols = [c for c in ["config_name", "split_mode", "flash_attention", "context_size", "mtp_depth", "batch_size", "ubatch_size", "kv_type", "use_mtp", "status"] if c in df]
    if "status" in df.columns:
        df = df[df["status"] == "ok"]
    if df.empty:
        return df
    summary = df.groupby(group_cols, dropna=False)[numeric].agg(["median", "min", "max"]).reset_index()
    if "config_name" in group_cols and "decode_tokens_per_s" in numeric:
        grouped = df.groupby("config_name", dropna=False)["decode_tokens_per_s"]
        iqr = (grouped.quantile(0.75) - grouped.quantile(0.25)).rename(("decode_tokens_per_s", "iqr")).reset_index()
        summary = summary.merge(iqr, on="config_name", how="left")
    return summary


def write_report(rows: list[dict[str, Any]], output_dir: str | Path, *, environment: dict[str, Any] | None = None, model_manifest: dict[str, Any] | None = None) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = output_dir / "runtime_benchmark.csv"
    df.to_csv(csv_path, index=False)

    if not df.empty and "status" in df.columns:
        good = df[df["status"] == "ok"].copy()
    else:
        good = df.copy()
    if not good.empty and "decode_tokens_per_s" in good:
        grouped = good.groupby("config_name", dropna=False)["decode_tokens_per_s"]
        by_cfg = grouped.agg(["median", "min", "max", "count"]).reset_index()
        by_cfg = _add_iqr(by_cfg, grouped)
        by_cfg = by_cfg.sort_values("median", ascending=False)
    else:
        by_cfg = pd.DataFrame()
    success_mask = df["status"].eq("ok") if (not df.empty and "status" in df.columns) else pd.Series([True] * len(df), index=df.index)
    summary = {
        "n_rows": len(df),
        "n_successful": int(success_mask.sum()) if not df.empty else 0,
        "best_config": by_cfg.iloc[0].to_dict() if not by_cfg.empty else None,
        "environment": environment or {},
        "model_manifest": model_manifest or {},
    }
    (output_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    lines = ["# Qwen4 Kaggle benchmark report", "", f"- Benchmark rows: **{len(df)}**", f"- Successful rows: **{summary['n_successful']}**", ""]
    if not by_cfg.empty:
        lines += ["## Throughput by configuration", "", markdown_table(by_cfg), ""]
        lines += ["## Best measured configuration", "", f"`{summary['best_config']['config_name']}` — median {summary['best_config']['median']:.3f} tokens/s across {int(summary['best_config']['count'])} run(s).", ""]
    else:
        lines += ["No successful benchmark rows were available. Inspect `llama_server_*.log` and the status/error columns in the CSV.", ""]
    lines += ["## Interpretation notes", "", "- TPS is based on server-reported or `/tokenize`-reported completion token counts where possible.", "- If token counting is unavailable, the notebook marks the count as approximate; do not compare approximate and exact runs as if they were equivalent.", "- Compare only runs with the same GGUF files, prompt, output length, and resource limits.", "- Synthetic PLE cache simulation is not evidence of actual model PLE locality.", ""]
    report_path = output_dir / "benchmark_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    if not by_cfg.empty:
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 5))
            plt.bar(by_cfg["config_name"].astype(str), by_cfg["median"])
            plt.ylabel("Median decode tokens/s")
            plt.xlabel("Configuration")
            plt.title("Qwen4 T4x2 — decode throughput")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            plt.savefig(output_dir / "decode_tps_by_config.png", dpi=160)
            plt.close()
        except Exception as exc:
            print(f"Could not create plot: {exc}")
    return report_path
