"""Export 3-version comparison JSON, CSV scoreboard, and matplotlib evaluation charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_comparison_reports(summary: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write `comparison_summary.json`, `comparison_table.csv`, and comparison PNG plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    json_path = output_dir / "comparison_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts["summary_json"] = json_path

    rows: list[dict[str, Any]] = []
    for m in summary.get("models", []):
        bm = m["counting"]["best_metrics"]
        rows.append(
            {
                "Rank": m.get("pm_rank"),
                "Model": m["display_name"],
                "Key": m["model_key"],
                "PM_Score": m.get("pm_score"),
                "mAP50": m["detection"]["map50"],
                "mAP50_95": m["detection"]["map50_95"],
                "Precision": m["detection"]["precision"],
                "Recall": m["detection"]["recall"],
                "Best_Conf": m["counting"]["best_count_conf"],
                "Hailo_INT8_Conf": m["counting"]["recommended_hailo_int8_conf"],
                "Count_MAE": bm["mae"],
                "Count_RMSE": bm["rmse"],
                "Mean_Bias": bm["mean_bias"],
                "Exact_Match_%": bm["exact_match_pct"],
                "Within_Tol_%": bm["within_tol_pct"],
                "Good_MAE": bm["good_mae"],
                "Bad_MAE": bm["bad_mae"],
                "Size_MB": m["performance"]["model_size_mb"],
                "Latency_ms": m["performance"]["avg_latency_ms"],
                "FPS": m["performance"]["estimated_fps"],
            }
        )

    csv_path = output_dir / "comparison_table.csv"
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    artifacts["comparison_csv"] = csv_path

    exp_id = str(summary.get("experiment_id") or "").strip()
    if exp_id:
        named_csv = output_dir / f"atflower_benchmark_{exp_id}.csv"
        df.to_csv(named_csv, index=False)
        artifacts["named_comparison_csv"] = named_csv

    if rows:
        chart_path = _plot_mae_and_scoreboard(summary, output_dir)
        if chart_path is not None:
            artifacts["comparison_chart"] = chart_path
            if exp_id:
                named_chart = output_dir / f"atflower_benchmark_{exp_id}.png"
                named_chart.write_bytes(chart_path.read_bytes())
                artifacts["named_comparison_chart"] = named_chart

    return artifacts


def _plot_mae_and_scoreboard(summary: dict[str, Any], output_dir: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    models = summary.get("models", [])
    if not models:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)

    # Panel 1: MAE vs Confidence Threshold Sweep
    ax1 = axes[0]
    for m in models:
        sweep = m["counting"]["sweep"]
        xs = [s["conf_threshold"] for s in sweep]
        ys = [s["mae"] for s in sweep]
        ax1.plot(xs, ys, marker="o", linewidth=2, label=f"{m['model_key']} (best={m['counting']['best_count_conf']})")
    ax1.set_title("Flower Count MAE vs Confidence Threshold")
    ax1.set_xlabel("Confidence Threshold")
    ax1.set_ylabel("Count MAE (Lower is Better)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Panel 2: mAP50-95 vs Exact Count Match %
    ax2 = axes[1]
    labels = [m["model_key"] for m in models]
    map_vals = [m["detection"]["map50_95"] * 100.0 for m in models]
    exact_vals = [m["counting"]["best_metrics"]["exact_match_pct"] for m in models]
    x = range(len(labels))
    width = 0.35
    ax2.bar([i - width / 2 for i in x], map_vals, width, label="mAP@0.5:0.95 (%)")
    ax2.bar([i + width / 2 for i in x], exact_vals, width, label="Exact Count Match (%)")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 105)
    ax2.set_title("3-Version Detection vs Exact Flower Count")
    ax2.set_ylabel("Score (%)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    fig.suptitle(f"ATFlower Benchmark — {summary.get('experiment_id', '')}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = output_dir / "comparison_charts.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
