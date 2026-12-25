#!/usr/bin/env python3
"""Academic 300 DPI multi-experiment summary table & figure generator.

Auto-scans `outputs/runs/*/results.csv` and `outputs/eval/*/metrics_test.json`,
writing to `outputs/eval/figures/`:
- `summary_table.md` & `summary_table.csv`
- `fig1_training_curves_map.png` (300 DPI)
- `fig2_training_curves_loss.png` (300 DPI)
- `fig3_pareto_map_vs_latency.png` (300 DPI)
- `fig4_per_class_ap_comparison.png` (300 DPI)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Publication-grade styling & safe CJK fallback
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["grid.alpha"] = 0.28
plt.rcParams["grid.linestyle"] = "--"

PALETTE = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2", "#4b5563"]


def short_label(exp_name: str) -> str:
    """Create concise academic legend label from experiment folder name."""
    m = re.match(r"exp(\d+)_track_[ab]_(.+)", exp_name, re.IGNORECASE)
    if m:
        num = m.group(1)
        tail = m.group(2).replace("_", " ").upper()
        tail = tail.replace("YOLO11N", "YOLO11n").replace("YOLO11S", "YOLO11s").replace("YOLO11M", "YOLO11m")
        tail = tail.replace(" 640", " @ 640").replace(" 1024", " @ 1024")
        return f"Exp{num}: {tail}"
    return exp_name


def natural_exp_key(name: str) -> tuple[int, str]:
    m = re.search(r"exp(\d+)", name, re.IGNORECASE)
    return (int(m.group(1)) if m else 999, name.lower())


def load_training_curves(runs_dir: Path, filter_prefix: str = "exp") -> dict[str, pd.DataFrame]:
    curves: dict[str, pd.DataFrame] = {}
    if not runs_dir.exists():
        return curves
    for sub in sorted(runs_dir.iterdir(), key=lambda p: natural_exp_key(p.name)):
        if not sub.is_dir() or not sub.name.lower().startswith(filter_prefix):
            continue
        csv_p = sub / "results.csv"
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        df.columns = [c.strip() for c in df.columns]
        curves[sub.name] = df
    return curves


def load_test_metrics(eval_dir: Path, filter_prefix: str = "exp") -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    if not eval_dir.exists():
        return metrics
    for sub in sorted(eval_dir.iterdir(), key=lambda p: natural_exp_key(p.name)):
        if not sub.is_dir() or not sub.name.lower().startswith(filter_prefix):
            continue
        if sub.name.lower().endswith("_cross_domain"):
            continue
        mp = sub / "metrics_test.json"
        if not mp.exists():
            continue
        metrics[sub.name] = json.loads(mp.read_text(encoding="utf-8"))
    return metrics


def build_summary_tables(metrics_map: dict[str, dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, m in metrics_map.items():
        ov = m["overall"]
        cx = m["complexity"]
        bk = m["scale_metrics"]["buckets"]
        rows.append(
            {
                "Experiment": name,
                "Label": short_label(name),
                "ImgSz": int(m["imgsz"]),
                "Params (M)": round(float(cx["params_m"]), 3),
                "GFLOPs": round(float(cx["gflops"]), 2),
                "Infer (ms/img)": round(float(cx["inference_ms"]), 2),
                "FPS": round(float(cx["fps_infer"]), 1),
                "Precision": round(float(ov["precision"]), 4),
                "Recall": round(float(ov["recall"]), 4),
                "F1": round(float(ov["f1"]), 4),
                "mAP@0.5": round(float(ov["map50"]), 4),
                "mAP@0.5:0.95": round(float(ov["map50_95"]), 4),
                "Small AP@0.5 (Macro)": round(float(bk["small"]["ap50_macro"]), 4),
                "Small AP@0.5 (Micro)": round(float(bk["small"]["ap50_micro"]), 4),
                "Medium AP@0.5 (Macro)": round(float(bk["medium"]["ap50_macro"]), 4),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary_table.csv", index=False, encoding="utf-8")

    md_lines = [
        "# Track A 测试集实验对比总表（真实评估产物自动汇总）",
        "",
        "| Experiment | ImgSz | Params (M) | GFLOPs | Infer (ms) | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Small AP@0.5 (Macro) | Small AP@0.5 (Micro) | Medium AP@0.5 (Macro) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['Label']}` | {r['ImgSz']} | {r['Params (M)']:.3f} | {r['GFLOPs']:.2f} | "
            f"{r['Infer (ms/img)']:.2f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['F1']:.4f} | "
            f"{r['mAP@0.5']:.4f} | **{r['mAP@0.5:0.95']:.4f}** | {r['Small AP@0.5 (Macro)']:.4f} | "
            f"{r['Small AP@0.5 (Micro)']:.4f} | {r['Medium AP@0.5 (Macro)']:.4f} |"
        )
    md_lines.append("")
    (out_dir / "summary_table.md").write_text("\n".join(md_lines), encoding="utf-8")
    return df


def plot_fig1_map_curves(curves: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    panels = [
        ("metrics/mAP50-95(B)", "Validation mAP@0.5:0.95", "mAP@0.5:0.95"),
        ("metrics/mAP50(B)", "Validation mAP@0.5", "mAP@0.5"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for idx, (exp_name, df) in enumerate(curves.items()):
            if col not in df.columns:
                continue
            color = PALETTE[idx % len(PALETTE)]
            epochs = df["epoch"].to_numpy()
            vals = df[col].to_numpy()
            lbl = short_label(exp_name)
            ax.plot(epochs, vals, color=color, linewidth=1.8, alpha=0.92, label=lbl)
            best_i = int(np.argmax(vals))
            ax.scatter([epochs[best_i]], [vals[best_i]], color=color, s=36, zorder=5, edgecolor="white", linewidth=0.7)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True)
        if col == "metrics/mAP50(B)":
            ax.set_ylim(bottom=max(0.3, float(min(df[col].min() for df in curves.values() if col in df)) - 0.05), top=1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, max(1, len(labels))),
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Training Convergence Comparison — Validation mAP Curves", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_loss_curves(curves: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    panels = [
        ("train/box_loss", "Train Box Loss", "Box Loss"),
        ("val/box_loss", "Validation Box Loss", "Box Loss"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for idx, (exp_name, df) in enumerate(curves.items()):
            if col not in df.columns:
                continue
            color = PALETTE[idx % len(PALETTE)]
            ax.plot(df["epoch"].to_numpy(), df[col].to_numpy(), color=color, linewidth=1.75, alpha=0.9, label=short_label(exp_name))
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, max(1, len(labels))),
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Training & Validation Box Loss Stability Curves", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pareto(metrics_map: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    points: list[tuple[float, float, float, str, str]] = []
    for idx, (exp_name, m) in enumerate(metrics_map.items()):
        lat = float(m["complexity"]["inference_ms"])
        map_val = float(m["overall"]["map50_95"])
        params_m = float(m["complexity"]["params_m"])
        points.append((lat, map_val, params_m, short_label(exp_name), PALETTE[idx % len(PALETTE)]))

    # Compute Pareto frontier (lower latency, higher mAP)
    pts_sorted = sorted(points, key=lambda x: x[0])
    frontier_x, frontier_y = [], []
    best_y = -1.0
    for lat, y, _, _, _ in pts_sorted:
        if y > best_y:
            frontier_x.append(lat)
            frontier_y.append(y)
            best_y = y
    if len(frontier_x) >= 2:
        ax.plot(frontier_x, frontier_y, linestyle="--", color="#64748b", linewidth=1.4, label="Pareto Frontier", zorder=2)

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_span = max(xs) - min(xs) if len(xs) > 1 else 1.0
    y_span = max(ys) - min(ys) if len(ys) > 1 else 0.02

    # Offset rules to avoid overlapping annotations
    offsets = [(10, 12), (10, -24), (-14, -26), (-18, 14), (10, 10)]
    for idx, (lat, map_val, params_m, lbl, color) in enumerate(points):
        bubble_size = max(140.0, params_m * 38.0)
        ax.scatter([lat], [map_val], s=bubble_size, color=color, alpha=0.80, edgecolor="white", linewidth=1.6, zorder=4)
        dx, dy = offsets[idx % len(offsets)]
        ha = "left" if dx >= 0 else "right"
        if lat > min(xs) + 0.72 * x_span and dx > 0:
            dx = -14
            ha = "right"
        ax.annotate(
            f"{lbl}\n({params_m:.2f}M, mAP={map_val:.4f})",
            xy=(lat, map_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.8,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
            zorder=5,
        )

    ax.set_xlim(min(xs) - max(0.8, 0.22 * x_span), max(xs) + max(0.9, 0.24 * x_span))
    ax.set_ylim(min(ys) - max(0.008, 0.35 * y_span), max(ys) + max(0.009, 0.35 * y_span))
    ax.set_xlabel("GPU Inference Latency (ms / image, lower is faster)", fontsize=10.8, fontweight="bold")
    ax.set_ylabel("Test mAP@0.5:0.95 (higher is better)", fontsize=10.8, fontweight="bold")
    ax.set_title("Accuracy vs. Latency Trade-off (Bubble Area ∝ Params)", fontsize=12.8, fontweight="bold", pad=12)
    ax.grid(True)
    if len(frontier_x) >= 2:
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_per_class_comparison(
    exp_a: dict[str, Any],
    exp_b: dict[str, Any],
    label_a: str,
    label_b: str,
    out_path: Path,
) -> None:
    map_a = {r["class_name"]: float(r["ap50_95"]) for r in exp_a["per_class"]}
    map_b = {r["class_name"]: float(r["ap50_95"]) for r in exp_b["per_class"]}
    classes_sorted = sorted(map_a.keys(), key=lambda c: map_a[c])  # weakest on bottom/top

    y = np.arange(len(classes_sorted))
    h = 0.37
    vals_a = np.array([map_a[c] for c in classes_sorted])
    vals_b = np.array([map_b[c] for c in classes_sorted])
    deltas = vals_b - vals_a

    fig, ax = plt.subplots(figsize=(10.8, 8.2))
    ax.barh(y - h / 2, vals_a, height=h, color="#64748b", alpha=0.88, label=label_a)
    ax.barh(y + h / 2, vals_b, height=h, color="#2563eb", alpha=0.92, label=label_b)

    for i, (va, vb, d) in enumerate(zip(vals_a, vals_b, deltas)):
        x_pos = max(va, vb) + 0.008
        d_color = "#059669" if d >= 0 else "#dc2626"
        ax.text(x_pos, y[i], f"{d:+.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color=d_color)

    ax.set_yticks(y)
    ax.set_yticklabels(classes_sorted, fontsize=9.5)
    ax.set_xlim(min(0.45, float(min(vals_a.min(), vals_b.min())) - 0.05), 1.03)
    ax.set_xlabel("Test AP@0.5:0.95", fontsize=11, fontweight="bold")
    ax.set_title("Per-Class AP@0.5:0.95 Comparison (640 vs. 1024 High-Resolution)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate summary tables and 300 DPI thesis figures.")
    parser.add_argument("--runs-dir", type=str, default="outputs/runs")
    parser.add_argument("--eval-dir", type=str, default="outputs/eval")
    parser.add_argument("--out-dir", type=str, default="outputs/eval/figures")
    parser.add_argument("--prefix", type=str, default="exp", help="Filter runs/eval folders by prefix.")
    args = parser.parse_args()

    runs_dir = PROJECT_ROOT / args.runs_dir
    eval_dir = PROJECT_ROOT / args.eval_dir
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    curves = load_training_curves(runs_dir, filter_prefix=args.prefix)
    metrics_map = load_test_metrics(eval_dir, filter_prefix=args.prefix)

    print(f"[PLOT] Found {len(curves)} training curves: {list(curves.keys())}")
    print(f"[PLOT] Found {len(metrics_map)} test metrics : {list(metrics_map.keys())}")

    if metrics_map:
        build_summary_tables(metrics_map, out_dir)
        print(f"  - Saved summary_table.md & summary_table.csv")

    if curves:
        plot_fig1_map_curves(curves, out_dir / "fig1_training_curves_map.png")
        plot_fig2_loss_curves(curves, out_dir / "fig2_training_curves_loss.png")
        print(f"  - Saved fig1_training_curves_map.png & fig2_training_curves_loss.png (300 DPI)")

    if metrics_map:
        plot_fig3_pareto(metrics_map, out_dir / "fig3_pareto_map_vs_latency.png")
        print(f"  - Saved fig3_pareto_map_vs_latency.png (300 DPI)")

        # Pick Exp02 vs Exp04 if available, otherwise first vs last
        keys = list(metrics_map.keys())
        k_base = next((k for k in keys if "exp02" in k.lower()), keys[0])
        k_hi = next((k for k in keys if "exp04" in k.lower()), keys[-1])
        if k_base != k_hi:
            plot_fig4_per_class_comparison(
                metrics_map[k_base],
                metrics_map[k_hi],
                short_label(k_base),
                short_label(k_hi),
                out_dir / "fig4_per_class_ap_comparison.png",
            )
            print(f"  - Saved fig4_per_class_ap_comparison.png ({k_base} vs {k_hi}, 300 DPI)")

    print(f"[DONE] All figures & tables written to: {out_dir.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
