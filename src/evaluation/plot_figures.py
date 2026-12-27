#!/usr/bin/env python3
"""Academic 300 DPI multi-experiment summary table & figure generator.

Auto-scans `outputs/runs/*/results.csv` and `outputs/eval/*/metrics_test.json`,
writing to `outputs/eval/figures/`:
- `summary_table.md` & `summary_table.csv` (Track A)
- `fig1_training_curves_map.png` (300 DPI, Track A only: Exp01~Exp06)
- `fig2_training_curves_loss.png` (300 DPI, Track A only: Exp01~Exp06)
- `fig3_pareto_map_vs_latency.png` (300 DPI, Track A)
- `fig4_per_class_ap_comparison.png` (300 DPI, Track A 640 vs 1024)
- `fig5_cross_domain_comparison.png` (300 DPI, Track B Exp07a vs Exp07b)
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

# Publication-grade styling & CJK fonts (Windows prioritizes Microsoft YaHei / SimHei)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["grid.alpha"] = 0.28
plt.rcParams["grid.linestyle"] = "--"

PALETTE = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2", "#4b5563"]

TRACK_A_CN_MAP: dict[str, str] = {
    "Resistor": "电阻 (Resistor)",
    "Inductor": "电感 (Inductor)",
    "Capacitor": "电容 (Capacitor)",
    "GND": "接地 (GND)",
    "Wire Crossover": "导线跨接 (Crossover)",
    "V-DC": "直流电压源 (V-DC)",
    "Diode": "二极管 (Diode)",
    "I-DC": "直流电流源 (I-DC)",
    "Op-Amp": "运算放大器 (Op-Amp)",
    "V-DC (one port)": "单端直流电源 (V-DC 1P)",
    "BJT-NPN": "NPN三极管 (BJT-NPN)",
    "V-AC": "交流电压源 (V-AC)",
    "Zener Diode": "稳压二极管 (Zener)",
    "BJT-PNP": "PNP三极管 (BJT-PNP)",
    "I-AC": "交流电流源 (I-AC)",
    "MOSFET-N": "N沟道MOSFET",
    "MOSFET-P": "P沟道MOSFET",
}

TRACK_B_CN_MAP: dict[str, str] = {
    "resistor": "电阻",
    "capacitor": "电容",
    "inductor": "电感",
    "diode": "二极管",
    "transistor": "晶体管",
    "gnd": "接地",
    "crossover": "导线跨接",
    "voltage_source": "电压源",
    "opamp": "运算放大器",
}


def cn_exp_label(exp_name: str) -> str:
    """Return concise Chinese legend label for Track A experiments."""
    low = exp_name.lower()
    mapping = {
        "exp01_track_a_yolo11n_640": "YOLO11n (640)",
        "exp02_track_a_yolo11s_640": "YOLO11s (640 基准)",
        "exp03_track_a_yolo11m_640": "YOLO11m (640)",
        "exp04_track_a_yolo11s_1024": "YOLO11s (1024 高分辨率)",
        "exp05_track_a_yolo11s_1024_handdrawn_aug": "YOLO11s (1024+旋转增强)",
        "exp06_track_a_yolo11s_p2_1024": "YOLO11s-P2 (1024)",
    }
    if low in mapping:
        return mapping[low]
    return short_label(exp_name)


def short_label(exp_name: str) -> str:
    """Create concise academic legend label from experiment folder name."""
    m = re.match(r"exp(\d+)_track_[ab]_(.+)", exp_name, re.IGNORECASE)
    if m:
        num = m.group(1)
        tail = m.group(2).replace("_", " ").upper()
        tail = (
            tail.replace("YOLO11N", "YOLO11n")
            .replace("YOLO11S", "YOLO11s")
            .replace("YOLO11M", "YOLO11m")
            .replace("HANDDRAWN AUG", "+ Aug")
            .replace("SHADOW CLEAN", "+ Shadow-Clean")
        )
        tail = tail.replace("YOLO11s P2", "YOLO11s-P2")
        tail = tail.replace(" 640", " @ 640").replace(" 1024", " @ 1024")
        tail = re.sub(r"\s+", " ", tail).strip()
        return f"Exp{num}: {tail}"
    return exp_name


def is_track_b_exp(name: str) -> bool:
    low = name.lower()
    return ("track_b" in low) or low.startswith("exp07")


def natural_exp_key(name: str) -> tuple[int, str]:
    m = re.search(r"exp(\d+)", name, re.IGNORECASE)
    return (int(m.group(1)) if m else 999, name.lower())


def load_training_curves(
    runs_dir: Path,
    filter_prefix: str = "exp",
    track_a_only: bool = True,
) -> dict[str, pd.DataFrame]:
    curves: dict[str, pd.DataFrame] = {}
    if not runs_dir.exists():
        return curves
    for sub in sorted(runs_dir.iterdir(), key=lambda p: natural_exp_key(p.name)):
        if not sub.is_dir() or not sub.name.lower().startswith(filter_prefix):
            continue
        if track_a_only and is_track_b_exp(sub.name):
            continue
        csv_p = sub / "results.csv"
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        df.columns = [c.strip() for c in df.columns]
        curves[sub.name] = df
    return curves


def load_test_metrics(
    eval_dir: Path,
    filter_prefix: str = "exp",
    track_a_only: bool = True,
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    if not eval_dir.exists():
        return metrics
    for sub in sorted(eval_dir.iterdir(), key=lambda p: natural_exp_key(p.name)):
        if not sub.is_dir() or not sub.name.lower().startswith(filter_prefix):
            continue
        if sub.name.lower().endswith("_cross_domain"):
            continue
        if track_a_only and is_track_b_exp(sub.name):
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
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    panels = [
        ("metrics/mAP50-95(B)", "验证集 mAP@0.5:0.95", "mAP@0.5:0.95"),
        ("metrics/mAP50(B)", "验证集 mAP@0.5", "mAP@0.5"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for idx, (exp_name, df) in enumerate(curves.items()):
            if col not in df.columns:
                continue
            color = PALETTE[idx % len(PALETTE)]
            epochs = df["epoch"].to_numpy()
            vals = df[col].to_numpy()
            lbl = cn_exp_label(exp_name)
            ax.plot(epochs, vals, color=color, linewidth=1.8, alpha=0.92, label=lbl)
            best_i = int(np.argmax(vals))
            ax.scatter([epochs[best_i]], [vals[best_i]], color=color, s=36, zorder=5, edgecolor="white", linewidth=0.7)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True)
        if col == "metrics/mAP50(B)":
            ax.set_ylim(bottom=max(0.3, float(min(df[col].min() for df in curves.values() if col in df)) - 0.05), top=1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = 3 if len(labels) >= 5 else min(4, max(1, len(labels)))
    bottom_pad = 0.12 if len(labels) > 4 else 0.08
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=9.4,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("单库 17 类实验验证集检测精度收敛曲线", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, bottom_pad, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_loss_curves(curves: dict[str, pd.DataFrame], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    panels = [
        ("train/box_loss", "训练集边界框损失", "边界框回归损失 (Box Loss)"),
        ("val/box_loss", "验证集边界框损失", "边界框回归损失 (Box Loss)"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for idx, (exp_name, df) in enumerate(curves.items()):
            if col not in df.columns:
                continue
            color = PALETTE[idx % len(PALETTE)]
            ax.plot(df["epoch"].to_numpy(), df[col].to_numpy(), color=color, linewidth=1.75, alpha=0.9, label=cn_exp_label(exp_name))
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = 3 if len(labels) >= 5 else min(4, max(1, len(labels)))
    bottom_pad = 0.12 if len(labels) > 4 else 0.08
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=9.4,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("单库 17 类实验边界框回归损失收敛曲线", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, bottom_pad, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pareto(metrics_map: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 6.2))
    points: list[tuple[str, float, float, float, str, str]] = []
    for idx, (exp_name, m) in enumerate(metrics_map.items()):
        lat = float(m["complexity"]["inference_ms"])
        map_val = float(m["overall"]["map50_95"])
        params_m = float(m["complexity"]["params_m"])
        points.append((exp_name, lat, map_val, params_m, cn_exp_label(exp_name), PALETTE[idx % len(PALETTE)]))

    # Compute Pareto frontier (lower latency, higher mAP)
    pts_sorted = sorted(points, key=lambda x: x[1])
    frontier_x, frontier_y = [], []
    best_y = -1.0
    for _, lat, y, _, _, _ in pts_sorted:
        if y > best_y:
            frontier_x.append(lat)
            frontier_y.append(y)
            best_y = y
    if len(frontier_x) >= 2:
        ax.plot(frontier_x, frontier_y, linestyle="--", color="#64748b", linewidth=1.5, label="帕累托最优前沿", zorder=2)

    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    x_span = max(xs) - min(xs) if len(xs) > 1 else 1.0
    y_span = max(ys) - min(ys) if len(ys) > 1 else 0.02

    # Carefully tuned offsets + subtle leader lines so no annotations collide
    manual_offsets = {
        "exp01": (-16, 36, "right"),
        "exp02": (18, -32, "left"),
        "exp03": (-18, 28, "right"),
        "exp04": (8, 32, "center"),
        "exp05": (14, -30, "left"),
        "exp06": (-18, 34, "right"),
    }
    fallback_offsets = [(16, 26, "left"), (16, -28, "left"), (-16, 26, "right"), (-16, -26, "right")]

    for idx, (exp_name, lat, map_val, params_m, lbl, color) in enumerate(points):
        bubble_size = max(145.0, params_m * 38.0)
        ax.scatter([lat], [map_val], s=bubble_size, color=color, alpha=0.82, edgecolor="white", linewidth=1.6, zorder=4)
        low = exp_name.lower()
        dx, dy, ha = fallback_offsets[idx % len(fallback_offsets)]
        for prefix, cfg in manual_offsets.items():
            if low.startswith(prefix):
                dx, dy, ha = cfg
                break
        ax.annotate(
            f"{lbl}\n({params_m:.2f}M，mAP={map_val:.4f})",
            xy=(lat, map_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.9, shrinkA=0, shrinkB=5),
            zorder=5,
        )

    ax.set_xlim(min(xs) - max(3.6, 0.32 * x_span), max(xs) + max(1.8, 0.22 * x_span))
    ax.set_ylim(min(ys) - max(0.008, 0.36 * y_span), max(ys) + max(0.011, 0.44 * y_span))
    ax.set_xlabel("GPU 单图推理延迟 (ms，越低越快)", fontsize=11, fontweight="bold")
    ax.set_ylabel("测试集 mAP@0.5:0.95（越高越好）", fontsize=11, fontweight="bold")
    ax.set_title("模型检测精度与推理延迟权衡对比（气泡面积正比于参数量）", fontsize=12.8, fontweight="bold", pad=12)
    ax.grid(True)
    if len(frontier_x) >= 2:
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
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
    classes_sorted = sorted(map_a.keys(), key=lambda c: map_a[c])  # weakest on bottom

    y = np.arange(len(classes_sorted))
    h = 0.37
    vals_a = np.array([map_a[c] for c in classes_sorted])
    vals_b = np.array([map_b[c] for c in classes_sorted])
    deltas = vals_b - vals_a
    ylabels = [TRACK_A_CN_MAP.get(c, c) for c in classes_sorted]

    fig, ax = plt.subplots(figsize=(11.2, 8.4))
    ax.barh(y - h / 2, vals_a, height=h, color="#64748b", alpha=0.88, label=label_a)
    ax.barh(y + h / 2, vals_b, height=h, color="#2563eb", alpha=0.92, label=label_b)

    for i, (va, vb, d) in enumerate(zip(vals_a, vals_b, deltas)):
        x_pos = max(va, vb) + 0.008
        d_color = "#059669" if d >= 0 else "#dc2626"
        ax.text(x_pos, y[i], f"{d:+.3f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color=d_color)

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9.6)
    ax.set_xlim(min(0.45, float(min(vals_a.min(), vals_b.min())) - 0.05), 1.04)
    ax.set_xlabel("测试集 AP@0.5:0.95", fontsize=11, fontweight="bold")
    ax.set_title("640 与 1024 输入分辨率下各类元器件检测精度对比", fontsize=13.2, fontweight="bold", pad=12)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_cross_domain_comparison(
    dig_only_report: dict[str, Any],
    merged_report: dict[str, Any],
    out_path: Path,
) -> None:
    """300 DPI two-panel comparison of Exp07_digitize_only vs Exp07_merged on Track B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [1.0, 1.28]})

    c_only = "#64748b"
    c_merged = "#2563eb"

    # Left panel: Overall metrics on Digitize-HCD (In-Domain) and CGHD1152 (Cross-Domain)
    overall_labels = [
        "Digitize-HCD\nmAP@0.5",
        "Digitize-HCD\nmAP@0.5:0.95",
        "CGHD1152\nmAP@0.5",
        "CGHD1152\nmAP@0.5:0.95",
    ]
    vals_only = [
        float(dig_only_report["in_domain"]["metrics"]["map50"]),
        float(dig_only_report["in_domain"]["metrics"]["map50_95"]),
        float(dig_only_report["cross_domain"]["metrics"]["map50"]),
        float(dig_only_report["cross_domain"]["metrics"]["map50_95"]),
    ]
    vals_merged = [
        float(merged_report["in_domain"]["metrics"]["map50"]),
        float(merged_report["in_domain"]["metrics"]["map50_95"]),
        float(merged_report["cross_domain"]["metrics"]["map50"]),
        float(merged_report["cross_domain"]["metrics"]["map50_95"]),
    ]

    x = np.arange(len(overall_labels))
    bw = 0.35
    ax1.bar(x - bw / 2, vals_only, width=bw, color=c_only, alpha=0.90, label="白纸单库训练")
    ax1.bar(x + bw / 2, vals_merged, width=bw, color=c_merged, alpha=0.92, label="双库联合训练")

    for i in range(len(overall_labels)):
        ax1.text(x[i] - bw / 2, vals_only[i] + 0.015, f"{vals_only[i]:.3f}", ha="center", va="bottom", fontsize=8.0, color="#334155")
        ax1.text(x[i] + bw / 2, vals_merged[i] + 0.015, f"{vals_merged[i]:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e40af")
        diff = vals_merged[i] - vals_only[i]
        d_col = "#059669" if diff >= 0 else "#dc2626"
        top_y = max(vals_only[i], vals_merged[i]) + 0.068
        ax1.text(x[i], top_y, f"{diff:+.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=d_col)

    ax1.axvline(1.5, color="#cbd5e1", linestyle=":", linewidth=1.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(overall_labels, fontsize=9.2)
    ax1.set_ylim(0.0, 1.16)
    ax1.set_ylabel("测试集 mAP", fontsize=10.8, fontweight="bold")
    ax1.set_title("双域整体检测精度对比（9 类公共元器件）", fontsize=11.8, fontweight="bold", pad=12)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2)

    # Right panel: Per-class AP@0.5 on CGHD1152 Cross-Domain Test
    map_only = {r["class_name"]: r for r in dig_only_report["per_class_shift"]}
    map_merged = {r["class_name"]: r for r in merged_report["per_class_shift"]}
    classes_all = sorted(
        map_only.keys(),
        key=lambda c: (
            int(map_merged[c]["cross_domain_gt"]) > 0,
            float(map_merged[c]["cross_domain_ap50"]) if (int(map_merged[c]["cross_domain_gt"]) > 0 and map_merged[c]["cross_domain_ap50"] is not None) else -1.0,
        ),
    )

    y = np.arange(len(classes_all))
    bh = 0.36
    ylabels = [
        f"{TRACK_B_CN_MAP.get(c, c)} (GT={int(map_merged[c]['cross_domain_gt'])})" for c in classes_all
    ]

    for i, cname in enumerate(classes_all):
        gt_c = int(map_merged[cname]["cross_domain_gt"])
        v_only = map_only[cname]["cross_domain_ap50"]
        v_merged = map_merged[cname]["cross_domain_ap50"]
        if gt_c == 0 or v_only is None or v_merged is None:
            ax2.text(
                0.02,
                y[i],
                "CGHD 测试集无该类样本 (GT=0)",
                va="center",
                ha="left",
                fontsize=9.0,
                color="#64748b",
            )
            continue
        vo = float(v_only)
        vm = float(v_merged)
        ax2.barh(y[i] - bh / 2, vo, height=bh, color=c_only, alpha=0.90, label="白纸单库训练" if i == len(classes_all) - 1 else None)
        ax2.barh(y[i] + bh / 2, vm, height=bh, color=c_merged, alpha=0.92, label="双库联合训练" if i == len(classes_all) - 1 else None)
        diff = vm - vo
        d_col = "#059669" if diff >= 0 else "#dc2626"
        ax2.text(max(vo, vm) + 0.015, y[i], f"{diff:+.3f}", va="center", ha="left", fontsize=8.6, fontweight="bold", color=d_col)

    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabels, fontsize=9.6)
    ax2.set_ylim(-0.65, len(classes_all) - 0.35)
    ax2.set_xlim(0.0, 1.14)
    ax2.set_xlabel("CGHD1152 测试集 AP@0.5", fontsize=10.8, fontweight="bold")
    ax2.set_title("CGHD1152 实拍测试集逐类 AP@0.5 提升", fontsize=11.8, fontweight="bold", pad=12)
    ax2.grid(True, axis="x")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2)

    fig.suptitle("跨数据集域偏移与双库联合训练泛化对比", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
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

    curves = load_training_curves(runs_dir, filter_prefix=args.prefix, track_a_only=True)
    metrics_map = load_test_metrics(eval_dir, filter_prefix=args.prefix, track_a_only=True)

    print(f"[PLOT] Found {len(curves)} Track A training curves: {list(curves.keys())}")
    print(f"[PLOT] Found {len(metrics_map)} Track A test metrics : {list(metrics_map.keys())}")

    if metrics_map:
        build_summary_tables(metrics_map, out_dir)
        print("  - Saved summary_table.md & summary_table.csv")

    if curves:
        plot_fig1_map_curves(curves, out_dir / "fig1_training_curves_map.png")
        plot_fig2_loss_curves(curves, out_dir / "fig2_training_curves_loss.png")
        print("  - Saved fig1_training_curves_map.png & fig2_training_curves_loss.png (300 DPI, Track A only)")

    if metrics_map:
        plot_fig3_pareto(metrics_map, out_dir / "fig3_pareto_map_vs_latency.png")
        print("  - Saved fig3_pareto_map_vs_latency.png (300 DPI)")

        # Pick Exp02 vs Exp04 if available, otherwise first vs last
        keys = list(metrics_map.keys())
        k_base = next((k for k in keys if "exp02" in k.lower()), keys[0])
        k_hi = next((k for k in keys if "exp04" in k.lower()), keys[-1])
        if k_base != k_hi:
            plot_fig4_per_class_comparison(
                metrics_map[k_base],
                metrics_map[k_hi],
                cn_exp_label(k_base),
                cn_exp_label(k_hi),
                out_dir / "fig4_per_class_ap_comparison.png",
            )
            print(f"  - Saved fig4_per_class_ap_comparison.png ({k_base} vs {k_hi}, 300 DPI)")

    # Cross-domain comparison figure (Track B: Exp07_digitize_only vs Exp07_merged)
    dig_only_json = eval_dir / "exp07_track_b_digitize_only_cross_domain" / "cross_domain_report.json"
    merged_json = eval_dir / "exp07_track_b_merged_cross_domain" / "cross_domain_report.json"
    if dig_only_json.exists() and merged_json.exists():
        dig_only_rep = json.loads(dig_only_json.read_text(encoding="utf-8"))
        merged_rep = json.loads(merged_json.read_text(encoding="utf-8"))
        plot_fig5_cross_domain_comparison(
            dig_only_rep,
            merged_rep,
            out_dir / "fig5_cross_domain_comparison.png",
        )
        print("  - Saved fig5_cross_domain_comparison.png (300 DPI, Track B cross-domain)")

    print(f"[DONE] All figures & tables written to: {out_dir.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
