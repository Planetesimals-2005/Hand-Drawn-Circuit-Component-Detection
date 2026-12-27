#!/usr/bin/env python3
"""Cross-dataset domain-shift evaluation framework for Track B (9 core classes).

Evaluates a single Track B checkpoint on both:
1. In-domain test split: `configs/dataset_track_b_digitize.yaml` (Digitize-HCD 9-class)
2. Cross-domain test split: `configs/dataset_track_b_cghd.yaml` (CGHD1152 9-class)

Quantifies domain-shift degradation (`delta_map50`, `delta_map50_95`, retention %,
and per-class AP drops) and saves `cross_domain_report.json` + `.md`.

Ready to run directly once Exp07 (`exp07_track_b_digitize_only` / `exp07_track_b_merged`)
finishes training.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import infer_default_imgsz, resolve_path, run_evaluation, safe_rel


def compute_domain_shift_summary(in_report: dict[str, Any], cross_report: dict[str, Any]) -> dict[str, Any]:
    """Compare in-domain vs cross-domain metrics and compute per-class shift."""
    in_ov = in_report["overall"]
    cr_ov = cross_report["overall"]

    def _ratio(num: float, den: float) -> float:
        return round((num / den) * 100.0, 2) if den > 1e-8 else 0.0

    in_cls_map = {r["class_name"]: r for r in in_report["per_class"]}
    cr_cls_map = {r["class_name"]: r for r in cross_report["per_class"]}
    per_class_shift = []
    for cname in sorted(in_cls_map.keys()):
        ri = in_cls_map[cname]
        rc = cr_cls_map.get(cname, {"ap50": 0.0, "ap50_95": 0.0, "gt_instances": 0})
        in_gt = int(ri["gt_instances"])
        cr_gt = int(rc["gt_instances"])
        in_ap50 = float(ri["ap50"]) if in_gt > 0 else None
        cr_ap50 = float(rc["ap50"]) if cr_gt > 0 else None
        d_ap50 = round(cr_ap50 - in_ap50, 5) if (in_ap50 is not None and cr_ap50 is not None) else None
        in_ap = float(ri["ap50_95"]) if in_gt > 0 else None
        cr_ap = float(rc["ap50_95"]) if cr_gt > 0 else None
        d_ap = round(cr_ap - in_ap, 5) if (in_ap is not None and cr_ap is not None) else None
        per_class_shift.append(
            {
                "class_name": cname,
                "in_domain_gt": in_gt,
                "cross_domain_gt": cr_gt,
                "in_domain_ap50": in_ap50,
                "cross_domain_ap50": cr_ap50,
                "delta_ap50": d_ap50,
                "in_domain_ap50_95": in_ap,
                "cross_domain_ap50_95": cr_ap,
                "delta_ap50_95": d_ap,
            }
        )

    return {
        "in_domain": {
            "dataset_yaml": in_report["dataset_yaml"],
            "num_images": in_report["num_images"],
            "num_gt_boxes": in_report["num_gt_boxes"],
            "metrics": in_ov,
        },
        "cross_domain": {
            "dataset_yaml": cross_report["dataset_yaml"],
            "num_images": cross_report["num_images"],
            "num_gt_boxes": cross_report["num_gt_boxes"],
            "metrics": cr_ov,
        },
        "domain_shift": {
            "delta_precision": round(cr_ov["precision"] - in_ov["precision"], 5),
            "delta_recall": round(cr_ov["recall"] - in_ov["recall"], 5),
            "delta_map50": round(cr_ov["map50"] - in_ov["map50"], 5),
            "delta_map50_95": round(cr_ov["map50_95"] - in_ov["map50_95"], 5),
            "retention_map50_pct": _ratio(cr_ov["map50"], in_ov["map50"]),
            "retention_map50_95_pct": _ratio(cr_ov["map50_95"], in_ov["map50_95"]),
        },
        "per_class_shift": sorted(
            per_class_shift,
            key=lambda x: (x["delta_ap50_95"] is None, x["delta_ap50_95"] if x["delta_ap50_95"] is not None else 0.0),
        ),
    }


def render_cross_domain_markdown(exp_name: str, weights_rel: str, img_sz: int, summary: dict[str, Any]) -> str:
    ind = summary["in_domain"]
    crd = summary["cross_domain"]
    ds = summary["domain_shift"]

    lines = [
        f"# 跨数据集域偏移评测报告: `{exp_name}`",
        "",
        f"- **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **权重**：`{weights_rel}` | **imgsz**：`{img_sz}`",
        "",
        "## 1. 整体域偏移衰减汇总",
        "",
        "| 评估域 | 数据集 YAML | 图像 / GT | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| In-Domain | `{ind['dataset_yaml']}` | {ind['num_images']} / {ind['num_gt_boxes']} | "
        f"{ind['metrics']['precision']:.4f} | {ind['metrics']['recall']:.4f} | "
        f"{ind['metrics']['map50']:.4f} | {ind['metrics']['map50_95']:.4f} |",
        f"| Cross-Domain | `{crd['dataset_yaml']}` | {crd['num_images']} / {crd['num_gt_boxes']} | "
        f"{crd['metrics']['precision']:.4f} | {crd['metrics']['recall']:.4f} | "
        f"{crd['metrics']['map50']:.4f} | {crd['metrics']['map50_95']:.4f} |",
        f"| **Shift (Δ)** | — | — | {ds['delta_precision']:+.4f} | {ds['delta_recall']:+.4f} | "
        f"**{ds['delta_map50']:+.4f}** ({ds['retention_map50_pct']:.1f}%) | "
        f"**{ds['delta_map50_95']:+.4f}** ({ds['retention_map50_95_pct']:.1f}%) |",
        "",
        "## 2. 逐类别跨域偏移明细（按 ΔmAP@0.5:0.95 升序，无样本类置底）",
        "",
        "| 类别 | In-Domain GT | In-Domain AP@0.5 | Cross-Domain GT | Cross-Domain AP@0.5 | ΔAP@0.5 | In-Domain AP@0.5:0.95 | Cross-Domain AP@0.5:0.95 | ΔAP@0.5:0.95 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def _fmt_ap(val: float | None, gt: int) -> str:
        return "N/A (GT=0)" if (gt == 0 or val is None) else f"{val:.4f}"

    def _fmt_delta(val: float | None) -> str:
        return "N/A" if val is None else f"{val:+.4f}"

    has_zero_gt = False
    for row in summary["per_class_shift"]:
        in_gt = int(row["in_domain_gt"])
        cr_gt = int(row["cross_domain_gt"])
        if in_gt == 0 or cr_gt == 0:
            has_zero_gt = True
        lines.append(
            f"| `{row['class_name']}` | {in_gt} | {_fmt_ap(row['in_domain_ap50'], in_gt)} | "
            f"{cr_gt} | {_fmt_ap(row['cross_domain_ap50'], cr_gt)} | {_fmt_delta(row['delta_ap50'])} | "
            f"{_fmt_ap(row['in_domain_ap50_95'], in_gt)} | {_fmt_ap(row['cross_domain_ap50_95'], cr_gt)} | "
            f"{_fmt_delta(row['delta_ap50_95'])} |"
        )
    if has_zero_gt:
        lines.extend(
            [
                "",
                "> 注：标为 `N/A (GT=0)` 的类别在该测试域中无真实标注实例，不参与逐类域偏移 Δ 计算。",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-domain evaluation on Track B (Digitize-HCD vs CGHD1152).")
    parser.add_argument("--weights", type=str, required=True, help="Path to Track B trained best.pt weights.")
    parser.add_argument("--in-domain-data", type=str, default="configs/dataset_track_b_digitize.yaml")
    parser.add_argument("--cross-domain-data", type=str, default="configs/dataset_track_b_cghd.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weights_abs = resolve_path(args.weights)
    assert weights_abs.exists(), f"Weights not found: {weights_abs}"

    eval_imgsz = int(args.imgsz) if args.imgsz is not None else infer_default_imgsz(weights_abs)
    name = args.exp_name or weights_abs.parent.parent.name
    out_root = (
        resolve_path(args.out_dir)
        if args.out_dir
        else (PROJECT_ROOT / "outputs" / "eval" / f"{name}_cross_domain")
    )
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[CROSS-DOMAIN] Step 1/2: In-domain evaluation on {args.in_domain_data} ({args.split})...")
    in_report = run_evaluation(
        weights_path=weights_abs,
        data_yaml=Path(args.in_domain_data),
        split=args.split,
        imgsz=eval_imgsz,
        exp_name=f"{name}_in_domain",
        out_dir=out_root / "in_domain",
        batch=args.batch,
        workers=args.workers,
        device=args.device,
    )

    print(f"[CROSS-DOMAIN] Step 2/2: Cross-domain evaluation on {args.cross_domain_data} ({args.split})...")
    cross_report = run_evaluation(
        weights_path=weights_abs,
        data_yaml=Path(args.cross_domain_data),
        split=args.split,
        imgsz=eval_imgsz,
        exp_name=f"{name}_cross_domain",
        out_dir=out_root / "cross_domain",
        batch=args.batch,
        workers=args.workers,
        device=args.device,
    )

    summary = compute_domain_shift_summary(in_report, cross_report)
    summary["experiment"] = name
    summary["weights"] = safe_rel(weights_abs)
    summary["imgsz"] = eval_imgsz
    summary["split"] = args.split

    json_path = out_root / "cross_domain_report.json"
    md_path = out_root / "cross_domain_report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(
        render_cross_domain_markdown(name, safe_rel(weights_abs), eval_imgsz, summary), encoding="utf-8"
    )
    print(f"[DONE] Cross-domain shift report written to: {safe_rel(md_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
