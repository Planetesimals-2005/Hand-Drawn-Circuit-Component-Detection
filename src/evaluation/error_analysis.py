#!/usr/bin/env python3
"""Error attribution, 300 DPI normalized confusion matrix, and Top-K FP/FN visualizer.

Categorizes model errors on the test split into 4 diagnostic types:
1. Localization Error (IoU in [0.1, 0.5) with same-class GT)
2. Classification Confusion (IoU >= 0.5 with different-class GT)
3. Background False Positive (FP not matching any GT >= 0.5 or same-class >= 0.1, or duplicate)
4. False Negative / Missed Detection (unmatched GT)

Saves:
- `outputs/eval/<exp_name>/error_summary.json` & `error_summary.md`
- `outputs/eval/<exp_name>/confusion_matrix_normalized_<split>.png` (300 DPI)
- `outputs/eval/<exp_name>/error_cases/top_fp_01..10.jpg` & `top_fn_01..10.jpg`
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import (
    box_iou_matrix,
    infer_default_imgsz,
    load_split_images_and_labels,
    load_yolo_gt_norm,
    resolve_path,
    safe_rel,
)

# Clean publication CJK font configuration (Windows prioritizes Microsoft YaHei / SimHei)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASS_CN_COMPACT: dict[str, str] = {
    "Resistor": "电阻",
    "Inductor": "电感",
    "Capacitor": "电容",
    "GND": "接地",
    "Wire Crossover": "导线跨接",
    "V-DC": "直流电压源",
    "Diode": "二极管",
    "I-DC": "直流电流源",
    "Op-Amp": "运算放大器",
    "V-DC (one port)": "单端直流电源",
    "BJT-NPN": "NPN三极管",
    "V-AC": "交流电压源",
    "Zener Diode": "稳压二极管",
    "BJT-PNP": "PNP三极管",
    "I-AC": "交流电流源",
    "MOSFET-N": "N沟道MOSFET",
    "MOSFET-P": "P沟道MOSFET",
}


def read_cv2_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def write_cv2_unicode(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG: {path}")
    buf.tofile(str(path))


def plot_normalized_confusion_matrix(
    cm_counts: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str,
) -> None:
    """Render 300 DPI row-normalized confusion matrix heatmap (GT rows vs Pred cols)."""
    labels = [CLASS_CN_COMPACT.get(c, c) for c in class_names] + ["背景"]
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_counts.astype(np.float64), np.maximum(row_sums, 1.0))

    n = len(labels)
    fig_size = max(11.0, n * 0.70)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))

    annot = np.empty_like(cm_norm, dtype=object)
    for r in range(n):
        for c in range(n):
            v = cm_norm[r, c]
            annot[r, c] = f"{v:.2f}" if v >= 0.005 else ""

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=labels,
        yticklabels=labels,
        square=True,
        linewidths=0.4,
        linecolor="#e5e7eb",
        cbar_kws={"shrink": 0.82, "label": "行归一化比例"},
        annot_kws={"size": 7.6},
        ax=ax,
    )
    ax.set_xlabel("预测类别", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("真实类别", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_title(title, fontsize=13.0, fontweight="bold", pad=14)
    plt.xticks(rotation=40, ha="right", fontsize=9.0)
    plt.yticks(rotation=0, fontsize=9.0)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_error_case(
    img_path: Path,
    gt_boxes_norm: np.ndarray,
    gt_cls: np.ndarray,
    gt_matched: np.ndarray,
    p_boxes_norm: np.ndarray,
    p_cls: np.ndarray,
    p_confs: np.ndarray,
    p_status: list[str],
    names: dict[int, str],
    header_line1: str,
    header_line2: str,
    max_side: int = 1800,
) -> np.ndarray:
    """Draw GT (green) vs Prediction (red) overlay with top diagnostic info banner."""
    img = read_cv2_unicode(img_path)
    orig_h, orig_w = img.shape[:2]
    scale = min(1.0, max_side / float(max(orig_w, orig_h)))
    if scale < 1.0:
        disp_w, disp_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        canvas = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        disp_w, disp_h = orig_w, orig_h
        canvas = img.copy()

    thick = max(2, int(round(min(disp_w, disp_h) / 480.0)))
    fscale = max(0.42, min(0.65, disp_w / 2000.0))

    # 1. Draw all Ground Truth boxes in GREEN (thicker + [MISS] for unmatched FN)
    for gi in range(len(gt_boxes_norm)):
        x1, y1, x2, y2 = gt_boxes_norm[gi]
        px1, py1 = int(round(x1 * disp_w)), int(round(y1 * disp_h))
        px2, py2 = int(round(x2 * disp_w)), int(round(y2 * disp_h))
        is_fn = not bool(gt_matched[gi])
        color = (0, 200, 0) if is_fn else (34, 150, 34)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, thick + (1 if is_fn else 0))
        tag = f"GT:{names[int(gt_cls[gi])]}" + (" [MISS]" if is_fn else "")
        (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fscale, 1)
        ty1 = max(0, py1 - th - bl - 4)
        cv2.rectangle(canvas, (px1, ty1), (min(disp_w, px1 + tw + 4), ty1 + th + bl + 4), color, -1)
        cv2.putText(canvas, tag, (px1 + 2, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 1, cv2.LINE_AA)

    # 2. Draw all Model Prediction boxes in RED (with error tag for non-TP)
    for pi in range(len(p_boxes_norm)):
        x1, y1, x2, y2 = p_boxes_norm[pi]
        px1, py1 = int(round(x1 * disp_w)), int(round(y1 * disp_h))
        px2, py2 = int(round(x2 * disp_w)), int(round(y2 * disp_h))
        st = p_status[pi]
        color = (30, 30, 235) if st != "tp" else (70, 70, 200)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, thick)
        st_suffix = "" if st == "tp" else f" [{st.upper()}]"
        tag = f"P:{names[int(p_cls[pi])]} {p_confs[pi]:.2f}{st_suffix}"
        (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fscale, 1)
        ty2 = min(disp_h, py2 + th + bl + 4)
        ty1 = max(0, ty2 - th - bl - 4)
        cv2.rectangle(canvas, (px1, ty1), (min(disp_w, px1 + tw + 4), ty2), color, -1)
        cv2.putText(canvas, tag, (px1 + 2, ty2 - bl - 2), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 1, cv2.LINE_AA)

    banner_h = 68
    out = np.full((disp_h + banner_h, disp_w, 3), 24, dtype=np.uint8)
    out[banner_h:, :, :] = canvas
    cv2.putText(out, header_line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(out, header_line2, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (180, 225, 255), 1, cv2.LINE_AA)
    return out


def run_error_analysis(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int | None = None,
    exp_name: str | None = None,
    out_dir: Path | None = None,
    conf: float = 0.25,
    iou_nms: float = 0.60,
    iou_tp: float = 0.50,
    iou_loc: float = 0.10,
    top_k: int = 10,
    batch: int = 8,
    device: str = "0",
) -> dict[str, Any]:
    """Perform 4-way error attribution, confusion matrix plotting, and Top-K case export."""
    os.chdir(PROJECT_ROOT)
    weights_abs = resolve_path(weights_path)
    data_abs = resolve_path(data_yaml)
    eval_imgsz = int(imgsz) if imgsz is not None else infer_default_imgsz(weights_abs)
    name = exp_name or weights_abs.parent.parent.name
    target_dir = resolve_path(out_dir) if out_dir is not None else (PROJECT_ROOT / "outputs" / "eval" / name)
    cases_dir = target_dir / "error_cases"
    if cases_dir.exists():
        shutil.rmtree(cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)

    use_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    pairs, names = load_split_images_and_labels(data_abs, split)
    nc = len(names)
    class_list = [names[i] for i in range(nc)]
    bg_idx = nc

    model = YOLO(str(weights_abs))
    cm = np.zeros((nc + 1, nc + 1), dtype=np.int64)

    totals: Counter[str] = Counter()
    confusion_pairs: Counter[tuple[str, str]] = Counter()
    fn_by_class: Counter[str] = Counter()
    fp_by_class: Counter[str] = Counter()
    gt_by_class: Counter[str] = Counter()
    per_image_records: list[dict[str, Any]] = []

    img_paths_str = [str(p[0]) for p in pairs]
    for start in range(0, len(img_paths_str), batch):
        chunk_paths = img_paths_str[start : start + batch]
        chunk_pairs = pairs[start : start + batch]
        preds = model.predict(
            source=chunk_paths,
            imgsz=eval_imgsz,
            conf=conf,
            iou=iou_nms,
            max_det=300,
            device=use_device,
            verbose=False,
        )
        for pred, (img_p, lbl_p) in zip(preds, chunk_pairs):
            gt_cls, gt_boxes = load_yolo_gt_norm(lbl_p)
            for c in gt_cls.tolist():
                gt_by_class[names[c]] += 1
            totals["total_gt"] += len(gt_cls)

            boxes_obj = pred.boxes
            if boxes_obj is not None and len(boxes_obj) > 0:
                p_boxes = boxes_obj.xyxyn.detach().cpu().numpy().astype(np.float32)
                p_confs = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
                p_cls = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
                order = np.argsort(-p_confs)
                p_boxes, p_confs, p_cls = p_boxes[order], p_confs[order], p_cls[order]
            else:
                p_boxes = np.zeros((0, 4), dtype=np.float32)
                p_confs = np.zeros((0,), dtype=np.float32)
                p_cls = np.zeros((0,), dtype=np.int64)

            totals["total_preds"] += len(p_cls)
            iou_mat = box_iou_matrix(p_boxes, gt_boxes)

            gt_matched_tp = np.zeros((len(gt_cls),), dtype=bool)
            gt_claimed_cm = np.zeros((len(gt_cls),), dtype=bool)
            p_status: list[str] = ["bg_fp"] * len(p_cls)
            img_confusions: Counter[str] = Counter()

            img_tp = img_cls_err = img_loc_err = img_bg_fp = 0

            # Pass 1: exact TP matching (same class, IoU >= iou_tp)
            for pi in range(len(p_cls)):
                if len(gt_cls) == 0:
                    continue
                same_cls_mask = (gt_cls == p_cls[pi]) & (~gt_matched_tp)
                if not np.any(same_cls_mask):
                    continue
                cand_ious = np.where(same_cls_mask, iou_mat[pi], -1.0)
                best_gi = int(np.argmax(cand_ious))
                if float(cand_ious[best_gi]) >= iou_tp:
                    gt_matched_tp[best_gi] = True
                    gt_claimed_cm[best_gi] = True
                    p_status[pi] = "tp"
                    cm[int(gt_cls[best_gi]), int(p_cls[pi])] += 1
                    img_tp += 1

            # Pass 2: attribute remaining predictions into Classification / Localization / Background FP
            for pi in range(len(p_cls)):
                if p_status[pi] == "tp":
                    continue
                if len(gt_cls) > 0:
                    diff_unclaimed = (gt_cls != p_cls[pi]) & (~gt_claimed_cm)
                    diff_any = gt_cls != p_cls[pi]
                    best_diff_gi = -1
                    if np.any(diff_unclaimed):
                        c_ious = np.where(diff_unclaimed, iou_mat[pi], -1.0)
                        g_idx = int(np.argmax(c_ious))
                        if float(c_ious[g_idx]) >= iou_tp:
                            best_diff_gi = g_idx
                    if best_diff_gi < 0 and np.any(diff_any):
                        c_ious = np.where(diff_any, iou_mat[pi], -1.0)
                        g_idx = int(np.argmax(c_ious))
                        if float(c_ious[g_idx]) >= iou_tp:
                            best_diff_gi = g_idx

                    if best_diff_gi >= 0:
                        p_status[pi] = "cls_err"
                        img_cls_err += 1
                        gt_cname = names[int(gt_cls[best_diff_gi])]
                        pr_cname = names[int(p_cls[pi])]
                        confusion_pairs[(gt_cname, pr_cname)] += 1
                        img_confusions[f"{gt_cname}->{pr_cname}"] += 1
                        fp_by_class[pr_cname] += 1
                        if not gt_claimed_cm[best_diff_gi]:
                            cm[int(gt_cls[best_diff_gi]), int(p_cls[pi])] += 1
                            gt_claimed_cm[best_diff_gi] = True
                        else:
                            cm[bg_idx, int(p_cls[pi])] += 1
                        continue

                    same_unmatched = (gt_cls == p_cls[pi]) & (~gt_matched_tp)
                    if np.any(same_unmatched):
                        l_ious = np.where(same_unmatched, iou_mat[pi], -1.0)
                        l_gi = int(np.argmax(l_ious))
                        if iou_loc <= float(l_ious[l_gi]) < iou_tp:
                            p_status[pi] = "loc_err"
                            img_loc_err += 1
                            fp_by_class[names[int(p_cls[pi])]] += 1
                            cm[bg_idx, int(p_cls[pi])] += 1
                            continue

                p_status[pi] = "bg_fp"
                img_bg_fp += 1
                fp_by_class[names[int(p_cls[pi])]] += 1
                cm[bg_idx, int(p_cls[pi])] += 1

            # Pass 3: count FN (GTs not matched by TP)
            img_fn = int((~gt_matched_tp).sum())
            for gi in range(len(gt_cls)):
                if not gt_matched_tp[gi]:
                    fn_by_class[names[int(gt_cls[gi])]] += 1
                if not gt_claimed_cm[gi]:
                    cm[int(gt_cls[gi]), bg_idx] += 1

            totals["tp"] += img_tp
            totals["cls_err"] += img_cls_err
            totals["loc_err"] += img_loc_err
            totals["bg_fp"] += img_bg_fp
            totals["fn"] += img_fn

            img_total_fp = img_cls_err + img_loc_err + img_bg_fp
            per_image_records.append(
                {
                    "image_id": img_p.stem,
                    "img_path": img_p,
                    "gt_count": int(len(gt_cls)),
                    "tp": img_tp,
                    "fn": img_fn,
                    "fp_total": img_total_fp,
                    "cls_err": img_cls_err,
                    "loc_err": img_loc_err,
                    "bg_fp": img_bg_fp,
                    "confusions": [k for k, _ in img_confusions.most_common(3)],
                    "max_fp_conf": float(max([p_confs[i] for i, s in enumerate(p_status) if s != "tp"], default=0.0)),
                    "gt_boxes": gt_boxes,
                    "gt_cls": gt_cls,
                    "gt_matched": gt_matched_tp,
                    "p_boxes": p_boxes,
                    "p_cls": p_cls,
                    "p_confs": p_confs,
                    "p_status": p_status,
                }
            )

    cm_path = target_dir / f"confusion_matrix_normalized_{split}.png"
    split_cn = {"test": "测试集", "val": "验证集", "train": "训练集"}.get(split.lower(), split)
    if name.lower() == "exp04_track_a_yolo11s_1024":
        cm_title = f"{split_cn}归一化混淆矩阵 — YOLO11s (1024 高分辨率，conf={conf})"
    else:
        cm_title = f"{split_cn}归一化混淆矩阵 — {name} (conf={conf})"
    plot_normalized_confusion_matrix(
        cm,
        class_list,
        cm_path,
        title=cm_title,
    )

    top_fp_imgs = sorted(
        [r for r in per_image_records if r["fp_total"] > 0],
        key=lambda r: (r["fp_total"], r["fn"], r["max_fp_conf"]),
        reverse=True,
    )[:top_k]
    top_fn_imgs = sorted(
        [r for r in per_image_records if r["fn"] > 0],
        key=lambda r: (r["fn"], r["fp_total"]),
        reverse=True,
    )[:top_k]

    exported_fp: list[dict[str, Any]] = []
    exported_fn: list[dict[str, Any]] = []
    for prefix, bucket, out_list in (("top_fp", top_fp_imgs, exported_fp), ("top_fn", top_fn_imgs, exported_fn)):
        for rank, rec in enumerate(bucket, start=1):
            conf_str = ", ".join(rec["confusions"]) if rec["confusions"] else "None"
            h1 = (
                f"[{prefix.upper()} #{rank:02d}] {rec['image_id']} | GT={rec['gt_count']} | "
                f"FN(Miss)={rec['fn']} | FP={rec['fp_total']} (Cls={rec['cls_err']}, Loc={rec['loc_err']}, Bg={rec['bg_fp']})"
            )
            h2 = f"Legend: GREEN=GroundTruth, RED=Prediction (conf>={conf}) | Main Confusions: {conf_str}"
            vis = draw_error_case(
                img_path=rec["img_path"],
                gt_boxes_norm=rec["gt_boxes"],
                gt_cls=rec["gt_cls"],
                gt_matched=rec["gt_matched"],
                p_boxes_norm=rec["p_boxes"],
                p_cls=rec["p_cls"],
                p_confs=rec["p_confs"],
                p_status=rec["p_status"],
                names=names,
                header_line1=h1,
                header_line2=h2,
            )
            fname = f"{prefix}_{rank:02d}_{rec['image_id']}.jpg"
            out_file = cases_dir / fname
            write_cv2_unicode(out_file, vis)
            out_list.append(
                {
                    "rank": rank,
                    "file": safe_rel(out_file),
                    "image_id": rec["image_id"],
                    "gt_count": rec["gt_count"],
                    "fn": rec["fn"],
                    "fp_total": rec["fp_total"],
                    "cls_err": rec["cls_err"],
                    "loc_err": rec["loc_err"],
                    "bg_fp": rec["bg_fp"],
                    "confusions": rec["confusions"],
                }
            )

    per_class_errors = []
    for cid in range(nc):
        cname = names[cid]
        g_cnt = int(gt_by_class[cname])
        fn_cnt = int(fn_by_class[cname])
        fp_cnt = int(fp_by_class[cname])
        per_class_errors.append(
            {
                "class_name": cname,
                "gt": g_cnt,
                "fn": fn_cnt,
                "fn_rate": round(fn_cnt / float(g_cnt), 4) if g_cnt > 0 else 0.0,
                "fp": fp_cnt,
            }
        )

    summary = {
        "experiment": name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "weights": safe_rel(weights_abs),
        "dataset_yaml": safe_rel(data_abs),
        "split": split,
        "imgsz": eval_imgsz,
        "conf": conf,
        "iou_tp": iou_tp,
        "iou_loc": iou_loc,
        "error_breakdown": {
            "total_gt": int(totals["total_gt"]),
            "total_preds": int(totals["total_preds"]),
            "tp": int(totals["tp"]),
            "fn_missed": int(totals["fn"]),
            "fp_total": int(totals["cls_err"] + totals["loc_err"] + totals["bg_fp"]),
            "localization_error": int(totals["loc_err"]),
            "classification_confusion": int(totals["cls_err"]),
            "background_fp": int(totals["bg_fp"]),
        },
        "top_confusion_pairs": [
            {"gt": g, "pred": p, "count": int(c)} for (g, p), c in confusion_pairs.most_common(15)
        ],
        "per_class_errors": sorted(per_class_errors, key=lambda x: x["fn_rate"], reverse=True),
        "confusion_matrix_png": safe_rel(cm_path),
        "top_fp_cases": exported_fp,
        "top_fn_cases": exported_fn,
    }

    (target_dir / "error_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (target_dir / "error_summary.md").write_text(render_error_markdown(summary), encoding="utf-8")
    eb = summary["error_breakdown"]
    print(
        f"[ERROR ANALYSIS] {name} | GT={eb['total_gt']} TP={eb['tp']} FN={eb['fn_missed']} | "
        f"FP={eb['fp_total']} (Loc={eb['localization_error']}, Cls={eb['classification_confusion']}, Bg={eb['background_fp']}) | "
        f"Exported {len(exported_fp)} FP + {len(exported_fn)} FN overlays."
    )
    return summary


def render_error_markdown(summary: dict[str, Any]) -> str:
    eb = summary["error_breakdown"]
    lines = [
        f"# 错漏检归因诊断报告: `{summary['experiment']}` ({summary['split']} 集)",
        "",
        f"- **权重**：`{summary['weights']}` | **imgsz**：`{summary['imgsz']}` | **conf**：`{summary['conf']}`",
        f"- **归一化混淆矩阵**：`{summary['confusion_matrix_png']}`",
        "",
        "## 1. 四类典型错误归因汇总",
        "",
        "| 指标项 | 数量 | 占比 / 说明 |",
        "| :--- | ---: | :--- |",
        f"| 总 GT 框数 | {eb['total_gt']} | 测试集真实元器件总数 |",
        f"| 正确检测 (TP, IoU≥{summary['iou_tp']}) | {eb['tp']} | 占 GT {eb['tp']/max(eb['total_gt'],1)*100:.2f}% |",
        f"| **漏检 (FN)** | **{eb['fn_missed']}** | 漏检率 {eb['fn_missed']/max(eb['total_gt'],1)*100:.2f}% |",
        f"| **定位偏差 (Localization, IoU∈[{summary['iou_loc']},{summary['iou_tp']}))** | **{eb['localization_error']}** | 占总 FP {eb['localization_error']/max(eb['fp_total'],1)*100:.1f}% |",
        f"| **类别混淆 (Classification, IoU≥{summary['iou_tp']})** | **{eb['classification_confusion']}** | 占总 FP {eb['classification_confusion']/max(eb['fp_total'],1)*100:.1f}% |",
        f"| **背景误检 / 重复框 (Background FP)** | **{eb['background_fp']}** | 占总 FP {eb['background_fp']/max(eb['fp_total'],1)*100:.1f}% |",
        "",
        "## 2. 高频类别混淆对 (Top-10)",
        "",
        "| 真实类别 (GT) | 误判类别 (Pred) | 次数 |",
        "| :--- | :--- | ---: |",
    ]
    for item in summary["top_confusion_pairs"][:10]:
        lines.append(f"| `{item['gt']}` | `{item['pred']}` | {item['count']} |")
    if not summary["top_confusion_pairs"]:
        lines.append("| (无) | — | 0 |")

    lines.extend(
        [
            "",
            "## 3. 各类别漏检率与误检统计（按漏检率降序）",
            "",
            "| 类别 | GT 数 | 漏检 (FN) | 漏检率 | 误检 (FP) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["per_class_errors"]:
        lines.append(
            f"| `{row['class_name']}` | {row['gt']} | {row['fn']} | {row['fn_rate']*100:.2f}% | {row['fp']} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Error attribution and Top-K FP/FN visualization.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, default="configs/dataset_track_a.yaml")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_error_analysis(
        weights_path=Path(args.weights),
        data_yaml=Path(args.data),
        split=args.split,
        imgsz=args.imgsz,
        exp_name=args.exp_name,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        conf=args.conf,
        top_k=args.top_k,
        batch=args.batch,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
