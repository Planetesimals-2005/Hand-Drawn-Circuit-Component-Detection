#!/usr/bin/env python3
"""Comprehensive test-set evaluator with per-class and scale-stratified (S/M/L) metrics.

Evaluates a trained YOLO11 `.pt` model on a target dataset split (default: `test`),
producing:
- `outputs/eval/<exp_name>/metrics_<split>.json`
- `outputs/eval/<exp_name>/metrics_<split>.md`

Includes:
1. Overall & per-class Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95 (Ultralytics official val).
2. Scale-stratified (Small / Medium / Large) Precision, Recall, and AP@0.5 using
   resolution-invariant canonical COCO-640 relative area thresholds:
     - Small  : rel_area < 0.0025   (< 32^2 = 1024 px^2 on 640x640 reference)
     - Medium : 0.0025 <= rel_area < 0.0225  ([32^2, 96^2) px^2 on 640x640)
     - Large  : rel_area >= 0.0225  (>= 96^2 = 9216 px^2 on 640x640)
3. Model complexity & latency: Params, GFLOPs (at eval imgsz), avg inference ms/img.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Resolution-invariant COCO-640 equivalent relative area thresholds (w_norm * h_norm).
# Keeping thresholds fixed in relative area guarantees identical GT buckets across 640 & 1024 models.
SMALL_MAX_REL_AREA = (32.0 * 32.0) / (640.0 * 640.0)   # 0.0025
MEDIUM_MAX_REL_AREA = (96.0 * 96.0) / (640.0 * 640.0)  # 0.0225
SCALE_NAMES = ("small", "medium", "large")

_TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def safe_rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def load_split_images_and_labels(data_yaml: Path, split: str) -> tuple[list[tuple[Path, Path]], dict[int, str]]:
    """Resolve image and YOLO label paths for a dataset YAML split."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_dir = resolve_path(cfg["path"])
    raw_names = cfg["names"]
    if isinstance(raw_names, list):
        names = {i: str(n) for i, n in enumerate(raw_names)}
    else:
        names = {int(k): str(v) for k, v in raw_names.items()}

    split_entry = base_dir / cfg[split]
    img_paths: list[Path] = []
    if split_entry.is_dir():
        img_paths = sorted(
            p for p in split_entry.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
    elif split_entry.is_file() and split_entry.suffix.lower() == ".txt":
        for line in split_entry.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            p = (split_entry.parent / line).resolve()
            if p.exists():
                img_paths.append(p)
    else:
        raise FileNotFoundError(f"Split entry not found: {split_entry}")

    pairs: list[tuple[Path, Path]] = []
    for img_p in img_paths:
        parts = list(img_p.parts)
        lbl_p = None
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].lower() == "images":
                parts[idx] = "labels"
                lbl_p = Path(*parts).with_suffix(".txt")
                break
        if lbl_p is None:
            lbl_p = img_p.with_suffix(".txt")
        pairs.append((img_p, lbl_p))
    return pairs, names


def load_yolo_gt_norm(lbl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read YOLO label file as (classes [M], xyxy_norm [M, 4])."""
    if not lbl_path.exists():
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    cls_list: list[int] = []
    box_list: list[list[float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = [float(x) for x in parts[1:5]]
        x1 = max(0.0, xc - bw * 0.5)
        y1 = max(0.0, yc - bh * 0.5)
        x2 = min(1.0, xc + bw * 0.5)
        y2 = min(1.0, yc + bh * 0.5)
        cls_list.append(cid)
        box_list.append([x1, y1, x2, y2])
    if not cls_list:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    return np.array(cls_list, dtype=np.int64), np.array(box_list, dtype=np.float32)


def assign_scale_bucket(rel_area: float) -> str:
    if rel_area < SMALL_MAX_REL_AREA:
        return "small"
    if rel_area < MEDIUM_MAX_REL_AREA:
        return "medium"
    return "large"


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes1 [N, 4] and boxes2 [M, 4] (xyxy format)."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def compute_ap_from_tp_conf(tp: np.ndarray, conf: np.ndarray, num_gt: int) -> float:
    """Compute continuous all-point interpolated AP (standard VOC2010 / COCO / Ultralytics)."""
    if num_gt == 0 or len(tp) == 0:
        return 0.0
    order = np.argsort(-conf)
    tp_sorted = tp[order].astype(np.float64)
    fp_sorted = 1.0 - tp_sorted
    tp_cum = np.cumsum(tp_sorted)
    fp_cum = np.cumsum(fp_sorted)
    rec = tp_cum / float(num_gt)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    return float(_TRAPEZOID(np.interp(x, mrec, mpre), x))


def evaluate_scale_stratified(
    model: YOLO,
    pairs: list[tuple[Path, Path]],
    names: dict[int, str],
    imgsz: int,
    device: str,
    batch: int = 8,
    conf_op: float = 0.25,
    iou_match: float = 0.50,
    iou_nms: float = 0.60,
) -> dict[str, Any]:
    """Run low-conf inference on split and compute Small / Medium / Large P, R, AP@0.5."""
    scale_cls_dets: dict[str, dict[int, list[tuple[float, int]]]] = {
        sc: defaultdict(list) for sc in SCALE_NAMES
    }
    scale_cls_gt: dict[str, Counter[int]] = {sc: Counter() for sc in SCALE_NAMES}
    scale_all_dets: dict[str, list[tuple[float, int]]] = {sc: [] for sc in SCALE_NAMES}
    scale_gt_total: Counter[str] = Counter()

    img_paths_str = [str(p[0]) for p in pairs]
    for start in range(0, len(img_paths_str), batch):
        chunk_paths = img_paths_str[start : start + batch]
        chunk_pairs = pairs[start : start + batch]
        preds = model.predict(
            source=chunk_paths,
            imgsz=imgsz,
            conf=0.001,
            iou=iou_nms,
            max_det=300,
            device=device,
            verbose=False,
        )
        for pred, (_, lbl_p) in zip(preds, chunk_pairs):
            gt_cls, gt_boxes = load_yolo_gt_norm(lbl_p)
            gt_areas = (
                (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
                if len(gt_boxes) > 0
                else np.zeros((0,), dtype=np.float32)
            )
            gt_scales = [assign_scale_bucket(float(a)) for a in gt_areas]

            for cid, sc in zip(gt_cls.tolist(), gt_scales):
                scale_cls_gt[sc][cid] += 1
                scale_gt_total[sc] += 1

            boxes_obj = pred.boxes
            if boxes_obj is None or len(boxes_obj) == 0:
                continue
            p_boxes = boxes_obj.xyxyn.detach().cpu().numpy().astype(np.float32)
            p_confs = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
            p_cls = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
            p_areas = (p_boxes[:, 2] - p_boxes[:, 0]) * (p_boxes[:, 3] - p_boxes[:, 1])

            order = np.argsort(-p_confs)
            p_boxes, p_confs, p_cls, p_areas = p_boxes[order], p_confs[order], p_cls[order], p_areas[order]

            matched_gt = np.zeros((len(gt_boxes),), dtype=bool)
            iou_mat = box_iou_matrix(p_boxes, gt_boxes)

            for pi in range(len(p_boxes)):
                cid = int(p_cls[pi])
                cf = float(p_confs[pi])
                best_gt = -1
                best_iou = iou_match
                if len(gt_boxes) > 0:
                    for gi in range(len(gt_boxes)):
                        if matched_gt[gi] or int(gt_cls[gi]) != cid:
                            continue
                        if float(iou_mat[pi, gi]) >= best_iou:
                            best_iou = float(iou_mat[pi, gi])
                            best_gt = gi
                if best_gt >= 0:
                    matched_gt[best_gt] = True
                    sc = gt_scales[best_gt]
                    scale_cls_dets[sc][cid].append((cf, 1))
                    scale_all_dets[sc].append((cf, 1))
                else:
                    sc = assign_scale_bucket(float(p_areas[pi]))
                    scale_cls_dets[sc][cid].append((cf, 0))
                    scale_all_dets[sc].append((cf, 0))

    scale_results: dict[str, Any] = {}
    for sc in SCALE_NAMES:
        n_gt = int(scale_gt_total[sc])
        all_dets = scale_all_dets[sc]
        if all_dets:
            confs_arr = np.array([d[0] for d in all_dets], dtype=np.float32)
            tps_arr = np.array([d[1] for d in all_dets], dtype=np.int32)
            op_mask = confs_arr >= conf_op
            tp_op = int(tps_arr[op_mask].sum())
            fp_op = int((1 - tps_arr[op_mask]).sum())
            prec_op = tp_op / float(tp_op + fp_op) if (tp_op + fp_op) > 0 else 0.0
            rec_op = tp_op / float(n_gt) if n_gt > 0 else 0.0
            f1_op = (2.0 * prec_op * rec_op / (prec_op + rec_op)) if (prec_op + rec_op) > 0 else 0.0
            micro_ap50 = compute_ap_from_tp_conf(tps_arr, confs_arr, n_gt)
        else:
            tp_op = fp_op = 0
            prec_op = rec_op = f1_op = micro_ap50 = 0.0

        per_cls_ap50: list[float] = []
        for cid, c_gt in scale_cls_gt[sc].items():
            if c_gt <= 0:
                continue
            cdets = scale_cls_dets[sc].get(cid, [])
            if cdets:
                c_conf = np.array([d[0] for d in cdets], dtype=np.float32)
                c_tp = np.array([d[1] for d in cdets], dtype=np.int32)
                per_cls_ap50.append(compute_ap_from_tp_conf(c_tp, c_conf, int(c_gt)))
            else:
                per_cls_ap50.append(0.0)
        macro_ap50 = float(np.mean(per_cls_ap50)) if per_cls_ap50 else 0.0

        scale_results[sc] = {
            "gt_count": n_gt,
            "num_classes_present": len(per_cls_ap50),
            "tp_at_conf": tp_op,
            "fp_at_conf": fp_op,
            "fn_at_conf": max(0, n_gt - tp_op),
            "precision": round(prec_op, 5),
            "recall": round(rec_op, 5),
            "f1": round(f1_op, 5),
            "ap50_macro": round(macro_ap50, 5),
            "ap50_micro": round(micro_ap50, 5),
        }

    return {
        "scale_definition": {
            "method": "canonical_coco_640_relative_area",
            "small": f"rel_area < {SMALL_MAX_REL_AREA:.4f} (< 32^2 = 1024 px^2 @ 640x640)",
            "medium": f"{SMALL_MAX_REL_AREA:.4f} <= rel_area < {MEDIUM_MAX_REL_AREA:.4f} ([32^2, 96^2) px^2 @ 640x640)",
            "large": f"rel_area >= {MEDIUM_MAX_REL_AREA:.4f} (>= 96^2 = 9216 px^2 @ 640x640)",
            "conf_operating_point": conf_op,
            "iou_threshold": iou_match,
        },
        "buckets": scale_results,
    }


def infer_default_imgsz(weights_path: Path) -> int:
    """Read native training `imgsz` from sibling `resolved_config.yaml` or `args.yaml`."""
    run_dir = weights_path.parent.parent
    rc = run_dir / "resolved_config.yaml"
    if rc.exists():
        cfg = yaml.safe_load(rc.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and "train" in cfg and "imgsz" in cfg["train"]:
            return int(cfg["train"]["imgsz"])
    ay = run_dir / "args.yaml"
    if ay.exists():
        cfg = yaml.safe_load(ay.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and "imgsz" in cfg:
            return int(cfg["imgsz"])
    return 640


def run_evaluation(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int | None = None,
    exp_name: str | None = None,
    out_dir: Path | None = None,
    batch: int = 8,
    workers: int = 4,
    device: str = "0",
    conf_op: float = 0.25,
) -> dict[str, Any]:
    """Run complete evaluation and persist `metrics_<split>.json` and `metrics_<split>.md`."""
    os.chdir(PROJECT_ROOT)
    weights_abs = resolve_path(weights_path)
    data_abs = resolve_path(data_yaml)
    assert weights_abs.exists(), f"Weights not found: {weights_abs}"
    assert data_abs.exists(), f"Dataset YAML not found: {data_abs}"

    eval_imgsz = int(imgsz) if imgsz is not None else infer_default_imgsz(weights_abs)
    name = exp_name or weights_abs.parent.parent.name
    target_dir = resolve_path(out_dir) if out_dir is not None else (PROJECT_ROOT / "outputs" / "eval" / name)
    target_dir.mkdir(parents=True, exist_ok=True)

    use_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    print(f"[EVAL] {name} | weights={safe_rel(weights_abs)} | split={split} | imgsz={eval_imgsz} | device={use_device}")

    model = YOLO(str(weights_abs))
    params = int(get_num_params(model.model))
    try:
        gflops = round(float(get_flops(model.model, imgsz=eval_imgsz)), 3)
    except Exception:
        gflops = 0.0

    val_res = model.val(
        data=str(data_abs),
        split=split,
        imgsz=eval_imgsz,
        batch=batch,
        workers=workers,
        device=use_device,
        plots=False,
        save_json=False,
        verbose=False,
    )

    pairs, names = load_split_images_and_labels(data_abs, split)
    gt_counts_by_cls: Counter[int] = Counter()
    total_gt_boxes = 0
    for _, lbl_p in pairs:
        g_cls, _ = load_yolo_gt_norm(lbl_p)
        for cid in g_cls.tolist():
            gt_counts_by_cls[cid] += 1
            total_gt_boxes += 1

    box_metrics = val_res.box
    overall_p = float(box_metrics.mp)
    overall_r = float(box_metrics.mr)
    overall_f1 = (2.0 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0
    overall_map50 = float(box_metrics.map50)
    overall_map50_95 = float(box_metrics.map)
    speed = getattr(val_res, "speed", {}) or {}
    infer_ms = float(speed.get("inference", 0.0))

    ap_cls_idx = [int(i) for i in getattr(box_metrics, "ap_class_index", [])]
    idx_lookup = {cid: pos for pos, cid in enumerate(ap_cls_idx)}
    per_class: list[dict[str, Any]] = []
    for cid in sorted(names.keys()):
        pos = idx_lookup.get(cid)
        if pos is not None:
            cp = float(box_metrics.p[pos])
            cr = float(box_metrics.r[pos])
            cf1 = float(box_metrics.f1[pos])
            cap50 = float(box_metrics.ap50[pos])
            cap = float(box_metrics.ap[pos])
        else:
            cp = cr = cf1 = cap50 = cap = 0.0
        per_class.append(
            {
                "class_id": cid,
                "class_name": names[cid],
                "gt_instances": int(gt_counts_by_cls[cid]),
                "precision": round(cp, 5),
                "recall": round(cr, 5),
                "f1": round(cf1, 5),
                "ap50": round(cap50, 5),
                "ap50_95": round(cap, 5),
            }
        )

    print(f"[EVAL] Computing S/M/L scale-stratified metrics across {len(pairs)} {split} images...")
    scale_metrics = evaluate_scale_stratified(
        model=model,
        pairs=pairs,
        names=names,
        imgsz=eval_imgsz,
        device=use_device,
        batch=batch,
        conf_op=conf_op,
    )

    report = {
        "experiment": name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "weights": safe_rel(weights_abs),
        "dataset_yaml": safe_rel(data_abs),
        "split": split,
        "num_images": len(pairs),
        "num_gt_boxes": total_gt_boxes,
        "imgsz": eval_imgsz,
        "device": use_device,
        "gpu_name": torch.cuda.get_device_name(0) if (use_device != "cpu" and torch.cuda.is_available()) else "CPU",
        "complexity": {
            "params": params,
            "params_m": round(params / 1e6, 3),
            "gflops": gflops,
            "preprocess_ms": round(float(speed.get("preprocess", 0.0)), 3),
            "inference_ms": round(infer_ms, 3),
            "postprocess_ms": round(float(speed.get("postprocess", 0.0)), 3),
            "fps_infer": round(1000.0 / infer_ms, 2) if infer_ms > 0 else 0.0,
        },
        "overall": {
            "precision": round(overall_p, 5),
            "recall": round(overall_r, 5),
            "f1": round(overall_f1, 5),
            "map50": round(overall_map50, 5),
            "map50_95": round(overall_map50_95, 5),
        },
        "scale_metrics": scale_metrics,
        "per_class": per_class,
    }

    json_path = target_dir / f"metrics_{split}.json"
    md_path = target_dir / f"metrics_{split}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_metrics_markdown(report), encoding="utf-8")

    print(
        f"[DONE] {name} ({split}) | P={overall_p:.4f} R={overall_r:.4f} F1={overall_f1:.4f} "
        f"mAP50={overall_map50:.4f} mAP50-95={overall_map50_95:.4f} | "
        f"Small AP50(macro)={scale_metrics['buckets']['small']['ap50_macro']:.4f} | "
        f"Infer={infer_ms:.2f} ms"
    )
    return report


def render_metrics_markdown(report: dict[str, Any]) -> str:
    ov = report["overall"]
    cx = report["complexity"]
    sd = report["scale_metrics"]["scale_definition"]
    bk = report["scale_metrics"]["buckets"]

    lines = [
        f"# 评估报告: `{report['experiment']}` ({report['split']} 集)",
        "",
        f"- **生成时间**：{report['timestamp']}",
        f"- **模型权重**：`{report['weights']}`",
        f"- **数据集配置**：`{report['dataset_yaml']}`（`{report['split']}` 集：`{report['num_images']}` 张图，`{report['num_gt_boxes']}` 个 GT 框）",
        f"- **评估分辨率**：`{report['imgsz']}` | **设备**：`{report['gpu_name']}`",
        "",
        "## 1. 整体性能与计算复杂度",
        "",
        "| Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Params (M) | GFLOPs | Inference (ms/img) | FPS |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {ov['precision']:.4f} | {ov['recall']:.4f} | {ov['f1']:.4f} | {ov['map50']:.4f} | "
        f"{ov['map50_95']:.4f} | {cx['params_m']:.3f} | {cx['gflops']:.2f} | {cx['inference_ms']:.2f} | {cx['fps_infer']:.1f} |",
        "",
        "## 2. 分尺度评估（Small / Medium / Large）",
        "",
        f"> 划分口径（分辨率无关 COCO-640 相对面积标准，`conf={sd['conf_operating_point']}`, `IoU={sd['iou_threshold']}`）：",
        f"> - **Small**: `{sd['small']}`",
        f"> - **Medium**: `{sd['medium']}`",
        f"> - **Large**: `{sd['large']}`",
        "",
        "| Scale | GT 框数 | Precision | Recall | F1 | AP@0.5 (Macro) | AP@0.5 (Micro) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sc in SCALE_NAMES:
        b = bk[sc]
        lines.append(
            f"| {sc.capitalize()} | {b['gt_count']} | {b['precision']:.4f} | {b['recall']:.4f} | "
            f"{b['f1']:.4f} | {b['ap50_macro']:.4f} | {b['ap50_micro']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. 逐类别性能（按 mAP@0.5:0.95 升序排列）",
            "",
            "| ID | 类别名称 | GT 数 | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(report["per_class"], key=lambda x: x["ap50_95"]):
        lines.append(
            f"| {row['class_id']} | `{row['class_name']}` | {row['gt_instances']} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | "
            f"{row['ap50']:.4f} | {row['ap50_95']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO11 weights on test split with S/M/L metrics.")
    parser.add_argument("--weights", type=str, required=True, help="Relative path to best.pt checkpoint.")
    parser.add_argument("--data", type=str, default="configs/dataset_track_a.yaml", help="Dataset YAML path.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=None, help="Eval image size (defaults to training imgsz).")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment output folder name.")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional custom output dir.")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--conf", type=float, default=0.25, help="Operating confidence for S/M/L P/R.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_evaluation(
        weights_path=Path(args.weights),
        data_yaml=Path(args.data),
        split=args.split,
        imgsz=args.imgsz,
        exp_name=args.exp_name,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        conf_op=args.conf,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
