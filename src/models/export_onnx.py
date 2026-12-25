#!/usr/bin/env python3
"""Export trained YOLO11 `.pt` weights to ONNX and benchmark speed & consistency.

Features:
- Checks offline simplifier availability (`onnxslim`/`onnxsim`) before export to
  prevent runtime `pip install` hangs in offline environments.
- Exports static ONNX (opset 17) at native training `imgsz` and copies it to
  `outputs/exports/<exp_name>.onnx`.
- Benchmarks PyTorch (GPU) vs. standalone ONNX Runtime across available providers
  (`CUDAExecutionProvider`, `CPUExecutionProvider`) on sampled test images.
- Verifies PyTorch vs. ONNX Runtime bounding-box consistency (match rate, mean/min IoU,
  max/mean confidence difference).
- Writes `outputs/eval/<exp_name>/onnx_benchmark.json` (strictly relative paths).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import (
    box_iou_matrix,
    infer_default_imgsz,
    load_split_images_and_labels,
    resolve_path,
    safe_rel,
)


def read_bgr_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def letterbox_square(bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float, float]:
    """Square letterbox matching Ultralytics `LetterBox(new_shape=(imgsz, imgsz), auto=False)`."""
    h, w = bgr.shape[:2]
    r = min(float(imgsz) / float(h), float(imgsz) / float(w))
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw = (imgsz - new_w) * 0.5
    dh = (imgsz - new_h) * 0.5

    if (w, h) != (new_w, new_h):
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, float(left), float(top)


def preprocess_onnx(bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float, float]:
    padded, r, pad_x, pad_y = letterbox_square(bgr, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...]), r, pad_x, pad_y


def postprocess_yolo_onnx(
    output: np.ndarray,
    orig_shape: tuple[int, int],
    ratio: float,
    pad_x: float,
    pad_y: float,
    conf_thres: float = 0.25,
    iou_thres: float = 0.60,
    max_det: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw YOLO11 ONNX output [1, 4+nc, N] into (xyxy, scores, class_ids)."""
    preds = output[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # [N, 4+nc]

    xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

    keep = scores >= conf_thres
    if not np.any(keep):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    xywh = xywh[keep]
    scores = scores[keep].astype(np.float32)
    cls_ids = cls_ids[keep].astype(np.int64)

    # xywh -> xyxy in letterbox space
    x1 = xywh[:, 0] - xywh[:, 2] * 0.5
    y1 = xywh[:, 1] - xywh[:, 3] * 0.5
    x2 = xywh[:, 0] + xywh[:, 2] * 0.5
    y2 = xywh[:, 1] + xywh[:, 3] * 0.5
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # Class-aware NMS using OpenCV NMSBoxes (class offset trick)
    max_coord = float(max(orig_shape)) + 4096.0
    offset = cls_ids.astype(np.float32)[:, None] * max_coord
    nms_boxes = np.stack(
        [
            boxes[:, 0] + offset[:, 0],
            boxes[:, 1] + offset[:, 0],
            boxes[:, 2] - boxes[:, 0],
            boxes[:, 3] - boxes[:, 1],
        ],
        axis=1,
    ).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thres, iou_thres)
    if len(idxs) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    idxs = np.array(idxs).reshape(-1)[:max_det]
    boxes = boxes[idxs]
    scores = scores[idxs]
    cls_ids = cls_ids[idxs]

    # Unscale back to original image pixels
    orig_h, orig_w = orig_shape
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / ratio, 0.0, float(orig_w))
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / ratio, 0.0, float(orig_h))
    return boxes.astype(np.float32), scores, cls_ids


def check_consistency(
    pt_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ort_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    iou_match: float = 0.50,
) -> dict[str, Any]:
    pt_total = ort_total = matched = 0
    ious: list[float] = []
    conf_diffs: list[float] = []

    for (pb, ps, pc), (ob, os_, oc) in zip(pt_preds, ort_preds):
        pt_total += len(pc)
        ort_total += len(oc)
        if len(pc) == 0 or len(oc) == 0:
            continue
        iou_mat = box_iou_matrix(ob, pb)
        used_pt = np.zeros((len(pc),), dtype=bool)
        for oi in np.argsort(-os_):
            mask = (pc == oc[oi]) & (~used_pt)
            if not np.any(mask):
                continue
            cand = np.where(mask, iou_mat[oi], -1.0)
            best_pi = int(np.argmax(cand))
            best_iou = float(cand[best_pi])
            if best_iou >= iou_match:
                used_pt[best_pi] = True
                matched += 1
                ious.append(best_iou)
                conf_diffs.append(abs(float(os_[oi]) - float(ps[best_pi])))

    denom = max(pt_total, ort_total, 1)
    return {
        "pt_total_boxes": pt_total,
        "ort_total_boxes": ort_total,
        "matched_boxes": matched,
        "box_match_rate": round(matched / float(denom), 5),
        "mean_matched_iou": round(float(np.mean(ious)), 5) if ious else 0.0,
        "min_matched_iou": round(float(np.min(ious)), 5) if ious else 0.0,
        "mean_abs_conf_diff": round(float(np.mean(conf_diffs)), 5) if conf_diffs else 0.0,
        "max_abs_conf_diff": round(float(np.max(conf_diffs)), 5) if conf_diffs else 0.0,
    }


def benchmark_pytorch(
    model: YOLO,
    imgs_bgr: list[np.ndarray],
    imgsz: int,
    conf: float,
    iou: float,
    warmup: int,
    device: str,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    use_cuda = device != "cpu" and torch.cuda.is_available()
    for i in range(min(warmup, len(imgs_bgr))):
        _ = model.predict(source=imgs_bgr[i], imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    if use_cuda:
        torch.cuda.synchronize()

    times_ms: list[float] = []
    preds_out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for bgr in imgs_bgr:
        t0 = time.perf_counter()
        res = model.predict(source=bgr, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
        if use_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        bobj = res.boxes
        if bobj is not None and len(bobj) > 0:
            preds_out.append(
                (
                    bobj.xyxy.detach().cpu().numpy().astype(np.float32),
                    bobj.conf.detach().cpu().numpy().astype(np.float32),
                    bobj.cls.detach().cpu().numpy().astype(np.int64),
                )
            )
        else:
            preds_out.append(
                (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64))
            )

    mean_ms = float(np.mean(times_ms))
    return (
        {
            "backend": f"PyTorch ({'CUDA' if use_cuda else 'CPU'})",
            "device": torch.cuda.get_device_name(0) if use_cuda else "CPU",
            "num_samples": len(imgs_bgr),
            "end_to_end_ms": round(mean_ms, 3),
            "std_ms": round(float(np.std(times_ms)), 3),
            "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
        },
        preds_out,
    )


def benchmark_onnx_provider(
    onnx_path: Path,
    provider: str,
    imgs_bgr: list[np.ndarray],
    imgsz: int,
    conf: float,
    iou: float,
    warmup: int,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=[provider])
    input_name = sess.get_inputs()[0].name

    # Warmup
    dummy, _, _, _ = preprocess_onnx(imgs_bgr[0], imgsz)
    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy})

    sess_ms: list[float] = []
    e2e_ms: list[float] = []
    preds_out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for bgr in imgs_bgr:
        t0 = time.perf_counter()
        blob, r, px, py = preprocess_onnx(bgr, imgsz)
        ts = time.perf_counter()
        out = sess.run(None, {input_name: blob})[0]
        sess_ms.append((time.perf_counter() - ts) * 1000.0)
        decoded = postprocess_yolo_onnx(out, bgr.shape[:2], r, px, py, conf_thres=conf, iou_thres=iou)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        preds_out.append(decoded)

    mean_e2e = float(np.mean(e2e_ms))
    mean_sess = float(np.mean(sess_ms))
    return (
        {
            "backend": f"ONNX Runtime ({provider})",
            "provider": provider,
            "num_samples": len(imgs_bgr),
            "session_only_ms": round(mean_sess, 3),
            "end_to_end_ms": round(mean_e2e, 3),
            "std_e2e_ms": round(float(np.std(e2e_ms)), 3),
            "fps_session_only": round(1000.0 / mean_sess, 2) if mean_sess > 0 else 0.0,
            "fps_end_to_end": round(1000.0 / mean_e2e, 2) if mean_e2e > 0 else 0.0,
        },
        preds_out,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO11 .pt to ONNX and benchmark speed & consistency.")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, default="configs/dataset_track_a.yaml")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--export-dir", type=str, default="outputs/exports")
    parser.add_argument("--num-samples", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    os.chdir(PROJECT_ROOT)
    args = parse_args()
    weights_abs = resolve_path(args.weights)
    assert weights_abs.exists(), f"Weights not found: {weights_abs}"
    data_abs = resolve_path(args.data)

    eval_imgsz = int(args.imgsz) if args.imgsz is not None else infer_default_imgsz(weights_abs)
    name = args.exp_name or weights_abs.parent.parent.name
    eval_out = resolve_path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "outputs" / "eval" / name)
    export_dir = resolve_path(args.export_dir)
    eval_out.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    has_slim = importlib.util.find_spec("onnxslim") is not None
    has_sim = importlib.util.find_spec("onnxsim") is not None
    use_simplify = has_slim or has_sim
    simplify_note = (
        "applied"
        if use_simplify
        else "skipped offline (neither onnxslim nor onnxsim is installed; avoids pip install hang)"
    )
    print(f"[EXPORT] {name} | imgsz={eval_imgsz} | opset=17 | simplify={use_simplify} ({simplify_note})")

    pt_model = YOLO(str(weights_abs))
    exported_raw = Path(
        pt_model.export(
            format="onnx",
            imgsz=eval_imgsz,
            opset=17,
            simplify=use_simplify,
            dynamic=False,
            nms=False,
        )
    )
    final_onnx = export_dir / f"{name}.onnx"
    shutil.copy2(exported_raw, final_onnx)
    # Remove duplicate beside weights only if different path? Keep clean by leaving export dir copy & noting both
    pt_size_mb = round(weights_abs.stat().st_size / (1024.0**2), 2)
    onnx_size_mb = round(final_onnx.stat().st_size / (1024.0**2), 2)
    print(f"[EXPORT] Saved ONNX: {safe_rel(final_onnx)} ({onnx_size_mb:.2f} MB vs PT {pt_size_mb:.2f} MB)")

    # Sample test images deterministically
    pairs, _ = load_split_images_and_labels(data_abs, args.split)
    rng = random.Random(args.seed)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)
    chosen = [pairs[i][0] for i in indices[: min(args.num_samples, len(pairs))]]
    imgs_bgr = [read_bgr_unicode(p) for p in chosen]

    # 1. PyTorch benchmark
    pt_device = "0" if torch.cuda.is_available() else "cpu"
    print(f"[BENCH] Benchmarking PyTorch ({'CUDA' if pt_device == '0' else 'CPU'}) on {len(imgs_bgr)} test images...")
    pt_bench_model = YOLO(str(weights_abs))
    pt_stats, pt_preds = benchmark_pytorch(
        pt_bench_model, imgs_bgr, eval_imgsz, args.conf, args.iou, args.warmup, pt_device
    )

    # 2. ONNX Runtime benchmarks across available local providers
    available_providers = ort.get_available_providers()
    target_providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available_providers]
    ort_results: list[dict[str, Any]] = []
    consistency_map: dict[str, Any] = {}
    for prov in target_providers:
        print(f"[BENCH] Benchmarking ONNX Runtime ({prov}) on {len(imgs_bgr)} test images...")
        st, o_preds = benchmark_onnx_provider(
            final_onnx, prov, imgs_bgr, eval_imgsz, args.conf, args.iou, args.warmup
        )
        cons = check_consistency(pt_preds, o_preds, iou_match=0.50)
        st["consistency_vs_pytorch"] = cons
        ort_results.append(st)
        consistency_map[prov] = cons

    report = {
        "experiment": name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "weights_pt": safe_rel(weights_abs),
        "weights_onnx": safe_rel(final_onnx),
        "pt_size_mb": pt_size_mb,
        "onnx_size_mb": onnx_size_mb,
        "imgsz": eval_imgsz,
        "opset": 17,
        "simplify_requested": True,
        "simplify_applied": use_simplify,
        "simplify_note": simplify_note,
        "dataset_yaml": safe_rel(data_abs),
        "split": args.split,
        "num_benchmark_samples": len(imgs_bgr),
        "warmup_runs": args.warmup,
        "conf": args.conf,
        "iou": args.iou,
        "seed": args.seed,
        "ort_available_providers": available_providers,
        "cuda_provider_available": "CUDAExecutionProvider" in available_providers,
        "pytorch_benchmark": pt_stats,
        "onnx_runtime_benchmarks": ort_results,
    }

    out_json = eval_out / "onnx_benchmark.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[DONE] Benchmark written to: {safe_rel(out_json)}")
    print(f"  PyTorch ({pt_stats['device']}): {pt_stats['end_to_end_ms']:.2f} ms/img ({pt_stats['fps']:.1f} FPS)")
    for r in ort_results:
        c = r["consistency_vs_pytorch"]
        print(
            f"  ORT {r['provider']}: sess={r['session_only_ms']:.2f} ms ({r['fps_session_only']:.1f} FPS), "
            f"e2e={r['end_to_end_ms']:.2f} ms ({r['fps_end_to_end']:.1f} FPS) | "
            f"match={c['box_match_rate']*100:.2f}%, meanIoU={c['mean_matched_iou']:.4f}, "
            f"maxConfDiff={c['max_abs_conf_diff']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
