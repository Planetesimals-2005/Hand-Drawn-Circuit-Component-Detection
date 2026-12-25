"""Decoupled dual-backend (PyTorch .pt / ONNX Runtime .onnx) inference engine.

All model discovery, caching, preprocessing integration, coordinate unscaling,
BOM aggregation, and server-side annotated rendering live strictly in this module.
FastAPI routes and the Web UI never import Ultralytics, PyTorch, or ONNX Runtime.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.export_onnx import postprocess_yolo_onnx, preprocess_onnx
from src.preprocess.circuit_enhance import VALID_MODES, enhance_circuit_image

# 17 distinct high-contrast colors for academic circuit visualization
CLASS_COLORS_HEX: list[str] = [
    "#2563eb",  # 0 Resistor - royal blue
    "#16a34a",  # 1 Inductor - emerald
    "#ea580c",  # 2 Capacitor - vivid orange
    "#7c3aed",  # 3 GND - violet
    "#0891b2",  # 4 Wire Crossover - cyan
    "#dc2626",  # 5 V-DC - crimson
    "#ca8a04",  # 6 Diode - amber-gold
    "#0d9488",  # 7 I-DC - teal
    "#db2777",  # 8 Op-Amp - magenta
    "#4f46e5",  # 9 V-DC (one port) - indigo
    "#65a30d",  # 10 BJT-NPN - lime-green
    "#b91c1c",  # 11 V-AC - dark red
    "#9333ea",  # 12 Zener Diode - purple
    "#0284c7",  # 13 BJT-PNP - sky blue
    "#c2410c",  # 14 I-AC - burnt orange
    "#475569",  # 15 MOSFET-N - slate
    "#be123c",  # 16 MOSFET-P - rose
]


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def get_class_color_hex(class_id: int) -> str:
    return CLASS_COLORS_HEX[int(class_id) % len(CLASS_COLORS_HEX)]


def read_image_bgr_unicode(path: Path) -> np.ndarray:
    """Safely read BGR uint8 image from Windows paths with spaces or Unicode."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into BGR uint8 numpy array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码上传的图像文件，请确认格式为 JPG/PNG/BMP/WEBP。")
    return img


def _infer_imgsz_from_path(path: Path, is_onnx: bool = False) -> int:
    """Read native imgsz from sibling experiment config or benchmark report."""
    if not is_onnx:
        run_dir = path.parent.parent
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
    else:
        bench = PROJECT_ROOT / "outputs" / "eval" / path.stem / "onnx_benchmark.json"
        if bench.exists():
            data = json.loads(bench.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "imgsz" in data:
                return int(data["imgsz"])
    name = path.stem.lower() + " " + path.parent.parent.name.lower()
    if "1024" in name:
        return 1024
    return 640


def _infer_track_label(name: str) -> str:
    low = name.lower()
    if "track_b" in low:
        return "Track B (9类)"
    return "Track A (17类)"


def _format_friendly_label(exp_name: str, backend: str, device: str, imgsz: int) -> str:
    m = re.match(r"exp(\d+)_track_([ab])_(.+)", exp_name, re.IGNORECASE)
    if m:
        num = m.group(1)
        track = m.group(2).upper()
        tail = m.group(3).upper()
        tail = (
            tail.replace("YOLO11N", "YOLO11n")
            .replace("YOLO11S", "YOLO11s")
            .replace("YOLO11M", "YOLO11m")
            .replace("_", " ")
        )
        base = f"Exp{num} [Track {track}] {tail}"
    else:
        base = exp_name
    return f"{base} (.{backend} {device} · {imgsz})"


def _load_fallback_class_names(nc: int) -> dict[int, str]:
    cm_path = PROJECT_ROOT / "configs" / "class_mapping.yaml"
    if cm_path.exists():
        cfg = yaml.safe_load(cm_path.read_text(encoding="utf-8"))
        if nc == 9 and "track_b_unified" in cfg:
            return {int(k): str(v) for k, v in cfg["track_b_unified"]["names"].items()}
        if nc == 17 and "track_a_digitize" in cfg:
            return {int(k): str(v) for k, v in cfg["track_a_digitize"]["names"].items()}
    return {i: f"class_{i}" for i in range(nc)}


def _parse_ort_names(session: ort.InferenceSession) -> dict[int, str]:
    meta = session.get_modelmeta().custom_metadata_map or {}
    raw_names = meta.get("names")
    if raw_names:
        try:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, dict):
                return {int(k): str(v) for k, v in parsed.items()}
            if isinstance(parsed, list):
                return {i: str(v) for i, v in enumerate(parsed)}
        except Exception:
            pass
    out_shape = session.get_outputs()[0].shape
    # Typical YOLO11 ONNX shape: [1, 4+nc, N]
    nc = 17
    if isinstance(out_shape, (list, tuple)) and len(out_shape) == 3 and isinstance(out_shape[1], int):
        nc = max(1, int(out_shape[1]) - 4)
    return _load_fallback_class_names(nc)


class CircuitDetectionEngine:
    """Thread-safe dual-backend detector supporting PyTorch `.pt` and ONNX Runtime `.onnx`."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        self.cuda_available = torch.cuda.is_available()
        self.gpu_name = torch.cuda.get_device_name(0) if self.cuda_available else "CPU"
        self.ort_providers = ort.get_available_providers()
        self.ort_has_cuda = "CUDAExecutionProvider" in self.ort_providers

        self._lock = threading.Lock()
        self._active_rel_path: str | None = None
        self._active_meta: dict[str, Any] | None = None
        self._pt_model: YOLO | None = None
        self._ort_session: ort.InferenceSession | None = None
        self._ort_input_name: str = "images"
        self._names: dict[int, str] = {}

    def get_hardware_info(self) -> dict[str, Any]:
        return {
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "ort_providers": self.ort_providers,
            "ort_cuda_available": self.ort_has_cuda,
        }

    def discover_models(self) -> list[dict[str, Any]]:
        """Auto-scan `outputs/runs/*/weights/best.pt` and `outputs/exports/*.onnx`."""
        models: list[dict[str, Any]] = []

        runs_dir = self.project_root / "outputs" / "runs"
        if runs_dir.exists():
            for pt_path in sorted(runs_dir.glob("*/weights/best.pt")):
                exp_name = pt_path.parent.parent.name
                if exp_name.lower().endswith("_smoke"):
                    continue
                imgsz = _infer_imgsz_from_path(pt_path, is_onnx=False)
                dev = "GPU" if self.cuda_available else "CPU"
                rel = pt_path.relative_to(self.project_root).as_posix()
                models.append(
                    {
                        "rel_path": rel,
                        "exp_name": exp_name,
                        "label": _format_friendly_label(exp_name, "pt", dev, imgsz),
                        "backend": "pt",
                        "device": dev,
                        "default_imgsz": imgsz,
                        "track": _infer_track_label(exp_name),
                        "size_mb": round(pt_path.stat().st_size / (1024.0**2), 2),
                    }
                )

        exports_dir = self.project_root / "outputs" / "exports"
        if exports_dir.exists():
            for onnx_path in sorted(exports_dir.glob("*.onnx")):
                exp_name = onnx_path.stem
                imgsz = _infer_imgsz_from_path(onnx_path, is_onnx=True)
                dev = "GPU" if self.ort_has_cuda else "CPU"
                rel = onnx_path.relative_to(self.project_root).as_posix()
                models.append(
                    {
                        "rel_path": rel,
                        "exp_name": exp_name,
                        "label": _format_friendly_label(exp_name, "onnx", dev, imgsz),
                        "backend": "onnx",
                        "device": dev,
                        "default_imgsz": imgsz,
                        "track": _infer_track_label(exp_name),
                        "size_mb": round(onnx_path.stat().st_size / (1024.0**2), 2),
                    }
                )

        def _sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
            # Prefer exp04 .pt as default best model
            is_exp04_pt = 0 if ("exp04" in item["exp_name"].lower() and item["backend"] == "pt") else 1
            is_pt = 0 if item["backend"] == "pt" else 1
            return (is_exp04_pt, is_pt, item["exp_name"].lower())

        models.sort(key=_sort_key)
        return models

    def get_default_model_path(self) -> str | None:
        models = self.discover_models()
        return models[0]["rel_path"] if models else None

    def _validate_and_find_model(self, rel_path: str | None) -> dict[str, Any]:
        models = self.discover_models()
        if not models:
            raise FileNotFoundError("未在 outputs/runs/ 或 outputs/exports/ 下找到任何可用模型权重。")
        if not rel_path:
            return models[0]
        norm = Path(rel_path).as_posix()
        for m in models:
            if m["rel_path"] == norm:
                return m
        raise ValueError(f"请求的模型权重不在允许的模型列表中: {rel_path}")

    def _ensure_loaded_unlocked(self, model_meta: dict[str, Any]) -> None:
        rel_path = model_meta["rel_path"]
        if self._active_rel_path == rel_path and (
            (model_meta["backend"] == "pt" and self._pt_model is not None)
            or (model_meta["backend"] == "onnx" and self._ort_session is not None)
        ):
            return

        abs_path = (self.project_root / rel_path).resolve()
        if self.project_root not in abs_path.parents or not abs_path.is_file():
            raise FileNotFoundError(f"模型文件不存在或路径非法: {rel_path}")

        self._pt_model = None
        self._ort_session = None

        if model_meta["backend"] == "pt":
            model = YOLO(str(abs_path))
            raw_names = getattr(model, "names", {}) or {}
            if isinstance(raw_names, list):
                self._names = {i: str(v) for i, v in enumerate(raw_names)}
            else:
                self._names = {int(k): str(v) for k, v in raw_names.items()}
            self._pt_model = model
        else:
            provider = "CUDAExecutionProvider" if self.ort_has_cuda else "CPUExecutionProvider"
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(abs_path), sess_options=opts, providers=[provider])
            self._ort_session = sess
            self._ort_input_name = sess.get_inputs()[0].name
            self._names = _parse_ort_names(sess)

        self._active_rel_path = rel_path
        self._active_meta = dict(model_meta)

    def load_model(self, rel_path: str | None = None) -> dict[str, Any]:
        with self._lock:
            meta = self._validate_and_find_model(rel_path)
            self._ensure_loaded_unlocked(meta)
            return dict(meta)

    def detect(
        self,
        image_bgr: np.ndarray,
        model_path: str | None = None,
        conf: float = 0.25,
        iou: float = 0.60,
        preprocess_mode: str = "raw",
        imgsz: int | None = None,
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Run unified preprocessing + detection + BOM aggregation.

        Returns:
            (structured_result_dict, enhanced_bgr_image)
        """
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError("输入图像必须是 3 通道 BGR 图像。")
        if preprocess_mode not in VALID_MODES:
            raise ValueError(f"不支持的预处理模式 '{preprocess_mode}'，可选: {VALID_MODES}")

        conf = float(min(max(conf, 0.01), 0.99))
        iou = float(min(max(iou, 0.05), 0.95))
        orig_h, orig_w = image_bgr.shape[:2]

        t_pre0 = time.perf_counter()
        enh_bgr = enhance_circuit_image(image_bgr, mode=preprocess_mode)  # type: ignore[arg-type]
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

        with self._lock:
            meta = self._validate_and_find_model(model_path)
            self._ensure_loaded_unlocked(meta)
            use_imgsz = int(imgsz) if imgsz is not None else int(meta["default_imgsz"])

            t_inf0 = time.perf_counter()
            if meta["backend"] == "pt":
                assert self._pt_model is not None
                dev = "0" if self.cuda_available else "cpu"
                res = self._pt_model.predict(
                    source=enh_bgr,
                    imgsz=use_imgsz,
                    conf=conf,
                    iou=iou,
                    device=dev,
                    verbose=False,
                )[0]
                if self.cuda_available:
                    torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0

                bobj = res.boxes
                if bobj is not None and len(bobj) > 0:
                    boxes = bobj.xyxy.detach().cpu().numpy().astype(np.float32)
                    scores = bobj.conf.detach().cpu().numpy().astype(np.float32)
                    cls_ids = bobj.cls.detach().cpu().numpy().astype(np.int64)
                else:
                    boxes = np.zeros((0, 4), dtype=np.float32)
                    scores = np.zeros((0,), dtype=np.float32)
                    cls_ids = np.zeros((0,), dtype=np.int64)
            else:
                assert self._ort_session is not None
                blob, ratio, pad_x, pad_y = preprocess_onnx(enh_bgr, use_imgsz)
                raw_out = self._ort_session.run(None, {self._ort_input_name: blob})[0]
                boxes, scores, cls_ids = postprocess_yolo_onnx(
                    raw_out,
                    (orig_h, orig_w),
                    ratio,
                    pad_x,
                    pad_y,
                    conf_thres=conf,
                    iou_thres=iou,
                )
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0

            names_copy = dict(self._names)

        # Sort detections by descending confidence
        order = np.argsort(-scores) if len(scores) > 0 else np.array([], dtype=np.int64)
        detections: list[dict[str, Any]] = []
        bom_acc: dict[int, list[float]] = defaultdict(list)

        for det_id, idx in enumerate(order.tolist(), start=1):
            x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
            x1 = min(max(x1, 0.0), float(orig_w))
            y1 = min(max(y1, 0.0), float(orig_h))
            x2 = min(max(x2, 0.0), float(orig_w))
            y2 = min(max(y2, 0.0), float(orig_h))
            cid = int(cls_ids[idx])
            cf = float(scores[idx])
            cname = names_copy.get(cid, f"class_{cid}")
            color_hex = get_class_color_hex(cid)
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5

            detections.append(
                {
                    "id": det_id,
                    "class_id": cid,
                    "class_name": cname,
                    "color_hex": color_hex,
                    "confidence": round(cf, 4),
                    "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "center_xy": [round(cx, 1), round(cy, 1)],
                }
            )
            bom_acc[cid].append(cf)

        bom: list[dict[str, Any]] = []
        for cid, conf_list in bom_acc.items():
            bom.append(
                {
                    "class_id": cid,
                    "class_name": names_copy.get(cid, f"class_{cid}"),
                    "color_hex": get_class_color_hex(cid),
                    "count": len(conf_list),
                    "avg_confidence": round(float(np.mean(conf_list)), 4),
                }
            )
        bom.sort(key=lambda r: (-r["count"], r["class_name"]))

        total_ms = preprocess_ms + inference_ms
        result: dict[str, Any] = {
            "detections": detections,
            "bom": bom,
            "total_count": len(detections),
            "image_size": {"width": int(orig_w), "height": int(orig_h)},
            "timing": {
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "total_ms": round(total_ms, 2),
                "fps": round(1000.0 / inference_ms, 1) if inference_ms > 0 else 0.0,
            },
            "model_info": {
                "rel_path": meta["rel_path"],
                "exp_name": meta["exp_name"],
                "label": meta["label"],
                "backend": meta["backend"],
                "device": meta["device"],
                "imgsz": use_imgsz,
                "track": meta["track"],
            },
            "preprocess_mode": preprocess_mode,
            "conf_threshold": conf,
            "iou_threshold": iou,
        }
        return result, enh_bgr

    @staticmethod
    def render_annotated_image(
        image_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        highlight_class_id: int | None = None,
    ) -> np.ndarray:
        """Render high-resolution annotated image with crisp boxes and labels."""
        canvas = image_bgr.copy()
        h, w = canvas.shape[:2]
        base_thick = max(2, int(round(min(w, h) / 420.0)))
        fscale = max(0.48, min(0.85, max(w, h) / 2100.0))

        # Draw non-highlighted boxes first (dimmed overlay when highlight active)
        if highlight_class_id is not None:
            dim_layer = canvas.copy()
            for det in detections:
                if int(det["class_id"]) == int(highlight_class_id):
                    continue
                x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
                color = hex_to_bgr(det.get("color_hex", "#64748b"))
                cv2.rectangle(dim_layer, (x1, y1), (x2, y2), color, max(1, base_thick - 1))
            canvas = cv2.addWeighted(dim_layer, 0.25, canvas, 0.75, 0)

        for det in detections:
            cid = int(det["class_id"])
            if highlight_class_id is not None and cid != int(highlight_class_id):
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
            color = hex_to_bgr(det.get("color_hex", get_class_color_hex(cid)))
            thick = base_thick + (1 if highlight_class_id is not None else 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)

            label = f"{det['class_name']} {det['confidence']:.2f}"
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fscale, 1)
            ty1 = max(0, y1 - th - bl - 6)
            ty2 = ty1 + th + bl + 6
            tx2 = min(w, x1 + tw + 8)
            cv2.rectangle(canvas, (x1, ty1), (tx2, ty2), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ty2 - bl - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                fscale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas

    @staticmethod
    def format_bom_csv(result: dict[str, Any], source_name: str = "image") -> bytes:
        """Export BOM summary table as UTF-8-SIG CSV (Excel friendly on Windows)."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["source_image", "class_id", "class_name", "count", "avg_confidence"])
        for row in result.get("bom", []):
            writer.writerow(
                [
                    source_name,
                    row["class_id"],
                    row["class_name"],
                    row["count"],
                    f"{row['avg_confidence']:.4f}",
                ]
            )
        writer.writerow([source_name, "", "TOTAL", result.get("total_count", 0), ""])
        return buf.getvalue().encode("utf-8-sig")
