#!/usr/bin/env python3
"""FastAPI backend serving the Hand-Drawn Circuit Component Detection Web UI.

Strictly decoupled from ML inference: delegates all detection, preprocessing,
and annotated rendering to `src.inference.engine.CircuitDetectionEngine`.

Launch:
    uvicorn app.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.engine import (
    CircuitDetectionEngine,
    decode_image_bytes,
    get_class_color_hex,
    get_class_name_cn,
    read_image_bgr_unicode,
)

STATIC_DIR = PROJECT_ROOT / "app" / "static"

app = FastAPI(
    title="手绘电路图元器件检测系统 API",
    description="基于 YOLO11 的手绘电路图元器件检测、增强预处理与 BOM 统计服务",
    version="1.0.0",
)
engine = CircuitDetectionEngine(project_root=PROJECT_ROOT)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _build_builtin_samples() -> list[dict[str, str]]:
    """Curate 4 read-only representative test samples (2 Digitize-HCD + 2 CGHD1152)."""
    ta_dir = PROJECT_ROOT / "data" / "processed" / "track_a_digitize" / "images" / "test"
    tb_dir = PROJECT_ROOT / "data" / "processed" / "track_b_unified" / "images" / "test"

    ta_all = sorted(ta_dir.glob("*.jpg")) if ta_dir.exists() else []
    tb_cghd_all = sorted(tb_dir.glob("cghd_*.jpg")) if tb_dir.exists() else []

    def _pick(preferred: Path, fallback_list: list[Path], idx: int) -> Path | None:
        if preferred.exists():
            return preferred
        if idx < len(fallback_list):
            return fallback_list[idx]
        return fallback_list[0] if fallback_list else None

    specs = [
        (
            "dig_white_1",
            "白纸基础电路 1",
            "扫描白纸 · 多类元件",
            _pick(ta_dir / "digitize_circuit_1004.jpg", ta_all, 0),
        ),
        (
            "dig_white_2",
            "白纸复杂电路 2",
            "扫描白纸 · 复杂拓扑",
            _pick(ta_dir / "digitize_circuit_254.jpg", ta_all, 1),
        ),
        (
            "cghd_shadow_1",
            "实拍强阴影 1",
            "手机拍摄 · 强烈阴影",
            _pick(tb_dir / "cghd_C110_D1_P1.jpg", tb_cghd_all, 0),
        ),
        (
            "cghd_shadow_2",
            "实拍牛皮纸阴影 2",
            "手机拍摄 · 低对比暗背景",
            _pick(tb_dir / "cghd_C70_D1_P1.jpg", tb_cghd_all, 1),
        ),
    ]
    out: list[dict[str, str]] = []
    for sid, title, subtitle, p in specs:
        if p is not None and p.exists():
            out.append(
                {
                    "id": sid,
                    "title": title,
                    "subtitle": subtitle,
                    "filename": p.name,
                    "rel_path": p.relative_to(PROJECT_ROOT).as_posix(),
                    "image_url": f"/api/samples/{sid}/image",
                }
            )
    return out


def _get_sample_map() -> dict[str, dict[str, str]]:
    return {s["id"]: s for s in _build_builtin_samples()}


def _encode_bgr_data_url(bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败。")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


async def _load_input_image(file: UploadFile | None, sample_id: str | None) -> tuple[np.ndarray, str]:
    if file is not None and file.filename:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="上传文件为空。")
        try:
            bgr = decode_image_bytes(raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return bgr, Path(file.filename).name

    if sample_id:
        smap = _get_sample_map()
        if sample_id not in smap:
            raise HTTPException(status_code=404, detail=f"未找到示例图 ID: {sample_id}")
        sample_path = PROJECT_ROOT / smap[sample_id]["rel_path"]
        return read_image_bgr_unicode(sample_path), smap[sample_id]["filename"]

    raise HTTPException(status_code=400, detail="请上传图像文件或选择内置示例图。")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="前端页面 app/static/index.html 不存在。")
    return FileResponse(str(index_path))


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    models = engine.discover_models()
    hw = engine.get_hardware_info()
    return {
        "status": "ok",
        "cuda_available": hw["cuda_available"],
        "gpu_name": hw["gpu_name"],
        "ort_providers": hw["ort_providers"],
        "ort_cuda_available": hw["ort_cuda_available"],
        "num_models": len(models),
        "default_model": models[0] if models else None,
    }


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    models = engine.discover_models()
    return {
        "default_model_path": models[0]["rel_path"] if models else None,
        "models": models,
    }


@app.get("/api/samples")
def api_samples() -> dict[str, Any]:
    return {"samples": _build_builtin_samples()}


@app.get("/api/samples/{sample_id}/image")
def api_sample_image(sample_id: str) -> Response:
    smap = _get_sample_map()
    if sample_id not in smap:
        raise HTTPException(status_code=404, detail=f"未找到示例图: {sample_id}")
    img_path = PROJECT_ROOT / smap[sample_id]["rel_path"]
    return Response(content=img_path.read_bytes(), media_type="image/jpeg")


@app.post("/api/detect")
async def api_detect(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    model_path: str | None = Form(default=None),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.60),
    preprocess_mode: str = Form(default="raw"),
) -> dict[str, Any]:
    bgr, source_name = await _load_input_image(file, sample_id)
    try:
        result, enh_bgr = engine.detect(
            image_bgr=bgr,
            model_path=model_path or None,
            conf=conf,
            iou=iou,
            preprocess_mode=preprocess_mode,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["source_name"] = source_name
    result["raw_image_b64"] = _encode_bgr_data_url(bgr)
    result["enhanced_image_b64"] = _encode_bgr_data_url(enh_bgr)
    return result


@app.post("/api/detect_batch")
async def api_detect_batch(
    files: list[UploadFile] = File(...),
    model_path: str | None = Form(default=None),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.60),
    preprocess_mode: str = Form(default="raw"),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="批量检测至少需要上传 1 张图像。")

    items: list[dict[str, Any]] = []
    agg_counts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"class_id": 0, "class_name": "", "class_name_cn": "", "color_hex": "#2563eb", "count": 0, "conf_sum": 0.0}
    )
    total_components = 0
    total_infer_ms = 0.0
    model_info: dict[str, Any] | None = None

    for uf in files:
        raw_bytes = await uf.read()
        fname = Path(uf.filename or "image.jpg").name
        try:
            bgr = decode_image_bytes(raw_bytes)
            res, _ = engine.detect(
                image_bgr=bgr,
                model_path=model_path or None,
                conf=conf,
                iou=iou,
                preprocess_mode=preprocess_mode,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=f"{fname}: {exc}") from exc

        model_info = res["model_info"]
        total_components += int(res["total_count"])
        total_infer_ms += float(res["timing"]["inference_ms"])
        for row in res["bom"]:
            cname = row["class_name"]
            entry = agg_counts[cname]
            entry["class_id"] = row["class_id"]
            entry["class_name"] = cname
            entry["class_name_cn"] = row.get("class_name_cn") or get_class_name_cn(cname)
            entry["color_hex"] = row.get("color_hex", get_class_color_hex(row["class_id"]))
            entry["count"] += int(row["count"])
            entry["conf_sum"] += float(row["avg_confidence"]) * int(row["count"])

        items.append(
            {
                "source_name": fname,
                "total_count": res["total_count"],
                "image_size": res["image_size"],
                "timing": res["timing"],
                "bom": res["bom"],
                "detections": res["detections"],
            }
        )

    aggregate_bom = []
    for entry in agg_counts.values():
        cnt = entry["count"]
        aggregate_bom.append(
            {
                "class_id": entry["class_id"],
                "class_name": entry["class_name"],
                "class_name_cn": entry["class_name_cn"] or get_class_name_cn(entry["class_name"]),
                "color_hex": entry["color_hex"],
                "count": cnt,
                "avg_confidence": round(entry["conf_sum"] / float(cnt), 4) if cnt > 0 else 0.0,
            }
        )
    aggregate_bom.sort(key=lambda r: (-r["count"], r["class_name"]))

    return {
        "total_images": len(items),
        "total_components": total_components,
        "total_inference_ms": round(total_infer_ms, 2),
        "model_info": model_info,
        "preprocess_mode": preprocess_mode,
        "aggregate_bom": aggregate_bom,
        "items": items,
    }


@app.post("/api/export")
async def api_export(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    export_format: str = Form(default="png"),
    model_path: str | None = Form(default=None),
    conf: float = Form(default=0.25),
    iou: float = Form(default=0.60),
    preprocess_mode: str = Form(default="raw"),
    highlight_class_id: int | None = Form(default=None),
) -> Response:
    fmt = export_format.lower().strip()
    if fmt not in {"png", "csv", "json"}:
        raise HTTPException(status_code=400, detail="export_format 仅支持 png / csv / json。")

    bgr, source_name = await _load_input_image(file, sample_id)
    stem = Path(source_name).stem
    try:
        result, enh_bgr = engine.detect(
            image_bgr=bgr,
            model_path=model_path or None,
            conf=conf,
            iou=iou,
            preprocess_mode=preprocess_mode,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result["source_name"] = source_name

    if fmt == "png":
        vis = engine.render_annotated_image(enh_bgr, result["detections"], highlight_class_id=highlight_class_id)
        ok, buf = cv2.imencode(".png", vis)
        if not ok:
            raise HTTPException(status_code=500, detail="PNG 编码失败。")
        dl_name = quote(f"{stem}_detected.png")
        return Response(
            content=buf.tobytes(),
            media_type="image/png",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{dl_name}"},
        )

    if fmt == "csv":
        csv_bytes = engine.format_bom_csv(result, source_name=source_name)
        dl_name = quote(f"{stem}_bom.csv")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{dl_name}"},
        )

    json_bytes = json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
    dl_name = quote(f"{stem}_result.json")
    return Response(
        content=json_bytes,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{dl_name}"},
    )
