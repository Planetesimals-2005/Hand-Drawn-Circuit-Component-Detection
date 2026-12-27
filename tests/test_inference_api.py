"""End-to-end tests for the decoupled inference engine and FastAPI API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app)


def test_index_and_static_assets() -> None:
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "手绘电路图元器件检测系统" in r_index.text

    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200
    assert "--accent" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "/api/detect" in r_js.text


def test_health_endpoint() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "cuda_available" in data
    assert "gpu_name" in data
    assert data["num_models"] >= 1
    assert data["default_model"] is not None


def test_models_endpoint_discovers_pt_and_onnx() -> None:
    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    models = data["models"]
    backends = {m["backend"] for m in models}
    assert "pt" in backends
    assert "onnx" in backends
    for m in models:
        assert m["default_imgsz"] in {640, 1024}
        assert Path(m["rel_path"]).parts[0] == "outputs"


def test_samples_endpoint_and_image_stream() -> None:
    r = client.get("/api/samples")
    assert r.status_code == 200
    samples = r.json()["samples"]
    assert len(samples) == 4
    for s in samples:
        img_resp = client.get(s["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/jpeg")
        assert len(img_resp.content) > 1000


def test_detect_pt_and_onnx_backends_consistency() -> None:
    models = client.get("/api/models").json()["models"]
    pt_model = next(m for m in models if "exp04" in m["exp_name"] and m["backend"] == "pt")
    onnx_model = next(m for m in models if "exp04" in m["exp_name"] and m["backend"] == "onnx")
    sample_id = client.get("/api/samples").json()["samples"][0]["id"]

    r_pt = client.post(
        "/api/detect",
        data={
            "sample_id": sample_id,
            "model_path": pt_model["rel_path"],
            "conf": "0.25",
            "iou": "0.60",
            "preprocess_mode": "raw",
        },
    )
    assert r_pt.status_code == 200
    pt_data = r_pt.json()

    r_onnx = client.post(
        "/api/detect",
        data={
            "sample_id": sample_id,
            "model_path": onnx_model["rel_path"],
            "conf": "0.25",
            "iou": "0.60",
            "preprocess_mode": "raw",
        },
    )
    assert r_onnx.status_code == 200
    onnx_data = r_onnx.json()

    for label, d in (("pt", pt_data), ("onnx", onnx_data)):
        assert d["total_count"] > 0, f"{label} produced 0 detections"
        assert sum(b["count"] for b in d["bom"]) == d["total_count"]
        assert d["model_info"]["backend"] == label
        assert d["enhanced_image_b64"].startswith("data:image/jpeg;base64,")
        w, h = d["image_size"]["width"], d["image_size"]["height"]
        for det in d["detections"]:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            cx, cy = det["center_xy"]
            assert 0 <= x1 < x2 <= w
            assert 0 <= y1 < y2 <= h
            assert x1 <= cx <= x2
            assert y1 <= cy <= y2

    # PT and ONNX counts should agree tightly on the same sample
    assert abs(pt_data["total_count"] - onnx_data["total_count"]) <= 2


@pytest.mark.parametrize("mode", ["raw", "clahe", "shadow_clean"])
def test_detect_preprocess_modes_with_upload(mode: str) -> None:
    sample_rel = client.get("/api/samples").json()["samples"][2]["rel_path"]
    img_bytes = (PROJECT_ROOT / sample_rel).read_bytes()
    r = client.post(
        "/api/detect",
        files={"file": ("test_circuit.jpg", img_bytes, "image/jpeg")},
        data={"conf": "0.25", "iou": "0.60", "preprocess_mode": mode},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["preprocess_mode"] == mode
    assert data["raw_image_b64"].startswith("data:image/jpeg;base64,")
    assert data["enhanced_image_b64"].startswith("data:image/jpeg;base64,")
    assert sum(b["count"] for b in data["bom"]) == data["total_count"]


def test_detect_batch_endpoint() -> None:
    samples = client.get("/api/samples").json()["samples"][:2]
    files = [
        ("files", (s["filename"], (PROJECT_ROOT / s["rel_path"]).read_bytes(), "image/jpeg"))
        for s in samples
    ]
    r = client.post(
        "/api/detect_batch",
        files=files,
        data={"conf": "0.25", "iou": "0.60", "preprocess_mode": "raw"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["total_images"] == 2
    assert len(data["items"]) == 2
    assert data["total_components"] == sum(it["total_count"] for it in data["items"])
    assert sum(b["count"] for b in data["aggregate_bom"]) == data["total_components"]


def test_export_png_csv_json() -> None:
    sample_id = client.get("/api/samples").json()["samples"][0]["id"]

    r_png = client.post("/api/export", data={"sample_id": sample_id, "export_format": "png", "preprocess_mode": "raw"})
    assert r_png.status_code == 200
    assert r_png.headers["content-type"] == "image/png"
    assert r_png.content.startswith(b"\x89PNG")

    r_csv = client.post("/api/export", data={"sample_id": sample_id, "export_format": "csv", "preprocess_mode": "raw"})
    assert r_csv.status_code == 200
    csv_text = r_csv.content.decode("utf-8-sig")
    assert "class_name,count,avg_confidence" in csv_text
    assert ",TOTAL," in csv_text

    r_json = client.post("/api/export", data={"sample_id": sample_id, "export_format": "json", "preprocess_mode": "raw"})
    assert r_json.status_code == 200
    payload = json.loads(r_json.content.decode("utf-8"))
    assert "detections" in payload and "bom" in payload
    assert sum(b["count"] for b in payload["bom"]) == payload["total_count"]


def test_chinese_display_fields_and_png_export() -> None:
    models = client.get("/api/models").json()["models"]
    assert len(models) >= 2
    for m in models:
        assert m.get("display_name")
        assert m.get("track_label") in {"单库17类（白纸精识）", "跨库9类（实拍通用）"}
    assert "exp04" in models[0]["exp_name"].lower() and models[0]["backend"] == "pt"
    assert models[0]["display_name"].startswith("【推荐】单库17类")
    if any(m["exp_name"].lower() == "exp07_track_b_merged" and m["backend"] == "pt" for m in models):
        assert models[1]["exp_name"].lower() == "exp07_track_b_merged"
        assert models[1]["display_name"].startswith("【推荐】跨库9类")

    sample_id = client.get("/api/samples").json()["samples"][0]["id"]
    r_det = client.post(
        "/api/detect",
        data={"sample_id": sample_id, "conf": "0.25", "iou": "0.60", "preprocess_mode": "raw"},
    )
    assert r_det.status_code == 200
    det_data = r_det.json()
    assert det_data["model_info"].get("display_name")
    assert det_data["model_info"].get("track_label")
    assert det_data["total_count"] > 0
    for d in det_data["detections"]:
        assert d.get("class_name_cn")
    for b in det_data["bom"]:
        assert b.get("class_name_cn")

    r_csv = client.post("/api/export", data={"sample_id": sample_id, "export_format": "csv", "preprocess_mode": "raw"})
    assert r_csv.status_code == 200
    csv_text = r_csv.content.decode("utf-8-sig")
    assert "class_name_cn,class_name,count,avg_confidence" in csv_text
    assert ",合计,TOTAL," in csv_text

    r_png = client.post("/api/export", data={"sample_id": sample_id, "export_format": "png", "preprocess_mode": "raw"})
    assert r_png.status_code == 200
    assert r_png.content.startswith(b"\x89PNG")
    assert len(r_png.content) > 5000
