#!/usr/bin/env python3
"""Sanity-check label visualizer for Track A and Track B YOLO datasets.

Samples 16 converted YOLO images directly from `data/processed/track_a_digitize`
and `data/processed/track_b_unified`, decodes their YOLO `.txt` labels back into
pixel coordinates, draws boxes + class names, and saves annotated overlays to
`data/interim/sanity_check/`.

Guaranteed coverage in the 16 samples:
- >= 2 CGHD1152 portrait images (`1134x2016`)
- >= 2 CGHD1152 EXIF-rotated (`orient in {6, 8}`) images (e.g. `3024x4032`)
- >= 2 Digitize-HCD wide-aspect images (`W/H >= 2.0`, e.g. `~1832x819`)
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Distinct high-contrast BGR colors for up to 17 classes.
PALETTE_BGR: list[tuple[int, int, int]] = [
    (36, 99, 235),    # 0 red-orange
    (22, 163, 74),    # 1 green
    (235, 99, 37),    # 2 blue
    (168, 85, 247),   # 3 purple (BGR -> magenta-violet)
    (6, 150, 217),    # 4 amber
    (180, 119, 31),   # 5 steel blue
    (132, 204, 22),   # 6 teal-green
    (72, 72, 225),    # 7 crimson
    (204, 153, 0),    # 8 cyan-blue
    (128, 0, 128),    # 9 dark purple
    (0, 140, 255),    # 10 dark orange
    (90, 180, 90),    # 11 sage
    (200, 80, 160),   # 12 orchid
    (40, 180, 200),   # 13 olive-gold
    (180, 60, 60),    # 14 navy
    (60, 120, 180),   # 15 brown
    (120, 120, 40),   # 16 dark teal
]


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
        raise RuntimeError(f"Failed to encode JPEG for {path}")
    buf.tofile(str(path))


def get_header_size_and_orient(path: Path) -> tuple[int, int, int]:
    """Read EXIF-adjusted (width, height, orientation) from image header without decoding pixels."""
    with Image.open(path) as im:
        w, h = int(im.width), int(im.height)
        exif = im.getexif()
        orient = int(exif.get(274, 1)) if exif else 1
    if orient in {5, 6, 7, 8}:
        w, h = h, w
    return w, h, orient


def draw_yolo_overlay(
    img_path: Path,
    lbl_path: Path,
    names: dict[int, str],
    banner_text: str,
    max_display_side: int = 1800,
) -> tuple[np.ndarray, int, tuple[int, int]]:
    """Decode YOLO `.txt` normalized boxes onto the image and draw class labels."""
    img = read_cv2_unicode(img_path)
    orig_h, orig_w = img.shape[:2]

    # Downscale very large 4K images purely for readable sanity-check viewing while
    # preserving exact aspect ratio and normalized coordinate mapping.
    scale = min(1.0, max_display_side / float(max(orig_w, orig_h)))
    if scale < 1.0:
        disp_w = int(round(orig_w * scale))
        disp_h = int(round(orig_h * scale))
        canvas = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        disp_w, disp_h = orig_w, orig_h
        canvas = img.copy()

    lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    thickness = max(2, int(round(min(disp_w, disp_h) / 500.0)))
    font_scale = max(0.45, min(0.75, disp_w / 1800.0))

    for ln in lines:
        parts = ln.split()
        cid = int(parts[0])
        xc, yc, bw, bh = [float(x) for x in parts[1:5]]
        x1 = int(round((xc - bw * 0.5) * disp_w))
        y1 = int(round((yc - bh * 0.5) * disp_h))
        x2 = int(round((xc + bw * 0.5) * disp_w))
        y2 = int(round((yc + bh * 0.5) * disp_h))

        color = PALETTE_BGR[cid % len(PALETTE_BGR)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = names.get(cid, str(cid))
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty1 = max(0, y1 - th - baseline - 4)
        ty2 = ty1 + th + baseline + 4
        tx2 = min(disp_w, x1 + tw + 6)
        cv2.rectangle(canvas, (x1, ty1), (tx2, ty2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ty2 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Add header banner above the image so boxes near top edge remain visible.
    banner_h = 44
    out = np.full((disp_h + banner_h, disp_w, 3), 28, dtype=np.uint8)
    out[banner_h:, :, :] = canvas
    full_banner = f"{banner_text} | orig={orig_w}x{orig_h} | boxes={len(lines)}"
    cv2.putText(
        out,
        full_banner,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return out, len(lines), (orig_w, orig_h)


def collect_candidates(track_dir: Path, track_label: str) -> list[dict[str, Any]]:
    manifest = pd.read_csv(track_dir / "split_manifest.csv")
    items: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        img_path = track_dir / "images" / row.split / f"{row.image_id}.jpg"
        lbl_path = track_dir / "labels" / row.split / f"{row.image_id}.txt"
        if not img_path.exists() or not lbl_path.exists():
            continue
        w, h, orient = get_header_size_and_orient(img_path)
        items.append(
            {
                "track": track_label,
                "image_id": row.image_id,
                "source_dataset": row.source_dataset,
                "split": row.split,
                "group_key": row.group_key,
                "num_boxes": int(row.num_boxes),
                "img_path": img_path,
                "lbl_path": lbl_path,
                "width": w,
                "height": h,
                "aspect": w / float(h),
                "exif_orientation": orient,
            }
        )
    return items


def pick_unique(
    pool: list[dict[str, Any]],
    chosen_keys: set[tuple[str, str]],
    count: int,
    rng: random.Random,
    predicate: Any,
    tag: str,
) -> list[dict[str, Any]]:
    cands = [
        x
        for x in pool
        if (x["track"], x["image_id"]) not in chosen_keys and predicate(x)
    ]
    rng.shuffle(cands)
    picked = cands[:count]
    for item in picked:
        item = dict(item)
        item["sample_tag"] = tag
        chosen_keys.add((item["track"], item["image_id"]))
    return [dict(x, sample_tag=tag) for x in picked]


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize 16 sanity-check YOLO label overlays.")
    parser.add_argument("--paths-config", type=str, default="configs/paths.yaml")
    parser.add_argument("--mapping-config", type=str, default="configs/class_mapping.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths_cfg = yaml.safe_load((PROJECT_ROOT / args.paths_config).read_text(encoding="utf-8"))
    mapping_cfg = yaml.safe_load((PROJECT_ROOT / args.mapping_config).read_text(encoding="utf-8"))

    track_a_dir = PROJECT_ROOT / paths_cfg["data"]["track_a_dir"]
    track_b_dir = PROJECT_ROOT / paths_cfg["data"]["track_b_dir"]
    out_dir = PROJECT_ROOT / paths_cfg["data"]["sanity_check_dir"]

    ta_names = {int(k): str(v) for k, v in mapping_cfg["track_a_digitize"]["names"].items()}
    tb_names = {int(k): str(v) for k, v in mapping_cfg["track_b_unified"]["names"].items()}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    print("[1/3] Scanning converted Track A & Track B images for stratified sanity sampling...")
    ta_pool = collect_candidates(track_a_dir, "track_a")
    tb_pool = collect_candidates(track_b_dir, "track_b")

    chosen_keys: set[tuple[str, str]] = set()
    selected: list[dict[str, Any]] = []

    # Track A (6 images): 3 Digitize wide-aspect (~1832x819 or W/H >= 2.1) + 3 regular Digitize across splits
    selected += pick_unique(
        ta_pool,
        chosen_keys,
        3,
        rng,
        lambda x: x["aspect"] >= 2.1 and x["num_boxes"] > 0,
        "digitize_wide",
    )
    selected += pick_unique(
        ta_pool,
        chosen_keys,
        3,
        rng,
        lambda x: x["num_boxes"] > 0,
        "digitize_general",
    )

    # Track B (10 images):
    # - 2 CGHD1152 portrait 1134x2016
    selected += pick_unique(
        tb_pool,
        chosen_keys,
        2,
        rng,
        lambda x: x["source_dataset"] == "cghd1152" and x["width"] == 1134 and x["height"] == 2016 and x["num_boxes"] > 0,
        "cghd_portrait_1134x2016",
    )
    # - 2 CGHD1152 EXIF-rotated (orient 6 or 8, e.g. 3024x4032 portrait)
    selected += pick_unique(
        tb_pool,
        chosen_keys,
        2,
        rng,
        lambda x: x["source_dataset"] == "cghd1152" and x["exif_orientation"] in {6, 8} and x["num_boxes"] > 0,
        "cghd_exif_rotated",
    )
    # - 3 CGHD1152 general (4K / landscape)
    selected += pick_unique(
        tb_pool,
        chosen_keys,
        3,
        rng,
        lambda x: x["source_dataset"] == "cghd1152" and x["num_boxes"] > 0,
        "cghd_general",
    )
    # - 1 Digitize wide + 2 Digitize general in Track B
    selected += pick_unique(
        tb_pool,
        chosen_keys,
        1,
        rng,
        lambda x: x["source_dataset"] == "digitize_hcd" and x["aspect"] >= 2.1 and x["num_boxes"] > 0,
        "digitize_wide_tb",
    )
    selected += pick_unique(
        tb_pool,
        chosen_keys,
        2,
        rng,
        lambda x: x["source_dataset"] == "digitize_hcd" and x["num_boxes"] > 0,
        "digitize_general_tb",
    )

    print(f"[2/3] Drawing {len(selected)} sanity-check overlays to {out_dir.relative_to(PROJECT_ROOT).as_posix()}...")
    index_lines = [
        "# Phase 2 标签核查图清单 (Sanity Check — 16 张)",
        "",
        "| # | 输出文件 | Track | 来源数据集 | Split | 类型标签 | 原始分辨率 (W×H) | EXIF | 标注框数 |",
        "| ---: | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
    ]

    for idx, item in enumerate(selected, start=1):
        names = ta_names if item["track"] == "track_a" else tb_names
        out_name = f"{idx:02d}_{item['track']}_{item['sample_tag']}_{item['split']}_{item['image_id']}.jpg"
        out_path = out_dir / out_name
        banner = (
            f"[{item['track']}] {item['image_id']} ({item['split']}, {item['sample_tag']}, "
            f"exif={item['exif_orientation']})"
        )
        vis_img, n_boxes, (ow, oh) = draw_yolo_overlay(
            item["img_path"], item["lbl_path"], names, banner
        )
        write_cv2_unicode(out_path, vis_img)
        index_lines.append(
            f"| {idx} | `{out_name}` | `{item['track']}` | `{item['source_dataset']}` | "
            f"`{item['split']}` | `{item['sample_tag']}` | `{ow}x{oh}` | {item['exif_orientation']} | {n_boxes} |"
        )

    index_path = out_dir / "sanity_check_index.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"[3/3] Done! Saved {len(selected)} images and index: {index_path.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
