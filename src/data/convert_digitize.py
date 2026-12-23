"""Read-only parser and bounding-box cleaner for Digitize-HCD (COCO JSON).

Reads strictly from:
- `data/raw/digitize_hcd/Component Symbol and Text Label Data/Circuit Diagram Images/`
- `data/raw/digitize_hcd/Component Symbol and Text Label Data/component_annotations.json`

Ignores `Component Port Location Data/` and `text_annotations.json`.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_image_size_cv2(image_path: Path) -> tuple[int, int]:
    """Decode image via OpenCV (applying EXIF orientation) and return (width, height)."""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {image_path}")
    h, w = img.shape[:2]
    return int(w), int(h)


def inspect_image_exif_and_size(image_path: Path) -> tuple[tuple[int, int], tuple[int, int], int]:
    """Return ((cv2_w, cv2_h), (pil_raw_w, pil_raw_h), exif_orientation)."""
    cv2_wh = read_image_size_cv2(image_path)
    with Image.open(image_path) as im:
        pil_raw_wh = (int(im.width), int(im.height))
        exif = im.getexif()
        orient = int(exif.get(274, 1)) if exif else 1
        trans_wh = ImageOps.exif_transpose(im).size
    # Sanity check: OpenCV IMREAD_COLOR should match PIL exif_transpose
    if cv2_wh != (int(trans_wh[0]), int(trans_wh[1])):
        # Fall back to cv2_wh as ground truth for YOLO training
        pass
    return cv2_wh, pil_raw_wh, orient


def clean_xyxy_box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_w: int,
    img_h: int,
    min_box_px: float = 2.0,
) -> tuple[tuple[float, float, float, float] | None, bool, bool]:
    """Clip a bounding box to [0, W] x [0, H] and reject degenerate boxes.

    Returns:
        (cleaned_box_or_None, was_clipped, was_dropped)
    """
    vals = (xmin, ymin, xmax, ymax)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return None, False, True

    c_xmin = min(max(float(xmin), 0.0), float(img_w))
    c_ymin = min(max(float(ymin), 0.0), float(img_h))
    c_xmax = min(max(float(xmax), 0.0), float(img_w))
    c_ymax = min(max(float(ymax), 0.0), float(img_h))

    was_clipped = (
        c_xmin != float(xmin)
        or c_ymin != float(ymin)
        or c_xmax != float(xmax)
        or c_ymax != float(ymax)
    )

    bw = c_xmax - c_xmin
    bh = c_ymax - c_ymin
    if bw < min_box_px or bh < min_box_px or bw * bh <= 0.0:
        return None, was_clipped, True

    return (c_xmin, c_ymin, c_xmax, c_ymax), was_clipped, False


def box_xyxy_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert cleaned pixel xyxy box to normalized YOLO (xc, yc, w, h) in (0, 1]."""
    w = (xmax - xmin) / float(img_w)
    h = (ymax - ymin) / float(img_h)
    xc = ((xmin + xmax) * 0.5) / float(img_w)
    yc = ((ymin + ymax) * 0.5) / float(img_h)
    # Guard floating-point edge precision so values strictly lie in (0, 1].
    eps = 1e-6
    xc = min(max(xc, eps), 1.0)
    yc = min(max(yc, eps), 1.0)
    w = min(max(w, eps), 1.0)
    h = min(max(h, eps), 1.0)
    return xc, yc, w, h


def load_digitize_records(
    images_dir: Path,
    annotations_json: Path,
    project_root: Path,
    min_box_px: float = 2.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse Digitize-HCD COCO JSON and validate every image against actual decoded size."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Digitize-HCD images directory not found: {images_dir}")
    if not annotations_json.exists():
        raise FileNotFoundError(f"Digitize-HCD annotations JSON not found: {annotations_json}")

    data = json.loads(annotations_json.read_text(encoding="utf-8"))
    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}

    anns_by_img_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data.get("annotations", []):
        anns_by_img_id[int(ann["image_id"])].append(ann)

    records: list[dict[str, Any]] = []
    exif_orient_counts: Counter[int] = Counter()
    raw_class_counts: Counter[str] = Counter()

    total_raw_boxes = 0
    clipped_boxes = 0
    dropped_degenerate_boxes = 0
    kept_boxes = 0
    size_mismatch_images = 0
    exif_rotated_images = 0
    mismatch_details: list[dict[str, Any]] = []

    images_meta = sorted(data.get("images", []), key=lambda x: str(x["file_name"]).lower())
    for img_meta in images_meta:
        file_name = str(img_meta["file_name"])
        img_path = images_dir / file_name
        if not img_path.exists():
            raise FileNotFoundError(f"Missing Digitize-HCD image referenced in JSON: {img_path}")

        ann_w = int(img_meta["width"])
        ann_h = int(img_meta["height"])
        (actual_w, actual_h), (pil_raw_w, pil_raw_h), orient = inspect_image_exif_and_size(img_path)
        exif_orient_counts[orient] += 1

        if (pil_raw_w, pil_raw_h) != (actual_w, actual_h):
            exif_rotated_images += 1

        size_mismatch = (actual_w, actual_h) != (ann_w, ann_h)
        scale_x = 1.0
        scale_y = 1.0
        if size_mismatch:
            size_mismatch_images += 1
            if (actual_w, actual_h) == (ann_h, ann_w):
                # Explicit warning record if swapped
                mismatch_details.append(
                    {
                        "file": file_name,
                        "ann_size": [ann_w, ann_h],
                        "cv2_size": [actual_w, actual_h],
                        "pil_raw_size": [pil_raw_w, pil_raw_h],
                        "exif_orientation": orient,
                        "type": "swapped_wh",
                    }
                )
            else:
                mismatch_details.append(
                    {
                        "file": file_name,
                        "ann_size": [ann_w, ann_h],
                        "cv2_size": [actual_w, actual_h],
                        "pil_raw_size": [pil_raw_w, pil_raw_h],
                        "exif_orientation": orient,
                        "type": "dimension_diff",
                    }
                )
            if ann_w > 0 and ann_h > 0:
                scale_x = actual_w / float(ann_w)
                scale_y = actual_h / float(ann_h)

        img_id_num = int(img_meta["id"])
        cleaned_boxes: list[dict[str, Any]] = []
        for ann in anns_by_img_id.get(img_id_num, []):
            total_raw_boxes += 1
            raw_cls = cat_id_to_name.get(int(ann["category_id"]))
            if raw_cls is None:
                dropped_degenerate_boxes += 1
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                dropped_degenerate_boxes += 1
                continue
            x, y, bw, bh = [float(v) for v in bbox]
            xmin = x * scale_x
            ymin = y * scale_y
            xmax = (x + bw) * scale_x
            ymax = (y + bh) * scale_y

            cleaned, was_clipped, was_dropped = clean_xyxy_box(
                xmin, ymin, xmax, ymax, actual_w, actual_h, min_box_px=min_box_px
            )
            if was_clipped:
                clipped_boxes += 1
            if was_dropped or cleaned is None:
                dropped_degenerate_boxes += 1
                continue

            c_xmin, c_ymin, c_xmax, c_ymax = cleaned
            cleaned_boxes.append(
                {
                    "raw_class": raw_cls,
                    "xmin": c_xmin,
                    "ymin": c_ymin,
                    "xmax": c_xmax,
                    "ymax": c_ymax,
                }
            )
            raw_class_counts[raw_cls] += 1
            kept_boxes += 1

        records.append(
            {
                "image_id": f"digitize_{img_path.stem}",
                "source_dataset": "digitize_hcd",
                "raw_rel_path": img_path.relative_to(project_root).as_posix(),
                "filename": file_name,
                "width": actual_w,
                "height": actual_h,
                "ann_width": ann_w,
                "ann_height": ann_h,
                "exif_orientation": orient,
                "size_mismatch": size_mismatch,
                "boxes": cleaned_boxes,
            }
        )

    stats = {
        "dataset": "digitize_hcd",
        "total_images": len(records),
        "total_raw_boxes": total_raw_boxes,
        "clipped_boxes": clipped_boxes,
        "dropped_degenerate_boxes": dropped_degenerate_boxes,
        "kept_boxes": kept_boxes,
        "size_mismatch_images": size_mismatch_images,
        "exif_rotated_images": exif_rotated_images,
        "exif_orientation_counts": dict(sorted(exif_orient_counts.items())),
        "mismatch_details": mismatch_details[:20],
        "raw_class_counts": dict(raw_class_counts.most_common()),
    }
    return records, stats
