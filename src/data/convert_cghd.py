"""Read-only parser and bounding-box cleaner for CGHD1152 (Pascal VOC XML).

Explicitly checks actual OpenCV decoded image dimensions (with EXIF orientation
applied, matching Ultralytics YOLO) against Pascal VOC XML `<size>` and raw PIL
dimensions, logging any EXIF rotation or dimension discrepancies.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.convert_digitize import clean_xyxy_box, inspect_image_exif_and_size


def load_cghd_records(
    cghd_dir: Path,
    project_root: Path,
    min_box_px: float = 2.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse all CGHD1152 `.jpg` + `.xml` pairs and clean bounding boxes."""
    if not cghd_dir.exists():
        raise FileNotFoundError(f"CGHD1152 directory not found: {cghd_dir}")

    xml_files = sorted(cghd_dir.glob("*.xml"), key=lambda p: p.name.lower())
    if not xml_files:
        raise FileNotFoundError(f"No Pascal VOC XML files found in: {cghd_dir}")

    records: list[dict[str, Any]] = []
    exif_orient_counts: Counter[int] = Counter()
    raw_class_counts: Counter[str] = Counter()

    total_raw_boxes = 0
    clipped_boxes = 0
    dropped_degenerate_boxes = 0
    kept_boxes = 0
    size_mismatch_images = 0
    exif_rotated_images = 0
    exif_rotated_samples: list[dict[str, Any]] = []
    mismatch_details: list[dict[str, Any]] = []

    for xml_path in xml_files:
        img_path = xml_path.with_suffix(".jpg")
        if not img_path.exists():
            # Fallback check for uppercase .JPG
            alt = xml_path.with_suffix(".JPG")
            if alt.exists():
                img_path = alt
            else:
                raise FileNotFoundError(f"Missing paired image for XML: {xml_path}")

        root = ET.parse(xml_path).getroot()
        size_el = root.find("size")
        if size_el is None:
            raise ValueError(f"Missing <size> element in XML: {xml_path}")
        ann_w = int(round(float(size_el.findtext("width", default="0"))))
        ann_h = int(round(float(size_el.findtext("height", default="0"))))

        (actual_w, actual_h), (pil_raw_w, pil_raw_h), orient = inspect_image_exif_and_size(img_path)
        exif_orient_counts[orient] += 1

        if (pil_raw_w, pil_raw_h) != (actual_w, actual_h):
            exif_rotated_images += 1
            if len(exif_rotated_samples) < 10:
                exif_rotated_samples.append(
                    {
                        "file": img_path.name,
                        "xml_size": [ann_w, ann_h],
                        "cv2_size": [actual_w, actual_h],
                        "pil_raw_size": [pil_raw_w, pil_raw_h],
                        "exif_orientation": orient,
                        "xml_matches_cv2": (ann_w, ann_h) == (actual_w, actual_h),
                    }
                )

        size_mismatch = (actual_w, actual_h) != (ann_w, ann_h)
        scale_x = 1.0
        scale_y = 1.0
        if size_mismatch:
            size_mismatch_images += 1
            mismatch_details.append(
                {
                    "file": img_path.name,
                    "xml_size": [ann_w, ann_h],
                    "cv2_size": [actual_w, actual_h],
                    "pil_raw_size": [pil_raw_w, pil_raw_h],
                    "exif_orientation": orient,
                }
            )
            if ann_w > 0 and ann_h > 0:
                scale_x = actual_w / float(ann_w)
                scale_y = actual_h / float(ann_h)

        cleaned_boxes: list[dict[str, Any]] = []
        for obj in root.findall("object"):
            total_raw_boxes += 1
            name_el = obj.find("name")
            bndbox = obj.find("bndbox")
            if name_el is None or not name_el.text or bndbox is None:
                dropped_degenerate_boxes += 1
                continue
            raw_cls = name_el.text.strip()
            try:
                xmin = float(bndbox.findtext("xmin", default="nan")) * scale_x
                ymin = float(bndbox.findtext("ymin", default="nan")) * scale_y
                xmax = float(bndbox.findtext("xmax", default="nan")) * scale_x
                ymax = float(bndbox.findtext("ymax", default="nan")) * scale_y
            except ValueError:
                dropped_degenerate_boxes += 1
                continue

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
                "image_id": f"cghd_{img_path.stem}",
                "source_dataset": "cghd1152",
                "raw_rel_path": img_path.relative_to(project_root).as_posix(),
                "filename": img_path.name,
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
        "dataset": "cghd1152",
        "total_images": len(records),
        "total_raw_boxes": total_raw_boxes,
        "clipped_boxes": clipped_boxes,
        "dropped_degenerate_boxes": dropped_degenerate_boxes,
        "kept_boxes": kept_boxes,
        "size_mismatch_images": size_mismatch_images,
        "exif_rotated_images": exif_rotated_images,
        "exif_rotated_matches_xml_all": all(s["xml_matches_cv2"] for s in exif_rotated_samples),
        "exif_rotated_samples": exif_rotated_samples,
        "exif_orientation_counts": dict(sorted(exif_orient_counts.items())),
        "mismatch_details": mismatch_details[:20],
        "raw_class_counts": dict(raw_class_counts.most_common()),
    }
    return records, stats
