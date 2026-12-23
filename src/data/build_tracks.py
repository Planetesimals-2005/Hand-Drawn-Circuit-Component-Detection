#!/usr/bin/env python3
"""Build Track A (Digitize-HCD 17-class) and Track B (Unified 9-class) YOLO datasets.

Pipeline:
1. Read `configs/paths.yaml` and `configs/class_mapping.yaml` (zero hardcoded absolute paths).
2. Parse & clean Digitize-HCD (COCO JSON) and CGHD1152 (Pascal VOC XML) read-only.
3. Compute MD5 + pHash, cluster duplicates/near-duplicates (Hamming <= 4), and group CGHD
   by circuit prefix `cghd_C<num>`.
4. Perform leakage-free 70/15/15 Group Split (seed=42), stratified by source dataset so
   Digitize-HCD shares an identical split across Track A and Track B.
5. Materialize YOLO images/labels (hardlink with copy fallback), `split_manifest.csv`,
   `build_summary.json`, `.txt` subset split lists, and Ultralytics dataset YAML configs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# Allow running directly via `python "src/data/build_tracks.py"`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.convert_cghd import load_cghd_records
from src.data.convert_digitize import box_xyxy_to_yolo, load_digitize_records
from src.data.split_grouped import (
    assign_hashes_and_groups,
    save_split_manifest,
    split_groups_train_val_test,
)


def link_or_copy(src: Path, dst: Path, force_copy: bool = False) -> str:
    """Create hardlink from `src` to `dst`, falling back to `shutil.copy2` if needed."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not force_copy:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def clean_dir(directory: Path) -> None:
    """Safely recreate a generated processed directory (never touches data/raw)."""
    resolved = directory.resolve()
    raw_root = (PROJECT_ROOT / "data" / "raw").resolve()
    if raw_root == resolved or raw_root in resolved.parents:
        raise RuntimeError(f"Refusing to modify read-only raw directory: {resolved}")
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def write_yolo_dataset_yaml(
    yaml_path: Path,
    dataset_rel_path: str,
    train_entry: str,
    val_entry: str,
    test_entry: str,
    names: dict[int, str],
    header_comment: str,
) -> None:
    """Write Ultralytics-compatible dataset YAML using strictly relative paths."""
    lines = [
        f"# {header_comment}",
        "# Paths are relative to project root (never hardcode local absolute paths).",
        f"path: {dataset_rel_path}",
        f"train: {train_entry}",
        f"val: {val_entry}",
        f"test: {test_entry}",
        f"nc: {len(names)}",
        "names:",
    ]
    for cid in sorted(names.keys()):
        lines.append(f"  {cid}: \"{names[cid]}\"")
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def materialize_track(
    track_name: str,
    records: list[dict[str, Any]],
    class_maps_by_source: dict[str, dict[str, int]],
    names: dict[int, str],
    out_dir: Path,
    force_copy: bool = False,
    write_subset_txt: bool = False,
) -> dict[str, Any]:
    """Write YOLO images, labels, manifest CSV, and optional subset split txt files."""
    clean_dir(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_records: list[dict[str, Any]] = []
    split_image_counts: Counter[str] = Counter()
    split_box_counts: Counter[str] = Counter()
    split_empty_images: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()
    ignored_raw_classes: Counter[str] = Counter()
    link_modes: Counter[str] = Counter()
    by_source_split_images: Counter[tuple[str, str]] = Counter()
    by_source_split_boxes: Counter[tuple[str, str]] = Counter()

    txt_lists: dict[tuple[str, str], list[str]] = {
        (prefix, sp): []
        for prefix in ("merged", "digitize", "cghd")
        for sp in ("train", "val", "test")
    }

    for rec in sorted(records, key=lambda r: (r["split"], r["source_dataset"], r["image_id"])):
        src_ds = rec["source_dataset"]
        if src_ds not in class_maps_by_source:
            continue
        cls_map = class_maps_by_source[src_ds]
        split = rec["split"]
        img_id = rec["image_id"]
        src_img = PROJECT_ROOT / rec["raw_rel_path"]
        ext = src_img.suffix.lower() or ".jpg"
        dst_img = out_dir / "images" / split / f"{img_id}{ext}"
        dst_lbl = out_dir / "labels" / split / f"{img_id}.txt"

        mode = link_or_copy(src_img, dst_img, force_copy=force_copy)
        link_modes[mode] += 1

        w = rec["width"]
        h = rec["height"]
        label_lines: list[str] = []
        for box in rec["boxes"]:
            raw_cls = box["raw_class"]
            if raw_cls not in cls_map:
                ignored_raw_classes[f"{src_ds}:{raw_cls}"] += 1
                continue
            cid = int(cls_map[raw_cls])
            xc, yc, bw, bh = box_xyxy_to_yolo(
                box["xmin"], box["ymin"], box["xmax"], box["ymax"], w, h
            )
            label_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            class_counts[cid] += 1

        dst_lbl.write_text(("\n".join(label_lines) + "\n") if label_lines else "", encoding="utf-8")

        n_boxes = len(label_lines)
        split_image_counts[split] += 1
        split_box_counts[split] += n_boxes
        by_source_split_images[(src_ds, split)] += 1
        by_source_split_boxes[(src_ds, split)] += n_boxes
        if n_boxes == 0:
            split_empty_images[split] += 1

        rel_img_for_txt = f"./images/{split}/{img_id}{ext}"
        txt_lists[("merged", split)].append(rel_img_for_txt)
        if src_ds == "digitize_hcd":
            txt_lists[("digitize", split)].append(rel_img_for_txt)
        elif src_ds == "cghd1152":
            txt_lists[("cghd", split)].append(rel_img_for_txt)

        m_rec = dict(rec)
        m_rec["num_boxes"] = n_boxes
        manifest_records.append(m_rec)

    if write_subset_txt:
        for (prefix, sp), entries in txt_lists.items():
            txt_path = out_dir / f"{prefix}_{sp}.txt"
            txt_path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")

    save_split_manifest(manifest_records, out_dir / "split_manifest.csv")

    summary = {
        "track": track_name,
        "output_dir": out_dir.relative_to(PROJECT_ROOT).as_posix(),
        "total_images": sum(split_image_counts.values()),
        "total_boxes": sum(split_box_counts.values()),
        "splits": {
            sp: {
                "images": int(split_image_counts[sp]),
                "boxes": int(split_box_counts[sp]),
                "empty_label_images": int(split_empty_images[sp]),
            }
            for sp in ("train", "val", "test")
        },
        "by_source_split": {
            f"{ds}_{sp}": {
                "images": int(by_source_split_images[(ds, sp)]),
                "boxes": int(by_source_split_boxes[(ds, sp)]),
            }
            for ds in sorted(class_maps_by_source.keys())
            for sp in ("train", "val", "test")
        },
        "class_counts": {
            f"{cid}:{names[cid]}": int(class_counts[cid]) for cid in sorted(names.keys())
        },
        "ignored_box_total": int(sum(ignored_raw_classes.values())),
        "link_modes": dict(link_modes),
    }
    (out_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Track A and Track B YOLO datasets.")
    parser.add_argument("--paths-config", type=str, default="configs/paths.yaml")
    parser.add_argument("--mapping-config", type=str, default="configs/class_mapping.yaml")
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--min-box-px", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--force-copy", action="store_true", help="Copy images instead of hardlinking.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths_cfg = yaml.safe_load((PROJECT_ROOT / args.paths_config).read_text(encoding="utf-8"))
    mapping_cfg = yaml.safe_load((PROJECT_ROOT / args.mapping_config).read_text(encoding="utf-8"))

    seed = int(args.seed if args.seed is not None else paths_cfg.get("project", {}).get("seed", 42))
    data_cfg = paths_cfg["data"]
    cfg_files = paths_cfg["configs"]

    dig_img_dir = PROJECT_ROOT / data_cfg["digitize_hcd_images_dir"]
    dig_ann_json = PROJECT_ROOT / data_cfg["digitize_hcd_annotations"]
    cghd_dir = PROJECT_ROOT / data_cfg["cghd1152_dir"]
    track_a_dir = PROJECT_ROOT / data_cfg["track_a_dir"]
    track_b_dir = PROJECT_ROOT / data_cfg["track_b_dir"]

    print("[1/5] Loading and cleaning Digitize-HCD (COCO JSON)...")
    dig_records, dig_clean_stats = load_digitize_records(
        dig_img_dir, dig_ann_json, PROJECT_ROOT, min_box_px=args.min_box_px
    )
    print(
        f"      Digitize-HCD: {dig_clean_stats['total_images']} imgs | "
        f"raw={dig_clean_stats['total_raw_boxes']}, clipped={dig_clean_stats['clipped_boxes']}, "
        f"dropped={dig_clean_stats['dropped_degenerate_boxes']}, kept={dig_clean_stats['kept_boxes']} | "
        f"size_mismatch={dig_clean_stats['size_mismatch_images']}, exif_rotated={dig_clean_stats['exif_rotated_images']}"
    )

    print("[2/5] Loading and cleaning CGHD1152 (Pascal VOC XML)...")
    cghd_records, cghd_clean_stats = load_cghd_records(
        cghd_dir, PROJECT_ROOT, min_box_px=args.min_box_px
    )
    print(
        f"      CGHD1152    : {cghd_clean_stats['total_images']} imgs | "
        f"raw={cghd_clean_stats['total_raw_boxes']}, clipped={cghd_clean_stats['clipped_boxes']}, "
        f"dropped={cghd_clean_stats['dropped_degenerate_boxes']}, kept={cghd_clean_stats['kept_boxes']} | "
        f"size_mismatch={cghd_clean_stats['size_mismatch_images']}, exif_rotated={cghd_clean_stats['exif_rotated_images']} "
        f"(orients={cghd_clean_stats['exif_orientation_counts']})"
    )

    print(f"[3/5] Computing MD5 + pHash (threshold={args.phash_threshold}) and Group Split (seed={seed})...")
    all_records = dig_records + cghd_records
    grouped_records, group_stats = assign_hashes_and_groups(
        all_records, PROJECT_ROOT, phash_threshold=args.phash_threshold
    )
    split_records = split_groups_train_val_test(
        grouped_records, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed
    )
    print(
        f"      Groups: CGHD unique groups={group_stats['cghd_unique_groups']} | "
        f"Digitize exact MD5 dup pairs={group_stats['exact_md5_duplicate_pairs']}, "
        f"near-dup pHash pairs={group_stats['digitize_near_duplicate_pairs']}, "
        f"multi-image clusters={group_stats['digitize_multi_image_clusters']} "
        f"({group_stats['digitize_images_in_multi_clusters']} imgs) | "
        f"cross-dataset near pairs={group_stats['cross_dataset_near_pairs']}"
    )

    print("[4/5] Materializing Track A (track_a_digitize, 17 classes)...")
    ta_cfg = mapping_cfg["track_a_digitize"]
    ta_names = {int(k): str(v) for k, v in ta_cfg["names"].items()}
    ta_summary = materialize_track(
        track_name="track_a_digitize",
        records=split_records,
        class_maps_by_source={"digitize_hcd": ta_cfg["digitize_hcd"]},
        names=ta_names,
        out_dir=track_a_dir,
        force_copy=args.force_copy,
        write_subset_txt=False,
    )
    write_yolo_dataset_yaml(
        yaml_path=PROJECT_ROOT / cfg_files["dataset_track_a"],
        dataset_rel_path=data_cfg["track_a_dir"],
        train_entry="images/train",
        val_entry="images/val",
        test_entry="images/test",
        names=ta_names,
        header_comment="Track A: Digitize-HCD 17-class full component dataset (grouped split, seed=42)",
    )

    print("[5/5] Materializing Track B (track_b_unified, 9 classes)...")
    tb_cfg = mapping_cfg["track_b_unified"]
    tb_names = {int(k): str(v) for k, v in tb_cfg["names"].items()}
    tb_summary = materialize_track(
        track_name="track_b_unified",
        records=split_records,
        class_maps_by_source={
            "digitize_hcd": tb_cfg["digitize_hcd"],
            "cghd1152": tb_cfg["cghd1152"],
        },
        names=tb_names,
        out_dir=track_b_dir,
        force_copy=args.force_copy,
        write_subset_txt=True,
    )
    write_yolo_dataset_yaml(
        yaml_path=PROJECT_ROOT / cfg_files["dataset_track_b_merged"],
        dataset_rel_path=data_cfg["track_b_dir"],
        train_entry="merged_train.txt",
        val_entry="merged_val.txt",
        test_entry="merged_test.txt",
        names=tb_names,
        header_comment="Track B (Merged): Digitize-HCD + CGHD1152 unified 9-class dataset",
    )
    write_yolo_dataset_yaml(
        yaml_path=PROJECT_ROOT / cfg_files["dataset_track_b_digitize"],
        dataset_rel_path=data_cfg["track_b_dir"],
        train_entry="digitize_train.txt",
        val_entry="digitize_val.txt",
        test_entry="digitize_test.txt",
        names=tb_names,
        header_comment="Track B (Digitize-HCD subset): 9-class dataset for cross-domain eval",
    )
    write_yolo_dataset_yaml(
        yaml_path=PROJECT_ROOT / cfg_files["dataset_track_b_cghd"],
        dataset_rel_path=data_cfg["track_b_dir"],
        train_entry="cghd_train.txt",
        val_entry="cghd_val.txt",
        test_entry="cghd_test.txt",
        names=tb_names,
        header_comment="Track B (CGHD1152 subset): 9-class dataset for zero-shot / cross-domain eval",
    )

    # Save master build metadata to data/interim/phase2_build_report.json
    master_report = {
        "seed": seed,
        "phash_threshold": args.phash_threshold,
        "min_box_px": args.min_box_px,
        "cleaning": {
            "digitize_hcd": dig_clean_stats,
            "cghd1152": cghd_clean_stats,
        },
        "grouping": group_stats,
        "track_a": ta_summary,
        "track_b": tb_summary,
    }
    report_path = PROJECT_ROOT / data_cfg["interim_dir"] / "phase2_build_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(master_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[DONE] Build report saved to: {report_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"       Track A: {ta_summary['total_images']} imgs, {ta_summary['total_boxes']} boxes -> {ta_summary['splits']}")
    print(f"       Track B: {tb_summary['total_images']} imgs, {tb_summary['total_boxes']} boxes -> {tb_summary['splits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
