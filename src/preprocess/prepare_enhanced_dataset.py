#!/usr/bin/env python3
"""Offline generator for shadow-cleaned Track A dataset + demo comparison figures.

Builds `data/processed/track_a_digitize_enhanced/` by applying `shadow_clean`
(or `clahe`) to every image in `data/processed/track_a_digitize/` while keeping
exact Train/Val/Test splits and labels untouched, and writes
`configs/dataset_track_a_enhanced.yaml` (strictly relative paths).

Also generates 4 side-by-side comparison figures (`Raw | CLAHE | Shadow-Clean`)
into `outputs/preprocess_demo/`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_tracks import write_yolo_dataset_yaml
from src.preprocess.circuit_enhance import (
    VALID_MODES,
    enhance_circuit_image,
    generate_comparison_demos,
    read_bgr_unicode,
    write_bgr_unicode,
)


def build_enhanced_track_a(
    src_dir: Path,
    dst_dir: Path,
    yaml_out: Path,
    names: dict[int, str],
    mode: str = "shadow_clean",
) -> int:
    """Materialize offline enhanced Track A copy with identical splits and labels."""
    resolved_dst = dst_dir.resolve()
    raw_root = (PROJECT_ROOT / "data" / "raw").resolve()
    if raw_root == resolved_dst or raw_root in resolved_dst.parents:
        raise RuntimeError(f"Refusing to write inside read-only raw dir: {resolved_dst}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    total_imgs = 0
    for split in ("train", "val", "test"):
        src_img_dir = src_dir / "images" / split
        src_lbl_dir = src_dir / "labels" / split
        dst_img_dir = dst_dir / "images" / split
        dst_lbl_dir = dst_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(src_img_dir.glob("*.jpg"))
        for img_path in tqdm(img_files, desc=f"Enhance Track A [{split}] ({mode})", unit="img"):
            bgr = read_bgr_unicode(img_path)
            enh = enhance_circuit_image(bgr, mode=mode)  # type: ignore[arg-type]
            write_bgr_unicode(dst_img_dir / img_path.name, enh, quality=95)
            lbl_src = src_lbl_dir / f"{img_path.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, dst_lbl_dir / lbl_src.name)
            total_imgs += 1

    # Preserve split manifest for full traceability and leakage test compatibility
    manifest_src = src_dir / "split_manifest.csv"
    if manifest_src.exists():
        shutil.copy2(manifest_src, dst_dir / "split_manifest.csv")

    write_yolo_dataset_yaml(
        yaml_path=yaml_out,
        dataset_rel_path=dst_dir.relative_to(PROJECT_ROOT).as_posix(),
        train_entry="images/train",
        val_entry="images/val",
        test_entry="images/test",
        names=names,
        header_comment=f"Track A Enhanced ({mode}): offline preprocessed Digitize-HCD 17-class dataset",
    )
    return total_imgs


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare offline shadow-cleaned Track A dataset & demos.")
    parser.add_argument("--paths-config", type=str, default="configs/paths.yaml")
    parser.add_argument("--mapping-config", type=str, default="configs/class_mapping.yaml")
    parser.add_argument("--mode", type=str, default="shadow_clean", choices=list(VALID_MODES))
    parser.add_argument("--demo-only", action="store_true", help="Only generate 4 comparison demos.")
    parser.add_argument("--skip-demo", action="store_true", help="Skip comparison demo generation.")
    args = parser.parse_args()

    paths_cfg = yaml.safe_load((PROJECT_ROOT / args.paths_config).read_text(encoding="utf-8"))
    mapping_cfg = yaml.safe_load((PROJECT_ROOT / args.mapping_config).read_text(encoding="utf-8"))

    track_a_dir = PROJECT_ROOT / paths_cfg["data"]["track_a_dir"]
    track_a_enh_dir = PROJECT_ROOT / paths_cfg["data"]["track_a_enhanced_dir"]
    track_b_dir = PROJECT_ROOT / paths_cfg["data"]["track_b_dir"]
    yaml_out = PROJECT_ROOT / paths_cfg["configs"]["dataset_track_a_enhanced"]
    demo_dir = PROJECT_ROOT / paths_cfg["outputs"]["preprocess_demo_dir"]

    if not args.skip_demo:
        saved = generate_comparison_demos(demo_dir, track_a_dir, track_b_dir)
        print(f"[DEMO] Saved {len(saved)} comparison figures to {demo_dir.relative_to(PROJECT_ROOT).as_posix()}")

    if not args.demo_only:
        names = {int(k): str(v) for k, v in mapping_cfg["track_a_digitize"]["names"].items()}
        n_imgs = build_enhanced_track_a(track_a_dir, track_a_enh_dir, yaml_out, names, mode=args.mode)
        print(
            f"[DONE] Built enhanced Track A ({args.mode}): {n_imgs} images -> "
            f"{track_a_enh_dir.relative_to(PROJECT_ROOT).as_posix()}"
        )
        print(f"[DONE] Dataset YAML written to: {yaml_out.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
