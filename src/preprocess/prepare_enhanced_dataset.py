#!/usr/bin/env python3
"""Offline generator for enhanced Track A / Track B datasets + demo comparison figures.

Supports:
- `--track a` (default): builds `data/processed/track_a_digitize_enhanced/` and
  `configs/dataset_track_a_enhanced.yaml` (backward-compatible with existing scripts).
- `--track b`: builds `data/processed/track_b_shadow_clean/` (or `track_b_<mode>/`
  when `mode != "shadow_clean"`) plus the 3 matching dataset YAMLs:
    - `configs/dataset_track_b_shadow_clean.yaml` (merged)
    - `configs/dataset_track_b_shadow_clean_digitize.yaml` (Digitize-HCD subset)
    - `configs/dataset_track_b_shadow_clean_cghd.yaml` (CGHD1152 subset)
  with exact Train/Val/Test grouped splits, split list `.txt` files, `split_manifest.csv`,
  and labels (including empty background negative label files) preserved untouched.

For Track B, `--subset all` (default) applies uniform illumination normalization across
both Digitize-HCD and CGHD1152 so training and inference share the same preprocessing
distribution when `shadow_clean` is enabled (and controls `raw` vs `shadow_clean` as a
single clean variable between Exp08 and Exp09). Pass `--subset cghd` to enhance only
CGHD1152 images while copying Digitize-HCD images unchanged.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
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

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _ensure_not_raw(dst_dir: Path) -> None:
    resolved_dst = dst_dir.resolve()
    raw_root = (PROJECT_ROOT / "data" / "raw").resolve()
    if raw_root == resolved_dst or raw_root in resolved_dst.parents:
        raise RuntimeError(f"Refusing to write inside read-only raw dir: {resolved_dst}")


def _process_single_image(
    img_path: Path,
    dst_img_path: Path,
    src_lbl_dir: Path,
    dst_lbl_dir: Path,
    mode: str,
    skip_enhance: bool = False,
) -> None:
    if skip_enhance:
        shutil.copy2(img_path, dst_img_path)
    else:
        bgr = read_bgr_unicode(img_path)
        enh = enhance_circuit_image(bgr, mode=mode)  # type: ignore[arg-type]
        write_bgr_unicode(dst_img_path, enh, quality=95)

    lbl_src = src_lbl_dir / f"{img_path.stem}.txt"
    if lbl_src.exists():
        shutil.copy2(lbl_src, dst_lbl_dir / lbl_src.name)


def build_enhanced_track_a(
    src_dir: Path,
    dst_dir: Path,
    yaml_out: Path,
    names: dict[int, str],
    mode: str = "shadow_clean",
    workers: int = 8,
) -> int:
    """Materialize offline enhanced Track A copy with identical splits and labels."""
    _ensure_not_raw(dst_dir)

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

        img_files = sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

        def _work(p: Path) -> None:
            _process_single_image(p, dst_img_dir / p.name, src_lbl_dir, dst_lbl_dir, mode=mode)

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(tqdm(ex.map(_work, img_files), total=len(img_files), desc=f"Enhance Track A [{split}] ({mode})", unit="img"))
        else:
            for img_path in tqdm(img_files, desc=f"Enhance Track A [{split}] ({mode})", unit="img"):
                _work(img_path)
        total_imgs += len(img_files)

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


def build_enhanced_track_b(
    src_dir: Path,
    dst_dir: Path,
    yaml_merged_out: Path,
    yaml_digitize_out: Path,
    yaml_cghd_out: Path,
    names: dict[int, str],
    mode: str = "shadow_clean",
    subset: str = "all",
    workers: int = 8,
) -> tuple[int, int, int]:
    """Materialize offline enhanced Track B copy preserving splits, lists, and labels.

    Returns `(total_images, enhanced_images, total_label_files)`.
    """
    _ensure_not_raw(dst_dir)

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    total_imgs = 0
    enhanced_imgs = 0
    total_lbls = 0

    for split in ("train", "val", "test"):
        src_img_dir = src_dir / "images" / split
        src_lbl_dir = src_dir / "labels" / split
        dst_img_dir = dst_dir / "images" / split
        dst_lbl_dir = dst_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

        def _work(p: Path) -> bool:
            skip_enh = subset == "cghd" and not p.name.lower().startswith("cghd_")
            _process_single_image(p, dst_img_dir / p.name, src_lbl_dir, dst_lbl_dir, mode=mode, skip_enhance=skip_enh)
            return not skip_enh

        desc = f"Enhance Track B [{split}] ({mode}, subset={subset})"
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                flags = list(tqdm(ex.map(_work, img_files), total=len(img_files), desc=desc, unit="img"))
        else:
            flags = [_work(p) for p in tqdm(img_files, desc=desc, unit="img")]

        total_imgs += len(img_files)
        enhanced_imgs += sum(1 for f in flags if f)

        # Guarantee any orphaned/empty label files matching split directory are copied verbatim
        for lbl_file in src_lbl_dir.glob("*.txt"):
            dst_lbl = dst_lbl_dir / lbl_file.name
            if not dst_lbl.exists():
                shutil.copy2(lbl_file, dst_lbl)
        total_lbls += sum(1 for _ in dst_lbl_dir.glob("*.txt"))

    # Copy all 9 split list txt files (relative ./images/<split>/... paths) + metadata
    for prefix in ("merged", "digitize", "cghd"):
        for split in ("train", "val", "test"):
            list_name = f"{prefix}_{split}.txt"
            src_list = src_dir / list_name
            if not src_list.is_file():
                raise FileNotFoundError(f"Missing Track B split list: {src_list}")
            shutil.copy2(src_list, dst_dir / list_name)

    for meta_name in ("split_manifest.csv", "build_summary.json"):
        src_meta = src_dir / meta_name
        if src_meta.is_file():
            shutil.copy2(src_meta, dst_dir / meta_name)

    rel_ds = dst_dir.relative_to(PROJECT_ROOT).as_posix()
    write_yolo_dataset_yaml(
        yaml_path=yaml_merged_out,
        dataset_rel_path=rel_ds,
        train_entry="merged_train.txt",
        val_entry="merged_val.txt",
        test_entry="merged_test.txt",
        names=names,
        header_comment=f"Track B Merged Enhanced ({mode}, subset={subset}): Digitize-HCD + CGHD1152 unified 9-class dataset",
    )
    write_yolo_dataset_yaml(
        yaml_path=yaml_digitize_out,
        dataset_rel_path=rel_ds,
        train_entry="digitize_train.txt",
        val_entry="digitize_val.txt",
        test_entry="digitize_test.txt",
        names=names,
        header_comment=f"Track B Digitize-HCD subset Enhanced ({mode}, subset={subset}): 9-class cross-domain eval",
    )
    write_yolo_dataset_yaml(
        yaml_path=yaml_cghd_out,
        dataset_rel_path=rel_ds,
        train_entry="cghd_train.txt",
        val_entry="cghd_val.txt",
        test_entry="cghd_test.txt",
        names=names,
        header_comment=f"Track B CGHD1152 subset Enhanced ({mode}, subset={subset}): 9-class cross-domain eval",
    )
    return total_imgs, enhanced_imgs, total_lbls


def _normalize_track(raw: str) -> str:
    low = raw.lower()
    if low in {"a", "track_a"}:
        return "a"
    if low in {"b", "track_b"}:
        return "b"
    raise ValueError(f"Unsupported track: {raw}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare offline enhanced Track A / Track B datasets & demos.")
    parser.add_argument("--paths-config", type=str, default="configs/paths.yaml")
    parser.add_argument("--mapping-config", type=str, default="configs/class_mapping.yaml")
    parser.add_argument("--track", type=str, default="a", choices=["a", "b", "track_a", "track_b"])
    parser.add_argument("--mode", type=str, default="shadow_clean", choices=list(VALID_MODES))
    parser.add_argument(
        "--subset",
        type=str,
        default="all",
        choices=["all", "cghd"],
        help="Track B only: 'all' enhances both Digitize-HCD & CGHD1152; 'cghd' enhances CGHD1152 only.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Thread count for offline image enhancement.")
    parser.add_argument("--demo-only", action="store_true", help="Only generate 4 comparison demos.")
    parser.add_argument("--skip-demo", action="store_true", help="Skip comparison demo generation.")
    args = parser.parse_args()

    track = _normalize_track(args.track)
    paths_cfg = yaml.safe_load((PROJECT_ROOT / args.paths_config).read_text(encoding="utf-8"))
    mapping_cfg = yaml.safe_load((PROJECT_ROOT / args.mapping_config).read_text(encoding="utf-8"))

    track_a_dir = PROJECT_ROOT / paths_cfg["data"]["track_a_dir"]
    track_b_dir = PROJECT_ROOT / paths_cfg["data"]["track_b_dir"]
    demo_dir = PROJECT_ROOT / paths_cfg["outputs"]["preprocess_demo_dir"]

    # Track B skips overwriting existing Track A preprocess demo figures unless --demo-only is explicit.
    if args.demo_only or (track == "a" and not args.skip_demo):
        saved = generate_comparison_demos(demo_dir, track_a_dir, track_b_dir)
        print(f"[DEMO] Saved {len(saved)} comparison figures to {demo_dir.relative_to(PROJECT_ROOT).as_posix()}")

    if args.demo_only:
        return 0

    if track == "a":
        track_a_enh_dir = PROJECT_ROOT / paths_cfg["data"]["track_a_enhanced_dir"]
        yaml_out = PROJECT_ROOT / paths_cfg["configs"]["dataset_track_a_enhanced"]
        names = {int(k): str(v) for k, v in mapping_cfg["track_a_digitize"]["names"].items()}
        n_imgs = build_enhanced_track_a(
            track_a_dir, track_a_enh_dir, yaml_out, names, mode=args.mode, workers=max(1, args.workers)
        )
        print(
            f"[DONE] Built enhanced Track A ({args.mode}): {n_imgs} images -> "
            f"{track_a_enh_dir.relative_to(PROJECT_ROOT).as_posix()}"
        )
        print(f"[DONE] Dataset YAML written to: {yaml_out.relative_to(PROJECT_ROOT).as_posix()}")
        return 0

    # Track B
    if args.mode == "shadow_clean":
        dst_rel = paths_cfg["data"].get("track_b_shadow_clean_dir", "data/processed/track_b_shadow_clean")
        yaml_merged_rel = paths_cfg["configs"].get(
            "dataset_track_b_shadow_clean", "configs/dataset_track_b_shadow_clean.yaml"
        )
        yaml_dig_rel = paths_cfg["configs"].get(
            "dataset_track_b_shadow_clean_digitize", "configs/dataset_track_b_shadow_clean_digitize.yaml"
        )
        yaml_cghd_rel = paths_cfg["configs"].get(
            "dataset_track_b_shadow_clean_cghd", "configs/dataset_track_b_shadow_clean_cghd.yaml"
        )
    else:
        dst_rel = f"data/processed/track_b_{args.mode}"
        yaml_merged_rel = f"configs/dataset_track_b_{args.mode}.yaml"
        yaml_dig_rel = f"configs/dataset_track_b_{args.mode}_digitize.yaml"
        yaml_cghd_rel = f"configs/dataset_track_b_{args.mode}_cghd.yaml"

    track_b_enh_dir = PROJECT_ROOT / dst_rel
    yaml_merged_out = PROJECT_ROOT / yaml_merged_rel
    yaml_dig_out = PROJECT_ROOT / yaml_dig_rel
    yaml_cghd_out = PROJECT_ROOT / yaml_cghd_rel
    names = {int(k): str(v) for k, v in mapping_cfg["track_b_unified"]["names"].items()}

    n_imgs, n_enh, n_lbls = build_enhanced_track_b(
        src_dir=track_b_dir,
        dst_dir=track_b_enh_dir,
        yaml_merged_out=yaml_merged_out,
        yaml_digitize_out=yaml_dig_out,
        yaml_cghd_out=yaml_cghd_out,
        names=names,
        mode=args.mode,
        subset=args.subset,
        workers=max(1, args.workers),
    )
    print(
        f"[DONE] Built enhanced Track B ({args.mode}, subset={args.subset}): "
        f"{n_imgs} images ({n_enh} enhanced), {n_lbls} label files -> "
        f"{track_b_enh_dir.relative_to(PROJECT_ROOT).as_posix()}"
    )
    print(f"[DONE] Merged YAML   : {yaml_merged_out.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"[DONE] Digitize YAML : {yaml_dig_out.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"[DONE] CGHD YAML     : {yaml_cghd_out.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
