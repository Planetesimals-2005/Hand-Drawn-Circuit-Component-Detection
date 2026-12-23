"""Automated data leakage, YOLO label validity, and raw-immutability test suite."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data.split_grouped import find_near_duplicate_pairs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATHS_CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "paths.yaml").read_text(encoding="utf-8"))
MAPPING_CFG = yaml.safe_load((PROJECT_ROOT / "configs" / "class_mapping.yaml").read_text(encoding="utf-8"))

TRACK_SPECS = [
    (
        "track_a_digitize",
        PROJECT_ROOT / PATHS_CFG["data"]["track_a_dir"],
        len(MAPPING_CFG["track_a_digitize"]["names"]),
    ),
    (
        "track_b_unified",
        PROJECT_ROOT / PATHS_CFG["data"]["track_b_dir"],
        len(MAPPING_CFG["track_b_unified"]["names"]),
    ),
]

EXPECTED_MANIFEST_COLS = [
    "image_id",
    "source_dataset",
    "rel_path",
    "group_key",
    "md5",
    "phash",
    "split",
    "num_boxes",
]


@pytest.mark.parametrize("track_name,track_dir,nc", TRACK_SPECS)
def test_manifest_schema_and_splits_nonempty(track_name: str, track_dir: Path, nc: int) -> None:
    manifest_path = track_dir / "split_manifest.csv"
    assert manifest_path.exists(), f"{track_name}: split_manifest.csv missing"
    df = pd.read_csv(manifest_path)
    assert list(df.columns) == EXPECTED_MANIFEST_COLS
    assert set(df["split"].unique()) == {"train", "val", "test"}
    assert df["image_id"].is_unique, f"{track_name}: duplicate image_id in manifest"
    assert not df[EXPECTED_MANIFEST_COLS].isna().any().any(), f"{track_name}: NaN values in manifest"


@pytest.mark.parametrize("track_name,track_dir,nc", TRACK_SPECS)
def test_zero_group_and_md5_leakage(track_name: str, track_dir: Path, nc: int) -> None:
    df = pd.read_csv(track_dir / "split_manifest.csv")
    splits = ("train", "val", "test")
    group_sets = {sp: set(df.loc[df["split"] == sp, "group_key"]) for sp in splits}
    md5_sets = {sp: set(df.loc[df["split"] == sp, "md5"]) for sp in splits}

    for i, sp1 in enumerate(splits):
        for sp2 in splits[i + 1 :]:
            g_overlap = group_sets[sp1] & group_sets[sp2]
            assert not g_overlap, f"{track_name}: group_key leakage between {sp1} and {sp2}: {list(g_overlap)[:5]}"
            m_overlap = md5_sets[sp1] & md5_sets[sp2]
            assert not m_overlap, f"{track_name}: MD5 leakage between {sp1} and {sp2}: {list(m_overlap)[:5]}"


@pytest.mark.parametrize("track_name,track_dir,nc", TRACK_SPECS)
def test_zero_phash_near_duplicate_leakage(track_name: str, track_dir: Path, nc: int) -> None:
    df = pd.read_csv(track_dir / "split_manifest.csv")
    phashes = df["phash"].astype(str).tolist()
    splits = df["split"].tolist()
    ids = df["image_id"].tolist()

    near_pairs = find_near_duplicate_pairs(phashes, threshold=4)
    cross_split_leaks = [
        (ids[i], splits[i], ids[j], splits[j], dist)
        for i, j, dist in near_pairs
        if splits[i] != splits[j]
    ]
    assert not cross_split_leaks, (
        f"{track_name}: near-duplicate pHash (dist <= 4) crossed splits: {cross_split_leaks[:5]}"
    )


def test_cghd_circuit_prefix_never_crosses_splits() -> None:
    track_b_dir = PROJECT_ROOT / PATHS_CFG["data"]["track_b_dir"]
    df = pd.read_csv(track_b_dir / "split_manifest.csv")
    cghd_df = df[df["source_dataset"] == "cghd1152"].copy()
    assert len(cghd_df) == 1152

    circuit_re = re.compile(r"^cghd_(C\d+)_", re.IGNORECASE)
    cghd_df["circuit_prefix"] = cghd_df["image_id"].apply(
        lambda s: circuit_re.match(s).group(1).upper() if circuit_re.match(s) else None
    )
    assert not cghd_df["circuit_prefix"].isna().any()
    assert cghd_df["circuit_prefix"].nunique() == 144

    splits_per_circuit = cghd_df.groupby("circuit_prefix")["split"].nunique()
    leaked = splits_per_circuit[splits_per_circuit > 1]
    assert leaked.empty, f"CGHD1152 circuits leaked across splits: {leaked.to_dict()}"


@pytest.mark.parametrize("track_name,track_dir,nc", TRACK_SPECS)
def test_image_label_correspondence_and_yolo_format(track_name: str, track_dir: Path, nc: int) -> None:
    df = pd.read_csv(track_dir / "split_manifest.csv")
    expected_boxes_map = dict(zip(df["image_id"], df["num_boxes"]))

    for split in ("train", "val", "test"):
        img_dir = track_dir / "images" / split
        lbl_dir = track_dir / "labels" / split
        img_files = sorted(p for p in img_dir.iterdir() if p.is_file())
        lbl_files = sorted(p for p in lbl_dir.iterdir() if p.is_file())

        img_stems = {p.stem for p in img_files}
        lbl_stems = {p.stem for p in lbl_files}
        manifest_stems = set(df.loc[df["split"] == split, "image_id"])

        assert img_stems == lbl_stems, f"{track_name}/{split}: image and label stems mismatch"
        assert img_stems == manifest_stems, f"{track_name}/{split}: files vs manifest mismatch"

        for lbl_path in lbl_files:
            raw_text = lbl_path.read_text(encoding="utf-8")
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            assert len(lines) == int(expected_boxes_map[lbl_path.stem]), (
                f"{track_name}/{split}/{lbl_path.name}: line count != manifest num_boxes"
            )
            for line_no, line in enumerate(lines, start=1):
                parts = line.split()
                assert len(parts) == 5, f"{lbl_path}:{line_no}: expected 5 columns, got {len(parts)}"
                cls_id = int(parts[0])
                assert str(cls_id) == parts[0], f"{lbl_path}:{line_no}: class id not integer: {parts[0]}"
                assert 0 <= cls_id < nc, f"{lbl_path}:{line_no}: class id {cls_id} out of [0, {nc - 1}]"

                xc, yc, bw, bh = [float(x) for x in parts[1:5]]
                for name, val in (("xc", xc), ("yc", yc), ("w", bw), ("h", bh)):
                    assert math.isfinite(val), f"{lbl_path}:{line_no}: {name} is not finite ({val})"
                    assert 0.0 < val <= 1.0, f"{lbl_path}:{line_no}: {name}={val} not in (0, 1]"


def test_dataset_yamls_relative_and_resolvable() -> None:
    yaml_keys = [
        "dataset_track_a",
        "dataset_track_b_merged",
        "dataset_track_b_digitize",
        "dataset_track_b_cghd",
    ]
    for key in yaml_keys:
        yp = PROJECT_ROOT / PATHS_CFG["configs"][key]
        assert yp.exists(), f"Missing dataset YAML: {yp}"
        cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
        base_rel = Path(cfg["path"])
        assert not base_rel.is_absolute(), f"{yp.name}: hardcoded absolute path forbidden"
        base_abs = PROJECT_ROOT / base_rel
        assert base_abs.is_dir(), f"{yp.name}: resolved path does not exist: {base_abs}"
        assert int(cfg["nc"]) == len(cfg["names"])

        for split_key in ("train", "val", "test"):
            entry = base_abs / cfg[split_key]
            assert entry.exists(), f"{yp.name}: split entry missing: {entry}"
            if entry.is_file() and entry.suffix == ".txt":
                lines = [ln.strip() for ln in entry.read_text(encoding="utf-8").splitlines() if ln.strip()]
                assert len(lines) > 0, f"{yp.name}: empty split txt: {entry}"
                # Verify first & last listed images exist relative to txt parent
                for sample_line in (lines[0], lines[-1]):
                    resolved_img = (entry.parent / sample_line).resolve()
                    assert resolved_img.exists(), f"{yp.name}: unresolved image {sample_line} -> {resolved_img}"


def test_raw_data_immutability_and_counts() -> None:
    dig_img_dir = PROJECT_ROOT / PATHS_CFG["data"]["digitize_hcd_images_dir"]
    dig_ann = PROJECT_ROOT / PATHS_CFG["data"]["digitize_hcd_annotations"]
    cghd_dir = PROJECT_ROOT / PATHS_CFG["data"]["cghd1152_dir"]

    assert dig_ann.is_file()
    assert len(list(dig_img_dir.glob("*.jpg"))) == 1277
    assert len(list(cghd_dir.glob("*.jpg"))) == 1152
    assert len(list(cghd_dir.glob("*.xml"))) == 1152
    # Ensure no processed artifacts leaked into data/raw/
    assert not list((PROJECT_ROOT / "data" / "raw").rglob("*.txt"))
    assert not list((PROJECT_ROOT / "data" / "raw").rglob("split_manifest.csv"))


def test_sanity_check_visualizations_generated() -> None:
    sc_dir = PROJECT_ROOT / PATHS_CFG["data"]["sanity_check_dir"]
    imgs = sorted(sc_dir.glob("*.jpg"))
    assert len(imgs) == 16, f"Expected 16 sanity-check images, found {len(imgs)}"
    assert (sc_dir / "sanity_check_index.md").is_file()
