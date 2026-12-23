"""Leakage-free grouped dataset splitting for Digitize-HCD and CGHD1152.

Guarantees:
1. CGHD1152: Grouped strictly by circuit-level prefix `C<num>` (e.g. `cghd_C100`),
   so all redrawn variants (D1/D2) and multi-angle photos (P1~P4) stay in one split.
2. Digitize-HCD: Grouped by exact MD5 hash + perceptual hash (pHash) clusters
   (Hamming distance <= `phash_threshold`, default 4) via Union-Find, so duplicate
   or near-duplicate circuit diagrams never cross Train/Val/Test boundaries.
3. Cross-check: Also verifies cross-dataset MD5 / pHash collisions so merged Track B
   has zero exact or near-duplicate leakage across splits.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

CGHD_CIRCUIT_RE = re.compile(r"^(C\d+)_", re.IGNORECASE)


class UnionFind:
    """Deterministic Disjoint Set Union (Union-Find)."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def compute_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute exact MD5 hex digest of a file (read-only)."""
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_phash(path: Path, hash_size: int = 8) -> str:
    """Compute perceptual hash (pHash) hex string on EXIF-normalized image."""
    with Image.open(path) as img:
        img_norm = ImageOps.exif_transpose(img).convert("RGB")
        ph = imagehash.phash(img_norm, hash_size=hash_size)
    return str(ph)


def parse_cghd_group_key(filename: str) -> str:
    """Extract circuit-level group key `cghd_C<num>` from CGHD1152 filename."""
    stem = Path(filename).stem
    match = CGHD_CIRCUIT_RE.match(stem)
    if not match:
        raise ValueError(f"CGHD1152 filename does not match expected `C<num>_*` pattern: {filename}")
    return f"cghd_{match.group(1).upper()}"


def _phash_hex_to_bits(hex_hashes: list[str]) -> np.ndarray:
    """Convert list of 16-char (64-bit) hex pHash strings to (N, 64) uint8 bit matrix."""
    n = len(hex_hashes)
    if n == 0:
        return np.zeros((0, 64), dtype=np.uint8)
    bit_len = len(hex_hashes[0]) * 4
    arr = np.zeros((n, bit_len), dtype=np.uint8)
    for i, hx in enumerate(hex_hashes):
        val = int(hx, 16)
        for b in range(bit_len):
            arr[i, bit_len - 1 - b] = (val >> b) & 1
    return arr


def find_near_duplicate_pairs(phash_list: list[str], threshold: int = 4) -> list[tuple[int, int, int]]:
    """Find all pairs (i, j, dist) with i < j and Hamming distance <= threshold."""
    n = len(phash_list)
    if n < 2:
        return []
    bits = _phash_hex_to_bits(phash_list).astype(np.int16)
    # Hamming distance between binary rows a and b: sum(a) + sum(b) - 2 * dot(a, b)
    row_sums = bits.sum(axis=1, keepdims=True)
    dist_mat = row_sums + row_sums.T - 2 * (bits @ bits.T)
    ii, jj = np.where(np.triu(dist_mat <= threshold, k=1))
    return [(int(i), int(j), int(dist_mat[i, j])) for i, j in zip(ii, jj)]


def assign_hashes_and_groups(
    records: list[dict[str, Any]],
    project_root: Path,
    phash_threshold: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute MD5 & pHash and assign leakage-proof `group_key` to each record.

    - CGHD1152 records get circuit-level `cghd_C<num>` keys (and merge if MD5/pHash collides).
    - Digitize-HCD records are clustered by exact MD5 + pHash <= `phash_threshold`.
    """
    enriched: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: (r["source_dataset"], r["image_id"])):
        full_path = project_root / rec["raw_rel_path"]
        item = dict(rec)
        item["md5"] = compute_md5(full_path)
        item["phash"] = compute_phash(full_path)
        enriched.append(item)

    n = len(enriched)
    uf = UnionFind(n)

    # 1. Union exact MD5 duplicates across all records.
    md5_first_idx: dict[str, int] = {}
    exact_md5_pairs = 0
    for idx, item in enumerate(enriched):
        m = item["md5"]
        if m in md5_first_idx:
            uf.union(md5_first_idx[m], idx)
            exact_md5_pairs += 1
        else:
            md5_first_idx[m] = idx

    # 2. Union CGHD1152 records sharing the same circuit prefix `cghd_C<num>`.
    cghd_key_first_idx: dict[str, int] = {}
    for idx, item in enumerate(enriched):
        if item["source_dataset"] == "cghd1152":
            ckey = parse_cghd_group_key(item["filename"])
            item["_base_cghd_key"] = ckey
            if ckey in cghd_key_first_idx:
                uf.union(cghd_key_first_idx[ckey], idx)
            else:
                cghd_key_first_idx[ckey] = idx

    # 3. Union near-duplicate pHash pairs (Hamming <= phash_threshold).
    phash_list = [item["phash"] for item in enriched]
    near_pairs = find_near_duplicate_pairs(phash_list, threshold=phash_threshold)
    dig_near_pairs: list[tuple[str, str, int]] = []
    cghd_cross_circuit_near_pairs: list[tuple[str, str, int]] = []
    cross_dataset_near_pairs: list[tuple[str, str, int]] = []

    for i, j, dist in near_pairs:
        ds_i = enriched[i]["source_dataset"]
        ds_j = enriched[j]["source_dataset"]
        if ds_i == "digitize_hcd" and ds_j == "digitize_hcd":
            uf.union(i, j)
            dig_near_pairs.append((enriched[i]["filename"], enriched[j]["filename"], dist))
        elif ds_i == "cghd1152" and ds_j == "cghd1152":
            if enriched[i]["_base_cghd_key"] != enriched[j]["_base_cghd_key"]:
                uf.union(i, j)
                cghd_cross_circuit_near_pairs.append((enriched[i]["filename"], enriched[j]["filename"], dist))
        else:
            uf.union(i, j)
            cross_dataset_near_pairs.append((enriched[i]["filename"], enriched[j]["filename"], dist))

    # Build final deterministic group keys per connected component.
    comp_members: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_members[uf.find(idx)].append(idx)

    dig_multi_clusters: list[dict[str, Any]] = []
    cghd_unique_groups: set[str] = set()

    for root_idx, member_indices in sorted(comp_members.items()):
        datasets = {enriched[i]["source_dataset"] for i in member_indices}
        if datasets == {"cghd1152"}:
            cghd_keys = sorted({enriched[i]["_base_cghd_key"] for i in member_indices})
            gkey = cghd_keys[0] if len(cghd_keys) == 1 else f"cghd_merged_{cghd_keys[0]}"
            cghd_unique_groups.add(gkey)
        elif datasets == {"digitize_hcd"}:
            stems = sorted(Path(enriched[i]["filename"]).stem for i in member_indices)
            gkey = f"digitize_{stems[0]}"
            if len(member_indices) > 1:
                md5_set = {enriched[i]["md5"] for i in member_indices}
                dig_multi_clusters.append(
                    {
                        "group_key": gkey,
                        "size": len(member_indices),
                        "unique_md5": len(md5_set),
                        "files": [enriched[i]["filename"] for i in member_indices],
                    }
                )
        else:
            stems = sorted(enriched[i]["image_id"] for i in member_indices)
            gkey = f"cross_{stems[0]}"

        for i in member_indices:
            enriched[i]["group_key"] = gkey
            enriched[i].pop("_base_cghd_key", None)

    stats = {
        "total_records": n,
        "phash_threshold": phash_threshold,
        "exact_md5_duplicate_pairs": exact_md5_pairs,
        "digitize_near_duplicate_pairs": len(dig_near_pairs),
        "digitize_multi_image_clusters": len(dig_multi_clusters),
        "digitize_images_in_multi_clusters": sum(c["size"] for c in dig_multi_clusters),
        "digitize_cluster_samples": dig_multi_clusters[:15],
        "cghd_unique_groups": len(cghd_unique_groups),
        "cghd_cross_circuit_near_pairs": len(cghd_cross_circuit_near_pairs),
        "cross_dataset_near_pairs": len(cross_dataset_near_pairs),
    }
    return enriched, stats


def split_groups_train_val_test(
    records: list[dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Split records into train/val/test by `group_key`, stratified by `source_dataset`.

    Ensures:
    - No `group_key` is split across train/val/test.
    - Each source dataset independently achieves ~70/15/15 image distribution.
    - Completely deterministic given `seed`.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    # Group records by group_key first.
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_group[rec["group_key"]].append(rec)

    # Bucket groups by primary source_dataset (or "cross" if mixed).
    buckets: dict[str, list[str]] = defaultdict(list)
    for gkey, members in by_group.items():
        ds_set = {m["source_dataset"] for m in members}
        bucket = next(iter(ds_set)) if len(ds_set) == 1 else "cross"
        buckets[bucket].append(gkey)

    group_to_split: dict[str, str] = {}
    for bucket_name in sorted(buckets.keys()):
        gkeys = sorted(buckets[bucket_name])
        rng = random.Random(f"{seed}_{bucket_name}")
        rng.shuffle(gkeys)

        total_imgs = sum(len(by_group[g]) for g in gkeys)
        train_target = total_imgs * train_ratio
        val_target = total_imgs * (train_ratio + val_ratio)

        cum = 0
        for g in gkeys:
            gsize = len(by_group[g])
            # Decide split based on midpoint of group relative to cumulative target.
            midpoint = cum + gsize * 0.5
            if midpoint <= train_target:
                group_to_split[g] = "train"
            elif midpoint <= val_target:
                group_to_split[g] = "val"
            else:
                group_to_split[g] = "test"
            cum += gsize

    assigned: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        item["split"] = group_to_split[rec["group_key"]]
        assigned.append(item)
    return assigned


def save_split_manifest(records: list[dict[str, Any]], output_csv: Path) -> pd.DataFrame:
    """Write `split_manifest.csv` with required audit columns."""
    rows = [
        {
            "image_id": r["image_id"],
            "source_dataset": r["source_dataset"],
            "rel_path": r["raw_rel_path"],
            "group_key": r["group_key"],
            "md5": r["md5"],
            "phash": r["phash"],
            "split": r["split"],
            "num_boxes": int(r["num_boxes"]),
        }
        for r in records
    ]
    df = pd.DataFrame(
        rows,
        columns=["image_id", "source_dataset", "rel_path", "group_key", "md5", "phash", "split", "num_boxes"],
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    return df
