#!/usr/bin/env python3
"""Pluggable preprocessing module for hand-drawn circuit diagram images.

Supported modes:
- `raw`: Original BGR image unchanged.
- `clahe`: LAB L-channel CLAHE local contrast enhancement (preserves thin lines).
- `shadow_clean`: Large-kernel morphological background illumination estimation +
  reflectance division (removes smartphone shadows and uneven paper lighting) +
  gentle LAB CLAHE contrast normalization without salt-and-pepper noise.

Can also be invoked directly to generate 3-column comparison figures
(`Raw | CLAHE | Shadow-Clean`) in `outputs/preprocess_demo/`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# Clean publication CJK font configuration (Windows prioritizes Microsoft YaHei / SimHei)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EnhanceMode = Literal["raw", "clahe", "shadow_clean"]
VALID_MODES: tuple[str, ...] = ("raw", "clahe", "shadow_clean")


def read_bgr_unicode(path: Path) -> np.ndarray:
    """Safely read BGR uint8 image on Windows paths containing spaces or Unicode."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {path}")
    return img


def write_bgr_unicode(path: Path, img: np.ndarray, quality: int = 95) -> None:
    """Safely write BGR uint8 image on Windows paths containing spaces or Unicode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"OpenCV failed to encode image: {path}")
    buf.tofile(str(path))


def _apply_clahe_lab(
    bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly on the LAB L-channel so stroke color balance is preserved."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _estimate_illumination_bg(l_ch: np.ndarray, downscale_max_side: int = 512) -> np.ndarray:
    """Estimate smooth local paper illumination via large-kernel morphological closing.

    Runs on a downscaled proxy of the L-channel for speed on 4K mobile photos while
    tracking both broad lighting gradients and tighter smartphone shadows cleanly.
    """
    h, w = l_ch.shape[:2]
    scale = min(1.0, float(downscale_max_side) / float(max(h, w)))
    if scale < 1.0:
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        small = cv2.resize(l_ch, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = l_ch

    # Kernel size ~4% of shorter side (guaranteed odd >= 13) removes strokes while
    # preserving local shadow edges so uneven lighting is neutralized cleanly.
    k = int(round(min(small.shape[:2]) * 0.04))
    k = max(13, min(35, k | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

    blur_k = max(9, (k + 2) | 1)
    smooth_small = cv2.GaussianBlur(closed, (blur_k, blur_k), 0)

    if scale < 1.0:
        bg = cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = smooth_small
    return bg.astype(np.float32)


def _apply_shadow_clean(
    bgr: np.ndarray,
    clip_limit: float = 1.4,
    tile_grid_size: tuple[int, int] = (8, 8),
    bg_target: float = 250.0,
) -> np.ndarray:
    """Remove uneven lighting/shadows via morphological background division + gentle CLAHE.

    Design goals:
    - Eliminate hand/phone shadows and uneven paper brightness.
    - Keep thin pencil/pen strokes continuous and crisp (no hard binarization).
    - Suppress paper-grain amplification so textured/notebook pages stay noise-free.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Edge-preserving bilateral filter suppresses fine paper grain before division.
    l_clean = cv2.bilateralFilter(l_ch, d=7, sigmaColor=22, sigmaSpace=22)
    bg = _estimate_illumination_bg(l_clean)

    # Reflectance normalization: ratio of pixel luminance to local paper illumination.
    ratio = l_clean.astype(np.float32) / np.maximum(bg, 16.0)
    # Smooth highlight compression lifts paper grain (ratio >= 0.90) gently toward clean white
    # while preserving dark stroke contrast (ratio < 0.85) untouched.
    norm_l = np.clip(ratio * bg_target, 0.0, 255.0)
    paper_mask = np.clip((ratio - 0.86) / 0.14, 0.0, 1.0)
    norm_l = norm_l * (1.0 - 0.55 * paper_mask) + 252.0 * (0.55 * paper_mask)
    norm_l_u8 = np.clip(norm_l, 0.0, 255.0).astype(np.uint8)

    # Gentle CLAHE blended with reflectance map enhances faint strokes without grain snowflakes.
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_clahe = clahe.apply(norm_l_u8)
    l_enh = cv2.addWeighted(norm_l_u8, 0.55, l_clahe, 0.45, 0)

    # Gently attenuate yellowish paper color cast while preserving ink hue.
    a_f = 128.0 + (a_ch.astype(np.float32) - 128.0) * 0.55
    b_f = 128.0 + (b_ch.astype(np.float32) - 128.0) * 0.55
    merged = cv2.merge(
        (
            l_enh,
            np.clip(a_f, 0.0, 255.0).astype(np.uint8),
            np.clip(b_f, 0.0, 255.0).astype(np.uint8),
        )
    )
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def enhance_circuit_image(
    bgr: np.ndarray,
    mode: EnhanceMode = "raw",
    clip_limit: float | None = None,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Unified preprocessing entrypoint for hand-drawn circuit images.

    Args:
        bgr: Input image in OpenCV BGR uint8 format.
        mode: One of `"raw"`, `"clahe"`, `"shadow_clean"`.
        clip_limit: Optional CLAHE clipLimit override.
        tile_grid_size: CLAHE tile grid size.

    Returns:
        Processed image in OpenCV BGR uint8 format with identical spatial shape.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR uint8 numpy array.")
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")

    if mode == "raw":
        return bgr.copy()
    if mode == "clahe":
        cl = 2.0 if clip_limit is None else float(clip_limit)
        return _apply_clahe_lab(bgr, clip_limit=cl, tile_grid_size=tile_grid_size)
    cl = 1.4 if clip_limit is None else float(clip_limit)
    return _apply_shadow_clean(bgr, clip_limit=cl, tile_grid_size=tile_grid_size)


def _score_illumination_and_contrast(img_path: Path) -> tuple[float, float]:
    """Return (illumination_std_score, stroke_contrast_score) for sample selection."""
    bgr = read_bgr_unicode(img_path)
    h, w = bgr.shape[:2]
    scale = min(1.0, 480.0 / float(max(h, w)))
    small = cv2.resize(bgr, (max(32, int(w * scale)), max(32, int(h * scale)))) if scale < 1.0 else bgr
    l_ch = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    bg = _estimate_illumination_bg(l_ch.astype(np.uint8), downscale_max_side=256)
    # High bg std indicates stronger uneven lighting/shadow across the page.
    illum_std = float(np.std(bg))
    # Low p95 - p05 gap indicates faint strokes / low contrast.
    p05, p95 = np.percentile(l_ch, [5, 95])
    contrast_gap = float(p95 - p05)
    return illum_std, contrast_gap


def generate_comparison_demos(
    output_dir: Path,
    track_a_dir: Path,
    track_b_dir: Path,
    num_digitize: int = 2,
    num_cghd: int = 2,
    dpi: int = 300,
) -> list[Path]:
    """Pick typical shadowed/faint-stroke samples and render 3-column comparison figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    selected: list[tuple[str, str, Path]] = []

    # 1. Pick faintest / lowest-contrast samples from Digitize-HCD (Track A val/test)
    ta_manifest = pd.read_csv(track_a_dir / "split_manifest.csv")
    ta_sub = ta_manifest[ta_manifest["split"].isin(["val", "test"])].head(120)
    dig_scored: list[tuple[float, str, Path]] = []
    for row in ta_sub.itertuples(index=False):
        p = track_a_dir / "images" / row.split / f"{row.image_id}.jpg"
        if p.exists():
            illum_std, gap = _score_illumination_and_contrast(p)
            # Favor lower contrast gap or higher uneven lighting
            score = gap - 0.5 * illum_std
            dig_scored.append((score, str(row.image_id), p))
    dig_scored.sort(key=lambda x: x[0])
    for _, img_id, p in dig_scored[:num_digitize]:
        selected.append(("Digitize-HCD（浅笔迹/低对比度）", img_id, p))

    # 2. Pick strongest lighting-shadow samples from CGHD1152 (Track B val/test)
    if (track_b_dir / "split_manifest.csv").exists():
        tb_manifest = pd.read_csv(track_b_dir / "split_manifest.csv")
        cghd_sub = tb_manifest[
            (tb_manifest["source_dataset"] == "cghd1152") & (tb_manifest["split"].isin(["val", "test"]))
        ].head(120)
        cghd_scored: list[tuple[float, str, Path]] = []
        seen_groups: set[str] = set()
        for row in cghd_sub.itertuples(index=False):
            if row.group_key in seen_groups:
                continue
            p = track_b_dir / "images" / row.split / f"{row.image_id}.jpg"
            if p.exists():
                illum_std, _ = _score_illumination_and_contrast(p)
                cghd_scored.append((illum_std, str(row.image_id), p))
                seen_groups.add(str(row.group_key))
        cghd_scored.sort(key=lambda x: x[0], reverse=True)
        for _, img_id, p in cghd_scored[:num_cghd]:
            selected.append(("CGHD1152（手机实拍阴影）", img_id, p))

    saved_paths: list[Path] = []
    for idx, (tag, img_id, img_path) in enumerate(selected, start=1):
        bgr_raw = read_bgr_unicode(img_path)
        # Downscale very large 4K images cleanly for figure rendering
        h, w = bgr_raw.shape[:2]
        scale = min(1.0, 1400.0 / float(max(h, w)))
        if scale < 1.0:
            bgr_vis = cv2.resize(
                bgr_raw, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
            )
        else:
            bgr_vis = bgr_raw

        bgr_clahe = enhance_circuit_image(bgr_vis, mode="clahe")
        bgr_clean = enhance_circuit_image(bgr_vis, mode="shadow_clean")

        panels = [
            ("原始图像", cv2.cvtColor(bgr_vis, cv2.COLOR_BGR2RGB)),
            ("LAB 局部对比度增强", cv2.cvtColor(bgr_clahe, cv2.COLOR_BGR2RGB)),
            ("形态学去阴影增强", cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB)),
        ]

        aspect = bgr_vis.shape[1] / float(bgr_vis.shape[0])
        fig_w = 15.0
        fig_h = max(4.2, min(7.5, (fig_w / 3.0) / max(aspect, 0.55) + 0.9))
        fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h))
        for ax, (title, rgb) in zip(axes, panels):
            ax.imshow(rgb)
            ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
            ax.axis("off")
        fig.suptitle(f"{tag} — {img_id} ({w}×{h})", fontsize=12.8, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.94])

        out_path = output_dir / f"demo_{idx:02d}_{img_id}_compare.png"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Hand-drawn circuit image enhancement & demo generator.")
    parser.add_argument("--paths-config", type=str, default="configs/paths.yaml")
    parser.add_argument("--demo", action="store_true", help="Generate 4 3-column comparison demos.")
    parser.add_argument("--input", type=str, default=None, help="Optional single image to enhance.")
    parser.add_argument("--output", type=str, default=None, help="Optional output path for --input.")
    parser.add_argument("--mode", type=str, default="shadow_clean", choices=list(VALID_MODES))
    args = parser.parse_args()

    if args.input:
        in_path = Path(args.input)
        out_path = Path(args.output) if args.output else in_path.with_stem(f"{in_path.stem}_{args.mode}")
        bgr = read_bgr_unicode(in_path)
        enh = enhance_circuit_image(bgr, mode=args.mode)  # type: ignore[arg-type]
        write_bgr_unicode(out_path, enh)
        print(f"[DONE] Enhanced ({args.mode}) saved to: {out_path}")
        return 0

    # Default behavior (or --demo): generate the 4-sample 3-column comparison demos.
    paths_cfg = yaml.safe_load((PROJECT_ROOT / args.paths_config).read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / paths_cfg["outputs"]["preprocess_demo_dir"]
    track_a_dir = PROJECT_ROOT / paths_cfg["data"]["track_a_dir"]
    track_b_dir = PROJECT_ROOT / paths_cfg["data"]["track_b_dir"]

    saved = generate_comparison_demos(out_dir, track_a_dir, track_b_dir)
    print(f"[DONE] Generated {len(saved)} comparison figures in {out_dir.relative_to(PROJECT_ROOT).as_posix()}:")
    for p in saved:
        print(f"  - {p.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
