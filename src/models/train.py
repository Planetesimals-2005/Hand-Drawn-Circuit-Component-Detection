#!/usr/bin/env python3
"""Unified config-driven YOLO11 training entrypoint.

Features:
- Driven strictly by YAML configs in `configs/experiments/` (zero hardcoded absolute paths).
- Supports `--smoke` quick verification mode (`epochs=2`, small batch, isolated under
  `outputs/smoke_tests/`, never polluting official runs or `docs/experiment_log.md`).
- Supports both official weights (`yolo11n.pt`/`s`/`m`) and custom architecture YAML +
  compatible pretrained transfer (`YOLO(custom_yaml).load(pretrained_weights)`).
- Automatically fixes random seeds (`seed=42`, `deterministic=True`), enables AMP,
  reports GPU model & free VRAM before training, saves resolved config snapshot and
  verified validation metrics JSON, and appends official runs to `docs/experiment_log.md`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def inspect_hardware(requested_device: str) -> dict[str, Any]:
    """Inspect and print Python/PyTorch/CUDA/GPU VRAM status before training."""
    cuda_ok = torch.cuda.is_available()
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "cuda_available": cuda_ok,
        "requested_device": str(requested_device),
        "gpu_name": "CPU",
        "vram_total_mib": 0.0,
        "vram_free_mib": 0.0,
    }
    print("=" * 72)
    print("[HARDWARE CHECK]")
    print(f"  Python      : {info['python_version']}")
    print(f"  PyTorch     : {info['torch_version']} (CUDA available={cuda_ok})")
    print(f"  Ultralytics : {info['ultralytics_version']}")
    if cuda_ok:
        dev_idx = 0
        if str(requested_device).isdigit():
            dev_idx = int(requested_device)
        props = torch.cuda.get_device_properties(dev_idx)
        free_b, total_b = torch.cuda.mem_get_info(dev_idx)
        info["gpu_name"] = props.name
        info["vram_total_mib"] = round(total_b / (1024.0**2), 1)
        info["vram_free_mib"] = round(free_b / (1024.0**2), 1)
        print(f"  GPU Device  : [{dev_idx}] {info['gpu_name']}")
        print(f"  VRAM        : {info['vram_free_mib']:.0f} MiB free / {info['vram_total_mib']:.0f} MiB total")
        if info["vram_free_mib"] < 2500:
            print("  [WARN] Available VRAM is below 2.5 GiB; close GPU-heavy apps to avoid OOM.")
    else:
        print("  GPU Device  : None (CUDA unavailable)")
        if str(requested_device).lower() != "cpu":
            print("=" * 72)
            raise RuntimeError(
                f"Requested GPU device '{requested_device}', but torch.cuda.is_available() is False "
                f"(installed torch={torch.__version__}). Please install PyTorch CUDA build in `hcd-yolo` "
                f"(e.g., `pip install --force-reinstall torch torchvision --index-url "
                f"https://download.pytorch.org/whl/cu128`) or explicitly pass `--device cpu`."
            )
    print("=" * 72)
    return info


def resolve_project_path(rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def build_model(model_cfg_dict: dict[str, Any]) -> tuple[YOLO, str]:
    """Initialize YOLO model from official weights or custom YAML + compatible pretrained weights."""
    custom_cfg = model_cfg_dict.get("cfg")
    weights = model_cfg_dict.get("weights")
    pretrained = model_cfg_dict.get("pretrained_weights")

    if custom_cfg:
        cfg_path = resolve_project_path(str(custom_cfg))
        assert cfg_path is not None and cfg_path.exists(), f"Custom model YAML not found: {cfg_path}"
        print(f"[MODEL] Building custom architecture from: {cfg_path.relative_to(PROJECT_ROOT).as_posix()}")
        model = YOLO(str(cfg_path))
        desc = cfg_path.relative_to(PROJECT_ROOT).as_posix()
        if pretrained:
            pre_path = resolve_project_path(str(pretrained))
            weight_arg = str(pre_path) if (pre_path is not None and pre_path.exists()) else str(pretrained)
            print(f"[MODEL] Loading compatible pretrained weights via .load(): {pretrained}")
            model = model.load(weight_arg)
            desc = f"{desc} + load({pretrained})"
        return model, desc

    if not weights:
        raise ValueError("Experiment config must specify either `model.weights` or `model.cfg`.")
    w_path = resolve_project_path(str(weights))
    weight_arg = str(w_path) if (w_path is not None and w_path.exists()) else str(weights)
    print(f"[MODEL] Loading pretrained model: {weights}")
    return YOLO(weight_arg), str(weights)


def extract_metrics_summary(
    save_dir: Path,
    train_results: Any,
    imgsz: int,
    device: str,
    hw_info: dict[str, Any],
    wall_time_sec: float,
    model_desc: str,
    exp_name: str,
    is_smoke: bool,
) -> dict[str, Any]:
    """Collect real validation metrics, parameter count, GFLOPs, and latency from trained weights."""
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    ckpt_path = best_pt if best_pt.exists() else last_pt

    params = 0
    gflops = 0.0
    if ckpt_path.exists():
        eval_model = YOLO(str(ckpt_path))
        params = int(get_num_params(eval_model.model))
        try:
            gflops = round(float(get_flops(eval_model.model, imgsz=imgsz)), 3)
        except Exception:
            gflops = 0.0

    results_dict = getattr(train_results, "results_dict", {}) or {}
    speed_dict = getattr(train_results, "speed", {}) or {}

    precision = float(results_dict.get("metrics/precision(B)", 0.0))
    recall = float(results_dict.get("metrics/recall(B)", 0.0))
    map50 = float(results_dict.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(results_dict.get("metrics/mAP50-95(B)", 0.0))
    infer_ms = float(speed_dict.get("inference", 0.0))

    peak_vram_mb = 0.0
    if torch.cuda.is_available() and str(device).lower() != "cpu":
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0**2), 1)

    best_rel = ckpt_path.relative_to(PROJECT_ROOT).as_posix() if ckpt_path.exists() else ""
    summary = {
        "experiment": exp_name,
        "smoke_test": bool(is_smoke),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_desc,
        "imgsz": int(imgsz),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "map50": round(map50, 5),
        "map50_95": round(map50_95, 5),
        "params": params,
        "params_m": round(params / 1e6, 3),
        "gflops": gflops,
        "inference_ms_per_img": round(infer_ms, 3),
        "gpu_name": hw_info["gpu_name"],
        "peak_vram_mib": peak_vram_mb,
        "wall_time_sec": round(wall_time_sec, 2),
        "save_dir": save_dir.relative_to(PROJECT_ROOT).as_posix(),
        "best_weights": best_rel,
    }
    return summary


def append_experiment_log(
    log_path: Path,
    exp_cfg: dict[str, Any],
    summary: dict[str, Any],
    config_rel_path: str,
) -> None:
    """Append a structured experiment record to `docs/experiment_log.md` (official runs only)."""
    exp_meta = exp_cfg.get("experiment", {})
    today = datetime.now().strftime("%Y-%m-%d")
    entry = (
        f"\n---\n\n"
        f"### [{today}] {summary['experiment']}\n"
        f"- **实验目的**：{exp_meta.get('purpose', 'N/A')}\n"
        f"- **变更变量**：{exp_meta.get('changed_vars', 'N/A')}\n"
        f"- **复现命令**：\n"
        f"  ```powershell\n"
        f"  python \"src/models/train.py\" --config \"{config_rel_path}\"\n"
        f"  ```\n"
        f"- **结果路径**：`{summary['save_dir']}`（权重：`{summary['best_weights']}`）\n"
        f"- **核心指标（Val 实测）**：Precision=`{summary['precision']:.4f}` | "
        f"Recall=`{summary['recall']:.4f}` | mAP@0.5=`{summary['map50']:.4f}` | "
        f"mAP@0.5:0.95=`{summary['map50_95']:.4f}` | Params=`{summary['params_m']:.2f}M` | "
        f"GFLOPs=`{summary['gflops']:.2f}` | Infer=`{summary['inference_ms_per_img']:.2f} ms/img` | "
        f"Peak VRAM=`{summary['peak_vram_mib']:.0f} MiB` | Time=`{summary['wall_time_sec']:.1f} s`\n"
        f"- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。\n"
    )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(entry)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Config-driven YOLO11 training script.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--paths-config", type=str, default="configs/paths.yaml")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick 2-epoch smoke test isolated in outputs/smoke_tests/ (does not log to experiment_log.md).",
    )
    parser.add_argument("--device", type=str, default=None, help="Override device (e.g. '0' or 'cpu').")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size.")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--exist-ok", action="store_true", help="Allow overwriting existing output run dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg_path = resolve_project_path(args.config)
    assert cfg_path is not None and cfg_path.exists(), f"Experiment config not found: {cfg_path}"
    paths_cfg = yaml.safe_load((PROJECT_ROOT / args.paths_config).read_text(encoding="utf-8"))
    exp_cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    resolved = copy.deepcopy(exp_cfg)
    exp_name = str(resolved.get("experiment", {}).get("name", cfg_path.stem))
    train_cfg: dict[str, Any] = dict(resolved.get("train", {}))

    # Apply CLI overrides
    if args.device is not None:
        train_cfg["device"] = args.device
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.batch is not None:
        train_cfg["batch"] = args.batch
    if args.imgsz is not None:
        train_cfg["imgsz"] = args.imgsz
    if args.workers is not None:
        train_cfg["workers"] = args.workers

    # Enforce safe defaults
    train_cfg.setdefault("seed", int(paths_cfg.get("project", {}).get("seed", 42)))
    train_cfg.setdefault("deterministic", True)
    train_cfg.setdefault("amp", True)
    train_cfg.setdefault("workers", 4)
    train_cfg.setdefault("device", "0")

    # Smoke-test overrides (isolated output, never touches official runs)
    if args.smoke:
        train_cfg["epochs"] = 2
        train_cfg["patience"] = 0
        train_cfg["batch"] = min(int(train_cfg.get("batch", 8)), 4)
        train_cfg["close_mosaic"] = 0
        project_rel = paths_cfg["outputs"]["smoke_tests_dir"]
        run_name = f"{exp_name}_smoke"
        exist_ok = True
        print(f"[SMOKE MODE] Overriding epochs=2, batch={train_cfg['batch']}, output={project_rel}/{run_name}")
    else:
        project_rel = paths_cfg["outputs"]["runs_dir"]
        run_name = exp_name
        exist_ok = bool(args.exist_ok)

    resolved["train"] = train_cfg
    resolved["runtime"] = {
        "smoke": bool(args.smoke),
        "project_rel": project_rel,
        "run_name": run_name,
        "config_rel": cfg_path.relative_to(PROJECT_ROOT).as_posix(),
    }

    # Ensure CWD is project root so Ultralytics resolves relative dataset YAMLs cleanly.
    os.chdir(PROJECT_ROOT)

    set_global_seed(int(train_cfg["seed"]), bool(train_cfg["deterministic"]))
    hw_info = inspect_hardware(str(train_cfg["device"]))

    data_yaml_rel = str(resolved["data"]["yaml"])
    data_yaml_path = resolve_project_path(data_yaml_rel)
    assert data_yaml_path is not None and data_yaml_path.exists(), f"Dataset YAML not found: {data_yaml_path}"

    model, model_desc = build_model(resolved["model"])

    if torch.cuda.is_available() and str(train_cfg["device"]).lower() != "cpu":
        torch.cuda.reset_peak_memory_stats()

    # Build clean kwargs for Ultralytics model.train()
    allowed_train_keys = {
        "epochs",
        "patience",
        "batch",
        "imgsz",
        "workers",
        "device",
        "amp",
        "seed",
        "deterministic",
        "optimizer",
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "warmup_epochs",
        "cos_lr",
        "close_mosaic",
        "cache",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "bgr",
        "mosaic",
        "mixup",
        "copy_paste",
        "erasing",
        "save_period",
        "plots",
    }
    train_kwargs = {k: v for k, v in train_cfg.items() if k in allowed_train_keys and v is not None}
    train_kwargs.update(
        {
            "data": str(data_yaml_path),
            "project": str(PROJECT_ROOT / project_rel),
            "name": run_name,
            "exist_ok": exist_ok,
        }
    )

    print(f"[TRAIN] Starting `{run_name}` on `{data_yaml_rel}` ...")
    t0 = time.perf_counter()
    train_results = model.train(**train_kwargs)
    wall_time = time.perf_counter() - t0

    save_dir = Path(model.trainer.save_dir)
    # 1. Save full effective resolved config snapshot
    (save_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # 2. Save real validation metrics & efficiency summary JSON
    summary = extract_metrics_summary(
        save_dir=save_dir,
        train_results=train_results,
        imgsz=int(train_cfg["imgsz"]),
        device=str(train_cfg["device"]),
        hw_info=hw_info,
        wall_time_sec=wall_time,
        model_desc=model_desc,
        exp_name=run_name,
        is_smoke=bool(args.smoke),
    )
    metrics_path = save_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Append to docs/experiment_log.md for official runs only
    if not args.smoke:
        log_path = PROJECT_ROOT / paths_cfg["docs"]["experiment_log"]
        append_experiment_log(
            log_path=log_path,
            exp_cfg=resolved,
            summary=summary,
            config_rel_path=cfg_path.relative_to(PROJECT_ROOT).as_posix(),
        )
        print(f"[LOG] Appended experiment entry to: {log_path.relative_to(PROJECT_ROOT).as_posix()}")
    else:
        print("[SMOKE] Skipped appending to docs/experiment_log.md.")

    print("=" * 72)
    print(f"[DONE] Run complete: {summary['save_dir']}")
    print(
        f"  Val Metrics : P={summary['precision']:.4f}, R={summary['recall']:.4f}, "
        f"mAP50={summary['map50']:.4f}, mAP50-95={summary['map50_95']:.4f}"
    )
    print(
        f"  Complexity  : Params={summary['params_m']:.2f}M, GFLOPs={summary['gflops']:.2f}, "
        f"Infer={summary['inference_ms_per_img']:.2f} ms/img"
    )
    print(f"  Resources   : GPU={summary['gpu_name']}, Peak VRAM={summary['peak_vram_mib']:.0f} MiB, Time={summary['wall_time_sec']:.1f}s")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
