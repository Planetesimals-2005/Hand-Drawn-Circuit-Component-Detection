#!/usr/bin/env python3
"""Interactive & CLI experiment queue scheduler for YOLO11 circuit detection.

Features:
- Strictly relative paths resolved from project root (compatible with spaces on Windows).
- Uses `sys.executable` so every subprocess runs in the active Conda environment.
- Resume-safe: skips any training step whose `outputs/runs/<exp_name>/weights/best.pt`
  already exists (pass `--force` to override and retrain).
- Dual real-time logging: streams subprocess stdout/stderr live to console AND
  `outputs/logs/queue_<YYYYMMDD_HHMMSS>.log`.
- Graceful error handling: prompts to continue or abort interactively, or obeys
  `--continue-on-error` in unattended mode.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = PROJECT_ROOT / "configs" / "experiments"
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
EVAL_DIR = PROJECT_ROOT / "outputs" / "eval"
LOGS_DIR = PROJECT_ROOT / "outputs" / "logs"

TRACK_A_EXPS: dict[str, str] = {
    "exp01": "configs/experiments/exp01_track_a_yolo11n_640.yaml",
    "exp02": "configs/experiments/exp02_track_a_yolo11s_640.yaml",
    "exp03": "configs/experiments/exp03_track_a_yolo11m_640.yaml",
    "exp04": "configs/experiments/exp04_track_a_yolo11s_1024.yaml",
    "exp05": "configs/experiments/exp05_track_a_yolo11s_1024_handdrawn_aug.yaml",
    "exp05b": "configs/experiments/exp05b_track_a_yolo11s_1024_shadow_clean.yaml",
    "exp06": "configs/experiments/exp06_track_a_yolo11s_p2_1024.yaml",
}

TRACK_B_EXPS: dict[str, str] = {
    "exp07_dig": "configs/experiments/exp07_track_b_digitize_only.yaml",
    "exp07_merged": "configs/experiments/exp07_track_b_merged.yaml",
}


@dataclass
class TaskStep:
    title: str
    kind: str  # "train" | "prep" | "eval" | "error" | "cross_domain" | "plot"
    cmd: list[str]
    skip_if_exists: Path | None = None
    requires_exists: Path | None = None


def load_exp_meta(yaml_rel: str) -> dict[str, Any]:
    path = PROJECT_ROOT / yaml_rel
    if not path.exists():
        raise FileNotFoundError(f"Experiment config not found: {yaml_rel}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    exp_name = str(cfg.get("experiment", {}).get("name", path.stem))
    imgsz = int(cfg.get("train", {}).get("imgsz", 640))
    data_yaml = str(cfg.get("data", {}).get("yaml", "configs/dataset_track_a.yaml"))
    eval_batch = 4 if imgsz >= 1024 else 8
    best_pt = RUNS_DIR / exp_name / "weights" / "best.pt"
    return {
        "yaml_rel": Path(yaml_rel).as_posix(),
        "name": exp_name,
        "imgsz": imgsz,
        "data_yaml": data_yaml,
        "eval_batch": eval_batch,
        "best_pt": best_pt,
        "done": best_pt.is_file(),
    }


def format_cmd_preview(cmd: list[str]) -> str:
    """Format command cleanly with double quotes around paths containing spaces."""
    parts: list[str] = []
    for idx, tok in enumerate(cmd):
        if idx == 0:
            parts.append("python")
        elif " " in tok or "/" in tok or "\\" in tok:
            parts.append(f'"{tok}"')
        else:
            parts.append(tok)
    return " ".join(parts)


def make_train_step(yaml_rel: str, force: bool = False) -> TaskStep:
    meta = load_exp_meta(yaml_rel)
    cmd = [sys.executable, "src/models/train.py", "--config", meta["yaml_rel"]]
    if force:
        cmd.append("--exist-ok")
    return TaskStep(
        title=f"训练 {meta['name']} (imgsz={meta['imgsz']})",
        kind="train",
        cmd=cmd,
        skip_if_exists=None if force else meta["best_pt"],
    )


def make_eval_step(yaml_rel: str, force: bool = False) -> TaskStep:
    meta = load_exp_meta(yaml_rel)
    rel_weights = meta["best_pt"].relative_to(PROJECT_ROOT).as_posix()
    out_json = EVAL_DIR / meta["name"] / "metrics_test.json"
    return TaskStep(
        title=f"测试集评估 {meta['name']} (imgsz={meta['imgsz']})",
        kind="eval",
        cmd=[
            sys.executable,
            "src/evaluation/evaluate.py",
            "--weights",
            rel_weights,
            "--data",
            meta["data_yaml"],
            "--split",
            "test",
            "--imgsz",
            str(meta["imgsz"]),
            "--batch",
            str(meta["eval_batch"]),
        ],
        skip_if_exists=None if force else out_json,
        requires_exists=meta["best_pt"],
    )


def make_error_step(yaml_rel: str, force: bool = False) -> TaskStep:
    meta = load_exp_meta(yaml_rel)
    rel_weights = meta["best_pt"].relative_to(PROJECT_ROOT).as_posix()
    out_json = EVAL_DIR / meta["name"] / "error_summary.json"
    return TaskStep(
        title=f"错漏检归因 {meta['name']} (imgsz={meta['imgsz']})",
        kind="error",
        cmd=[
            sys.executable,
            "src/evaluation/error_analysis.py",
            "--weights",
            rel_weights,
            "--data",
            meta["data_yaml"],
            "--split",
            "test",
            "--imgsz",
            str(meta["imgsz"]),
            "--batch",
            str(meta["eval_batch"]),
        ],
        skip_if_exists=None if force else out_json,
        requires_exists=meta["best_pt"],
    )


def make_cross_domain_step(yaml_rel: str, force: bool = False) -> TaskStep:
    meta = load_exp_meta(yaml_rel)
    rel_weights = meta["best_pt"].relative_to(PROJECT_ROOT).as_posix()
    out_json = EVAL_DIR / f"{meta['name']}_cross_domain" / "cross_domain_report.json"
    return TaskStep(
        title=f"跨数据集域偏移评测 {meta['name']}",
        kind="cross_domain",
        cmd=[
            sys.executable,
            "src/evaluation/cross_domain_eval.py",
            "--weights",
            rel_weights,
            "--in-domain-data",
            "configs/dataset_track_b_digitize.yaml",
            "--cross-domain-data",
            "configs/dataset_track_b_cghd.yaml",
            "--split",
            "test",
            "--imgsz",
            str(meta["imgsz"]),
            "--batch",
            str(meta["eval_batch"]),
        ],
        skip_if_exists=None if force else out_json,
        requires_exists=meta["best_pt"],
    )


def make_prep_enhanced_step(force: bool = False) -> TaskStep:
    enh_yaml = PROJECT_ROOT / "configs" / "dataset_track_a_enhanced.yaml"
    return TaskStep(
        title="离线生成 Track A 去阴影增强数据集副本 (shadow_clean)",
        kind="prep",
        cmd=[sys.executable, "src/preprocess/prepare_enhanced_dataset.py", "--mode", "shadow_clean"],
        skip_if_exists=None if force else enh_yaml,
    )


def make_plot_step() -> TaskStep:
    return TaskStep(
        title="刷新全部汇总表与 300 DPI 论文插图",
        kind="plot",
        cmd=[sys.executable, "src/evaluation/plot_figures.py"],
    )


def build_preset_queue(preset: str, force: bool = False, single_config: str | None = None) -> tuple[str, list[TaskStep]]:
    """Build ordered task queue for the requested preset."""
    if preset == "1":
        desc = "Preset [1]: Track A 剩余消融 (Exp05 手绘增强 + Exp06 YOLO11s-P2)"
        steps = [
            make_train_step(TRACK_A_EXPS["exp05"], force=force),
            make_train_step(TRACK_A_EXPS["exp06"], force=force),
            make_eval_step(TRACK_A_EXPS["exp05"], force=force),
            make_error_step(TRACK_A_EXPS["exp05"], force=force),
            make_eval_step(TRACK_A_EXPS["exp06"], force=force),
            make_error_step(TRACK_A_EXPS["exp06"], force=force),
            make_plot_step(),
        ]
        return desc, steps

    if preset == "2":
        desc = "Preset [2]: 生成 Track A 去阴影增强副本并跑 Exp05b 对比实验"
        steps = [
            make_prep_enhanced_step(force=force),
            make_train_step(TRACK_A_EXPS["exp05b"], force=force),
            make_eval_step(TRACK_A_EXPS["exp05b"], force=force),
            make_error_step(TRACK_A_EXPS["exp05b"], force=force),
            make_plot_step(),
        ]
        return desc, steps

    if preset == "3":
        desc = "Preset [3]: Track B 跨数据集实验 (Exp07_digitize_only + Exp07_merged) + 域偏移报告"
        steps = [
            make_train_step(TRACK_B_EXPS["exp07_dig"], force=force),
            make_train_step(TRACK_B_EXPS["exp07_merged"], force=force),
            make_cross_domain_step(TRACK_B_EXPS["exp07_dig"], force=force),
            make_cross_domain_step(TRACK_B_EXPS["exp07_merged"], force=force),
            make_plot_step(),
        ]
        return desc, steps

    if preset == "4":
        desc = "Preset [4]: 一键挂机全流程 (Exp05 + Exp06 + Exp07) + 自动评估、错漏检、跨域评测与 300 DPI 出图"
        steps = [
            # Training queue (auto-skips already finished runs unless --force)
            make_train_step(TRACK_A_EXPS["exp01"], force=force),
            make_train_step(TRACK_A_EXPS["exp02"], force=force),
            make_train_step(TRACK_A_EXPS["exp03"], force=force),
            make_train_step(TRACK_A_EXPS["exp04"], force=force),
            make_train_step(TRACK_A_EXPS["exp05"], force=force),
            make_train_step(TRACK_A_EXPS["exp06"], force=force),
            make_train_step(TRACK_B_EXPS["exp07_dig"], force=force),
            make_train_step(TRACK_B_EXPS["exp07_merged"], force=force),
            # Evaluation & diagnostics
            make_eval_step(TRACK_A_EXPS["exp01"], force=force),
            make_eval_step(TRACK_A_EXPS["exp02"], force=force),
            make_eval_step(TRACK_A_EXPS["exp03"], force=force),
            make_eval_step(TRACK_A_EXPS["exp04"], force=force),
            make_eval_step(TRACK_A_EXPS["exp05"], force=force),
            make_eval_step(TRACK_A_EXPS["exp06"], force=force),
            make_error_step(TRACK_A_EXPS["exp02"], force=force),
            make_error_step(TRACK_A_EXPS["exp04"], force=force),
            make_error_step(TRACK_A_EXPS["exp05"], force=force),
            make_error_step(TRACK_A_EXPS["exp06"], force=force),
            make_cross_domain_step(TRACK_B_EXPS["exp07_dig"], force=force),
            make_cross_domain_step(TRACK_B_EXPS["exp07_merged"], force=force),
            make_plot_step(),
        ]
        return desc, steps

    if preset == "5":
        desc = "Preset [5]: 仅刷新所有已有权重的测试集评估与 300 DPI 图表（不重训）"
        steps: list[TaskStep] = []
        for y in TRACK_A_EXPS.values():
            meta = load_exp_meta(y)
            if meta["done"]:
                steps.append(make_eval_step(y, force=True))
                if any(tag in meta["name"] for tag in ("exp02", "exp04", "exp05", "exp06")):
                    steps.append(make_error_step(y, force=True))
        for y in TRACK_B_EXPS.values():
            meta = load_exp_meta(y)
            if meta["done"]:
                steps.append(make_cross_domain_step(y, force=True))
        steps.append(make_plot_step())
        return desc, steps

    if preset == "6":
        if not single_config:
            raise ValueError("Preset 6 requires selecting a config YAML.")
        desc = f"Preset [6]: 单独运行配置 {single_config}"
        steps = [make_train_step(single_config, force=force)]
        if "track_b" in single_config.lower():
            steps.append(make_cross_domain_step(single_config, force=True))
        else:
            steps.append(make_eval_step(single_config, force=True))
        steps.append(make_plot_step())
        return desc, steps

    raise ValueError(f"Unknown preset: {preset}")


def print_status_board() -> None:
    print("\n" + "=" * 76)
    print("  手绘电路图元器件检测系统 — YOLO11 实验队列调度器")
    print("=" * 76)
    print("  当前实验权重状态 (outputs/runs/*/weights/best.pt)：")
    all_items = list(TRACK_A_EXPS.values()) + list(TRACK_B_EXPS.values())
    for y in all_items:
        meta = load_exp_meta(y)
        badge = "[已完成]" if meta["done"] else "[待训练]"
        print(f"    {badge} {meta['name']:<42s} imgsz={meta['imgsz']}")
    print("-" * 76)


def interactive_select() -> tuple[str, str | None, bool]:
    print_status_board()
    print("  请选择要执行的任务队列：")
    print("    [1] 跑完 Track A 剩余消融 (Exp05 手绘增强 + Exp06 YOLO11s-P2)")
    print("    [2] 离线生成 Track A 去阴影数据集副本并跑 Exp05b 对比实验")
    print("    [3] 跑完 Track B 跨数据集实验 (Exp07_dig + Exp07_merged) + 域偏移报告")
    print("    [4] 一键挂机跑完所有未完成实验 + 自动评估/错漏检/跨域/300 DPI 出图")
    print("    [5] 仅刷新所有已有权重的测试集评估与 300 DPI 图表（不重训）")
    print("    [6] 自由选择单个实验配置文件运行")
    print("    [0] 退出")
    print("-" * 76)

    choice = input("  请输入选项编号 [0-6]: ").strip()
    if choice == "0":
        return "0", None, False
    if choice not in {"1", "2", "3", "4", "5", "6"}:
        print("  [WARN] 无效选项，已取消。")
        return "0", None, False

    single_cfg: str | None = None
    if choice == "6":
        yamls = sorted(CONFIGS_DIR.glob("*.yaml"))
        print("\n  可用实验配置文件：")
        for idx, yp in enumerate(yamls, start=1):
            rel = yp.relative_to(PROJECT_ROOT).as_posix()
            print(f"    [{idx}] {rel}")
        raw_idx = input("  请输入配置文件编号: ").strip()
        if not raw_idx.isdigit() or not (1 <= int(raw_idx) <= len(yamls)):
            print("  [WARN] 编号无效，已取消。")
            return "0", None, False
        single_cfg = yamls[int(raw_idx) - 1].relative_to(PROJECT_ROOT).as_posix()

    force = False
    if choice in {"1", "2", "3", "4", "6"}:
        ans = input("  若检测到已有 best.pt，是否强制重跑? [y/N]: ").strip().lower()
        force = ans in {"y", "yes"}
    return choice, single_cfg, force


def run_queue(
    desc: str,
    steps: list[TaskStep],
    dry_run: bool = False,
    continue_on_error: bool = False,
    interactive: bool = False,
) -> int:
    print("\n" + "=" * 76)
    print(f"  {desc}")
    print(f"  模式: {'DRY-RUN 预览（不启动真实训练/不写日志）' if dry_run else 'LIVE 执行'} | 步骤数: {len(steps)}")
    print("=" * 76)

    if dry_run:
        run_count = skip_count = 0
        for idx, st in enumerate(steps, start=1):
            will_skip = st.skip_if_exists is not None and st.skip_if_exists.is_file()
            if will_skip:
                skip_count += 1
                tag = "[SKIP 已存在]"
            else:
                run_count += 1
                tag = "[RUN ]"
            print(f"  {idx:02d}. {tag} {st.title}")
            print(f"      CMD: {format_cmd_preview(st.cmd)}")
            if will_skip and st.skip_if_exists is not None:
                print(f"      WHY: 已存在 {st.skip_if_exists.relative_to(PROJECT_ROOT).as_posix()}")
        print("-" * 76)
        print(f"  [DRY-RUN 汇总] 将执行 {run_count} 步，自动跳过 {skip_count} 步。")
        print("=" * 76)
        return 0

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"queue_{ts}.log"
    print(f"  实时日志文件: {log_path.relative_to(PROJECT_ROOT).as_posix()}")
    print("=" * 76)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    summary_rows: list[tuple[int, str, str, float]] = []
    any_failed = False

    with log_path.open("w", encoding="utf-8") as log_f:
        def _log(msg: str) -> None:
            print(msg, flush=True)
            log_f.write(msg + "\n")
            log_f.flush()

        _log(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START {desc}")

        for idx, st in enumerate(steps, start=1):
            # 1. Resume-safe skip check
            if st.skip_if_exists is not None and st.skip_if_exists.is_file():
                rel_s = st.skip_if_exists.relative_to(PROJECT_ROOT).as_posix()
                _log(f"\n[{idx:02d}/{len(steps):02d}] [SKIP] {st.title} (已存在: {rel_s})")
                summary_rows.append((idx, st.title, "SKIPPED", 0.0))
                continue

            # 2. Prerequisite artifact check (e.g., eval requires best.pt)
            if st.requires_exists is not None and not st.requires_exists.is_file():
                rel_r = st.requires_exists.relative_to(PROJECT_ROOT).as_posix()
                _log(f"\n[{idx:02d}/{len(steps):02d}] [SKIP] {st.title} (缺少依赖权重: {rel_r})")
                summary_rows.append((idx, st.title, "SKIPPED_MISSING", 0.0))
                continue

            _log(f"\n[{idx:02d}/{len(steps):02d}] [RUN] {st.title}")
            _log(f"CMD: {format_cmd_preview(st.cmd)}")
            t0 = time.perf_counter()
            try:
                proc = subprocess.Popen(
                    st.cmd,
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_f.write(line)
                log_f.flush()
                rc = proc.wait()
            except KeyboardInterrupt:
                elapsed = time.perf_counter() - t0
                _log(f"\n[ABORT] 用户手动中断: {st.title} ({elapsed:.1f}s)")
                summary_rows.append((idx, st.title, "ABORTED", elapsed))
                any_failed = True
                break
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                _log(f"[ERROR] 启动失败: {st.title} -> {exc}")
                summary_rows.append((idx, st.title, "FAILED", elapsed))
                any_failed = True
                rc = -1

            elapsed = time.perf_counter() - t0
            if rc == 0:
                _log(f"[OK] {st.title} 完成 ({elapsed:.1f}s)")
                summary_rows.append((idx, st.title, "SUCCEEDED", elapsed))
            else:
                any_failed = True
                _log(f"[FAIL] {st.title} 失败，退出码={rc} ({elapsed:.1f}s)")
                summary_rows.append((idx, st.title, f"FAILED(rc={rc})", elapsed))
                if continue_on_error:
                    _log("[CONTINUE] 已启用 --continue-on-error，继续执行后续步骤。")
                elif interactive:
                    ans = input("\n  当前步骤失败，是否继续执行剩余任务? [y/N]: ").strip().lower()
                    if ans not in {"y", "yes"}:
                        _log("[STOP] 用户选择中止队列。")
                        break
                else:
                    _log("[STOP] 检测到错误，队列已安全中止（可附加 --continue-on-error 跳过失败项）。")
                    break

        _log("\n" + "=" * 76)
        _log("  队列执行汇总")
        _log("=" * 76)
        for idx, title, status, elapsed in summary_rows:
            _log(f"  {idx:02d}. [{status:<15s}] {elapsed:7.1f}s | {title}")
        _log(f"  完整日志: {log_path.relative_to(PROJECT_ROOT).as_posix()}")
        _log("=" * 76)

    return 1 if any_failed else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO11 experiment queue scheduler (Windows friendly).")
    parser.add_argument("--preset", type=str, choices=["1", "2", "3", "4", "5", "6"], default=None)
    parser.add_argument("--config", type=str, default=None, help="Run a single experiment YAML (implies preset 6).")
    parser.add_argument("--force", action="store_true", help="Force re-running even if best.pt already exists.")
    parser.add_argument("--dry-run", action="store_true", help="Preview commands & skip status without executing.")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep running remaining tasks after failure.")
    return parser.parse_args()


def main() -> int:
    os.chdir(PROJECT_ROOT)
    args = parse_args()

    interactive = False
    if args.config:
        preset, single_cfg, force = "6", args.config, bool(args.force)
    elif args.preset:
        preset, single_cfg, force = args.preset, None, bool(args.force)
    elif args.dry_run:
        # Default dry-run preview shows the full queue (Preset 4) non-interactively
        preset, single_cfg, force = "4", None, bool(args.force)
    else:
        interactive = True
        preset, single_cfg, force = interactive_select()
        if preset == "0":
            return 0

    desc, steps = build_preset_queue(preset, force=force, single_config=single_cfg)
    return run_queue(
        desc=desc,
        steps=steps,
        dry_run=bool(args.dry_run),
        continue_on_error=bool(args.continue_on_error),
        interactive=interactive,
    )


if __name__ == "__main__":
    raise SystemExit(main())
