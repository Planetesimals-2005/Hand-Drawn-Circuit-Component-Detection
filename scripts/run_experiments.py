#!/usr/bin/env python3
"""Interactive & CLI experiment queue scheduler for YOLO11 circuit detection.

Features:
- Auto-discovers `configs/experiments/exp*.yaml` in natural order (supports adding
  new experiments like `exp08`, `exp09`, `exp10` without editing this script).
- Strictly relative paths resolved from project root (compatible with spaces on Windows).
- Uses `sys.executable` so every subprocess runs in the active Conda environment.
- Resume-safe: skips any training step whose `outputs/runs/<exp_name>/weights/best.pt`
  already exists (toggle `f` interactively or pass `--force` to override and retrain).
- Automatically prepares missing offline enhanced datasets before training when
  supported by `src/preprocess/prepare_enhanced_dataset.py` (clear error otherwise).
- Dual real-time logging: streams subprocess stdout/stderr live to console AND
  `outputs/logs/queue_<YYYYMMDD_HHMMSS>.log`.
- Graceful error handling: prompts to continue or abort interactively, or obeys
  `--continue-on-error` in unattended mode.
"""

from __future__ import annotations

import argparse
import os
import re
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
PREP_ENHANCED_SCRIPT = PROJECT_ROOT / "src" / "preprocess" / "prepare_enhanced_dataset.py"


@dataclass
class ExperimentInfo:
    index: int
    yaml_rel: str
    stem: str
    name: str
    track: str  # "Track A" | "Track B"
    imgsz: int
    data_yaml: str
    eval_batch: int
    best_pt: Path
    done: bool


@dataclass
class TaskStep:
    title: str
    kind: str  # "train" | "prep" | "eval" | "error" | "cross_domain" | "plot"
    cmd: list[str]
    skip_if_exists: Path | None = None
    requires_exists: Path | None = None
    will_overwrite: bool = False


def _alnum_chunks(text: str) -> list[tuple[int, int | str]]:
    chunks: list[tuple[int, int | str]] = []
    for part in re.split(r"(\d+)", text):
        if not part:
            continue
        if part.isdigit():
            chunks.append((0, int(part)))
        else:
            chunks.append((1, part))
    return chunks


def natural_sort_key(path: Path) -> tuple[int, int, str, list[tuple[int, int | str]]]:
    """Ensure exp01 < exp02 < ... < exp05 < exp05b < exp06 < exp07_... < exp08 < exp10."""
    stem_l = path.stem.lower()
    m = re.match(r"^exp(\d+)([a-z]*)(?:_(.*))?$", stem_l)
    if m:
        num = int(m.group(1))
        suffix = m.group(2)
        rest = m.group(3) or ""
        return (0, num, suffix, _alnum_chunks(rest))
    return (1, 0, "", _alnum_chunks(stem_l))


def discover_experiments() -> list[ExperimentInfo]:
    """Scan `configs/experiments/exp*.yaml` and build naturally ordered metadata."""
    yaml_files = sorted(CONFIGS_DIR.glob("exp*.yaml"), key=natural_sort_key)
    experiments: list[ExperimentInfo] = []
    for idx, path in enumerate(yaml_files, start=1):
        cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        exp_name = str(cfg.get("experiment", {}).get("name", path.stem))
        imgsz = int(cfg.get("train", {}).get("imgsz", 640))
        data_yaml = str(cfg.get("data", {}).get("yaml", "configs/dataset_track_a.yaml")).replace("\\", "/")
        low_probe = f"{data_yaml} {exp_name} {path.stem}".lower()
        track = "Track B" if "track_b" in low_probe else "Track A"
        eval_batch = 4 if imgsz >= 1024 else 8
        best_pt = RUNS_DIR / exp_name / "weights" / "best.pt"
        experiments.append(
            ExperimentInfo(
                index=idx,
                yaml_rel=path.relative_to(PROJECT_ROOT).as_posix(),
                stem=path.stem,
                name=exp_name,
                track=track,
                imgsz=imgsz,
                data_yaml=data_yaml,
                eval_batch=eval_batch,
                best_pt=best_pt,
                done=best_pt.is_file(),
            )
        )
    return experiments


def dataset_needs_prep(data_yaml_rel: str) -> bool:
    """Return True if the dataset YAML or its configured root directory is missing."""
    yaml_path = PROJECT_ROOT / data_yaml_rel
    if not yaml_path.is_file():
        return True
    try:
        data_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return True
    raw_path = data_cfg.get("path")
    if raw_path:
        p = Path(str(raw_path))
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.is_dir():
            return True
    return False


def prep_script_supports_track() -> bool:
    """Detect whether `prepare_enhanced_dataset.py` exposes `--track` CLI support."""
    if not PREP_ENHANCED_SCRIPT.is_file():
        return False
    try:
        src = PREP_ENHANCED_SCRIPT.read_text(encoding="utf-8")
    except Exception:
        return False
    return "--track" in src


def build_prep_step_if_needed(exp: ExperimentInfo) -> tuple[TaskStep | None, str | None]:
    """Return `(prep_step, error_msg)` for missing datasets referenced by `exp`."""
    if not dataset_needs_prep(exp.data_yaml):
        return None, None

    combined = f"{exp.data_yaml} {exp.name} {exp.stem}".lower()
    is_enhanced = any(tag in combined for tag in ("enhanced", "shadow_clean", "clahe"))
    if not is_enhanced:
        return None, f"实验 {exp.name} 引用的数据集配置/目录缺失：{exp.data_yaml}，请先构建对应数据集。"

    mode = "clahe" if "clahe" in combined else "shadow_clean"
    is_track_b = "track_b" in exp.data_yaml.lower() or exp.track == "Track B"
    if not is_track_b:
        step = TaskStep(
            title=f"自动生成 Track A 离线增强数据集 ({mode})",
            kind="prep",
            cmd=[sys.executable, "src/preprocess/prepare_enhanced_dataset.py", "--mode", mode],
            skip_if_exists=None,
        )
        return step, None

    if prep_script_supports_track():
        step = TaskStep(
            title=f"自动生成 Track B 离线增强数据集 ({mode})",
            kind="prep",
            cmd=[
                sys.executable,
                "src/preprocess/prepare_enhanced_dataset.py",
                "--track",
                "b",
                "--mode",
                mode,
            ],
            skip_if_exists=None,
        )
        return step, None

    return (
        None,
        f"实验 {exp.name} 引用的数据集 {exp.data_yaml} 尚未生成，"
        "但当前 src/preprocess/prepare_enhanced_dataset.py 仅支持 Track A（未实现 Track B --track 参数），"
        "请先扩展该预处理脚本或手动生成对应数据集。",
    )


def should_run_error_analysis(exp: ExperimentInfo) -> bool:
    """Run detailed error analysis on Track A core/ablation experiments."""
    if exp.track != "Track A":
        return False
    low = exp.stem.lower()
    if re.match(r"^exp0[13](?:_|$)", low):
        return False
    return True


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


def make_train_step(exp: ExperimentInfo, force: bool = False) -> TaskStep:
    cmd = [sys.executable, "src/models/train.py", "--config", exp.yaml_rel]
    if force:
        cmd.append("--exist-ok")
    return TaskStep(
        title=f"训练 {exp.name} ({exp.track} | imgsz={exp.imgsz})",
        kind="train",
        cmd=cmd,
        skip_if_exists=None if force else exp.best_pt,
        will_overwrite=bool(force and exp.done),
    )


def make_eval_step(exp: ExperimentInfo, force: bool = False) -> TaskStep:
    rel_weights = exp.best_pt.relative_to(PROJECT_ROOT).as_posix()
    out_json = EVAL_DIR / exp.name / "metrics_test.json"
    return TaskStep(
        title=f"测试集评估 {exp.name} (imgsz={exp.imgsz})",
        kind="eval",
        cmd=[
            sys.executable,
            "src/evaluation/evaluate.py",
            "--weights",
            rel_weights,
            "--data",
            exp.data_yaml,
            "--split",
            "test",
            "--imgsz",
            str(exp.imgsz),
            "--batch",
            str(exp.eval_batch),
        ],
        skip_if_exists=None if force else out_json,
        requires_exists=exp.best_pt,
    )


def make_error_step(exp: ExperimentInfo, force: bool = False) -> TaskStep:
    rel_weights = exp.best_pt.relative_to(PROJECT_ROOT).as_posix()
    out_json = EVAL_DIR / exp.name / "error_summary.json"
    return TaskStep(
        title=f"错漏检归因 {exp.name} (imgsz={exp.imgsz})",
        kind="error",
        cmd=[
            sys.executable,
            "src/evaluation/error_analysis.py",
            "--weights",
            rel_weights,
            "--data",
            exp.data_yaml,
            "--split",
            "test",
            "--imgsz",
            str(exp.imgsz),
            "--batch",
            str(exp.eval_batch),
        ],
        skip_if_exists=None if force else out_json,
        requires_exists=exp.best_pt,
    )


def make_cross_domain_step(exp: ExperimentInfo, force: bool = False) -> TaskStep:
    rel_weights = exp.best_pt.relative_to(PROJECT_ROOT).as_posix()
    out_json = EVAL_DIR / f"{exp.name}_cross_domain" / "cross_domain_report.json"

    in_domain_yaml = "configs/dataset_track_b_digitize.yaml"
    cross_domain_yaml = "configs/dataset_track_b_cghd.yaml"
    data_low = exp.data_yaml.lower()
    if any(tag in data_low for tag in ("shadow_clean", "enhanced", "clahe")):
        data_p = Path(exp.data_yaml)
        in_domain_yaml = (data_p.parent / f"{data_p.stem}_digitize.yaml").as_posix()
        cross_domain_yaml = (data_p.parent / f"{data_p.stem}_cghd.yaml").as_posix()

    return TaskStep(
        title=f"跨数据集域偏移评测 {exp.name} (imgsz={exp.imgsz})",
        kind="cross_domain",
        cmd=[
            sys.executable,
            "src/evaluation/cross_domain_eval.py",
            "--weights",
            rel_weights,
            "--in-domain-data",
            in_domain_yaml,
            "--cross-domain-data",
            cross_domain_yaml,
            "--split",
            "test",
            "--imgsz",
            str(exp.imgsz),
            "--batch",
            str(exp.eval_batch),
        ],
        skip_if_exists=None if force else out_json,
        requires_exists=exp.best_pt,
    )


def make_plot_step() -> TaskStep:
    return TaskStep(
        title="刷新全部汇总表与 300 DPI 论文插图",
        kind="plot",
        cmd=[sys.executable, "src/evaluation/plot_figures.py"],
    )


def build_experiments_queue(
    selected: list[ExperimentInfo],
    force: bool = False,
    no_eval: bool = False,
) -> tuple[str, list[TaskStep], list[str]]:
    """Build ordered task queue for selected experiments, including prep/eval/plot."""
    steps: list[TaskStep] = []
    errors: list[str] = []
    seen_prep_cmds: set[tuple[str, ...]] = set()

    labels = ", ".join(f"[{e.index}]{e.stem.split('_', 1)[0]}" for e in selected)
    desc = f"实验队列 ({len(selected)} 项): {labels}"
    if no_eval:
        desc += " | 仅训练 (--no-eval)"
    if force:
        desc += " | 强制重训 (--force)"

    for exp in selected:
        will_train = force or (not exp.done)
        if will_train:
            prep_step, prep_err = build_prep_step_if_needed(exp)
            if prep_err:
                errors.append(prep_err)
                continue
            if prep_step is not None:
                cmd_key = tuple(prep_step.cmd)
                if cmd_key not in seen_prep_cmds:
                    seen_prep_cmds.add(cmd_key)
                    steps.append(prep_step)

        steps.append(make_train_step(exp, force=force))

        if not no_eval:
            if exp.track == "Track B":
                steps.append(make_cross_domain_step(exp, force=will_train))
            else:
                steps.append(make_eval_step(exp, force=will_train))
                if should_run_error_analysis(exp):
                    steps.append(make_error_step(exp, force=will_train))

    if not no_eval and steps:
        steps.append(make_plot_step())

    return desc, steps, errors


def build_eval_only_queue(experiments: list[ExperimentInfo]) -> tuple[str, list[TaskStep]]:
    """Refresh evaluations for every completed experiment plus 300 DPI figures."""
    steps: list[TaskStep] = []
    done_exps = [e for e in experiments if e.done]
    for exp in done_exps:
        if exp.track == "Track B":
            steps.append(make_cross_domain_step(exp, force=True))
        else:
            steps.append(make_eval_step(exp, force=True))
            if should_run_error_analysis(exp):
                steps.append(make_error_step(exp, force=True))
    steps.append(make_plot_step())
    desc = f"仅刷新评测与 300 DPI 图表（共 {len(done_exps)} 个已完成实验）"
    return desc, steps


def parse_selection_tokens(raw_tokens: list[str], experiments: list[ExperimentInfo]) -> list[ExperimentInfo]:
    """Parse indices, ranges (8-9), comma lists (10,11), or experiment names/prefixes."""
    by_idx = {e.index: e for e in experiments}
    max_idx = len(experiments)
    if max_idx == 0:
        raise ValueError("未在 configs/experiments/ 下发现任何 exp*.yaml 配置文件。")

    expanded: list[str] = []
    for raw in raw_tokens:
        for part in re.split(r"[,，\s]+", raw.strip()):
            if part:
                expanded.append(part)

    if not expanded:
        raise ValueError("未提供任何有效的实验编号或名称。")

    selected: list[ExperimentInfo] = []
    seen_indices: set[int] = set()

    def _add(exp: ExperimentInfo) -> None:
        if exp.index not in seen_indices:
            seen_indices.add(exp.index)
            selected.append(exp)

    for tok in expanded:
        norm = tok.replace("－", "-").replace("～", "-").replace("—", "-").replace("–", "-").replace("~", "-")

        # Range like 8-9
        m_range = re.fullmatch(r"(\d+)-(\d+)", norm)
        if m_range:
            start_i, end_i = int(m_range.group(1)), int(m_range.group(2))
            if not (1 <= start_i <= max_idx and 1 <= end_i <= max_idx):
                raise ValueError(f"区间越界：{tok}（可用范围 1-{max_idx}）")
            step_dir = 1 if start_i <= end_i else -1
            for i in range(start_i, end_i + step_dir, step_dir):
                _add(by_idx[i])
            continue

        # Single index like 6 or 10
        if re.fullmatch(r"\d+", norm):
            idx = int(norm)
            if idx not in by_idx:
                raise ValueError(f"序号越界：{tok}（可用范围 1-{max_idx}）")
            _add(by_idx[idx])
            continue

        # Name / stem / relative path / prefix matching
        tok_l = tok.replace("\\", "/").lower()
        exact = [e for e in experiments if tok_l in {e.name.lower(), e.stem.lower(), e.yaml_rel.lower()}]
        if len(exact) == 1:
            _add(exact[0])
            continue
        if len(exact) > 1:
            cands = ", ".join(f"[{e.index}] {e.name}" for e in exact)
            raise ValueError(f"实验标识存在歧义：{tok} -> {cands}")

        boundary = [
            e for e in experiments if e.stem.lower().startswith(tok_l + "_") or e.name.lower().startswith(tok_l + "_")
        ]
        if len(boundary) == 1:
            _add(boundary[0])
            continue
        if len(boundary) > 1:
            cands = ", ".join(f"[{e.index}] {e.name}" for e in boundary)
            raise ValueError(f"实验前缀存在歧义：{tok} -> {cands}")

        prefix = [e for e in experiments if e.stem.lower().startswith(tok_l) or e.name.lower().startswith(tok_l)]
        if len(prefix) == 1:
            _add(prefix[0])
            continue
        if len(prefix) > 1:
            cands = ", ".join(f"[{e.index}] {e.name}" for e in prefix)
            raise ValueError(f"实验前缀存在歧义：{tok} -> {cands}")

        raise ValueError(f"未找到匹配的实验：{tok}")

    return selected


def print_experiment_list(experiments: list[ExperimentInfo], force: bool = False) -> None:
    print("\n" + "=" * 84)
    print("  手绘电路图元器件检测系统 — YOLO11 顺序实验调度器")
    print("=" * 84)
    if not experiments:
        print("  [WARN] configs/experiments/ 下未发现任何 exp*.yaml 文件。")
        print("=" * 84)
        return

    name_width = max(len(e.name) for e in experiments)
    idx_width = max(2, len(str(len(experiments))))
    done_cnt = sum(1 for e in experiments if e.done)
    pend_cnt = len(experiments) - done_cnt
    force_label = "开启 (将覆盖已有 best.pt)" if force else "关闭 (自动跳过已完成)"
    print(f"  共发现 {len(experiments)} 个实验（已完成 {done_cnt}，待训练 {pend_cnt}）| 强制重训: {force_label}")
    print("-" * 84)
    for exp in experiments:
        badge = "[已完成]" if exp.done else "[待训练]"
        note = ""
        if not exp.done and dataset_needs_prep(exp.data_yaml):
            note = " *缺增强数据"
        print(
            f"  [{exp.index:>{idx_width}d}] {exp.name:<{name_width}s} "
            f"({exp.track} | {exp.imgsz:>4d}) {badge}{note}"
        )
    print("-" * 84)


def print_queue_preview(desc: str, steps: list[TaskStep], dry_run: bool) -> None:
    mode_text = "DRY-RUN 预览（不启动真实训练/不写日志）" if dry_run else "待确认队列清单"
    print("\n" + "=" * 84)
    print(f"  {desc}")
    print(f"  模式: {mode_text} | 步骤数: {len(steps)}")
    print("=" * 84)

    run_cnt = prep_cnt = eval_cnt = skip_cnt = 0
    for idx, st in enumerate(steps, start=1):
        will_skip = st.skip_if_exists is not None and st.skip_if_exists.is_file()
        if st.kind == "prep":
            tag = "[PREP 自动生成]"
            prep_cnt += 1
        elif will_skip:
            tag = "[SKIP 已存在]"
            skip_cnt += 1
        elif st.kind in {"eval", "error", "cross_domain"}:
            tag = "[EVAL]"
            eval_cnt += 1
        else:
            tag = "[RUN ]"
            run_cnt += 1

        suffix = " [将覆盖已有权重]" if st.will_overwrite else ""
        print(f"  {idx:02d}. {tag} {st.title}{suffix}")
        print(f"      CMD: {format_cmd_preview(st.cmd)}")
        if will_skip and st.skip_if_exists is not None:
            print(f"      WHY: 已存在 {st.skip_if_exists.relative_to(PROJECT_ROOT).as_posix()}")

    print("-" * 84)
    active = prep_cnt + run_cnt + eval_cnt
    print(
        f"  [清单汇总] 预计执行 {active} 步"
        f"（前置生成 {prep_cnt}、训练/出图 {run_cnt}、评测/诊断 {eval_cnt}），"
        f"自动跳过 {skip_cnt} 步。"
    )
    print("=" * 84)


def run_queue(
    desc: str,
    steps: list[TaskStep],
    dry_run: bool = False,
    continue_on_error: bool = False,
    interactive: bool = False,
) -> int:
    if dry_run:
        print_queue_preview(desc, steps, dry_run=True)
        return 0

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"queue_{ts}.log"

    print("\n" + "=" * 84)
    print(f"  开始执行: {desc}")
    print(f"  实时日志文件: {log_path.relative_to(PROJECT_ROOT).as_posix()}")
    print("=" * 84)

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

        _log("\n" + "=" * 84)
        _log("  队列执行汇总")
        _log("=" * 84)
        for idx, title, status, elapsed in summary_rows:
            _log(f"  {idx:02d}. [{status:<15s}] {elapsed:7.1f}s | {title}")
        _log(f"  完整日志: {log_path.relative_to(PROJECT_ROOT).as_posix()}")
        _log("=" * 84)

    return 1 if any_failed else 0


def confirm_overwrite_if_needed(steps: list[TaskStep], force: bool) -> bool:
    """Confirm before starting execution; require typing YES if overwriting best.pt."""
    overwrite_steps = [st for st in steps if st.will_overwrite]
    if force and overwrite_steps:
        print("\n  [警告] 强制重训已开启，以下已完成实验的权重将被覆盖：")
        for st in overwrite_steps:
            print(f"    - {st.title}")
        ans = input("  确认覆盖重训请输入大写 YES（其他任意输入取消并返回菜单）: ").strip()
        if ans != "YES":
            print("  [取消] 已返回菜单，未启动任何训练。")
            return False
        return True

    ans = input("  按 Enter 确认开始执行，输入 n 取消返回菜单: ").strip().lower()
    if ans in {"n", "no", "q"}:
        print("  [取消] 已返回菜单。")
        return False
    return True


def interactive_loop(
    default_force: bool = False,
    no_eval: bool = False,
    dry_run: bool = False,
    continue_on_error: bool = False,
) -> int:
    force = default_force
    while True:
        experiments = discover_experiments()
        print_experiment_list(experiments, force=force)
        print("  操作指令：")
        print("    • 输入序号/多选/区间：如 6  |  10 11  |  10,11  |  8-9  |  exp08")
        print("    • all : 自动选出全部 [待训练] 实验顺序排队（强制模式则选全部）")
        print("    • e   : 仅刷新所有已有权重的测试集评测与 300 DPI 图表")
        print(f"    • f   : 切换强制重训开关（当前: {'开启' if force else '关闭'}）")
        print("    • q   : 退出菜单")
        print("-" * 84)

        try:
            raw = input("  请输入指令: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  已退出。")
            return 0

        if not raw:
            continue
        low = raw.lower()
        if low in {"q", "quit", "exit", "0"}:
            return 0
        if low == "f":
            force = not force
            print(f"  [切换] 强制重训开关已{'开启' if force else '关闭'}。")
            continue

        if low == "e":
            desc, steps = build_eval_only_queue(experiments)
            print_queue_preview(desc, steps, dry_run=dry_run)
            if dry_run:
                continue
            if not confirm_overwrite_if_needed(steps, force=False):
                continue
            return run_queue(desc, steps, dry_run=False, continue_on_error=continue_on_error, interactive=True)

        if low == "all":
            selected = experiments if force else [e for e in experiments if not e.done]
            if not selected:
                print("  [提示] 当前所有实验均为 [已完成]；如需重跑，请先输入 f 开启强制重训开关。")
                continue
        else:
            try:
                selected = parse_selection_tokens([raw], experiments)
            except ValueError as exc:
                print(f"  [ERROR] {exc}")
                continue

        desc, steps, errors = build_experiments_queue(selected, force=force, no_eval=no_eval)
        if errors:
            print("\n  [ERROR] 检测到缺失且无法自动生成的数据集，已中止入队：")
            for err in errors:
                print(f"    - {err}")
            continue

        print_queue_preview(desc, steps, dry_run=dry_run)
        if dry_run:
            continue
        if not confirm_overwrite_if_needed(steps, force=force):
            continue
        return run_queue(desc, steps, dry_run=False, continue_on_error=continue_on_error, interactive=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-discovering YOLO11 experiment queue scheduler (Windows friendly)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--exp",
        nargs="+",
        default=None,
        help="Select experiments by index, range (8-9), comma list (10,11), or name/prefix (exp08).",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="Queue all pending experiments (or all experiments when combined with --force).",
    )
    mode.add_argument(
        "--eval-only",
        action="store_true",
        help="Only refresh evaluations and 300 DPI figures for completed experiments.",
    )
    parser.add_argument("--force", action="store_true", help="Force retraining even if best.pt already exists.")
    parser.add_argument("--no-eval", action="store_true", help="Skip evaluation, error analysis, and plotting steps.")
    parser.add_argument("--dry-run", action="store_true", help="Preview queue & skip status without executing.")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep running remaining tasks after failure.")
    return parser.parse_args()


def main() -> int:
    os.chdir(PROJECT_ROOT)
    args = parse_args()

    # Interactive mode when no explicit CLI selection is provided (except standalone --dry-run)
    if args.exp is None and not args.all and not args.eval_only and not args.dry_run:
        return interactive_loop(
            default_force=bool(args.force),
            no_eval=bool(args.no_eval),
            dry_run=False,
            continue_on_error=bool(args.continue_on_error),
        )

    experiments = discover_experiments()
    print_experiment_list(experiments, force=bool(args.force))

    if args.eval_only:
        desc, steps = build_eval_only_queue(experiments)
        return run_queue(desc, steps, dry_run=bool(args.dry_run), continue_on_error=bool(args.continue_on_error))

    if args.all or (args.dry_run and args.exp is None):
        selected = experiments if args.force else [e for e in experiments if not e.done]
        if not selected:
            print("  [提示] 当前所有实验均已完成，无待训练任务（如需重跑请附加 --force）。")
            return 0
    else:
        assert args.exp is not None
        try:
            selected = parse_selection_tokens(args.exp, experiments)
        except ValueError as exc:
            print(f"  [ERROR] {exc}", file=sys.stderr)
            return 2

    desc, steps, errors = build_experiments_queue(selected, force=bool(args.force), no_eval=bool(args.no_eval))
    if errors:
        print("\n  [ERROR] 检测到缺失且无法自动生成的数据集，已中止执行：", file=sys.stderr)
        for err in errors:
            print(f"    - {err}", file=sys.stderr)
        return 1

    return run_queue(desc, steps, dry_run=bool(args.dry_run), continue_on_error=bool(args.continue_on_error))


if __name__ == "__main__":
    raise SystemExit(main())
