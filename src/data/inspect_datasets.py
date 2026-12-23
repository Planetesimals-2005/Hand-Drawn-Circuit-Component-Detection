#!/usr/bin/env python3
"""Read-only dataset auditor for Digitize-HCD and CGHD1152.

Scans `data/raw/digitize_hcd` and `data/raw/cghd1152` without modifying,
moving, or deleting any file. Generates `data/interim/dataset_audit_report.md`
with directory structure, image resolution distribution, annotation format
detection, raw class frequencies, Group Split naming pattern analysis, and
draft Track A / Track B class mapping suggestions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# Project root resolved dynamically from this file's location (no hardcoded absolute paths).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_FILES = {".gitkeep", ".ds_store", "thumbs.db", "desktop.ini"}

# Canonical synonym hints for draft Track B alignment (case/punctuation insensitive).
CANONICAL_SYNONYMS: dict[str, list[str]] = {
    "resistor": ["resistor", "res", "r", "variable_resistor", "potentiometer", "rheostat"],
    "capacitor": ["capacitor", "cap", "c", "capacitor_polarized", "electrolytic_capacitor"],
    "inductor": ["inductor", "ind", "l", "coil", "choke"],
    "diode": ["diode", "zener", "led", "schottky", "photodiode", "diode_zener"],
    "voltage_source": [
        "voltage_source",
        "vsource",
        "dc_source",
        "ac_source",
        "battery",
        "cell",
        "source_dc",
        "source_ac",
        "independent_voltage_source",
    ],
    "current_source": ["current_source", "isource", "independent_current_source"],
    "ground": ["ground", "gnd", "earth"],
    "transistor_bjt": ["bjt", "npn", "pnp", "transistor", "transistor_npn", "transistor_pnp"],
    "transistor_mosfet": ["mosfet", "nmos", "pmos", "fet", "jfet"],
    "opamp": ["opamp", "op_amp", "operational_amplifier", "amplifier"],
    "switch": ["switch", "sw", "spst", "spdt", "button", "pushbutton"],
    "fuse": ["fuse"],
    "transformer": ["transformer", "xfmr"],
    "junction": ["junction", "node", "crossover", "dot"],
    "ammeter": ["ammeter"],
    "voltmeter": ["voltmeter"],
    "text": ["text", "label", "annotation", "value"],
}

GROUP_KEY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("drafter_id", re.compile(r"(?i)(?:drafter|writer|author|person|user|student)[_-]?([a-z0-9]+)")),
    ("circuit_id", re.compile(r"(?i)(?:circuit|ckt|circ|schematic|diagram|sheet)[_-]?([a-z0-9]+)")),
    ("sample_prefix_c", re.compile(r"(?i)\b(c\d+)[_-](d\d+|\d+)")),
    ("photo_or_angle", re.compile(r"(?i)(?:angle|view|photo|img|frame|rot|flip|scan)[_-]?(\d+)")),
    ("leading_numeric_group", re.compile(r"^(\d+)[_-]")),
]


def load_paths_config(config_path: Path) -> dict[str, Any]:
    """Load `configs/paths.yaml` using PyYAML if available, otherwise defaults."""
    defaults: dict[str, Any] = {
        "data": {
            "digitize_hcd_dir": "data/raw/digitize_hcd",
            "cghd1152_dir": "data/raw/cghd1152",
            "audit_report": "data/interim/dataset_audit_report.md",
        }
    }
    if not config_path.exists():
        return defaults
    try:
        import yaml  # type: ignore

        with config_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if isinstance(loaded, dict):
            return loaded
    except ImportError:
        # Minimal fallback parser for simple key: "value" entries if PyYAML is absent.
        pass
    except Exception as exc:
        print(f"[WARN] Failed to parse {config_path}: {exc}. Using defaults.", file=sys.stderr)
    return defaults


def safe_rel(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def get_image_size(path: Path) -> tuple[int, int] | None:
    """Read image dimensions without loading full pixel data when Pillow is available."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except Exception:
        return None


def build_tree_preview(root: Path, max_depth: int = 3, max_entries_per_dir: int = 12) -> list[str]:
    """Return a bounded, read-only ASCII tree preview of a directory."""
    if not root.exists():
        return [f"{root.name}/ (不存在)"]
    lines: list[str] = [f"{root.name}/"]

    def _walk(cur: Path, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            items = sorted(
                [p for p in cur.iterdir() if p.name.lower() not in SKIP_FILES],
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except PermissionError:
            lines.append(f"{prefix}└── [无读取权限]")
            return
        if not items:
            return
        shown = items[:max_entries_per_dir]
        remaining = len(items) - len(shown)
        for idx, item in enumerate(shown):
            is_last = idx == len(shown) - 1 and remaining == 0
            connector = "└── " if is_last else "├── "
            if item.is_dir():
                try:
                    child_count = sum(1 for c in item.iterdir() if c.name.lower() not in SKIP_FILES)
                except PermissionError:
                    child_count = -1
                suffix = f" ({child_count} 项)" if child_count >= 0 else ""
                lines.append(f"{prefix}{connector}{item.name}/{suffix}")
                next_prefix = prefix + ("    " if is_last else "│   ")
                _walk(item, next_prefix, depth + 1)
            else:
                lines.append(f"{prefix}{connector}{item.name}")
        if remaining > 0:
            lines.append(f"{prefix}└── ... 其余 {remaining} 项已省略")

    _walk(root, "", 1)
    return lines


def is_yolo_txt(path: Path) -> tuple[bool, list[str]]:
    """Heuristic check whether a .txt file follows YOLO annotation syntax."""
    lines: list[str] = []
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return False, []
    non_empty = [ln.strip() for ln in raw_lines if ln.strip()]
    if not non_empty:
        return False, []
    for ln in non_empty[:20]:
        parts = ln.split()
        if len(parts) < 5:
            return False, []
        try:
            cls_id = int(float(parts[0]))
            if cls_id < 0 or float(parts[0]) != cls_id:
                return False, []
            coords = [float(x) for x in parts[1:5]]
            if not all(-0.1 <= c <= 1.1 for c in coords):
                return False, []
        except ValueError:
            return False, []
    return True, non_empty


def load_yolo_class_names(dataset_root: Path) -> dict[int, str]:
    """Attempt to locate class name definitions (`classes.txt`, `obj.names`, `data.yaml`)."""
    names: dict[int, str] = {}
    for candidate in sorted(dataset_root.rglob("*")):
        if not candidate.is_file():
            continue
        lname = candidate.name.lower()
        if lname in {"classes.txt", "obj.names", "labels.txt"}:
            try:
                lines = [ln.strip() for ln in candidate.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                if lines:
                    return {idx: name for idx, name in enumerate(lines)}
            except Exception:
                continue
        elif lname in {"data.yaml", "dataset.yaml"}:
            try:
                import yaml  # type: ignore

                data = yaml.safe_load(candidate.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict) and "names" in data:
                    raw_names = data["names"]
                    if isinstance(raw_names, list):
                        return {i: str(n) for i, n in enumerate(raw_names)}
                    if isinstance(raw_names, dict):
                        return {int(k): str(v) for k, v in raw_names.items()}
            except Exception:
                continue
    return names


def inspect_json_file(
    path: Path,
    format_counter: Counter[str],
    class_counter: Counter[str],
    schema_samples: list[str],
    ann_per_image: list[int],
) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        format_counter["json_unreadable"] += 1
        return

    if isinstance(data, dict) and {"images", "annotations", "categories"}.issubset(data.keys()):
        format_counter["COCO JSON"] += 1
        cats = data.get("categories", [])
        anns = data.get("annotations", [])
        imgs = data.get("images", [])
        cat_map: dict[Any, str] = {}
        for c in cats:
            if isinstance(c, dict) and "id" in c:
                cat_map[c["id"]] = str(c.get("name", c["id"]))
        img_ann_count: Counter[Any] = Counter()
        for a in anns:
            if isinstance(a, dict):
                cname = cat_map.get(a.get("category_id"), f"category_id:{a.get('category_id')}")
                class_counter[cname] += 1
                img_ann_count[a.get("image_id")] += 1
        for im in imgs:
            if isinstance(im, dict):
                ann_per_image.append(img_ann_count.get(im.get("id"), 0))
        if len(schema_samples) < 3:
            schema_samples.append(
                f"COCO JSON `{path.name}`: keys={list(data.keys())}, "
                f"images={len(imgs)}, annotations={len(anns)}, categories={len(cats)}"
            )
    elif isinstance(data, dict) and "shapes" in data and isinstance(data["shapes"], list):
        format_counter["LabelMe JSON"] += 1
        count = 0
        for s in data["shapes"]:
            if isinstance(s, dict) and s.get("label"):
                class_counter[str(s["label"])] += 1
                count += 1
        ann_per_image.append(count)
        if len(schema_samples) < 3:
            schema_samples.append(f"LabelMe JSON `{path.name}`: keys={list(data.keys())}, shapes={count}")
    elif isinstance(data, dict):
        format_counter["Other JSON"] += 1
        if len(schema_samples) < 3:
            schema_samples.append(f"Other JSON `{path.name}`: top_keys={list(data.keys())[:12]}")
    else:
        format_counter["JSON List/Other"] += 1
        if len(schema_samples) < 3:
            schema_samples.append(f"JSON `{path.name}`: type={type(data).__name__}, len={len(data) if hasattr(data, '__len__') else 'N/A'}")


def inspect_xml_file(
    path: Path,
    format_counter: Counter[str],
    class_counter: Counter[str],
    schema_samples: list[str],
    ann_per_image: list[int],
) -> None:
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except Exception:
        format_counter["xml_unreadable"] += 1
        return

    tag = root.tag.lower()
    if tag == "annotation":
        format_counter["Pascal VOC XML"] += 1
        objs = root.findall("object")
        for obj in objs:
            name_el = obj.find("name")
            if name_el is not None and name_el.text:
                class_counter[name_el.text.strip()] += 1
        ann_per_image.append(len(objs))
        if len(schema_samples) < 3:
            children = sorted({c.tag for c in list(root)})
            schema_samples.append(f"VOC XML `{path.name}`: root={root.tag}, children={children}, objects={len(objs)}")
    else:
        # Generic XML inspection (e.g. CGHD-style XML variants)
        objs = root.findall(".//object") + root.findall(".//symbol") + root.findall(".//component")
        format_counter[f"XML ({root.tag})"] += 1
        if objs and len(schema_samples) < 3:
            schema_samples.append(f"XML `{path.name}`: root={root.tag}, candidate_elements={len(objs)}")
        elif len(schema_samples) < 3:
            children = sorted({c.tag for c in list(root)})[:12]
            schema_samples.append(f"XML `{path.name}`: root={root.tag}, children={children}")


def inspect_dataset(name: str, dataset_dir: Path, max_resolution_samples: int = 2000) -> dict[str, Any]:
    """Perform a complete read-only audit on a single dataset directory."""
    result: dict[str, Any] = {
        "name": name,
        "path": safe_rel(dataset_dir, PROJECT_ROOT),
        "exists": dataset_dir.exists(),
        "empty": True,
        "total_files": 0,
        "image_count": 0,
        "ext_counter": Counter(),
        "resolution_counter": Counter(),
        "resolution_checked": 0,
        "resolution_skipped": False,
        "width_range": None,
        "height_range": None,
        "annotation_formats": Counter(),
        "class_counter": Counter(),
        "schema_samples": [],
        "ann_per_image": [],
        "sample_images": [],
        "group_pattern_hits": defaultdict(set),
        "parent_dirs": Counter(),
        "token_counter": Counter(),
        "tree_preview": build_tree_preview(dataset_dir),
        "other_files_counter": Counter(),
        "has_pillow": False,
    }

    if not dataset_dir.exists():
        return result

    all_files = [p for p in dataset_dir.rglob("*") if p.is_file() and p.name.lower() not in SKIP_FILES]
    result["total_files"] = len(all_files)
    if not all_files:
        return result
    result["empty"] = False

    # Check Pillow availability once.
    try:
        import PIL  # type: ignore  # noqa: F401

        result["has_pillow"] = True
    except ImportError:
        result["has_pillow"] = False

    images: list[Path] = []
    json_files: list[Path] = []
    xml_files: list[Path] = []
    txt_files: list[Path] = []
    csv_files: list[Path] = []

    for f in all_files:
        ext = f.suffix.lower()
        result["ext_counter"][ext or "<no_ext>"] += 1
        if ext in IMAGE_EXTS:
            images.append(f)
        elif ext == ".json":
            json_files.append(f)
        elif ext == ".xml":
            xml_files.append(f)
        elif ext == ".txt":
            txt_files.append(f)
        elif ext == ".csv":
            csv_files.append(f)
        else:
            result["other_files_counter"][ext or "<no_ext>"] += 1

    images.sort(key=lambda p: p.as_posix().lower())
    result["image_count"] = len(images)

    # Sample filenames and analyze naming conventions for Group Split.
    for img in images[:20]:
        result["sample_images"].append(safe_rel(img, dataset_dir))

    widths: list[int] = []
    heights: list[int] = []
    for idx, img in enumerate(images):
        rel_str = safe_rel(img, dataset_dir)
        result["parent_dirs"][safe_rel(img.parent, dataset_dir)] += 1
        stem = img.stem
        for tok in re.split(r"[_.\-\s]+", stem):
            if tok and not tok.isdigit() and len(tok) <= 24:
                result["token_counter"][tok.lower()] += 1
        for pat_name, pat in GROUP_KEY_PATTERNS:
            m = pat.search(rel_str)
            if m:
                val = "_".join(g for g in m.groups() if g)
                if val:
                    result["group_pattern_hits"][pat_name].add(val)

        if result["has_pillow"] and idx < max_resolution_samples:
            size = get_image_size(img)
            if size is not None:
                w, h = size
                result["resolution_counter"][f"{w}x{h}"] += 1
                widths.append(w)
                heights.append(h)
                result["resolution_checked"] += 1

    if len(images) > max_resolution_samples:
        result["resolution_skipped"] = True
    if widths and heights:
        result["width_range"] = (min(widths), max(widths))
        result["height_range"] = (min(heights), max(heights))

    # Inspect JSON annotations.
    for jf in json_files:
        inspect_json_file(
            jf,
            result["annotation_formats"],
            result["class_counter"],
            result["schema_samples"],
            result["ann_per_image"],
        )

    # Inspect XML annotations.
    for xf in xml_files:
        inspect_xml_file(
            xf,
            result["annotation_formats"],
            result["class_counter"],
            result["schema_samples"],
            result["ann_per_image"],
        )

    # Inspect TXT annotations (YOLO heuristic).
    yolo_names = load_yolo_class_names(dataset_dir)
    yolo_count = 0
    for tf in txt_files:
        if tf.name.lower() in {"classes.txt", "obj.names", "labels.txt", "readme.txt", "license.txt"}:
            continue
        is_yolo, lines = is_yolo_txt(tf)
        if is_yolo:
            yolo_count += 1
            result["ann_per_image"].append(len(lines))
            for ln in lines:
                cls_id = int(float(ln.split()[0]))
                cname = yolo_names.get(cls_id, f"class_{cls_id}")
                result["class_counter"][cname] += 1
    if yolo_count > 0:
        result["annotation_formats"]["YOLO TXT"] = yolo_count
        if len(result["schema_samples"]) < 3:
            name_note = f"mapped_names={len(yolo_names)}" if yolo_names else "no classes.txt/data.yaml found"
            result["schema_samples"].append(f"YOLO TXT: {yolo_count} files ({name_note})")

    if csv_files:
        result["annotation_formats"]["CSV"] = len(csv_files)
        if len(result["schema_samples"]) < 3:
            try:
                header = csv_files[0].read_text(encoding="utf-8", errors="ignore").splitlines()[0]
                result["schema_samples"].append(f"CSV `{csv_files[0].name}` header: `{header[:160]}`")
            except Exception:
                pass

    return result


def normalize_class_name(raw: str) -> str:
    return re.sub(r"[\s\-]+", "_", raw.strip().lower())


def match_canonical(raw_name: str) -> str | None:
    norm = normalize_class_name(raw_name)
    for canonical, synonyms in CANONICAL_SYNONYMS.items():
        if norm == canonical or norm in synonyms:
            return canonical
    for canonical, synonyms in CANONICAL_SYNONYMS.items():
        for syn in synonyms:
            if len(syn) >= 3 and syn in norm:
                return canonical
    return None


def format_dataset_section(info: dict[str, Any]) -> list[str]:
    lines: list[str] = [f"## {info['name']} (`{info['path']}`)"]
    if not info["exists"]:
        lines.append("> ⚠️ 目录不存在，请在放置原始数据后重新运行 `src/data/inspect_datasets.py`。")
        return lines
    if info["empty"]:
        lines.append("> ℹ️ 当前目录为空（仅含占位或无数据文件），尚未检测到图像与标注。放入数据后请重新运行本脚本。")
        return lines

    lines.append(f"- **文件总数**：{info['total_files']}")
    lines.append(f"- **图像总数**：{info['image_count']}")

    ext_summary = ", ".join(f"`{k}`: {v}" for k, v in info["ext_counter"].most_common(10))
    lines.append(f"- **文件扩展名分布**：{ext_summary}")

    # Resolution distribution
    lines.append("### 图像分辨率分布")
    if not info["has_pillow"]:
        lines.append("- 未检测到 `Pillow`，跳过分辨率读取（安装 `requirements.txt` 后重新运行即可获取）。")
    elif info["resolution_checked"] == 0:
        lines.append("- 未能读取到有效图像分辨率。")
    else:
        w_min, w_max = info["width_range"]
        h_min, h_max = info["height_range"]
        note = f"（抽样前 {info['resolution_checked']} 张）" if info["resolution_skipped"] else ""
        lines.append(f"- 统计范围{note}：宽度 `{w_min}–{w_max} px`，高度 `{h_min}–{h_max} px`")
        lines.append("")
        lines.append("| 分辨率 (W×H) | 图像数量 |")
        lines.append("| :--- | ---: |")
        for res, cnt in info["resolution_counter"].most_common(10):
            lines.append(f"| `{res}` | {cnt} |")

    # Annotation format
    lines.append("")
    lines.append("### 标注格式与结构探测")
    if not info["annotation_formats"]:
        lines.append("- 未识别到 COCO JSON / LabelMe JSON / VOC XML / YOLO TXT / CSV 标注文件。")
    else:
        fmt_str = ", ".join(f"**{k}** ({v} 文件)" for k, v in info["annotation_formats"].most_common())
        lines.append(f"- **识别到的标注格式**：{fmt_str}")
        if info["ann_per_image"]:
            total_boxes = sum(info["ann_per_image"])
            avg_boxes = total_boxes / len(info["ann_per_image"])
            zero_imgs = sum(1 for c in info["ann_per_image"] if c == 0)
            lines.append(
                f"- **实例统计**：共 `{total_boxes}` 个标注实例，平均每图 `{avg_boxes:.2f}` 个，空标注图 `{zero_imgs}` 张"
            )
        for sample in info["schema_samples"]:
            lines.append(f"- 结构样例：{sample}")

    # Raw class table
    lines.append("")
    lines.append("### 原始类别名与实例频次")
    if not info["class_counter"]:
        lines.append("- 暂未提取到类别名称。")
    else:
        lines.append(f"- 共发现 **{len(info['class_counter'])}** 个原始类别：")
        lines.append("")
        lines.append("| # | 原始类别名 | 实例频次 |")
        lines.append("| ---: | :--- | ---: |")
        for idx, (cname, cnt) in enumerate(info["class_counter"].most_common(), start=1):
            lines.append(f"| {idx} | `{cname}` | {cnt} |")

    # Directory tree
    lines.append("")
    lines.append("### 目录树抽样（只读，最多 3 层）")
    lines.append("```text")
    lines.extend(info["tree_preview"])
    lines.append("```")

    # Filename samples & group split analysis
    lines.append("### 文件名抽样与防泄漏分组（Group Split）分析")
    if info["sample_images"]:
        lines.append("抽样图像相对路径（最多 20 张）：")
        lines.append("```text")
        lines.extend(info["sample_images"])
        lines.append("```")
    if info["parent_dirs"]:
        top_dirs = ", ".join(f"`{k}` ({v})" for k, v in info["parent_dirs"].most_common(8))
        lines.append(f"- **图像所在子目录分布**：{top_dirs}")
    if info["group_pattern_hits"]:
        lines.append("- **检测到的潜在分组键规律**：")
        for pat_name, vals in info["group_pattern_hits"].items():
            sample_vals = ", ".join(f"`{v}`" for v in sorted(vals)[:10])
            lines.append(f"  - `{pat_name}`：检测到 {len(vals)} 个唯一值（示例：{sample_vals}）")
    else:
        lines.append("- 未自动命中明显 `drafter`/`circuit` 文件名正则，请结合目录树与元数据人工确认分组键，并辅以 MD5/pHash 去重。")

    return lines


def format_mapping_draft(hcd_info: dict[str, Any], cghd_info: dict[str, Any]) -> list[str]:
    lines: list[str] = ["## Track A / Track B 类别映射建议草稿"]
    hcd_classes = list(hcd_info["class_counter"].keys())
    cghd_classes = list(cghd_info["class_counter"].keys())

    if not hcd_classes and not cghd_classes:
        lines.extend(
            [
                "> ℹ️ 当前两套原始数据集目录均为空，无法基于真实原始类别名生成最终映射草稿。",
                "> 将 `Digitize-HCD` 与 `CGHD1152` 放入 `data/raw/` 并重新运行 `python \"src/data/inspect_datasets.py\"` 后，本节将自动填充：",
                "> - **Track A**：`Digitize-HCD` 全部独立元器件类别及 ID 编号建议；",
                "> - **Track B**：两套数据集按标准规范化名称自动对齐的公共核心类别映射表（供用户审阅确认后写入 `configs/class_mapping.yaml`）。",
            ]
        )
        return lines

    lines.append("### Track A 建议（Digitize-HCD 完整独立元器件类别）")
    if hcd_classes:
        lines.append("```yaml")
        lines.append("track_a:")
        lines.append("  names:")
        for idx, (cname, cnt) in enumerate(hcd_info["class_counter"].most_common()):
            lines.append(f"    {idx}: \"{cname}\"  # count={cnt}")
        lines.append("```")
    else:
        lines.append("- `Digitize-HCD` 尚未提取到原始类别。")

    lines.append("")
    lines.append("### Track B 建议（Digitize-HCD 与 CGHD1152 公共核心类别对齐草稿）")
    hcd_by_canon: dict[str, list[str]] = defaultdict(list)
    cghd_by_canon: dict[str, list[str]] = defaultdict(list)
    for cname in hcd_classes:
        canon = match_canonical(cname)
        if canon:
            hcd_by_canon[canon].append(cname)
    for cname in cghd_classes:
        canon = match_canonical(cname)
        if canon:
            cghd_by_canon[canon].append(cname)

    common = sorted(set(hcd_by_canon.keys()) & set(cghd_by_canon.keys()))
    if common:
        lines.append("> 以下为基于同义词规则的自动对齐草稿，请人工核对后再定稿至 `configs/class_mapping.yaml`：")
        lines.append("")
        lines.append("| 统一类别名 | Digitize-HCD 原始类 | CGHD1152 原始类 |")
        lines.append("| :--- | :--- | :--- |")
        for canon in common:
            lines.append(
                f"| `{canon}` | {', '.join(f'`{x}`' for x in hcd_by_canon[canon])} | "
                f"{', '.join(f'`{x}`' for x in cghd_by_canon[canon])} |"
            )
    else:
        lines.append("- 当前未自动匹配到双库交集类别（可能其中一个数据集尚未放入或命名差异较大），请参考上方原始类别频次表手动配置 `configs/class_mapping.yaml`。")

    return lines


def generate_report(hcd_info: dict[str, Any], cghd_info: dict[str, Any], output_path: Path) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "# 数据集只读体检报告 (Dataset Audit Report)",
        "",
        f"- **生成时间**：{timestamp}",
        "- **执行脚本**：`src/data/inspect_datasets.py`（严格只读，未修改 `data/raw/`）",
        "",
        "## 总览",
        "",
        "| 数据集 | 相对路径 | 状态 | 文件数 | 图像数 | 识别标注格式 | 原始类别数 |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | ---: |",
    ]
    for info in (hcd_info, cghd_info):
        if not info["exists"]:
            status = "目录缺失"
        elif info["empty"]:
            status = "为空（待放入数据）"
        else:
            status = "已扫描"
        fmts = ", ".join(info["annotation_formats"].keys()) if info["annotation_formats"] else "-"
        lines.append(
            f"| {info['name']} | `{info['path']}` | {status} | {info['total_files']} | "
            f"{info['image_count']} | {fmts} | {len(info['class_counter'])} |"
        )

    lines.append("")
    lines.extend(format_dataset_section(hcd_info))
    lines.append("")
    lines.extend(format_dataset_section(cghd_info))
    lines.append("")
    lines.extend(format_mapping_draft(hcd_info, cghd_info))
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only dataset inspector for Digitize-HCD and CGHD1152.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/paths.yaml",
        help="Path to paths.yaml (relative to project root).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional override output report path (relative to project root).",
    )
    parser.add_argument(
        "--max-res-samples",
        type=int,
        default=2000,
        help="Max images to sample for resolution distribution per dataset.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = load_paths_config(cfg_path)

    data_cfg = cfg.get("data", {})
    hcd_dir = PROJECT_ROOT / data_cfg.get("digitize_hcd_dir", "data/raw/digitize_hcd")
    cghd_dir = PROJECT_ROOT / data_cfg.get("cghd1152_dir", "data/raw/cghd1152")
    out_rel = args.output or data_cfg.get("audit_report", "data/interim/dataset_audit_report.md")
    out_path = Path(out_rel) if Path(out_rel).is_absolute() else PROJECT_ROOT / out_rel

    print(f"[INFO] Project root : {PROJECT_ROOT}")
    print(f"[INFO] Digitize-HCD : {safe_rel(hcd_dir, PROJECT_ROOT)} (exists={hcd_dir.exists()})")
    print(f"[INFO] CGHD1152     : {safe_rel(cghd_dir, PROJECT_ROOT)} (exists={cghd_dir.exists()})")

    hcd_info = inspect_dataset("Digitize-HCD", hcd_dir, max_resolution_samples=args.max_res_samples)
    cghd_info = inspect_dataset("CGHD1152", cghd_dir, max_resolution_samples=args.max_res_samples)

    generate_report(hcd_info, cghd_info, out_path)
    print(f"[DONE] Audit report written to: {safe_rel(out_path, PROJECT_ROOT)}")
    print(
        f"[SUMMARY] Digitize-HCD: {hcd_info['image_count']} images, {len(hcd_info['class_counter'])} classes | "
        f"CGHD1152: {cghd_info['image_count']} images, {len(cghd_info['class_counter'])} classes"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
