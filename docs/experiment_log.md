# 实验日志 (Experiment Log)

遵循 `AGENTS.md` 规范：每次新增实验或修改关键模块后，在此追加一条结构化记录。

---

## 记录模板

```markdown
### [YYYY-MM-DD] ExpXX / Milestone 名称
- **实验目的**：
- **变更变量**：
- **复现命令**：
- **结果路径**：
- **核心指标**：（严禁编造，必须来自真实评估产物）
- **待分析发现 / 下一步**：
```

---

### [2026-12-23] Phase 1 — 工程初始化与环境体检
- **实验目的**：完成项目目录骨架、`.gitignore`、相对路径配置、依赖清单及只读数据集探查脚本 `src/data/inspect_datasets.py`。
- **变更变量**：初始化工程基础结构（未修改原始数据）。
- **复现命令**：
  ```powershell
  python "src/data/inspect_datasets.py"
  ```
- **结果路径**：`data/interim/dataset_audit_report.md`
- **待分析发现 / 下一步**：待用户将 `Digitize-HCD` 与 `CGHD1152` 原始数据放入 `data/raw/` 并运行探查脚本后，确认 `configs/class_mapping.yaml` 进入 Phase 2。

---

### [2026-12-23] Phase 2 — 双轨数据集构建、防同源泄漏分组与自动化校验
- **实验目的**：依据体检报告定稿 `configs/class_mapping.yaml`，构建零数据泄漏的 Track A（Digitize-HCD 17 类）与 Track B（双库对齐 9 类）YOLO 数据集，并完成 16 张抽样可视化核查与 `pytest` 自动化测试。
- **变更变量**：
  - 精准锁定 Digitize-HCD 有效目录（1277 张全图 + `component_annotations.json`）与 CGHD1152（1152 对 `.jpg` + `.xml`），更新 `configs/paths.yaml`。
  - 定稿 `configs/class_mapping.yaml`（Track A 17 类 / Track B 9 类，严格排除 CGHD `junction`、`text`、`terminal` 及长尾类）。
  - 清洗策略：裁剪至 `[0, W]×[0, H]`，剔除宽高 `< 2 px` 退化框；显式核对 `cv2.imdecode` 实际解码尺寸与标注尺寸及 EXIF 方向。
  - 防泄漏分组（`seed=42`，70%/15%/15%）：CGHD1152 按 `cghd_C<num>` 电路前缀 + pHash 合并共 141 组（144 电路中检出 3 对跨电路近重复）；Digitize-HCD 按 MD5 + pHash（汉明距离 ≤ 4）聚类检出 30 对近重复图，形成 26 个多图簇（共 56 张图），整簇划分杜绝跨集泄漏。
- **复现命令**：
  ```powershell
  python "src/data/build_tracks.py"
  python "src/data/visualize_labels.py"
  pytest -v "tests/test_data_leakage.py"
  ```
- **结果路径**：
  - `data/processed/track_a_digitize/` & `configs/dataset_track_a.yaml`
  - `data/processed/track_b_unified/` & `configs/dataset_track_b_{merged,digitize,cghd}.yaml`
  - `data/interim/phase2_build_report.json`
  - `data/interim/sanity_check/`（16 张核查图及 `sanity_check_index.md`）
- **核心统计（真实产物）**：
  - **清洗**：Digitize-HCD 原始 18,600 框 -> 越界裁剪 0、退化剔除 1（`circuit_1229.jpg` 中 `V-AC` 框高度 0.45 px），保留 **18,599** 框；CGHD1152 原始 48,539 框 -> 裁剪 0、剔除 0，保留 **48,539** 框。
  - **EXIF 核查**：Digitize-HCD 尺寸不一致 0、EXIF 旋转 0；CGHD1152 检出 **51 张 EXIF 旋转图**（`orient=6`: 41 张，`orient=8`: 10 张），实际 `cv2.imdecode` 解码尺寸与 VOC XML `<size>` **100% 一致**（`size_mismatch=0`），已通过可视化抽查确认零旋转偏移。
  - **Track A（17 类）**：Train `894` 图 / `13,025` 框，Val `191` 图 / `2,933` 框，Test `192` 图 / `2,641` 框（总计 `1,277` 图 / `18,599` 框）。
  - **Track B（9 类）**：Train `1,702` 图（Digitize `894` + CGHD `808`）/ `19,797` 框，Val `359` 图（Digitize `191` + CGHD `168`）/ `4,112` 框，Test `368` 图（Digitize `192` + CGHD `176`）/ `3,781` 框（总计 `2,429` 图 / `27,690` 框，忽略未映射框 `39,448` 个；含背景空标签图 Train 28 张、Val 8 张、Test 0 张）。
  - **测试结果**：`pytest -v "tests/test_data_leakage.py"` **12/12 全部通过**，4 个 Ultralytics YAML 均通过 `check_det_dataset` 校验。
- **待分析发现 / 下一步**：Track B 中 CGHD1152 存在大量手写网格纸背景与小尺寸元器件（如 `1134×2016` 竖屏图中的电阻/电容/二极管），且存在 36 张无 9 类目标的背景图，为 Phase 3 引入手绘电路预处理增强（`circuit_enhance.py`）与小目标检测结构改进提供了直接数据依据。待用户人工确认 16 张核查图后进入 Phase 3。
