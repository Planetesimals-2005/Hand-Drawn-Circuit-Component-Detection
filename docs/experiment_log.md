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

---

### [2026-12-25] exp01_track_a_yolo11n_640
- **实验目的**：Track A 轻量级基准模型对比（YOLO11n @ 640）
- **变更变量**：模型规格=yolo11n.pt，imgsz=640，batch=16，标准默认数据增强
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp01_track_a_yolo11n_640.yaml"
  ```
- **结果路径**：`outputs/runs/exp01_track_a_yolo11n_640`（权重：`outputs/runs/exp01_track_a_yolo11n_640/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9766` | Recall=`0.9816` | mAP@0.5=`0.9807` | mAP@0.5:0.95=`0.7676` | Params=`2.61M` | GFLOPs=`6.59` | Infer=`2.12 ms/img` | Peak VRAM=`2232 MiB` | Time=`704.5 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-25] exp02_track_a_yolo11s_640
- **实验目的**：Track A 核心基准模型（YOLO11s @ 640），作为全部后续消融的参照基线
- **变更变量**：模型规格=yolo11s.pt（相较 Exp01 升级为 s 规格），imgsz=640，batch=16
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp02_track_a_yolo11s_640.yaml"
  ```
- **结果路径**：`outputs/runs/exp02_track_a_yolo11s_640`（权重：`outputs/runs/exp02_track_a_yolo11s_640/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9757` | Recall=`0.9782` | mAP@0.5=`0.9762` | mAP@0.5:0.95=`0.7702` | Params=`9.43M` | GFLOPs=`21.70` | Infer=`3.74 ms/img` | Peak VRAM=`3903 MiB` | Time=`1521.0 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-25] exp03_track_a_yolo11m_640
- **实验目的**：Track A 大规格模型精度-速度权衡对比（YOLO11m @ 640）
- **变更变量**：模型规格=yolo11m.pt（相较 Exp02 升级为 m 规格），imgsz=640，batch=8 适配 8GB 显存
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp03_track_a_yolo11m_640.yaml"
  ```
- **结果路径**：`outputs/runs/exp03_track_a_yolo11m_640`（权重：`outputs/runs/exp03_track_a_yolo11m_640/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9783` | Recall=`0.9844` | mAP@0.5=`0.9828` | mAP@0.5:0.95=`0.7857` | Params=`20.07M` | GFLOPs=`68.37` | Infer=`8.39 ms/img` | Peak VRAM=`4126 MiB` | Time=`4116.8 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-25] exp04_track_a_yolo11s_1024
- **实验目的**：高分辨率输入对小尺寸手绘元器件检测增益消融（YOLO11s @ 1024）
- **变更变量**：相较 Exp02 将 imgsz 从 640 提升至 1024，batch=4 适配 8GB 显存，其余保持一致
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp04_track_a_yolo11s_1024.yaml"
  ```
- **结果路径**：`outputs/runs/exp04_track_a_yolo11s_1024`（权重：`outputs/runs/exp04_track_a_yolo11s_1024/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9869` | Recall=`0.9884` | mAP@0.5=`0.9887` | mAP@0.5:0.95=`0.7898` | Params=`9.43M` | GFLOPs=`56.05` | Infer=`8.78 ms/img` | Peak VRAM=`2642 MiB` | Time=`3193.1 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-25] Phase 4 — Track A 测试集全维评估、错漏检归因、300 DPI 出图与 ONNX 导出测速
- **实验目的**：对已训练完成的 `Exp01~Exp04` 在 Track A `test` 集（192 图，2,641 GT 框，17 类）执行全维定量评估、分尺度（S/M/L）统计、四类错误归因诊断、论文级 300 DPI 对比出图及 `Exp04` ONNX 导出与推理一致性测速。
- **变更变量**：无模型重训；新增 `src/evaluation/{evaluate,error_analysis,cross_domain_eval,plot_figures}.py` 与 `src/models/export_onnx.py`。
- **复现命令**：
  ```powershell
  python "src/evaluation/evaluate.py" --weights "outputs/runs/exp01_track_a_yolo11n_640/weights/best.pt" --data "configs/dataset_track_a.yaml" --split test --imgsz 640
  python "src/evaluation/evaluate.py" --weights "outputs/runs/exp02_track_a_yolo11s_640/weights/best.pt" --data "configs/dataset_track_a.yaml" --split test --imgsz 640
  python "src/evaluation/evaluate.py" --weights "outputs/runs/exp03_track_a_yolo11m_640/weights/best.pt" --data "configs/dataset_track_a.yaml" --split test --imgsz 640
  python "src/evaluation/evaluate.py" --weights "outputs/runs/exp04_track_a_yolo11s_1024/weights/best.pt" --data "configs/dataset_track_a.yaml" --split test --imgsz 1024 --batch 4
  python "src/evaluation/error_analysis.py" --weights "outputs/runs/exp02_track_a_yolo11s_640/weights/best.pt" --imgsz 640
  python "src/evaluation/error_analysis.py" --weights "outputs/runs/exp04_track_a_yolo11s_1024/weights/best.pt" --imgsz 1024 --batch 4
  python "src/evaluation/plot_figures.py"
  python "src/models/export_onnx.py" --weights "outputs/runs/exp04_track_a_yolo11s_1024/weights/best.pt" --imgsz 1024
  ```
- **结果路径**：
  - 汇总表与 300 DPI 图表：`outputs/eval/figures/{summary_table.md,summary_table.csv,fig1_training_curves_map.png,fig2_training_curves_loss.png,fig3_pareto_map_vs_latency.png,fig4_per_class_ap_comparison.png}`
  - 单实验测试集报告与错误诊断：`outputs/eval/exp0{1,2,3,4}_*/metrics_test.{json,md}`、`outputs/eval/exp0{2,4}_*/{error_summary.json,error_summary.md,confusion_matrix_normalized_test.png,error_cases/}`
  - ONNX 导出与测速：`outputs/exports/exp04_track_a_yolo11s_1024.onnx`、`outputs/eval/exp04_track_a_yolo11s_1024/onnx_benchmark.json`
- **核心指标（Test 集实测，无编造）**：

| Experiment | ImgSz | Params (M) | GFLOPs | Infer (ms) | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | Small AP@0.5 (Macro) | Small AP@0.5 (Micro) | Medium AP@0.5 (Macro) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Exp01: YOLO11n @ 640` | 640 | 2.609 | 6.59 | 7.01 | 0.9731 | 0.9774 | 0.9753 | 0.9843 | 0.7812 | 0.9916 | 0.9904 | 0.9779 |
| `Exp02: YOLO11s @ 640` | 640 | 9.434 | 21.70 | 7.07 | 0.9745 | 0.9782 | 0.9764 | 0.9800 | 0.7801 | 0.9919 | 0.9917 | 0.9754 |
| `Exp03: YOLO11m @ 640` | 640 | 20.066 | 68.37 | 9.85 | 0.9791 | 0.9806 | 0.9798 | 0.9877 | 0.7971 | 0.9907 | 0.9875 | 0.9837 |
| `Exp04: YOLO11s @ 1024` | 1024 | 9.434 | 56.05 | 14.96 | 0.9880 | 0.9869 | 0.9874 | 0.9929 | **0.7978** | 0.9914 | 0.9898 | 0.9898 |

  - **错误归因（`conf=0.25, IoU_tp=0.50`）**：
    - `Exp02`: TP=`2613`, FN=`28` (1.06%), FP=`48`（定位偏差 `3`, 类别混淆 `31`, 背景误检 `14`）。
    - `Exp04`: TP=`2621`, FN=`20` (0.76%), FP=`47`（定位偏差 **`0`**, 类别混淆 **`35`** (74.5%), 背景误检 `12`）。
  - **ONNX 导出与测速（`Exp04 @ 1024`, 32 张测试图）**：
    - 模型体积：`.pt` `18.36 MB` → `.onnx` `36.41 MB`（opset 17；离线未装 `onnxslim`/`onnxsim`，已跳过 simplify 并在 JSON 中如实记录）。
    - 推理耗时：PyTorch (`RTX 4060 Laptop GPU`) **`32.73 ms/img` (`30.55 FPS`)**；ONNX Runtime (`CPUExecutionProvider`) 纯会话 `132.38 ms` (`7.55 FPS`) / 端到端 `148.27 ms` (`6.74 FPS`)。
    - 一致性校验：匹配率 **`99.57%`**（461/463），平均匹配 IoU **`0.9861`**（最小 `0.9189`），平均置信度差 `0.0035`（最大 `0.1310`）。
- **关键科学发现 / 下一步**：
  1. **高分辨率显著攻克精细箭头歧义**：`Exp04 (1024)` 相比 `Exp02 (640)` 在 `MOSFET-N` 上 mAP@0.5:0.95 提升 **`+0.0934`** (`0.6543 → 0.7477`)，在 `MOSFET-P` 上提升 **`+0.0944`** (`0.7044 → 0.7988`)，以不到一半参数量（9.43M vs 20.07M）超过 `YOLO11m @ 640`。
  2. **真实数据集标签噪声归因**：`Exp04` 中占总 FP 74.5% 的类别混淆里，`Inductor → Resistor` 高达 **15 次**；人工核查 `top_fp_02_digitize_circuit_808.jpg` 发现，多处标注为 `Inductor` 的符号旁手写阻值明确为 `1 kΩ`，模型实际正确预测为 `Resistor`，揭示了原始 Digitize-HCD 数据集存在部分人工标注噪声（`Exp04` 在该样本上并非真正误判）。
  3. **后续方向**：可直接基于 `Exp04` 开展 `Exp05`/`Exp06` 消融及 `Exp07` Track B 跨数据集域偏移实验（`cross_domain_eval.py` 已就绪），或进入 Phase 5 可视化检测系统集成。

---

### [2026-12-26] Phase 5 — 解耦双后端推理引擎、FastAPI 后端与现代学术风 Web 检测系统
- **实验目的**：完成算法推理与界面的彻底解耦，交付支持 `.pt` (GPU) / `.onnx` (CPU) 双后端切换、手绘预处理对比、交互式 Canvas 矢量检测框、BOM 联动高亮、批量检测与 PNG/CSV/JSON 一键导出的可视化检测系统，并通过全量端到端测试。
- **新增模块**：
  - `src/inference/engine.py`（`CircuitDetectionEngine`：自动发现权重、线程安全加载缓存、双后端统一推理、`raw`/`clahe`/`shadow_clean` 预处理集成、BOM 统计、服务端高清标注渲染与 UTF-8-SIG CSV 导出）
  - `app/server.py`（FastAPI REST API：`/api/health`、`/api/models`、`/api/samples`、`/api/detect`、`/api/detect_batch`、`/api/export` + 托管 `app/static/`）
  - `app/desktop_launcher.py`（优先使用 `pywebview` 原生桌面窗口，未安装时自动拉起系统默认浏览器）
  - `app/static/{index.html,style.css,app.js}`（零 Node 依赖学术风三栏式单页前端）
  - `tests/test_inference_api.py`（10 项 FastAPI 与双后端一致性端到端测试）
- **验证命令**：
  ```powershell
  pytest -v "tests/test_data_leakage.py" "tests/test_inference_api.py"
  ```
- **实测结果**：
  - **自动化测试**：`tests/test_data_leakage.py` (12 项) + `tests/test_inference_api.py` (10 项) = **22/22 全部通过（11.20s）**。
  - **实时服务探活（`uvicorn`）**：自动发现 5 个模型权重（4 个 `.pt GPU` + 1 个 `.onnx CPU`）及 4 张只读测试样图；`/api/detect` 在 `dig_white_1 (raw)` 检出 6 个元件，在跨数据集强阴影样图 `cghd_shadow_1 (shadow_clean)` 精确检出 `Capacitor×1, Inductor×1, Resistor×1, V-AC×1`（4/4 完整命中，预处理 143.54 ms，推理 80.99 ms）。
- **一键启动命令**：
  ```powershell
  # 方式 1：Web 服务（默认 http://127.0.0.1:8000）
  uvicorn app.server:app --host 127.0.0.1 --port 8000
  # 方式 2：桌面 / 自动开浏览器启动器
  python "app/desktop_launcher.py"
  ```

---

### [2026-12-26] Windows 一键实验队列调度器与双击启动脚本体系
- **目的**：补充可移植、无硬编码绝对路径的实验队列调度器及 3 个纯英文 `.bat` 双击入口，支撑后续一键挂机完成 `Exp05~Exp07`、自动刷新 300 DPI 图表及答辩现场一键演示。
- **新增文件**：
  - `scripts/run_experiments.py`（支持交互式菜单、`--preset 1~6`、`--config`、`--dry-run`、`--force`、`--continue-on-error`、断点自动跳过与控制台/文件双写实时日志）
  - `configs/experiments/exp05b_track_a_yolo11s_1024_shadow_clean.yaml`（供预设 `[2]` 运行去阴影预处理消融）
  - `start_app.bat`、`run_experiments.bat`、`run_tests.bat`（动态定位 Conda `hcd-yolo` 环境，兼容含空格路径，支持 `--no-pause`）
- **验证结果**：
  - 零硬编码路径与 CRLF UTF-8 检查通过。
  - `python "scripts/run_experiments.py" --dry-run`（预设 1/2/3/4/5）与 `run_experiments.bat --no-pause --preset 1 --dry-run` 均准确识别已完成实验（`Exp01~Exp04` 自动 `[SKIP]`）与待跑任务。
  - `cmd /c "run_tests.bat --no-pause"` 动态定位 `hcd-yolo` 成功，**22/22 `pytest` 全部通过（26.58s）**。

---

### [2026-12-27] exp05_track_a_yolo11s_1024_handdrawn_aug
- **实验目的**：面向手绘单色电路图的定制数据增强消融（支持切换 dataset_track_a_enhanced.yaml 做去阴影预处理消融）
- **变更变量**：在 Exp04 基础上：degrees=10.0、scale=0.35、大幅降低 hsv_h=0.005 / hsv_s=0.10、适度下调 mosaic=0.5 且 close_mosaic=15
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp05_track_a_yolo11s_1024_handdrawn_aug.yaml"
  ```
- **结果路径**：`outputs/runs/exp05_track_a_yolo11s_1024_handdrawn_aug`（权重：`outputs/runs/exp05_track_a_yolo11s_1024_handdrawn_aug/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9844` | Recall=`0.9899` | mAP@0.5=`0.9892` | mAP@0.5:0.95=`0.7889` | Params=`9.43M` | GFLOPs=`56.05` | Infer=`7.49 ms/img` | Peak VRAM=`2629 MiB` | Time=`3609.6 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-27] exp06_track_a_yolo11s_p2_1024
- **实验目的**：核心网络结构改进消融：YOLO11s 增加 P2（stride=4）浅层小目标检测头，缓解小电阻/GND/跨接点漏检
- **变更变量**：在 Exp05 基础上将网络替换为 src/models/custom_modules/yolo11s_p2.yaml 并加载 yolo11s.pt 兼容预训练权重，imgsz=1024，batch=4
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp06_track_a_yolo11s_p2_1024.yaml"
  ```
- **结果路径**：`outputs/runs/exp06_track_a_yolo11s_p2_1024`（权重：`outputs/runs/exp06_track_a_yolo11s_p2_1024/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9787` | Recall=`0.9827` | mAP@0.5=`0.9865` | mAP@0.5:0.95=`0.7743` | Params=`9.58M` | GFLOPs=`75.05` | Infer=`11.95 ms/img` | Peak VRAM=`4076 MiB` | Time=`5879.8 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-27] exp07_track_b_digitize_only
- **实验目的**：Track B 单库训练基线（仅 Digitize-HCD 9 类），用于跨数据集零样本域偏移评测（在 CGHD1152 测试集直接评测）
- **变更变量**：数据集=configs/dataset_track_b_digitize.yaml（9 类），模型=yolo11s.pt，imgsz=640，batch=16
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp07_track_b_digitize_only.yaml"
  ```
- **结果路径**：`outputs/runs/exp07_track_b_digitize_only`（权重：`outputs/runs/exp07_track_b_digitize_only/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9902` | Recall=`0.9940` | mAP@0.5=`0.9905` | mAP@0.5:0.95=`0.7653` | Params=`9.43M` | GFLOPs=`21.68` | Infer=`3.54 ms/img` | Peak VRAM=`3886 MiB` | Time=`1069.8 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。

---

### [2026-12-27] exp07_track_b_merged
- **实验目的**：Track B 双库联合泛化训练（Digitize-HCD + CGHD1152 统一 9 类），验证多源手绘风格联合训练的跨域泛化增益
- **变更变量**：数据集=configs/dataset_track_b_merged.yaml（双库合并 9 类），模型=yolo11s.pt，imgsz=640，batch=16
- **复现命令**：
  ```powershell
  python "src/models/train.py" --config "configs/experiments/exp07_track_b_merged.yaml"
  ```
- **结果路径**：`outputs/runs/exp07_track_b_merged`（权重：`outputs/runs/exp07_track_b_merged/weights/best.pt`）
- **核心指标（Val 实测）**：Precision=`0.9564` | Recall=`0.9372` | mAP@0.5=`0.9573` | mAP@0.5:0.95=`0.7265` | Params=`9.43M` | GFLOPs=`21.68` | Infer=`3.23 ms/img` | Peak VRAM=`3922 MiB` | Time=`2214.8 s`
- **待分析发现 / 下一步**：待在 Phase 4 结合 Test 集分尺度评估与错漏检归因进行深入分析。
