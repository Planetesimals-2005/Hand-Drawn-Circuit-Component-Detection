# Project Rules: 基于 YOLO 的手绘电路图元器件检测系统设计与实现

## Project Identity & Dual Goals
- **课题名称**：基于 YOLO 的手绘电路图元器件检测系统设计与实现
- **双重目标**：
  1. **本科毕业设计（人工智能-计算机视觉方向）**：完整交付手绘电路图数据整理与预处理、YOLO11 迁移学习训练与多规格对比、定量评估与错漏检分析、具备图像导入/自动检测/结果可视化/数量统计功能的系统。
  2. **研究生复试核心项目**：方法论严谨、零数据泄漏、全部实验完全可复现、改进模块具备真实错误归因与消融实验支撑、评估图表达到学术论文插图标准（300 DPI）。
- **数据集**：`Digitize-HCD` 与 `CGHD1152`（位于 `data/raw/`）。
- **技术栈**：Python 3.10+、PyTorch (CUDA)、Ultralytics YOLO11、OpenCV、NumPy/Pandas/PyYAML/Scikit-learn、Matplotlib/Seaborn、ONNX Runtime、FastAPI + 现代单页 Web 前端（可选 pywebview 桌面壳）、pytest。

## Non-Negotiable Engineering & Research Rules
1. **Raw Data Immutability**：`data/raw/` 严格只读，严禁任何脚本修改、移动或删除原始数据。
2. **Inspect Before Coding**：编写数据转换脚本前，必须先运行 `src/data/inspect_datasets.py` 扫描真实目录结构、标注格式与全部原始类别名称，严禁凭猜测硬编码字段名或类别数。
3. **Zero Data Leakage (Critical)**：
   - 严禁按单张图片简单随机划分 Train/Val/Test。
   - 对 `CGHD1152`，必须解析绘制者（`drafter`）或同源电路图 ID 进行 Group Split，保证同一幅手绘图的不同角度照片绝不跨集。
   - 对 `Digitize-HCD`，按元数据分组并结合文件哈希/感知哈希（pHash）检测近似重复图。
   - 必须在 `tests/test_data_leakage.py` 中通过 pytest 断言验证分组键交集为空、哈希交集为空，且所有 YOLO 标签框坐标严格满足 `(0, 1]` 边界且宽高大于 0。
4. **Dual-Track Data Architecture**：
   - **Track A**：Digitize-HCD 完整独立元器件类别，用于基线对比（YOLO11n/s/m）与所有模块消融实验。
   - **Track B**：通过 `configs/class_mapping.yaml` 对齐两套数据集的公共核心元器件类别，用于跨数据集零样本域偏移评测与双库联合泛化实验。
5. **Reproducibility & Hardware Safety**：
   - 严禁硬编码本地绝对路径，全部通过 `configs/*.yaml` 管理；所有随机过程固定 `seed=42`。
   - 面向本地单张 NVIDIA 独立显卡开发，训练前自动检测显存并支持配置 `batch`、`imgsz`、`workers`、`amp`，防止 OOM。
6. **No Fabricated Metrics**：严禁编造或硬编码任何精度、召回率、mAP 或耗时数据，所有表格与论文插图必须从真实评估产物中自动生成。
7. **Decoupled Architecture**：算法推理逻辑必须封装在 `src/inference/engine.py` 中，支持 `.pt` 与 `.onnx` 双后端无缝切换，严禁在前端或路由文件中直接耦合模型推理代码。

## Strict 5-Phase Execution Workflow
严禁一次性生成整个项目。必须严格按以下顺序逐阶段推进；每个阶段完成后必须运行对应验证命令并向用户汇报产出，获得确认后再进入下一阶段：
- **Phase 1（工程初始化与数据体检）**：搭建目录树与 `requirements.txt`，编写并运行 `src/data/inspect_datasets.py`，输出 `data/interim/dataset_audit_report.md` 与类别对齐建议草稿。
- **Phase 2（双轨数据集构建与防泄漏验证）**：按用户确认的 `configs/class_mapping.yaml` 完成转换、清洗、分组划分与 12 张抽样标签核查图；运行 `pytest tests/test_data_leakage.py` 全部通过。
- **Phase 3（训练框架、冒烟测试与消融配置）**：完成 `src/preprocess/circuit_enhance.py`、`src/models/train.py`、Exp01~Exp07 配置文件及 `src/models/custom_modules/` 改进结构；先跑 1-2 epoch 小样本冒烟测试验证全链路无报错，再交由用户启动正式长训练。
- **Phase 4（深度评估、错漏检归因与论文出图）**：完成 `src/evaluation/` 下的 `evaluate.py`（含 S/M/L 分尺度指标）、`error_analysis.py`（自动导出 Top-K FP/FN 对比图）、`cross_domain_eval.py`、`plot_figures.py`（300 DPI）及 `export_onnx.py` 测速基准。
- **Phase 5（可视化检测系统集成与端到端测试）**：完成 `src/inference/engine.py`、FastAPI 后端与现代单页 Web 前端（含模型切换、阈值调节、预处理开关对比、交互高亮画布、BOM 统计、批量检测及图片/CSV/JSON 导出），运行 `pytest tests/test_inference_api.py` 并进行浏览器端交互验证。

## Experiment Logging Discipline
每次新增实验或修改关键模块后，自动向 `docs/experiment_log.md` 追加一条结构化记录（日期、实验目的、变更变量、复现命令、结果路径与待分析发现）。