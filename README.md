# 基于 YOLO 的手绘电路图元器件检测系统设计与实现

面向本科毕业设计（人工智能 - 计算机视觉方向）与研究生复试展示的端到端目标检测工程项目。

## 项目目标与工程原则

- **数据集**：`Digitize-HCD` 与 `CGHD1152`（只读存放于 `data/raw/`）
- **双轨数据架构**：
  - **Track A**：`Digitize-HCD` 完整独立元器件类别，用于基线对比（YOLO11n/s/m）与模块消融实验
  - **Track B**：通过 `configs/class_mapping.yaml` 对齐两套数据集公共核心类别，用于跨数据集零样本域偏移评测与双库联合泛化实验
- **防数据泄漏**：按 `drafter` / 同源电路图 ID 进行 Group Split，并结合文件哈希与感知哈希（pHash）去重校验
- **完全可复现**：统一通过 `configs/*.yaml` 管理相对路径，固定随机种子 `seed=42`
- **解耦架构**：推理逻辑统一封装于 `src/inference/engine.py`，支持 `.pt` 与 `.onnx` 双后端切换

## 目录结构

```text
.
├── app/
│   └── static/                 # 单页 Web 前端静态资源
├── configs/
│   ├── paths.yaml              # 统一相对路径配置
│   └── experiments/            # 实验配置（Exp01~Exp07）
├── data/                       # 已在 .gitignore 中忽略
│   ├── raw/
│   │   ├── digitize_hcd/       # 原始 Digitize-HCD 数据（只读）
│   │   └── cghd1152/           # 原始 CGHD1152 数据（只读）
│   ├── interim/                # 中间产物与数据体检报告
│   └── processed/              # 转换与分组划分后的双轨数据集
├── docs/
│   └── experiment_log.md       # 结构化实验日志
├── outputs/                    # 图表、评估报告与导出文件（已忽略）
├── src/
│   ├── data/                   # 数据体检、转换与划分
│   ├── preprocess/             # 电路图增强与预处理
│   ├── models/                 # 训练与自定义模块
│   │   └── custom_modules/
│   ├── evaluation/             # 分尺度评估、错漏检归因、出图
│   ├── inference/              # 解耦推理引擎（.pt / .onnx）
│   └── utils/                  # 通用工具
├── tests/                      # 防泄漏测试与 API 端到端测试
├── AGENTS.md                   # 项目工程与科研规范
└── requirements.txt            # 核心依赖清单
```

## 五阶段执行进度

- [x] **Phase 1**：工程初始化、环境体检与只读数据探查脚本（`src/data/inspect_datasets.py`）
- [x] **Phase 2**：双轨数据集构建与防泄漏验证
- [x] **Phase 3**：训练框架、冒烟测试与消融配置
- [x] **Phase 4**：深度评估、错漏检归因与论文出图
- [x] **Phase 5**：可视化检测系统集成与端到端测试

## 快速开始

> 注：Windows 下项目路径可能包含空格，执行命令时请为路径参数加上双引号。

### 1. 创建并激活环境（推荐使用 Python 3.11）

```powershell
conda create -n hcd-yolo python=3.11 -y
conda activate hcd-yolo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r "requirements.txt"
```

### 2. 一键启动可视化检测系统

```powershell
# 方式 A：直接启动 FastAPI Web 服务（浏览器访问 http://127.0.0.1:8000）
conda activate hcd-yolo
uvicorn app.server:app --host 127.0.0.1 --port 8000

# 方式 B：一键启动器（检测到 pywebview 则打开原生桌面窗口，否则自动打开默认浏览器）
conda activate hcd-yolo
python "app/desktop_launcher.py"
```

### 3. 运行全量自动化测试

```powershell
pytest -v "tests/test_data_leakage.py" "tests/test_inference_api.py"
```
