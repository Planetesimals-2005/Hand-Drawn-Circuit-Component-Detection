# 基于 YOLO 的手绘电路图元器件检测系统设计与实现

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-111827)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%2F%20GPU-005CED?logo=onnx&logoColor=white)

面向纸质扫描与手机实拍手绘电路图的端到端元器件检测与物料清单（BOM）统计系统，覆盖防泄漏双轨数据治理、多维消融与标注噪声分析、跨采集域泛化评测及双后端中文可视化部署。

---

## 系统效果预览

| 白纸扫描电路图检测与 BOM 联动高亮 | 暗色实拍阴影图去阴影增强与双库联合检测 |
| :---: | :---: |
| ![桌面端白纸扫描样图检测界面](paper/fig/ui_demo_white.png) | ![桌面端暗色实拍阴影样图去阴影检测界面](paper/fig/ui_demo_cghd_compare.png) |
| *1024 分辨率 YOLO11s（GPU 后端），原图输入检出 8 类 18 个元器件* | *640 双库联合模型 + 形态学去阴影增强，检出 5 类 14 个元器件* |

### 跨数据集域偏移与联合泛化对比

![跨数据集域偏移与双库联合训练泛化对比](paper/fig/fig5_cross_domain.png)

---

## 核心研究亮点

1. **防同源泄漏双轨数据治理**：整合 Digitize-HCD（1,277 幅白纸扫描图、17 类、18,599 有效框）与 CGHD1152（1,152 幅手机实拍图、45 原始类、对齐 9 类公共元器件），完成 51 幅实拍图的 EXIF 方向核验与退化框清洗；依据电路编号前缀与感知哈希（pHash）聚类严格隔离相似样本，全部 12 项防泄漏自动化断言校验通过。
2. **高分辨率消融与标注噪声定位**：在 17 类单库基准测试集（192 图 / 2,641 框）完成六组受控对照，1024 分辨率 YOLO11s 取得 `mAP@0.5 = 99.29%`、`mAP@0.5:0.95 = 79.78%` 且定位偏差完全清零，参数量较 YOLO11m 减少 **53.0%**、计算量降低 **18.0%**；错漏检人工复核进一步定位了原库中将手写 `1 kΩ` 电阻误标为电感的噪声样本，并客观分析了旋转增强外接框扩张及 P2 浅层分支预训练权重迁移受限导致的精度回落。
3. **跨采集域泛化验证**：在 9 类跨库联合体系下定量刻画白纸扫描域迁往手机阴影实拍域的分布偏移——白纸单库模型在 CGHD1152 测试集上的 `mAP@0.5:0.95` 骤降至 `9.84%`；引入双库联合训练后跃升 **6.02 倍**至 `59.24%`（`mAP@0.5` 由 `31.75%` 升至 `80.85%`），同时白纸源域精度未见负迁移（`mAP@0.5:0.95` 反升 `0.65` 个百分点）。
4. **前后端解耦双后端中文检测系统**：算法推理引擎与 FastAPI 服务、零构建单页前端彻底解耦，支持 PyTorch GPU 与 ONNX Runtime CPU 实时切换、形态学去阴影增强对比、交互式画布缩放、BOM 类别联动高亮、批量清点及 PNG/CSV/JSON 导出；导出 ONNX 模型在 CPU 端的检测框匹配率达 **99.57%**（平均匹配 IoU **0.9861**），全量 23 项自动化测试（12 项防泄漏校验 + 11 项双后端推理与中文化接口测试）全部通过。

---

## 核心实验结果速览

### 1. 17 类单库基准测试集（192 图 / 2,641 框）基线对比与消融结果

| 实验配置 | 输入尺寸 | 参数量 (M) | 计算量 (GFLOPs) | 推理耗时 (ms) | FPS | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | 小目标 AP@0.5 (宏/微) | 中目标 AP@0.5 (宏) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| YOLO11n (640) | 640 | 2.609 | 6.59 | 7.01 | 142.7 | 0.9731 | 0.9774 | 0.9753 | 0.9843 | 0.7812 | 0.9916 / 0.9904 | 0.9779 |
| YOLO11s (640 基准) | 640 | 9.434 | 21.70 | 7.07 | 141.5 | 0.9745 | 0.9782 | 0.9764 | 0.9800 | 0.7801 | 0.9919 / 0.9917 | 0.9754 |
| YOLO11m (640) | 640 | 20.066 | 68.37 | 9.85 | 101.5 | 0.9791 | 0.9806 | 0.9798 | 0.9877 | 0.7971 | 0.9907 / 0.9875 | 0.9837 |
| **YOLO11s (1024 高分辨率)** | **1024** | **9.434** | **56.05** | **14.96** | **66.8** | **0.9880** | **0.9869** | **0.9874** | **0.9929** | **0.7978** | 0.9914 / 0.9898 | **0.9898** |
| YOLO11s (1024 + 旋转增强) | 1024 | 9.434 | 56.05 | 14.11 | 70.9 | 0.9842 | 0.9862 | 0.9852 | 0.9904 | 0.7898 | 0.9910 / 0.9876 | 0.9863 |
| YOLO11s-P2 (1024) | 1024 | 9.579 | 75.05 | 20.11 | 49.7 | 0.9735 | 0.9819 | 0.9777 | 0.9847 | 0.7739 | 0.9884 / 0.9888 | 0.9806 |

### 2. 9 类跨数据集域偏移与双库联合泛化评测结果（YOLO11s，640 测试集）

| 评估维度 / 类别（CGHD 真实框数） | 白纸单库 AP@0.5 | 白纸单库 AP@0.5:0.95 | 双库联合 AP@0.5 | 双库联合 AP@0.5:0.95 | ΔAP@0.5 | ΔAP@0.5:0.95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Digitize-HCD 源域整体 (2,377)** | 0.9907 | 0.7776 | **0.9921** | **0.7841** | +0.0014 | +0.0065 |
| **CGHD1152 实拍域整体 (1,404)** | 0.3175 | 0.0984 | **0.8085** | **0.5924** | **+0.4910** | **+0.4940** |
| 电容 (344) | 0.3372 | 0.0721 | 0.9580 | 0.6380 | +0.6208 | +0.5659 |
| 电阻 (424) | 0.2149 | 0.0501 | 0.9428 | 0.6648 | +0.7279 | +0.6147 |
| 电感 (104) | 0.3380 | 0.0978 | 0.9366 | 0.7599 | +0.5986 | +0.6621 |
| 电压源 (64) | 0.5889 | 0.3095 | 0.7880 | 0.6967 | +0.1991 | +0.3872 |
| 二极管 (216) | 0.2377 | 0.0548 | 0.7575 | 0.5822 | +0.5198 | +0.5274 |
| 晶体管 (64) | 0.1758 | 0.0571 | 0.7338 | 0.5514 | +0.5580 | +0.4943 |
| 接地 (44) | 0.5912 | 0.1268 | 0.7282 | 0.5431 | +0.1370 | +0.4163 |
| 导线跨接 (144) | 0.0561 | 0.0189 | 0.6233 | 0.3028 | +0.5672 | +0.2839 |
| 运算放大器 (0)\* | N/A (GT=0) | N/A (GT=0) | N/A (GT=0) | N/A (GT=0) | N/A | N/A |

> \* CGHD1152 测试集按电路编号前缀实施严格防泄漏分组划分，所分得的 176 张测试图中恰好不含运算放大器实例，按统计规范标注为 `N/A (GT=0)`，不计入逐类 Δ 对比。

> **ONNX 部署测速基准（1024 分辨率 YOLO11s，32 张测试图随机抽样）**：PyTorch（RTX 4060 GPU）模型体积 `18.36 MB`、端到端耗时 `32.73 ms`（`30.6 FPS`）；ONNX Runtime（CPU ExecutionProvider）模型体积 `36.41 MB`、端到端耗时 `148.27 ms`（`6.7 FPS`），预测框匹配率 **99.57%**（平均匹配 IoU **0.9861**）。

---

## 项目目录结构

```text
.
├── app/                        # FastAPI 服务接口、桌面启动器与零构建中文前端
├── configs/                    # 数据集路径、双轨类别映射与实验参数配置
├── docs/                       # 实验记录文档
├── paper/                      # 毕业论文 LaTeX 源码、高清插图与编译 PDF
├── scripts/                    # 批量训练与评估调度脚本
├── src/
│   ├── data/                   # 只读数据体检、格式转换与防泄漏分组划分
│   ├── preprocess/             # 光照去阴影与局部对比度增强模块
│   ├── models/                 # 训练入口、ONNX 导出及 P2 浅层改进结构定义
│   ├── evaluation/             # 分尺度评估、错漏检归因、跨域评测与 300 DPI 出图
│   └── inference/              # 解耦式 PyTorch / ONNX 双后端推理引擎
├── tests/                      # 12 项防泄漏校验与 11 项接口/双后端端到端测试
├── requirements.txt            # Python 依赖清单
├── start_app.bat               # Windows 一键启动可视化检测系统
├── run_tests.bat               # Windows 一键运行全量自动化测试
├── run_experiments.bat         # Windows 一键打开训练与评估调度菜单
├── data/                       # [本地目录，不随仓库上传] 原始与划分后双轨数据集
└── outputs/                    # [本地目录，不随仓库上传] 训练权重、评估报告与图表
```

---

## 快速开始与复现说明

项目全部脚本与配置均采用**零硬编码相对路径设计**，兼容包含空格的中文或英文目录；Windows 下的三个 `.bat` 脚本会自动动态定位 `hcd-yolo` 虚拟环境。

### 1. 环境准备

推荐使用 Python 3.11 与支持 CUDA 的 NVIDIA 显卡：

```powershell
conda create -n hcd-yolo python=3.11 -y
conda activate hcd-yolo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r "requirements.txt"
```

### 2. 运行全量自动化测试

- **一键双击**：运行根目录 `run_tests.bat`
- **命令行方式**：

```powershell
conda activate hcd-yolo
pytest -v
```

测试套件共包含 23 项断言校验（12 项防数据泄漏与标注合法性校验 + 11 项推理引擎双后端一致性、预处理切换、批量检测、中文化字段及 PNG/CSV/JSON 导出测试）。

### 3. 启动中文可视化桌面端

- **一键双击**：运行根目录 `start_app.bat`（若环境已安装 `pywebview` 自动弹出原生桌面窗口，否则自动拉起系统默认浏览器）
- **命令行方式**：

```powershell
conda activate hcd-yolo
python "app/desktop_launcher.py"

# 或仅启动本地 FastAPI Web 服务（默认访问 http://127.0.0.1:8000）
uvicorn app.server:app --host 127.0.0.1 --port 8000
```

### 4. 复现训练与评估流程

将公开数据集放入本地 `data/raw/` 对应子目录后，调度脚本会自动扫描 `configs/experiments/exp*.yaml` 并按自然顺序（如 `exp01`、`exp05`、`exp05b`、`exp06`、`exp07_*`、`exp08`...）展示实时 `[已完成]` / `[待训练]` 状态，新增实验配置后无需修改调度代码：

- **双击交互菜单**：运行根目录 `run_experiments.bat`，支持输入单编号（`6`）、多选（`10 11` 或 `10,11`）、区间（`8-9`）、`all`（排队全部待训练实验）、`e`（仅刷新已完成权重的评测与 300 DPI 图表）、`f`（切换强制重训开关，覆盖已有权重前二次确认）、`q`（退出）。
- **命令行快捷调用**（`run_experiments.bat` 支持完整透传参数）：

```powershell
conda activate hcd-yolo

# 预览全部待训练实验队列（不启动训练、不写日志）
python "scripts/run_experiments.py" --all --dry-run

# 按编号或名称前缀选择多个实验
python "scripts/run_experiments.py" --exp 1 2
python "scripts/run_experiments.py" --exp exp08

# 仅训练不跑评测 / 仅刷新已有实验的评测与 300 DPI 图表
python "scripts/run_experiments.py" --exp 6 --no-eval
python "scripts/run_experiments.py" --eval-only

# 强制覆盖重训并在单步失败时继续后续队列
python "scripts/run_experiments.py" --exp 6 --force --continue-on-error
```

---

## 数据集与致谢

- **Digitize-HCD**：Ahmed, N., Adnan, M. F., Shafiullah, A., et al. *Digitize-HCD: A Dataset for Digitization of Handwritten Circuit Diagrams*. Data in Brief, 2025, 59: 111315. DOI: [10.1016/j.dib.2025.111315](https://doi.org/10.1016/j.dib.2025.111315)
- **CGHD1152**：Thoma, F., Bayer, J., Li, Y., & Dengel, A. *A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images*. ICDAR, 2021: 20–27. DOI: [10.1007/978-3-030-86198-8_2](https://doi.org/10.1007/978-3-030-86198-8_2)
- **Ultralytics YOLO11**：Jocher, G., & Qiu, J. *Ultralytics YOLO11* (v11.0.0), 2024. [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

原始数据集与第三方框架均遵循各自开源许可协议，本项目仅用于本科毕业设计与学术研究交流。
