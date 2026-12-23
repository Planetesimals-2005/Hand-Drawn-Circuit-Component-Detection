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
