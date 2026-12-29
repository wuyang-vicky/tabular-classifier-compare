# 运行手册（干净环境复现）

本手册给出在**项目仓库根目录**（包含 `pyproject.toml` 的目录）从零启动、完成最小实验和复现完整实验的命令。Windows PowerShell；不依赖本机绝对路径。

## 1. 创建干净虚拟环境并安装

```powershell
py -3.15 -m venv .venv_clean
.\.venv_clean\Scripts\python.exe -m pip install --upgrade pip
.\.venv_clean\Scripts\python.exe -m pip install -e ".[dev]"
```

说明：

- 第 1 条创建 `.venv_clean`，成功时没有输出是正常的。
- 第 2 条升级该环境内的 pip。
- 第 3 条安装项目本身（可编辑安装）及全部开发依赖，需要下载 NumPy、pandas、scikit-learn、Matplotlib、pytest、Ruff 等，可能等待数分钟；等 PowerShell 提示符回来再继续。
- 不需要执行 `Activate.ps1`，直接用 `.\.venv_clean\Scripts\python.exe` 可避免执行策略问题。
- 已有 `.venv` 不影响本步骤；`.venv_clean` 是独立干净环境。

验证安装：

```powershell
.\.venv_clean\Scripts\python.exe --version
.\.venv_clean\Scripts\python.exe -c "import numpy, pandas, sklearn, pytest; print('OK')"
```

预期 Python 为 3.15.1（或项目允许的 3.11–3.15），输出 `OK`。

## 2. 最小验证：测试（无需真实数据）

```powershell
.\.venv_clean\Scripts\python.exe -m pytest tests/knn -q
.\.venv_clean\Scripts\python.exe -m pytest tests/integration/test_smoke_pipeline.py -q
```

预期：KNN 契约测试 `12 passed`；集成冒烟测试 `1 passed`。冒烟测试自动使用临时合成数据完成“划分→决策树调参→测试→噪声→汇总→画图”，不会写正式结果。

可选完整测试：

```powershell
.\.venv_clean\Scripts\python.exe -m pytest -q
```

预期全部通过（此前本机实测 `39 passed`）。

## 3. 准备真实数据（可选，真实数据实验需要）

如果项目 `data/raw/magic_gamma_telescope/` 已存在可跳过复制；若不存在，从交付包离线缓存复制：

```powershell
New-Item -ItemType Directory -Force .\data\raw | Out-Null
Copy-Item "..\03_离线数据缓存_勿提交\data\raw\magic_gamma_telescope" ".\data\raw\" -Recurse -Force
```

或者联网下载官方归档：

```powershell
.\.venv_clean\Scripts\python.exe -m tabular_compare download-data --config configs/main.yaml
```

核查数据：

```powershell
.\.venv_clean\Scripts\python.exe -m tabular_compare audit-data --config configs/main.yaml
```

预期输出中 `"passed": true`。

## 4. 真实数据最小实验：仅决策树

```powershell
.\.venv_clean\Scripts\python.exe -m tabular_compare run --config configs/main.yaml --run-name smoke_decision_tree --models decision_tree --scope provisional
.\.venv_clean\Scripts\python.exe -m tabular_compare summarize --run-dir results/smoke_decision_tree
```

预期：

- `run` 返回 0，控制台显示 `status: partial`；
- `requested_models` 为 `["decision_tree"]`；
- `missing_from_run` 包含其余方法，`failed_models: []`；
- 生成 `results/smoke_decision_tree/summary/` 与 `figures/`。

注意：这是部分方法的冒烟运行，`partial` 是正常的，不是最终四方法结论。如果 `smoke_decision_tree` 目录已存在，换一个 `--run-name` 或加 `--resume`。

## 5. 完整四方法实验

现有 `results/final_data/` 已是 `status=complete` 的最终结果；只查看可用：

```powershell
.\.venv_clean\Scripts\python.exe -m tabular_compare summarize --run-dir results/final_data
```

从干净环境重新跑完整实验时，为避免覆盖已有结果，使用新运行名：

```powershell
.\.venv_clean\Scripts\python.exe -m tabular_compare run --config configs/main.yaml --run-name final_data_rerun
.\.venv_clean\Scripts\python.exe -m tabular_compare summarize --run-dir results/final_data_rerun
```

默认配置 `configs/main.yaml`：4 方法（决策树、KNN、SVM、BP-MLP）× 6 组候选 × 3 个种子（42、2026、3407），共 72 次候选拟合、12 个冻结测试模型、36 次噪声评估；推理重复 3 次取中位数。本次 4 核 CPU、8 GB 内存、单线程环境完整运行约 25 分钟，KNN 暴力推理占主要耗时。

预期输出：

- `manifest.json`：`status=complete`、`completed_model_seed_runs` 共 12 项、`failed_models=[]`、`missing_from_run=[]`；
- `summary/results_summary.md`、`model_summary.csv`、`selected_runs.csv`、`tuning_summary.csv`、`robustness_summary.csv` 等；
- `figures/` 下主对比、决策树深度、噪声 Macro-F1、噪声 ROC-AUC 共 4 张 PNG。

关键测试集结果（3 个种子均值±样本标准差）：决策树 Macro-F1 0.8207±0.0052、ROC-AUC 0.8633±0.0126；KNN 0.8084±0.0033、0.8906±0.0072；SVM（RBF）0.8558±0.0043、0.9252±0.0027；BP-MLP 0.8491±0.0076、0.9253±0.0052。

## 6. 常见问题

| 现象 | 原因与处理 |
|---|---|
| 找不到 `.venv_clean\Scripts\python.exe` | 先执行第 1 节创建和安装命令；确认当前目录是仓库根目录 |
| 创建环境后没有输出 | 正常现象；用 `Test-Path .\.venv_clean\Scripts\python.exe` 检查 |
| pip 安装长时间无新输出 | 正在下载/解压大包，等待提示符返回；不要关闭窗口；可用 `-v` 查看进度 |
| `Run directory already exists` | 换新 `--run-name`，或对中断目录加 `--resume` |
| 报找不到 `magic04.data` | 执行第 3 节复制离线数据或 `download-data` |
| 报临时目录权限错误 | 换到可写目录设置 `$env:TEMP`，或用 `pytest --basetemp <可写目录>` |
| 只想清理干净环境 | `Remove-Item -Recurse -Force .\.venv_clean`；正式结果目录不要删除 |

## 7. 相关文档

- 报告草稿与图表：`report/`
- 数据来源、许可与审计：`data/README.md`、`results/data_audit.json`
- 完整口径：`docs/confirmed_plan_v0.2.md`
- KNN 契约：`docs/knn_contract.md`
- 最终结果：`results/final_data/summary/results_summary.md`
