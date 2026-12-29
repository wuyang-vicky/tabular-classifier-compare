# 公开表格数据的分类方法比较

在 UCI MAGIC Gamma Telescope 二分类数据上，以同一分层划分、同一调参预算和同一计时/抗噪口径比较决策树、KNN、RBF-SVM 与 BP-MLP。当前 `results/final_data/` 为完整四方法最终结果（`status=complete`）。

**干净环境逐步复现、最小实验与常见问题见 [RUNBOOK.md](RUNBOOK.md)。**

## 问题、方法与指标

- 输入 10 个连续特征；输出 gamma=1 / hadron=0 二分类及 ROC 排序分数。
- 方法：决策树（基线）、KNN（纯 NumPy 实现）、SVM（RBF 核）、BP-MLP（Adam 反向传播训练的多层感知机）。
- 主指标：冻结测试集 Macro-F1、ROC-AUC；另存正类 Precision/Recall/F1 与混淆矩阵。
- 成本：训练拟合时间（含 StandardScaler）与整批测试推理时间分开报告，不合成综合分。
- 鲁棒性：只在标准化后的测试特征上加独立高斯噪声，σ∈{0.10,0.25,0.50}；同一 seed/σ 四模型共享噪声，不重训。

完整口径见 [docs/confirmed_plan_v0.2.md](docs/confirmed_plan_v0.2.md)。

## 可行性与研究范围

- **一句话目标**：以 MAGIC 的 10 个连续特征为输入，输出 gamma/hadron 二分类标签与连续正类分数，在同一划分、调参预算和计时/抗噪口径下比较四种方法。
- **可比较方法**：决策树、KNN、SVM（RBF）和 BP-MLP 四种方法使用相同训练/验证/测试索引、相同候选数量（每方法 6 组）和相同评价指标；目标是可复现比较，不是提出新算法。
- **数据合法性**：UCI MAGIC Gamma Telescope（ID 159，Bock 2004，DOI `10.24432/C52C8B`），许可 CC BY 4.0，可从官方归档获取并已核对 SHA-256；19 020 行 × 10 特征，无缺失，115 组重复特征保留并披露。数据为 Monte Carlo 模拟数据。
- **资源与时间可行性**：4 核 CPU、约 8 GB 内存、单线程下完整运行约 25 分钟；包含 72 次候选拟合、12 个冻结测试模型、36 次噪声评估。当前 `results/final_data/manifest.json` 为 `status=complete`、`failed_models=[]`。
- **失败回退**：候选失败会保留在原始记录和 `failed_models`，`partial` 运行不会被当作最终结论；仍可提交决策树基线、树深度参数实验、抗噪结果和错误案例（如种子 42 样本 3172）。本项目做的是参数实验与噪声扰动，不是完整的特征消融实验。

## 项目结构

```text
tabular-classifier-compare/
|-- configs/main.yaml         唯一主实验配置（数据、网格、种子、噪声）
|-- data/README.md            数据来源、许可、核查与不提交原始数据说明
|-- docs/                     确认计划、架构、KNN 契约、AI 记录与交接
|-- results/                  真实运行原始证据、汇总表、图
|-- src/tabular_compare/      数据、模型、指标、鲁棒性、实验、报告与 CLI
|-- tests/                    单元、集成冒烟与 KNN 契约测试
|-- report/                   最终报告草稿、正文源稿、figures/ 与提交前说明
|-- LICENSE                   MIT（代码）；数据许可见 data/README.md
|-- pyproject.toml            元数据、依赖、Ruff/pytest 配置
`-- requirements.lock         当前环境依赖快照
```

## 环境要求与安装

Windows 上使用 Python 3.15.1，依赖见 `pyproject.toml`、`requirements.lock`；实际硬件与版本会写入每次运行的 `environment.json`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

不需要 API Key 或真实 `.env`。计时运行时由 CLI 在导入数值库前固定线程环境。

## 数据获取、许可与预处理

- 数据：MAGIC Gamma Telescope，UCI ID 159，Bock (2004)，DOI `10.24432/C52C8B`，许可 **CC BY 4.0**；Monte Carlo 模拟数据，非真实观测。
- 官方归档：`https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip`，SHA-256 `252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d`。
- 获取方式：联网运行 `download-data`，或把交付包 `03_离线数据缓存_勿提交/data/raw/magic_gamma_telescope/` 复制到项目 `data/raw/`。`data/raw/` 已被 `.gitignore` 排除，不提交原始数据。
- 核查结果：19 020 行 × 10 特征；g=12 332（映射为 1）、h=6 688（映射为 0）；缺失 0、特征全为有限值；存在 115 组重复特征向量（涉及 230 行），组内标签一致，按协议保留不清洗。详见 [data/README.md](data/README.md) 和 [results/data_audit.json](results/data_audit.json)。
- 预处理：对每个 seed 按标签分层划分 70%/15%/15%（训练 13 314、验证 2 853、测试 2 853 行）；`StandardScaler` 仅在训练集拟合，再变换验证/测试；四种方法共用同一种子划分。测试集只在候选与规则锁定后由当选的同一个已拟合模型评估，不参与调参；噪声评估复用模型，不重训。

```powershell
.\.venv\Scripts\python.exe -m tabular_compare download-data --config configs/main.yaml
.\.venv\Scripts\python.exe -m tabular_compare audit-data --config configs/main.yaml
```

## 基线、主方法与图表运行命令

在仓库根目录执行；`main.yaml` 已启用全部四种方法（决策树为基线，KNN/SVM/BP-MLP 为主比较方法）：

```powershell
# KNN 契约与全量测试
.\.venv\Scripts\python.exe -m pytest tests/knn -q
.\.venv\Scripts\python.exe -m pytest -q

# 完整四方法实验与汇总（生成 CSV、Markdown 摘要和全部图）
.\.venv\Scripts\python.exe -m tabular_compare run --config configs/main.yaml --run-name final_data
.\.venv\Scripts\python.exe -m tabular_compare summarize --run-dir results/final_data
```

仅跑阶段子集时显式加 `--models decision_tree knn svm bp_mlp`（缺失方法会记为 partial），不要当最终结论。已有中断的 run 目录时加 `--resume`，或换新 `--run-name`。

## 随机种子、默认配置与预计运行时间

- **默认配置**：`configs/main.yaml`，四模型统一使用最多 6 组候选、验证集 Macro-F1 选型（并列取先出现候选）；推理重复 3 次取中位数；线程数 1。
- **种子**：`[42, 2026, 3407]`；每模型×种子选择 1 组，共 4×6×3=72 次候选拟合、12 个冻结测试模型、36 次噪声评估。
- **候选网格**：决策树 `max_depth∈{2,4,6,8,10,None}`；KNN `k∈{15,11,7,5,3,1}`（欧氏、等权）；SVM `C∈{0.1,1,10}` × `γ∈{scale,0.01}`（RBF，关闭 probability）；BP-MLP `hidden_size∈{32,64}` × `alpha∈{1.0,0.01,0.0001}`，Adam、batch 64、lr 0.001、max_iter 300、内置早停（validation_fraction 0.1、n_iter_no_change 10）。
- **预计运行时间**：在本次 4 核 CPU、8 GB 内存、单线程环境下，完整运行约 **25 分钟**；KNN 暴力推理是主要耗时，其他三种库方法约 3 分钟。实际时间随硬件与实现变化。

## 预期输出文件与关键结果

运行完成后 `results/final_data/` 应包含：`manifest.json`（应为 `status=complete`、12/12 完成、`failed_models=[]`）、`config.snapshot.yaml`、`environment.json`、`run.log`、`splits/`、`raw/`（候选与测试预测 CSV/JSON）、`robustness/`、`summary/`（`results_summary.md`、`model_summary.csv`、`selected_runs.csv`、`tuning_summary.csv`、`robustness_summary.csv` 等）与 `figures/`（主对比、决策树深度、噪声 F1、噪声 AUC 共 4 张 PNG）。

本次最终冻结测试集结果（3 个配对种子，均值±样本标准差）：

| 方法 | Macro-F1 | ROC-AUC | 训练拟合时间/s | 整测试集推理时间/s |
|---|---:|---:|---:|---:|
| 决策树 | 0.8207±0.0052 | 0.8633±0.0126 | 0.2413±0.0373 | 0.002267±0.000398 |
| KNN | 0.8084±0.0033 | 0.8906±0.0072 | 0.0167±0.0054 | 13.2975±1.7609 |
| SVM（RBF） | 0.8558±0.0043 | 0.9252±0.0027 | 12.5326±1.5441 | 2.7831±0.1299 |
| BP-MLP | 0.8491±0.0076 | 0.9253±0.0052 | 9.6602±3.8330 | 0.004902±0.002122 |

关键结论：干净测试集上 SVM 的 Macro-F1 最高、SVM 与 BP-MLP 的 AUC 几乎相同；KNN 训练最快（仅保存训练数据）但因逐查询纯 NumPy 暴力搜索推理最慢；噪声 σ=0.50 时 KNN 的 Macro-F1 最高（0.7536），SVM 降幅最大（Δ=0.2227±0.0034）。3 个种子只作描述性统计，不宣称统计显著。完整表与图见 [results_summary.md](results/final_data/summary/results_summary.md)。

## 测试与质量

当前实测：`pytest tests/knn -q` 为 **12 passed**；`pytest -q` 为 **39 passed**；`ruff check .`、`ruff format --check .` 均通过。KNN 契约测试文件 [tests/knn/test_knn_contract.py](tests/knn/test_knn_contract.py) 不应删除或弱化。

## 已知问题、硬件限制与失败处理

- **数据与随机性**：MAGIC 为模拟数据且 hadron 被官方说明人为低估；115 组重复特征保留；仅 3 个种子、单数据集，未做显著性检验或外部数据泛化验证。
- **噪声口径**：仅在标准化测试特征上施加三档独立高斯噪声（每 seed/σ 一个共享噪声矩阵），不重训、不调参；不等于真实分布漂移、标签噪声或训练期污染。
- **参数与模型**：参数网格较小，SVM 在 C=10 网格上界当选提示真实最优可能更大；MLP 只探索单隐藏层；KNN 未做距离加权/KD 树/分块向量化；SVM 不启用 probability 校准。
- **硬件限制**：本次环境为 Windows 10、Python 3.15.1、4 逻辑/物理核、约 7.4 GiB 内存、无 GPU、单线程；耗时依赖硬件、实现与负载，不能直接外推。
- **失败处理**：候选拟合失败、缺失或数值异常会保留在原始记录和 `manifest.json` 的 `failed_models`；`run` 遇失败返回非零。不要手工改结果、补造数字或删除失败证据；修复数据/代码后用新 `--run-name` 重跑，或对中断目录用 `--resume`。数据审计不通过时先解决数据文件问题再运行。
- **历史记录**：[docs/handoff.md](docs/handoff.md) 与 `results/overnight_three_models_20261228/` 是 KNN 完成前的阶段性记录；最终结论只使用 `results/final_data/`。

## 团队分工与 AI 声明

- 人工工作：确认问题/指标与 D5 分工，实现并核对 KNN 核心，理解四种方法、审视真实结果、完成报告定稿与答辩。
- AI（DeepSeek）：按允许范围协助工程脚手架、库方法封装、数据/指标/鲁棒性/实验/报告代码与测试、真实运行和记录；不代写 KNN 核心，不伪造贡献、结果或整篇报告。
- 采用生成内容须在最终报告附录如实列出工具/版本、用途、采用内容、人工核查与未采用项；详见 [docs/ai_usage.md](docs/ai_usage.md)。

## 数据与第三方来源、许可证

- 代码与项目文档：MIT，见 [LICENSE](LICENSE)。
- 数据：MAGIC Gamma Telescope，Bock (2004)，UCI Machine Learning Repository，DOI [10.24432/C52C8B](https://doi.org/10.24432/C52C8B)，CC BY 4.0；详见 [data/README.md](data/README.md)。
- 软件：scikit-learn、NumPy、pandas、Matplotlib、PyYAML、psutil、pytest、Ruff 版权归各自作者，按各自开源许可证使用。
