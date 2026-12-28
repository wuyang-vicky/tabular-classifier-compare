# 公开表格数据的分类方法比较

在 UCI MAGIC Gamma Telescope 二分类表格数据上，以同一分层划分、同一调参预算和同一计时/鲁棒性口径比较决策树、KNN、SVM（RBF 核）与 BP 神经网络（多层感知机）。

> **当前状态（2026-12-28 夜间 AI 辅助产出）**  
> D1–D6 已由学生确认。工程、数据核查和三种库方法的真实阶段性运行已完成；**学生自编 KNN 核心按 D5 保持未实现占位，AI 不代写**。当前结果明确为 `partial / PROVISIONAL`（3/4 方法），不能作为最终四方法结论。提交前必须由学生完成 KNN、重新完整运行、审阅并补全个人报告。晨间先从 [docs/handoff.md](docs/handoff.md) 开始。

## 问题、方法与指标

- 输入：MAGIC 的 10 个连续实值特征；输出：gamma/hadron 二分类及 ROC 排序分数。
- 主数据：UCI ID 159，官方许可 CC BY 4.0，Monte Carlo 模拟数据，非真实观测。
- 方法：可解释的决策树基线；KNN、SVM（RBF 核）、BP-MLP 对照。BP-MLP 明确指至少一个隐藏层、Adam 反向传播训练的多层感知机。
- 主指标：冻结测试集 Macro-F1、ROC-AUC；记录正类 F1/Precision/Recall/混淆矩阵作为诊断。
- 成本：训练拟合时间（含训练集缩放）与整批测试推理时间分开报告，不合成综合分。
- 鲁棒性：干净训练；仅在标准化后的测试特征上加独立高斯噪声，σ ∈ {0.10, 0.25, 0.50}，σ=0 为干净对照；四模型共享同一种子/σ 的噪声，不重训练。

完整确认口径见 [docs/confirmed_plan_v0.2.md](docs/confirmed_plan_v0.2.md)。

## 项目结构

```text
tabular-classifier-compare/
|-- .github/                   CI 与 PR 模板
|-- configs/main.yaml         唯一主实验配置（数据、网格、种子、噪声）
|-- data/README.md            数据来源、许可、核查与不提交原始数据说明
|-- docs/                     确认计划、架构、D5 KNN 契约、AI 使用记录与交接
|-- results/                  真实运行原始证据、汇总表、图（data/raw 不入库）
|-- src/tabular_compare/      数据、模型、指标、鲁棒性、实验、报告与 CLI
|-- tests/                    单元、集成冒烟与待学生实现后的 KNN 合同测试
|-- LICENSE                  MIT（代码）；数据许可见 data/README.md
|-- pyproject.toml             元数据、依赖分组、Ruff/pytest/coverage 配置
`-- requirements.lock          当前环境实测依赖快照
```

## 环境要求与安装

课程默认使用 Python 3.11–3.12；本项目在 Windows 10、Python 3.12、CPU 上开发。
实际依赖与锁定版本见 `pyproject.toml`、`requirements.lock`；真实硬件信息记录在每次
运行的 `environment.json`。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

不需要 API Key 或 `.env` 真实值。`.env.example` 只给出临时线程提示；计时运行由
`python -m tabular_compare` 在数值库导入前固定为单线程。

## 数据准备与核查

```powershell
python -m tabular_compare download-data --config configs/main.yaml
python -m tabular_compare audit-data --config configs/main.yaml
```

详见 [data/README.md](data/README.md)。原始数据进入被忽略的 `data/raw/`，核查结果
写入 `results/data_audit.json`。数据只能从官方归档获取，不提交原始大数据。

## 最小验证与命令

```powershell
# 格式与静态检查
ruff format --check .
ruff check .

# 全部测试；D5 KNN 占位未实现时，学生合同测试应明确 skipped，不能算完成
pytest -q

# 查看 CLI 帮助
python -m tabular_compare --help
python -m tabular_compare run --help
```

`tests/integration/test_smoke_pipeline.py` 用临时小合成数据完成一次真实的
数据→分层划分→决策树调参→测试→噪声→汇总→画图冒烟，不替代正式结果。

### 学生完成自编 KNN 后

只需按 [docs/knn_contract.md](docs/knn_contract.md) 完成
`src/tabular_compare/knn.py` 的 `StudentKNN`，然后运行：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/student -q
python -m tabular_compare run --config configs/main.yaml --run-name final_all_models
python -m tabular_compare summarize --run-dir results/final_all_models
```

**不要**用库 KNN 结果冒充自编结果。在 `tests/student` 全部通过且 `manifest.json`
状态为 `complete` 前，不得生成“四方法最终结论”。

### 阶段性（部分方法）运行

经确认的夜间单线程范围只运行允许 AI 辅助的三种库方法，KNN 留给学生：

```powershell
python -m tabular_compare run --config configs/main.yaml --run-name overnight_three_models_20261228 --models decision_tree svm bp_mlp --scope provisional
python -m tabular_compare summarize --run-dir results/overnight_three_models_20261228
```

该命令明确记录缺失 KNN、`status=partial`，只产生阶段性证据。若模型候选失败，
命令返回非零且失败写入原始日志与 manifest。

## 主要结果与指标口径

真实结果只写入 `results/<run_name>/summary/` 与 `figures/`，并由 `reporting.py`
从原始 JSON 派生。**不要手工改数，不把预期值、库参考结果或缺失方法估计写入主表。**

2026-12-28 夜间真实运行 `results/overnight_three_models_20261228/`：状态 `partial`，
失败方法无，配置中启用的 KNN **因 D5 等待学生本人实现而未运行**。每种已完成方法
有 3 个配对种子，共 54 次真实候选训练拟合（3 方法 × 6 组 × 3 种子）、27 次噪声预测
评估；原始记录与日志均保留。阶段性冻结测试结果（均值 ± 样本标准差）：

| 方法 | Macro-F1 | ROC-AUC | 训练拟合时间/秒 | 整测试集推理/秒 |
|---|---:|---:|---:|---:|
| 决策树 | 0.8207 ± 0.0052 | 0.8633 ± 0.0126 | 0.0862 ± 0.0181 | 0.000727 ± 0.000086 |
| SVM（RBF） | 0.8558 ± 0.0043 | 0.9252 ± 0.0027 | 2.9893 ± 0.0865 | 0.914298 ± 0.026276 |
| BP-MLP | 0.8491 ± 0.0076 | 0.9253 ± 0.0052 | 2.5270 ± 0.7947 | 0.001162 ± 0.000359 |

**KNN 一行故意留空**：不得用库 KNN 或估计值补缺。完整含噪声的表图与数字以
[真实运行摘要](results/overnight_three_models_20261228/summary/results_summary.md)
为准；这些是阶段性事实，不是“谁全面最好”的最终结论。真实运行与警告清理后的
重跑预测指标逐项完全相同，耗时存在正常系统波动；详见晨间交接。

## 团队分工、AI 声明与贡献

- 学生：确认问题/指标，按 D5 自编并核对 KNN，理解所有方法，撰写理论/分析/结论，
  审查真实代码与数字，完成 GitHub 账号操作、提交与答辩。
- AI（DeepSeek Harness，详见 [docs/ai_usage.md](docs/ai_usage.md)）：按允许范围协助
  工程脚手架、允许的库模型/数据/指标/鲁棒性代码与测试、真实运行和记录；不代写
  学生自编 KNN，不伪造贡献、结果或整篇报告。
- 采用生成内容须在最终声明如实列出工具/版本、用途、采用内容、人工核查与未采用项。

## 已知限制与失败处理

- 目前 KNN 是刻意未实现的占位；全量最终实验和答辩均未完成。
- MAGIC 为模拟数据；高斯特征噪声只是鲁棒性的一种操作定义，不等于真实部署分布漂移。
- 训练/推理耗时依赖硬件、实现与负载；3 个种子只作描述性波动，不夸大统计显著性。
- 夜间电脑需保持开机在线、DeepSeek Harness 运行，且系统已设为不睡眠；否则自动化
  可能错过交付。晨间定时收尾只汇报、不重跑已完成实验。
- 遇到数据校验、拟合或数值失败时保留日志与缺失标记，不静默删除失败运行或补造
  数字；补齐后再重新完整运行。

## 数据与第三方来源、许可证

- 代码与项目文档：MIT，见 [LICENSE](LICENSE)。
- 数据：MAGIC Gamma Telescope，Bock (2004)，UCI Machine Learning Repository，
  DOI [10.24432/C52C8B](https://doi.org/10.24432/C52C8B)，CC BY 4.0；详见
  [data/README.md](data/README.md)。
- 软件：scikit-learn、NumPy、pandas、Matplotlib、PyYAML、psutil、pytest、Ruff，
  版权归各自作者，按各自开源许可证使用；官方文档/版本用于最终参考文献。
