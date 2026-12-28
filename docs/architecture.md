# 架构与数据流

## 目标与边界

项目在同一个 MAGIC 二分类数据集、同一分层 70%/15%/15% 划分和同一调参预算下
比较四种方法。报告最终结论需要四种方法都按 D5 完成；当前 AI 协助搭好的流程
不包含学生自编 KNN 核心，因此不能把任何阶段性结果当作最终四方法结论。

## 模块职责

| 模块 | 职责 |
|---|---|
| `config.py` | 读取 YAML，检查划分、种子、每模型至多 6 组候选与鲁棒性强度 |
| `data.py` | 官方 ZIP 下载、限定成员解压、SHA-256、真实数据核查、分层划分 |
| `metrics.py` | 二分类 Macro-F1、ROC-AUC、正类 F1/Precision/Recall、混淆矩阵 |
| `robustness.py` | 标准化特征上的可复现高斯噪声、绝对性能下降 |
| `models.py` | 从配置建立决策树、SVM、BP-MLP 与 `StudentKNN`；提取连续分数 |
| `knn.py` | **D5 学生本人负责的 KNN 核心；目前只有拒绝运行的接口占位** |
| `experiments.py` | 逐候选训练/验证选择、冻结测试评估、计时、复用模型做噪声评估、保存证据 |
| `reporting.py` | 只从真实 JSON 原始记录生成 CSV、Markdown 摘要与 PNG 图 |
| `cli.py` | 提供 `download-data`、`audit-data`、`run`、`summarize` 命令 |

## 防泄漏与可复现

1. 每个配对种子先固定索引；四方法共享同一训练、验证、测试索引文件。
2. `StandardScaler` 位于流水线内，只在训练集拟合；验证、测试只变换。
3. 调参只读取验证集 Macro-F1。测试集在候选与规则锁定后才由已选拟合模型评估。
4. BP-MLP 内置早停从传入的训练集内部再切子集，不等于外部验证集；外部验证集
   只用于 `h × alpha` 选择。实际库行为及版本写入环境与原始记录。
5. 调参时每个候选模型只拟合一次；被选中的同一个已拟合对象直接评估测试和噪声，
   不重新拟合。训练用时记的是那次候选拟合的实际 wall-clock 秒数。
6. 推理时间固定线程、对整批测试集重复多次取中位数；训练时间包含训练集缩放与
   模型拟合。CPU、内存、Python、库版本、线程环境记入 `environment.json`。
7. 噪声矩阵仅由配对种子与 σ 决定，四模型共享同一扰动；模型只接收标准化后的
   受扰动测试特征，不重训、不调参。原始干净对照与噪声记录分别保留。

## 原始证据布局

`results/<run_name>/`：

- `manifest.json`：运行范围、状态、请求与缺失方法、失败方法、时间；
- `config.snapshot.yaml`、`environment.json`、`run.log`：配置、环境、真实日志；
- `splits/seed_*_{train,validation,test}.npy`：固定划分索引；
- `raw/<model>/seed_*/candidate_*.json`：全部调参候选的验证分数、拟合时间、状态；
- `raw/<model>/seed_*/selected.json`：被选模型、测试指标、真实计时；
- `raw/predictions/<model>_seed_*.csv`：最终测试样本索引、真实标签、预测与分数；
- `robustness/<model>/seed_*/sigma_*.json`：复用的真实噪声评估结果；
- `summary/`、`figures/`：由 `summarize` 从以上记录派生的表和图，不独立编数。

不保存大模型二进制。JSON/CSV 采用 UTF-8，所有运行时间带本地时区偏移。
