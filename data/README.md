# 数据说明

本项目只使用 UCI Machine Learning Repository 公开的 **MAGIC Gamma Telescope**
表格数据，不提交、不转售原始数据副本；数据由脚本从官方归档下载到被
`.gitignore` 排除的 `data/raw/`。

## 来源与版本

- 名称：MAGIC Gamma Telescope（UCI ID 159）
- 数据集页面：https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope
- 官方归档：https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip
- DOI：https://doi.org/10.24432/C52C8B
- 许可：Creative Commons Attribution 4.0 International（CC BY 4.0）
- 官方页面核对日期：2026-12-28
- 官方统计：19,020 个实例、10 个实值特征、二分类；官方给出 gamma 12,332、
  hadron 6,688，无缺失值。数据由 Monte Carlo 模拟生成，不是真实望远镜观测记录。
  gamma 为正类 `1`，hadron 为负类 `0`。
- 官方引用：Bock, R. (2004). MAGIC Gamma Telescope [Dataset]. UCI Machine
  Learning Repository. https://doi.org/10.24432/C52C8B
- 2026-12-28 实际核对：官方归档 646,639 字节，SHA-256
  `252e0a78333c108d0ea54537b61154aa781e95a15675e65ddf9b76993617191d`；解压的
  `magic04.data` SHA-256 为
  `e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a`。
- 真实核查：19,020 行 × 10 个连续特征，g=12,332、h=6,688，缺失 0，全部有限；
  官方指标与标签均符合预期。发现 115 组完全重复的特征向量（共 230 行），每组
  两条且标签一致，无同特征异标签冲突；这是原始公开数据的一部分，确认协议未要求
  去重，故保留并在报告限制中披露，不静默删除。

使用数据时须保留署名、来源、许可链接和修改说明。本项目对原始数据仅做下载、
解析、核查、标准化和实验期噪声扰动，不改写原始归档。

## 获取与核查

在仓库根目录执行：

```powershell
python -m tabular_compare download-data --config configs/main.yaml
python -m tabular_compare audit-data --config configs/main.yaml
```

第二条命令把真实核查结果写入 `results/data_audit.json`，包括归档 SHA-256、
数据文件 SHA-256、样本数、类别计数、缺失值、重复特征行与描述统计。下载后的
归档摘要固定写入 `configs/main.yaml` 的 `data.archive_sha256`，后续下载若
摘要不符会失败。官方归档若更新，必须记录新旧版本与变更原因，不能静默覆盖。

原始文件 `magic04.data`、`magic04.names` 与 ZIP 均留在本地 `data/raw/`，
不进入 Git。实验需要的划分索引保存在各自运行结果的 `splits/` 下，可由配置
种子与代码重新生成。
