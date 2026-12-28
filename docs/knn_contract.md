# 学生自编 KNN：实现与核对清单（D5）

## 为什么这里是空的

你在确认稿 D5 选择了“自编并核对 KNN”。为保持“本人独立实现”真实，AI 只准备
接口占位 `src/tabular_compare/knn.py`、行为契约和核对测试，不填写核心算法。
不要在完成后删除或弱化这些测试；若你决定改变贡献分工，应先记录变更并重新
向任课教师确认，而不是把库 KNN 结果称为自编成果。

## 行为契约

输入是已经由训练集拟合的 `StandardScaler` 变换后的浮点二维特征 `X` 和二分类
标签 `y∈{0,1}`。KNN 内部不得重新拟合缩放器，也不得读取测试集标签。

1. **参数检查：** `n_neighbors` 是正整数；本课程实验只使用奇数；`k > 训练样本数`
   应明确抛出 `ValueError`。偶数 k 不作为主实验候选，可拒绝或按契约另行说明。
2. **输入检查：** `X` 必须是有限数值二维数组，查询与训练列数一致；训练 `y`
   是一维二分类标签且长度与训练行数相同；非法输入明确报错。
3. **欧氏距离：** 对每个查询样本计算到全部训练样本的欧氏距离。纯 NumPy 实现
   在训练集 13,314 × 10 与验证集约 2,853 × 10 的规模下应可运行，但注意广播
   不要构造无必要的大型三维数组。
4. **邻居排序：** 距离升序；距离相同按训练样本索引升序。主实验 k∈{1,3,5,7,11,15}。
5. **投票：** 等权多数投票；k 为奇数且二分类时不会出现两类票数相等。
   `classes_` 应按类别升序为 `[0, 1]`，供 scikit-learn 工具识别。
6. **概率分数：** `predict_proba` 返回形状 `(n_query, 2)`，正类列是 k 个邻居中
   正类的比例。`predict` 取多数类，与概率最大列一致。
7. **可复用接口：** `fit(X,y)` 返回 `self`；`predict(X)`、`predict_proba(X)`
   可在任意合法查询矩阵上调用。封装继续兼容 `BaseEstimator` 与 `ClassifierMixin`。

以上细节源自确认稿 v0.2 第 5.1 节；若你在编码时发现合理改动需求（例如错误类型），
先记录在实验记录中并同步测试，不要隐藏失败。

## 你的核对步骤

在仓库根目录：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/student -q
```

在核心仍是占位时，测试会明确 **skipped**；这不是通过完成。实现后全部测试应
**passed，无 skipped**。测试覆盖人工可手算 k=1/k=3、随机连续特征上与
`KNeighborsClassifier(weights="uniform", metric="euclidean", algorithm="brute")`
的类别与概率一致、训练行排列不变、非法 k、非法特征。测试不是唯一证据：你还要
能用自己的话解释每一步、距离并列处理、投票和 AUC 分数来源，并完成答辩。

完成后先用真实 `configs/main.yaml` 运行一次完整实验（不要使用 `--models` 子集）：

```powershell
python -m tabular_compare run --config configs/main.yaml --run-name final_all_models
python -m tabular_compare summarize --run-dir results/final_all_models
```

只有 `manifest.json` 的状态为 `complete` 且无失败方法，才进入最终报告结论。
