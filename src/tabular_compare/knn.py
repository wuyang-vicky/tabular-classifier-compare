"""KNN classifier implementation."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


class KNN(ClassifierMixin, BaseEstimator):
    """KNN classifier implementing the D5 behaviour contract."""

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def _validate_X(self, X: Any, name: str = "X") -> NDArray[np.float64]:
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"{name} 必须是二维数组，当前 ndim={X.ndim}")
        if not np.issubdtype(X.dtype, np.number):
            raise ValueError(f"{name} 必须是数值类型，当前 dtype={X.dtype}")
        X = X.astype(np.float64, copy=False)
        if not np.all(np.isfinite(X)):
            raise ValueError(f"{name} 含 NaN 或 inf")
        return X

    def fit(self, X: NDArray[np.float64], y: NDArray[np.integer[Any]]) -> KNN:
        k = self.n_neighbors

        # 1) 校验 n_neighbors：正整数、奇数
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise ValueError("n_neighbors 必须是整数")
        if k <= 0:
            raise ValueError(f"n_neighbors 必须是正整数，当前为 {k}")
        if k % 2 == 0:
            raise ValueError(f"n_neighbors 必须是奇数，当前为 {k}")

        # 2) 校验 X：二维、数值、全部有限
        X = self._validate_X(X, "X")

        # 3) k 不能超过训练样本数
        if k > X.shape[0]:
            raise ValueError(f"n_neighbors={k} 超过训练样本数 {X.shape[0]}")

        # 4) 校验 y：一维、长度等于训练行数、取值只有 {0, 1}
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError(f"y 必须是一维数组，当前 ndim={y.ndim}")
        if y.shape[0] != X.shape[0]:
            raise ValueError(f"y 长度 {y.shape[0]} 与 X 行数 {X.shape[0]} 不一致")
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("y 的取值必须只有 {0, 1}")

        # 5) 保存训练数据副本
        self._X = X.copy()
        self._y = y.astype(np.int64).copy()
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        if not hasattr(self, "_X"):
            raise ValueError("请先调用 fit 再调用 predict_proba")

        # 校验查询矩阵：二维、有限、列数与训练集一致
        X = self._validate_X(X, "X")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"查询矩阵列数 {X.shape[1]} 与训练集列数 {self.n_features_in_} 不一致"
            )

        X_train = self._X
        y_train = self._y
        k = self.n_neighbors
        n_query = X.shape[0]

        proba = np.empty((n_query, 2), dtype=np.float64)

        # 按查询点循环，避免 (n_query, n_train, n_features) 三维大数组
        for i in range(n_query):
            diff = X_train - X[i]  # (n_train, n_features)
            # 欧氏距离
            dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))

            # 距离升序，并列按训练样本索引升序（stable sort 保持原索引顺序）
            order = np.argsort(dist, kind="stable")
            nn = order[:k]

            # 正类比例
            p = np.mean(y_train[nn] == 1)
            proba[i, 0] = 1.0 - p
            proba[i, 1] = p

        return proba

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.integer[Any]]:
        proba = self.predict_proba(X)
        # 多数票，等价于取 argmax
        return self.classes_[np.argmax(proba, axis=1)].astype(np.int64)
