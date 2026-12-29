"""Generate traceable tables and figures from real run records only."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tabular_compare.config import MODEL_ORDER
from tabular_compare.metrics import mean_and_sample_std
from tabular_compare.models import MODEL_LABELS

COLORS = {
    "decision_tree": "#2a9d8f",
    "knn": "#e9c46a",
    "svm": "#e76f51",
    "bp_mlp": "#457b9d",
}


def _read_records(
    run_dir: Path,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    selected = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((run_dir / "raw").glob("*/seed_*/selected.json"))
    ]
    noise = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((run_dir / "robustness").glob("*/seed_*/sigma_*.json"))
    ]
    tuning = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((run_dir / "raw").glob("*/seed_*/candidate_*.json"))
    ]
    return manifest, selected, noise, tuning


def _selected_frame(selected: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in selected:
        row: dict[str, Any] = {
            "model": record["model"],
            "seed": record["seed"],
            "chosen_candidate_index": record["chosen_candidate_index"],
            "chosen_params": json.dumps(
                record["chosen_params"], ensure_ascii=False, sort_keys=True
            ),
            "training_fit_seconds": record["training_fit_seconds"],
            "inference_time_seconds": record["inference_time_seconds"],
            "inference_repeats": record["inference_repeats"],
            "test_size": record["test_size"],
        }
        row["validation_f1_macro"] = record["validation_seconds_metric"]["f1_macro"]
        for key, value in record["test_metrics"].items():
            row[f"test_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _model_summary(selected_frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "validation_f1_macro",
        "test_f1_macro",
        "test_roc_auc",
        "test_f1_positive",
        "test_precision_positive",
        "test_recall_positive",
        "training_fit_seconds",
        "inference_time_seconds",
    ]
    rows = []
    for model in MODEL_ORDER:
        subset = selected_frame[selected_frame["model"] == model]
        if subset.empty:
            continue
        row: dict[str, Any] = {"model": model, "n_seeds": int(len(subset))}
        for metric in metrics:
            mean, std = mean_and_sample_std(subset[metric].astype(float).tolist())
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def _tuning_frame(tuning: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in tuning:
        row = {
            "model": record["model"],
            "seed": record["seed"],
            "candidate_index": record["candidate_index"],
            "status": record["status"],
            "params": json.dumps(record["params"], ensure_ascii=False, sort_keys=True),
            "fit_seconds": record.get("fit_seconds"),
        }
        if record["status"] == "ok":
            row["val_f1_macro"] = record["validation_metrics"]["f1_macro"]
            row["val_roc_auc"] = record["validation_metrics"]["roc_auc"]
        rows.append(row)
    return pd.DataFrame(rows)


def _tuning_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if frame.empty:
        return pd.DataFrame()
    successful = frame[frame["status"] == "ok"]
    for (model, candidate_index, params), group in successful.groupby(
        ["model", "candidate_index", "params"], sort=False
    ):
        row: dict[str, Any] = {
            "model": model,
            "candidate_index": int(candidate_index),
            "params": params,
            "n_seeds": int(len(group)),
        }
        for metric in ("val_f1_macro", "val_roc_auc", "fit_seconds"):
            mean, std = mean_and_sample_std(group[metric].astype(float).tolist())
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
    return pd.DataFrame(rows)


def _robustness_frames(
    selected: list[dict[str, Any]], noise: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for record in selected:
        clean = record["test_metrics"]
        rows.append(
            {
                "model": record["model"],
                "seed": record["seed"],
                "sigma": 0.0,
                "condition": "clean_control",
                "f1_macro": clean["f1_macro"],
                "roc_auc": clean["roc_auc"],
                "delta_f1_macro": 0.0,
                "delta_roc_auc": 0.0,
            }
        )
    for record in noise:
        metrics = record["metrics"]
        clean = record["clean_metrics"]
        rows.append(
            {
                "model": record["model"],
                "seed": record["seed"],
                "sigma": record["sigma"],
                "condition": "gaussian_noise",
                "f1_macro": metrics["f1_macro"],
                "roc_auc": metrics["roc_auc"],
                "delta_f1_macro": clean["f1_macro"] - metrics["f1_macro"],
                "delta_roc_auc": clean["roc_auc"] - metrics["roc_auc"],
            }
        )
    raw = pd.DataFrame(rows)
    summary_rows = []
    if not raw.empty:
        for (model, sigma), group in raw.groupby(["model", "sigma"], sort=False):
            row = {
                "model": model,
                "sigma": float(sigma),
                "n_seeds": int(len(group)),
            }
            for metric in (
                "f1_macro",
                "roc_auc",
                "delta_f1_macro",
                "delta_roc_auc",
            ):
                mean, std = mean_and_sample_std(group[metric].astype(float).tolist())
                row[f"{metric}_mean"] = mean
                row[f"{metric}_std"] = std
            summary_rows.append(row)
    return raw, pd.DataFrame(summary_rows)


def _ordered_models(frame: pd.DataFrame) -> list[str]:
    present = set(frame["model"].tolist()) if not frame.empty else set()
    return [model for model in MODEL_ORDER if model in present]


def _plot_main_metrics(summary: pd.DataFrame, figures_dir: Path, partial: bool) -> Path:
    models = _ordered_models(summary)
    x = np.arange(len(models))
    width = 0.36
    fig, axis = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    for offset, metric, label, color in (
        (-width / 2, "test_f1_macro", "Macro-F1", "#2a9d8f"),
        (width / 2, "test_roc_auc", "ROC-AUC", "#457b9d"),
    ):
        means = [
            float(summary.loc[summary["model"] == model, f"{metric}_mean"].iloc[0])
            for model in models
        ]
        stds = [
            float(summary.loc[summary["model"] == model, f"{metric}_std"].iloc[0])
            for model in models
        ]
        stds = [0.0 if math.isnan(value) else value for value in stds]
        bars = axis.bar(
            x + offset,
            means,
            width,
            label=label,
            color=color,
            yerr=stds,
            capsize=3,
            error_kw={"elinewidth": 1, "ecolor": "#333333"},
        )
        axis.bar_label(
            bars, labels=[f"{value:.3f}" for value in means], padding=8, fontsize=8
        )
    axis.set_xticks(x, [MODEL_LABELS.get(model, model) for model in models])
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel("Test-set score (higher is better)")
    if partial:
        title = "Test performance — PROVISIONAL, KNN pending (not final)"
    else:
        title = "Test performance — mean ± sample SD over paired seeds"
    axis.set_title(title, fontsize=10.5)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    path = figures_dir / "test_macro_f1_and_roc_auc.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_robustness(
    raw: pd.DataFrame, figures_dir: Path, metric: str, nice_name: str, partial: bool
) -> Path:
    fig, axis = plt.subplots(figsize=(8.2, 4.8), dpi=180)
    models = _ordered_models(raw)
    for model in models:
        subset = raw[raw["model"] == model].sort_values(["sigma", "seed"])
        grouped = subset.groupby("sigma", sort=True)[metric]
        means = grouped.mean()
        stds = grouped.std(ddof=1).fillna(0.0)
        axis.errorbar(
            means.index.to_numpy(dtype=float),
            means.to_numpy(dtype=float),
            yerr=stds.to_numpy(dtype=float),
            marker="o",
            markersize=5,
            capsize=3,
            linewidth=1.8,
            color=COLORS.get(model, "#555555"),
            label=MODEL_LABELS.get(model, model),
        )
    axis.set_xticks([0.0, 0.10, 0.25, 0.50])
    axis.set_xlabel("Test-time Gaussian feature noise σ (training standard deviations)")
    axis.set_ylabel(f"{nice_name} (higher is better)")
    axis.grid(alpha=0.25)
    first_line = f"{nice_name} under test-time Gaussian feature noise"
    if partial:
        second_line = "PROVISIONAL — KNN missing; mean ± sample SD"
    else:
        second_line = "Mean ± sample SD over paired seeds"
    axis.set_title(f"{first_line}\n{second_line}", fontsize=10.5)
    axis.legend(frameon=False, loc="best")
    fig.tight_layout()
    path = figures_dir / f"robustness_{metric}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _plot_tree_depth(
    tuning: pd.DataFrame, figures_dir: Path, partial: bool
) -> Path | None:
    subset = tuning[
        (tuning["model"] == "decision_tree") & (tuning["status"] == "ok")
    ].copy()
    if subset.empty:
        return None
    subset["max_depth"] = subset["params"].map(
        lambda value: json.loads(value)["max_depth"]
    )
    grouped = subset.groupby("candidate_index", sort=True)
    labels: list[str] = []
    means: list[float] = []
    stds: list[float] = []
    for _, group in grouped:
        depth = group["max_depth"].iloc[0]
        labels.append("None" if pd.isna(depth) else str(int(depth)))
        mean, std = mean_and_sample_std(group["val_f1_macro"].astype(float).tolist())
        means.append(mean)
        stds.append(0.0 if math.isnan(std) else std)
    fig, axis = plt.subplots(figsize=(8.2, 4.6), dpi=180)
    positions = np.arange(len(labels))
    axis.errorbar(
        positions,
        means,
        yerr=stds,
        marker="o",
        linewidth=1.8,
        capsize=3,
        color=COLORS["decision_tree"],
    )
    axis.set_xticks(positions, labels)
    axis.set_xlabel("Decision-tree max_depth (None = unlimited)")
    axis.set_ylabel("Validation Macro-F1 (higher is better)")
    axis.grid(alpha=0.25)
    second_line = "PROVISIONAL — mean ± sample SD" if partial else "Mean ± sample SD"
    axis.set_title(
        f"Decision-tree depth validation curve\n{second_line}", fontsize=10.5
    )
    fig.tight_layout()
    path = figures_dir / "decision_tree_depth_validation.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _mean_std_cells(mean: float, std: float, digits: int = 4) -> str:
    if math.isnan(std):
        return f"{mean:.{digits}f}（仅 1 个种子）"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _markdown_summary(
    manifest: dict[str, Any],
    model_summary: pd.DataFrame,
    robustness_summary: pd.DataFrame,
) -> str:
    partial = manifest["status"] != "complete"
    requested = ", ".join(manifest["requested_models"])
    missing = ", ".join(manifest.get("missing_from_run", [])) or "无"
    failed = ", ".join(manifest.get("failed_models", [])) or "无"
    lines = [
        "# 真实实验结果摘要"
        + ("（阶段性 / PROVISIONAL，不能作为最终四方法结论）" if partial else ""),
        "",
        f"- 运行名称：`{manifest['run_name']}`",
        f"- 运行状态：`{manifest['status']}`",
        f"- 实际请求并完成评估的方法：{requested}",
        f"- 配置中启用但本次未运行的方法：{missing}",
        f"- 失败方法：{failed}",
        "- 下表数字全部来自本目录真实原始记录；没有手工改写、预期值或占位性能值。",
        "",
        "## 1. 冻结测试集主结果（均值 ± 样本标准差，ddof=1）",
        "",
        "| 方法 | 种子数 | Macro-F1 | ROC-AUC | 训练拟合时间/秒 | 推理时间/秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in model_summary.iterrows():
        cells = [
            str(MODEL_LABELS.get(row["model"], row["model"])),
            str(int(row["n_seeds"])),
            _mean_std_cells(row["test_f1_macro_mean"], row["test_f1_macro_std"]),
            _mean_std_cells(row["test_roc_auc_mean"], row["test_roc_auc_std"]),
            _mean_std_cells(
                row["training_fit_seconds_mean"], row["training_fit_seconds_std"]
            ),
            _mean_std_cells(
                row["inference_time_seconds_mean"],
                row["inference_time_seconds_std"],
                6,
            ),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "训练时间包含训练集上的 StandardScaler 拟合/变换与模型拟合；"
            "推理时间为固定线程下整个测试集预处理加预测的重复中位数。",
            "",
            "## 2. 测试期高斯特征噪声（均值 ± 样本标准差）",
            "",
            "| 方法 | σ | 种子数 | Macro-F1 | ΔMacro-F1 | ROC-AUC | ΔROC-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in _ordered_models(robustness_summary):
        subset = robustness_summary[robustness_summary["model"] == model].sort_values(
            "sigma"
        )
        for _, row in subset.iterrows():
            cells = [
                str(MODEL_LABELS.get(model, model)),
                f"{row['sigma']:.2f}",
                str(int(row["n_seeds"])),
                _mean_std_cells(row["f1_macro_mean"], row["f1_macro_std"]),
                _mean_std_cells(row["delta_f1_macro_mean"], row["delta_f1_macro_std"]),
                _mean_std_cells(row["roc_auc_mean"], row["roc_auc_std"]),
                _mean_std_cells(row["delta_roc_auc_mean"], row["delta_roc_auc_std"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Δ = 同一种子的干净测试分数 − 噪声测试分数；"
            "Δ 越大表示性能下降越多。σ=0 为干净对照。",
            "",
            "## 3. 解释边界",
            "",
            "- 3 个配对种子只用于描述均值与波动，不据此宣称统计显著，"
            "也不预设某方法总体最优。",
            "- 以上为该数据集、该 CPU/软件环境与固定协议下的结果；"
            "耗时依赖硬件与实现，不能外推为普适排名。",
            "- 如状态为 partial，缺失方法不得由库结果、估计值或他人结果伪补；"
            "补齐并重新完整运行前，本摘要不能当作最终报告结论。",
            "",
        ]
    )
    return "\n".join(lines)


def summarize_run(run_dir: str | Path) -> dict[str, Path]:
    """Create CSV/Markdown/PNG artifacts from one completed or partial run."""
    run_path = Path(run_dir)
    manifest, selected, noise, tuning = _read_records(run_path)
    if not selected:
        raise ValueError(f"No selected real run records found in {run_path}")
    summary_dir = run_path / "summary"
    figures_dir = run_path / "figures"
    summary_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    selected_frame = _selected_frame(selected)
    model_summary = _model_summary(selected_frame)
    tuning_frame = _tuning_frame(tuning)
    tuning_summary = _tuning_summary(tuning_frame)
    robustness_raw, robustness_summary = _robustness_frames(selected, noise)
    partial = manifest["status"] != "complete"
    outputs: dict[str, Path] = {}
    for name, frame in (
        ("selected_runs.csv", selected_frame),
        ("model_summary.csv", model_summary),
        ("tuning_records.csv", tuning_frame),
        ("tuning_summary.csv", tuning_summary),
        ("robustness_raw.csv", robustness_raw),
        ("robustness_summary.csv", robustness_summary),
    ):
        path = summary_dir / name
        frame.to_csv(path, index=False, encoding="utf-8", float_format="%.8f")
        outputs[name] = path
    markdown = _markdown_summary(manifest, model_summary, robustness_summary)
    md_path = summary_dir / "results_summary.md"
    md_path.write_text(markdown, encoding="utf-8")
    outputs["results_summary.md"] = md_path
    outputs["test_metrics.png"] = _plot_main_metrics(
        model_summary, figures_dir, partial
    )
    if not robustness_raw.empty:
        for metric, nice_name in (
            ("f1_macro", "Macro-F1"),
            ("roc_auc", "ROC-AUC"),
        ):
            path = _plot_robustness(
                robustness_raw, figures_dir, metric, nice_name, partial
            )
            outputs[f"robustness_{metric}.png"] = path
    depth_path = _plot_tree_depth(tuning_frame, figures_dir, partial)
    if depth_path is not None:
        outputs["decision_tree_depth_validation.png"] = depth_path
    return outputs
