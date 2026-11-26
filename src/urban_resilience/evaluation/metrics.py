"""Regression and node-ranking evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class EvaluationError(ValueError):
    """Raised when prediction evaluation inputs are malformed or incompatible."""


def _validate_1d_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true_arr.size == 0:
        raise EvaluationError("Cannot evaluate metrics on empty prediction arrays.")
    if true_arr.shape != pred_arr.shape:
        raise EvaluationError(
            f"Shape mismatch between y_true {true_arr.shape} and y_pred {pred_arr.shape}."
        )
    if not (np.isfinite(true_arr).all() and np.isfinite(pred_arr).all()):
        raise EvaluationError("y_true and y_pred must contain only finite values.")
    return true_arr, pred_arr


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Compute MAE, MSE, RMSE, and R^2 regression metrics."""
    true_arr, pred_arr = _validate_1d_arrays(y_true, y_pred)
    mae = float(mean_absolute_error(true_arr, pred_arr))
    mse = float(mean_squared_error(true_arr, pred_arr))
    rmse = float(math.sqrt(mse))
    r2: float | None
    if true_arr.size < 2 or np.std(true_arr) == 0.0:
        r2 = None
    else:
        r2 = float(r2_score(true_arr, pred_arr))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


def compute_ranking_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    k_values: Sequence[int] = (10, 20, 50),
) -> dict[str, Any]:
    """Compute Spearman, Pearson, and top-k overlap/precision metrics for node ranking.

    Important nodes for ``precision_at_{k}`` are defined explicitly as the top-``k``
    nodes ranked by descending reference importance within the evaluated split.
    """
    true_arr, pred_arr = _validate_1d_arrays(y_true, y_pred)
    n_samples = true_arr.size

    spearman_rho: float | None = None
    spearman_pvalue: float | None = None
    pearson_r: float | None = None
    pearson_pvalue: float | None = None

    if n_samples >= 2 and np.std(true_arr) > 0.0 and np.std(pred_arr) > 0.0:
        sp_res = spearmanr(true_arr, pred_arr)
        pr_res = pearsonr(true_arr, pred_arr)
        if math.isfinite(float(sp_res.statistic)):
            spearman_rho = float(sp_res.statistic)
            spearman_pvalue = float(sp_res.pvalue)
        if math.isfinite(float(pr_res.statistic)):
            pearson_r = float(pr_res.statistic)
            pearson_pvalue = float(pr_res.pvalue)

    true_order = np.argsort(-true_arr, kind="mergesort")
    pred_order = np.argsort(-pred_arr, kind="mergesort")

    top_k_metrics: dict[str, Any] = {}
    for k in k_values:
        if k <= 0 or k > n_samples:
            continue
        true_top = set(true_order[:k].tolist())
        pred_top = set(pred_order[:k].tolist())
        overlap_count = len(true_top & pred_top)
        top_k_metrics[f"top_{k}_overlap_count"] = overlap_count
        top_k_metrics[f"precision_at_{k}"] = float(overlap_count / k)

    return {
        "sample_count": n_samples,
        "spearman_rho": spearman_rho,
        "spearman_pvalue": spearman_pvalue,
        "pearson_r": pearson_r,
        "pearson_pvalue": pearson_pvalue,
        "important_node_definition": (
            "Top-k nodes ranked by descending reference normalized betweenness centrality "
            "within the evaluated split."
        ),
        **top_k_metrics,
    }


def evaluate_split_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    k_values: Sequence[int] = (10, 20, 50),
) -> dict[str, dict[str, Any]]:
    """Evaluate regression and ranking metrics across train, val, test, and full graph."""
    true_arr, pred_arr = _validate_1d_arrays(y_true, y_pred)
    splits: dict[str, np.ndarray] = {
        "train": np.asarray(train_mask, dtype=bool),
        "validation": np.asarray(val_mask, dtype=bool),
        "test": np.asarray(test_mask, dtype=bool),
        "all": np.ones(true_arr.shape[0], dtype=bool),
    }

    report: dict[str, dict[str, Any]] = {}
    for split_name, mask in splits.items():
        if mask.shape != true_arr.shape or not np.any(mask):
            raise EvaluationError(f"Invalid or empty mask for split '{split_name}'.")
        reg = compute_regression_metrics(true_arr[mask], pred_arr[mask])
        rank = compute_ranking_metrics(true_arr[mask], pred_arr[mask], k_values=k_values)
        report[split_name] = {**reg, **rank}
    return report


def build_comparison_table(
    metrics_by_model: dict[str, dict[str, dict[str, Any]]],
    *,
    split: str = "test",
) -> pd.DataFrame:
    """Build a structured comparison table across GNN and baseline models for a target split."""
    rows: list[dict[str, Any]] = []
    for model_name, split_reports in metrics_by_model.items():
        if split not in split_reports:
            raise EvaluationError(f"Split '{split}' missing for model '{model_name}'.")
        m = split_reports[split]
        row: dict[str, Any] = {
            "model": model_name,
            "split": split,
            "sample_count": m.get("sample_count"),
            "mae": m.get("mae"),
            "mse": m.get("mse"),
            "rmse": m.get("rmse"),
            "r2": m.get("r2"),
            "spearman_rho": m.get("spearman_rho"),
            "pearson_r": m.get("pearson_r"),
        }
        for key, value in m.items():
            if key.startswith("precision_at_") or key.startswith("top_"):
                row[key] = value
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty and "rmse" in df.columns:
        df = df.sort_values(by=["rmse", "model"], ascending=[True, True]).reset_index(drop=True)
    return df
