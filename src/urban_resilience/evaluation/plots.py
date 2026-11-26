"""Matplotlib evaluation figures for training curves, predictions, and model comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urban_resilience.utils.paths import ensure_directory


def plot_training_curves(
    history_df: pd.DataFrame,
    output_path: Path,
    *,
    best_epoch: int | None = None,
    title: str = "Training vs. Validation Loss (MSE)",
) -> Path:
    """Save training and validation MSE loss curves to disk."""
    ensure_directory(output_path.parent)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history_df["epoch"], history_df["train_loss"], label="Train MSE", linewidth=2.0)
    ax.plot(history_df["epoch"], history_df["val_loss"], label="Validation MSE", linewidth=2.0)

    if best_epoch is not None:
        ax.axvline(
            best_epoch,
            color="crimson",
            linestyle="--",
            linewidth=1.2,
            label=f"Best Epoch ({best_epoch})",
        )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_predicted_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    *,
    split_name: str = "test",
    model_name: str = "GCN",
) -> Path:
    """Save side-by-side predicted vs. reference scatter plot and residual distribution."""
    ensure_directory(output_path.parent)
    true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    residuals = pred_arr - true_arr

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax_scatter = axes[0]
    ax_scatter.scatter(true_arr, pred_arr, alpha=0.65, s=22, edgecolors="none")
    low = float(min(true_arr.min(), pred_arr.min()))
    high = float(max(true_arr.max(), pred_arr.max()))
    ax_scatter.plot([low, high], [low, high], "r--", linewidth=1.5, label="Ideal y = x")
    ax_scatter.set_title(f"{model_name} Predictions vs. Reference ({split_name})")
    ax_scatter.set_xlabel("Reference Normalized Betweenness Centrality")
    ax_scatter.set_ylabel("Predicted Score")
    ax_scatter.grid(alpha=0.3)
    ax_scatter.legend()

    ax_hist = axes[1]
    ax_hist.hist(residuals, bins=30, edgecolor="white", alpha=0.85)
    ax_hist.axvline(0.0, color="crimson", linestyle="--", linewidth=1.2)
    ax_hist.set_title(f"Residual Distribution ({split_name})")
    ax_hist.set_xlabel("Residual (Predicted - Reference)")
    ax_hist.set_ylabel("Node Count")
    ax_hist.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_baseline_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path,
    *,
    split_name: str = "test",
) -> Path:
    """Save bar charts comparing RMSE and Spearman rank correlation across models."""
    ensure_directory(output_path.parent)
    models = comparison_df["model"].astype(str).tolist()
    rmse_vals = comparison_df["rmse"].astype(float).tolist()
    spearman_vals = [
        0.0 if pd.isna(v) else float(v) for v in comparison_df["spearman_rho"].tolist()
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].barh(models, rmse_vals, color="#2b6cb0")
    axes[0].set_title(f"Test RMSE by Model ({split_name}, lower is better)")
    axes[0].set_xlabel("RMSE")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(models, spearman_vals, color="#2f855a")
    axes[1].set_title(f"Spearman Rank Correlation ({split_name}, higher is better)")
    axes[1].set_xlabel("Spearman rho")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
