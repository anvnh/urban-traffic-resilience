"""Reusable PyTorch training loops, early stopping, checkpointing, and inference."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
import yaml
from torch import nn
from torch_geometric.data import Data

from urban_resilience.config import AppConfig, DatasetConfig, TrainingConfig, load_yaml
from urban_resilience.evaluation import (
    build_comparison_table,
    evaluate_split_predictions,
    plot_baseline_comparison,
    plot_predicted_vs_actual,
    plot_training_curves,
)
from urban_resilience.features import DatasetEngineeringError, load_pyg_dataset
from urban_resilience.models import (
    ModelConfigurationError,
    build_torch_model,
    count_trainable_parameters,
    fit_predict_tabular_baselines,
)
from urban_resilience.utils.paths import ensure_directory
from urban_resilience.utils.reproducibility import set_global_seed

logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """Raised when model training, checkpoint persistence, or validation fails."""


@dataclass(frozen=True)
class TrainingExperimentResult:
    """Artifacts, metrics, and checkpoints produced by a training experiment."""

    experiment_name: str
    primary_model: str
    checkpoint_dir: Path
    results_dir: Path
    history_df: pd.DataFrame
    comparison_df: pd.DataFrame
    predictions_df: pd.DataFrame
    metrics_by_model: dict[str, dict[str, dict[str, Any]]]
    training_metadata: dict[str, Any]
    metrics_path: Path
    comparison_path: Path
    predictions_path: Path
    history_path: Path


def select_device(preferred: str | torch.device = "auto") -> torch.device:
    """Select the computation device cleanly without assuming GPU availability."""
    if isinstance(preferred, torch.device):
        if preferred.type == "cuda" and not torch.cuda.is_available():
            raise TrainingError("CUDA device requested, but CUDA is not available on this host.")
        return preferred
    normalized = preferred.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise TrainingError("CUDA device requested, but CUDA is not available on this host.")
        return torch.device("cuda")
    raise TrainingError(f"Unsupported device selection '{preferred}'.")


def _get_git_commit(project_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = completed.stdout.strip()
        return commit if commit else None
    except (OSError, subprocess.SubprocessError):
        return None


def _clone_cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def train_pytorch_regressor(
    model: nn.Module,
    data: Data,
    *,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame, int, float, float]:
    """Train a node-level regressor with validation early stopping and best-checkpoint restoration.

    Optimization uses strictly ``data.train_mask``, while early stopping monitors
    ``data.val_mask``. ``data.test_mask`` is never accessed during training.
    """
    set_global_seed(seed)
    model = model.to(device)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, float | int]] = []

    start_time = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        if out.shape != y.shape:
            raise TrainingError(
                f"Model output shape {tuple(out.shape)} mismatches target shape {tuple(y.shape)}."
            )
        train_loss = criterion(out[train_mask], y[train_mask])
        if not torch.isfinite(train_loss):
            raise TrainingError(f"Non-finite training loss encountered at epoch {epoch}.")
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_out = model(x, edge_index)
            val_loss_tensor = criterion(eval_out[val_mask], y[val_mask])
            train_loss_tensor = criterion(eval_out[train_mask], y[train_mask])
            if not (torch.isfinite(val_loss_tensor) and torch.isfinite(train_loss_tensor)):
                raise TrainingError(f"Non-finite evaluation loss encountered at epoch {epoch}.")
            val_loss_val = float(val_loss_tensor.item())
            train_loss_eval = float(train_loss_tensor.item())

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_eval,
                "val_loss": val_loss_val,
            }
        )

        if val_loss_val < best_val_loss - 1e-12:
            best_val_loss = val_loss_val
            best_epoch = epoch
            best_state_dict = _clone_cpu_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.info(
                    "Early stopping triggered at epoch %d (best_epoch=%d, best_val_loss=%.6e).",
                    epoch,
                    best_epoch,
                    best_val_loss,
                )
                break

    duration_seconds = time.perf_counter() - start_time
    if best_state_dict is None:
        raise TrainingError("Training finished without recording a valid validation checkpoint.")

    model.load_state_dict(best_state_dict)
    model = model.to(device)
    return model, pd.DataFrame(history_rows), best_epoch, best_val_loss, duration_seconds


@torch.no_grad()
def predict_with_model(model: nn.Module, data: Data, device: torch.device) -> np.ndarray:
    """Run deterministic inference on ``data`` and return 1D float32 predictions."""
    model.eval()
    model = model.to(device)
    out = model(data.x.to(device), data.edge_index.to(device))
    if out.shape != data.y.shape:
        raise TrainingError(
            f"Inference output shape {tuple(out.shape)} mismatches expected {tuple(data.y.shape)}."
        )
    return out.detach().cpu().numpy().reshape(-1).astype(np.float32)


def _save_checkpoint_bundle(
    checkpoint_dir: Path,
    *,
    model: nn.Module,
    model_config: dict[str, Any],
    feature_metadata: dict[str, Any],
    training_metadata: dict[str, Any],
) -> None:
    ensure_directory(checkpoint_dir)
    torch.save(_clone_cpu_state_dict(model), checkpoint_dir / "best_model.pt")
    (checkpoint_dir / "model_config.yaml").write_text(
        yaml.safe_dump(model_config, sort_keys=False), encoding="utf-8"
    )
    (checkpoint_dir / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (checkpoint_dir / "training_metadata.json").write_text(
        json.dumps(training_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _validate_feature_metadata_compatibility(
    checkpoint_feature_meta: dict[str, Any],
    dataset_feature_meta: dict[str, Any],
) -> None:
    ckpt_features = checkpoint_feature_meta.get("feature_names")
    data_features = dataset_feature_meta.get("feature_names")
    if ckpt_features != data_features:
        raise TrainingError(
            "Feature ordering mismatch between checkpoint "
            f"{ckpt_features} and dataset {data_features}."
        )
    if checkpoint_feature_meta.get("target_column") != dataset_feature_meta.get("target_column"):
        raise TrainingError(
            f"Target mismatch: checkpoint='{checkpoint_feature_meta.get('target_column')}' vs "
            f"dataset='{dataset_feature_meta.get('target_column')}'."
        )
    ckpt_scaler = checkpoint_feature_meta.get("scaler")
    data_scaler = dataset_feature_meta.get("scaler")
    if ckpt_scaler != data_scaler:
        raise TrainingError(
            "Preprocessing scaler metadata mismatch between checkpoint and dataset."
        )


def load_trained_model(
    checkpoint_dir: Path,
    *,
    expected_feature_metadata: dict[str, Any] | None = None,
    device: str | torch.device = "auto",
) -> tuple[nn.Module, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load a validated model checkpoint safely onto CPU or CUDA.

    Uses ``weights_only=True`` so checkpoints exported from Kaggle GPU environments
    load safely on local CPU without deserializing arbitrary Python objects.
    """
    weights_path = checkpoint_dir / "best_model.pt"
    model_cfg_path = checkpoint_dir / "model_config.yaml"
    feature_meta_path = checkpoint_dir / "feature_metadata.json"
    training_meta_path = checkpoint_dir / "training_metadata.json"

    for required in (weights_path, model_cfg_path, feature_meta_path, training_meta_path):
        if not required.is_file():
            raise TrainingError(f"Missing checkpoint artifact: '{required}'.")

    model_config = load_yaml(model_cfg_path)
    feature_metadata = json.loads(feature_meta_path.read_text(encoding="utf-8"))
    training_metadata = json.loads(training_meta_path.read_text(encoding="utf-8"))

    if expected_feature_metadata is not None:
        _validate_feature_metadata_compatibility(feature_metadata, expected_feature_metadata)

    try:
        model = build_torch_model(
            model_name=str(model_config["model"]),
            in_channels=int(model_config["in_channels"]),
            hidden_channels=int(model_config["hidden_channels"]),
            num_layers=int(model_config["num_layers"]),
            dropout=float(model_config["dropout"]),
            gat_heads=int(model_config.get("gat_heads", 4)),
            sage_aggr=str(model_config.get("sage_aggr", "mean")),
        )
    except (KeyError, ValueError, TypeError, ModelConfigurationError) as exc:
        raise TrainingError(f"Invalid model_config.yaml in '{checkpoint_dir}': {exc}") from exc

    resolved_device = select_device(device)
    try:
        state_dict = torch.load(weights_path, map_location=resolved_device, weights_only=True)
        model.load_state_dict(state_dict)
    except (OSError, RuntimeError, ValueError) as exc:
        raise TrainingError(f"Failed to load checkpoint weights '{weights_path}': {exc}") from exc

    model = model.to(resolved_device)
    model.eval()
    return model, model_config, feature_metadata, training_metadata


def load_dataset_and_metadata(
    app_config: AppConfig,
    dataset_config: DatasetConfig,
    *,
    dataset_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[Data, dict[str, Any]]:
    resolved_dataset_path = (
        dataset_path or app_config.paths.processed_dir / dataset_config.outputs.dataset_filename
    )
    resolved_metadata_path = (
        metadata_path or app_config.paths.processed_dir / dataset_config.outputs.metadata_filename
    )
    if not resolved_metadata_path.is_file():
        raise TrainingError(
            f"Feature metadata not found at '{resolved_metadata_path}'. "
            "Run Phase 05 (scripts/build_dataset.py) first."
        )

    try:
        data = load_pyg_dataset(resolved_dataset_path)
    except DatasetEngineeringError as exc:
        raise TrainingError(f"Unable to load PyG dataset: {exc}") from exc

    feature_metadata = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))
    if int(feature_metadata.get("num_features", -1)) != int(data.x.shape[1]):
        raise TrainingError(
            "Dataset tensor feature dimension does not match feature_metadata.json."
        )
    return data, feature_metadata


def _build_training_metadata(
    *,
    app_config: AppConfig,
    seed: int,
    model_config: dict[str, Any],
    parameter_count: int,
    feature_metadata: dict[str, Any],
    device: torch.device,
    best_epoch: int,
    best_val_loss: float,
    epochs_trained: int,
    duration_seconds: float,
) -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "random_seed": seed,
        "dataset_identifier": feature_metadata.get("study_area", "unknown"),
        "target_column": feature_metadata.get("target_column"),
        "dataset_split": feature_metadata.get("split"),
        "learning_setting": feature_metadata.get("learning_setting"),
        "parameter_count": parameter_count,
        "model_config": model_config,
        "training_device": str(device),
        "training_duration_seconds": round(duration_seconds, 4),
        "best_epoch": best_epoch,
        "best_val_loss_mse": best_val_loss,
        "epochs_trained": epochs_trained,
        "git_commit": _get_git_commit(app_config.project_root),
        "dependency_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }


def train_and_persist_torch_checkpoint(
    *,
    model_name: str,
    experiment_id: str,
    data: Data,
    feature_metadata: dict[str, Any],
    app_config: AppConfig,
    hidden_channels: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    early_stopping_patience: int,
    device: torch.device,
    seed: int,
    gat_heads: int = 4,
    sage_aggr: str = "mean",
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any], dict[str, Any], Path]:
    """Train a PyTorch model, persist its best validation checkpoint, and return predictions."""
    set_global_seed(seed)
    in_channels = int(data.x.shape[1])
    model = build_torch_model(
        model_name=model_name,
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
        gat_heads=gat_heads,
        sage_aggr=sage_aggr,
    )
    parameter_count = count_trainable_parameters(model)
    trained_model, history_df, best_epoch, best_val_loss, duration_sec = train_pytorch_regressor(
        model,
        data,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        patience=early_stopping_patience,
        seed=seed,
        device=device,
    )

    model_config: dict[str, Any] = {
        "model": model_name,
        "in_channels": in_channels,
        "hidden_channels": hidden_channels,
        "num_layers": num_layers,
        "dropout": dropout,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "early_stopping_patience": early_stopping_patience,
        "optimizer": "Adam",
        "loss_function": "MSELoss",
    }
    if model_name == "gat":
        model_config["gat_heads"] = gat_heads
    if model_name == "graphsage":
        model_config["sage_aggr"] = sage_aggr

    training_metadata = _build_training_metadata(
        app_config=app_config,
        seed=seed,
        model_config=model_config,
        parameter_count=parameter_count,
        feature_metadata=feature_metadata,
        device=device,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        epochs_trained=len(history_df),
        duration_seconds=duration_sec,
    )

    checkpoint_dir = app_config.paths.checkpoints_dir / model_name / experiment_id
    _save_checkpoint_bundle(
        checkpoint_dir,
        model=trained_model,
        model_config=model_config,
        feature_metadata=feature_metadata,
        training_metadata=training_metadata,
    )

    reloaded_model, _, _, _ = load_trained_model(
        checkpoint_dir,
        expected_feature_metadata=feature_metadata,
        device=str(device),
    )
    preds = predict_with_model(reloaded_model, data, device)
    return preds, history_df, model_config, training_metadata, checkpoint_dir


def _train_and_persist_torch_model(
    model_name: str,
    data: Data,
    feature_metadata: dict[str, Any],
    app_config: AppConfig,
    training_config: TrainingConfig,
    device: torch.device,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, Any], Path]:
    preds, history_df, _, training_metadata, checkpoint_dir = train_and_persist_torch_checkpoint(
        model_name=model_name,
        experiment_id=training_config.experiment_name,
        data=data,
        feature_metadata=feature_metadata,
        app_config=app_config,
        hidden_channels=training_config.hidden_channels,
        num_layers=training_config.num_layers,
        dropout=training_config.dropout,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        max_epochs=training_config.max_epochs,
        early_stopping_patience=training_config.early_stopping_patience,
        device=device,
        seed=app_config.project.random_seed,
        gat_heads=training_config.gat_heads,
        sage_aggr=training_config.sage_aggr,
    )
    return preds, history_df, training_metadata, checkpoint_dir


def run_training_experiment(
    app_config: AppConfig,
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
    *,
    dataset_path: Path | None = None,
    metadata_path: Path | None = None,
) -> TrainingExperimentResult:
    """Execute full model training, baseline comparisons, checkpointing, and artifact export."""
    device = select_device(training_config.device)
    data, feature_metadata = load_dataset_and_metadata(
        app_config,
        dataset_config,
        dataset_path=dataset_path,
        metadata_path=metadata_path,
    )

    logger.info(
        "Starting training experiment '%s' (model=%s, device=%s, seed=%d).",
        training_config.experiment_name,
        training_config.model,
        device,
        app_config.project.random_seed,
    )

    predictions_by_model: dict[str, np.ndarray] = {}
    primary_preds, history_df, primary_metadata, primary_ckpt_dir = _train_and_persist_torch_model(
        training_config.model,
        data,
        feature_metadata,
        app_config,
        training_config,
        device,
    )
    predictions_by_model[training_config.model] = primary_preds

    train_mask_np = data.train_mask.numpy()
    val_mask_np = data.val_mask.numpy()
    test_mask_np = data.test_mask.numpy()
    x_np = data.x.numpy()
    y_np = data.y.numpy().reshape(-1)

    if training_config.run_baselines:
        tabular_preds = fit_predict_tabular_baselines(
            x_train=x_np[train_mask_np],
            y_train=y_np[train_mask_np],
            x_all=x_np,
            seed=app_config.project.random_seed,
            rf_n_estimators=training_config.random_forest.n_estimators,
            rf_max_depth=training_config.random_forest.max_depth,
        )
        predictions_by_model.update(tabular_preds)

        if training_config.model != "mlp":
            mlp_preds, _, _, _ = _train_and_persist_torch_model(
                "mlp",
                data,
                feature_metadata,
                app_config,
                training_config,
                device,
            )
            predictions_by_model["mlp"] = mlp_preds

    metrics_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for model_name, preds in predictions_by_model.items():
        metrics_by_model[model_name] = evaluate_split_predictions(
            y_true=y_np,
            y_pred=preds,
            train_mask=train_mask_np,
            val_mask=val_mask_np,
            test_mask=test_mask_np,
            k_values=training_config.top_k_values,
        )

    comparison_df = build_comparison_table(metrics_by_model, split="test")

    split_labels = np.where(train_mask_np, "train", np.where(val_mask_np, "val", "test"))
    pred_rows: dict[str, Any] = {
        "node_id": data.node_ids.numpy(),
        "lon": data.pos[:, 0].numpy(),
        "lat": data.pos[:, 1].numpy(),
        "split": split_labels,
        "y_true": y_np,
    }
    for model_name, preds in predictions_by_model.items():
        pred_rows[f"y_pred_{model_name}"] = preds
    predictions_df = pd.DataFrame(pred_rows)

    exp_results_dir = ensure_directory(
        app_config.paths.results_dir / training_config.experiment_name
    )
    metrics_path = exp_results_dir / "metrics.json"
    comparison_path = exp_results_dir / "baseline_comparison.csv"
    predictions_path = exp_results_dir / "predictions.csv"
    history_path = exp_results_dir / "training_history.csv"
    exp_meta_path = exp_results_dir / "experiment_metadata.json"

    metrics_payload = {
        "experiment_name": training_config.experiment_name,
        "primary_model": training_config.model,
        "target_column": dataset_config.target_column,
        "learning_setting": feature_metadata.get("learning_setting"),
        "metrics_by_model": metrics_by_model,
    }

    try:
        metrics_path.write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        comparison_df.to_csv(comparison_path, index=False)
        predictions_df.to_csv(predictions_path, index=False)
        history_df.to_csv(history_path, index=False)
        exp_meta_path.write_text(
            json.dumps(primary_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        plot_training_curves(
            history_df,
            exp_results_dir / "training_curves.png",
            best_epoch=int(primary_metadata["best_epoch"]),
            title=f"{training_config.model.upper()} Training vs. Validation MSE",
        )
        plot_predicted_vs_actual(
            y_true=y_np[test_mask_np],
            y_pred=primary_preds[test_mask_np],
            output_path=exp_results_dir / "predicted_vs_actual.png",
            split_name="test",
            model_name=training_config.model.upper(),
        )
        plot_baseline_comparison(
            comparison_df,
            exp_results_dir / "baseline_comparison.png",
            split_name="test",
        )
    except OSError as exc:
        raise TrainingError(f"Failed to export training experiment artifacts: {exc}") from exc

    logger.info(
        "Experiment '%s' finished: best_epoch=%d, test_rmse=%.6f, test_spearman=%.4f.",
        training_config.experiment_name,
        primary_metadata["best_epoch"],
        metrics_by_model[training_config.model]["test"]["rmse"],
        metrics_by_model[training_config.model]["test"]["spearman_rho"] or 0.0,
    )
    return TrainingExperimentResult(
        experiment_name=training_config.experiment_name,
        primary_model=training_config.model,
        checkpoint_dir=primary_ckpt_dir,
        results_dir=exp_results_dir,
        history_df=history_df,
        comparison_df=comparison_df,
        predictions_df=predictions_df,
        metrics_by_model=metrics_by_model,
        training_metadata=primary_metadata,
        metrics_path=metrics_path,
        comparison_path=comparison_path,
        predictions_path=predictions_path,
        history_path=history_path,
    )


def evaluate_saved_checkpoint(
    app_config: AppConfig,
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
    *,
    checkpoint_dir: Path | None = None,
    dataset_path: Path | None = None,
    metadata_path: Path | None = None,
    device: str = "auto",
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Load a saved checkpoint without retraining, run inference, and return split metrics."""
    resolved_ckpt = checkpoint_dir or (
        app_config.paths.checkpoints_dir / training_config.model / training_config.experiment_name
    )
    data, feature_metadata = load_dataset_and_metadata(
        app_config,
        dataset_config,
        dataset_path=dataset_path,
        metadata_path=metadata_path,
    )
    resolved_device = select_device(device)
    model, model_config, _, _ = load_trained_model(
        resolved_ckpt,
        expected_feature_metadata=feature_metadata,
        device=str(resolved_device),
    )

    preds = predict_with_model(model, data, resolved_device)
    train_mask_np = data.train_mask.numpy()
    val_mask_np = data.val_mask.numpy()
    test_mask_np = data.test_mask.numpy()
    y_np = data.y.numpy().reshape(-1)

    metrics = evaluate_split_predictions(
        y_true=y_np,
        y_pred=preds,
        train_mask=train_mask_np,
        val_mask=val_mask_np,
        test_mask=test_mask_np,
        k_values=training_config.top_k_values,
    )
    split_labels = np.where(train_mask_np, "train", np.where(val_mask_np, "val", "test"))
    pred_df = pd.DataFrame(
        {
            "node_id": data.node_ids.numpy(),
            "lon": data.pos[:, 0].numpy(),
            "lat": data.pos[:, 1].numpy(),
            "split": split_labels,
            "y_true": y_np,
            f"y_pred_{model_config['model']}": preds,
        }
    )
    return metrics, pred_df
