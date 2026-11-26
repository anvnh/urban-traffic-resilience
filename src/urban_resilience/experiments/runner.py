"""Local experiment suite orchestration, validation-only selection, and prediction export."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Data

from urban_resilience.config import (
    AppConfig,
    DatasetConfig,
    ExperimentCandidateConfig,
    ExperimentSuiteConfig,
)
from urban_resilience.evaluation import (
    build_comparison_table,
    compute_ranking_metrics,
    compute_regression_metrics,
    evaluate_split_predictions,
    plot_baseline_comparison,
    plot_predicted_vs_actual,
    plot_training_curves,
)
from urban_resilience.models import fit_predict_tabular_baselines
from urban_resilience.training import (
    TrainingError,
    load_dataset_and_metadata,
    load_trained_model,
    predict_with_model,
    select_device,
    train_and_persist_torch_checkpoint,
)
from urban_resilience.utils.paths import ensure_directory

logger = logging.getLogger(__name__)

GNN_MODELS = frozenset({"gcn", "graphsage", "gat", "residual_gcn"})


class ExperimentError(RuntimeError):
    """Raised when experiment execution, selection, or prediction export fails."""


@dataclass(frozen=True)
class ExperimentSuiteResult:
    """Outputs and selected-model artifacts from a bounded Phase 07 experiment suite."""

    suite_name: str
    selected_gnn_experiment_id: str
    selected_gnn_model: str
    selected_gnn_checkpoint_dir: Path
    best_overall_model: str
    model_comparison_df: pd.DataFrame
    seed_summary_df: pd.DataFrame
    final_test_comparison_df: pd.DataFrame
    best_model_summary: dict[str, Any]
    final_evaluation: dict[str, Any]
    comparison_csv_path: Path
    seed_summary_csv_path: Path
    best_model_json_path: Path
    final_evaluation_json_path: Path
    final_comparison_csv_path: Path


@dataclass(frozen=True)
class PredictionExportResult:
    """Outputs from operational full-graph model inference."""

    experiment_id: str
    model_name: str
    checkpoint_dir: Path
    predictions_df: pd.DataFrame
    predictions_csv_path: Path
    metadata_path: Path


def _evaluate_train_and_validation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    k_values: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Compute regression and ranking metrics strictly on train and validation masks.

    The test mask is intentionally excluded so candidate ranking cannot leak test information.
    """
    return {
        "train": {
            **compute_regression_metrics(y_true[train_mask], y_pred[train_mask]),
            **compute_ranking_metrics(y_true[train_mask], y_pred[train_mask], k_values=k_values),
        },
        "validation": {
            **compute_regression_metrics(y_true[val_mask], y_pred[val_mask]),
            **compute_ranking_metrics(y_true[val_mask], y_pred[val_mask], k_values=k_values),
        },
    }


def _metric_sort_value(value: Any, mode: str) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("inf")
    numeric = float(value)
    return -numeric if mode == "max" else numeric


def _candidate_rank_key(
    row: dict[str, Any],
    primary_metric: str,
    primary_mode: str,
    tie_metric: str,
    tie_mode: str,
) -> tuple[float, float, str]:
    return (
        _metric_sort_value(row.get(primary_metric), primary_mode),
        _metric_sort_value(row.get(tie_metric), tie_mode),
        str(row.get("config_id", row.get("model", ""))),
    )


def _run_neural_candidate(
    candidate: ExperimentCandidateConfig,
    *,
    run_id: str,
    seed: int,
    data: Data,
    feature_metadata: dict[str, Any],
    app_config: AppConfig,
    suite_config: ExperimentSuiteConfig,
    device: torch.device,
    experiments_root: Path,
    force: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    exp_dir = experiments_root / run_id
    ckpt_dir = app_config.paths.checkpoints_dir / candidate.model / run_id
    if not force and (exp_dir.exists() or ckpt_dir.exists()):
        raise ExperimentError(
            f"Experiment '{run_id}' already exists ('{exp_dir}' or '{ckpt_dir}'). "
            "Pass force=True to overwrite or choose a new experiment suite."
        )

    y_np = data.y.numpy().reshape(-1)
    train_mask_np = data.train_mask.numpy()
    val_mask_np = data.val_mask.numpy()

    preds, history_df, model_config, training_metadata, saved_ckpt_dir = (
        train_and_persist_torch_checkpoint(
            model_name=candidate.model,
            experiment_id=run_id,
            data=data,
            feature_metadata=feature_metadata,
            app_config=app_config,
            hidden_channels=candidate.hidden_channels,
            num_layers=candidate.num_layers,
            dropout=candidate.dropout,
            learning_rate=candidate.learning_rate,
            weight_decay=candidate.weight_decay,
            max_epochs=candidate.max_epochs,
            early_stopping_patience=candidate.early_stopping_patience,
            device=device,
            seed=seed,
            gat_heads=candidate.gat_heads,
            sage_aggr=candidate.sage_aggr,
        )
    )

    tv_metrics = _evaluate_train_and_validation(
        y_true=y_np,
        y_pred=preds,
        train_mask=train_mask_np,
        val_mask=val_mask_np,
        k_values=suite_config.top_k_values,
    )

    ensure_directory(exp_dir)
    plots_dir = ensure_directory(exp_dir / "plots")
    (exp_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment_id": run_id,
                "config_id": candidate.experiment_id,
                "stage": candidate.stage,
                "seed": seed,
                "notes": candidate.notes,
                "model_config": model_config,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (exp_dir / "metadata.json").write_text(
        json.dumps(training_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    history_df.to_csv(exp_dir / "training_history.csv", index=False)
    (exp_dir / "validation_metrics.json").write_text(
        json.dumps(
            {
                "experiment_id": run_id,
                "config_id": candidate.experiment_id,
                "model": candidate.model,
                "seed": seed,
                "train": tv_metrics["train"],
                "validation": tv_metrics["validation"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    plot_training_curves(
        history_df,
        plots_dir / "training_curves.png",
        best_epoch=int(training_metadata["best_epoch"]),
        title=f"{run_id} ({candidate.model.upper()}) Train vs. Validation MSE",
    )

    val_m = tv_metrics["validation"]
    record: dict[str, Any] = {
        "experiment_id": run_id,
        "config_id": candidate.experiment_id,
        "stage": candidate.stage,
        "model": candidate.model,
        "is_gnn": candidate.model in GNN_MODELS,
        "seed": seed,
        "hidden_channels": candidate.hidden_channels,
        "num_layers": candidate.num_layers,
        "dropout": candidate.dropout,
        "learning_rate": candidate.learning_rate,
        "weight_decay": candidate.weight_decay,
        "max_epochs": candidate.max_epochs,
        "gat_heads": candidate.gat_heads if candidate.model == "gat" else None,
        "sage_aggr": candidate.sage_aggr if candidate.model == "graphsage" else None,
        "parameter_count": training_metadata["parameter_count"],
        "best_epoch": training_metadata["best_epoch"],
        "epochs_trained": training_metadata["epochs_trained"],
        "training_duration_seconds": training_metadata["training_duration_seconds"],
        "checkpoint_dir": str(saved_ckpt_dir.relative_to(app_config.project_root)),
        "val_mae": val_m["mae"],
        "val_mse": val_m["mse"],
        "val_rmse": val_m["rmse"],
        "val_r2": val_m["r2"],
        "val_spearman_rho": val_m["spearman_rho"],
        "val_pearson_r": val_m["pearson_r"],
        "val_precision_at_10": val_m.get("precision_at_10"),
        "val_precision_at_20": val_m.get("precision_at_20"),
        "val_precision_at_50": val_m.get("precision_at_50"),
        "spearman_rho": val_m["spearman_rho"],
        "rmse": val_m["rmse"],
    }
    return record, tv_metrics


def _build_seed_summary(
    run_records: list[dict[str, Any]],
    suite_config: ExperimentSuiteConfig,
) -> pd.DataFrame:
    df = pd.DataFrame(run_records)
    multiseed_configs = df[df["seed"].isin(suite_config.multiseed_values)]
    grouped_rows: list[dict[str, Any]] = []

    metric_cols = [
        "val_mae",
        "val_mse",
        "val_rmse",
        "val_r2",
        "val_spearman_rho",
        "val_pearson_r",
        "val_precision_at_10",
        "val_precision_at_20",
        "val_precision_at_50",
        "training_duration_seconds",
    ]
    for config_id, group in multiseed_configs.groupby("config_id", sort=False):
        if len(group) < len(suite_config.multiseed_values):
            continue
        first = group.iloc[0]
        row: dict[str, Any] = {
            "config_id": config_id,
            "model": first["model"],
            "is_gnn": bool(first["is_gnn"]),
            "seed_count": int(len(group)),
            "seeds": ",".join(str(int(s)) for s in group["seed"].tolist()),
            "parameter_count": first["parameter_count"],
        }
        for col in metric_cols:
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            if vals.empty:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
            else:
                row[f"{col}_mean"] = float(vals.mean())
                row[f"{col}_std"] = float(vals.std(ddof=0))
        row["spearman_rho"] = row.get("val_spearman_rho_mean")
        row["rmse"] = row.get("val_rmse_mean")
        grouped_rows.append(row)

    summary_df = pd.DataFrame(grouped_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            by=["val_spearman_rho_mean", "val_rmse_mean"],
            ascending=[False, True],
            na_position="last",
        ).reset_index(drop=True)
    return summary_df


def _select_representative_seed_run(
    group_df: pd.DataFrame,
    primary_metric: str,
    primary_mode: str,
    tie_metric: str,
    tie_mode: str,
) -> pd.Series:
    """Select the median-performing seed run deterministically (never cherry-picking best seed)."""
    val_col = f"val_{primary_metric}"
    tie_col = f"val_{tie_metric}"
    ordered = group_df.sort_values(
        by=[val_col, tie_col, "seed"],
        ascending=[primary_mode == "min", tie_mode == "min", True],
    ).reset_index(drop=True)
    median_idx = len(ordered) // 2
    return ordered.iloc[median_idx]


def run_local_experiment_suite(
    app_config: AppConfig,
    dataset_config: DatasetConfig,
    suite_config: ExperimentSuiteConfig,
    *,
    dataset_path: Path | None = None,
    metadata_path: Path | None = None,
    force: bool = False,
) -> ExperimentSuiteResult:
    """Execute bounded local experiments, multi-seed checks, selection, and final test evaluation.

    All architecture/hyperparameter comparisons and multi-seed rankings use strictly
    ``validation`` metrics. The ``test`` set is evaluated only once after freezing the
    selected GNN configuration. Historical Phase 06 ``experiment-001`` artifacts are preserved.
    """
    device = select_device(suite_config.device)
    data, feature_metadata = load_dataset_and_metadata(
        app_config,
        dataset_config,
        dataset_path=dataset_path,
        metadata_path=metadata_path,
    )

    results_root = app_config.paths.results_dir
    experiments_root = ensure_directory(results_root / "experiments")
    evaluation_root = ensure_directory(results_root / "evaluation")
    evaluation_plots_root = ensure_directory(evaluation_root / "plots")

    base_seed = app_config.project.random_seed
    y_np = data.y.numpy().reshape(-1)
    x_np = data.x.numpy()
    train_mask_np = data.train_mask.numpy()
    val_mask_np = data.val_mask.numpy()
    test_mask_np = data.test_mask.numpy()

    all_runs: list[dict[str, Any]] = []
    candidate_by_id: dict[str, ExperimentCandidateConfig] = {
        c.experiment_id: c for c in suite_config.candidates
    }

    logger.info(
        "Stage 1/2: Running %d bounded local neural candidates on device=%s (seed=%d).",
        len(suite_config.candidates),
        device,
        base_seed,
    )
    for candidate in suite_config.candidates:
        run_id = f"{candidate.experiment_id}-s{base_seed}"
        record, _ = _run_neural_candidate(
            candidate,
            run_id=run_id,
            seed=base_seed,
            data=data,
            feature_metadata=feature_metadata,
            app_config=app_config,
            suite_config=suite_config,
            device=device,
            experiments_root=experiments_root,
            force=force,
        )
        all_runs.append(record)

    # Identify top-N neural candidates by declared validation selection criteria
    ranked_stage1 = sorted(
        all_runs,
        key=lambda row: _candidate_rank_key(
            row,
            suite_config.primary_metric,
            suite_config.primary_mode,
            suite_config.tie_breaker_metric,
            suite_config.tie_breaker_mode,
        ),
    )
    multiseed_config_ids: list[str] = []
    for row in ranked_stage1:
        cid = str(row["config_id"])
        if cid not in multiseed_config_ids:
            multiseed_config_ids.append(cid)
        if len(multiseed_config_ids) >= suite_config.top_n_for_multiseed:
            break

    # Ensure best converged reference GCN is included in multi-seed comparison
    best_gcn = next((row for row in ranked_stage1 if row["model"] == "gcn"), None)
    if best_gcn is not None and str(best_gcn["config_id"]) not in multiseed_config_ids:
        multiseed_config_ids.append(str(best_gcn["config_id"]))

    logger.info(
        "Stage 3: Running multi-seed verification (%s) for validation-selected candidates: %s.",
        list(suite_config.multiseed_values),
        multiseed_config_ids,
    )
    for cid in multiseed_config_ids:
        candidate = candidate_by_id[cid]
        for seed in suite_config.multiseed_values:
            if seed == base_seed:
                continue
            run_id = f"{candidate.experiment_id}-s{seed}"
            record, _ = _run_neural_candidate(
                candidate,
                run_id=run_id,
                seed=seed,
                data=data,
                feature_metadata=feature_metadata,
                app_config=app_config,
                suite_config=suite_config,
                device=device,
                experiments_root=experiments_root,
                force=force,
            )
            all_runs.append(record)

    # Evaluate conventional tabular baselines strictly on validation split across same seeds
    for seed in suite_config.multiseed_values:
        tabular_preds = fit_predict_tabular_baselines(
            x_train=x_np[train_mask_np],
            y_train=y_np[train_mask_np],
            x_all=x_np,
            seed=seed,
            rf_n_estimators=suite_config.random_forest.n_estimators,
            rf_max_depth=suite_config.random_forest.max_depth,
        )
        for baseline_name in suite_config.baseline_models:
            if baseline_name not in tabular_preds:
                raise ExperimentError(f"Unsupported baseline model '{baseline_name}'.")
            tv_metrics = _evaluate_train_and_validation(
                y_true=y_np,
                y_pred=tabular_preds[baseline_name],
                train_mask=train_mask_np,
                val_mask=val_mask_np,
                k_values=suite_config.top_k_values,
            )
            val_m = tv_metrics["validation"]
            all_runs.append(
                {
                    "experiment_id": f"baseline-{baseline_name}-s{seed}",
                    "config_id": f"baseline-{baseline_name}",
                    "stage": "baseline",
                    "model": baseline_name,
                    "is_gnn": False,
                    "seed": seed,
                    "hidden_channels": None,
                    "num_layers": None,
                    "dropout": None,
                    "learning_rate": None,
                    "weight_decay": None,
                    "max_epochs": None,
                    "gat_heads": None,
                    "sage_aggr": None,
                    "parameter_count": None,
                    "best_epoch": None,
                    "epochs_trained": None,
                    "training_duration_seconds": None,
                    "checkpoint_dir": None,
                    "val_mae": val_m["mae"],
                    "val_mse": val_m["mse"],
                    "val_rmse": val_m["rmse"],
                    "val_r2": val_m["r2"],
                    "val_spearman_rho": val_m["spearman_rho"],
                    "val_pearson_r": val_m["pearson_r"],
                    "val_precision_at_10": val_m.get("precision_at_10"),
                    "val_precision_at_20": val_m.get("precision_at_20"),
                    "val_precision_at_50": val_m.get("precision_at_50"),
                    "spearman_rho": val_m["spearman_rho"],
                    "rmse": val_m["rmse"],
                }
            )

    comparison_df = pd.DataFrame(all_runs).drop(columns=["spearman_rho", "rmse"])
    comparison_df = comparison_df.sort_values(
        by=["val_spearman_rho", "val_rmse"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)

    seed_summary_df = _build_seed_summary(all_runs, suite_config)
    gnn_summary_df = seed_summary_df[seed_summary_df["is_gnn"]].reset_index(drop=True)
    if gnn_summary_df.empty:
        raise ExperimentError("No multi-seed GNN summary available for model selection.")

    best_gnn_summary_row = gnn_summary_df.iloc[0]
    best_gnn_config_id = str(best_gnn_summary_row["config_id"])
    runs_df = pd.DataFrame(all_runs)
    gnn_seed_runs = runs_df[
        (runs_df["config_id"] == best_gnn_config_id)
        & (runs_df["seed"].isin(suite_config.multiseed_values))
    ]
    representative_run = _select_representative_seed_run(
        gnn_seed_runs,
        suite_config.primary_metric,
        suite_config.primary_mode,
        suite_config.tie_breaker_metric,
        suite_config.tie_breaker_mode,
    )
    selected_gnn_exp_id = str(representative_run["experiment_id"])
    selected_gnn_model = str(representative_run["model"])
    selected_gnn_ckpt_dir = app_config.project_root / str(representative_run["checkpoint_dir"])

    best_overall_row = seed_summary_df.iloc[0]
    best_overall_model = str(best_overall_row["model"])

    best_model_summary: dict[str, Any] = {
        "suite_name": suite_config.suite_name,
        "selected_at_utc": datetime.now(UTC).isoformat(),
        "selection_protocol": {
            "primary_metric": f"validation_{suite_config.primary_metric}",
            "primary_mode": suite_config.primary_mode,
            "tie_breaker_metric": f"validation_{suite_config.tie_breaker_metric}",
            "tie_breaker_mode": suite_config.tie_breaker_mode,
            "multiseed_values": list(suite_config.multiseed_values),
            "representative_seed_rule": "median_validation_seed",
            "test_set_isolated_during_selection": True,
        },
        "selected_gnn": {
            "config_id": best_gnn_config_id,
            "experiment_id": selected_gnn_exp_id,
            "model": selected_gnn_model,
            "representative_seed": int(representative_run["seed"]),
            "checkpoint_dir": str(representative_run["checkpoint_dir"]),
            "parameter_count": int(representative_run["parameter_count"]),
            "val_spearman_rho_mean": float(best_gnn_summary_row["val_spearman_rho_mean"]),
            "val_spearman_rho_std": float(best_gnn_summary_row["val_spearman_rho_std"]),
            "val_rmse_mean": float(best_gnn_summary_row["val_rmse_mean"]),
            "val_rmse_std": float(best_gnn_summary_row["val_rmse_std"]),
        },
        "best_overall_by_validation": {
            "config_id": str(best_overall_row["config_id"]),
            "model": best_overall_model,
            "is_gnn": bool(best_overall_row["is_gnn"]),
            "val_spearman_rho_mean": (
                None
                if pd.isna(best_overall_row["val_spearman_rho_mean"])
                else float(best_overall_row["val_spearman_rho_mean"])
            ),
            "val_rmse_mean": float(best_overall_row["val_rmse_mean"]),
        },
        "phase06_historical_note": (
            "Phase 06 reference experiment 'experiment-001' is preserved untouched. Because its "
            "test metrics were reported during Phase 06, Phase 07 ranked all candidates strictly "
            "on validation metrics before performing one final test evaluation."
        ),
    }

    comparison_csv_path = experiments_root / "model_comparison.csv"
    seed_summary_csv_path = experiments_root / "seed_summary.csv"
    experiment_summary_json_path = experiments_root / "experiment_summary.json"
    best_model_json_path = experiments_root / "best_model.json"

    clean_seed_summary_df = seed_summary_df.drop(columns=["spearman_rho", "rmse"])
    comparison_df.to_csv(comparison_csv_path, index=False)
    clean_seed_summary_df.to_csv(seed_summary_csv_path, index=False)
    best_model_json_path.write_text(
        json.dumps(best_model_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    experiment_summary_json_path.write_text(
        json.dumps(
            {
                "suite_name": suite_config.suite_name,
                "dataset_identifier": feature_metadata.get("study_area"),
                "learning_setting": feature_metadata.get("learning_setting"),
                "candidate_count": len(suite_config.candidates),
                "total_validation_runs": len(comparison_df),
                "multiseed_configs": multiseed_config_ids,
                "best_model": best_model_summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Stage 4: Final one-time test evaluation of frozen selected models + baselines
    logger.info(
        "Stage 4: Evaluating frozen selected GNN '%s' (%s) and baselines on holdout test set.",
        selected_gnn_exp_id,
        selected_gnn_model,
    )
    final_metrics_by_model: dict[str, dict[str, dict[str, Any]]] = {}
    selected_model_obj, _, _, _ = load_trained_model(
        selected_gnn_ckpt_dir,
        expected_feature_metadata=feature_metadata,
        device=str(device),
    )
    selected_preds = predict_with_model(selected_model_obj, data, device)
    selected_label = f"{selected_gnn_model} ({selected_gnn_exp_id})"
    final_metrics_by_model[selected_label] = evaluate_split_predictions(
        y_true=y_np,
        y_pred=selected_preds,
        train_mask=train_mask_np,
        val_mask=val_mask_np,
        test_mask=test_mask_np,
        k_values=suite_config.top_k_values,
    )

    # Include converged reference GCN and Phase 07 MLP checkpoint for fair comparison
    if best_gcn is not None and str(best_gcn["config_id"]) != best_gnn_config_id:
        ref_gcn_ckpt = app_config.project_root / str(best_gcn["checkpoint_dir"])
        ref_gcn_model, _, _, _ = load_trained_model(
            ref_gcn_ckpt, expected_feature_metadata=feature_metadata, device=str(device)
        )
        ref_gcn_preds = predict_with_model(ref_gcn_model, data, device)
        final_metrics_by_model[f"gcn_converged ({best_gcn['experiment_id']})"] = (
            evaluate_split_predictions(
                y_true=y_np,
                y_pred=ref_gcn_preds,
                train_mask=train_mask_np,
                val_mask=val_mask_np,
                test_mask=test_mask_np,
                k_values=suite_config.top_k_values,
            )
        )

    mlp_row = next((row for row in ranked_stage1 if row["model"] == "mlp"), None)
    if mlp_row is not None:
        mlp_ckpt = app_config.project_root / str(mlp_row["checkpoint_dir"])
        mlp_model, _, _, _ = load_trained_model(
            mlp_ckpt, expected_feature_metadata=feature_metadata, device=str(device)
        )
        mlp_preds = predict_with_model(mlp_model, data, device)
        final_metrics_by_model["mlp"] = evaluate_split_predictions(
            y_true=y_np,
            y_pred=mlp_preds,
            train_mask=train_mask_np,
            val_mask=val_mask_np,
            test_mask=test_mask_np,
            k_values=suite_config.top_k_values,
        )

    tabular_final = fit_predict_tabular_baselines(
        x_train=x_np[train_mask_np],
        y_train=y_np[train_mask_np],
        x_all=x_np,
        seed=base_seed,
        rf_n_estimators=suite_config.random_forest.n_estimators,
        rf_max_depth=suite_config.random_forest.max_depth,
    )
    for baseline_name in suite_config.baseline_models:
        final_metrics_by_model[baseline_name] = evaluate_split_predictions(
            y_true=y_np,
            y_pred=tabular_final[baseline_name],
            train_mask=train_mask_np,
            val_mask=val_mask_np,
            test_mask=test_mask_np,
            k_values=suite_config.top_k_values,
        )

    final_test_df = build_comparison_table(final_metrics_by_model, split="test")
    final_eval_payload = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "selected_gnn": best_model_summary["selected_gnn"],
        "learning_setting": feature_metadata.get("learning_setting"),
        "contamination_disclosure": best_model_summary["phase06_historical_note"],
        "final_metrics_by_model": final_metrics_by_model,
    }

    final_eval_json_path = evaluation_root / "final_evaluation.json"
    final_comparison_csv_path = evaluation_root / "final_test_comparison.csv"
    final_eval_json_path.write_text(
        json.dumps(final_eval_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    final_test_df.to_csv(final_comparison_csv_path, index=False)

    plot_predicted_vs_actual(
        y_true=y_np[test_mask_np],
        y_pred=selected_preds[test_mask_np],
        output_path=evaluation_plots_root / "predicted_vs_actual.png",
        split_name="test",
        model_name=selected_label,
    )
    plot_baseline_comparison(
        final_test_df,
        evaluation_plots_root / "baseline_comparison.png",
        split_name="test",
    )

    return ExperimentSuiteResult(
        suite_name=suite_config.suite_name,
        selected_gnn_experiment_id=selected_gnn_exp_id,
        selected_gnn_model=selected_gnn_model,
        selected_gnn_checkpoint_dir=selected_gnn_ckpt_dir,
        best_overall_model=best_overall_model,
        model_comparison_df=comparison_df,
        seed_summary_df=clean_seed_summary_df,
        final_test_comparison_df=final_test_df,
        best_model_summary=best_model_summary,
        final_evaluation=final_eval_payload,
        comparison_csv_path=comparison_csv_path,
        seed_summary_csv_path=seed_summary_csv_path,
        best_model_json_path=best_model_json_path,
        final_evaluation_json_path=final_eval_json_path,
        final_comparison_csv_path=final_comparison_csv_path,
    )


def export_node_predictions(
    app_config: AppConfig,
    dataset_config: DatasetConfig,
    *,
    checkpoint_dir: Path | None = None,
    best_model_json_path: Path | None = None,
    device: str = "cpu",
    output_dir: Path | None = None,
) -> PredictionExportResult:
    """Run local CPU inference with the selected checkpoint and export mapped node predictions."""
    resolved_best_json = (
        best_model_json_path or app_config.paths.results_dir / "experiments" / "best_model.json"
    )
    experiment_id = "manual-checkpoint"
    if checkpoint_dir is None:
        if not resolved_best_json.is_file():
            raise ExperimentError(
                f"Neither --checkpoint-dir nor '{resolved_best_json}' exists. "
                "Run scripts/run_experiments.py first."
            )
        best_payload = json.loads(resolved_best_json.read_text(encoding="utf-8"))
        selected_gnn = best_payload["selected_gnn"]
        resolved_ckpt_dir = app_config.project_root / str(selected_gnn["checkpoint_dir"])
        experiment_id = str(selected_gnn["experiment_id"])
    else:
        resolved_ckpt_dir = checkpoint_dir
        experiment_id = resolved_ckpt_dir.name

    try:
        data, feature_metadata = load_dataset_and_metadata(app_config, dataset_config)
        resolved_device = select_device(device)
        model, model_config, _, training_metadata = load_trained_model(
            resolved_ckpt_dir,
            expected_feature_metadata=feature_metadata,
            device=str(resolved_device),
        )
    except TrainingError as exc:
        raise ExperimentError(f"Failed to prepare checkpoint inference: {exc}") from exc

    preds = predict_with_model(model, data, resolved_device)
    y_true = data.y.numpy().reshape(-1)
    node_ids = data.node_ids.numpy()
    num_nodes = len(node_ids)

    train_mask = data.train_mask.numpy()
    val_mask = data.val_mask.numpy()
    split_labels = np.where(train_mask, "train", np.where(val_mask, "val", "test"))

    pred_df = pd.DataFrame(
        {
            "node_id": node_ids,
            "tensor_index": np.arange(num_nodes, dtype=np.int64),
            "lon": data.pos[:, 0].numpy(),
            "lat": data.pos[:, 1].numpy(),
            "split": split_labels,
            "predicted_importance": preds,
            "reference_importance": y_true,
        }
    )

    # Deterministic 1-based ranking (descending importance, tie-broken by ascending node_id)
    pred_order = pred_df.sort_values(
        by=["predicted_importance", "node_id"], ascending=[False, True], kind="mergesort"
    ).index
    ref_order = pred_df.sort_values(
        by=["reference_importance", "node_id"], ascending=[False, True], kind="mergesort"
    ).index
    pred_ranks = np.empty(num_nodes, dtype=np.int64)
    ref_ranks = np.empty(num_nodes, dtype=np.int64)
    pred_ranks[pred_order] = np.arange(1, num_nodes + 1)
    ref_ranks[ref_order] = np.arange(1, num_nodes + 1)

    pred_df["predicted_rank"] = pred_ranks
    pred_df["reference_rank"] = ref_ranks
    pred_df["dataset_id"] = str(feature_metadata.get("study_area", "unknown"))
    pred_df["experiment_id"] = experiment_id
    pred_df["model_name"] = str(model_config["model"])

    target_dir = ensure_directory(output_dir or (app_config.paths.results_dir / "predictions"))
    predictions_csv_path = target_dir / "node_predictions.csv"
    metadata_path = target_dir / "prediction_metadata.json"

    pred_df.to_csv(predictions_csv_path, index=False)
    pred_meta = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_id": feature_metadata.get("study_area"),
        "experiment_id": experiment_id,
        "model_name": model_config["model"],
        "checkpoint_dir": str(resolved_ckpt_dir.relative_to(app_config.project_root))
        if resolved_ckpt_dir.is_relative_to(app_config.project_root)
        else str(resolved_ckpt_dir),
        "inference_device": str(resolved_device),
        "node_count": num_nodes,
        "learning_setting": feature_metadata.get("learning_setting"),
        "training_seed": training_metadata.get("random_seed"),
        "operational_caveat": (
            "Full-graph predictions include training, validation, and test nodes for downstream "
            "resilience simulation; held-out evaluation metrics must be read from test_mask only."
        ),
    }
    metadata_path.write_text(json.dumps(pred_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Exported %d node predictions (%s / %s) to '%s'.",
        num_nodes,
        model_config["model"],
        experiment_id,
        predictions_csv_path,
    )
    return PredictionExportResult(
        experiment_id=experiment_id,
        model_name=str(model_config["model"]),
        checkpoint_dir=resolved_ckpt_dir,
        predictions_df=pred_df,
        predictions_csv_path=predictions_csv_path,
        metadata_path=metadata_path,
    )
