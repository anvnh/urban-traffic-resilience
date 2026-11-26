"""Deterministic unit tests for models, training pipeline, checkpointing, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import torch

from urban_resilience.analysis import compute_node_centralities
from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataCollectionSettings,
    DataConfig,
    DatasetConfig,
    LoggingSettings,
    PathSettings,
    PreprocessingSettings,
    ProjectSettings,
    RandomForestBaselineSettings,
    StudyAreaSettings,
    TrainingConfig,
    load_training_config,
)
from urban_resilience.evaluation import (
    EvaluationError,
    compute_ranking_metrics,
    compute_regression_metrics,
    evaluate_split_predictions,
)
from urban_resilience.features import build_dataset
from urban_resilience.graph import save_structural_graph
from urban_resilience.models import (
    GCNRegressor,
    MeanPredictorBaseline,
    MLPRegressor,
    ModelConfigurationError,
)
from urban_resilience.training import (
    TrainingError,
    evaluate_saved_checkpoint,
    load_trained_model,
    predict_with_model,
    run_training_experiment,
)


def _make_synthetic_dataset_workspace(tmp_path: Path) -> tuple[AppConfig, DatasetConfig]:
    paths = PathSettings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        interim_dir=tmp_path / "data" / "interim",
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "results",
        checkpoints_dir=tmp_path / "checkpoints",
    )
    app_config = AppConfig(
        project_root=tmp_path,
        project=ProjectSettings("urban-traffic-resilience", "UrbanResilience", 42),
        paths=paths,
        logging=LoggingSettings("INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings("synthetic_grid", "Synthetic 5x5 grid", ("Grid",)),
        collection=DataCollectionSettings(
            "drive", "graphml", "raw.graphml", "meta.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig()
    dataset_config = DatasetConfig()

    grid = nx.grid_2d_graph(5, 5)
    graph = nx.convert_node_labels_to_integers(grid, first_label=100)
    graph.graph["representation"] = "undirected_structural_lcc"
    for node_id in graph.nodes():
        idx = node_id - 100
        row, col = divmod(idx, 5)
        graph.nodes[node_id]["lon"] = 108.20 + 0.002 * col
        graph.nodes[node_id]["lat"] = 16.05 + 0.002 * row
        graph.nodes[node_id]["x_proj"] = 200000.0 + 100.0 * col
        graph.nodes[node_id]["y_proj"] = 1776000.0 + 100.0 * row
        graph.nodes[node_id]["in_degree"] = graph.degree(node_id)
        graph.nodes[node_id]["out_degree"] = graph.degree(node_id)
        graph.nodes[node_id]["street_count"] = graph.degree(node_id)
    for u, v in graph.edges():
        graph[u][v]["length"] = 100.0
        graph[u][v]["has_bidirectional_edges"] = True

    save_structural_graph(graph, paths.processed_dir / data_config.preprocessing.lcc_graph_filename)
    centrality_df, _ = compute_node_centralities(graph)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    centrality_df.to_csv(
        paths.results_dir / analysis_config.outputs.node_analysis_filename, index=False
    )

    build_dataset(app_config, data_config, dataset_config, analysis_config)
    return app_config, dataset_config


def test_load_default_training_config() -> None:
    """Default training.yaml should validate and match initial architecture values."""
    cfg = load_training_config()

    assert cfg.model == "gcn"
    assert cfg.hidden_channels == 64
    assert cfg.num_layers == 2
    assert cfg.dropout == pytest.approx(0.2)
    assert cfg.learning_rate == pytest.approx(0.001)
    assert cfg.max_epochs == 200
    assert cfg.early_stopping_patience == 30
    assert cfg.top_k_values == (10, 20, 50)


def test_gcn_and_mlp_output_dimensions_and_validation() -> None:
    """GCNRegressor and MLPRegressor must output (N, 1) tensors and reject bad hyperparameters."""
    x = torch.randn(12, 8)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)

    gcn = GCNRegressor(in_channels=8, hidden_channels=16, num_layers=2, dropout=0.2)
    mlp = MLPRegressor(in_channels=8, hidden_channels=16, num_layers=3, dropout=0.1)

    assert gcn(x, edge_index).shape == (12, 1)
    assert mlp(x, edge_index).shape == (12, 1)

    with pytest.raises(ModelConfigurationError, match="num_layers"):
        GCNRegressor(in_channels=8, hidden_channels=16, num_layers=1)

    with pytest.raises(ModelConfigurationError, match="dropout"):
        MLPRegressor(in_channels=8, hidden_channels=16, num_layers=2, dropout=1.0)


def test_regression_and_ranking_metrics_handle_perfect_and_constant_predictions() -> None:
    """Evaluation metrics must compute exact values and avoid crashing on constant predictions."""
    y_true = np.array([0.0, 0.1, 0.2, 0.3, 0.8])
    y_perf = np.array([0.0, 0.1, 0.2, 0.3, 0.8])
    reg = compute_regression_metrics(y_true, y_perf)
    rank = compute_ranking_metrics(y_true, y_perf, k_values=(2, 10))

    assert reg["mae"] == pytest.approx(0.0)
    assert reg["rmse"] == pytest.approx(0.0)
    assert reg["r2"] == pytest.approx(1.0)
    assert rank["spearman_rho"] == pytest.approx(1.0)
    assert rank["precision_at_2"] == pytest.approx(1.0)
    assert "precision_at_10" not in rank  # k > n_samples skipped cleanly

    mean_baseline = MeanPredictorBaseline().fit(np.zeros((5, 2)), y_true)
    y_const = mean_baseline.predict(np.zeros((5, 2)))
    const_rank = compute_ranking_metrics(y_true, y_const, k_values=(2,))
    assert const_rank["spearman_rho"] is None
    assert const_rank["pearson_r"] is None

    with pytest.raises(EvaluationError, match="Shape mismatch"):
        evaluate_split_predictions(
            y_true,
            y_perf[:3],
            np.array([True, True, False, False, False]),
            np.array([False, False, True, False, False]),
            np.array([False, False, False, True, True]),
        )


def test_run_training_experiment_reproducible_and_checkpoint_compatible(tmp_path: Path) -> None:
    """Training must save valid checkpoints, run baselines, and reproduce inference on CPU."""
    app_config, dataset_config = _make_synthetic_dataset_workspace(tmp_path)
    training_config = TrainingConfig(
        experiment_name="smoke-exp",
        model="gcn",
        hidden_channels=16,
        num_layers=2,
        dropout=0.1,
        learning_rate=0.01,
        weight_decay=0.0,
        max_epochs=25,
        early_stopping_patience=10,
        device="cpu",
        run_baselines=True,
        top_k_values=(3,),
        random_forest=RandomForestBaselineSettings(n_estimators=20, max_depth=4),
    )

    result = run_training_experiment(app_config, dataset_config, training_config)

    assert (result.checkpoint_dir / "best_model.pt").is_file()
    assert (result.checkpoint_dir / "model_config.yaml").is_file()
    assert (result.checkpoint_dir / "feature_metadata.json").is_file()
    assert (result.checkpoint_dir / "training_metadata.json").is_file()
    assert result.metrics_path.is_file()
    assert result.comparison_path.is_file()
    assert result.predictions_path.is_file()
    assert result.history_path.is_file()
    assert (result.results_dir / "training_curves.png").is_file()
    assert (result.results_dir / "predicted_vs_actual.png").is_file()
    assert (result.results_dir / "baseline_comparison.png").is_file()

    expected_models = {"gcn", "mlp", "mean", "linear_regression", "random_forest"}
    assert set(result.metrics_by_model.keys()) == expected_models
    assert set(result.comparison_df["model"]) == expected_models

    # Evaluate saved checkpoint independently and confirm identical test RMSE
    eval_metrics, eval_preds_df = evaluate_saved_checkpoint(
        app_config,
        dataset_config,
        training_config,
        checkpoint_dir=result.checkpoint_dir,
        device="cpu",
    )
    assert eval_metrics["test"]["rmse"] == pytest.approx(
        result.metrics_by_model["gcn"]["test"]["rmse"], abs=1e-7
    )
    assert np.allclose(
        eval_preds_df["y_pred_gcn"].to_numpy(),
        result.predictions_df["y_pred_gcn"].to_numpy(),
        atol=1e-7,
    )

    # Feature mismatch check when loading checkpoint
    bad_meta = json.loads((result.checkpoint_dir / "feature_metadata.json").read_text())
    bad_meta["feature_names"] = ["tampered_feature"]
    with pytest.raises(TrainingError, match="Feature ordering mismatch"):
        load_trained_model(result.checkpoint_dir, expected_feature_metadata=bad_meta, device="cpu")

    # Deterministic repeat run with identical seed produces exact same test predictions
    training_config_2 = TrainingConfig(
        experiment_name="smoke-exp-repeat",
        model="gcn",
        hidden_channels=16,
        num_layers=2,
        dropout=0.1,
        learning_rate=0.01,
        weight_decay=0.0,
        max_epochs=25,
        early_stopping_patience=10,
        device="cpu",
        run_baselines=False,
        top_k_values=(3,),
        random_forest=RandomForestBaselineSettings(n_estimators=20, max_depth=4),
    )
    result_2 = run_training_experiment(app_config, dataset_config, training_config_2)
    assert np.allclose(
        result_2.predictions_df["y_pred_gcn"].to_numpy(),
        result.predictions_df["y_pred_gcn"].to_numpy(),
        atol=1e-7,
    )

    # Verify predict_with_model also works directly from loaded model
    model, _, _, _ = load_trained_model(result.checkpoint_dir, device="cpu")
    from urban_resilience.features import load_pyg_dataset

    data = load_pyg_dataset(
        app_config.paths.processed_dir / dataset_config.outputs.dataset_filename
    )
    direct_preds = predict_with_model(model, data, torch.device("cpu"))
    assert direct_preds.shape == (25,)
