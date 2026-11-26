"""Unit tests for Phase 07 GNN models, experiment runner, prediction export, and notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

from urban_resilience.analysis import compute_node_centralities
from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataCollectionSettings,
    DataConfig,
    DatasetConfig,
    ExperimentCandidateConfig,
    ExperimentSuiteConfig,
    LoggingSettings,
    PathSettings,
    PreprocessingSettings,
    ProjectSettings,
    RandomForestBaselineSettings,
    StudyAreaSettings,
    load_experiment_suite_config,
)
from urban_resilience.experiments import (
    ExperimentError,
    export_node_predictions,
    run_local_experiment_suite,
)
from urban_resilience.features import build_dataset
from urban_resilience.graph import save_structural_graph
from urban_resilience.models import (
    GATRegressor,
    GraphSAGERegressor,
    ModelConfigurationError,
    ResidualGCNRegressor,
    build_torch_model,
)
from urban_resilience.training import load_trained_model, train_and_persist_torch_checkpoint
from urban_resilience.utils import find_project_root


def _make_synthetic_experiment_workspace(tmp_path: Path) -> tuple[AppConfig, DatasetConfig]:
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
        study_area=StudyAreaSettings("synthetic_grid", "Synthetic 6x6 grid", ("Grid",)),
        collection=DataCollectionSettings(
            "drive", "graphml", "raw.graphml", "meta.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig()
    dataset_config = DatasetConfig()

    grid = nx.grid_2d_graph(6, 6)
    graph = nx.convert_node_labels_to_integers(grid, first_label=500)
    graph.graph["representation"] = "undirected_structural_lcc"
    for node_id in graph.nodes():
        idx = node_id - 500
        row, col = divmod(idx, 6)
        graph.nodes[node_id]["lon"] = 108.20 + 0.002 * col
        graph.nodes[node_id]["lat"] = 16.05 + 0.002 * row
        graph.nodes[node_id]["x_proj"] = 200000.0 + 100.0 * col
        graph.nodes[node_id]["y_proj"] = 1776000.0 + 100.0 * row
        graph.nodes[node_id]["in_degree"] = graph.degree(node_id)
        graph.nodes[node_id]["out_degree"] = graph.degree(node_id)
        graph.nodes[node_id]["street_count"] = graph.degree(node_id)
    for u, v in graph.edges():
        graph[u][v]["length"] = 80.0
        graph[u][v]["has_bidirectional_edges"] = True

    save_structural_graph(graph, paths.processed_dir / data_config.preprocessing.lcc_graph_filename)
    centrality_df, _ = compute_node_centralities(graph)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    centrality_df.to_csv(
        paths.results_dir / analysis_config.outputs.node_analysis_filename, index=False
    )

    build_dataset(app_config, data_config, dataset_config, analysis_config)
    return app_config, dataset_config


def test_load_default_experiment_suite_config() -> None:
    """Default configs/experiments/local_search.yaml must load and validate cleanly."""
    suite_cfg = load_experiment_suite_config()

    assert suite_cfg.suite_name == "phase07_local_search"
    assert suite_cfg.primary_metric == "spearman_rho"
    assert suite_cfg.primary_mode == "max"
    assert suite_cfg.multiseed_values == (42, 123, 2026)
    models = {c.model for c in suite_cfg.candidates}
    assert {"gcn", "graphsage", "gat", "residual_gcn", "mlp"}.issubset(models)


@pytest.mark.parametrize("model_name", ["gcn", "graphsage", "gat", "residual_gcn", "mlp"])
def test_all_model_architectures_forward_and_checkpoint_roundtrip(
    tmp_path: Path, model_name: str
) -> None:
    """Every model architecture must output (N, 1) and survive checkpoint save/load on CPU."""
    x = torch.randn(10, 6)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)

    model = build_torch_model(
        model_name=model_name,
        in_channels=6,
        hidden_channels=8,
        num_layers=3,
        dropout=0.1,
        gat_heads=2,
        sage_aggr="mean",
    )
    out = model(x, edge_index)
    assert out.shape == (10, 1)

    app_config, dataset_config = _make_synthetic_experiment_workspace(tmp_path)
    from urban_resilience.training import load_dataset_and_metadata

    data, feature_meta = load_dataset_and_metadata(app_config, dataset_config)
    preds, _, model_cfg, train_meta, ckpt_dir = train_and_persist_torch_checkpoint(
        model_name=model_name,
        experiment_id=f"unit-{model_name}",
        data=data,
        feature_metadata=feature_meta,
        app_config=app_config,
        hidden_channels=8,
        num_layers=3,
        dropout=0.1,
        learning_rate=0.01,
        weight_decay=0.0,
        max_epochs=5,
        early_stopping_patience=3,
        device=torch.device("cpu"),
        seed=42,
        gat_heads=2,
        sage_aggr="mean",
    )

    assert preds.shape == (36,)
    assert train_meta["parameter_count"] > 0
    assert model_cfg["model"] == model_name

    reloaded, _, _, _ = load_trained_model(
        ckpt_dir, expected_feature_metadata=feature_meta, device="cpu"
    )
    reloaded.eval()
    with torch.no_grad():
        reloaded_preds = reloaded(data.x, data.edge_index).numpy().reshape(-1)
    assert np.allclose(preds, reloaded_preds, atol=1e-6)


def test_invalid_gat_and_sage_arguments_raise() -> None:
    """Invalid GAT heads or GraphSAGE aggregation must raise ModelConfigurationError."""
    with pytest.raises(ModelConfigurationError, match="heads"):
        GATRegressor(in_channels=6, hidden_channels=8, num_layers=2, heads=0)
    with pytest.raises(ModelConfigurationError, match="aggregation"):
        GraphSAGERegressor(in_channels=6, hidden_channels=8, num_layers=2, aggr="median")
    res_gcn = ResidualGCNRegressor(in_channels=6, hidden_channels=8, num_layers=3, dropout=0.1)
    assert res_gcn.num_layers == 3


def test_run_local_experiment_suite_isolates_test_set_and_exports_predictions(
    tmp_path: Path,
) -> None:
    """Experiment runner must rank on validation, aggregate seeds, and export predictions."""
    app_config, dataset_config = _make_synthetic_experiment_workspace(tmp_path)
    suite_config = ExperimentSuiteConfig(
        suite_name="unit_suite",
        device="cpu",
        primary_metric="spearman_rho",
        primary_mode="max",
        tie_breaker_metric="rmse",
        tie_breaker_mode="min",
        top_n_for_multiseed=2,
        multiseed_values=(42, 123),
        baseline_models=("mean", "linear_regression", "random_forest"),
        top_k_values=(5,),
        random_forest=RandomForestBaselineSettings(n_estimators=10, max_depth=4),
        candidates=(
            ExperimentCandidateConfig(
                experiment_id="u-gcn",
                model="gcn",
                hidden_channels=8,
                num_layers=2,
                dropout=0.1,
                learning_rate=0.01,
                weight_decay=0.0,
                max_epochs=10,
                early_stopping_patience=5,
            ),
            ExperimentCandidateConfig(
                experiment_id="u-sage",
                model="graphsage",
                hidden_channels=8,
                num_layers=2,
                dropout=0.1,
                learning_rate=0.01,
                weight_decay=0.0,
                max_epochs=10,
                early_stopping_patience=5,
            ),
            ExperimentCandidateConfig(
                experiment_id="u-gat",
                model="gat",
                hidden_channels=4,
                num_layers=2,
                dropout=0.1,
                gat_heads=2,
                learning_rate=0.01,
                weight_decay=0.0,
                max_epochs=10,
                early_stopping_patience=5,
            ),
        ),
    )

    result = run_local_experiment_suite(app_config, dataset_config, suite_config, force=False)

    assert result.comparison_csv_path.is_file()
    assert result.seed_summary_csv_path.is_file()
    assert result.best_model_json_path.is_file()
    assert result.final_evaluation_json_path.is_file()
    assert result.final_comparison_csv_path.is_file()

    # Candidate comparison table must only contain validation metrics (no test leakage columns)
    assert not any(col.startswith("test_") for col in result.model_comparison_df.columns)
    assert not any(col.startswith("test_") for col in result.seed_summary_df.columns)

    # Candidate directories must not contain test evaluation files
    first_val_json = json.loads(
        (
            app_config.paths.results_dir / "experiments" / "u-gcn-s42" / "validation_metrics.json"
        ).read_text(encoding="utf-8")
    )
    assert set(first_val_json.keys()) >= {"train", "validation"}
    assert "test" not in first_val_json

    # Running again without force=True must fail cleanly to protect existing experiments
    with pytest.raises(ExperimentError, match="already exists"):
        run_local_experiment_suite(app_config, dataset_config, suite_config, force=False)

    # Operational full-graph predictions export
    pred_result = export_node_predictions(app_config, dataset_config, device="cpu")
    assert pred_result.predictions_csv_path.is_file()
    assert pred_result.metadata_path.is_file()

    pred_df = pd.read_csv(pred_result.predictions_csv_path)
    assert len(pred_df) == 36
    expected_cols = {
        "node_id",
        "tensor_index",
        "predicted_importance",
        "reference_importance",
        "predicted_rank",
        "reference_rank",
        "dataset_id",
        "experiment_id",
        "model_name",
    }
    assert expected_cols.issubset(pred_df.columns)
    assert sorted(pred_df["predicted_rank"]) == list(range(1, 37))


def test_portable_notebooks_are_valid_json_and_valid_python() -> None:
    """All three notebooks must be valid nbformat JSON with syntactically valid Python cells."""
    root = find_project_root()
    expected = [
        "01_data_exploration.ipynb",
        "02_gnn_training.ipynb",
        "03_model_evaluation.ipynb",
    ]
    for name in expected:
        nb_path = root / "notebooks" / name
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        assert code_cells, f"Notebook {name} contains no code cells"
        for cell in code_cells:
            source = "".join(cell["source"])
            ast.parse(source)
            # Ensure no hardcoded user paths or duplicated model classes
            assert "/home/" not in source
            assert "class GCN" not in source
