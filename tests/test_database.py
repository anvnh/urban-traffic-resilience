"""Deterministic unit tests for SQLite persistence, parameterized queries, and idempotency."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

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
    SimulationConfig,
    StudyAreaSettings,
)
from urban_resilience.database import (
    DatabaseError,
    DatabaseRepository,
    initialize_database,
    sync_artifacts_to_database,
)


def test_initialize_database_and_parameterized_queries(tmp_path: Path) -> None:
    """Database must enforce foreign keys and handle injection-like strings safely."""
    db_path = tmp_path / "test.sqlite"
    initialize_database(db_path)
    repo = DatabaseRepository(db_path)

    evil_id = "da_nang'; DROP TABLE datasets; --"
    repo.upsert_dataset(
        dataset_id=evil_id,
        description="Injection safety test",
        places=["Hai Chau"],
        network_type="drive",
        retrieved_at_utc="2026-11-27T00:00:00+00:00",
        geographic_crs="epsg:4326",
        projected_crs="EPSG:32649",
        raw_graph_path="data/raw/road_network.graphml",
        processed_graph_path="data/processed/road_network_lcc.graphml",
        metadata={"ok": True},
    )

    datasets = repo.list_datasets()
    assert len(datasets) == 1
    assert datasets[0]["dataset_id"] == evil_id

    with pytest.raises(DatabaseError, match="non-empty string"):
        repo.upsert_dataset(
            dataset_id="   ",
            description="bad",
            places=["A"],
            network_type="drive",
            retrieved_at_utc=None,
            geographic_crs="epsg:4326",
            projected_crs="EPSG:32649",
            raw_graph_path="a",
            processed_graph_path="b",
            metadata={},
        )

    # Foreign-key constraint must reject orphaned node_analysis inserts
    with pytest.raises(sqlite3.IntegrityError):
        repo.replace_node_analysis(
            "nonexistent_dataset",
            pd.DataFrame(
                [
                    {
                        "node_id": 1,
                        "lon": 108.2,
                        "lat": 16.05,
                        "degree": 2,
                        "community_id": 0,
                        "importance_rank": 1,
                    }
                ]
            ),
        )


def test_sync_artifacts_to_database_is_idempotent(tmp_path: Path) -> None:
    """Re-running artifact synchronization must update cleanly with zero duplicate rows."""
    paths = PathSettings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        interim_dir=tmp_path / "data" / "interim",
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "results",
        checkpoints_dir=tmp_path / "checkpoints",
        database_path=tmp_path / "data" / "test_resilience.sqlite",
    )
    for d in (paths.raw_dir, paths.processed_dir, paths.results_dir):
        d.mkdir(parents=True, exist_ok=True)

    app_config = AppConfig(
        project_root=tmp_path,
        project=ProjectSettings("urban-traffic-resilience", "UrbanResilience", 42),
        paths=paths,
        logging=LoggingSettings("INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings("synthetic_area", "Synthetic", ("Zone A",)),
        collection=DataCollectionSettings(
            "drive", "graphml", "raw.graphml", "meta.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig()
    dataset_config = DatasetConfig()
    simulation_config = SimulationConfig()

    (paths.raw_dir / "meta.json").write_text(
        json.dumps(
            {
                "retrieved_at_utc": "2026-11-27T00:00:00+00:00",
                "artifacts": {"graphml": "data/raw/raw.graphml"},
            }
        ),
        encoding="utf-8",
    )
    (paths.processed_dir / "preprocessing_summary.json").write_text(
        json.dumps(
            {
                "coordinate_systems": {
                    "geographic_crs": "epsg:4326",
                    "projected_crs": "EPSG:32649",
                },
                "artifacts": {"lcc_graph": "data/processed/road_network_lcc.graphml"},
            }
        ),
        encoding="utf-8",
    )
    (paths.results_dir / "network_statistics.json").write_text(
        json.dumps(
            {
                "graph_statistics": {
                    "representation": "undirected_structural_lcc",
                    "node_count": 2,
                    "edge_count": 1,
                    "average_degree": 1.0,
                    "density": 1.0,
                    "connected_component_count": 1,
                    "largest_component_size": 2,
                    "average_clustering": 0.0,
                    "transitivity": 0.0,
                    "articulation_point_count": 0,
                    "total_edge_length_m": 100.0,
                    "mean_edge_length_m": 100.0,
                    "lcc_average_shortest_path_length_hops": 1.0,
                    "lcc_average_shortest_path_length_weighted_m": 100.0,
                }
            }
        ),
        encoding="utf-8",
    )
    (paths.results_dir / "community_summary.json").write_text(
        json.dumps({"community_count": 1, "modularity": 0.0}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "node_id": 101,
                "lon": 108.21,
                "lat": 16.05,
                "x_proj": 200000.0,
                "y_proj": 1776000.0,
                "degree": 1,
                "in_degree": 1,
                "out_degree": 1,
                "street_count": 1,
                "highway": None,
                "local_clustering": 0.0,
                "degree_centrality": 1.0,
                "betweenness_centrality": 0.0,
                "betweenness_centrality_weighted": 0.0,
                "closeness_centrality": 1.0,
                "closeness_centrality_weighted": 0.01,
                "is_articulation_point": False,
                "community_id": 0,
                "importance_rank": 1,
            },
            {
                "node_id": 102,
                "lon": 108.22,
                "lat": 16.05,
                "x_proj": 200100.0,
                "y_proj": 1776000.0,
                "degree": 1,
                "in_degree": 1,
                "out_degree": 1,
                "street_count": 1,
                "highway": None,
                "local_clustering": 0.0,
                "degree_centrality": 1.0,
                "betweenness_centrality": 0.0,
                "betweenness_centrality_weighted": 0.0,
                "closeness_centrality": 1.0,
                "closeness_centrality_weighted": 0.01,
                "is_articulation_point": False,
                "community_id": 0,
                "importance_rank": 2,
            },
        ]
    ).to_csv(paths.results_dir / "node_analysis.csv", index=False)

    exp_dir = paths.results_dir / "experiments"
    eval_dir = paths.results_dir / "evaluation"
    pred_dir = paths.results_dir / "predictions"
    sim_dir = paths.results_dir / "simulation"
    for d in (exp_dir, eval_dir, pred_dir, sim_dir):
        d.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "experiment_id": "exp-sage-s42",
                "config_id": "exp-sage",
                "stage": "architecture",
                "model": "graphsage",
                "is_gnn": True,
                "seed": 42,
                "parameter_count": 100,
                "best_epoch": 10,
                "epochs_trained": 10,
                "training_duration_seconds": 0.2,
                "checkpoint_dir": "checkpoints/graphsage/exp-sage-s42",
                "val_mae": 0.01,
                "val_rmse": 0.02,
                "val_r2": 0.5,
                "val_spearman_rho": 0.8,
                "val_pearson_r": 0.8,
                "val_precision_at_20": 0.5,
            }
        ]
    ).to_csv(exp_dir / "model_comparison.csv", index=False)
    (exp_dir / "best_model.json").write_text(
        json.dumps({"selected_gnn": {"experiment_id": "exp-sage-s42"}}), encoding="utf-8"
    )
    (eval_dir / "final_evaluation.json").write_text(
        json.dumps(
            {
                "final_metrics_by_model": {
                    "graphsage (exp-sage-s42)": {
                        "test": {"mae": 0.01, "rmse": 0.02, "r2": 0.6, "spearman_rho": 0.85}
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "node_id": 101,
                "tensor_index": 0,
                "model_name": "graphsage",
                "split": "train",
                "predicted_importance": 0.5,
                "reference_importance": 0.0,
                "predicted_rank": 1,
                "reference_rank": 1,
            },
            {
                "node_id": 102,
                "tensor_index": 1,
                "model_name": "graphsage",
                "split": "test",
                "predicted_importance": 0.1,
                "reference_importance": 0.0,
                "predicted_rank": 2,
                "reference_rank": 2,
            },
        ]
    ).to_csv(pred_dir / "node_predictions.csv", index=False)
    (pred_dir / "prediction_metadata.json").write_text(
        json.dumps({"experiment_id": "exp-sage-s42"}), encoding="utf-8"
    )

    pd.DataFrame(
        [
            {
                "strategy": "random",
                "ranking_type": "random",
                "removed_fraction": 0.0,
                "run_count": 2,
                "removed_count_mean": 0.0,
                "remaining_nodes_mean": 2.0,
                "remaining_edges_mean": 1.0,
                "largest_component_size_mean": 2.0,
                "relative_largest_component_size_mean": 1.0,
                "relative_largest_component_size_std": 0.0,
                "connected_components_mean": 1.0,
                "global_efficiency_mean": 1.0,
                "global_efficiency_std": 0.0,
                "global_efficiency_surviving_norm_mean": 1.0,
            }
        ]
    ).to_csv(sim_dir / "simulation_summary.csv", index=False)
    (sim_dir / "robustness_auc.json").write_text(
        json.dumps({"strategies": {"random": {"auc_lcc_normalized": 1.0}}}), encoding="utf-8"
    )
    (sim_dir / "simulation_metadata.json").write_text(
        json.dumps(
            {
                "executed_at_utc": "2026-11-27T00:00:00+00:00",
                "gnn_experiment_id": "exp-sage-s42",
                "gnn_model_name": "graphsage",
                "initial_node_count": 2,
                "initial_edge_count": 1,
                "random_repetitions": 2,
                "base_seed": 42,
                "targeted_ranking_type": "static",
                "efficiency_definition": {
                    "weighted": False,
                    "primary_normalization": "original_network_size",
                },
            }
        ),
        encoding="utf-8",
    )

    first = sync_artifacts_to_database(
        app_config, data_config, analysis_config, dataset_config, simulation_config
    )
    second = sync_artifacts_to_database(
        app_config, data_config, analysis_config, dataset_config, simulation_config
    )

    assert first.node_analysis_rows == 2
    assert second.node_analysis_rows == 2

    repo = DatabaseRepository(paths.database_path)
    assert len(repo.list_datasets()) == 1
    assert repo.get_graph_statistics("synthetic_area")["node_count"] == 2
    assert len(repo.query_node_analysis("synthetic_area")) == 2
    exp_df = repo.query_model_experiments("synthetic_area")
    assert len(exp_df) == 1
    assert bool(exp_df.iloc[0]["is_selected_gnn"]) is True
    assert len(repo.query_node_predictions("exp-sage-s42")) == 2
    sim_runs = repo.list_simulation_runs("synthetic_area")
    assert len(sim_runs) == 1
    assert len(repo.query_simulation_summary(sim_runs[0]["simulation_id"])) == 1
