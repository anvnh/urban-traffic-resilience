"""Deterministic tests for geographic visualization, charts, data services, and app smoke."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataCollectionSettings,
    DataConfig,
    LoggingSettings,
    PathSettings,
    PreprocessingSettings,
    ProjectSettings,
    SimulationConfig,
    StudyAreaSettings,
)
from urban_resilience.database import DatabaseRepository
from urban_resilience.graph import save_structural_graph
from urban_resilience.visualization import (
    VisualizationError,
    build_centrality_community_map,
    build_centrality_distribution_chart,
    build_community_sizes_chart,
    build_disrupted_network_map,
    build_model_comparison_chart,
    build_network_overview_map,
    build_prediction_map,
    build_prediction_scatter_chart,
    build_rank_comparison_chart,
    build_robustness_curves_chart,
    build_training_history_chart,
    compute_disruption_snapshot,
    get_pipeline_readiness,
    load_analysis_payload,
    load_evaluation_payload,
    load_experiment_details,
    load_overview_payload,
    load_prediction_payload,
    load_simulation_payload,
    run_custom_simulation,
)


def _synthetic_workspace(
    tmp_path: Path,
) -> tuple[AppConfig, DataConfig, AnalysisConfig, SimulationConfig]:
    paths = PathSettings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        interim_dir=tmp_path / "data" / "interim",
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "results",
        checkpoints_dir=tmp_path / "checkpoints",
        database_path=tmp_path / "data" / "test_app.sqlite",
    )
    for d in (
        paths.raw_dir,
        paths.processed_dir,
        paths.results_dir / "experiments" / "exp-sage-s42",
        paths.results_dir / "evaluation",
        paths.results_dir / "predictions",
    ):
        d.mkdir(parents=True, exist_ok=True)

    app_config = AppConfig(
        project_root=tmp_path,
        project=ProjectSettings("urban-traffic-resilience", "UrbanResilience", 42),
        paths=paths,
        logging=LoggingSettings("INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings("da_nang_test", "Test Study Area", ("Hai Chau", "An Hai")),
        collection=DataCollectionSettings(
            "drive", "graphml", "raw.graphml", "meta.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig()
    simulation_config = SimulationConfig()

    graph = nx.Graph()
    coords = {
        1: (108.210, 16.050),
        2: (108.215, 16.052),
        3: (108.220, 16.054),
        4: (108.225, 16.056),
    }
    for nid, (lon, lat) in coords.items():
        graph.add_node(nid, lon=lon, lat=lat, x=lon, y=lat)
    graph.add_edge(1, 2, length=100.0)
    graph.add_edge(2, 3, length=120.0)
    graph.add_edge(3, 4, length=110.0)
    save_structural_graph(graph, paths.processed_dir / "road_network_lcc.graphml")

    pd.DataFrame(
        [
            {"node_id": nid, "lon": lon, "lat": lat, "degree": graph.degree(nid), "in_lcc": True}
            for nid, (lon, lat) in coords.items()
        ]
    ).to_csv(paths.processed_dir / "nodes.csv", index=False)
    pd.DataFrame(
        [
            {"u": 1, "v": 2, "length": 100.0},
            {"u": 2, "v": 3, "length": 120.0},
            {"u": 3, "v": 4, "length": 110.0},
        ]
    ).to_csv(paths.processed_dir / "edges.csv", index=False)

    node_analysis_df = pd.DataFrame(
        [
            {
                "node_id": 2,
                "lon": 108.215,
                "lat": 16.052,
                "degree": 2,
                "local_clustering": 0.0,
                "degree_centrality": 0.67,
                "betweenness_centrality": 0.67,
                "betweenness_centrality_weighted": 0.67,
                "closeness_centrality": 0.75,
                "closeness_centrality_weighted": 0.008,
                "is_articulation_point": True,
                "community_id": 0,
                "importance_rank": 1,
            },
            {
                "node_id": 3,
                "lon": 108.220,
                "lat": 16.054,
                "degree": 2,
                "local_clustering": 0.0,
                "degree_centrality": 0.67,
                "betweenness_centrality": 0.67,
                "betweenness_centrality_weighted": 0.67,
                "closeness_centrality": 0.75,
                "closeness_centrality_weighted": 0.008,
                "is_articulation_point": True,
                "community_id": 1,
                "importance_rank": 2,
            },
            {
                "node_id": 1,
                "lon": 108.210,
                "lat": 16.050,
                "degree": 1,
                "local_clustering": 0.0,
                "degree_centrality": 0.33,
                "betweenness_centrality": 0.0,
                "betweenness_centrality_weighted": 0.0,
                "closeness_centrality": 0.5,
                "closeness_centrality_weighted": 0.004,
                "is_articulation_point": False,
                "community_id": 0,
                "importance_rank": 3,
            },
            {
                "node_id": 4,
                "lon": 108.225,
                "lat": 16.056,
                "degree": 1,
                "local_clustering": 0.0,
                "degree_centrality": 0.33,
                "betweenness_centrality": 0.0,
                "betweenness_centrality_weighted": 0.0,
                "closeness_centrality": 0.5,
                "closeness_centrality_weighted": 0.004,
                "is_articulation_point": False,
                "community_id": 1,
                "importance_rank": 4,
            },
        ]
    )
    node_analysis_df.to_csv(paths.results_dir / "critical_intersections.csv", index=False)

    repo = DatabaseRepository(paths.database_path)
    repo.upsert_dataset(
        dataset_id="da_nang_test",
        description="Test Study Area",
        places=["Hai Chau", "An Hai"],
        network_type="drive",
        retrieved_at_utc="2026-11-27T00:00:00+00:00",
        geographic_crs="epsg:4326",
        projected_crs="EPSG:32649",
        raw_graph_path="data/raw/raw.graphml",
        processed_graph_path="data/processed/road_network_lcc.graphml",
        metadata={},
    )
    repo.upsert_graph_statistics(
        dataset_id="da_nang_test",
        graph_stats={
            "representation": "undirected_structural_lcc",
            "node_count": 4,
            "edge_count": 3,
            "average_degree": 1.5,
            "density": 0.5,
            "connected_component_count": 1,
            "largest_component_size": 4,
            "average_clustering": 0.0,
            "transitivity": 0.0,
            "articulation_point_count": 2,
            "total_edge_length_m": 330.0,
            "mean_edge_length_m": 110.0,
            "lcc_average_shortest_path_length_hops": 1.67,
            "lcc_average_shortest_path_length_weighted_m": 180.0,
        },
        community_summary={"community_count": 2, "modularity": 0.35},
    )
    repo.replace_node_analysis("da_nang_test", node_analysis_df)
    repo.upsert_model_experiments(
        [
            {
                "experiment_id": "exp-sage-s42",
                "dataset_id": "da_nang_test",
                "config_id": "exp-sage",
                "model_name": "graphsage",
                "is_gnn": True,
                "stage": "architecture",
                "random_seed": 42,
                "parameter_count": 256,
                "best_epoch": 5,
                "epochs_trained": 10,
                "training_duration_seconds": 0.3,
                "val_mae": 0.05,
                "val_rmse": 0.07,
                "val_r2": 0.85,
                "val_spearman_rho": 0.9,
                "val_pearson_r": 0.9,
                "val_precision_at_20": 0.8,
                "test_mae": 0.06,
                "test_rmse": 0.08,
                "test_r2": 0.82,
                "test_spearman_rho": 0.88,
                "test_pearson_r": 0.87,
                "test_precision_at_20": 0.75,
                "is_selected_gnn": True,
                "checkpoint_dir": "checkpoints/graphsage/exp-sage-s42",
                "metadata": {},
            }
        ]
    )
    pred_df = pd.DataFrame(
        [
            {
                "node_id": 2,
                "tensor_index": 0,
                "model_name": "graphsage",
                "split": "train",
                "predicted_importance": 0.65,
                "reference_importance": 0.67,
                "predicted_rank": 1,
                "reference_rank": 1,
            },
            {
                "node_id": 3,
                "tensor_index": 1,
                "model_name": "graphsage",
                "split": "val",
                "predicted_importance": 0.60,
                "reference_importance": 0.67,
                "predicted_rank": 2,
                "reference_rank": 2,
            },
            {
                "node_id": 1,
                "tensor_index": 2,
                "model_name": "graphsage",
                "split": "test",
                "predicted_importance": 0.05,
                "reference_importance": 0.0,
                "predicted_rank": 3,
                "reference_rank": 3,
            },
            {
                "node_id": 4,
                "tensor_index": 3,
                "model_name": "graphsage",
                "split": "test",
                "predicted_importance": 0.02,
                "reference_importance": 0.0,
                "predicted_rank": 4,
                "reference_rank": 4,
            },
        ]
    )
    repo.replace_node_predictions(
        experiment_id="exp-sage-s42",
        dataset_id="da_nang_test",
        predictions_df=pred_df,
    )
    repo.upsert_simulation(
        simulation_id="da_nang_test__exp-sage-s42",
        dataset_id="da_nang_test",
        metadata={
            "executed_at_utc": "2026-11-27T00:00:00+00:00",
            "gnn_experiment_id": "exp-sage-s42",
            "gnn_model_name": "graphsage",
            "initial_node_count": 4,
            "initial_edge_count": 3,
            "random_repetitions": 2,
            "base_seed": 42,
            "targeted_ranking_type": "static",
            "efficiency_definition": {
                "weighted": False,
                "primary_normalization": "original_network_size",
            },
        },
        auc_summary={
            "strategies": {"gnn": {"auc_lcc_normalized": 0.5, "auc_efficiency_normalized": 0.4}}
        },
        summary_df=pd.DataFrame(
            [
                {
                    "strategy": "gnn",
                    "ranking_type": "static",
                    "removed_fraction": 0.0,
                    "run_count": 1,
                    "removed_count_mean": 0.0,
                    "remaining_nodes_mean": 4.0,
                    "remaining_edges_mean": 3.0,
                    "largest_component_size_mean": 4.0,
                    "relative_largest_component_size_mean": 1.0,
                    "relative_largest_component_size_std": 0.0,
                    "connected_components_mean": 1.0,
                    "global_efficiency_mean": 0.72,
                    "global_efficiency_std": 0.0,
                    "global_efficiency_surviving_norm_mean": 0.72,
                },
                {
                    "strategy": "gnn",
                    "ranking_type": "static",
                    "removed_fraction": 0.25,
                    "run_count": 1,
                    "removed_count_mean": 1.0,
                    "remaining_nodes_mean": 3.0,
                    "remaining_edges_mean": 1.0,
                    "largest_component_size_mean": 2.0,
                    "relative_largest_component_size_mean": 0.5,
                    "relative_largest_component_size_std": 0.0,
                    "connected_components_mean": 2.0,
                    "global_efficiency_mean": 0.17,
                    "global_efficiency_std": 0.0,
                    "global_efficiency_surviving_norm_mean": 0.33,
                },
            ]
        ),
    )

    exp_dir = paths.results_dir / "experiments" / "exp-sage-s42"
    pd.DataFrame(
        [
            {"epoch": 1, "train_loss": 0.2, "val_loss": 0.25},
            {"epoch": 2, "train_loss": 0.05, "val_loss": 0.08},
        ]
    ).to_csv(exp_dir / "training_history.csv", index=False)
    (exp_dir / "config.yaml").write_text("model: graphsage\n", encoding="utf-8")
    (exp_dir / "metadata.json").write_text(json.dumps({"random_seed": 42}), encoding="utf-8")
    (paths.results_dir / "experiments" / "best_model.json").write_text(
        json.dumps({"selected_gnn": {"experiment_id": "exp-sage-s42", "model": "graphsage"}}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"model": "graphsage (exp-sage-s42)", "spearman_rho": 0.88, "rmse": 0.08}]
    ).to_csv(paths.results_dir / "evaluation" / "final_test_comparison.csv", index=False)
    (paths.results_dir / "evaluation" / "final_evaluation.json").write_text(
        json.dumps(
            {
                "contamination_disclosure": "Test isolated.",
                "final_metrics_by_model": {
                    "graphsage (exp-sage-s42)": {
                        "test": {"mae": 0.06, "rmse": 0.08, "r2": 0.82, "spearman_rho": 0.88}
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return app_config, data_config, analysis_config, simulation_config


def test_visualization_maps_charts_and_simulation_services(tmp_path: Path) -> None:
    """Maps, Plotly charts, data loaders, and live simulation previews must work cleanly."""
    app_config, data_config, analysis_config, simulation_config = _synthetic_workspace(tmp_path)

    readiness = get_pipeline_readiness(app_config, data_config)
    assert readiness.database_exists is True
    assert readiness.dataset_count == 1
    assert readiness.missing_items == ()

    overview = load_overview_payload(app_config, data_config)
    analysis = load_analysis_payload(app_config, data_config, analysis_config)
    predictions = load_prediction_payload(app_config, data_config)
    evaluation = load_evaluation_payload(app_config, data_config)
    simulation = load_simulation_payload(app_config, data_config, simulation_config)
    details = load_experiment_details(app_config, "exp-sage-s42")

    assert len(overview["nodes_df"]) == 4
    assert not details["history_df"].empty

    overview_map = build_network_overview_map(
        overview["nodes_df"],
        overview["edges_df"],
        critical_df=overview["critical_df"],
        top_k_markers=2,
    )
    centrality_map = build_centrality_community_map(
        analysis["node_df"],
        analysis["edges_df"],
        mode="centrality",
        metric_col="betweenness_centrality",
    )
    community_map = build_centrality_community_map(
        analysis["node_df"], analysis["edges_df"], mode="community"
    )
    pred_map = build_prediction_map(
        predictions["predictions_df"], predictions["edges_df"], predictions["nodes_df"]
    )

    for fmap in (overview_map, centrality_map, community_map, pred_map):
        html = fmap.get_root().render()
        assert "OpenStreetMap" in html

    snapshot = compute_disruption_snapshot(
        simulation["graph"],
        strategy="betweenness",
        removed_fraction=0.25,
        node_analysis_df=simulation["node_df"],
        predictions_df=simulation["predictions_df"],
    )
    assert snapshot["removed_count"] == 1
    assert snapshot["removed_node_ids"][0] in (2, 3)

    disrupted_map = build_disrupted_network_map(
        simulation["node_df"],
        simulation["edges_df"],
        removed_node_ids=snapshot["removed_node_ids"],
        surviving_lcc_node_ids=snapshot["surviving_lcc_node_ids"],
    )
    assert "OpenStreetMap" in disrupted_map.get_root().render()

    custom = run_custom_simulation(
        simulation["graph"],
        dataset_id="da_nang_test",
        strategies=["random", "gnn"],
        removal_fractions=[0.0, 0.25, 0.5],
        random_repetitions=2,
        base_seed=42,
        weighted_efficiency=False,
        node_analysis_df=simulation["node_df"],
        predictions_df=simulation["predictions_df"],
    )
    assert set(custom["summary_df"]["strategy"]) == {"random", "gnn"}

    assert build_centrality_distribution_chart(analysis["node_df"], "betweenness_centrality").data
    assert build_community_sizes_chart(analysis["node_df"]).data
    assert build_prediction_scatter_chart(predictions["predictions_df"], split_filter="test").data
    assert build_rank_comparison_chart(predictions["predictions_df"], top_k=3).data
    assert build_robustness_curves_chart(custom["summary_df"], metric="lcc").data
    assert build_robustness_curves_chart(custom["summary_df"], metric="efficiency").data
    assert build_training_history_chart(details["history_df"], best_epoch=2).data
    assert build_model_comparison_chart(
        evaluation["final_test_df"],
        model_col="model",
        metric_col="spearman_rho",
        title="Comparison",
        x_label="Spearman",
    ).data


def test_missing_database_raises_actionable_errors(tmp_path: Path) -> None:
    """Missing SQLite database must raise VisualizationError with remediation guidance."""
    app_config = AppConfig(
        project_root=tmp_path,
        project=ProjectSettings("urban-traffic-resilience", "UrbanResilience", 42),
        paths=PathSettings(
            data_dir=tmp_path / "data",
            raw_dir=tmp_path / "data" / "raw",
            interim_dir=tmp_path / "data" / "interim",
            processed_dir=tmp_path / "data" / "processed",
            results_dir=tmp_path / "results",
            checkpoints_dir=tmp_path / "checkpoints",
            database_path=tmp_path / "data" / "missing.sqlite",
        ),
        logging=LoggingSettings("INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings("missing_area", "Missing", ("A",)),
        collection=DataCollectionSettings(
            "drive", "graphml", "r.graphml", "m.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )

    readiness = get_pipeline_readiness(app_config, data_config)
    assert readiness.database_exists is False
    assert readiness.missing_items

    with pytest.raises(VisualizationError, match="build_database.py"):
        load_overview_payload(app_config, data_config)


def test_streamlit_entrypoint_and_pages_smoke() -> None:
    """Entrypoint and all multi-page scripts must execute without unhandled exceptions."""
    root = Path(__file__).resolve().parents[1]
    targets = [root / "app.py", *sorted((root / "pages").glob("*.py"))]
    assert len(targets) == 6
    for script in targets:
        at = AppTest.from_file(script, default_timeout=30).run()
        assert len(at.exception) == 0, f"Unhandled error in {script.name}: {at.exception}"
        assert len(at.title) >= 1
