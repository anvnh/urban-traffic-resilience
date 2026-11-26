"""End-to-end integration and reproducibility tests across Phases 03–10."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import torch

from urban_resilience.analysis import run_network_analysis
from urban_resilience.config import (
    AnalysisConfig,
    AnalysisRankingSettings,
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
    SimulationConfig,
    SimulationEfficiencySettings,
    StudyAreaSettings,
)
from urban_resilience.database import DatabaseRepository, sync_artifacts_to_database
from urban_resilience.experiments import export_node_predictions, run_local_experiment_suite
from urban_resilience.features import build_dataset
from urban_resilience.graph import preprocess_road_network
from urban_resilience.simulation import run_robustness_simulation
from urban_resilience.training import (
    TrainingError,
    load_trained_model,
    predict_with_model,
    select_device,
    train_and_persist_torch_checkpoint,
)
from urban_resilience.visualization import (
    build_network_overview_map,
    build_prediction_map,
    build_robustness_curves_chart,
    get_pipeline_readiness,
    load_analysis_payload,
    load_evaluation_payload,
    load_overview_payload,
    load_prediction_payload,
    load_simulation_payload,
)


def _create_configs(
    root: Path,
) -> tuple[
    AppConfig,
    DataConfig,
    AnalysisConfig,
    DatasetConfig,
    ExperimentSuiteConfig,
    SimulationConfig,
]:
    paths = PathSettings(
        data_dir=root / "data",
        raw_dir=root / "data" / "raw",
        interim_dir=root / "data" / "interim",
        processed_dir=root / "data" / "processed",
        results_dir=root / "results",
        checkpoints_dir=root / "checkpoints",
        database_path=root / "data" / "urban_resilience.sqlite",
    )
    for d in (paths.raw_dir, paths.interim_dir, paths.processed_dir, paths.results_dir):
        d.mkdir(parents=True, exist_ok=True)

    app_config = AppConfig(
        project_root=root,
        project=ProjectSettings("urban-traffic-resilience", "UrbanResilience", 42),
        paths=paths,
        logging=LoggingSettings("INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings("integration_grid", "Integration Grid", ("Zone A",)),
        collection=DataCollectionSettings(
            "drive",
            "graphml",
            "road_network.graphml",
            "road_network_metadata.json",
            True,
            True,
            False,
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig(
        ranking=AnalysisRankingSettings(sort_by="betweenness_centrality", top_k=5),
    )
    dataset_config = DatasetConfig()
    suite_config = ExperimentSuiteConfig(
        suite_name="integration_suite",
        device="cpu",
        primary_metric="spearman_rho",
        primary_mode="max",
        tie_breaker_metric="rmse",
        tie_breaker_mode="min",
        top_n_for_multiseed=1,
        multiseed_values=(42, 123),
        baseline_models=("mean", "linear_regression", "random_forest"),
        top_k_values=(3, 5),
        random_forest=RandomForestBaselineSettings(n_estimators=10, max_depth=4),
        candidates=(
            ExperimentCandidateConfig(
                experiment_id="int-sage",
                model="graphsage",
                hidden_channels=8,
                num_layers=2,
                dropout=0.0,
                learning_rate=0.01,
                weight_decay=0.0,
                max_epochs=12,
                early_stopping_patience=5,
                stage="architecture",
            ),
            ExperimentCandidateConfig(
                experiment_id="int-gcn",
                model="gcn",
                hidden_channels=8,
                num_layers=2,
                dropout=0.0,
                learning_rate=0.01,
                weight_decay=0.0,
                max_epochs=12,
                early_stopping_patience=5,
                stage="convergence",
            ),
            ExperimentCandidateConfig(
                experiment_id="int-mlp",
                model="mlp",
                hidden_channels=8,
                num_layers=2,
                dropout=0.0,
                learning_rate=0.01,
                weight_decay=0.0,
                max_epochs=12,
                early_stopping_patience=5,
                stage="baseline",
            ),
        ),
    )
    sim_config = SimulationConfig(
        use_lcc=True,
        removal_fractions=(0.0, 0.1, 0.2),
        random_repetitions=2,
        strategies=("random", "betweenness", "gnn"),
        ranking_type="static",
        efficiency=SimulationEfficiencySettings(
            enabled=True,
            weighted=False,
            weight_attr="length",
            normalization="original_network_size",
        ),
    )
    return app_config, data_config, analysis_config, dataset_config, suite_config, sim_config


def _write_synthetic_raw_osm(app_config: AppConfig, data_config: DataConfig) -> None:
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    # 3x6 grid = 18 connected intersections around Da Nang coordinates
    for r in range(3):
        for c in range(6):
            nid = 1000 + r * 6 + c
            graph.add_node(nid, x=108.20 + c * 0.002, y=16.05 + r * 0.002, street_count=3)
    for r in range(3):
        for c in range(6):
            u = 1000 + r * 6 + c
            if c + 1 < 6:
                v = 1000 + r * 6 + (c + 1)
                graph.add_edge(u, v, key=0, length=210.0, highway="residential", oneway=False)
                graph.add_edge(v, u, key=0, length=210.0, highway="residential", oneway=False)
            if r + 1 < 3:
                v = 1000 + (r + 1) * 6 + c
                graph.add_edge(u, v, key=0, length=190.0, highway="secondary", oneway=False)
                graph.add_edge(v, u, key=0, length=190.0, highway="secondary", oneway=False)
    # 2-node island component to verify LCC filtering end-to-end
    graph.add_node(9001, x=108.23, y=16.07, street_count=1)
    graph.add_node(9002, x=108.232, y=16.07, street_count=1)
    graph.add_edge(9001, 9002, key=0, length=80.0, highway="service", oneway=True)

    raw_path = app_config.paths.raw_dir / data_config.collection.raw_filename
    ox.save_graphml(graph, filepath=raw_path)
    meta_path = app_config.paths.raw_dir / data_config.collection.metadata_filename
    meta_path.write_text(
        json.dumps(
            {
                "retrieved_at_utc": "2026-11-27T00:00:00+00:00",
                "artifacts": {"graphml": "data/raw/road_network.graphml"},
            }
        ),
        encoding="utf-8",
    )


def test_end_to_end_pipeline_integration(tmp_path: Path) -> None:
    """Verify full pipeline integration from GraphML preprocessing through SQLite and UI."""
    app_cfg, data_cfg, analysis_cfg, dataset_cfg, suite_cfg, sim_cfg = _create_configs(tmp_path)
    _write_synthetic_raw_osm(app_cfg, data_cfg)

    prep = preprocess_road_network(app_cfg, data_cfg)
    assert prep.lcc_graph.number_of_nodes() == 18

    analysis = run_network_analysis(app_cfg, data_cfg, analysis_cfg)
    assert len(analysis.node_analysis_df) == 18

    ds = build_dataset(app_cfg, data_cfg, dataset_cfg, analysis_cfg)
    assert ds.data.num_nodes == 18
    assert ds.data.x.shape[1] == 19

    suite_res = run_local_experiment_suite(app_cfg, dataset_cfg, suite_cfg)
    assert suite_res.best_model_json_path.is_file()
    assert suite_res.final_evaluation_json_path.is_file()

    pred_res = export_node_predictions(app_cfg, dataset_cfg, device="cpu")
    assert len(pred_res.predictions_df) == 18

    sim_res = run_robustness_simulation(app_cfg, data_cfg, analysis_cfg, sim_cfg)
    assert set(sim_res.summary_df["strategy"]) == {"random", "betweenness", "gnn"}

    sync_first = sync_artifacts_to_database(app_cfg, data_cfg, analysis_cfg, dataset_cfg, sim_cfg)
    sync_second = sync_artifacts_to_database(app_cfg, data_cfg, analysis_cfg, dataset_cfg, sim_cfg)
    assert sync_first.node_analysis_rows == 18
    assert sync_second.node_analysis_rows == 18
    assert sync_first.prediction_rows == 18
    assert sync_second.prediction_rows == 18
    assert sync_first.simulation_summary_rows == 9

    repo = DatabaseRepository(app_cfg.paths.database_path)
    assert len(repo.query_node_analysis("integration_grid")) == 18

    readiness = get_pipeline_readiness(app_cfg, data_cfg)
    assert readiness.missing_items == ()

    ov = load_overview_payload(app_cfg, data_cfg)
    an = load_analysis_payload(app_cfg, data_cfg, analysis_cfg)
    pr = load_prediction_payload(app_cfg, data_cfg)
    ev = load_evaluation_payload(app_cfg, data_cfg)
    sm = load_simulation_payload(app_cfg, data_cfg, sim_cfg)

    assert len(an["node_df"]) == 18
    assert not ev["final_test_df"].empty
    assert (
        "OpenStreetMap"
        in build_network_overview_map(ov["nodes_df"], ov["edges_df"]).get_root().render()
    )
    assert (
        "OpenStreetMap"
        in build_prediction_map(pr["predictions_df"], pr["edges_df"], pr["nodes_df"])
        .get_root()
        .render()
    )
    assert build_robustness_curves_chart(sm["summary_df"], metric="lcc").data


def test_checkpoint_reproducibility_and_device_selection(tmp_path: Path) -> None:
    """Device selection and seed-fixed checkpoint roundtrips must be deterministic."""
    assert select_device("auto").type in {"cpu", "cuda"}
    cpu_dev = select_device("cpu")
    assert select_device(torch.device("cpu")) == cpu_dev

    try:
        select_device("invalid_device")
    except TrainingError:
        pass
    else:
        raise AssertionError("select_device must reject invalid device names.")

    root_a = tmp_path / "run_a"
    root_b = tmp_path / "run_b"
    preds_pair: list[np.ndarray] = []

    for root in (root_a, root_b):
        app_cfg, data_cfg, analysis_cfg, dataset_cfg, _, _ = _create_configs(root)
        _write_synthetic_raw_osm(app_cfg, data_cfg)
        preprocess_road_network(app_cfg, data_cfg)
        run_network_analysis(app_cfg, data_cfg, analysis_cfg)
        ds = build_dataset(app_cfg, data_cfg, dataset_cfg, analysis_cfg)

        preds_train, _, _, _, ckpt_dir = train_and_persist_torch_checkpoint(
            model_name="graphsage",
            experiment_id="repro-sage",
            data=ds.data,
            feature_metadata=ds.metadata,
            app_config=app_cfg,
            hidden_channels=8,
            num_layers=2,
            dropout=0.0,
            learning_rate=0.01,
            weight_decay=0.0,
            max_epochs=10,
            early_stopping_patience=5,
            device=cpu_dev,
            seed=42,
        )
        reloaded, _, _, _ = load_trained_model(
            ckpt_dir,
            expected_feature_metadata=ds.metadata,
            device=cpu_dev,
        )
        preds_reload = predict_with_model(reloaded, ds.data, cpu_dev)
        np.testing.assert_allclose(preds_train, preds_reload, atol=1e-7)
        preds_pair.append(preds_reload)

    np.testing.assert_allclose(preds_pair[0], preds_pair[1], atol=1e-7)
