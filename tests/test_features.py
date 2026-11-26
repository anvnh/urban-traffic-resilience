"""Deterministic unit tests for leakage-free dataset engineering and PyG validation."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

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
    StudyAreaSettings,
    load_dataset_config,
)
from urban_resilience.features import (
    FORBIDDEN_LEAKAGE_FEATURES,
    DatasetEngineeringError,
    build_dataset,
    compute_local_node_features,
    create_transductive_masks,
    fit_transform_features,
    load_pyg_dataset,
    validate_pyg_data,
)
from urban_resilience.graph import save_structural_graph


def _make_cycle_with_chord() -> nx.Graph:
    """Create a 10-node synthetic undirected graph with OSM-like node/edge attributes."""
    graph = nx.cycle_graph(10)
    graph.add_edge(0, 5)
    graph.add_edge(2, 7)
    relabeled = nx.relabel_nodes(graph, {i: 1000 + i * 7 for i in range(10)})
    relabeled.graph["representation"] = "undirected_structural_lcc"
    for idx, node_id in enumerate(sorted(relabeled.nodes())):
        relabeled.nodes[node_id]["lon"] = 108.21 + 0.001 * idx
        relabeled.nodes[node_id]["lat"] = 16.06 + 0.001 * (idx % 3)
        relabeled.nodes[node_id]["x_proj"] = 200000.0 + 100.0 * idx
        relabeled.nodes[node_id]["y_proj"] = 1776000.0 + 50.0 * (idx % 3)
        relabeled.nodes[node_id]["in_degree"] = relabeled.degree(node_id)
        relabeled.nodes[node_id]["out_degree"] = relabeled.degree(node_id)
        relabeled.nodes[node_id]["street_count"] = relabeled.degree(node_id)
    for edge_idx, (u, v) in enumerate(relabeled.edges(), start=1):
        relabeled[u][v]["length"] = 50.0 * edge_idx
        relabeled[u][v]["has_bidirectional_edges"] = (edge_idx % 2) == 0
    return relabeled


def test_load_default_dataset_config() -> None:
    """Default training.yaml dataset section should validate and load cleanly."""
    cfg = load_dataset_config()

    assert cfg.target_column == "betweenness_centrality"
    assert cfg.scaler == "standard"
    assert cfg.split.train + cfg.split.validation + cfg.split.test == pytest.approx(1.0)


def test_compute_local_node_features_excludes_leakage_columns() -> None:
    """Local node features must contain zero forbidden global/target attributes."""
    graph = _make_cycle_with_chord()
    features_df, feature_names = compute_local_node_features(graph, include_spatial_features=True)

    assert len(features_df) == 10
    assert set(feature_names).isdisjoint(FORBIDDEN_LEAKAGE_FEATURES)
    assert "x_proj" in feature_names
    assert "y_proj" in feature_names
    assert list(features_df["node_id"]) == sorted(graph.nodes())

    topo_only_df, topo_names = compute_local_node_features(graph, include_spatial_features=False)
    assert "x_proj" not in topo_names
    assert "y_proj" not in topo_names
    assert len(topo_only_df) == 10


def test_fit_transform_features_fits_exclusively_on_train_mask() -> None:
    """Scaler statistics must depend strictly on training rows (no val/test leakage)."""
    raw = np.array(
        [
            [0.0, 10.0],
            [2.0, 20.0],
            [4.0, 30.0],
            [1000.0, 9999.0],  # extreme test node outlier
        ],
        dtype=np.float64,
    )
    train_mask = np.array([True, True, True, False])

    scaled, scaler_info = fit_transform_features(raw, train_mask, scaler_type="standard")

    # Mean of train rows = [2.0, 20.0]; test outlier must NOT shift train mean/std
    assert scaler_info["mean"] == pytest.approx([2.0, 20.0])
    assert np.mean(scaled[:3], axis=0) == pytest.approx([0.0, 0.0], abs=1e-6)
    assert scaled[3, 0] > 100.0


def test_create_transductive_masks_disjoint_and_deterministic() -> None:
    """Split masks must be reproducible, mutually exclusive, and cover all nodes."""
    m1 = create_transductive_masks(100, 0.7, 0.15, 0.15, seed=42)
    m2 = create_transductive_masks(100, 0.7, 0.15, 0.15, seed=42)

    for a, b in zip(m1, m2, strict=True):
        assert np.array_equal(a, b)

    train_m, val_m, test_m = m1
    assert int(train_m.sum()) == 70
    assert int(val_m.sum()) == 15
    assert int(test_m.sum()) == 15
    assert not np.any(train_m & val_m)
    assert not np.any(train_m & test_m)
    assert not np.any(val_m & test_m)
    assert np.all(train_m | val_m | test_m)


def test_build_dataset_preserves_osm_ids_and_validates_pyg_data(tmp_path: Path) -> None:
    """End-to-end dataset builder must save loadable PyG Data and consistent node mapping."""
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
        study_area=StudyAreaSettings("synthetic", "Synthetic", ("Zone A",)),
        collection=DataCollectionSettings(
            "drive", "graphml", "raw.graphml", "meta.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig()
    dataset_config = DatasetConfig()

    graph = _make_cycle_with_chord()
    lcc_path = paths.processed_dir / data_config.preprocessing.lcc_graph_filename
    save_structural_graph(graph, lcc_path)

    centrality_df, _ = compute_node_centralities(graph)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    # Deliberately shuffle node_analysis rows to verify alignment happens by node_id, not position
    shuffled_df = centrality_df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    shuffled_df.to_csv(
        paths.results_dir / analysis_config.outputs.node_analysis_filename, index=False
    )

    result = build_dataset(app_config, data_config, dataset_config, analysis_config)

    assert result.dataset_path.is_file()
    assert result.features_csv_path.is_file()
    assert result.node_mapping_path.is_file()
    assert result.metadata_path.is_file()

    reloaded = load_pyg_dataset(result.dataset_path)
    assert reloaded.num_nodes == 10
    assert reloaded.edge_index.shape == (2, graph.number_of_edges() * 2)
    assert reloaded.x.shape == (10, len(result.feature_names))
    assert reloaded.y.shape == (10, 1)

    # Verify target alignment matches node_id rather than shuffled CSV row order
    mapping_df = pd.read_csv(result.node_mapping_path)
    merged = mapping_df.merge(
        centrality_df[["node_id", "betweenness_centrality"]],
        on="node_id",
        suffixes=("_dataset", "_truth"),
    )
    assert np.allclose(
        merged["betweenness_centrality_dataset"],
        merged["betweenness_centrality_truth"],
        atol=1e-6,
    )

    meta = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert meta["learning_setting"] == "transductive_single_graph"
    assert (
        meta["split"]["train_count"]
        + meta["split"]["validation_count"]
        + meta["split"]["test_count"]
        == 10
    )

    # Mutating a mask to create overlap must fail validation
    bad_data = reloaded.clone()
    bad_data.val_mask = bad_data.train_mask.clone()
    with pytest.raises(DatasetEngineeringError, match="disjoint"):
        validate_pyg_data(bad_data)


def test_build_dataset_rejects_target_column_in_forbidden_list() -> None:
    """Explicit leakage guard must reject any forbidden global or target feature name."""
    from urban_resilience.features.dataset_builder import _assert_no_leakage

    graph = _make_cycle_with_chord()
    _, feature_names = compute_local_node_features(graph)
    assert "betweenness_centrality" not in feature_names
    _assert_no_leakage(feature_names, "betweenness_centrality")

    with pytest.raises(DatasetEngineeringError, match="Leakage detected"):
        _assert_no_leakage([*feature_names, "betweenness_centrality"], "betweenness_centrality")

    with pytest.raises(DatasetEngineeringError, match="Leakage detected"):
        _assert_no_leakage([*feature_names, "custom_target"], "custom_target")
