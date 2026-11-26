"""Deterministic unit tests for graph preprocessing and representation."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd
import pytest

from urban_resilience.config import (
    AppConfig,
    DataCollectionSettings,
    DataConfig,
    LoggingSettings,
    PathSettings,
    PreprocessingSettings,
    ProjectSettings,
    StudyAreaSettings,
)
from urban_resilience.graph import (
    GraphProcessingError,
    build_structural_undirected_graph,
    extract_connected_components,
    load_structural_graph,
    preprocess_road_network,
    project_to_metric_crs,
    save_structural_graph,
    validate_topology,
)


def _make_configs(tmp_path: Path) -> tuple[AppConfig, DataConfig]:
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
        project=ProjectSettings(
            name="urban-traffic-resilience",
            application_name="UrbanResilience",
            random_seed=42,
        ),
        paths=paths,
        logging=LoggingSettings(level="INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings(
            name="synthetic_da_nang",
            description="Synthetic multi-component test graph",
            places=("Zone A",),
        ),
        collection=DataCollectionSettings(
            network_type="drive",
            graph_format="graphml",
            raw_filename="road_network.graphml",
            metadata_filename="road_network_metadata.json",
            simplify=True,
            retain_all=True,
            use_cache=False,
        ),
        preprocessing=PreprocessingSettings(),
    )
    return app_config, data_config


def _make_synthetic_multidigraph() -> nx.MultiDiGraph:
    """Create a synthetic directed multigraph with parallel edges, self-loop, and 2 components."""
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    # Main component (nodes 10, 20, 30) around Da Nang coordinates
    graph.add_node(10, x=108.210, y=16.060, street_count=2)
    graph.add_node(20, x=108.215, y=16.060, street_count=3)
    graph.add_node(30, x=108.215, y=16.065, street_count=2)
    # Disconnected island component (nodes 40, 50)
    graph.add_node(40, x=108.230, y=16.070, street_count=1)
    graph.add_node(50, x=108.232, y=16.070, street_count=1)

    # Parallel & bidirectional edges between 10 and 20
    graph.add_edge(10, 20, key=0, length=150.0, highway="primary", oneway=False)
    graph.add_edge(20, 10, key=0, length=120.0, highway="primary", oneway=False)
    graph.add_edge(10, 20, key=1, length=200.0, highway="residential", oneway=True)
    # Edge between 20 and 30 without optional attributes (to test non-fabrication)
    graph.add_edge(20, 30, key=0, length=180.0, oneway=True)
    # Self-loop at node 20
    graph.add_edge(20, 20, key=0, length=25.0, highway="service", oneway=True)
    # Island edge
    graph.add_edge(40, 50, key=0, length=90.0, highway="residential", oneway=False)
    return graph


def test_validate_topology_rejects_empty_and_negative_lengths() -> None:
    """validate_topology must reject empty graphs and negative edge lengths."""
    with pytest.raises(GraphProcessingError, match="zero nodes"):
        validate_topology(nx.MultiDiGraph(crs="EPSG:4326"))

    bad = _make_synthetic_multidigraph()
    bad[10][20][0]["length"] = -1.0
    with pytest.raises(GraphProcessingError, match="invalid length"):
        validate_topology(bad)


def test_project_and_build_structural_graph_consolidates_parallel_edges() -> None:
    """Parallel edges and self-loops must follow configured rules while preserving node IDs."""
    raw = _make_synthetic_multidigraph()
    projected, source_crs, target_crs = project_to_metric_crs(raw, target_crs="auto")

    assert source_crs == "EPSG:4326"
    assert target_crs.startswith("EPSG:326")

    undirected, stats = build_structural_undirected_graph(
        directed_graph=raw,
        projected_graph=projected,
        parallel_edge_rule="min_length",
        remove_self_loops=True,
    )

    assert set(undirected.nodes()) == {10, 20, 30, 40, 50}
    assert stats["self_loops_removed"] == 1
    assert stats["parallel_groups_collapsed"] == 1
    assert undirected.number_of_edges() == 3

    # Edge (10, 20) should pick length=120.0 among {150.0, 120.0, 200.0}
    edge_10_20 = undirected[10][20]
    assert edge_10_20["length"] == pytest.approx(120.0)
    assert edge_10_20["parallel_edge_count"] == 3
    assert edge_10_20["has_bidirectional_edges"] is True

    # Node 20 had directed in_degree=3 (10->20 x2 + self-loop) and out_degree=3
    assert undirected.nodes[20]["in_degree"] == 3
    assert undirected.nodes[20]["out_degree"] == 3
    assert undirected.nodes[20]["degree"] == 2
    assert undirected.nodes[20]["lon"] == pytest.approx(108.215)
    assert undirected.nodes[20]["x_proj"] > 1000.0

    # Missing highway/maxspeed on edge (20, 30) must remain absent rather than fabricated
    assert "highway" not in undirected[20][30]
    assert "maxspeed" not in undirected[20][30]


def test_build_structural_graph_supports_max_length_rule() -> None:
    """parallel_edge_rule='max_length' must retain the longest parallel segment."""
    raw = _make_synthetic_multidigraph()
    projected, _, _ = project_to_metric_crs(raw, target_crs="auto")

    undirected, _ = build_structural_undirected_graph(
        directed_graph=raw,
        projected_graph=projected,
        parallel_edge_rule="max_length",
        remove_self_loops=True,
    )

    assert undirected[10][20]["length"] == pytest.approx(200.0)


def test_extract_connected_components_marks_lcc_and_island() -> None:
    """extract_connected_components must split LCC (size 3) from island (size 2)."""
    raw = _make_synthetic_multidigraph()
    projected, _, _ = project_to_metric_crs(raw)
    undirected, _ = build_structural_undirected_graph(raw, projected)

    lcc, comp_stats = extract_connected_components(undirected)

    assert comp_stats["connected_component_count"] == 2
    assert comp_stats["lcc_node_count"] == 3
    assert comp_stats["excluded_node_count"] == 2
    assert set(lcc.nodes()) == {10, 20, 30}
    assert undirected.nodes[10]["in_lcc"] is True
    assert undirected.nodes[40]["in_lcc"] is False


def test_save_and_load_structural_graph_preserves_int_ids(tmp_path: Path) -> None:
    """Structural GraphML round-trip must preserve integer OSM node identifiers."""
    raw = _make_synthetic_multidigraph()
    projected, _, _ = project_to_metric_crs(raw)
    undirected, _ = build_structural_undirected_graph(raw, projected)
    lcc, _ = extract_connected_components(undirected)

    out_path = tmp_path / "lcc.graphml"
    save_structural_graph(lcc, out_path)
    reloaded = load_structural_graph(out_path)

    assert set(reloaded.nodes()) == {10, 20, 30}
    assert all(isinstance(node_id, int) for node_id in reloaded.nodes())
    assert reloaded[10][20]["length"] == pytest.approx(120.0)


def test_preprocess_road_network_end_to_end_exports_artifacts(tmp_path: Path) -> None:
    """End-to-end preprocessing must create GraphML, CSV, GeoPackage, and JSON summary."""
    app_config, data_config = _make_configs(tmp_path)
    app_config.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = app_config.paths.raw_dir / data_config.collection.raw_filename
    ox.save_graphml(_make_synthetic_multidigraph(), filepath=raw_path)

    result = preprocess_road_network(app_config, data_config)

    assert result.directed_graph_path.is_file()
    assert result.undirected_graph_path.is_file()
    assert result.lcc_graph_path.is_file()
    assert result.nodes_csv_path.is_file()
    assert result.edges_csv_path.is_file()
    assert result.geopackage_path.is_file()
    assert result.summary_path.is_file()

    nodes_csv = pd.read_csv(result.nodes_csv_path)
    edges_csv = pd.read_csv(result.edges_csv_path)
    assert len(nodes_csv) == 5
    assert int(nodes_csv["in_lcc"].sum()) == 3
    assert len(edges_csv) == 3

    # Verify missing attributes remain NaN in CSV rather than fabricated
    edge_20_30 = edges_csv[(edges_csv["u"] == 20) & (edges_csv["v"] == 30)].iloc[0]
    assert pd.isna(edge_20_30["highway"])
    assert pd.isna(edge_20_30["maxspeed"])

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["consolidation"]["self_loops_removed"] == 1
    assert summary["components"]["lcc_node_count"] == 3
