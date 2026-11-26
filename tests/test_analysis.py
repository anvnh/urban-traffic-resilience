"""Deterministic unit tests for complex network analysis and community detection."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from urban_resilience.analysis import (
    NetworkAnalysisError,
    compute_graph_statistics,
    compute_node_centralities,
    detect_louvain_communities,
    rank_critical_intersections,
    run_network_analysis,
)
from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataCollectionSettings,
    DataConfig,
    LoggingSettings,
    PathSettings,
    PreprocessingSettings,
    ProjectSettings,
    StudyAreaSettings,
    load_analysis_config,
)
from urban_resilience.graph import save_structural_graph


def _make_star_graph() -> nx.Graph:
    """Create a 5-node star graph where node 0 is the unique center and articulation point."""
    graph = nx.star_graph(4)
    graph.graph["representation"] = "undirected_structural_lcc"
    for node_id in graph.nodes():
        graph.nodes[node_id]["lon"] = 108.21 + 0.001 * node_id
        graph.nodes[node_id]["lat"] = 16.06
        graph.nodes[node_id]["in_lcc"] = True
    for idx, (u, v) in enumerate(graph.edges(), start=1):
        graph[u][v]["length"] = 100.0 * idx
    return graph


def _make_barbell_graph() -> nx.Graph:
    """Create two 4-cliques joined by a bridge edge (clear 2-community structure)."""
    graph = nx.barbell_graph(4, 0)
    graph.graph["representation"] = "undirected_structural_lcc"
    for node_id in graph.nodes():
        graph.nodes[node_id]["lon"] = 108.21 + 0.001 * node_id
        graph.nodes[node_id]["lat"] = 16.06
        graph.nodes[node_id]["in_lcc"] = True
    for u, v in graph.edges():
        graph[u][v]["length"] = 50.0
    return graph


def test_load_default_analysis_config() -> None:
    """Default analysis.yaml should load with expected Louvain and centrality settings."""
    cfg = load_analysis_config()

    assert cfg.use_lcc is True
    assert cfg.distance_weight_attr == "length"
    assert cfg.centrality.betweenness is True
    assert cfg.centrality.betweenness_sample_size is None
    assert cfg.community_detection.algorithm == "louvain"
    assert cfg.community_detection.resolution == 1.0
    assert cfg.community_detection.weight_attr is None
    assert cfg.ranking.top_k == 20


def test_compute_graph_statistics_on_star_and_disconnected_graphs() -> None:
    """Verify exact graph metrics on connected star graph and disconnected graph."""
    star = _make_star_graph()
    stats = compute_graph_statistics(star, compute_aspl=True, distance_weight_attr="length")

    assert stats["node_count"] == 5
    assert stats["edge_count"] == 4
    assert stats["average_degree"] == pytest.approx(1.6)
    assert stats["is_connected"] is True
    assert stats["articulation_point_count"] == 1
    assert stats["shortest_path_restricted_to_lcc"] is False
    # In star_graph(4): 4 pairs at dist 1, 6 pairs at dist 2 => (4 + 12) / 10 = 1.6 hops
    assert stats["average_shortest_path_length_hops"] == pytest.approx(1.6)

    disconnected = nx.Graph()
    disconnected.add_edge(1, 2, length=10.0)
    disconnected.add_edge(3, 4, length=20.0)
    disconnected.add_edge(4, 5, length=30.0)
    disc_stats = compute_graph_statistics(disconnected, compute_aspl=True)

    assert disc_stats["is_connected"] is False
    assert disc_stats["connected_component_count"] == 2
    assert disc_stats["largest_component_size"] == 3
    assert disc_stats["average_shortest_path_length_hops"] is None
    assert disc_stats["shortest_path_restricted_to_lcc"] is True
    assert disc_stats["lcc_average_shortest_path_length_hops"] == pytest.approx(4.0 / 3.0)


def test_compute_node_centralities_exact_and_sampled() -> None:
    """Center of star graph must have betweenness=1.0 and be the sole articulation point."""
    star = _make_star_graph()
    df_exact, meta_exact = compute_node_centralities(star, betweenness_sample_size=None, seed=42)

    assert meta_exact["betweenness_method"] == "exact"
    center_row = df_exact[df_exact["node_id"] == 0].iloc[0]
    leaf_row = df_exact[df_exact["node_id"] == 1].iloc[0]

    assert center_row["betweenness_centrality"] == pytest.approx(1.0)
    assert center_row["betweenness_centrality_weighted"] == pytest.approx(1.0)
    assert center_row["closeness_centrality"] == pytest.approx(1.0)
    assert bool(center_row["is_articulation_point"]) is True
    assert leaf_row["betweenness_centrality"] == pytest.approx(0.0)
    assert bool(leaf_row["is_articulation_point"]) is False

    ranked = rank_critical_intersections(df_exact, sort_by="betweenness_centrality", top_k=2)
    assert list(ranked["rank"]) == [1, 2]
    assert int(ranked.iloc[0]["node_id"]) == 0

    _, meta_sampled = compute_node_centralities(star, betweenness_sample_size=3, seed=42)
    assert meta_sampled["betweenness_method"] == "sampled_approximation"
    assert meta_sampled["betweenness_sample_size"] == 3
    assert meta_sampled["betweenness_seed"] == 42


def test_compute_node_centralities_rejects_negative_weights_and_directed_graphs() -> None:
    """Negative edge lengths and directed graphs must raise NetworkAnalysisError."""
    with pytest.raises(NetworkAnalysisError, match="undirected simple"):
        compute_node_centralities(nx.DiGraph([(1, 2)]))

    star = _make_star_graph()
    star[0][1]["length"] = -10.0
    with pytest.raises(NetworkAnalysisError, match="invalid 'length'"):
        compute_node_centralities(star)


def test_detect_louvain_communities_finds_barbell_clusters_reproducibly() -> None:
    """Louvain must recover the two cliques of a barbell graph deterministically."""
    barbell = _make_barbell_graph()
    assign_a, summary_a = detect_louvain_communities(barbell, resolution=1.0, seed=42)
    assign_b, summary_b = detect_louvain_communities(barbell, resolution=1.0, seed=42)

    assert assign_a == assign_b
    assert summary_a["community_count"] == 2
    assert summary_a["modularity"] > 0.35
    assert summary_a["weight_semantics"] == "unweighted_topology"
    assert {assign_a[0], assign_a[1], assign_a[2], assign_a[3]} != {
        assign_a[4],
        assign_a[5],
        assign_a[6],
        assign_a[7],
    }
    assert len({assign_a[0], assign_a[1], assign_a[2], assign_a[3]}) == 1
    assert len({assign_a[4], assign_a[5], assign_a[6], assign_a[7]}) == 1
    assert summary_a == summary_b


def test_run_network_analysis_pipeline_exports_artifacts(tmp_path: Path) -> None:
    """Full analysis pipeline must write CSV, JSON, and annotated GraphML artifacts."""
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

    barbell = _make_barbell_graph()
    lcc_path = paths.processed_dir / data_config.preprocessing.lcc_graph_filename
    save_structural_graph(barbell, lcc_path)

    result = run_network_analysis(app_config, data_config, analysis_config)

    assert result.metrics_summary_path.is_file()
    assert result.node_analysis_path.is_file()
    assert result.critical_intersections_path.is_file()
    assert result.community_summary_path.is_file()
    assert result.analyzed_graph_path.is_file()

    node_df = pd.read_csv(result.node_analysis_path)
    assert len(node_df) == 8
    assert {"betweenness_centrality", "betweenness_centrality_weighted", "community_id"}.issubset(
        node_df.columns
    )

    stats_json = json.loads(result.metrics_summary_path.read_text(encoding="utf-8"))
    assert stats_json["graph_statistics"]["node_count"] == 8
    assert stats_json["community_summary"]["community_count"] == 2
