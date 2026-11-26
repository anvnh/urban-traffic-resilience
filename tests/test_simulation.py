"""Deterministic unit tests for network robustness simulation and resilience metrics."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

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
    load_simulation_config,
)
from urban_resilience.graph import save_structural_graph
from urban_resilience.simulation import (
    SimulationError,
    compute_global_efficiency_metrics,
    compute_removal_counts,
    compute_robustness_auc,
    evaluate_removal_sequence,
    generate_random_removal_sequence,
    generate_targeted_removal_sequence,
    run_robustness_simulation,
)
from urban_resilience.simulation.robustness import aggregate_simulation_results


def test_load_default_simulation_config() -> None:
    """Default configs/simulation.yaml must load with expected fractions and strategies."""
    cfg = load_simulation_config()

    assert cfg.use_lcc is True
    assert cfg.removal_fractions == (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    assert cfg.random_repetitions == 20
    assert cfg.strategies == ("random", "betweenness", "gnn")
    assert cfg.ranking_type == "static"
    assert cfg.efficiency.normalization == "original_network_size"


def test_compute_global_efficiency_matches_networkx_and_handles_edge_cases() -> None:
    """Surviving unweighted efficiency must match NetworkX; empty/single-node return 0.0."""
    path_graph = nx.path_graph(5)
    for u, v in path_graph.edges():
        path_graph[u][v]["length"] = 100.0

    eff_orig, eff_surv = compute_global_efficiency_metrics(
        path_graph, initial_node_count=5, weighted=False
    )
    assert eff_surv == pytest.approx(nx.global_efficiency(path_graph), abs=1e-10)
    assert eff_orig == pytest.approx(eff_surv, abs=1e-10)

    # Disconnected graph with 2 edges on 5 initial nodes
    disconnected = nx.Graph()
    disconnected.add_nodes_from([0, 1, 2, 3, 4])
    disconnected.add_edge(0, 1, length=50.0)
    disconnected.add_edge(2, 3, length=50.0)
    disc_orig, disc_surv = compute_global_efficiency_metrics(
        disconnected, initial_node_count=10, weighted=False
    )
    assert disc_surv == pytest.approx(nx.global_efficiency(disconnected), abs=1e-10)
    # 2 connected pairs at dist=1 => sum=4 (bidirectional), 10*9=90 => 4/90
    assert disc_orig == pytest.approx(4.0 / 90.0, abs=1e-10)

    # Empty & single-node graphs
    assert compute_global_efficiency_metrics(nx.Graph(), initial_node_count=5) == (0.0, 0.0)
    single = nx.Graph()
    single.add_node(1)
    assert compute_global_efficiency_metrics(single, initial_node_count=5) == (0.0, 0.0)


def test_weighted_efficiency_and_star_hub_removal_behavior() -> None:
    """Removing star hub disconnects all leaves immediately; original graph stays intact."""
    star = nx.star_graph(4)
    for u, v in star.edges():
        star[u][v]["length"] = 200.0

    eff_w_orig, eff_w_surv = compute_global_efficiency_metrics(
        star, initial_node_count=5, weighted=True, weight_attr="length"
    )
    # 4 pairs at length 200m (8 directed) + 6 leaf-leaf pairs at length 400m (12 directed)
    expected_inv_sum = 8.0 / 200.0 + 12.0 / 400.0
    assert eff_w_orig == pytest.approx(expected_inv_sum / 20.0, abs=1e-10)
    assert eff_w_surv == pytest.approx(eff_w_orig, abs=1e-10)

    scores = {0: 1.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    seq = generate_targeted_removal_sequence(star, scores)
    assert seq == [0, 1, 2, 3, 4]

    rows = evaluate_removal_sequence(
        star,
        strategy="betweenness",
        removal_sequence=seq,
        removal_fractions=(0.0, 0.2, 0.4, 1.0),
    )
    assert rows[0]["relative_largest_component_size"] == pytest.approx(1.0)
    assert rows[1]["removed_count"] == 1
    assert rows[1]["largest_component_size"] == 1
    assert rows[1]["relative_largest_component_size"] == pytest.approx(0.2)
    assert rows[1]["connected_components"] == 4
    assert rows[1]["global_efficiency"] == pytest.approx(0.0)
    assert rows[3]["remaining_nodes"] == 0
    assert rows[3]["largest_component_size"] == 0

    # Original graph must never be mutated
    assert star.number_of_nodes() == 5
    assert star.number_of_edges() == 4


def test_removal_counts_and_sequence_validation() -> None:
    """Removal counts must be monotonic and sequence length mismatches must fail."""
    assert compute_removal_counts(100, [0.0, 0.05, 0.10, 0.30]) == [0, 5, 10, 30]
    complete = nx.complete_graph(6)
    s1 = generate_random_removal_sequence(complete, seed=42)
    s2 = generate_random_removal_sequence(complete, seed=42)
    assert s1 == s2

    with pytest.raises(SimulationError, match="do not match graph nodes"):
        generate_targeted_removal_sequence(complete, {0: 1.0, 1: 0.5})


def test_run_robustness_simulation_end_to_end(tmp_path: Path) -> None:
    """Full simulation pipeline must aggregate random repetitions, compute AUC, and plot."""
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
        study_area=StudyAreaSettings("synthetic_barbell", "Synthetic barbell", ("Barbell",)),
        collection=DataCollectionSettings(
            "drive", "graphml", "raw.graphml", "meta.json", True, True, False
        ),
        preprocessing=PreprocessingSettings(),
    )
    analysis_config = AnalysisConfig()
    simulation_config = SimulationConfig(
        use_lcc=True,
        removal_fractions=(0.0, 0.10, 0.20, 0.30),
        random_repetitions=4,
        strategies=("random", "betweenness", "gnn"),
    )

    graph = nx.barbell_graph(5, 1)
    graph.graph["representation"] = "undirected_structural_lcc"
    for node_id in graph.nodes():
        graph.nodes[node_id]["lon"] = 108.21 + 0.001 * node_id
        graph.nodes[node_id]["lat"] = 16.06
    for u, v in graph.edges():
        graph[u][v]["length"] = 100.0
    save_structural_graph(graph, paths.processed_dir / data_config.preprocessing.lcc_graph_filename)

    bc = nx.betweenness_centrality(graph, normalized=True)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "node_id": list(graph.nodes()),
            "betweenness_centrality": [bc[n] for n in graph.nodes()],
        }
    ).to_csv(paths.results_dir / analysis_config.outputs.node_analysis_filename, index=False)

    pred_dir = paths.results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "node_id": list(graph.nodes()),
            "predicted_importance": [bc[n] for n in graph.nodes()],
            "experiment_id": ["exp-sim-test"] * graph.number_of_nodes(),
            "model_name": ["graphsage"] * graph.number_of_nodes(),
        }
    ).to_csv(pred_dir / "node_predictions.csv", index=False)

    result = run_robustness_simulation(app_config, data_config, analysis_config, simulation_config)

    assert result.detailed_csv_path.is_file()
    assert result.summary_csv_path.is_file()
    assert result.auc_json_path.is_file()
    assert result.metadata_path.is_file()
    assert result.plot_path.is_file()

    # 4 random reps * 4 fractions + 1 betweenness * 4 + 1 gnn * 4 = 24 rows
    assert len(result.detailed_df) == 24
    assert len(result.summary_df) == 12

    auc = json.loads(result.auc_json_path.read_text(encoding="utf-8"))
    assert set(auc["strategies"].keys()) == {"random", "betweenness", "gnn"}
    # Bridge node has highest betweenness, so targeted removal fragments faster than random
    assert (
        auc["strategies"]["betweenness"]["auc_lcc_normalized"]
        <= (auc["strategies"]["random"]["auc_lcc_normalized"])
    )
    # Aggregation + AUC helpers also handle summary frames consistently
    re_agg = aggregate_simulation_results(result.detailed_df)
    re_auc = compute_robustness_auc(re_agg)
    assert re_auc == auc
