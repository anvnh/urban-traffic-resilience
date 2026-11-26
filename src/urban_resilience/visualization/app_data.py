"""Non-UI data loaders and simulation services backing Streamlit pages."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import yaml

from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataConfig,
    SimulationConfig,
)
from urban_resilience.database import DatabaseRepository
from urban_resilience.graph import load_structural_graph
from urban_resilience.simulation import (
    SimulationError,
    compute_removal_counts,
    compute_robustness_auc,
    evaluate_removal_sequence,
    generate_random_removal_sequence,
    generate_targeted_removal_sequence,
)
from urban_resilience.simulation.robustness import aggregate_simulation_results

logger = logging.getLogger(__name__)


class VisualizationError(RuntimeError):
    """Raised when required application artifacts are missing or malformed."""


@dataclass(frozen=True)
class PipelineReadiness:
    """Diagnostic status of persisted database and processed research artifacts."""

    database_exists: bool
    database_path: Path
    dataset_count: int
    node_analysis_rows: int
    experiment_rows: int
    prediction_rows: int
    simulation_run_count: int
    lcc_graph_exists: bool
    missing_items: tuple[str, ...]


def _resolve_db_path(app_config: AppConfig) -> Path:
    return app_config.paths.database_path or (app_config.paths.data_dir / "urban_resilience.sqlite")


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _load_nodes_and_edges(
    app_config: AppConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes_path = app_config.paths.processed_dir / "nodes.csv"
    edges_path = app_config.paths.processed_dir / "edges.csv"
    if not nodes_path.is_file():
        raise VisualizationError(
            f"Missing processed nodes table '{nodes_path}'. "
            "Run `uv run python scripts/preprocess_data.py` first."
        )
    if not edges_path.is_file():
        raise VisualizationError(
            f"Missing processed edges table '{edges_path}'. "
            "Run `uv run python scripts/preprocess_data.py` first."
        )
    return pd.read_csv(nodes_path), pd.read_csv(edges_path)


def get_pipeline_readiness(
    app_config: AppConfig,
    data_config: DataConfig,
) -> PipelineReadiness:
    """Inspect SQLite persistence and required processed artifacts without mutating state."""
    db_path = _resolve_db_path(app_config)
    dataset_id = data_config.study_area.name
    lcc_path = app_config.paths.processed_dir / "road_network_lcc.graphml"

    missing: list[str] = []
    if not lcc_path.is_file():
        missing.append("Processed LCC GraphML (`uv run python scripts/preprocess_data.py`)")

    if not db_path.is_file():
        missing.append("SQLite database (`uv run python scripts/build_database.py`)")
        return PipelineReadiness(
            database_exists=False,
            database_path=db_path,
            dataset_count=0,
            node_analysis_rows=0,
            experiment_rows=0,
            prediction_rows=0,
            simulation_run_count=0,
            lcc_graph_exists=lcc_path.is_file(),
            missing_items=tuple(missing),
        )

    repo = DatabaseRepository(db_path)
    datasets = repo.list_datasets()
    node_df = repo.query_node_analysis(dataset_id)
    exp_df = repo.query_model_experiments(dataset_id)
    sel = exp_df[exp_df["is_selected_gnn"] == 1]
    pred_rows = 0
    if not sel.empty:
        pred_rows = len(repo.query_node_predictions(str(sel.iloc[0]["experiment_id"])))
    sims = repo.list_simulation_runs(dataset_id)

    if not datasets:
        missing.append("Dataset records (`uv run python scripts/build_database.py`)")
    if node_df.empty:
        missing.append("Node analysis rows (`uv run python scripts/analyze_network.py`)")
    if exp_df.empty:
        missing.append("Experiment rows (`uv run python scripts/run_experiments.py`)")
    if pred_rows == 0:
        missing.append("GNN predictions (`uv run python scripts/predict.py`)")
    if not sims:
        missing.append("Simulation runs (`uv run python scripts/run_simulation.py`)")

    return PipelineReadiness(
        database_exists=True,
        database_path=db_path,
        dataset_count=len(datasets),
        node_analysis_rows=len(node_df),
        experiment_rows=len(exp_df),
        prediction_rows=pred_rows,
        simulation_run_count=len(sims),
        lcc_graph_exists=lcc_path.is_file(),
        missing_items=tuple(missing),
    )


def _require_repo_dataset(app_config: AppConfig, dataset_id: str) -> DatabaseRepository:
    db_path = _resolve_db_path(app_config)
    if not db_path.is_file():
        raise VisualizationError(
            f"SQLite database not found at '{db_path}'. "
            "Run `uv run python scripts/build_database.py` to populate it."
        )
    repo = DatabaseRepository(db_path)
    if not repo.list_datasets():
        raise VisualizationError(
            f"No dataset records found in '{db_path}'. "
            "Run `uv run python scripts/build_database.py` first."
        )
    return repo


def load_overview_payload(
    app_config: AppConfig,
    data_config: DataConfig,
) -> dict[str, Any]:
    """Load dataset metadata, preprocessing summary, graph statistics, and map tables."""
    dataset_id = data_config.study_area.name
    repo = _require_repo_dataset(app_config, dataset_id)
    datasets = {d["dataset_id"]: d for d in repo.list_datasets()}
    dataset = datasets.get(dataset_id) or next(iter(datasets.values()))
    graph_stats = repo.get_graph_statistics(dataset["dataset_id"])
    if graph_stats is None:
        raise VisualizationError(
            f"Graph statistics missing for '{dataset['dataset_id']}'. "
            "Run `uv run python scripts/analyze_network.py` and `scripts/build_database.py`."
        )

    nodes_df, edges_df = _load_nodes_and_edges(app_config)
    lcc_nodes_df = nodes_df[nodes_df["in_lcc"] == True].copy()  # noqa: E712
    lcc_ids = set(int(nid) for nid in lcc_nodes_df["node_id"])
    lcc_edges_df = edges_df[edges_df["u"].isin(lcc_ids) & edges_df["v"].isin(lcc_ids)].copy()

    critical_path = app_config.paths.results_dir / "critical_intersections.csv"
    critical_df = pd.read_csv(critical_path) if critical_path.is_file() else pd.DataFrame()
    prep_summary = _read_json_optional(
        app_config.paths.processed_dir / "preprocessing_summary.json"
    )

    return {
        "dataset": dataset,
        "places": json.loads(dataset["places_json"]),
        "graph_statistics": graph_stats,
        "preprocessing_summary": prep_summary,
        "nodes_df": lcc_nodes_df,
        "edges_df": lcc_edges_df,
        "critical_df": critical_df,
    }


def load_analysis_payload(
    app_config: AppConfig,
    data_config: DataConfig,
    analysis_config: AnalysisConfig,
) -> dict[str, Any]:
    """Load node centralities, Louvain communities, and structural edges."""
    dataset_id = data_config.study_area.name
    repo = _require_repo_dataset(app_config, dataset_id)
    node_df = repo.query_node_analysis(dataset_id)
    if node_df.empty:
        raise VisualizationError(
            "Node analysis table is empty. Run `uv run python scripts/analyze_network.py` "
            "followed by `uv run python scripts/build_database.py`."
        )

    _, edges_df = _load_nodes_and_edges(app_config)
    lcc_ids = set(int(nid) for nid in node_df["node_id"])
    lcc_edges_df = edges_df[edges_df["u"].isin(lcc_ids) & edges_df["v"].isin(lcc_ids)].copy()

    comm_summary = _read_json_optional(
        app_config.paths.results_dir / analysis_config.outputs.community_summary_filename
    )
    graph_stats = repo.get_graph_statistics(dataset_id) or {}
    return {
        "node_df": node_df,
        "edges_df": lcc_edges_df,
        "community_summary": comm_summary,
        "graph_statistics": graph_stats,
    }


def load_prediction_payload(
    app_config: AppConfig,
    data_config: DataConfig,
) -> dict[str, Any]:
    """Load selected GNN metadata, node predictions merged with coordinates, and test metrics."""
    dataset_id = data_config.study_area.name
    repo = _require_repo_dataset(app_config, dataset_id)
    exp_df = repo.query_model_experiments(dataset_id)
    if exp_df.empty:
        raise VisualizationError(
            "No model experiments recorded in SQLite. Run "
            "`uv run python scripts/run_experiments.py` and `scripts/build_database.py`."
        )

    selected = exp_df[exp_df["is_selected_gnn"] == 1]
    exp_row = selected.iloc[0].to_dict() if not selected.empty else exp_df.iloc[0].to_dict()
    exp_id = str(exp_row["experiment_id"])

    pred_df = repo.query_node_predictions(exp_id)
    if pred_df.empty:
        raise VisualizationError(
            f"No node predictions stored for experiment '{exp_id}'. "
            "Run `uv run python scripts/predict.py` and `uv run python scripts/build_database.py`."
        )

    node_df = repo.query_node_analysis(dataset_id)
    merged = pred_df.merge(
        node_df[["node_id", "lon", "lat", "degree", "community_id"]],
        on="node_id",
        how="left",
    )

    _, edges_df = _load_nodes_and_edges(app_config)
    lcc_ids = set(int(nid) for nid in node_df["node_id"])
    lcc_edges_df = edges_df[edges_df["u"].isin(lcc_ids) & edges_df["v"].isin(lcc_ids)].copy()

    pred_meta = _read_json_optional(
        app_config.paths.results_dir / "predictions" / "prediction_metadata.json"
    )
    final_eval = _read_json_optional(
        app_config.paths.results_dir / "evaluation" / "final_evaluation.json"
    )
    return {
        "experiment": exp_row,
        "predictions_df": merged,
        "nodes_df": node_df,
        "edges_df": lcc_edges_df,
        "prediction_metadata": pred_meta,
        "final_evaluation": final_eval,
    }


def load_evaluation_payload(
    app_config: AppConfig,
    data_config: DataConfig,
) -> dict[str, Any]:
    """Load validation search runs, multi-seed summaries, and isolated final test evaluation."""
    dataset_id = data_config.study_area.name
    repo = _require_repo_dataset(app_config, dataset_id)
    exp_df = repo.query_model_experiments(dataset_id)

    seed_summary_path = app_config.paths.results_dir / "experiments" / "seed_summary.csv"
    seed_summary_df = (
        pd.read_csv(seed_summary_path) if seed_summary_path.is_file() else pd.DataFrame()
    )

    final_test_path = app_config.paths.results_dir / "evaluation" / "final_test_comparison.csv"
    final_test_df = pd.read_csv(final_test_path) if final_test_path.is_file() else pd.DataFrame()

    best_model = _read_json_optional(
        app_config.paths.results_dir / "experiments" / "best_model.json"
    )
    final_eval = _read_json_optional(
        app_config.paths.results_dir / "evaluation" / "final_evaluation.json"
    )
    return {
        "experiments_df": exp_df,
        "seed_summary_df": seed_summary_df,
        "final_test_df": final_test_df,
        "best_model": best_model,
        "final_evaluation": final_eval,
    }


def load_experiment_details(app_config: AppConfig, experiment_id: str) -> dict[str, Any]:
    """Load training history CSV, YAML config, and metadata for one experiment directory."""
    exp_dir = app_config.paths.results_dir / "experiments" / experiment_id
    if not exp_dir.is_dir():
        hist_alt = app_config.paths.results_dir / experiment_id
        if hist_alt.is_dir():
            exp_dir = hist_alt
        else:
            return {"history_df": pd.DataFrame(), "config": {}, "metadata": {}}

    hist_path = exp_dir / "training_history.csv"
    cfg_path = exp_dir / "config.yaml"
    meta_path = exp_dir / "metadata.json"
    if not meta_path.is_file():
        meta_path = exp_dir / "experiment_metadata.json"

    history_df = pd.read_csv(hist_path) if hist_path.is_file() else pd.DataFrame()
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    metadata = _read_json_optional(meta_path)
    return {
        "history_df": history_df,
        "config": config if isinstance(config, dict) else {},
        "metadata": metadata,
    }


def load_simulation_payload(
    app_config: AppConfig,
    data_config: DataConfig,
    simulation_config: SimulationConfig,
) -> dict[str, Any]:
    """Load persisted simulation runs, curves, AUC summaries, and graph context."""
    dataset_id = data_config.study_area.name
    repo = _require_repo_dataset(app_config, dataset_id)
    runs = repo.list_simulation_runs(dataset_id)
    if not runs:
        raise VisualizationError(
            "No simulation runs stored in SQLite. Run `uv run python scripts/run_simulation.py` "
            "and `uv run python scripts/build_database.py`."
        )

    latest_run = runs[0]
    summary_df = repo.query_simulation_summary(str(latest_run["simulation_id"]))
    node_df = repo.query_node_analysis(dataset_id)
    _, edges_df = _load_nodes_and_edges(app_config)
    lcc_ids = set(int(nid) for nid in node_df["node_id"])
    lcc_edges_df = edges_df[edges_df["u"].isin(lcc_ids) & edges_df["v"].isin(lcc_ids)].copy()

    exp_df = repo.query_model_experiments(dataset_id)
    selected = exp_df[exp_df["is_selected_gnn"] == 1]
    pred_df = (
        repo.query_node_predictions(str(selected.iloc[0]["experiment_id"]))
        if not selected.empty
        else pd.DataFrame()
    )

    auc_summary = json.loads(latest_run["auc_json"])
    metadata = json.loads(latest_run["metadata_json"])
    graph_path = app_config.paths.processed_dir / "road_network_lcc.graphml"
    graph = load_structural_graph(graph_path) if graph_path.is_file() else None

    return {
        "run": latest_run,
        "summary_df": summary_df,
        "auc_summary": auc_summary,
        "metadata": metadata,
        "node_df": node_df,
        "edges_df": lcc_edges_df,
        "predictions_df": pred_df,
        "graph": graph,
        "default_fractions": list(simulation_config.removal_fractions),
    }


def _build_removal_sequence(
    graph: nx.Graph,
    *,
    strategy: str,
    node_analysis_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    seed: int = 42,
) -> list[int]:
    """Construct a deterministic node removal sequence for a given disruption strategy."""
    if strategy == "random":
        return [int(nid) for nid in generate_random_removal_sequence(graph, seed=seed)]
    if strategy == "betweenness":
        bt_scores = {
            int(row.node_id): float(row.betweenness_centrality)
            for row in node_analysis_df[["node_id", "betweenness_centrality"]].itertuples(
                index=False
            )
        }
        return [int(nid) for nid in generate_targeted_removal_sequence(graph, bt_scores)]
    if strategy == "gnn":
        if predictions_df.empty:
            raise VisualizationError("GNN predictions table is empty; cannot compute GNN ranking.")
        gnn_scores = {
            int(row.node_id): float(row.predicted_importance)
            for row in predictions_df[["node_id", "predicted_importance"]].itertuples(index=False)
        }
        return [int(nid) for nid in generate_targeted_removal_sequence(graph, gnn_scores)]
    raise VisualizationError(f"Unsupported disruption strategy '{strategy}'.")


def compute_disruption_snapshot(
    graph: nx.Graph,
    *,
    strategy: str,
    removed_fraction: float,
    node_analysis_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Compute exact removed node list and surviving LCC nodes at ``removed_fraction``."""
    seq = _build_removal_sequence(
        graph,
        strategy=strategy,
        node_analysis_df=node_analysis_df,
        predictions_df=predictions_df,
        seed=base_seed,
    )

    k_remove = compute_removal_counts(graph.number_of_nodes(), [removed_fraction])[0]
    removed_ids = seq[:k_remove]
    removed_set = set(removed_ids)
    surviving_nodes = set(int(nid) for nid in graph.nodes()) - removed_set

    if not surviving_nodes:
        lcc_ids: set[int] = set()
        components = 0
    else:
        sub = graph.subgraph(surviving_nodes)
        comps = list(nx.connected_components(sub))
        components = len(comps)
        lcc_ids = {int(nid) for nid in max(comps, key=len)} if comps else set()

    removed_meta = node_analysis_df[node_analysis_df["node_id"].isin(removed_set)].copy()
    order_map = {nid: step for step, nid in enumerate(removed_ids, start=1)}
    removed_meta["removal_step"] = removed_meta["node_id"].map(order_map)
    if not predictions_df.empty:
        removed_meta = removed_meta.merge(
            predictions_df[["node_id", "predicted_importance", "predicted_rank"]],
            on="node_id",
            how="left",
        )
    removed_meta = removed_meta.sort_values("removal_step").reset_index(drop=True)

    return {
        "strategy": strategy,
        "removed_fraction": removed_fraction,
        "removed_count": k_remove,
        "remaining_nodes": len(surviving_nodes),
        "lcc_size": len(lcc_ids),
        "relative_lcc_size": len(lcc_ids) / max(1, graph.number_of_nodes()),
        "connected_components": components,
        "removed_node_ids": removed_ids,
        "surviving_lcc_node_ids": lcc_ids,
        "removed_nodes_df": removed_meta,
    }


def run_custom_simulation(
    graph: nx.Graph,
    *,
    dataset_id: str,
    strategies: Sequence[str],
    removal_fractions: Sequence[float],
    random_repetitions: int,
    base_seed: int,
    weighted_efficiency: bool,
    node_analysis_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> dict[str, Any]:
    """Execute an on-demand disruption simulation without overwriting disk artifacts."""
    if not strategies:
        raise VisualizationError("Select at least one disruption strategy.")
    fractions = sorted({round(float(f), 4) for f in removal_fractions})
    if not fractions or fractions[0] > 0.0:
        fractions = [0.0, *fractions]

    all_rows: list[dict[str, Any]] = []
    for strategy in strategies:
        if strategy not in {"random", "betweenness", "gnn"}:
            raise SimulationError(f"Unsupported strategy '{strategy}'.")

        reps = random_repetitions if strategy == "random" else 1
        exp_id = (
            "phase04-exact-betweenness"
            if strategy == "betweenness"
            else (
                str(predictions_df["experiment_id"].iloc[0])
                if strategy == "gnn" and "experiment_id" in predictions_df.columns
                else None
            )
        )
        for rep in range(reps):
            seed = base_seed + rep
            seq = _build_removal_sequence(
                graph,
                strategy=strategy,
                node_analysis_df=node_analysis_df,
                predictions_df=predictions_df,
                seed=seed,
            )
            all_rows.extend(
                evaluate_removal_sequence(
                    graph,
                    strategy=strategy,
                    removal_sequence=seq,
                    removal_fractions=fractions,
                    compute_efficiency=True,
                    weighted_efficiency=weighted_efficiency,
                    weight_attr="length",
                    primary_efficiency_normalization="original_network_size",
                    ranking_type="random" if strategy == "random" else "static",
                    random_seed=seed if strategy == "random" else None,
                    repetition_idx=rep,
                    dataset_id=dataset_id,
                    experiment_id=exp_id,
                )
            )

    detailed_df = pd.DataFrame(all_rows)
    summary_df = aggregate_simulation_results(detailed_df)
    auc_summary = compute_robustness_auc(summary_df)
    return {
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "detailed_df": detailed_df,
        "summary_df": summary_df,
        "auc_summary": auc_summary,
        "removal_fractions": fractions,
    }
