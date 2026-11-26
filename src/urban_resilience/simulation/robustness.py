"""Progressive node removal strategies, global efficiency, and resilience simulation."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataConfig,
    SimulationConfig,
)
from urban_resilience.graph import GraphProcessingError, load_structural_graph
from urban_resilience.utils.paths import ensure_directory

logger = logging.getLogger(__name__)


class SimulationError(RuntimeError):
    """Raised when resilience simulation inputs, sequences, or execution fail."""


@dataclass(frozen=True)
class SimulationResult:
    """Artifacts and summary tables produced by network robustness simulation."""

    detailed_df: pd.DataFrame
    summary_df: pd.DataFrame
    auc_summary: dict[str, Any]
    metadata: dict[str, Any]
    detailed_csv_path: Path
    summary_csv_path: Path
    auc_json_path: Path
    metadata_path: Path
    plot_path: Path


def _node_sort_key(node_id: Any) -> tuple[int, Any]:
    if isinstance(node_id, int) and not isinstance(node_id, bool):
        return (0, node_id)
    return (1, str(node_id))


def compute_removal_counts(num_nodes: int, fractions: Sequence[float]) -> list[int]:
    """Convert non-decreasing fractions in [0, 1] into monotonic integer removal counts.

    Uses ``round(q * N)`` clamped to ``[0, N]`` and enforces monotonicity.
    """
    if num_nodes < 0:
        raise SimulationError(f"num_nodes must be non-negative, got {num_nodes}.")
    counts: list[int] = []
    for fraction in fractions:
        if not (0.0 <= fraction <= 1.0):
            raise SimulationError(f"Removal fraction must be in [0.0, 1.0], got {fraction}.")
        count = min(num_nodes, max(0, round(fraction * num_nodes)))
        if counts and count < counts[-1]:
            count = counts[-1]
        counts.append(count)
    return counts


def generate_random_removal_sequence(graph: nx.Graph, seed: int) -> list[Any]:
    """Generate a reproducible random permutation over all nodes in ``graph``."""
    ordered_nodes = sorted(graph.nodes(), key=_node_sort_key)
    rng = np.random.default_rng(seed)
    perm_indices = rng.permutation(len(ordered_nodes))
    return [ordered_nodes[int(idx)] for idx in perm_indices]


def generate_targeted_removal_sequence(
    graph: nx.Graph,
    importance_scores: Mapping[Any, float],
) -> list[Any]:
    """Generate a static descending-importance node sequence with deterministic tie-breaking."""
    graph_nodes = set(graph.nodes())
    score_nodes = set(importance_scores.keys())
    if graph_nodes != score_nodes:
        missing = len(graph_nodes - score_nodes)
        extra = len(score_nodes - graph_nodes)
        raise SimulationError(
            f"Importance score keys do not match graph nodes (missing={missing}, extra={extra})."
        )

    for node_id, score in importance_scores.items():
        if not math.isfinite(float(score)):
            raise SimulationError(f"Non-finite importance score for node {node_id!r}: {score!r}.")

    return sorted(
        graph_nodes,
        key=lambda node_id: (-float(importance_scores[node_id]), _node_sort_key(node_id)),
    )


def compute_global_efficiency_metrics(
    graph: nx.Graph,
    *,
    initial_node_count: int,
    weighted: bool = False,
    weight_attr: str = "length",
    batch_size: int = 512,
) -> tuple[float, float]:
    """Compute exact unweighted or distance-weighted global efficiency via SciPy sparse paths.

    Disconnected node pairs contribute zero efficiency. Returns both:
    - ``efficiency_original_norm``: sum of ``1 / d(i, j)`` / ``(N_initial * (N_initial - 1))``.
    - ``efficiency_surviving_norm``: sum of ``1 / d(i, j)`` / ``(N_surviving * (N_surviving - 1))``.

    The surviving-node unweighted metric matches ``networkx.global_efficiency(graph)`` identically.
    """
    n_surviving = graph.number_of_nodes()
    if n_surviving < 2 or graph.number_of_edges() == 0:
        return 0.0, 0.0

    if weighted:
        for u, v, attrs in graph.edges(data=True):
            raw_w = attrs.get(weight_attr)
            if raw_w is None:
                raise SimulationError(
                    f"Weighted efficiency requested, but edge ({u!r}, {v!r}) lacks '{weight_attr}'."
                )
            numeric_w = float(raw_w)
            if not math.isfinite(numeric_w) or numeric_w <= 0.0:
                raise SimulationError(
                    f"Edge ({u!r}, {v!r}) has non-positive '{weight_attr}' weight {raw_w!r}; "
                    "distance-weighted efficiency requires strictly positive lengths."
                )

    adj = nx.to_scipy_sparse_array(
        graph,
        format="csr",
        weight=weight_attr if weighted else None,
        dtype=np.float64,
    )

    inverse_sum = 0.0
    for start in range(0, n_surviving, batch_size):
        stop = min(start + batch_size, n_surviving)
        indices = np.arange(start, stop, dtype=np.int64)
        dist_chunk = shortest_path(
            adj,
            directed=False,
            unweighted=not weighted,
            indices=indices,
        )
        # Zero out diagonal entries (i == j) and disconnected/infinite pairs
        for local_row, global_col in enumerate(range(start, stop)):
            dist_chunk[local_row, global_col] = np.inf
        valid = np.isfinite(dist_chunk) & (dist_chunk > 0.0)
        inverse_sum += float(np.sum(1.0 / dist_chunk[valid]))

    surviving_denom = float(n_surviving * (n_surviving - 1))
    eff_surviving = inverse_sum / surviving_denom if surviving_denom > 0.0 else 0.0

    if initial_node_count >= 2:
        eff_original = inverse_sum / float(initial_node_count * (initial_node_count - 1))
    else:
        eff_original = 0.0

    return eff_original, eff_surviving


def evaluate_removal_sequence(
    graph: nx.Graph,
    *,
    strategy: str,
    removal_sequence: Sequence[Any],
    removal_fractions: Sequence[float],
    compute_efficiency: bool = True,
    weighted_efficiency: bool = False,
    weight_attr: str = "length",
    primary_efficiency_normalization: str = "original_network_size",
    ranking_type: str = "static",
    random_seed: int | None = None,
    repetition_idx: int = 0,
    dataset_id: str = "unknown",
    experiment_id: str | None = None,
) -> list[dict[str, Any]]:
    """Evaluate structural connectivity and efficiency along prefixes of ``removal_sequence``.

    Never mutates ``graph``; evaluates read-only subgraph views of surviving nodes.
    """
    initial_nodes = graph.number_of_nodes()
    if len(removal_sequence) != initial_nodes:
        raise SimulationError(
            f"Removal sequence length ({len(removal_sequence)}) must equal initial node count "
            f"({initial_nodes})."
        )

    counts = compute_removal_counts(initial_nodes, removal_fractions)
    all_nodes_set = set(graph.nodes())
    rows: list[dict[str, Any]] = []

    for fraction, k_remove in zip(removal_fractions, counts, strict=True):
        removed_prefix = set(removal_sequence[:k_remove])
        surviving_nodes = all_nodes_set - removed_prefix
        sub = graph.subgraph(surviving_nodes)

        remaining_nodes = sub.number_of_nodes()
        remaining_edges = sub.number_of_edges()

        if remaining_nodes == 0:
            lcc_size = 0
            connected_components = 0
            rel_lcc = 0.0
            eff_orig = 0.0
            eff_surv = 0.0
        else:
            components = list(nx.connected_components(sub))
            connected_components = len(components)
            lcc_size = max(len(comp) for comp in components)
            rel_lcc = float(lcc_size / initial_nodes) if initial_nodes > 0 else 0.0

            if compute_efficiency:
                eff_orig, eff_surv = compute_global_efficiency_metrics(
                    sub,
                    initial_node_count=initial_nodes,
                    weighted=weighted_efficiency,
                    weight_attr=weight_attr,
                )
            else:
                eff_orig, eff_surv = float("nan"), float("nan")

        primary_eff = (
            eff_orig if primary_efficiency_normalization == "original_network_size" else eff_surv
        )

        rows.append(
            {
                "strategy": strategy,
                "ranking_type": ranking_type,
                "repetition": repetition_idx,
                "removed_fraction": float(fraction),
                "removed_count": int(k_remove),
                "remaining_nodes": int(remaining_nodes),
                "remaining_edges": int(remaining_edges),
                "largest_component_size": int(lcc_size),
                "relative_largest_component_size": rel_lcc,
                "connected_components": int(connected_components),
                "global_efficiency": primary_eff,
                "global_efficiency_original_norm": eff_orig,
                "global_efficiency_surviving_norm": eff_surv,
                "random_seed": random_seed,
                "dataset_id": dataset_id,
                "experiment_id": experiment_id,
            }
        )
    return rows


def aggregate_simulation_results(detailed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated runs per ``(strategy, removed_fraction)`` with mean, std, min, and max."""
    if detailed_df.empty:
        return pd.DataFrame()

    metric_cols = [
        "removed_count",
        "remaining_nodes",
        "remaining_edges",
        "largest_component_size",
        "relative_largest_component_size",
        "connected_components",
        "global_efficiency",
        "global_efficiency_original_norm",
        "global_efficiency_surviving_norm",
    ]
    rows: list[dict[str, Any]] = []
    for (strategy, fraction), group in detailed_df.groupby(
        ["strategy", "removed_fraction"], sort=True
    ):
        row: dict[str, Any] = {
            "strategy": strategy,
            "ranking_type": group["ranking_type"].iloc[0],
            "removed_fraction": float(fraction),
            "run_count": int(len(group)),
        }
        for col in metric_cols:
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            if vals.empty:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
                row[f"{col}_min"] = None
                row[f"{col}_max"] = None
            else:
                row[f"{col}_mean"] = float(vals.mean())
                row[f"{col}_std"] = float(vals.std(ddof=0))
                row[f"{col}_min"] = float(vals.min())
                row[f"{col}_max"] = float(vals.max())
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["strategy", "removed_fraction"]).reset_index(drop=True)


def compute_robustness_auc(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Compute trapezoidal Area Under the Curve (raw and interval-normalized) per strategy."""
    if summary_df.empty:
        return {"strategies": {}}

    per_strategy: dict[str, Any] = {}
    q_min = float(summary_df["removed_fraction"].min())
    q_max = float(summary_df["removed_fraction"].max())
    interval_width = q_max - q_min

    for strategy, group in summary_df.groupby("strategy", sort=True):
        ordered = group.sort_values("removed_fraction")
        q_vals = ordered["removed_fraction"].to_numpy(dtype=np.float64)
        s_vals = ordered["relative_largest_component_size_mean"].to_numpy(dtype=np.float64)
        e_vals = ordered["global_efficiency_mean"].to_numpy(dtype=np.float64)

        s_auc_raw = (
            float(np.trapezoid(s_vals, q_vals))
            if hasattr(np, "trapezoid")
            else float(np.trapz(s_vals, q_vals))
        )
        s_auc_norm = s_auc_raw / interval_width if interval_width > 0.0 else float(s_vals[0])

        if np.isfinite(e_vals).all():
            e_auc_raw = (
                float(np.trapezoid(e_vals, q_vals))
                if hasattr(np, "trapezoid")
                else float(np.trapz(e_vals, q_vals))
            )
            e_auc_norm = e_auc_raw / interval_width if interval_width > 0.0 else float(e_vals[0])
        else:
            e_auc_raw = None
            e_auc_norm = None

        per_strategy[str(strategy)] = {
            "auc_lcc_raw": s_auc_raw,
            "auc_lcc_normalized": s_auc_norm,
            "auc_efficiency_raw": e_auc_raw,
            "auc_efficiency_normalized": e_auc_norm,
            "final_relative_lcc_at_q_max": float(s_vals[-1]),
            "final_efficiency_at_q_max": float(e_vals[-1]) if np.isfinite(e_vals[-1]) else None,
        }

    return {
        "integration_method": "trapezoidal",
        "interval": [q_min, q_max],
        "interval_width": interval_width,
        "normalization": "divided_by_interval_width",
        "strategies": per_strategy,
    }


def plot_robustness_curves(
    summary_df: pd.DataFrame,
    output_path: Path,
    *,
    efficiency_label: str = "Global Network Efficiency (Original Size Norm.)",
) -> Path:
    """Plot LCC connectivity and global efficiency degradation curves across strategies."""
    ensure_directory(output_path.parent)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    styles = {
        "random": {"label": "Random Failure (mean ± 1 std)", "color": "#4a5568", "marker": "o"},
        "betweenness": {
            "label": "Centrality-Based (Betweenness, Static)",
            "color": "#c53030",
            "marker": "s",
        },
        "gnn": {"label": "GNN-Based (Static Prediction)", "color": "#2b6cb0", "marker": "^"},
    }

    for strategy, group in summary_df.groupby("strategy", sort=True):
        ordered = group.sort_values("removed_fraction")
        q_pct = ordered["removed_fraction"].to_numpy(dtype=np.float64) * 100.0
        style = styles.get(
            str(strategy), {"label": str(strategy), "color": "#2f855a", "marker": "d"}
        )

        s_mean = ordered["relative_largest_component_size_mean"].to_numpy(dtype=np.float64)
        s_std = ordered["relative_largest_component_size_std"].to_numpy(dtype=np.float64)
        axes[0].plot(
            q_pct,
            s_mean,
            marker=style["marker"],
            linewidth=2.0,
            color=style["color"],
            label=style["label"],
        )
        if np.any(s_std > 0.0):
            axes[0].fill_between(
                q_pct,
                np.clip(s_mean - s_std, 0.0, 1.0),
                np.clip(s_mean + s_std, 0.0, 1.0),
                color=style["color"],
                alpha=0.18,
            )

        e_mean = pd.to_numeric(ordered["global_efficiency_mean"], errors="coerce").to_numpy()
        e_std = pd.to_numeric(ordered["global_efficiency_std"], errors="coerce").to_numpy()
        if np.isfinite(e_mean).all():
            axes[1].plot(
                q_pct,
                e_mean,
                marker=style["marker"],
                linewidth=2.0,
                color=style["color"],
                label=style["label"],
            )
            if np.isfinite(e_std).all() and np.any(e_std > 0.0):
                axes[1].fill_between(
                    q_pct,
                    np.maximum(0.0, e_mean - e_std),
                    e_mean + e_std,
                    color=style["color"],
                    alpha=0.18,
                )

    axes[0].set_title("Relative Largest Connected Component S(q)")
    axes[0].set_xlabel("Removed Nodes (%)")
    axes[0].set_ylabel("S(q) = N_lcc(q) / N_initial")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title(efficiency_label)
    axes[1].set_xlabel("Removed Nodes (%)")
    axes[1].set_ylabel("Global Efficiency")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _load_importance_scores(
    csv_path: Path,
    score_col: str,
) -> tuple[dict[Any, float], pd.DataFrame]:
    if not csv_path.is_file():
        raise SimulationError(f"Required input CSV not found: '{csv_path}'.")
    df = pd.read_csv(csv_path)
    if "node_id" not in df.columns or score_col not in df.columns:
        raise SimulationError(f"CSV '{csv_path}' must contain columns 'node_id' and '{score_col}'.")
    if df["node_id"].duplicated().any():
        raise SimulationError(f"CSV '{csv_path}' contains duplicate 'node_id' values.")
    scores = {
        int(row.node_id): float(getattr(row, score_col)) for row in df.itertuples(index=False)
    }
    return scores, df


def run_robustness_simulation(
    app_config: AppConfig,
    data_config: DataConfig,
    analysis_config: AnalysisConfig,
    simulation_config: SimulationConfig,
    *,
    graph_path: Path | None = None,
    node_analysis_path: Path | None = None,
    predictions_path: Path | None = None,
) -> SimulationResult:
    """Run progressive node removal experiments across random, centrality, and GNN strategies.

    All strategies evaluate the identical initial structural graph without modifying it
    in place. Random failures repeat across multiple deterministic seeds while targeted
    strategies use pre-disruption static rankings.
    """
    if graph_path is not None:
        resolved_graph_path = graph_path
    elif simulation_config.use_lcc:
        resolved_graph_path = (
            app_config.paths.processed_dir / data_config.preprocessing.lcc_graph_filename
        )
    else:
        resolved_graph_path = (
            app_config.paths.interim_dir / data_config.preprocessing.undirected_graph_filename
        )

    try:
        graph = load_structural_graph(resolved_graph_path)
    except GraphProcessingError as exc:
        raise SimulationError(f"Unable to load simulation graph: {exc}") from exc

    if graph.number_of_nodes() == 0:
        raise SimulationError("Cannot run robustness simulation on an empty graph.")

    resolved_analysis_csv = (
        node_analysis_path
        or app_config.paths.results_dir / analysis_config.outputs.node_analysis_filename
    )
    resolved_pred_csv = (
        predictions_path or app_config.paths.results_dir / "predictions" / "node_predictions.csv"
    )

    dataset_id = data_config.study_area.name
    base_seed = app_config.project.random_seed
    all_rows: list[dict[str, Any]] = []
    gnn_experiment_id: str | None = None
    gnn_model_name: str | None = None

    for strategy in simulation_config.strategies:
        if strategy == "random":
            logger.info(
                "Simulating 'random' node failures across %d repetitions (base_seed=%d).",
                simulation_config.random_repetitions,
                base_seed,
            )
            for rep in range(simulation_config.random_repetitions):
                rep_seed = base_seed + rep
                seq = generate_random_removal_sequence(graph, seed=rep_seed)
                all_rows.extend(
                    evaluate_removal_sequence(
                        graph,
                        strategy="random",
                        removal_sequence=seq,
                        removal_fractions=simulation_config.removal_fractions,
                        compute_efficiency=simulation_config.efficiency.enabled,
                        weighted_efficiency=simulation_config.efficiency.weighted,
                        weight_attr=simulation_config.efficiency.weight_attr,
                        primary_efficiency_normalization=simulation_config.efficiency.normalization,
                        ranking_type="random",
                        random_seed=rep_seed,
                        repetition_idx=rep,
                        dataset_id=dataset_id,
                        experiment_id=None,
                    )
                )

        elif strategy == "betweenness":
            logger.info("Simulating 'betweenness' static targeted removal.")
            bt_scores, _ = _load_importance_scores(resolved_analysis_csv, "betweenness_centrality")
            seq = generate_targeted_removal_sequence(graph, bt_scores)
            all_rows.extend(
                evaluate_removal_sequence(
                    graph,
                    strategy="betweenness",
                    removal_sequence=seq,
                    removal_fractions=simulation_config.removal_fractions,
                    compute_efficiency=simulation_config.efficiency.enabled,
                    weighted_efficiency=simulation_config.efficiency.weighted,
                    weight_attr=simulation_config.efficiency.weight_attr,
                    primary_efficiency_normalization=simulation_config.efficiency.normalization,
                    ranking_type=simulation_config.ranking_type,
                    random_seed=None,
                    repetition_idx=0,
                    dataset_id=dataset_id,
                    experiment_id="phase04-exact-betweenness",
                )
            )

        elif strategy == "gnn":
            logger.info("Simulating 'gnn' static targeted removal.")
            gnn_scores, pred_df = _load_importance_scores(resolved_pred_csv, "predicted_importance")
            if "experiment_id" in pred_df.columns and not pred_df.empty:
                gnn_experiment_id = str(pred_df["experiment_id"].iloc[0])
            if "model_name" in pred_df.columns and not pred_df.empty:
                gnn_model_name = str(pred_df["model_name"].iloc[0])

            seq = generate_targeted_removal_sequence(graph, gnn_scores)
            all_rows.extend(
                evaluate_removal_sequence(
                    graph,
                    strategy="gnn",
                    removal_sequence=seq,
                    removal_fractions=simulation_config.removal_fractions,
                    compute_efficiency=simulation_config.efficiency.enabled,
                    weighted_efficiency=simulation_config.efficiency.weighted,
                    weight_attr=simulation_config.efficiency.weight_attr,
                    primary_efficiency_normalization=simulation_config.efficiency.normalization,
                    ranking_type=simulation_config.ranking_type,
                    random_seed=None,
                    repetition_idx=0,
                    dataset_id=dataset_id,
                    experiment_id=gnn_experiment_id,
                )
            )

    detailed_df = pd.DataFrame(all_rows)
    summary_df = aggregate_simulation_results(detailed_df)
    auc_summary = compute_robustness_auc(summary_df)

    sim_dir = ensure_directory(app_config.paths.results_dir / "simulation")
    plots_dir = ensure_directory(sim_dir / "plots")

    detailed_csv_path = sim_dir / simulation_config.outputs.detailed_results_filename
    summary_csv_path = sim_dir / simulation_config.outputs.summary_results_filename
    auc_json_path = sim_dir / simulation_config.outputs.auc_summary_filename
    metadata_path = sim_dir / simulation_config.outputs.metadata_filename
    plot_path = plots_dir / simulation_config.outputs.plot_filename

    efficiency_kind = "distance_weighted" if simulation_config.efficiency.weighted else "unweighted"
    metadata: dict[str, Any] = {
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "study_area": dataset_id,
        "source_graph": str(resolved_graph_path.relative_to(app_config.project_root))
        if resolved_graph_path.is_relative_to(app_config.project_root)
        else str(resolved_graph_path),
        "initial_node_count": graph.number_of_nodes(),
        "initial_edge_count": graph.number_of_edges(),
        "strategies": list(simulation_config.strategies),
        "targeted_ranking_type": simulation_config.ranking_type,
        "removal_fractions": list(simulation_config.removal_fractions),
        "rounding_rule": "round(fraction * initial_node_count) with monotonic prefix enforcement",
        "random_repetitions": simulation_config.random_repetitions,
        "base_seed": base_seed,
        "gnn_model_name": gnn_model_name,
        "gnn_experiment_id": gnn_experiment_id,
        "efficiency_definition": {
            "enabled": simulation_config.efficiency.enabled,
            "weighted": simulation_config.efficiency.weighted,
            "weight_semantics": efficiency_kind,
            "exact_or_approximate": "exact"
            if simulation_config.efficiency.exact
            else "approximate",
            "primary_normalization": simulation_config.efficiency.normalization,
            "note": (
                "Computed exactly via SciPy sparse shortest_path; disconnected pairs contribute 0. "
                "Both original_network_size and surviving_nodes normalizations are exported."
            ),
        },
        "caveat": (
            "Structural node removal models topological fragmentation only and does not represent "
            "real-time traffic rerouting, capacity constraints, or observed congestion."
        ),
    }

    detailed_df.to_csv(detailed_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    auc_json_path.write_text(
        json.dumps(auc_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_robustness_curves(
        summary_df,
        plot_path,
        efficiency_label=(
            f"{'Distance-Weighted' if simulation_config.efficiency.weighted else 'Unweighted'} "
            f"Global Efficiency ({simulation_config.efficiency.normalization})"
        ),
    )

    logger.info("Simulation complete. Exported results and plots to '%s'.", sim_dir)
    return SimulationResult(
        detailed_df=detailed_df,
        summary_df=summary_df,
        auc_summary=auc_summary,
        metadata=metadata,
        detailed_csv_path=detailed_csv_path,
        summary_csv_path=summary_csv_path,
        auc_json_path=auc_json_path,
        metadata_path=metadata_path,
        plot_path=plot_path,
    )
