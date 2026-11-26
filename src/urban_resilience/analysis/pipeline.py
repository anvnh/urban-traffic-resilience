"""End-to-end complex network analysis pipeline orchestrating metrics and exports."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from urban_resilience.analysis.network_metrics import (
    NetworkAnalysisError,
    compute_graph_statistics,
    compute_node_centralities,
    detect_louvain_communities,
    rank_critical_intersections,
)
from urban_resilience.config import AnalysisConfig, AppConfig, DataConfig
from urban_resilience.graph import (
    GraphProcessingError,
    load_structural_graph,
    save_structural_graph,
)
from urban_resilience.utils.paths import ensure_directory

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalysisResult:
    """Outputs and file paths produced by the Phase 04 network analysis pipeline."""

    graph: nx.Graph
    graph_statistics: dict[str, Any]
    centrality_metadata: dict[str, Any]
    community_summary: dict[str, Any]
    node_analysis_df: pd.DataFrame
    critical_intersections_df: pd.DataFrame
    metrics_summary_path: Path
    node_analysis_path: Path
    critical_intersections_path: Path
    community_summary_path: Path
    analyzed_graph_path: Path


def _extract_node_attributes_frame(graph: nx.Graph) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for node_id in graph.nodes():
        attrs = graph.nodes[node_id]
        rows.append(
            {
                "node_id": node_id,
                "lon": attrs.get("lon", attrs.get("x")),
                "lat": attrs.get("lat", attrs.get("y")),
                "x_proj": attrs.get("x_proj"),
                "y_proj": attrs.get("y_proj"),
                "in_degree": attrs.get("in_degree"),
                "out_degree": attrs.get("out_degree"),
                "street_count": attrs.get("street_count"),
                "highway": attrs.get("highway"),
                "component_id": attrs.get("component_id"),
                "in_lcc": attrs.get("in_lcc"),
            }
        )
    return pd.DataFrame(rows)


def _attach_analysis_attributes(
    graph: nx.Graph,
    node_analysis_df: pd.DataFrame,
) -> nx.Graph:
    annotated = graph.copy()
    metric_columns = [
        col
        for col in node_analysis_df.columns
        if col
        not in {
            "node_id",
            "lon",
            "lat",
            "x_proj",
            "y_proj",
            "in_degree",
            "out_degree",
            "street_count",
            "highway",
            "component_id",
            "in_lcc",
            "degree",
        }
    ]
    for row in node_analysis_df.itertuples(index=False):
        node_id = row.node_id
        for col in metric_columns:
            value = getattr(row, col)
            if pd.notna(value):
                annotated.nodes[node_id][col] = (
                    bool(value)
                    if isinstance(value, bool)
                    else int(value)
                    if col == "community_id" or col.endswith("_rank")
                    else float(value)
                )
    return annotated


def run_network_analysis(
    app_config: AppConfig,
    data_config: DataConfig,
    analysis_config: AnalysisConfig,
    graph_path: Path | None = None,
) -> AnalysisResult:
    """Execute complex network analysis on the preprocessed structural road graph.

    Parameters
    ----------
    app_config:
        Validated application settings with project directory paths and random seed.
    data_config:
        Validated data and preprocessing settings.
    analysis_config:
        Validated complex network analysis parameters.
    graph_path:
        Optional explicit path to a structural undirected GraphML file.

    Returns
    -------
    AnalysisResult
        Computed graph metrics, node rankings, community summaries, and output paths.

    Raises
    ------
    NetworkAnalysisError
        If the target preprocessed graph cannot be loaded or analysis fails.
    """
    if graph_path is not None:
        resolved_graph_path = graph_path
    elif analysis_config.use_lcc:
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
        raise NetworkAnalysisError(f"Unable to load preprocessed graph: {exc}") from exc

    seed = app_config.project.random_seed
    graph_stats = compute_graph_statistics(
        graph,
        compute_aspl=analysis_config.compute_average_shortest_path_length,
        distance_weight_attr=analysis_config.distance_weight_attr,
    )
    centrality_df, centrality_metadata = compute_node_centralities(
        graph,
        compute_degree=analysis_config.centrality.degree,
        compute_betweenness=analysis_config.centrality.betweenness,
        compute_betweenness_weighted=analysis_config.centrality.betweenness_weighted,
        compute_closeness=analysis_config.centrality.closeness,
        compute_closeness_weighted=analysis_config.centrality.closeness_weighted,
        compute_eigenvector=analysis_config.centrality.eigenvector,
        compute_pagerank=analysis_config.centrality.pagerank,
        compute_articulation_points=analysis_config.centrality.articulation_points,
        distance_weight_attr=analysis_config.distance_weight_attr,
        betweenness_sample_size=analysis_config.centrality.betweenness_sample_size,
        seed=seed,
    )
    community_map, community_summary = detect_louvain_communities(
        graph,
        resolution=analysis_config.community_detection.resolution,
        seed=seed,
        weight_attr=analysis_config.community_detection.weight_attr,
    )

    node_attrs_df = _extract_node_attributes_frame(graph)
    node_analysis_df = node_attrs_df.merge(centrality_df, on="node_id", how="inner")
    node_analysis_df["community_id"] = node_analysis_df["node_id"].map(community_map).astype(int)

    rank_metric = analysis_config.ranking.sort_by
    if rank_metric not in node_analysis_df.columns:
        raise NetworkAnalysisError(
            f"Configured ranking metric '{rank_metric}' was not computed. Enable it under "
            "'analysis.centrality' in analysis.yaml."
        )

    full_ranked = rank_critical_intersections(
        node_analysis_df,
        sort_by=rank_metric,
        top_k=len(node_analysis_df),
    )
    rank_lookup = dict(zip(full_ranked["node_id"], full_ranked["rank"], strict=True))
    node_analysis_df["importance_rank"] = node_analysis_df["node_id"].map(rank_lookup).astype(int)
    critical_intersections_df = full_ranked.head(analysis_config.ranking.top_k).copy()

    annotated_graph = _attach_analysis_attributes(graph, node_analysis_df)

    results_dir = ensure_directory(app_config.paths.results_dir)
    processed_dir = ensure_directory(app_config.paths.processed_dir)

    metrics_summary_path = results_dir / analysis_config.outputs.metrics_summary_filename
    node_analysis_path = results_dir / analysis_config.outputs.node_analysis_filename
    critical_intersections_path = (
        results_dir / analysis_config.outputs.critical_intersections_filename
    )
    community_summary_path = results_dir / analysis_config.outputs.community_summary_filename
    analyzed_graph_path = processed_dir / analysis_config.outputs.analyzed_graph_filename

    summary_payload = {
        "study_area": data_config.study_area.name,
        "source_graph": str(resolved_graph_path.relative_to(app_config.project_root))
        if resolved_graph_path.is_relative_to(app_config.project_root)
        else str(resolved_graph_path),
        "random_seed": seed,
        "graph_statistics": graph_stats,
        "centrality_metadata": centrality_metadata,
        "ranking": {
            "sort_by": rank_metric,
            "top_k": analysis_config.ranking.top_k,
        },
        "community_summary": {
            "algorithm": community_summary["algorithm"],
            "community_count": community_summary["community_count"],
            "modularity": community_summary["modularity"],
            "resolution": community_summary["resolution"],
            "weight_semantics": community_summary["weight_semantics"],
        },
        "artifacts": {
            "metrics_summary": str(metrics_summary_path.relative_to(app_config.project_root)),
            "node_analysis": str(node_analysis_path.relative_to(app_config.project_root)),
            "critical_intersections": str(
                critical_intersections_path.relative_to(app_config.project_root)
            ),
            "community_summary": str(community_summary_path.relative_to(app_config.project_root)),
            "analyzed_graph": str(analyzed_graph_path.relative_to(app_config.project_root)),
        },
    }

    try:
        node_analysis_df.to_csv(node_analysis_path, index=False)
        critical_intersections_df.to_csv(critical_intersections_path, index=False)
        metrics_summary_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        community_summary_path.write_text(
            json.dumps(community_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_structural_graph(annotated_graph, analyzed_graph_path)
    except OSError as exc:
        raise NetworkAnalysisError(f"Failed to write network analysis artifacts: {exc}") from exc

    logger.info(
        "Exported Phase 04 network analysis results to '%s' and '%s'.",
        results_dir,
        analyzed_graph_path,
    )
    return AnalysisResult(
        graph=annotated_graph,
        graph_statistics=graph_stats,
        centrality_metadata=centrality_metadata,
        community_summary=community_summary,
        node_analysis_df=node_analysis_df,
        critical_intersections_df=critical_intersections_df,
        metrics_summary_path=metrics_summary_path,
        node_analysis_path=node_analysis_path,
        critical_intersections_path=critical_intersections_path,
        community_summary_path=community_summary_path,
        analyzed_graph_path=analyzed_graph_path,
    )
