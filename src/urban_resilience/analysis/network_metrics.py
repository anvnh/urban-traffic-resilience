"""Complex network statistics, node centrality metrics, and Louvain community detection."""

from __future__ import annotations

import logging
import math
from typing import Any

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)


class NetworkAnalysisError(RuntimeError):
    """Raised when network analysis receives an invalid graph or fails computation."""


def _node_sort_key(node_id: Any) -> tuple[int, Any]:
    if isinstance(node_id, int) and not isinstance(node_id, bool):
        return (0, node_id)
    return (1, str(node_id))


def validate_analysis_graph(graph: nx.Graph) -> None:
    """Validate that ``graph`` is a non-empty undirected simple graph suitable for analysis.

    Raises
    ------
    NetworkAnalysisError
        If ``graph`` is directed, a multigraph, or empty.
    """
    if graph.is_directed() or graph.is_multigraph():
        raise NetworkAnalysisError(
            f"Expected an undirected simple nx.Graph for structural analysis, got "
            f"{type(graph).__name__}."
        )
    if graph.number_of_nodes() == 0:
        raise NetworkAnalysisError("Cannot analyze an empty graph (zero nodes).")


def _validate_non_negative_edge_weights(graph: nx.Graph, weight_attr: str) -> bool:
    """Verify whether all edges define valid non-negative finite numeric weights."""
    if graph.number_of_edges() == 0:
        return False

    for u, v, attrs in graph.edges(data=True):
        val = attrs.get(weight_attr)
        if val is None:
            return False
        numeric_val = float(val)
        if not math.isfinite(numeric_val) or numeric_val < 0.0:
            raise NetworkAnalysisError(
                f"Edge ({u!r}, {v!r}) has invalid '{weight_attr}' weight {val!r}; "
                "distance weights must be finite and non-negative."
            )
    return True


def compute_graph_statistics(
    graph: nx.Graph,
    *,
    compute_aspl: bool = True,
    distance_weight_attr: str | None = "length",
) -> dict[str, Any]:
    """Compute structural graph-level statistics for an undirected road network.

    Parameters
    ----------
    graph:
        Undirected structural analysis graph.
    compute_aspl:
        Whether to compute average shortest path length (exact unweighted and weighted
        when valid distance weights exist).
    distance_weight_attr:
        Optional edge attribute name representing traversal distance in meters.

    Returns
    -------
    dict[str, Any]
        Structured graph-level statistics with explicit component-scope documentation.
    """
    validate_analysis_graph(graph)
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()

    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    lcc_nodes = components[0]
    lcc_size = len(lcc_nodes)
    is_connected = len(components) == 1

    has_valid_distances = (
        distance_weight_attr is not None
        and edge_count > 0
        and _validate_non_negative_edge_weights(graph, distance_weight_attr)
    )

    total_length_m: float | None = None
    mean_length_m: float | None = None
    if has_valid_distances and distance_weight_attr is not None:
        lengths = [float(attrs[distance_weight_attr]) for _, _, attrs in graph.edges(data=True)]
        total_length_m = round(sum(lengths), 3)
        mean_length_m = round(total_length_m / edge_count, 3)

    aspl_hops: float | None = None
    aspl_weighted_m: float | None = None
    lcc_aspl_hops: float | None = None
    lcc_aspl_weighted_m: float | None = None
    restricted_to_lcc = False

    if compute_aspl and edge_count > 0:
        if is_connected and node_count > 1:
            aspl_hops = float(nx.average_shortest_path_length(graph))
            lcc_aspl_hops = aspl_hops
            if has_valid_distances and distance_weight_attr is not None:
                aspl_weighted_m = float(
                    nx.average_shortest_path_length(graph, weight=distance_weight_attr)
                )
                lcc_aspl_weighted_m = aspl_weighted_m
        elif lcc_size > 1:
            restricted_to_lcc = True
            lcc_subgraph = graph.subgraph(lcc_nodes)
            lcc_aspl_hops = float(nx.average_shortest_path_length(lcc_subgraph))
            if has_valid_distances and distance_weight_attr is not None:
                if _validate_non_negative_edge_weights(lcc_subgraph, distance_weight_attr):
                    lcc_aspl_weighted_m = float(
                        nx.average_shortest_path_length(lcc_subgraph, weight=distance_weight_attr)
                    )

    articulation_count = len(list(nx.articulation_points(graph)))
    stats = {
        "representation": str(graph.graph.get("representation", "undirected_graph")),
        "node_count": node_count,
        "edge_count": edge_count,
        "average_degree": round((2.0 * edge_count) / node_count, 6),
        "density": float(nx.density(graph)),
        "connected_component_count": len(components),
        "largest_component_size": lcc_size,
        "largest_component_ratio": round(lcc_size / node_count, 6),
        "is_connected": is_connected,
        "average_clustering": float(nx.average_clustering(graph)),
        "transitivity": float(nx.transitivity(graph)),
        "articulation_point_count": articulation_count,
        "total_edge_length_m": total_length_m,
        "mean_edge_length_m": mean_length_m,
        "average_shortest_path_length_hops": aspl_hops,
        "average_shortest_path_length_weighted_m": aspl_weighted_m,
        "lcc_average_shortest_path_length_hops": lcc_aspl_hops,
        "lcc_average_shortest_path_length_weighted_m": lcc_aspl_weighted_m,
        "shortest_path_restricted_to_lcc": restricted_to_lcc,
    }
    logger.info(
        "Graph statistics: N=%d, E=%d, avg_deg=%.3f, components=%d, clustering=%.4f.",
        node_count,
        edge_count,
        stats["average_degree"],
        stats["connected_component_count"],
        stats["average_clustering"],
    )
    return stats


def compute_node_centralities(
    graph: nx.Graph,
    *,
    compute_degree: bool = True,
    compute_betweenness: bool = True,
    compute_betweenness_weighted: bool = True,
    compute_closeness: bool = True,
    compute_closeness_weighted: bool = True,
    compute_eigenvector: bool = False,
    compute_pagerank: bool = False,
    compute_articulation_points: bool = True,
    distance_weight_attr: str = "length",
    betweenness_sample_size: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute node-level topological and distance-weighted centrality metrics.

    Distance weights (``distance_weight_attr``) represent shortest-path traversal cost
    (e.g., road segment length in meters) rather than connection strength.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Deterministic node-level metrics table sorted by ``node_id`` and metadata
        documenting exact vs. sampled computation and weight semantics.
    """
    validate_analysis_graph(graph)
    ordered_nodes = sorted(graph.nodes(), key=_node_sort_key)
    node_count = len(ordered_nodes)

    needs_distance = (
        compute_betweenness_weighted or compute_closeness_weighted
    ) and graph.number_of_edges() > 0
    if needs_distance and not _validate_non_negative_edge_weights(graph, distance_weight_attr):
        raise NetworkAnalysisError(
            f"Weighted centrality requires non-negative '{distance_weight_attr}' attribute "
            "on every edge."
        )

    use_sampling = betweenness_sample_size is not None and betweenness_sample_size < node_count
    betweenness_k = betweenness_sample_size if use_sampling else None
    betweenness_seed = seed if use_sampling else None
    betweenness_method = "sampled_approximation" if use_sampling else "exact"

    records: dict[str, list[Any]] = {
        "node_id": ordered_nodes,
        "degree": [int(graph.degree(node_id)) for node_id in ordered_nodes],
    }

    clustering_map = nx.clustering(graph)
    records["local_clustering"] = [float(clustering_map[n]) for n in ordered_nodes]

    if compute_degree:
        deg_map = nx.degree_centrality(graph)
        records["degree_centrality"] = [float(deg_map[n]) for n in ordered_nodes]

    if compute_betweenness:
        logger.info("Computing unweighted betweenness centrality (method=%s).", betweenness_method)
        bc_map = nx.betweenness_centrality(
            graph,
            k=betweenness_k,
            normalized=True,
            seed=betweenness_seed,
        )
        records["betweenness_centrality"] = [float(bc_map[n]) for n in ordered_nodes]

    if compute_betweenness_weighted:
        logger.info(
            "Computing distance-weighted betweenness centrality (weight='%s', method=%s).",
            distance_weight_attr,
            betweenness_method,
        )
        bc_w_map = nx.betweenness_centrality(
            graph,
            k=betweenness_k,
            normalized=True,
            weight=distance_weight_attr,
            seed=betweenness_seed,
        )
        records["betweenness_centrality_weighted"] = [float(bc_w_map[n]) for n in ordered_nodes]

    if compute_closeness:
        cc_map = nx.closeness_centrality(graph)
        records["closeness_centrality"] = [float(cc_map[n]) for n in ordered_nodes]

    if compute_closeness_weighted:
        cc_w_map = nx.closeness_centrality(graph, distance=distance_weight_attr)
        records["closeness_centrality_weighted"] = [float(cc_w_map[n]) for n in ordered_nodes]

    if compute_eigenvector:
        try:
            ev_map = nx.eigenvector_centrality(graph, max_iter=1000)
        except nx.PowerIterationFailedConvergence as exc:
            raise NetworkAnalysisError(f"Eigenvector centrality failed to converge: {exc}") from exc
        records["eigenvector_centrality"] = [float(ev_map[n]) for n in ordered_nodes]

    if compute_pagerank:
        pr_map = nx.pagerank(graph)
        records["pagerank"] = [float(pr_map[n]) for n in ordered_nodes]

    if compute_articulation_points:
        art_points = set(nx.articulation_points(graph))
        records["is_articulation_point"] = [node_id in art_points for node_id in ordered_nodes]

    metadata = {
        "node_count": node_count,
        "betweenness_method": betweenness_method,
        "betweenness_sample_size": betweenness_k,
        "betweenness_seed": betweenness_seed,
        "betweenness_normalized": True,
        "distance_weight_attr": distance_weight_attr if needs_distance else None,
        "distance_weight_semantics": (
            f"Edge '{distance_weight_attr}' used as shortest-path traversal distance/cost."
            if needs_distance
            else "unweighted"
        ),
    }
    return pd.DataFrame(records), metadata


def rank_critical_intersections(
    node_df: pd.DataFrame,
    *,
    sort_by: str = "betweenness_centrality",
    top_k: int = 20,
) -> pd.DataFrame:
    """Rank intersections in descending order of importance metric and return top-k rows."""
    if sort_by not in node_df.columns:
        raise NetworkAnalysisError(
            f"Cannot rank critical intersections by missing column '{sort_by}'."
        )
    if top_k <= 0:
        raise NetworkAnalysisError(f"top_k must be a positive integer, got {top_k}.")

    ranked = node_df.sort_values(
        by=[sort_by, "node_id"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked.head(top_k).copy()


def detect_louvain_communities(
    graph: nx.Graph,
    *,
    resolution: float = 1.0,
    seed: int = 42,
    weight_attr: str | None = None,
) -> tuple[dict[Any, int], dict[str, Any]]:
    """Detect road network communities using the Louvain modularity algorithm.

    Detected communities represent topological graph clusters and must not be
    automatically interpreted as administrative districts or traffic analysis zones.
    """
    validate_analysis_graph(graph)
    if resolution <= 0.0:
        raise NetworkAnalysisError(f"Louvain resolution must be positive, got {resolution}.")
    if weight_attr is not None and graph.number_of_edges() > 0:
        if not _validate_non_negative_edge_weights(graph, weight_attr):
            raise NetworkAnalysisError(
                f"Community weight attribute '{weight_attr}' is missing on one or more edges."
            )

    raw_communities = nx.community.louvain_communities(
        graph,
        weight=weight_attr,
        resolution=resolution,
        seed=seed,
    )
    sorted_communities = sorted(
        raw_communities,
        key=lambda comm: (-len(comm), _node_sort_key(min(comm, key=_node_sort_key))),
    )

    assignments: dict[Any, int] = {}
    community_sizes: list[dict[str, int]] = []
    for comm_id, nodes in enumerate(sorted_communities):
        community_sizes.append({"community_id": comm_id, "node_count": len(nodes)})
        for node_id in nodes:
            assignments[node_id] = comm_id

    modularity_score = (
        float(
            nx.community.modularity(
                graph,
                sorted_communities,
                weight=weight_attr,
                resolution=resolution,
            )
        )
        if graph.number_of_edges() > 0
        else 0.0
    )

    summary = {
        "algorithm": "louvain",
        "representation": str(graph.graph.get("representation", "undirected_graph")),
        "resolution": resolution,
        "seed": seed,
        "weight_attr": weight_attr,
        "weight_semantics": (
            "unweighted_topology" if weight_attr is None else f"edge_strength:{weight_attr}"
        ),
        "community_count": len(sorted_communities),
        "modularity": modularity_score,
        "largest_community_size": community_sizes[0]["node_count"] if community_sizes else 0,
        "smallest_community_size": community_sizes[-1]["node_count"] if community_sizes else 0,
        "community_sizes": community_sizes,
        "interpretation_note": (
            "Topological communities reflect road network modularity only and must not be "
            "equated with administrative boundaries or real-world traffic zones."
        ),
    }
    logger.info(
        "Louvain community detection: %d communities, modularity=%.4f (resolution=%.2f, seed=%d).",
        summary["community_count"],
        summary["modularity"],
        resolution,
        seed,
    )
    return assignments, summary
