"""Graph representation, topology validation, CRS projection, and preprocessing."""

from urban_resilience.graph.preprocessing import (
    GraphProcessingError,
    PreprocessingResult,
    build_structural_undirected_graph,
    extract_connected_components,
    extract_node_edge_tables,
    load_structural_graph,
    preprocess_road_network,
    project_to_metric_crs,
    save_structural_graph,
    validate_topology,
)

__all__ = [
    "GraphProcessingError",
    "PreprocessingResult",
    "build_structural_undirected_graph",
    "extract_connected_components",
    "extract_node_edge_tables",
    "load_structural_graph",
    "preprocess_road_network",
    "project_to_metric_crs",
    "save_structural_graph",
    "validate_topology",
]
