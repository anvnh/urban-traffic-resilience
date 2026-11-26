"""CLI script to preprocess the raw OpenStreetMap road network graph."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import load_app_config, load_data_config
from urban_resilience.graph import preprocess_road_network
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for graph preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess raw OSM road network into structural graphs and tabular artifacts."
    )
    parser.add_argument(
        "--app-config",
        type=Path,
        default=None,
        help="Optional path to default.yaml configuration file.",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=None,
        help="Optional path to data.yaml configuration file.",
    )
    parser.add_argument(
        "--raw-graph",
        type=Path,
        default=None,
        help="Optional override path to raw road_network.graphml.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute graph preprocessing pipeline."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    data_config = load_data_config(
        config_path=args.data_config,
        project_root=app_config.project_root,
    )
    result = preprocess_road_network(
        app_config=app_config,
        data_config=data_config,
        raw_graph_path=args.raw_graph,
    )

    logger.info(
        "Preprocessing finished: undirected=%d nodes/%d edges, LCC=%d nodes/%d edges -> %s",
        result.undirected_graph.number_of_nodes(),
        result.undirected_graph.number_of_edges(),
        result.lcc_graph.number_of_nodes(),
        result.lcc_graph.number_of_edges(),
        result.summary_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
