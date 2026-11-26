"""CLI script to download and validate OpenStreetMap road network data."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import load_app_config, load_data_config
from urban_resilience.data import collect_road_network
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for road network collection."""
    parser = argparse.ArgumentParser(
        description="Download OpenStreetMap road network data for the configured study area."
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
        "--force",
        action="store_true",
        help="Force re-download even if raw GraphML and metadata artifacts already exist.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute OpenStreetMap road network collection."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    data_config = load_data_config(
        config_path=args.data_config,
        project_root=app_config.project_root,
    )
    result = collect_road_network(
        app_config=app_config,
        data_config=data_config,
        force=args.force,
    )

    logger.info(
        "Data collection finished (%s): %d nodes, %d edges -> %s",
        "cached" if result.used_existing_artifacts else "downloaded",
        result.graph.number_of_nodes(),
        result.graph.number_of_edges(),
        result.graphml_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
