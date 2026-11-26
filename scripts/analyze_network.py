"""CLI script to execute complex network analysis on the preprocessed road graph."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.analysis import run_network_analysis
from urban_resilience.config import load_analysis_config, load_app_config, load_data_config
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for complex network analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute network statistics, centralities, critical intersections, and communities."
        )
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
        "--analysis-config",
        type=Path,
        default=None,
        help="Optional path to analysis.yaml configuration file.",
    )
    parser.add_argument(
        "--graph-path",
        type=Path,
        default=None,
        help="Optional override path to preprocessed structural GraphML file.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the complex network analysis pipeline."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    data_config = load_data_config(
        config_path=args.data_config,
        project_root=app_config.project_root,
    )
    analysis_config = load_analysis_config(
        config_path=args.analysis_config,
        project_root=app_config.project_root,
    )
    result = run_network_analysis(
        app_config=app_config,
        data_config=data_config,
        analysis_config=analysis_config,
        graph_path=args.graph_path,
    )

    logger.info(
        "Analysis complete: %d nodes, %d communities (modularity=%.4f), top critical node=%s",
        result.graph_statistics["node_count"],
        result.community_summary["community_count"],
        result.community_summary["modularity"],
        result.critical_intersections_df.iloc[0]["node_id"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
