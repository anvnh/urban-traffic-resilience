"""CLI script to execute network robustness simulation under random and targeted disruptions."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import (
    load_analysis_config,
    load_app_config,
    load_data_config,
    load_simulation_config,
)
from urban_resilience.simulation import run_robustness_simulation
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for network robustness simulation."""
    parser = argparse.ArgumentParser(
        description="Simulate random failures, centrality-based, and GNN-based node removal."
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
        "--simulation-config",
        type=Path,
        default=None,
        help="Optional path to simulation.yaml configuration file.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute robustness simulation and export summary tables, AUC metrics, and plots."""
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
    simulation_config = load_simulation_config(
        config_path=args.simulation_config,
        project_root=app_config.project_root,
    )

    result = run_robustness_simulation(
        app_config=app_config,
        data_config=data_config,
        analysis_config=analysis_config,
        simulation_config=simulation_config,
    )
    logger.info("Simulation summary:\n%s", result.summary_df.to_string(index=False))
    logger.info("AUC summary: %s", result.auc_summary["strategies"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
