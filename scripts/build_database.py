"""CLI script to synchronize research artifacts into the SQLite persistence database."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import (
    load_analysis_config,
    load_app_config,
    load_data_config,
    load_dataset_config,
    load_simulation_config,
)
from urban_resilience.database import sync_artifacts_to_database
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for SQLite database synchronization."""
    parser = argparse.ArgumentParser(
        description=(
            "Import dataset, analysis, experiment, prediction, and simulation artifacts "
            "into SQLite."
        )
    )
    parser.add_argument("--app-config", type=Path, default=None, help="Optional default.yaml path.")
    parser.add_argument("--data-config", type=Path, default=None, help="Optional data.yaml path.")
    parser.add_argument(
        "--analysis-config", type=Path, default=None, help="Optional analysis.yaml path."
    )
    parser.add_argument(
        "--training-config", type=Path, default=None, help="Optional training.yaml path."
    )
    parser.add_argument(
        "--simulation-config", type=Path, default=None, help="Optional simulation.yaml path."
    )
    parser.add_argument("--db-path", type=Path, default=None, help="Optional SQLite output path.")
    return parser.parse_args()


def main() -> int:
    """Execute SQLite artifact synchronization."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    root = app_config.project_root
    result = sync_artifacts_to_database(
        app_config=app_config,
        data_config=load_data_config(config_path=args.data_config, project_root=root),
        analysis_config=load_analysis_config(config_path=args.analysis_config, project_root=root),
        dataset_config=load_dataset_config(config_path=args.training_config, project_root=root),
        simulation_config=load_simulation_config(
            config_path=args.simulation_config, project_root=root
        ),
        db_path=args.db_path,
    )
    logger.info(
        "Database sync complete (%s): nodes=%d, experiments=%d, predictions=%d, sim_rows=%d",
        result.database_path,
        result.node_analysis_rows,
        result.experiment_rows,
        result.prediction_rows,
        result.simulation_summary_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
