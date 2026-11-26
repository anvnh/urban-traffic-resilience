"""CLI script to run bounded local GNN experiments, multi-seed checks, and final evaluation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import (
    load_app_config,
    load_dataset_config,
    load_experiment_suite_config,
)
from urban_resilience.experiments import run_local_experiment_suite
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for local experiment suite execution."""
    parser = argparse.ArgumentParser(
        description=(
            "Run bounded local GNN experiments, multi-seed verification, validation selection, "
            "and one-time holdout evaluation."
        )
    )
    parser.add_argument(
        "--app-config",
        type=Path,
        default=None,
        help="Optional path to default.yaml configuration file.",
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=None,
        help="Optional path to training.yaml configuration file.",
    )
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=None,
        help=(
            "Optional path to experiments YAML file "
            "(default: configs/experiments/local_search.yaml)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Phase 07 experiment outputs if already present.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute bounded local GNN experiments and export comparison artifacts."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    dataset_config = load_dataset_config(
        config_path=args.training_config,
        project_root=app_config.project_root,
    )
    suite_config = load_experiment_suite_config(
        config_path=args.experiment_config,
        project_root=app_config.project_root,
    )

    result = run_local_experiment_suite(
        app_config=app_config,
        dataset_config=dataset_config,
        suite_config=suite_config,
        force=args.force,
    )

    logger.info(
        "Multi-seed validation summary:\n%s",
        result.seed_summary_df.to_string(index=False),
    )
    logger.info(
        "Selected GNN: %s (%s) | Best overall by validation: %s",
        result.selected_gnn_experiment_id,
        result.selected_gnn_model,
        result.best_overall_model,
    )
    logger.info(
        "Final one-time test comparison:\n%s",
        result.final_test_comparison_df.to_string(index=False),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
