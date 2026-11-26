"""CLI script to train GNN and baseline models on the prepared PyG dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import (
    load_app_config,
    load_dataset_config,
    load_training_config,
)
from urban_resilience.training import run_training_experiment
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train GNN and baseline models for urban road node importance prediction."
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
    return parser.parse_args()


def main() -> int:
    """Execute model training and evaluation artifact export."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    dataset_config = load_dataset_config(
        config_path=args.training_config,
        project_root=app_config.project_root,
    )
    training_config = load_training_config(
        config_path=args.training_config,
        project_root=app_config.project_root,
    )

    result = run_training_experiment(
        app_config=app_config,
        dataset_config=dataset_config,
        training_config=training_config,
    )
    logger.info("Test split comparison:\n%s", result.comparison_df.to_string(index=False))
    logger.info("Saved checkpoint bundle to '%s'.", result.checkpoint_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
