"""CLI script to engineer leakage-free node features and export PyTorch Geometric dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import (
    load_analysis_config,
    load_app_config,
    load_data_config,
    load_dataset_config,
)
from urban_resilience.features import build_dataset
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset engineering."""
    parser = argparse.ArgumentParser(
        description="Build a leakage-free PyTorch Geometric dataset for node importance prediction."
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
        "--training-config",
        type=Path,
        default=None,
        help="Optional path to training.yaml configuration file.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute feature engineering and dataset export."""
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
    dataset_config = load_dataset_config(
        config_path=args.training_config,
        project_root=app_config.project_root,
    )

    result = build_dataset(
        app_config=app_config,
        data_config=data_config,
        dataset_config=dataset_config,
        analysis_config=analysis_config,
    )
    logger.info(
        "Dataset ready: x=%s, edge_index=%s, y=%s -> %s",
        tuple(result.data.x.shape),
        tuple(result.data.edge_index.shape),
        tuple(result.data.y.shape),
        result.dataset_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
