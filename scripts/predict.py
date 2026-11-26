"""CLI script to export full-graph node importance predictions from a saved checkpoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from urban_resilience.config import load_app_config, load_dataset_config
from urban_resilience.experiments import export_node_predictions
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for operational node importance prediction."""
    parser = argparse.ArgumentParser(
        description="Run CPU inference with a validated checkpoint and export mapped predictions."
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
        "--checkpoint-dir",
        type=Path,
        default=None,
        help=(
            "Optional checkpoint directory; defaults to selected_gnn in "
            "results/experiments/best_model.json."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Computation device for inference (default: cpu).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute operational model inference and export node predictions."""
    args = parse_args()
    app_config = load_app_config(config_path=args.app_config)
    configure_logging(level=app_config.logging.level)
    logger = logging.getLogger(__name__)

    dataset_config = load_dataset_config(
        config_path=args.training_config,
        project_root=app_config.project_root,
    )
    result = export_node_predictions(
        app_config=app_config,
        dataset_config=dataset_config,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
    )
    logger.info(
        "Predictions exported (%s / %s, %d nodes) -> %s",
        result.model_name,
        result.experiment_id,
        len(result.predictions_df),
        result.predictions_csv_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
