"""CLI script to evaluate a saved model checkpoint on CPU or GPU without retraining."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from urban_resilience.config import (
    load_app_config,
    load_dataset_config,
    load_training_config,
)
from urban_resilience.training import evaluate_saved_checkpoint
from urban_resilience.utils import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for checkpoint evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a persisted GNN/MLP checkpoint against the PyG dataset."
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
        help="Optional path to checkpoint directory containing best_model.pt and metadata.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Computation device for evaluation (default: cpu).",
    )
    return parser.parse_args()


def main() -> int:
    """Load saved checkpoint and evaluate regression and ranking metrics."""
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

    metrics, _ = evaluate_saved_checkpoint(
        app_config=app_config,
        dataset_config=dataset_config,
        training_config=training_config,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
    )
    logger.info("Checkpoint evaluation metrics:\n%s", json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
