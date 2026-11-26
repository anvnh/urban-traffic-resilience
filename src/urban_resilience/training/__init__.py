"""Model training, early stopping, checkpointing, and CPU-compatible inference."""

from urban_resilience.training.trainer import (
    TrainingError,
    TrainingExperimentResult,
    evaluate_saved_checkpoint,
    load_dataset_and_metadata,
    load_trained_model,
    predict_with_model,
    run_training_experiment,
    select_device,
    train_and_persist_torch_checkpoint,
    train_pytorch_regressor,
)

__all__ = [
    "TrainingError",
    "TrainingExperimentResult",
    "evaluate_saved_checkpoint",
    "load_dataset_and_metadata",
    "load_trained_model",
    "predict_with_model",
    "run_training_experiment",
    "select_device",
    "train_and_persist_torch_checkpoint",
    "train_pytorch_regressor",
]
