"""Leakage-free feature engineering and PyTorch Geometric dataset construction."""

from urban_resilience.features.dataset_builder import (
    FORBIDDEN_LEAKAGE_FEATURES,
    DatasetBuildResult,
    DatasetEngineeringError,
    build_dataset,
    build_pyg_data,
    compute_local_node_features,
    create_transductive_masks,
    fit_transform_features,
    load_pyg_dataset,
    save_pyg_dataset_tensors,
    validate_pyg_data,
)

__all__ = [
    "FORBIDDEN_LEAKAGE_FEATURES",
    "DatasetBuildResult",
    "DatasetEngineeringError",
    "build_dataset",
    "build_pyg_data",
    "compute_local_node_features",
    "create_transductive_masks",
    "fit_transform_features",
    "load_pyg_dataset",
    "save_pyg_dataset_tensors",
    "validate_pyg_data",
]
