"""Graph neural network architectures and conventional regression baselines."""

from urban_resilience.models.baselines import (
    MeanPredictorBaseline,
    fit_predict_tabular_baselines,
)
from urban_resilience.models.gcn import (
    GATRegressor,
    GCNRegressor,
    GraphSAGERegressor,
    MLPRegressor,
    ModelConfigurationError,
    ResidualGCNRegressor,
    build_torch_model,
    count_trainable_parameters,
)

__all__ = [
    "GATRegressor",
    "GCNRegressor",
    "GraphSAGERegressor",
    "MLPRegressor",
    "MeanPredictorBaseline",
    "ModelConfigurationError",
    "ResidualGCNRegressor",
    "build_torch_model",
    "count_trainable_parameters",
    "fit_predict_tabular_baselines",
]
