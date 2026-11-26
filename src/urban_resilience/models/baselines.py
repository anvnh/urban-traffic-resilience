"""Non-GNN tabular baseline regressors for node importance prediction."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

logger = logging.getLogger(__name__)


class MeanPredictorBaseline:
    """Constant regression baseline predicting the training-set target mean."""

    def __init__(self) -> None:
        self.mean_value_: float | None = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> MeanPredictorBaseline:
        """Fit constant prediction from training targets."""
        del x_train
        if y_train.size == 0:
            raise ValueError("Cannot fit MeanPredictorBaseline on empty targets.")
        self.mean_value_ = float(np.mean(y_train))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict the learned training mean for every input row."""
        if self.mean_value_ is None:
            raise RuntimeError("MeanPredictorBaseline must be fitted before calling predict().")
        return np.full((x.shape[0],), self.mean_value_, dtype=np.float32)


def fit_predict_tabular_baselines(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_all: np.ndarray,
    *,
    seed: int = 42,
    rf_n_estimators: int = 200,
    rf_max_depth: int | None = 12,
) -> dict[str, np.ndarray]:
    """Fit Mean, Linear Regression, and Random Forest baselines on training nodes only.

    Parameters
    ----------
    x_train:
        Scaled input features for training nodes ``(N_train, F)``.
    y_train:
        Reference target values for training nodes ``(N_train,)``.
    x_all:
        Scaled input features for all graph nodes ``(N, F)``.
    seed:
        Random seed passed to ``RandomForestRegressor``.
    rf_n_estimators:
        Number of trees in ``RandomForestRegressor``.
    rf_max_depth:
        Optional maximum tree depth.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from baseline name (``mean``, ``linear_regression``, ``random_forest``)
        to 1D float32 prediction arrays over all ``N`` nodes.
    """
    y_flat = y_train.reshape(-1)
    predictions: dict[str, np.ndarray] = {}

    mean_model = MeanPredictorBaseline().fit(x_train, y_flat)
    predictions["mean"] = mean_model.predict(x_all).astype(np.float32)

    linear_model = LinearRegression().fit(x_train, y_flat)
    predictions["linear_regression"] = linear_model.predict(x_all).astype(np.float32)

    rf_model = RandomForestRegressor(
        n_estimators=rf_n_estimators,
        max_depth=rf_max_depth,
        random_state=seed,
        n_jobs=1,
    )
    rf_model.fit(x_train, y_flat)
    predictions["random_forest"] = rf_model.predict(x_all).astype(np.float32)

    logger.info("Fitted non-GNN tabular baselines: %s.", list(predictions.keys()))
    return predictions
