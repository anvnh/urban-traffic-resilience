"""Regression metrics, ranking evaluation, baseline comparison, and diagnostic plots."""

from urban_resilience.evaluation.metrics import (
    EvaluationError,
    build_comparison_table,
    compute_ranking_metrics,
    compute_regression_metrics,
    evaluate_split_predictions,
)
from urban_resilience.evaluation.plots import (
    plot_baseline_comparison,
    plot_predicted_vs_actual,
    plot_training_curves,
)

__all__ = [
    "EvaluationError",
    "build_comparison_table",
    "compute_ranking_metrics",
    "compute_regression_metrics",
    "evaluate_split_predictions",
    "plot_baseline_comparison",
    "plot_predicted_vs_actual",
    "plot_training_curves",
]
