"""Reusable visualization builders and non-UI application data services."""

from urban_resilience.visualization.app_data import (
    VisualizationError,
    compute_disruption_snapshot,
    get_pipeline_readiness,
    load_analysis_payload,
    load_evaluation_payload,
    load_experiment_details,
    load_overview_payload,
    load_prediction_payload,
    load_simulation_payload,
    run_custom_simulation,
)
from urban_resilience.visualization.charts import (
    build_centrality_distribution_chart,
    build_community_sizes_chart,
    build_model_comparison_chart,
    build_prediction_scatter_chart,
    build_rank_comparison_chart,
    build_robustness_curves_chart,
    build_training_history_chart,
)
from urban_resilience.visualization.maps import (
    build_centrality_community_map,
    build_disrupted_network_map,
    build_network_overview_map,
    build_prediction_map,
)

__all__ = [
    "VisualizationError",
    "build_centrality_community_map",
    "build_centrality_distribution_chart",
    "build_community_sizes_chart",
    "build_disrupted_network_map",
    "build_model_comparison_chart",
    "build_network_overview_map",
    "build_prediction_map",
    "build_prediction_scatter_chart",
    "build_rank_comparison_chart",
    "build_robustness_curves_chart",
    "build_training_history_chart",
    "compute_disruption_snapshot",
    "get_pipeline_readiness",
    "load_analysis_payload",
    "load_evaluation_payload",
    "load_experiment_details",
    "load_overview_payload",
    "load_prediction_payload",
    "load_simulation_payload",
    "run_custom_simulation",
]
