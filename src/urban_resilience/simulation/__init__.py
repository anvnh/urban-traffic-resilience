"""Network disruption simulation strategies and structural resilience metrics."""

from urban_resilience.simulation.robustness import (
    SimulationError,
    SimulationResult,
    compute_global_efficiency_metrics,
    compute_removal_counts,
    compute_robustness_auc,
    evaluate_removal_sequence,
    generate_random_removal_sequence,
    generate_targeted_removal_sequence,
    plot_robustness_curves,
    run_robustness_simulation,
)

__all__ = [
    "SimulationError",
    "SimulationResult",
    "compute_global_efficiency_metrics",
    "compute_removal_counts",
    "compute_robustness_auc",
    "evaluate_removal_sequence",
    "generate_random_removal_sequence",
    "generate_targeted_removal_sequence",
    "plot_robustness_curves",
    "run_robustness_simulation",
]
