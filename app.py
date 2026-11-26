"""UrbanResilience Streamlit multi-page application entrypoint."""

from __future__ import annotations

import streamlit as st

from urban_resilience.config import load_app_config, load_data_config
from urban_resilience.visualization import get_pipeline_readiness

st.set_page_config(
    page_title="UrbanResilience — Da Nang Road Network",
    page_icon="🛣️",
    layout="wide",
)


@st.cache_data(ttl=120)
def _cached_readiness() -> dict[str, object]:
    app_config = load_app_config()
    data_config = load_data_config(project_root=app_config.project_root)
    readiness = get_pipeline_readiness(app_config, data_config)
    return {
        "study_area": data_config.study_area.description,
        "places": list(data_config.study_area.places),
        "database_exists": readiness.database_exists,
        "database_path": str(readiness.database_path),
        "dataset_count": readiness.dataset_count,
        "node_analysis_rows": readiness.node_analysis_rows,
        "experiment_rows": readiness.experiment_rows,
        "prediction_rows": readiness.prediction_rows,
        "simulation_run_count": readiness.simulation_run_count,
        "lcc_graph_exists": readiness.lcc_graph_exists,
        "missing_items": list(readiness.missing_items),
    }


def main() -> None:
    """Render the home landing dashboard and system readiness summary."""
    st.title("UrbanResilience — Urban Traffic Network Resilience")
    st.markdown(
        "Reproducible structural resilience analysis of the urban road network in central "
        "Da Nang, Vietnam, combining complex network theory, Graph Neural Networks, and "
        "progressive disruption simulations."
    )

    st.info(
        "**Methodological Scope:** This application analyzes **structural road connectivity** "
        "derived from OpenStreetMap topology (`network_type='drive'`). It does not model "
        "real-time traffic congestion, vehicle flow dynamics, signal control, or economic loss."
    )

    try:
        status = _cached_readiness()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to inspect configuration or database readiness: {exc}")
        st.stop()

    st.subheader("Study Area & Pipeline Readiness")
    st.write(f"**Configured Study Area:** {status['study_area']}")
    st.write("**Administrative Units:** " + ", ".join(status["places"]))
    st.caption(f"SQLite persistence path: `{status['database_path']}`")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Datasets", f"{status['dataset_count']}")
    c2.metric("Analyzed Intersections", f"{status['node_analysis_rows']:,}")
    c3.metric("Logged Experiments", f"{status['experiment_rows']}")
    c4.metric("GNN Predictions", f"{status['prediction_rows']:,}")
    c5.metric("Simulation Runs", f"{status['simulation_run_count']}")

    if status["missing_items"]:
        st.warning(
            "Some research artifacts are missing or unsynchronized:\n- "
            + "\n- ".join(status["missing_items"])
        )
    else:
        st.success(
            "All persisted SQLite tables and processed graph artifacts are ready for exploration."
        )

    st.subheader("Application Pages")
    st.markdown(
        "\n".join(
            [
                "Use the left sidebar to navigate across the five analytical views:",
                "",
                "1. **Network Overview** — Study area summary, road network map, "
                "and dataset metadata.",
                "2. **Network Analysis** — Degree, betweenness, closeness centralities, "
                "and Louvain communities.",
                "3. **GNN Prediction** — Selected GraphSAGE predictions vs. exact "
                "betweenness centrality.",
                "4. **Robustness Simulation** — Resilience curves `S(q)` and `E(q)`, "
                "custom runs, and disrupted map.",
                "5. **Model Evaluation** — Validation search benchmark, isolated test "
                "comparison, and loss curves.",
            ]
        )
    )
    st.caption("Map tiles and road network geometry: © OpenStreetMap contributors.")


if __name__ == "__main__":
    main()
