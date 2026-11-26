"""Streamlit Page 03: GNN Node Importance Predictions and Reference Comparison."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from urban_resilience.config import load_app_config, load_data_config
from urban_resilience.visualization import (
    VisualizationError,
    build_prediction_map,
    build_prediction_scatter_chart,
    build_rank_comparison_chart,
    load_prediction_payload,
)

st.set_page_config(page_title="GNN Prediction | UrbanResilience", layout="wide")


@st.cache_data(ttl=300)
def _cached_predictions() -> dict[str, object]:
    app_config = load_app_config()
    data_config = load_data_config(project_root=app_config.project_root)
    return load_prediction_payload(app_config, data_config)


def main() -> None:
    """Render selected GNN prediction explorer and geographic comparison."""
    st.title("03 — GNN Node Importance Prediction")
    st.caption(
        "Node-level betweenness centrality regression predictions from the validation-selected GNN."
    )

    try:
        payload = _cached_predictions()
    except VisualizationError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error loading GNN predictions: {exc}")
        st.stop()

    exp = payload["experiment"]
    pred_df = payload["predictions_df"]
    nodes_df = payload["nodes_df"]
    edges_df = payload["edges_df"]
    pred_meta = payload["prediction_metadata"]
    final_eval = payload["final_evaluation"]

    exp_id = str(exp["experiment_id"])
    model_name = str(exp["model_name"])
    label_key = f"{model_name} ({exp_id})"
    test_metrics = final_eval.get("final_metrics_by_model", {}).get(label_key, {}).get("test", {})

    st.info(
        f"**Selected GNN:** `{model_name}` (`{exp_id}`) | Learning setting: "
        "`transductive_single_graph`. Full-graph predictions support downstream disruption "
        "simulation, while metrics come strictly from held-out `test` nodes (N = 431)."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Parameters", f"{int(exp['parameter_count']):,}" if exp["parameter_count"] else "N/A")
    m2.metric("Test MAE", f"{float(test_metrics.get('mae', exp['test_mae'] or 0.0)):.6f}")
    m3.metric("Test RMSE", f"{float(test_metrics.get('rmse', exp['test_rmse'] or 0.0)):.6f}")
    m4.metric("Test R²", f"{float(test_metrics.get('r2', exp['test_r2'] or 0.0)):.4f}")
    m5.metric(
        "Test Spearman ρ",
        f"{float(test_metrics.get('spearman_rho', exp['test_spearman_rho'] or 0.0)):.4f}",
    )

    with st.sidebar:
        st.header("Prediction Filters")
        split_filter = st.selectbox("Dataset Split", options=["all", "test", "val", "train"])
        top_k = st.slider("Top-K Overlap Highlight", min_value=5, max_value=50, value=20)

    st.subheader("Geographic Predicted Importance Map")
    st.caption(
        "Green ring = overlap in Top-K (Predicted & Reference); Blue = GNN Top-K only; "
        "Red = Reference Top-K only. | © OpenStreetMap contributors."
    )
    filtered_df = (
        pred_df if split_filter == "all" else pred_df[pred_df["split"] == split_filter].copy()
    )
    fmap = build_prediction_map(filtered_df, edges_df, nodes_df, top_k=top_k)
    st_folium(fmap, height=520, width=None, use_container_width=True, returned_objects=[])

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_prediction_scatter_chart(pred_df, split_filter=split_filter),
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            build_rank_comparison_chart(filtered_df, top_k=min(top_k, len(filtered_df))),
            width="stretch",
        )

    st.subheader("Predicted vs. Reference Intersection Rankings")
    display_cols = [
        "node_id",
        "split",
        "predicted_importance",
        "reference_importance",
        "predicted_rank",
        "reference_rank",
        "degree",
        "community_id",
        "lon",
        "lat",
    ]
    st.dataframe(
        filtered_df.sort_values("predicted_rank").head(100)[display_cols],
        width="stretch",
    )

    if pred_meta:
        with st.expander("Inference Metadata", expanded=False):
            st.json(pred_meta)


if __name__ == "__main__":
    main()
