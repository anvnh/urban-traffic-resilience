"""Streamlit Page 02: Complex Network Analysis and Community Structure."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from urban_resilience.config import load_analysis_config, load_app_config, load_data_config
from urban_resilience.visualization import (
    VisualizationError,
    build_centrality_community_map,
    build_centrality_distribution_chart,
    build_community_sizes_chart,
    load_analysis_payload,
)

st.set_page_config(page_title="Network Analysis | UrbanResilience", layout="wide")

_METRIC_LABELS = {
    "betweenness_centrality": "Betweenness Centrality (Unweighted)",
    "betweenness_centrality_weighted": "Betweenness Centrality (Length-Weighted)",
    "degree_centrality": "Degree Centrality",
    "closeness_centrality": "Closeness Centrality (Unweighted)",
    "closeness_centrality_weighted": "Closeness Centrality (Length-Weighted)",
}


@st.cache_data(ttl=300)
def _cached_analysis() -> dict[str, object]:
    app_config = load_app_config()
    data_config = load_data_config(project_root=app_config.project_root)
    analysis_config = load_analysis_config(project_root=app_config.project_root)
    return load_analysis_payload(app_config, data_config, analysis_config)


def main() -> None:
    """Render complex network centralities and Louvain community detection views."""
    st.title("02 — Complex Network Analysis & Community Detection")
    st.caption(
        "Structural importance metrics (degree, exact betweenness, closeness) and Louvain "
        "communities on the undirected LCC graph."
    )

    try:
        payload = _cached_analysis()
    except VisualizationError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error loading network analysis: {exc}")
        st.stop()

    node_df = payload["node_df"]
    edges_df = payload["edges_df"]
    comm_summary = payload["community_summary"]
    stats = payload["graph_statistics"]

    with st.sidebar:
        st.header("Analysis Controls")
        metric_col = st.selectbox(
            "Centrality Metric",
            options=list(_METRIC_LABELS.keys()),
            format_func=lambda k: _METRIC_LABELS[k],
        )
        map_mode = st.radio(
            "Geographic Map Layer",
            options=["centrality", "community"],
            format_func=lambda m: (
                "Centrality Intensity & Top Hubs" if m == "centrality" else "Louvain Communities"
            ),
        )
        top_k = st.slider("Top-K Critical Intersections", min_value=5, max_value=50, value=20)
        log_y = st.checkbox("Logarithmic Frequency Axis", value=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Louvain Communities", f"{int(stats.get('community_count', 0))}")
    c2.metric("Louvain Modularity", f"{float(stats.get('modularity', 0.0)):.4f}")
    c3.metric(
        "Max " + _METRIC_LABELS[metric_col].split("(")[0].strip(),
        f"{node_df[metric_col].max():.5f}",
    )
    c4.metric(
        "Articulation Points",
        f"{int((node_df['is_articulation_point'] == 1).sum()):,}",
    )

    st.subheader(
        "Geographic Centrality Map"
        if map_mode == "centrality"
        else "Geographic Louvain Communities"
    )
    fmap = build_centrality_community_map(
        node_df,
        edges_df,
        mode=map_mode,
        metric_col=metric_col,
        top_k=top_k,
    )
    st_folium(fmap, height=520, width=None, use_container_width=True, returned_objects=[])
    st.caption(
        "Note: Graph communities reflect topological modularity only and do not necessarily match "
        "official administrative wards or traffic zones. | © OpenStreetMap contributors."
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            build_centrality_distribution_chart(node_df, metric_col, log_y=log_y),
            width="stretch",
        )
    with chart_col2:
        st.plotly_chart(build_community_sizes_chart(node_df), width="stretch")

    st.subheader(f"Top-{top_k} Critical Intersections Ranked by {_METRIC_LABELS[metric_col]}")
    ranked_df = (
        node_df.sort_values([metric_col, "degree", "node_id"], ascending=[False, False, True])
        .head(top_k)
        .reset_index(drop=True)
    )
    display_cols = [
        "node_id",
        "importance_rank",
        "degree",
        "betweenness_centrality",
        "betweenness_centrality_weighted",
        "closeness_centrality",
        "closeness_centrality_weighted",
        "is_articulation_point",
        "community_id",
        "lon",
        "lat",
    ]
    st.dataframe(ranked_df[display_cols], width="stretch")

    if comm_summary:
        with st.expander("Louvain Community Detection Metadata", expanded=False):
            st.json(comm_summary)


if __name__ == "__main__":
    main()
