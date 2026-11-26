"""Streamlit Page 01: Study Area and Structural Network Overview."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from urban_resilience.config import load_app_config, load_data_config
from urban_resilience.visualization import (
    VisualizationError,
    build_network_overview_map,
    load_overview_payload,
)

st.set_page_config(page_title="Network Overview | UrbanResilience", layout="wide")


@st.cache_data(ttl=300)
def _cached_overview() -> dict[str, object]:
    app_config = load_app_config()
    data_config = load_data_config(project_root=app_config.project_root)
    return load_overview_payload(app_config, data_config)


def main() -> None:
    """Render the study area overview page."""
    st.title("01 — Network Overview")
    st.caption(
        "Canonical largest connected component (LCC) road network topology and dataset metadata."
    )

    try:
        payload = _cached_overview()
    except VisualizationError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error loading network overview: {exc}")
        st.stop()

    dataset = payload["dataset"]
    stats = payload["graph_statistics"]
    prep = payload["preprocessing_summary"]
    places = payload["places"]
    nodes_df = payload["nodes_df"]
    edges_df = payload["edges_df"]
    critical_df = payload["critical_df"]

    st.subheader("Study Area & Dataset Summary")
    st.write(f"**Dataset ID:** `{dataset['dataset_id']}` — {dataset['description']}")
    st.write("**Administrative Places:** " + ", ".join(places))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("LCC Nodes", f"{int(stats['node_count']):,}")
    m2.metric("LCC Edges", f"{int(stats['edge_count']):,}")
    m3.metric("Average Degree", f"{float(stats['average_degree']):.3f}")
    m4.metric("Articulation Points", f"{int(stats['articulation_point_count']):,}")
    total_km = (
        (float(stats["total_edge_length_m"]) / 1000.0) if stats["total_edge_length_m"] else 0.0
    )
    m5.metric("Total Road Length", f"{total_km:.2f} km")

    m6, m7, m8, m9 = st.columns(4)
    m6.metric("Graph Density", f"{float(stats['density']):.6f}")
    m7.metric("Avg Clustering", f"{float(stats['average_clustering']):.4f}")
    aspl_hops = float(stats["aspl_hops"]) if stats["aspl_hops"] is not None else 0.0
    aspl_m = float(stats["aspl_weighted_m"]) if stats["aspl_weighted_m"] is not None else 0.0
    m8.metric("Avg Shortest Path (hops)", f"{aspl_hops:.2f}")
    m9.metric("Avg Shortest Path (m)", f"{aspl_m:,.1f} m")

    st.subheader("Geographic Road Network Map")
    col_opt1, col_opt2 = st.columns([1, 2])
    show_critical = col_opt1.checkbox("Highlight Top Critical Intersections", value=True)
    top_k = col_opt2.slider(
        "Top-K Intersections to Highlight", 5, 50, 20, disabled=not show_critical
    )

    fmap = build_network_overview_map(
        nodes_df,
        edges_df,
        critical_df=critical_df if show_critical else None,
        top_k_markers=top_k,
    )
    st_folium(fmap, height=540, width=None, use_container_width=True, returned_objects=[])
    st.caption(
        "Geographic coordinates rendered in `epsg:4326` | "
        "Attribution: © OpenStreetMap contributors."
    )

    with st.expander("Dataset Metadata & Preprocessing Consolidation Details", expanded=False):
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            st.markdown("**SQLite Dataset Metadata**")
            st.json(
                {
                    "dataset_id": dataset["dataset_id"],
                    "network_type": dataset["network_type"],
                    "retrieved_at_utc": dataset["retrieved_at_utc"],
                    "geographic_crs": dataset["geographic_crs"],
                    "projected_crs": dataset["projected_crs"],
                    "raw_graph_path": dataset["raw_graph_path"],
                    "processed_graph_path": dataset["processed_graph_path"],
                    "updated_at_utc": dataset["updated_at_utc"],
                }
            )
        with meta_col2:
            st.markdown("**Preprocessing Consolidation Summary**")
            st.json(prep if prep else {"note": "preprocessing_summary.json not found."})


if __name__ == "__main__":
    main()
