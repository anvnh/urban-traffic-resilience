"""Streamlit Page 04: Network Robustness Disruption Simulation & Map Inspector."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from urban_resilience.config import load_app_config, load_data_config, load_simulation_config
from urban_resilience.visualization import (
    VisualizationError,
    build_disrupted_network_map,
    build_robustness_curves_chart,
    compute_disruption_snapshot,
    load_simulation_payload,
    run_custom_simulation,
)

st.set_page_config(page_title="Robustness Simulation | UrbanResilience", layout="wide")


@st.cache_resource
def _cached_simulation_bundle() -> dict[str, object]:
    app_config = load_app_config()
    data_config = load_data_config(project_root=app_config.project_root)
    sim_config = load_simulation_config(project_root=app_config.project_root)
    return load_simulation_payload(app_config, data_config, sim_config)


def main() -> None:
    """Render disruption strategy comparison, custom runner, and network map."""
    st.title("04 — Robustness Simulation & Disrupted Network Explorer")
    st.caption(
        "Compare random failures against static betweenness-targeted and GNN-targeted node "
        "removals using relative LCC size S(q) and Global Network Efficiency E(q)."
    )

    try:
        bundle = _cached_simulation_bundle()
    except VisualizationError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error loading simulation data: {exc}")
        st.stop()

    graph = bundle["graph"]
    node_df = bundle["node_df"]
    edges_df = bundle["edges_df"]
    pred_df = bundle["predictions_df"]
    persisted_run = bundle["run"]

    with st.sidebar:
        st.header("Simulation Mode")
        mode = st.radio(
            "Result Source",
            options=["persisted", "custom"],
            format_func=lambda m: (
                "Load Persisted SQLite Benchmark"
                if m == "persisted"
                else "Run Custom Interactive Simulation"
            ),
        )

        if mode == "custom":
            selected_strategies = st.multiselect(
                "Disruption Strategies",
                options=["random", "betweenness", "gnn"],
                default=["random", "betweenness", "gnn"],
            )
            max_q = st.slider("Max Removal Fraction q_max", 0.05, 0.50, 0.30, step=0.05)
            step_q = st.selectbox("Fraction Step Size", options=[0.05, 0.10], index=0)
            random_reps = st.slider("Random Failure Repetitions", 1, 20, 5)
            seed = st.number_input("Base Random Seed", min_value=0, max_value=99999, value=42)
            weighted_eff = st.checkbox("Distance-Weighted Global Efficiency (m)", value=False)
            run_clicked = st.button("Run Simulation", type="primary", width="stretch")
        else:
            run_clicked = False

    if mode == "custom":
        if graph is None:
            st.error("Processed LCC graph is missing; run `scripts/preprocess_data.py` first.")
            st.stop()
        if run_clicked or "custom_sim_result" not in st.session_state:
            if run_clicked:
                fractions = [
                    round(float(x), 4) for x in np.arange(0.0, max_q + step_q * 0.5, step_q)
                ]
                with st.spinner("Evaluating structural disruption curves..."):
                    st.session_state["custom_sim_result"] = run_custom_simulation(
                        graph,
                        dataset_id=str(persisted_run["dataset_id"]),
                        strategies=selected_strategies,
                        removal_fractions=fractions,
                        random_repetitions=int(random_reps),
                        base_seed=int(seed),
                        weighted_efficiency=bool(weighted_eff),
                        node_analysis_df=node_df,
                        predictions_df=pred_df,
                    )
        active_sim = st.session_state.get("custom_sim_result")
        if active_sim is None:
            st.info(
                "Configure strategies and removal fractions on the left, then click Run Simulation."
            )
            st.stop()
        summary_df = active_sim["summary_df"]
        auc_summary = active_sim["auc_summary"]
        available_fractions = active_sim["removal_fractions"]
        sim_seed = int(seed)
    else:
        summary_df = bundle["summary_df"]
        auc_summary = bundle["auc_summary"]
        available_fractions = sorted(summary_df["removed_fraction"].unique().tolist())
        sim_seed = int(persisted_run["base_seed"])

    st.subheader("Structural Resilience Curves")
    c_lcc, c_eff = st.columns(2)
    with c_lcc:
        st.plotly_chart(
            build_robustness_curves_chart(summary_df, metric="lcc"),
            width="stretch",
        )
    with c_eff:
        st.plotly_chart(
            build_robustness_curves_chart(summary_df, metric="efficiency"),
            width="stretch",
        )

    st.subheader("Normalized Resilience AUC Summary")
    auc_rows = [
        {"strategy": name, **vals} for name, vals in auc_summary.get("strategies", {}).items()
    ]
    if auc_rows:
        st.dataframe(pd.DataFrame(auc_rows), width="stretch")

    st.divider()
    st.subheader("Inspect Disrupted Road Network & Removed Intersections")
    if graph is None:
        st.warning(
            "Processed GraphML not found; cannot construct live disrupted subgraph snapshot."
        )
        return

    strategies_present = sorted(summary_df["strategy"].unique().tolist())
    ins1, ins2 = st.columns(2)
    inspect_strategy = ins1.selectbox(
        "Disruption Strategy to Inspect",
        options=strategies_present,
        index=strategies_present.index("gnn") if "gnn" in strategies_present else 0,
    )
    non_zero_fractions = [f for f in available_fractions if f > 0.0] or available_fractions
    inspect_q = ins2.select_slider(
        "Removed Node Fraction (q)",
        options=available_fractions,
        value=non_zero_fractions[min(2, len(non_zero_fractions) - 1)],
        format_func=lambda f: f"{f * 100:.0f}%",
    )

    snapshot = compute_disruption_snapshot(
        graph,
        strategy=inspect_strategy,
        removed_fraction=float(inspect_q),
        node_analysis_df=node_df,
        predictions_df=pred_df,
        base_seed=sim_seed,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Removed Intersections", f"{snapshot['removed_count']:,}")
    k2.metric("Surviving Nodes", f"{snapshot['remaining_nodes']:,}")
    k3.metric(
        "Largest Component S(q)",
        f"{snapshot['relative_lcc_size']:.3f} ({snapshot['lcc_size']:,} nodes)",
    )
    k4.metric("Connected Components", f"{snapshot['connected_components']:,}")

    disrupted_map = build_disrupted_network_map(
        node_df,
        edges_df,
        removed_node_ids=snapshot["removed_node_ids"],
        surviving_lcc_node_ids=snapshot["surviving_lcc_node_ids"],
    )
    st_folium(
        disrupted_map,
        height=520,
        width=None,
        use_container_width=True,
        returned_objects=[],
    )
    st.caption(
        "Blue = surviving largest connected component; Amber = disconnected islands; "
        "Dashed Gray = disrupted links; Red = removed nodes. | © OpenStreetMap contributors."
    )

    st.subheader(f"Removed Intersections ({inspect_strategy}, q = {inspect_q * 100:.0f}%)")
    removed_df = snapshot["removed_nodes_df"]
    if removed_df.empty:
        st.info("No nodes removed at q = 0%.")
    else:
        cols = [
            col
            for col in (
                "removal_step",
                "node_id",
                "degree",
                "betweenness_centrality",
                "predicted_importance",
                "predicted_rank",
                "importance_rank",
                "community_id",
                "lon",
                "lat",
            )
            if col in removed_df.columns
        ]
        st.dataframe(removed_df[cols], width="stretch")


if __name__ == "__main__":
    main()
