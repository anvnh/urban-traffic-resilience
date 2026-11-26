"""Streamlit Page 05: Model Evaluation, Baselines, and Training History."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from urban_resilience.config import load_app_config, load_data_config
from urban_resilience.visualization import (
    VisualizationError,
    build_model_comparison_chart,
    build_training_history_chart,
    load_evaluation_payload,
    load_experiment_details,
)

st.set_page_config(page_title="Model Evaluation | UrbanResilience", layout="wide")


@st.cache_data(ttl=300)
def _cached_evaluation() -> dict[str, object]:
    app_config = load_app_config()
    data_config = load_data_config(project_root=app_config.project_root)
    return load_evaluation_payload(app_config, data_config)


def main() -> None:
    """Render validation selection results, final test comparison, and training logs."""
    st.title("05 — Model Evaluation & Experiment Tracking")
    st.caption(
        "Validation-stage model selection (Phase 07 local search) kept strictly separate from "
        "one-time final evaluation on the held-out test mask."
    )

    try:
        payload = _cached_evaluation()
    except VisualizationError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unexpected error loading model evaluation artifacts: {exc}")
        st.stop()

    experiments_df = payload["experiments_df"]
    seed_summary_df = payload["seed_summary_df"]
    final_test_df = payload["final_test_df"]
    best_model = payload["best_model"]
    final_eval = payload["final_evaluation"]

    selected_gnn = best_model.get("selected_gnn", {})
    contamination_note = final_eval.get(
        "contamination_disclosure",
        best_model.get("phase06_historical_note", ""),
    )
    st.warning(
        f"**Declared Evaluation Setting (`transductive_single_graph`):** {contamination_note}"
    )

    tab_test, tab_val, tab_inspector = st.tabs(
        [
            "Final Held-Out Test Comparison",
            "Validation Selection & Baselines",
            "Experiment Architecture & History Inspector",
        ]
    )

    with tab_test:
        st.subheader("Final Evaluation on Held-Out Test Split (`test_mask`, N = 431)")
        if selected_gnn:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Selected GNN", str(selected_gnn.get("experiment_id", "N/A")))
            k2.metric("Architecture", str(selected_gnn.get("model", "N/A")).upper())
            k3.metric("Parameters", f"{int(selected_gnn.get('parameter_count', 0)):,}")
            k4.metric(
                "Selection Mean Val Spearman ρ",
                f"{float(selected_gnn.get('val_spearman_rho_mean', 0.0)):.4f}",
            )

        if final_test_df.empty:
            st.info("final_test_comparison.csv not found.")
        else:
            st.dataframe(final_test_df, width="stretch")
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    build_model_comparison_chart(
                        final_test_df,
                        model_col="model",
                        metric_col="spearman_rho",
                        title="Final Test Ranking Correlation (Spearman ρ — Higher is Better)",
                        x_label="Test Spearman ρ",
                    ),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    build_model_comparison_chart(
                        final_test_df,
                        model_col="model",
                        metric_col="rmse",
                        title="Final Test Error (RMSE — Lower is Better)",
                        x_label="Test RMSE",
                    ),
                    width="stretch",
                )

    with tab_val:
        st.subheader("Multi-Seed Validation Summary (Phase 07 Selection Stage)")
        if not seed_summary_df.empty:
            st.dataframe(seed_summary_df, width="stretch")
            st.plotly_chart(
                build_model_comparison_chart(
                    seed_summary_df,
                    model_col="config_id",
                    metric_col="val_spearman_rho_mean",
                    title="Validation Mean Spearman ρ Across Seeds (42, 123, 2026)",
                    x_label="Mean Validation Spearman ρ",
                ),
                width="stretch",
            )

        st.subheader("All Logged Experiments in SQLite (`model_experiments`)")
        st.caption(
            "Validation metrics reflect selection performance; `phase06_reference` "
            "(`experiment-001`) is archived separately as a historical baseline."
        )
        show_cols = [
            "experiment_id",
            "model_name",
            "stage",
            "random_seed",
            "parameter_count",
            "best_epoch",
            "epochs_trained",
            "training_duration_seconds",
            "val_mae",
            "val_rmse",
            "val_r2",
            "val_spearman_rho",
            "val_precision_at_20",
            "is_selected_gnn",
        ]
        present_cols = [col for col in show_cols if col in experiments_df.columns]
        st.dataframe(experiments_df[present_cols], width="stretch")

    with tab_inspector:
        st.subheader("Inspect Architecture, Training Configuration & Loss Curves")
        gnn_and_mlp = experiments_df[experiments_df["checkpoint_dir"].notna()][
            "experiment_id"
        ].tolist()
        if not gnn_and_mlp:
            st.info("No neural training logs found.")
        else:
            default_idx = 0
            selected_id = str(selected_gnn.get("experiment_id", ""))
            if selected_id in gnn_and_mlp:
                default_idx = gnn_and_mlp.index(selected_id)

            chosen_exp = st.selectbox(
                "Experiment ID",
                options=gnn_and_mlp,
                index=default_idx,
            )
            app_config = load_app_config()
            details = load_experiment_details(app_config, chosen_exp)
            row = experiments_df[experiments_df["experiment_id"] == chosen_exp].iloc[0]

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Model", str(row["model_name"]).upper())
            s2.metric(
                "Best Epoch",
                f"{int(row['best_epoch'])}" if pd.notna(row["best_epoch"]) else "N/A",
            )
            s3.metric(
                "Val MAE", f"{float(row['val_mae']):.6f}" if pd.notna(row["val_mae"]) else "N/A"
            )
            s4.metric(
                "Val Spearman ρ",
                f"{float(row['val_spearman_rho']):.4f}"
                if pd.notna(row["val_spearman_rho"])
                else "N/A",
            )

            history_df = details["history_df"]
            if not history_df.empty:
                best_ep = int(row["best_epoch"]) if pd.notna(row["best_epoch"]) else None
                st.plotly_chart(
                    build_training_history_chart(
                        history_df,
                        best_epoch=best_ep,
                        title=f"Training & Validation Loss Curve ({chosen_exp})",
                    ),
                    width="stretch",
                )
            else:
                st.info(f"No `training_history.csv` saved for `{chosen_exp}`.")

            cfg_col, meta_col = st.columns(2)
            with cfg_col:
                st.markdown("**Model & Training Configuration**")
                st.json(details["config"] or {"note": "config.yaml not available."})
            with meta_col:
                st.markdown("**Experiment Execution Metadata**")
                st.json(details["metadata"] or {"note": "metadata.json not available."})


if __name__ == "__main__":
    main()
