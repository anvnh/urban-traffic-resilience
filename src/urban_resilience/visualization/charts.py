"""Interactive Plotly chart builders for network analysis, GNN, and simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_centrality_distribution_chart(
    node_df: pd.DataFrame,
    metric_col: str,
    *,
    log_y: bool = True,
) -> go.Figure:
    """Build an interactive histogram of a structural centrality metric."""
    label = metric_col.replace("_", " ").title()
    fig = px.histogram(
        node_df,
        x=metric_col,
        nbins=40,
        title=f"{label} Distribution (N = {len(node_df):,})",
        labels={metric_col: label, "count": "Intersection Count"},
        color_discrete_sequence=["#2b6cb0"],
    )
    fig.update_layout(
        template="plotly_white",
        yaxis_type="log" if log_y else "linear",
        yaxis_title="Intersection Count" + (" (log)" if log_y else ""),
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return fig


def build_community_sizes_chart(node_df: pd.DataFrame) -> go.Figure:
    """Build a bar chart of intersection counts per Louvain community."""
    counts = (
        node_df.groupby("community_id", as_index=False)
        .size()
        .rename(columns={"size": "node_count"})
        .sort_values("node_count", ascending=False)
    )
    counts["community_label"] = counts["community_id"].astype(str)
    fig = px.bar(
        counts,
        x="community_label",
        y="node_count",
        title=f"Louvain Community Size Distribution ({len(counts)} Communities)",
        labels={"community_label": "Community ID", "node_count": "Intersections"},
        color="node_count",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return fig


def build_prediction_scatter_chart(
    pred_df: pd.DataFrame,
    *,
    split_filter: str = "all",
) -> go.Figure:
    """Plot GNN predicted importance against reference normalized betweenness centrality."""
    df = pred_df if split_filter == "all" else pred_df[pred_df["split"] == split_filter]
    if df.empty:
        return go.Figure().update_layout(title="No predictions available for selected split.")

    fig = px.scatter(
        df,
        x="reference_importance",
        y="predicted_importance",
        color="split",
        hover_data=["node_id", "predicted_rank", "reference_rank"],
        title=f"Predicted vs. Reference Importance (Split: {split_filter})",
        labels={
            "reference_importance": "Reference Betweenness Centrality",
            "predicted_importance": "GNN Predicted Importance",
            "split": "Dataset Split",
        },
        opacity=0.65,
        color_discrete_map={"train": "#718096", "val": "#dd6b20", "test": "#2b6cb0"},
    )

    low = float(min(df["reference_importance"].min(), df["predicted_importance"].min()))
    high = float(max(df["reference_importance"].max(), df["predicted_importance"].max()))
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Ideal y = x",
            line={"color": "#c53030", "dash": "dash", "width": 1.5},
        )
    )
    fig.update_layout(template="plotly_white", margin={"l": 40, "r": 20, "t": 50, "b": 40})
    return fig


def build_rank_comparison_chart(pred_df: pd.DataFrame, *, top_k: int = 25) -> go.Figure:
    """Compare GNN predicted rank vs reference rank for the highest-importance nodes."""
    top_df = pred_df.nsmallest(top_k, "reference_rank").copy()
    top_df["node_label"] = top_df["node_id"].astype(str)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Reference Rank",
            x=top_df["node_label"],
            y=top_df["reference_rank"],
            marker_color="#2f855a",
        )
    )
    fig.add_trace(
        go.Bar(
            name="GNN Predicted Rank",
            x=top_df["node_label"],
            y=top_df["predicted_rank"],
            marker_color="#2b6cb0",
        )
    )
    fig.update_layout(
        title=f"Rank Alignment on Top-{top_k} Reference Nodes (Lower Rank = More Critical)",
        xaxis_title="Intersection OSM Node ID",
        yaxis_title="Rank (1 = Highest)",
        barmode="group",
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 60},
    )
    return fig


def build_robustness_curves_chart(
    summary_df: pd.DataFrame,
    *,
    metric: str = "lcc",
    show_std_band: bool = True,
) -> go.Figure:
    """Build interactive resilience curves for S(q) or Global Efficiency."""
    if summary_df.empty:
        return go.Figure().update_layout(title="No simulation summary rows available.")

    y_col = "relative_largest_component_size_mean" if metric == "lcc" else "global_efficiency_mean"
    std_col = "relative_largest_component_size_std" if metric == "lcc" else "global_efficiency_std"
    y_title = "Relative LCC Size S(q)" if metric == "lcc" else "Global Network Efficiency E(q)"
    title = (
        "Largest Connected Component Degradation S(q)"
        if metric == "lcc"
        else "Global Network Efficiency Degradation E(q)"
    )

    styles = {
        "random": ("Random Failure (Mean ± 1 SD)", "#4a5568", "rgba(74, 85, 104, 0.16)"),
        "betweenness": (
            "Centrality-Based (Exact Betweenness, Static)",
            "#c53030",
            "rgba(197, 48, 48, 0.15)",
        ),
        "gnn": (
            "GNN-Based (Static Prediction)",
            "#2b6cb0",
            "rgba(43, 108, 176, 0.15)",
        ),
    }

    fig = go.Figure()
    for strategy, group in summary_df.groupby("strategy", sort=True):
        ordered = group.sort_values("removed_fraction")
        q_pct = ordered["removed_fraction"].to_numpy(dtype=np.float64) * 100.0
        y_vals = pd.to_numeric(ordered[y_col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(y_vals).all():
            continue

        label, color, band_color = styles.get(
            str(strategy), (str(strategy).title(), "#2f855a", "rgba(47, 133, 90, 0.15)")
        )
        std_vals = pd.to_numeric(ordered[std_col], errors="coerce").fillna(0.0).to_numpy()
        if show_std_band and np.any(std_vals > 0.0):
            upper = np.clip(y_vals + std_vals, 0.0, 1.0) if metric == "lcc" else y_vals + std_vals
            lower = np.maximum(0.0, y_vals - std_vals)
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([q_pct, q_pct[::-1]]),
                    y=np.concatenate([upper, lower[::-1]]),
                    fill="toself",
                    fillcolor=band_color,
                    line={"color": "rgba(255,255,255,0)"},
                    hoverinfo="skip",
                    showlegend=False,
                    name=f"{label} ± 1 SD",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=q_pct,
                y=y_vals,
                mode="lines+markers",
                name=label,
                line={"color": color, "width": 2.5},
                marker={"size": 7},
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Removed Intersections (%)",
        yaxis_title=y_title,
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.3},
        margin={"l": 40, "r": 20, "t": 50, "b": 60},
    )
    if metric == "lcc":
        fig.update_yaxes(range=[0.0, 1.05])
    return fig


def build_training_history_chart(
    history_df: pd.DataFrame,
    *,
    best_epoch: int | None = None,
    title: str = "Training vs. Validation Loss (MSE)",
) -> go.Figure:
    """Plot epoch-level train and validation MSE loss trajectories."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_df["epoch"],
            y=history_df["train_loss"],
            mode="lines",
            name="Train MSE",
            line={"color": "#2b6cb0", "width": 2.0},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["epoch"],
            y=history_df["val_loss"],
            mode="lines",
            name="Validation MSE",
            line={"color": "#dd6b20", "width": 2.0},
        )
    )
    if best_epoch is not None:
        fig.add_vline(
            x=best_epoch,
            line_dash="dash",
            line_color="#c53030",
            annotation_text=f"Best Epoch ({best_epoch})",
        )
    fig.update_layout(
        title=title,
        xaxis_title="Epoch",
        yaxis_title="MSE Loss",
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return fig


def build_model_comparison_chart(
    comparison_df: pd.DataFrame,
    *,
    model_col: str,
    metric_col: str,
    title: str,
    x_label: str,
) -> go.Figure:
    """Build horizontal bar chart comparing models on a validation or test metric."""
    clean = comparison_df.dropna(subset=[metric_col]).sort_values(metric_col, ascending=True)
    if clean.empty:
        return go.Figure().update_layout(title=f"No values for {metric_col}.")

    fig = px.bar(
        clean,
        x=metric_col,
        y=model_col,
        orientation="h",
        title=title,
        labels={model_col: "Model / Configuration", metric_col: x_label},
        color=metric_col,
        color_continuous_scale="Teal",
    )
    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return fig
