"""Interactive Folium geographic map builders preserving real road coordinates."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import branca.colormap as cm
import folium
import pandas as pd

OSM_ATTRIBUTION = "&copy; OpenStreetMap contributors"

_COMMUNITY_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
    "#8c6d31",
    "#843c39",
    "#7b4173",
    "#3182bd",
    "#e6550d",
    "#31a354",
    "#756bb1",
    "#636363",
]


def _validate_geo_columns(df: pd.DataFrame, label: str) -> None:
    if df.empty:
        raise ValueError(f"{label} DataFrame cannot be empty for map visualization.")
    for col in ("node_id", "lon", "lat"):
        if col not in df.columns:
            raise ValueError(f"{label} DataFrame is missing required column '{col}'.")


def _compute_center_and_bounds(df: pd.DataFrame) -> tuple[list[float], list[list[float]]]:
    lat_vals = pd.to_numeric(df["lat"], errors="coerce").dropna()
    lon_vals = pd.to_numeric(df["lon"], errors="coerce").dropna()
    if lat_vals.empty or lon_vals.empty:
        raise ValueError("Cannot determine geographic bounds from missing coordinates.")
    center = [float(lat_vals.mean()), float(lon_vals.mean())]
    bounds = [
        [float(lat_vals.min()), float(lon_vals.min())],
        [float(lat_vals.max()), float(lon_vals.max())],
    ]
    return center, bounds


def _create_base_map(df: pd.DataFrame, *, zoom_start: int = 14) -> folium.Map:
    center, bounds = _compute_center_and_bounds(df)
    fmap = folium.Map(
        location=center,
        zoom_start=zoom_start,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr=OSM_ATTRIBUTION,
        name="OpenStreetMap",
        overlay=False,
        control=True,
    ).add_to(fmap)
    fmap.fit_bounds(bounds)
    return fmap


def _coord_lookup(nodes_df: pd.DataFrame) -> dict[int, tuple[float, float]]:
    return {
        int(row.node_id): (float(row.lon), float(row.lat))
        for row in nodes_df[["node_id", "lon", "lat"]].itertuples(index=False)
        if pd.notna(row.lon) and pd.notna(row.lat)
    }


def _edges_to_geojson(
    coords: dict[int, tuple[float, float]],
    edges_df: pd.DataFrame,
    *,
    allowed_nodes: set[int] | None = None,
    excluded_nodes: set[int] | None = None,
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    if edges_df.empty:
        return {"type": "FeatureCollection", "features": features}

    for row in edges_df[["u", "v"]].itertuples(index=False):
        u_id = int(row.u)
        v_id = int(row.v)
        if allowed_nodes is not None and (u_id not in allowed_nodes or v_id not in allowed_nodes):
            continue
        if excluded_nodes is not None and (u_id in excluded_nodes or v_id in excluded_nodes):
            continue
        p_u = coords.get(u_id)
        p_v = coords.get(v_id)
        if p_u is None or p_v is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[p_u[0], p_u[1]], [p_v[0], p_v[1]]],
                },
                "properties": {"u": u_id, "v": v_id},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def build_network_overview_map(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    critical_df: pd.DataFrame | None = None,
    top_k_markers: int = 20,
) -> folium.Map:
    """Render the study area road graph with optional highlighted top intersections."""
    _validate_geo_columns(nodes_df, "nodes")
    fmap = _create_base_map(nodes_df)
    coords = _coord_lookup(nodes_df)

    geojson = _edges_to_geojson(coords, edges_df)
    if geojson["features"]:
        folium.GeoJson(
            geojson,
            name="Road Network (LCC)",
            style_function=lambda _: {
                "color": "#2b6cb0",
                "weight": 1.8,
                "opacity": 0.7,
            },
        ).add_to(fmap)

    if critical_df is not None and not critical_df.empty:
        _validate_geo_columns(critical_df, "critical_intersections")
        hubs_group = folium.FeatureGroup(name=f"Top {top_k_markers} Critical Intersections")
        for idx, row in enumerate(critical_df.head(top_k_markers).itertuples(index=False), start=1):
            rank = int(getattr(row, "rank", getattr(row, "importance_rank", idx)))
            bet = float(getattr(row, "betweenness_centrality", 0.0))
            deg = int(getattr(row, "degree", 0))
            tooltip = (
                f"Rank #{rank} | Node {int(row.node_id)}<br>Betweenness: {bet:.4f} | Degree: {deg}"
            )
            folium.CircleMarker(
                location=[float(row.lat), float(row.lon)],
                radius=6,
                color="#9b2c2c",
                fill=True,
                fill_color="#e53e3e",
                fill_opacity=0.9,
                weight=1.5,
                tooltip=tooltip,
            ).add_to(hubs_group)
        hubs_group.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap


def build_centrality_community_map(
    node_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    mode: str = "centrality",
    metric_col: str = "betweenness_centrality",
    top_k: int = 20,
) -> folium.Map:
    """Visualize road intersections colored by centrality score or Louvain community."""
    _validate_geo_columns(node_df, "node_analysis")
    if mode not in {"centrality", "community"}:
        raise ValueError(f"Unsupported map mode '{mode}'. Expected 'centrality' or 'community'.")
    if mode == "centrality" and metric_col not in node_df.columns:
        raise ValueError(f"Centrality column '{metric_col}' not found in node analysis table.")
    if mode == "community" and "community_id" not in node_df.columns:
        raise ValueError("Column 'community_id' not found in node analysis table.")

    fmap = _create_base_map(node_df)
    coords = _coord_lookup(node_df)
    geojson = _edges_to_geojson(coords, edges_df)
    if geojson["features"]:
        folium.GeoJson(
            geojson,
            name="Road Edges",
            style_function=lambda _: {
                "color": "#718096",
                "weight": 1.3,
                "opacity": 0.45,
            },
        ).add_to(fmap)

    if mode == "community":
        comm_group = folium.FeatureGroup(name="Louvain Communities")
        for row in node_df.itertuples(index=False):
            cid = int(row.community_id)
            color = _COMMUNITY_PALETTE[cid % len(_COMMUNITY_PALETTE)]
            tooltip = (
                f"Node {int(row.node_id)} | Community #{cid}<br>"
                f"Degree: {int(getattr(row, 'degree', 0))} | "
                f"Importance Rank: #{int(getattr(row, 'importance_rank', 0))}"
            )
            folium.CircleMarker(
                location=[float(row.lat), float(row.lon)],
                radius=3.2,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.85,
                weight=0.5,
                tooltip=tooltip,
            ).add_to(comm_group)
        comm_group.add_to(fmap)
    else:
        vals = pd.to_numeric(node_df[metric_col], errors="coerce").fillna(0.0)
        vmin = float(vals.min())
        vmax = float(vals.max()) if float(vals.max()) > vmin else vmin + 1e-9
        colormap = cm.linear.YlOrRd_09.scale(vmin, vmax)
        colormap.caption = metric_col.replace("_", " ").title()
        colormap.add_to(fmap)

        ordered = node_df.sort_values(metric_col, ascending=False)
        top_ids = set(int(nid) for nid in ordered.head(top_k)["node_id"])

        all_nodes_group = folium.FeatureGroup(name="All Intersections")
        for row in node_df.itertuples(index=False):
            nid = int(row.node_id)
            score = float(getattr(row, metric_col) or 0.0)
            color = colormap(score)
            is_top = nid in top_ids
            tooltip = (
                f"Node {nid} | {metric_col}: {score:.5f}<br>"
                f"Rank #{int(getattr(row, 'importance_rank', 0))} | "
                f"Degree: {int(getattr(row, 'degree', 0))} | "
                f"Community #{int(getattr(row, 'community_id', -1))}"
            )
            folium.CircleMarker(
                location=[float(row.lat), float(row.lon)],
                radius=6.2 if is_top else 2.5,
                color="#1a202c" if is_top else color,
                fill=True,
                fill_color=color,
                fill_opacity=0.95 if is_top else 0.72,
                weight=1.4 if is_top else 0.3,
                tooltip=tooltip,
            ).add_to(all_nodes_group)
        all_nodes_group.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap


def build_prediction_map(
    pred_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    *,
    top_k: int = 20,
) -> folium.Map:
    """Visualize GNN predicted importance spatially alongside Top-K reference overlap."""
    _validate_geo_columns(pred_df, "node_predictions")
    fmap = _create_base_map(pred_df)
    coords = _coord_lookup(nodes_df if not nodes_df.empty else pred_df)

    geojson = _edges_to_geojson(coords, edges_df)
    if geojson["features"]:
        folium.GeoJson(
            geojson,
            name="Road Edges",
            style_function=lambda _: {
                "color": "#718096",
                "weight": 1.3,
                "opacity": 0.45,
            },
        ).add_to(fmap)

    preds = pd.to_numeric(pred_df["predicted_importance"], errors="coerce").fillna(0.0)
    vmin = float(preds.min())
    vmax = float(preds.max()) if float(preds.max()) > vmin else vmin + 1e-9
    colormap = cm.linear.viridis.scale(vmin, vmax)
    colormap.caption = "GNN Predicted Importance"
    colormap.add_to(fmap)

    pred_top_ids = set(int(nid) for nid in pred_df[pred_df["predicted_rank"] <= top_k]["node_id"])
    ref_top_ids = set(int(nid) for nid in pred_df[pred_df["reference_rank"] <= top_k]["node_id"])

    pred_group = folium.FeatureGroup(name="GNN Predicted Importance")
    for row in pred_df.itertuples(index=False):
        nid = int(row.node_id)
        score = float(row.predicted_importance)
        in_pred = nid in pred_top_ids
        in_ref = nid in ref_top_ids
        if in_pred and in_ref:
            ring_color = "#2f855a"
            status_tag = "Top-K Overlap"
            radius = 6.5
        elif in_pred:
            ring_color = "#2b6cb0"
            status_tag = "GNN Top-K Only"
            radius = 6.0
        elif in_ref:
            ring_color = "#c53030"
            status_tag = "Reference Top-K Only"
            radius = 5.5
        else:
            ring_color = colormap(score)
            status_tag = "Standard Node"
            radius = 2.4

        tooltip = (
            f"Node {nid} ({status_tag}) | Split: {row.split}<br>"
            f"Predicted: {score:.5f} (#{int(row.predicted_rank)})<br>"
            f"Reference: {float(row.reference_importance):.5f} (#{int(row.reference_rank)})"
        )
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=radius,
            color=ring_color,
            fill=True,
            fill_color=colormap(score),
            fill_opacity=0.92 if (in_pred or in_ref) else 0.72,
            weight=2.0 if (in_pred or in_ref) else 0.3,
            tooltip=tooltip,
        ).add_to(pred_group)
    pred_group.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap


def build_disrupted_network_map(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    removed_node_ids: Iterable[int],
    surviving_lcc_node_ids: Iterable[int],
    max_removed_markers: int = 350,
) -> folium.Map:
    """Render surviving LCC roads, disconnected fragments, and removed intersections."""
    _validate_geo_columns(nodes_df, "nodes")
    fmap = _create_base_map(nodes_df)
    coords = _coord_lookup(nodes_df)

    removed_list = [int(nid) for nid in removed_node_ids]
    removed_set = set(removed_list)
    lcc_set = {int(nid) for nid in surviving_lcc_node_ids}
    all_nodes_set = set(coords.keys())
    isolated_set = all_nodes_set - removed_set - lcc_set

    # Disrupted edges incident to removed nodes
    disrupted_edges = []
    surviving_lcc_edges = []
    island_edges = []
    for row in edges_df[["u", "v"]].itertuples(index=False):
        u_id = int(row.u)
        v_id = int(row.v)
        p_u = coords.get(u_id)
        p_v = coords.get(v_id)
        if p_u is None or p_v is None:
            continue
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [[p_u[0], p_u[1]], [p_v[0], p_v[1]]],
            },
            "properties": {"u": u_id, "v": v_id},
        }
        if u_id in removed_set or v_id in removed_set:
            disrupted_edges.append(feature)
        elif u_id in lcc_set and v_id in lcc_set:
            surviving_lcc_edges.append(feature)
        else:
            island_edges.append(feature)

    if disrupted_edges:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": disrupted_edges},
            name="Disrupted Edges",
            style_function=lambda _: {
                "color": "#cbd5e0",
                "weight": 1.2,
                "opacity": 0.45,
                "dashArray": "4,4",
            },
        ).add_to(fmap)

    if island_edges:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": island_edges},
            name="Disconnected Fragments",
            style_function=lambda _: {
                "color": "#d69e2e",
                "weight": 2.0,
                "opacity": 0.85,
            },
        ).add_to(fmap)

    if surviving_lcc_edges:
        folium.GeoJson(
            {"type": "FeatureCollection", "features": surviving_lcc_edges},
            name="Surviving Largest Component",
            style_function=lambda _: {
                "color": "#2b6cb0",
                "weight": 2.1,
                "opacity": 0.85,
            },
        ).add_to(fmap)

    if isolated_set:
        island_group = folium.FeatureGroup(name="Isolated Surviving Nodes")
        for nid in list(isolated_set)[:400]:
            lon, lat = coords[nid]
            folium.CircleMarker(
                location=[lat, lon],
                radius=2.8,
                color="#b7791f",
                fill=True,
                fill_color="#ecc94b",
                fill_opacity=0.85,
                weight=0.8,
                tooltip=f"Isolated Node {nid}",
            ).add_to(island_group)
        island_group.add_to(fmap)

    if removed_list:
        removed_group = folium.FeatureGroup(name="Removed Intersections")
        for step_idx, nid in enumerate(removed_list[:max_removed_markers], start=1):
            if nid not in coords:
                continue
            lon, lat = coords[nid]
            folium.CircleMarker(
                location=[lat, lon],
                radius=4.5,
                color="#742a2a",
                fill=True,
                fill_color="#e53e3e",
                fill_opacity=0.9,
                weight=1.0,
                tooltip=f"Removed Step #{step_idx} | Node {nid}",
            ).add_to(removed_group)
        removed_group.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap
