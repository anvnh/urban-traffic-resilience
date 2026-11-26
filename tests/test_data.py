"""Offline unit tests for OpenStreetMap data collection and validation."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pytest
from requests import ConnectionError as RequestsConnectionError
from shapely.geometry import Point, Polygon

from urban_resilience.config import (
    AppConfig,
    DataCollectionSettings,
    DataConfig,
    LoggingSettings,
    PathSettings,
    ProjectSettings,
    StudyAreaSettings,
)
from urban_resilience.data import (
    DataCollectionError,
    collect_road_network,
    load_raw_graph,
    resolve_study_area,
    validate_raw_graph,
)
from urban_resilience.data.osm_collector import _download_graph_with_fallback


def _make_test_configs(tmp_path: Path) -> tuple[AppConfig, DataConfig]:
    paths = PathSettings(
        data_dir=tmp_path / "data",
        raw_dir=tmp_path / "data" / "raw",
        interim_dir=tmp_path / "data" / "interim",
        processed_dir=tmp_path / "data" / "processed",
        results_dir=tmp_path / "results",
        checkpoints_dir=tmp_path / "checkpoints",
    )
    app_config = AppConfig(
        project_root=tmp_path,
        project=ProjectSettings(
            name="urban-traffic-resilience",
            application_name="UrbanResilience",
            random_seed=42,
        ),
        paths=paths,
        logging=LoggingSettings(level="INFO"),
    )
    data_config = DataConfig(
        study_area=StudyAreaSettings(
            name="test_da_nang",
            description="Synthetic test study area",
            places=("Area A", "Area B"),
        ),
        collection=DataCollectionSettings(
            network_type="drive",
            graph_format="graphml",
            raw_filename="road_network.graphml",
            metadata_filename="road_network_metadata.json",
            simplify=True,
            retain_all=True,
            use_cache=False,
        ),
    )
    return app_config, data_config


def _make_sample_multidigraph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    graph.add_node(1, x=108.205, y=16.055)
    graph.add_node(2, x=108.215, y=16.055)
    graph.add_node(3, x=108.215, y=16.065)
    graph.add_edge(1, 2, key=0, length=120.5, highway="primary")
    graph.add_edge(2, 1, key=0, length=120.5, highway="primary")
    graph.add_edge(2, 3, key=0, length=95.0, highway="secondary")
    return graph


def test_validate_raw_graph_accepts_valid_multidigraph() -> None:
    """Valid MultiDiGraph with CRS, finite coordinates, and non-negative lengths passes."""
    graph = _make_sample_multidigraph()
    validate_raw_graph(graph)


def test_validate_raw_graph_rejects_invalid_inputs() -> None:
    """Invalid graph types, empty graphs, missing coordinates, or negative lengths raise."""
    with pytest.raises(DataCollectionError, match="MultiDiGraph"):
        validate_raw_graph(nx.Graph())

    empty_graph = nx.MultiDiGraph(crs="EPSG:4326")
    with pytest.raises(DataCollectionError, match="zero nodes"):
        validate_raw_graph(empty_graph)

    missing_coords = _make_sample_multidigraph()
    del missing_coords.nodes[1]["x"]
    with pytest.raises(DataCollectionError, match="missing 'x' or 'y'"):
        validate_raw_graph(missing_coords)

    negative_edge = _make_sample_multidigraph()
    negative_edge[1][2][0]["length"] = -5.0
    with pytest.raises(DataCollectionError, match="invalid length"):
        validate_raw_graph(negative_edge)


def test_resolve_study_area_dissolves_adjacent_polygons(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adjacent geocoded polygons should merge into a single study area boundary."""
    poly_a = Polygon([(108.20, 16.05), (108.21, 16.05), (108.21, 16.07), (108.20, 16.07)])
    poly_b = Polygon([(108.21, 16.05), (108.23, 16.05), (108.23, 16.07), (108.21, 16.07)])
    mock_gdf = gpd.GeoDataFrame(
        [
            {
                "display_name": "Area A",
                "osm_type": "relation",
                "osm_id": 101,
                "class": "boundary",
                "type": "administrative",
                "geometry": poly_a,
            },
            {
                "display_name": "Area B",
                "osm_type": "relation",
                "osm_id": 102,
                "class": "boundary",
                "type": "administrative",
                "geometry": poly_b,
            },
        ],
        crs="EPSG:4326",
    )
    monkeypatch.setattr("osmnx.geocode_to_gdf", lambda places: mock_gdf)

    resolved = resolve_study_area("test_da_nang", "Synthetic union", ("Area A", "Area B"))

    assert resolved.boundary_geometry.geom_type == "Polygon"
    assert len(resolved.resolved_records) == 2
    assert resolved.resolved_records[0]["osm_id"] == 101


def test_resolve_study_area_rejects_non_polygon_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Point geometries returned by Nominatim must raise DataCollectionError."""
    point_gdf = gpd.GeoDataFrame(
        [{"display_name": "Point Place", "geometry": Point(108.2, 16.06)}],
        crs="EPSG:4326",
    )
    monkeypatch.setattr("osmnx.geocode_to_gdf", lambda places: point_gdf)

    with pytest.raises(DataCollectionError, match="unsupported type 'Point'"):
        resolve_study_area("bad_area", "Point only", ("Point Place",))


def test_resolve_study_area_wraps_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Network errors from OSMnx geocoding must raise DataCollectionError."""

    def _raise_connection_error(_places: list[str]) -> gpd.GeoDataFrame:
        raise RequestsConnectionError("offline")

    monkeypatch.setattr("osmnx.geocode_to_gdf", _raise_connection_error)

    with pytest.raises(DataCollectionError, match="Failed to geocode"):
        resolve_study_area("offline_area", "Offline", ("Area A",))


def test_collect_road_network_saves_and_reuses_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """collect_road_network persists GraphML/GeoJSON/metadata and reuses existing outputs."""
    app_config, data_config = _make_test_configs(tmp_path)
    poly_a = Polygon([(108.20, 16.05), (108.21, 16.05), (108.21, 16.07), (108.20, 16.07)])
    poly_b = Polygon([(108.21, 16.05), (108.23, 16.05), (108.23, 16.07), (108.21, 16.07)])
    mock_gdf = gpd.GeoDataFrame(
        [
            {
                "display_name": "Area A",
                "osm_type": "relation",
                "osm_id": 101,
                "class": "boundary",
                "type": "administrative",
                "geometry": poly_a,
            },
            {
                "display_name": "Area B",
                "osm_type": "relation",
                "osm_id": 102,
                "class": "boundary",
                "type": "administrative",
                "geometry": poly_b,
            },
        ],
        crs="EPSG:4326",
    )
    sample_graph = _make_sample_multidigraph()

    download_calls = 0

    def _mock_graph_from_bbox(*_args: object, **_kwargs: object) -> nx.MultiDiGraph:
        nonlocal download_calls
        download_calls += 1
        return sample_graph

    monkeypatch.setattr("osmnx.geocode_to_gdf", lambda _places: mock_gdf)
    monkeypatch.setattr("osmnx.graph_from_bbox", _mock_graph_from_bbox)

    first = collect_road_network(app_config, data_config, force=False)
    assert not first.used_existing_artifacts
    assert download_calls == 1
    assert first.graphml_path.is_file()
    assert first.metadata_path.is_file()
    assert first.boundary_path.is_file()

    loaded_metadata = json.loads(first.metadata_path.read_text(encoding="utf-8"))
    assert loaded_metadata["study_area"]["name"] == "test_da_nang"
    assert loaded_metadata["graph_summary"]["node_count"] == 3
    assert loaded_metadata["graph_summary"]["edge_count"] == 3

    reloaded_graph = load_raw_graph(first.graphml_path)
    assert reloaded_graph.number_of_nodes() == 3

    second = collect_road_network(app_config, data_config, force=False)
    assert second.used_existing_artifacts
    assert download_calls == 1

    forced = collect_road_network(app_config, data_config, force=True)
    assert not forced.used_existing_artifacts
    assert download_calls == 2


def test_download_graph_with_fallback_uses_secondary_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient errors on the primary Overpass endpoint should fall back cleanly."""
    import osmnx as ox

    sample_graph = _make_sample_multidigraph()
    attempted_urls: list[str] = []
    original_url = ox.settings.overpass_url

    def _mock_graph_from_bbox(*_args: object, **_kwargs: object) -> nx.MultiDiGraph:
        attempted_urls.append(ox.settings.overpass_url)
        if len(attempted_urls) == 1:
            raise RuntimeError("502 Bad Gateway")
        return sample_graph

    monkeypatch.setattr("osmnx.graph_from_bbox", _mock_graph_from_bbox)
    polygon = Polygon([(108.20, 16.05), (108.22, 16.05), (108.22, 16.07), (108.20, 16.07)])

    graph, endpoint = _download_graph_with_fallback(
        boundary_geometry=polygon,
        network_type="drive",
        simplify=True,
        retain_all=True,
        overpass_urls=("https://primary.example/api", "https://backup.example/api"),
        backoff_seconds=0.0,
    )

    assert graph.number_of_nodes() == 3
    assert endpoint == "https://backup.example/api"
    assert attempted_urls == ["https://primary.example/api", "https://backup.example/api"]
    assert ox.settings.overpass_url == original_url
