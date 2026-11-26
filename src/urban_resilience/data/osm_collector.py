"""OpenStreetMap road network retrieval, validation, and metadata export."""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import osmnx as ox
from requests import RequestException
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from urban_resilience.config import AppConfig, DataConfig
from urban_resilience.utils.paths import ensure_directory

logger = logging.getLogger(__name__)

OSM_ATTRIBUTION = "OpenStreetMap contributors (ODbL)"
OSM_USER_AGENT = "urban-traffic-resilience/0.1.0 (academic structural resilience research)"
DEFAULT_REQUEST_TIMEOUT = 60
DEFAULT_OVERPASS_URLS: tuple[str, ...] = (
    "https://overpass-api.de/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
)


class DataCollectionError(RuntimeError):
    """Raised when OpenStreetMap data retrieval or validation fails."""


@dataclass(frozen=True)
class ResolvedStudyArea:
    """Geocoded administrative study area boundary and OSM provenance records."""

    name: str
    description: str
    places: tuple[str, ...]
    resolved_records: tuple[dict[str, Any], ...]
    boundary_gdf: gpd.GeoDataFrame
    boundary_geometry: Polygon | MultiPolygon


@dataclass(frozen=True)
class CollectionResult:
    """Artifacts and summary returned by road network collection."""

    graph: nx.MultiDiGraph
    metadata: dict[str, Any]
    graphml_path: Path
    metadata_path: Path
    boundary_path: Path
    used_existing_artifacts: bool


def _extract_resolved_records(
    places: Sequence[str],
    gdf: gpd.GeoDataFrame,
) -> tuple[dict[str, Any], ...]:
    if len(gdf) != len(places):
        raise DataCollectionError(f"Expected {len(places)} geocoded records, received {len(gdf)}.")

    records: list[dict[str, Any]] = []
    for index, query in enumerate(places):
        row = gdf.iloc[index]
        geom = row.geometry
        if geom is None or geom.is_empty:
            raise DataCollectionError(f"Geocoded geometry for '{query}' is empty.")
        if not isinstance(geom, (Polygon, MultiPolygon)):
            raise DataCollectionError(
                f"Geocoded geometry for '{query}' has unsupported type '{geom.geom_type}'. "
                "Expected Polygon or MultiPolygon."
            )

        osm_id_raw = row.get("osm_id")
        osm_id = int(osm_id_raw) if osm_id_raw is not None else None
        records.append(
            {
                "query": query,
                "display_name": str(row.get("display_name", "")),
                "osm_type": str(row.get("osm_type", "")),
                "osm_id": osm_id,
                "class": str(row.get("class", "")),
                "type": str(row.get("type", "")),
            }
        )
    return tuple(records)


def resolve_study_area(
    name: str,
    description: str,
    places: Sequence[str],
) -> ResolvedStudyArea:
    """Geocode configured place names via OSMnx and dissolve them into one boundary.

    Parameters
    ----------
    name:
        Identifier for the study area.
    description:
        Human-readable study area description.
    places:
        Non-empty sequence of OpenStreetMap Nominatim place queries.

    Returns
    -------
    ResolvedStudyArea
        Geocoded records, GeoDataFrame, and dissolved polygonal boundary in WGS84.

    Raises
    ------
    DataCollectionError
        If geocoding fails or any place does not resolve to a valid polygon.
    """
    if not places:
        raise DataCollectionError("At least one place query is required to resolve a study area.")

    logger.info("Resolving %d study area boundary queries via OSMnx Nominatim.", len(places))
    try:
        boundary_gdf = ox.geocode_to_gdf(list(places))
    except (RequestException, ValueError, KeyError, RuntimeError) as exc:
        raise DataCollectionError(
            f"Failed to geocode study area places {list(places)!r}: {exc}"
        ) from exc

    records = _extract_resolved_records(places, boundary_gdf)
    merged: BaseGeometry = unary_union(list(boundary_gdf.geometry))
    if merged.is_empty or not isinstance(merged, (Polygon, MultiPolygon)):
        raise DataCollectionError(
            f"Dissolved study area boundary must be Polygon or MultiPolygon, got "
            f"'{merged.geom_type}'."
        )

    if not merged.is_valid:
        merged = merged.buffer(0)
        if not isinstance(merged, (Polygon, MultiPolygon)) or merged.is_empty:
            raise DataCollectionError("Dissolved study area boundary geometry is invalid.")

    logger.info(
        "Resolved study area '%s' (%s, %d sub-areas).",
        name,
        merged.geom_type,
        len(records),
    )
    return ResolvedStudyArea(
        name=name,
        description=description,
        places=tuple(places),
        resolved_records=records,
        boundary_gdf=boundary_gdf,
        boundary_geometry=merged,
    )


def validate_raw_graph(graph: nx.Graph) -> None:
    """Validate structural integrity and required geographic attributes of a raw OSM graph.

    Parameters
    ----------
    graph:
        Downloaded road network graph.

    Raises
    ------
    DataCollectionError
        If the graph is empty, is not a directed multigraph, lacks CRS, or has invalid
        node coordinates or negative edge lengths.
    """
    if not isinstance(graph, nx.MultiDiGraph):
        raise DataCollectionError(
            f"Expected raw OSM graph to be nx.MultiDiGraph, got {type(graph).__name__}."
        )
    if graph.number_of_nodes() == 0:
        raise DataCollectionError("Downloaded road network graph contains zero nodes.")
    if graph.number_of_edges() == 0:
        raise DataCollectionError("Downloaded road network graph contains zero edges.")

    crs = graph.graph.get("crs")
    if not crs:
        raise DataCollectionError("Downloaded road network graph is missing CRS metadata.")

    for node_id, attrs in graph.nodes(data=True):
        x = attrs.get("x")
        y = attrs.get("y")
        if x is None or y is None:
            raise DataCollectionError(f"Node {node_id!r} is missing 'x' or 'y' coordinate.")
        if not (math.isfinite(float(x)) and math.isfinite(float(y))):
            raise DataCollectionError(
                f"Node {node_id!r} has non-finite coordinates ({x!r}, {y!r})."
            )

    for u, v, k, attrs in graph.edges(keys=True, data=True):
        length = attrs.get("length")
        if length is not None:
            numeric_length = float(length)
            if not math.isfinite(numeric_length) or numeric_length < 0:
                raise DataCollectionError(
                    f"Edge ({u!r}, {v!r}, {k!r}) has invalid length {length!r}."
                )


def build_collection_metadata(
    graph: nx.MultiDiGraph,
    data_config: DataConfig,
    resolved_area: ResolvedStudyArea,
    retrieved_at_utc: str,
    graphml_rel_path: str,
    boundary_rel_path: str,
    metadata_rel_path: str,
) -> dict[str, Any]:
    """Construct provenance and summary metadata for the collected road network."""
    minx, miny, maxx, maxy = resolved_area.boundary_geometry.bounds
    return {
        "data_source": "OpenStreetMap (via OSMnx)",
        "attribution": OSM_ATTRIBUTION,
        "retrieved_at_utc": retrieved_at_utc,
        "study_area": {
            "name": resolved_area.name,
            "description": resolved_area.description,
            "places": list(resolved_area.places),
            "resolved_places": list(resolved_area.resolved_records),
            "boundary_geometry_type": resolved_area.boundary_geometry.geom_type,
            "bounds_wgs84": {
                "min_lon": float(minx),
                "min_lat": float(miny),
                "max_lon": float(maxx),
                "max_lat": float(maxy),
            },
        },
        "collection": {
            "network_type": data_config.collection.network_type,
            "graph_format": data_config.collection.graph_format,
            "simplify": data_config.collection.simplify,
            "retain_all": data_config.collection.retain_all,
            "use_cache": data_config.collection.use_cache,
        },
        "graph_summary": {
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "crs": str(graph.graph.get("crs", "")),
            "is_directed": graph.is_directed(),
            "is_multigraph": graph.is_multigraph(),
        },
        "environment": {
            "osmnx_version": ox.__version__,
            "networkx_version": nx.__version__,
        },
        "artifacts": {
            "graphml": graphml_rel_path,
            "boundary_geojson": boundary_rel_path,
            "metadata": metadata_rel_path,
        },
    }


def _configure_osmnx_cache(use_cache: bool, cache_dir: Path) -> None:
    ox.settings.use_cache = use_cache
    ox.settings.http_user_agent = OSM_USER_AGENT
    ox.settings.requests_timeout = DEFAULT_REQUEST_TIMEOUT
    if use_cache:
        ensure_directory(cache_dir)
        ox.settings.cache_folder = str(cache_dir)


def _download_graph_with_fallback(
    boundary_geometry: Polygon | MultiPolygon,
    network_type: str,
    simplify: bool,
    retain_all: bool,
    overpass_urls: Sequence[str] = DEFAULT_OVERPASS_URLS,
    backoff_seconds: float = 2.0,
) -> tuple[nx.MultiDiGraph, str]:
    """Download an OSM graph via bounding box and clip to the exact study boundary.

    Querying Overpass with the bounding box avoids timeouts caused by high-vertex
    administrative boundary rings, while local polygon truncation preserves exact
    study area geometry and boundary ``street_count`` values.
    """
    original_url = ox.settings.overpass_url
    last_exc: Exception | None = None
    bbox = boundary_geometry.bounds

    try:
        for idx, endpoint in enumerate(overpass_urls):
            ox.settings.overpass_url = endpoint
            logger.info("Querying Overpass endpoint (bbox=%s): %s", bbox, endpoint)
            try:
                buffered_graph = ox.graph_from_bbox(
                    bbox=bbox,
                    network_type=network_type,
                    simplify=simplify,
                    retain_all=True,
                )
                clipped_graph = ox.truncate.truncate_graph_polygon(
                    buffered_graph,
                    boundary_geometry,
                    truncate_by_edge=False,
                )
                if not retain_all:
                    clipped_graph = ox.truncate.largest_component(clipped_graph, strongly=False)
                street_counts = ox.stats.count_streets_per_node(
                    buffered_graph,
                    nodes=clipped_graph.nodes,
                )
                nx.set_node_attributes(clipped_graph, values=street_counts, name="street_count")
                return clipped_graph, endpoint
            except (RequestException, ValueError, RuntimeError, OSError) as exc:
                last_exc = exc
                logger.warning("Overpass download failed on %s: %s", endpoint, exc)
                if idx + 1 < len(overpass_urls) and backoff_seconds > 0:
                    time.sleep(backoff_seconds)
    finally:
        ox.settings.overpass_url = original_url

    raise DataCollectionError(
        f"Failed to download road network from OpenStreetMap across endpoints "
        f"{list(overpass_urls)}: {last_exc}"
    ) from last_exc


def load_raw_graph(path: Path) -> nx.MultiDiGraph:
    """Load a previously saved GraphML road network from disk.

    Parameters
    ----------
    path:
        Path to the GraphML file.

    Returns
    -------
    nx.MultiDiGraph
        Loaded directed multigraph.

    Raises
    ------
    DataCollectionError
        If the GraphML file does not exist or fails validation.
    """
    if not path.is_file():
        raise DataCollectionError(f"GraphML file not found: '{path}'.")

    try:
        graph = ox.load_graphml(filepath=path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise DataCollectionError(f"Failed to load GraphML file '{path}': {exc}") from exc

    validate_raw_graph(graph)
    return graph


def collect_road_network(
    app_config: AppConfig,
    data_config: DataConfig,
    force: bool = False,
) -> CollectionResult:
    """Download (or load cached) OpenStreetMap road network and persist raw artifacts.

    Parameters
    ----------
    app_config:
        Validated application configuration with resolved project paths.
    data_config:
        Validated data collection configuration defining study area and OSMnx options.
    force:
        When ``True``, re-download and overwrite existing raw artifacts.

    Returns
    -------
    CollectionResult
        The validated raw graph, provenance metadata, and output file paths.

    Raises
    ------
    DataCollectionError
        If study area geocoding, graph download, validation, or file export fails.
    """
    raw_dir = ensure_directory(app_config.paths.raw_dir)
    graphml_path = raw_dir / data_config.collection.raw_filename
    metadata_path = raw_dir / data_config.collection.metadata_filename
    boundary_path = raw_dir / f"{data_config.study_area.name}_boundary.geojson"

    if not force and graphml_path.is_file() and metadata_path.is_file() and boundary_path.is_file():
        logger.info(
            "Existing raw road network artifacts found at '%s'. Skipping download (use force=True "
            "to refresh).",
            graphml_path,
        )
        graph = load_raw_graph(graphml_path)
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataCollectionError(
                f"Failed to read existing metadata file '{metadata_path}': {exc}"
            ) from exc
        return CollectionResult(
            graph=graph,
            metadata=metadata,
            graphml_path=graphml_path,
            metadata_path=metadata_path,
            boundary_path=boundary_path,
            used_existing_artifacts=True,
        )

    cache_dir = app_config.paths.interim_dir / "osmnx_cache"
    _configure_osmnx_cache(use_cache=data_config.collection.use_cache, cache_dir=cache_dir)

    resolved_area = resolve_study_area(
        name=data_config.study_area.name,
        description=data_config.study_area.description,
        places=data_config.study_area.places,
    )

    logger.info(
        "Downloading OpenStreetMap road network (network_type='%s', simplify=%s, retain_all=%s).",
        data_config.collection.network_type,
        data_config.collection.simplify,
        data_config.collection.retain_all,
    )
    graph, used_endpoint = _download_graph_with_fallback(
        boundary_geometry=resolved_area.boundary_geometry,
        network_type=data_config.collection.network_type,
        simplify=data_config.collection.simplify,
        retain_all=data_config.collection.retain_all,
    )

    validate_raw_graph(graph)
    retrieved_at_utc = datetime.now(UTC).isoformat()

    try:
        ox.save_graphml(graph, filepath=graphml_path, gephi=True)
        resolved_area.boundary_gdf.to_file(boundary_path, driver="GeoJSON")
        metadata = build_collection_metadata(
            graph=graph,
            data_config=data_config,
            resolved_area=resolved_area,
            retrieved_at_utc=retrieved_at_utc,
            graphml_rel_path=str(graphml_path.relative_to(app_config.project_root)),
            boundary_rel_path=str(boundary_path.relative_to(app_config.project_root)),
            metadata_rel_path=str(metadata_path.relative_to(app_config.project_root)),
        )
        metadata["collection"]["overpass_endpoint"] = used_endpoint
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:
        raise DataCollectionError(f"Failed to persist raw road network artifacts: {exc}") from exc

    logger.info(
        "Saved raw road network (%d nodes, %d edges) to '%s'.",
        graph.number_of_nodes(),
        graph.number_of_edges(),
        graphml_path,
    )
    return CollectionResult(
        graph=graph,
        metadata=metadata,
        graphml_path=graphml_path,
        metadata_path=metadata_path,
        boundary_path=boundary_path,
        used_existing_artifacts=False,
    )
