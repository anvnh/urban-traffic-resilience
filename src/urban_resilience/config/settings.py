"""YAML configuration loaders, schema validation, and path resolution."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from urban_resilience.utils.logging import VALID_LOG_LEVELS
from urban_resilience.utils.paths import find_project_root, resolve_project_path

logger = logging.getLogger(__name__)

VALID_NETWORK_TYPES = frozenset({"drive", "drive_service", "walk", "bike", "all", "all_private"})
VALID_GRAPH_FORMATS = frozenset({"graphml"})
VALID_PARALLEL_EDGE_RULES = frozenset({"min_length", "max_length", "first"})


class ConfigurationError(ValueError):
    """Raised when a configuration file is missing, malformed, or invalid."""


@dataclass(frozen=True)
class ProjectSettings:
    """Core project identity and reproducibility configuration."""

    name: str
    application_name: str
    random_seed: int


@dataclass(frozen=True)
class PathSettings:
    """Resolved project directory paths."""

    data_dir: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    results_dir: Path
    checkpoints_dir: Path


@dataclass(frozen=True)
class LoggingSettings:
    """Application logging settings."""

    level: str


@dataclass(frozen=True)
class AppConfig:
    """Validated top-level application configuration."""

    project_root: Path
    project: ProjectSettings
    paths: PathSettings
    logging: LoggingSettings


@dataclass(frozen=True)
class StudyAreaSettings:
    """Geographic study area definition for OpenStreetMap data collection."""

    name: str
    description: str
    places: tuple[str, ...]


@dataclass(frozen=True)
class DataCollectionSettings:
    """OpenStreetMap network download and storage parameters."""

    network_type: str
    graph_format: str
    raw_filename: str
    metadata_filename: str
    simplify: bool
    retain_all: bool
    use_cache: bool


@dataclass(frozen=True)
class PreprocessingSettings:
    """Graph preprocessing, projection, and export parameters."""

    parallel_edge_rule: str = "min_length"
    remove_self_loops: bool = True
    extract_lcc: bool = True
    projected_crs: str = "auto"
    directed_graph_filename: str = "road_network_directed.graphml"
    undirected_graph_filename: str = "road_network_undirected.graphml"
    lcc_graph_filename: str = "road_network_lcc.graphml"
    nodes_filename: str = "nodes.csv"
    edges_filename: str = "edges.csv"
    geopackage_filename: str = "road_network.gpkg"
    summary_filename: str = "preprocessing_summary.json"


@dataclass(frozen=True)
class DataConfig:
    """Validated data collection and preprocessing configuration."""

    study_area: StudyAreaSettings
    collection: DataCollectionSettings
    preprocessing: PreprocessingSettings = field(default_factory=PreprocessingSettings)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load and parse a YAML mapping from disk.

    Parameters
    ----------
    path:
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed YAML top-level mapping.

    Raises
    ------
    ConfigurationError
        If the file does not exist, cannot be parsed, or does not contain a YAML mapping.
    """
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: '{path}'.")

    try:
        content = path.read_text(encoding="utf-8")
        data = yaml.safe_load(content)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Failed to parse YAML configuration '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigurationError(
            f"Configuration file '{path}' must define a YAML mapping at the root."
        )

    return data


def _require_section(raw: Mapping[str, Any], key: str, source: Path) -> Mapping[str, Any]:
    section = raw.get(key)
    if not isinstance(section, Mapping):
        raise ConfigurationError(f"Missing or invalid '{key}' mapping in '{source}'.")
    return section


def _require_non_empty_str(mapping: Mapping[str, Any], key: str, section: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"'{section}.{key}' must be a non-empty string.")
    return value.strip()


def _require_non_negative_int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigurationError(f"'{section}.{key}' must be a non-negative integer.")
    return value


def _require_bool(mapping: Mapping[str, Any], key: str, section: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise ConfigurationError(f"'{section}.{key}' must be a boolean.")
    return value


def _require_non_empty_str_list(
    mapping: Mapping[str, Any], key: str, section: str
) -> tuple[str, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or not value:
        raise ConfigurationError(f"'{section}.{key}' must be a non-empty list of strings.")

    cleaned: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ConfigurationError(f"'{section}.{key}[{index}]' must be a non-empty string.")
        cleaned.append(item.strip())
    return tuple(cleaned)


def load_app_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> AppConfig:
    """Load and validate the default application configuration.

    Parameters
    ----------
    config_path:
        Optional path to ``default.yaml``. Defaults to ``<project_root>/configs/default.yaml``.
    project_root:
        Optional project root override. Auto-discovered from ``pyproject.toml`` if omitted.

    Returns
    -------
    AppConfig
        Validated application settings with resolved paths.

    Raises
    ------
    ConfigurationError
        If the configuration file is missing or contains invalid values.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_config_path = config_path or (root / "configs" / "default.yaml")
    raw = load_yaml(resolved_config_path)

    project_raw = _require_section(raw, "project", resolved_config_path)
    paths_raw = _require_section(raw, "paths", resolved_config_path)
    logging_raw = _require_section(raw, "logging", resolved_config_path)

    project = ProjectSettings(
        name=_require_non_empty_str(project_raw, "name", "project"),
        application_name=_require_non_empty_str(project_raw, "application_name", "project"),
        random_seed=_require_non_negative_int(project_raw, "random_seed", "project"),
    )

    paths = PathSettings(
        data_dir=resolve_project_path(_require_non_empty_str(paths_raw, "data_dir", "paths"), root),
        raw_dir=resolve_project_path(_require_non_empty_str(paths_raw, "raw_dir", "paths"), root),
        interim_dir=resolve_project_path(
            _require_non_empty_str(paths_raw, "interim_dir", "paths"), root
        ),
        processed_dir=resolve_project_path(
            _require_non_empty_str(paths_raw, "processed_dir", "paths"), root
        ),
        results_dir=resolve_project_path(
            _require_non_empty_str(paths_raw, "results_dir", "paths"), root
        ),
        checkpoints_dir=resolve_project_path(
            _require_non_empty_str(paths_raw, "checkpoints_dir", "paths"), root
        ),
    )

    log_level = _require_non_empty_str(logging_raw, "level", "logging").upper()
    if log_level not in VALID_LOG_LEVELS:
        valid_options = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ConfigurationError(
            f"'logging.level' must be one of ({valid_options}), got '{log_level}'."
        )

    logger.debug("Loaded application configuration from '%s'.", resolved_config_path)
    return AppConfig(
        project_root=root,
        project=project,
        paths=paths,
        logging=LoggingSettings(level=log_level),
    )


def load_data_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> DataConfig:
    """Load and validate the OpenStreetMap data collection configuration.

    Parameters
    ----------
    config_path:
        Optional path to ``data.yaml``. Defaults to ``<project_root>/configs/data.yaml``.
    project_root:
        Optional project root override. Auto-discovered from ``pyproject.toml`` if omitted.

    Returns
    -------
    DataConfig
        Validated study area and data collection settings.

    Raises
    ------
    ConfigurationError
        If the configuration file is missing or contains invalid values.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_config_path = config_path or (root / "configs" / "data.yaml")
    raw = load_yaml(resolved_config_path)

    study_raw = _require_section(raw, "study_area", resolved_config_path)
    study_area = StudyAreaSettings(
        name=_require_non_empty_str(study_raw, "name", "study_area"),
        description=_require_non_empty_str(study_raw, "description", "study_area"),
        places=_require_non_empty_str_list(study_raw, "places", "study_area"),
    )

    collection_raw = _require_section(raw, "collection", resolved_config_path)
    network_type = _require_non_empty_str(collection_raw, "network_type", "collection")
    if network_type not in VALID_NETWORK_TYPES:
        valid_types = ", ".join(sorted(VALID_NETWORK_TYPES))
        raise ConfigurationError(
            f"'collection.network_type' must be one of ({valid_types}), got '{network_type}'."
        )

    graph_format = _require_non_empty_str(collection_raw, "graph_format", "collection").lower()
    if graph_format not in VALID_GRAPH_FORMATS:
        valid_formats = ", ".join(sorted(VALID_GRAPH_FORMATS))
        raise ConfigurationError(
            f"'collection.graph_format' must be one of ({valid_formats}), got '{graph_format}'."
        )

    collection = DataCollectionSettings(
        network_type=network_type,
        graph_format=graph_format,
        raw_filename=_require_non_empty_str(collection_raw, "raw_filename", "collection"),
        metadata_filename=_require_non_empty_str(collection_raw, "metadata_filename", "collection"),
        simplify=_require_bool(collection_raw, "simplify", "collection"),
        retain_all=_require_bool(collection_raw, "retain_all", "collection"),
        use_cache=_require_bool(collection_raw, "use_cache", "collection"),
    )

    preprocessing_raw = _require_section(raw, "preprocessing", resolved_config_path)
    parallel_edge_rule = _require_non_empty_str(
        preprocessing_raw, "parallel_edge_rule", "preprocessing"
    ).lower()
    if parallel_edge_rule not in VALID_PARALLEL_EDGE_RULES:
        valid_rules = ", ".join(sorted(VALID_PARALLEL_EDGE_RULES))
        raise ConfigurationError(
            f"'preprocessing.parallel_edge_rule' must be one of ({valid_rules}), "
            f"got '{parallel_edge_rule}'."
        )

    preprocessing = PreprocessingSettings(
        parallel_edge_rule=parallel_edge_rule,
        remove_self_loops=_require_bool(preprocessing_raw, "remove_self_loops", "preprocessing"),
        extract_lcc=_require_bool(preprocessing_raw, "extract_lcc", "preprocessing"),
        projected_crs=_require_non_empty_str(preprocessing_raw, "projected_crs", "preprocessing"),
        directed_graph_filename=_require_non_empty_str(
            preprocessing_raw, "directed_graph_filename", "preprocessing"
        ),
        undirected_graph_filename=_require_non_empty_str(
            preprocessing_raw, "undirected_graph_filename", "preprocessing"
        ),
        lcc_graph_filename=_require_non_empty_str(
            preprocessing_raw, "lcc_graph_filename", "preprocessing"
        ),
        nodes_filename=_require_non_empty_str(preprocessing_raw, "nodes_filename", "preprocessing"),
        edges_filename=_require_non_empty_str(preprocessing_raw, "edges_filename", "preprocessing"),
        geopackage_filename=_require_non_empty_str(
            preprocessing_raw, "geopackage_filename", "preprocessing"
        ),
        summary_filename=_require_non_empty_str(
            preprocessing_raw, "summary_filename", "preprocessing"
        ),
    )

    logger.debug("Loaded data configuration from '%s'.", resolved_config_path)
    return DataConfig(study_area=study_area, collection=collection, preprocessing=preprocessing)
