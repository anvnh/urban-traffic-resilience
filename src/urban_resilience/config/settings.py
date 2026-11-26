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
VALID_COMMUNITY_ALGORITHMS = frozenset({"louvain"})
VALID_SCALERS = frozenset({"standard", "minmax", "none"})
VALID_PYTORCH_MODELS = frozenset({"gcn", "graphsage", "gat", "residual_gcn", "mlp"})
VALID_SAGE_AGGRS = frozenset({"mean", "max", "add"})
VALID_DEVICES = frozenset({"auto", "cpu", "cuda"})
VALID_SELECTION_METRICS = frozenset({"spearman_rho", "rmse", "mae", "r2", "precision_at_20"})
VALID_SELECTION_MODES = frozenset({"max", "min"})
VALID_SIMULATION_STRATEGIES = frozenset({"random", "betweenness", "gnn"})
VALID_EFFICIENCY_NORMALIZATIONS = frozenset({"original_network_size", "surviving_nodes"})
VALID_RANK_METRICS = frozenset(
    {
        "degree_centrality",
        "betweenness_centrality",
        "betweenness_centrality_weighted",
        "closeness_centrality",
        "closeness_centrality_weighted",
        "eigenvector_centrality",
        "pagerank",
    }
)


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
    database_path: Path | None = None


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


@dataclass(frozen=True)
class AnalysisCentralitySettings:
    """Centrality computation toggles and approximation parameters."""

    degree: bool = True
    betweenness: bool = True
    betweenness_weighted: bool = True
    closeness: bool = True
    closeness_weighted: bool = True
    eigenvector: bool = False
    pagerank: bool = False
    articulation_points: bool = True
    betweenness_sample_size: int | None = None


@dataclass(frozen=True)
class AnalysisCommunitySettings:
    """Community detection algorithm parameters."""

    algorithm: str = "louvain"
    resolution: float = 1.0
    weight_attr: str | None = None


@dataclass(frozen=True)
class AnalysisRankingSettings:
    """Critical intersection ranking settings."""

    top_k: int = 20
    sort_by: str = "betweenness_centrality"


@dataclass(frozen=True)
class AnalysisOutputSettings:
    """Output artifact filenames for complex network analysis."""

    metrics_summary_filename: str = "network_statistics.json"
    node_analysis_filename: str = "node_analysis.csv"
    critical_intersections_filename: str = "critical_intersections.csv"
    community_summary_filename: str = "community_summary.json"
    analyzed_graph_filename: str = "road_network_analyzed.graphml"


@dataclass(frozen=True)
class AnalysisConfig:
    """Validated complex network analysis configuration."""

    use_lcc: bool = True
    distance_weight_attr: str = "length"
    compute_average_shortest_path_length: bool = True
    centrality: AnalysisCentralitySettings = field(default_factory=AnalysisCentralitySettings)
    community_detection: AnalysisCommunitySettings = field(
        default_factory=AnalysisCommunitySettings
    )
    ranking: AnalysisRankingSettings = field(default_factory=AnalysisRankingSettings)
    outputs: AnalysisOutputSettings = field(default_factory=AnalysisOutputSettings)


@dataclass(frozen=True)
class DatasetSplitSettings:
    """Reproducible transductive node split ratios."""

    train: float = 0.70
    validation: float = 0.15
    test: float = 0.15


@dataclass(frozen=True)
class DatasetOutputSettings:
    """Output filenames for PyTorch Geometric dataset engineering."""

    dataset_filename: str = "gnn_dataset.pt"
    features_filename: str = "node_features.csv"
    node_mapping_filename: str = "node_mapping.csv"
    metadata_filename: str = "feature_metadata.json"


@dataclass(frozen=True)
class DatasetConfig:
    """Validated dataset engineering configuration."""

    target_column: str = "betweenness_centrality"
    include_spatial_features: bool = True
    scaler: str = "standard"
    split: DatasetSplitSettings = field(default_factory=DatasetSplitSettings)
    outputs: DatasetOutputSettings = field(default_factory=DatasetOutputSettings)


@dataclass(frozen=True)
class RandomForestBaselineSettings:
    """Hyperparameters for the Random Forest baseline regressor."""

    n_estimators: int = 200
    max_depth: int | None = 12


@dataclass(frozen=True)
class TrainingConfig:
    """Validated model training and evaluation configuration."""

    experiment_name: str = "experiment-001"
    model: str = "gcn"
    hidden_channels: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    gat_heads: int = 4
    sage_aggr: str = "mean"
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    max_epochs: int = 200
    early_stopping_patience: int = 30
    device: str = "auto"
    run_baselines: bool = True
    top_k_values: tuple[int, ...] = (10, 20, 50)
    random_forest: RandomForestBaselineSettings = field(
        default_factory=RandomForestBaselineSettings
    )


@dataclass(frozen=True)
class ExperimentCandidateConfig:
    """Configuration for a single bounded local GNN or MLP candidate run."""

    experiment_id: str
    model: str
    hidden_channels: int
    num_layers: int
    dropout: float
    learning_rate: float
    weight_decay: float
    max_epochs: int
    early_stopping_patience: int
    gat_heads: int = 4
    sage_aggr: str = "mean"
    stage: str = "comparison"
    notes: str = ""


@dataclass(frozen=True)
class ExperimentSuiteConfig:
    """Validated bounded local experimentation and multi-seed selection configuration."""

    suite_name: str
    device: str
    primary_metric: str
    primary_mode: str
    tie_breaker_metric: str
    tie_breaker_mode: str
    top_n_for_multiseed: int
    multiseed_values: tuple[int, ...]
    baseline_models: tuple[str, ...]
    top_k_values: tuple[int, ...]
    random_forest: RandomForestBaselineSettings
    candidates: tuple[ExperimentCandidateConfig, ...]


@dataclass(frozen=True)
class SimulationEfficiencySettings:
    """Global network efficiency computation and normalization configuration."""

    enabled: bool = True
    weighted: bool = False
    weight_attr: str = "length"
    normalization: str = "original_network_size"
    exact: bool = True


@dataclass(frozen=True)
class SimulationOutputSettings:
    """Output filenames for network robustness simulation artifacts."""

    detailed_results_filename: str = "simulation_results.csv"
    summary_results_filename: str = "simulation_summary.csv"
    auc_summary_filename: str = "robustness_auc.json"
    metadata_filename: str = "simulation_metadata.json"
    plot_filename: str = "robustness_curves.png"


@dataclass(frozen=True)
class SimulationConfig:
    """Validated network resilience simulation configuration."""

    use_lcc: bool = True
    removal_fractions: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    random_repetitions: int = 20
    strategies: tuple[str, ...] = ("random", "betweenness", "gnn")
    ranking_type: str = "static"
    efficiency: SimulationEfficiencySettings = field(default_factory=SimulationEfficiencySettings)
    outputs: SimulationOutputSettings = field(default_factory=SimulationOutputSettings)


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

    database_raw = raw.get("database")
    if database_raw is None:
        db_rel = "data/urban_resilience.sqlite"
    else:
        if not isinstance(database_raw, Mapping):
            raise ConfigurationError("Section 'database' in config must be a mapping.")
        db_rel = _require_non_empty_str(database_raw, "path", "database")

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
        database_path=resolve_project_path(db_rel, root),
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


def _require_positive_int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"'{section}.{key}' must be a positive integer.")
    return value


def _require_optional_positive_int(
    mapping: Mapping[str, Any], key: str, section: str
) -> int | None:
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigurationError(f"'{section}.{key}' must be null or a positive integer.")
    return value


def _require_positive_float(mapping: Mapping[str, Any], key: str, section: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
        raise ConfigurationError(f"'{section}.{key}' must be a positive number.")
    return float(value)


def _require_optional_non_empty_str(
    mapping: Mapping[str, Any], key: str, section: str
) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"'{section}.{key}' must be null or a non-empty string.")
    return value.strip()


def load_analysis_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> AnalysisConfig:
    """Load and validate the complex network analysis configuration.

    Parameters
    ----------
    config_path:
        Optional path to ``analysis.yaml``. Defaults to ``<project_root>/configs/analysis.yaml``.
    project_root:
        Optional project root override. Auto-discovered from ``pyproject.toml`` if omitted.

    Returns
    -------
    AnalysisConfig
        Validated complex network analysis parameters.

    Raises
    ------
    ConfigurationError
        If the configuration file is missing or contains invalid parameters.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_config_path = config_path or (root / "configs" / "analysis.yaml")
    raw = load_yaml(resolved_config_path)

    analysis_raw = _require_section(raw, "analysis", resolved_config_path)
    centrality_raw = _require_section(analysis_raw, "centrality", resolved_config_path)
    community_raw = _require_section(analysis_raw, "community_detection", resolved_config_path)
    ranking_raw = _require_section(analysis_raw, "ranking", resolved_config_path)
    outputs_raw = _require_section(analysis_raw, "outputs", resolved_config_path)

    centrality = AnalysisCentralitySettings(
        degree=_require_bool(centrality_raw, "degree", "analysis.centrality"),
        betweenness=_require_bool(centrality_raw, "betweenness", "analysis.centrality"),
        betweenness_weighted=_require_bool(
            centrality_raw, "betweenness_weighted", "analysis.centrality"
        ),
        closeness=_require_bool(centrality_raw, "closeness", "analysis.centrality"),
        closeness_weighted=_require_bool(
            centrality_raw, "closeness_weighted", "analysis.centrality"
        ),
        eigenvector=_require_bool(centrality_raw, "eigenvector", "analysis.centrality"),
        pagerank=_require_bool(centrality_raw, "pagerank", "analysis.centrality"),
        articulation_points=_require_bool(
            centrality_raw, "articulation_points", "analysis.centrality"
        ),
        betweenness_sample_size=_require_optional_positive_int(
            centrality_raw, "betweenness_sample_size", "analysis.centrality"
        ),
    )

    algorithm = _require_non_empty_str(
        community_raw, "algorithm", "analysis.community_detection"
    ).lower()
    if algorithm not in VALID_COMMUNITY_ALGORITHMS:
        valid_algs = ", ".join(sorted(VALID_COMMUNITY_ALGORITHMS))
        raise ConfigurationError(
            f"'analysis.community_detection.algorithm' must be one of ({valid_algs}), "
            f"got '{algorithm}'."
        )

    community_detection = AnalysisCommunitySettings(
        algorithm=algorithm,
        resolution=_require_positive_float(
            community_raw, "resolution", "analysis.community_detection"
        ),
        weight_attr=_require_optional_non_empty_str(
            community_raw, "weight_attr", "analysis.community_detection"
        ),
    )

    sort_by = _require_non_empty_str(ranking_raw, "sort_by", "analysis.ranking")
    if sort_by not in VALID_RANK_METRICS:
        valid_metrics = ", ".join(sorted(VALID_RANK_METRICS))
        raise ConfigurationError(
            f"'analysis.ranking.sort_by' must be one of ({valid_metrics}), got '{sort_by}'."
        )

    ranking = AnalysisRankingSettings(
        top_k=_require_positive_int(ranking_raw, "top_k", "analysis.ranking"),
        sort_by=sort_by,
    )

    outputs = AnalysisOutputSettings(
        metrics_summary_filename=_require_non_empty_str(
            outputs_raw, "metrics_summary_filename", "analysis.outputs"
        ),
        node_analysis_filename=_require_non_empty_str(
            outputs_raw, "node_analysis_filename", "analysis.outputs"
        ),
        critical_intersections_filename=_require_non_empty_str(
            outputs_raw, "critical_intersections_filename", "analysis.outputs"
        ),
        community_summary_filename=_require_non_empty_str(
            outputs_raw, "community_summary_filename", "analysis.outputs"
        ),
        analyzed_graph_filename=_require_non_empty_str(
            outputs_raw, "analyzed_graph_filename", "analysis.outputs"
        ),
    )

    logger.debug("Loaded analysis configuration from '%s'.", resolved_config_path)
    return AnalysisConfig(
        use_lcc=_require_bool(analysis_raw, "use_lcc", "analysis"),
        distance_weight_attr=_require_non_empty_str(
            analysis_raw, "distance_weight_attr", "analysis"
        ),
        compute_average_shortest_path_length=_require_bool(
            analysis_raw, "compute_average_shortest_path_length", "analysis"
        ),
        centrality=centrality,
        community_detection=community_detection,
        ranking=ranking,
        outputs=outputs,
    )


def load_dataset_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> DatasetConfig:
    """Load and validate dataset engineering settings from ``training.yaml``.

    Parameters
    ----------
    config_path:
        Optional path to ``training.yaml``. Defaults to ``<project_root>/configs/training.yaml``.
    project_root:
        Optional project root override. Auto-discovered from ``pyproject.toml`` if omitted.

    Returns
    -------
    DatasetConfig
        Validated feature engineering, split, and dataset output settings.

    Raises
    ------
    ConfigurationError
        If the configuration file is missing or contains invalid parameters.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_config_path = config_path or (root / "configs" / "training.yaml")
    raw = load_yaml(resolved_config_path)

    dataset_raw = _require_section(raw, "dataset", resolved_config_path)
    split_raw = _require_section(dataset_raw, "split", resolved_config_path)
    outputs_raw = _require_section(dataset_raw, "outputs", resolved_config_path)

    target_column = _require_non_empty_str(dataset_raw, "target_column", "dataset")
    include_spatial = _require_bool(dataset_raw, "include_spatial_features", "dataset")
    scaler = _require_non_empty_str(dataset_raw, "scaler", "dataset").lower()
    if scaler not in VALID_SCALERS:
        valid_scalers = ", ".join(sorted(VALID_SCALERS))
        raise ConfigurationError(
            f"'dataset.scaler' must be one of ({valid_scalers}), got '{scaler}'."
        )

    train_ratio = _require_positive_float(split_raw, "train", "dataset.split")
    val_ratio = _require_positive_float(split_raw, "validation", "dataset.split")
    test_ratio = _require_positive_float(split_raw, "test", "dataset.split")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ConfigurationError(f"'dataset.split' ratios must sum to 1.0, got {total_ratio:.6f}.")

    outputs = DatasetOutputSettings(
        dataset_filename=_require_non_empty_str(outputs_raw, "dataset_filename", "dataset.outputs"),
        features_filename=_require_non_empty_str(
            outputs_raw, "features_filename", "dataset.outputs"
        ),
        node_mapping_filename=_require_non_empty_str(
            outputs_raw, "node_mapping_filename", "dataset.outputs"
        ),
        metadata_filename=_require_non_empty_str(
            outputs_raw, "metadata_filename", "dataset.outputs"
        ),
    )

    logger.debug("Loaded dataset configuration from '%s'.", resolved_config_path)
    return DatasetConfig(
        target_column=target_column,
        include_spatial_features=include_spatial,
        scaler=scaler,
        split=DatasetSplitSettings(
            train=train_ratio,
            validation=val_ratio,
            test=test_ratio,
        ),
        outputs=outputs,
    )


def _require_non_negative_float(mapping: Mapping[str, Any], key: str, section: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0.0:
        raise ConfigurationError(f"'{section}.{key}' must be a non-negative number.")
    return float(value)


def _require_positive_int_list(
    mapping: Mapping[str, Any], key: str, section: str
) -> tuple[int, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or not value:
        raise ConfigurationError(f"'{section}.{key}' must be a non-empty list of integers.")

    result: list[int] = []
    for idx, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ConfigurationError(f"'{section}.{key}[{idx}]' must be a positive integer.")
        result.append(item)
    return tuple(result)


def load_training_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> TrainingConfig:
    """Load and validate model training and evaluation parameters from ``training.yaml``.

    Parameters
    ----------
    config_path:
        Optional path to ``training.yaml``. Defaults to ``<project_root>/configs/training.yaml``.
    project_root:
        Optional project root override. Auto-discovered from ``pyproject.toml`` if omitted.

    Returns
    -------
    TrainingConfig
        Validated training and evaluation configuration.

    Raises
    ------
    ConfigurationError
        If the configuration file is missing or contains invalid parameters.
    """
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_config_path = config_path or (root / "configs" / "training.yaml")
    raw = load_yaml(resolved_config_path)

    training_raw = _require_section(raw, "training", resolved_config_path)
    rf_raw = _require_section(training_raw, "random_forest", resolved_config_path)

    model = _require_non_empty_str(training_raw, "model", "training").lower()
    if model not in VALID_PYTORCH_MODELS:
        valid_models = ", ".join(sorted(VALID_PYTORCH_MODELS))
        raise ConfigurationError(
            f"'training.model' must be one of ({valid_models}), got '{model}'."
        )

    num_layers = _require_positive_int(training_raw, "num_layers", "training")
    if num_layers < 2:
        raise ConfigurationError("'training.num_layers' must be at least 2.")

    dropout = _require_non_negative_float(training_raw, "dropout", "training")
    if dropout >= 1.0:
        raise ConfigurationError(f"'training.dropout' must be in [0.0, 1.0), got {dropout}.")

    device = _require_non_empty_str(training_raw, "device", "training").lower()
    if device not in VALID_DEVICES:
        valid_devices = ", ".join(sorted(VALID_DEVICES))
        raise ConfigurationError(
            f"'training.device' must be one of ({valid_devices}), got '{device}'."
        )

    rf_settings = RandomForestBaselineSettings(
        n_estimators=_require_positive_int(rf_raw, "n_estimators", "training.random_forest"),
        max_depth=_require_optional_positive_int(rf_raw, "max_depth", "training.random_forest"),
    )

    gat_heads = (
        _require_positive_int(training_raw, "gat_heads", "training")
        if "gat_heads" in training_raw
        else 4
    )
    sage_aggr = (
        _require_non_empty_str(training_raw, "sage_aggr", "training").lower()
        if "sage_aggr" in training_raw
        else "mean"
    )
    if sage_aggr not in VALID_SAGE_AGGRS:
        valid_aggrs = ", ".join(sorted(VALID_SAGE_AGGRS))
        raise ConfigurationError(
            f"'training.sage_aggr' must be one of ({valid_aggrs}), got '{sage_aggr}'."
        )

    logger.debug("Loaded training configuration from '%s'.", resolved_config_path)
    return TrainingConfig(
        experiment_name=_require_non_empty_str(training_raw, "experiment_name", "training"),
        model=model,
        hidden_channels=_require_positive_int(training_raw, "hidden_channels", "training"),
        num_layers=num_layers,
        dropout=dropout,
        gat_heads=gat_heads,
        sage_aggr=sage_aggr,
        learning_rate=_require_positive_float(training_raw, "learning_rate", "training"),
        weight_decay=_require_non_negative_float(training_raw, "weight_decay", "training"),
        max_epochs=_require_positive_int(training_raw, "max_epochs", "training"),
        early_stopping_patience=_require_positive_int(
            training_raw, "early_stopping_patience", "training"
        ),
        device=device,
        run_baselines=_require_bool(training_raw, "run_baselines", "training"),
        top_k_values=_require_positive_int_list(training_raw, "top_k_values", "training"),
        random_forest=rf_settings,
    )


def load_experiment_suite_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> ExperimentSuiteConfig:
    """Load and validate bounded local experiment suite configuration."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_path = config_path or (root / "configs" / "experiments" / "local_search.yaml")
    raw = load_yaml(resolved_path)

    suite_raw = _require_section(raw, "experiment_suite", resolved_path)
    selection_raw = _require_section(suite_raw, "selection", resolved_path)
    multiseed_raw = _require_section(suite_raw, "multiseed", resolved_path)
    rf_raw = _require_section(suite_raw, "random_forest", resolved_path)

    device = _require_non_empty_str(suite_raw, "device", "experiment_suite").lower()
    if device not in VALID_DEVICES:
        raise ConfigurationError(f"'experiment_suite.device' invalid: '{device}'.")

    primary_metric = _require_non_empty_str(
        selection_raw, "primary_metric", "experiment_suite.selection"
    )
    primary_mode = _require_non_empty_str(
        selection_raw, "primary_mode", "experiment_suite.selection"
    ).lower()
    tie_metric = _require_non_empty_str(
        selection_raw, "tie_breaker_metric", "experiment_suite.selection"
    )
    tie_mode = _require_non_empty_str(
        selection_raw, "tie_breaker_mode", "experiment_suite.selection"
    ).lower()

    if primary_metric not in VALID_SELECTION_METRICS or tie_metric not in VALID_SELECTION_METRICS:
        raise ConfigurationError(f"Selection metrics must be in {sorted(VALID_SELECTION_METRICS)}.")
    if primary_mode not in VALID_SELECTION_MODES or tie_mode not in VALID_SELECTION_MODES:
        raise ConfigurationError("Selection modes must be 'max' or 'min'.")

    candidates_raw = suite_raw.get("candidates")
    if not isinstance(candidates_raw, list) or not candidates_raw:
        raise ConfigurationError("'experiment_suite.candidates' must be a non-empty list.")

    seen_ids: set[str] = set()
    candidates: list[ExperimentCandidateConfig] = []
    for idx, item in enumerate(candidates_raw):
        if not isinstance(item, Mapping):
            raise ConfigurationError(f"'experiment_suite.candidates[{idx}]' must be a mapping.")
        section = f"experiment_suite.candidates[{idx}]"
        exp_id = _require_non_empty_str(item, "experiment_id", section)
        if exp_id in seen_ids:
            raise ConfigurationError(f"Duplicate candidate experiment_id: '{exp_id}'.")
        seen_ids.add(exp_id)

        model = _require_non_empty_str(item, "model", section).lower()
        if model not in VALID_PYTORCH_MODELS:
            raise ConfigurationError(
                f"'{section}.model' must be one of {sorted(VALID_PYTORCH_MODELS)}, got '{model}'."
            )
        num_layers = _require_positive_int(item, "num_layers", section)
        if num_layers < 2:
            raise ConfigurationError(f"'{section}.num_layers' must be at least 2.")
        dropout = _require_non_negative_float(item, "dropout", section)
        if dropout >= 1.0:
            raise ConfigurationError(f"'{section}.dropout' must be in [0.0, 1.0).")
        gat_heads = _require_positive_int(item, "gat_heads", section) if "gat_heads" in item else 4
        sage_aggr = (
            _require_non_empty_str(item, "sage_aggr", section).lower()
            if "sage_aggr" in item
            else "mean"
        )
        if sage_aggr not in VALID_SAGE_AGGRS:
            raise ConfigurationError(f"'{section}.sage_aggr' invalid: '{sage_aggr}'.")

        candidates.append(
            ExperimentCandidateConfig(
                experiment_id=exp_id,
                model=model,
                hidden_channels=_require_positive_int(item, "hidden_channels", section),
                num_layers=num_layers,
                dropout=dropout,
                learning_rate=_require_positive_float(item, "learning_rate", section),
                weight_decay=_require_non_negative_float(item, "weight_decay", section),
                max_epochs=_require_positive_int(item, "max_epochs", section),
                early_stopping_patience=_require_positive_int(
                    item, "early_stopping_patience", section
                ),
                gat_heads=gat_heads,
                sage_aggr=sage_aggr,
                stage=str(item.get("stage", "comparison")),
                notes=str(item.get("notes", "")),
            )
        )

    seeds = _require_positive_int_list(multiseed_raw, "seeds", "experiment_suite.multiseed")
    top_n_multiseed = _require_positive_int(
        multiseed_raw, "top_n_candidates", "experiment_suite.multiseed"
    )
    baselines = _require_non_empty_str_list(suite_raw, "baseline_models", "experiment_suite")

    return ExperimentSuiteConfig(
        suite_name=_require_non_empty_str(suite_raw, "name", "experiment_suite"),
        device=device,
        primary_metric=primary_metric,
        primary_mode=primary_mode,
        tie_breaker_metric=tie_metric,
        tie_breaker_mode=tie_mode,
        top_n_for_multiseed=top_n_multiseed,
        multiseed_values=seeds,
        baseline_models=baselines,
        top_k_values=_require_positive_int_list(suite_raw, "top_k_values", "experiment_suite"),
        random_forest=RandomForestBaselineSettings(
            n_estimators=_require_positive_int(
                rf_raw, "n_estimators", "experiment_suite.random_forest"
            ),
            max_depth=_require_optional_positive_int(
                rf_raw, "max_depth", "experiment_suite.random_forest"
            ),
        ),
        candidates=tuple(candidates),
    )


def load_simulation_config(
    config_path: Path | None = None,
    project_root: Path | None = None,
) -> SimulationConfig:
    """Load and validate network robustness simulation configuration."""
    root = project_root.resolve() if project_root is not None else find_project_root()
    resolved_path = config_path or (root / "configs" / "simulation.yaml")
    raw = load_yaml(resolved_path)

    sim_raw = _require_section(raw, "simulation", resolved_path)
    eff_raw = _require_section(sim_raw, "efficiency", resolved_path)
    out_raw = _require_section(sim_raw, "outputs", resolved_path)

    fractions_raw = sim_raw.get("removal_fractions")
    if not isinstance(fractions_raw, list) or not fractions_raw:
        raise ConfigurationError("'simulation.removal_fractions' must be a non-empty list.")

    fractions: list[float] = []
    for idx, val in enumerate(fractions_raw):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ConfigurationError(f"'simulation.removal_fractions[{idx}]' must be numeric.")
        fval = float(val)
        if not (0.0 <= fval <= 1.0):
            raise ConfigurationError(
                f"'simulation.removal_fractions[{idx}]' must be in [0.0, 1.0], got {fval}."
            )
        if fractions and fval <= fractions[-1]:
            raise ConfigurationError("'simulation.removal_fractions' must be strictly increasing.")
        fractions.append(fval)

    strategies_raw = _require_non_empty_str_list(sim_raw, "strategies", "simulation")
    strategies = tuple(s.lower() for s in strategies_raw)
    for strategy in strategies:
        if strategy not in VALID_SIMULATION_STRATEGIES:
            raise ConfigurationError(
                f"Unsupported simulation strategy '{strategy}'. Expected one of "
                f"{sorted(VALID_SIMULATION_STRATEGIES)}."
            )

    ranking_type = _require_non_empty_str(sim_raw, "ranking_type", "simulation").lower()
    if ranking_type != "static":
        raise ConfigurationError(
            f"Initial simulation supports ranking_type='static', got '{ranking_type}'."
        )

    normalization = _require_non_empty_str(
        eff_raw, "normalization", "simulation.efficiency"
    ).lower()
    if normalization not in VALID_EFFICIENCY_NORMALIZATIONS:
        raise ConfigurationError(
            f"'simulation.efficiency.normalization' must be one of "
            f"{sorted(VALID_EFFICIENCY_NORMALIZATIONS)}, got '{normalization}'."
        )

    return SimulationConfig(
        use_lcc=_require_bool(sim_raw, "use_lcc", "simulation"),
        removal_fractions=tuple(fractions),
        random_repetitions=_require_positive_int(sim_raw, "random_repetitions", "simulation"),
        strategies=strategies,
        ranking_type=ranking_type,
        efficiency=SimulationEfficiencySettings(
            enabled=_require_bool(eff_raw, "enabled", "simulation.efficiency"),
            weighted=_require_bool(eff_raw, "weighted", "simulation.efficiency"),
            weight_attr=_require_non_empty_str(eff_raw, "weight_attr", "simulation.efficiency"),
            normalization=normalization,
            exact=_require_bool(eff_raw, "exact", "simulation.efficiency"),
        ),
        outputs=SimulationOutputSettings(
            detailed_results_filename=_require_non_empty_str(
                out_raw, "detailed_results_filename", "simulation.outputs"
            ),
            summary_results_filename=_require_non_empty_str(
                out_raw, "summary_results_filename", "simulation.outputs"
            ),
            auc_summary_filename=_require_non_empty_str(
                out_raw, "auc_summary_filename", "simulation.outputs"
            ),
            metadata_filename=_require_non_empty_str(
                out_raw, "metadata_filename", "simulation.outputs"
            ),
            plot_filename=_require_non_empty_str(out_raw, "plot_filename", "simulation.outputs"),
        ),
    )
