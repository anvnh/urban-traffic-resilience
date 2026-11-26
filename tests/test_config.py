"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from urban_resilience.config import (
    ConfigurationError,
    load_app_config,
    load_data_config,
    load_yaml,
)


def test_load_default_app_config() -> None:
    """Verify the repository default.yaml loads and resolves paths against the project root."""
    config = load_app_config()

    assert config.project.name == "urban-traffic-resilience"
    assert config.project.application_name == "UrbanResilience"
    assert config.project.random_seed == 42
    assert config.logging.level == "INFO"
    assert config.paths.raw_dir == config.project_root / "data" / "raw"
    assert config.paths.checkpoints_dir == config.project_root / "checkpoints"
    assert config.paths.database_path == config.project_root / "data" / "urban_resilience.sqlite"


def test_load_app_config_invalid_database_raises(tmp_path: Path) -> None:
    """Invalid database section or empty database path must raise ConfigurationError."""
    bad_section = tmp_path / "bad_db_section.yaml"
    bad_section.write_text(
        "\n".join(
            [
                "project:",
                "  name: test",
                "  application_name: TestApp",
                "  random_seed: 42",
                "paths:",
                "  data_dir: data",
                "  raw_dir: data/raw",
                "  interim_dir: data/interim",
                "  processed_dir: data/processed",
                "  results_dir: results",
                "  checkpoints_dir: checkpoints",
                "logging:",
                "  level: INFO",
                "database: not_a_mapping",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="database"):
        load_app_config(bad_section)

    empty_path = tmp_path / "empty_db_path.yaml"
    empty_path.write_text(
        "\n".join(
            [
                "project:",
                "  name: test",
                "  application_name: TestApp",
                "  random_seed: 42",
                "paths:",
                "  data_dir: data",
                "  raw_dir: data/raw",
                "  interim_dir: data/interim",
                "  processed_dir: data/processed",
                "  results_dir: results",
                "  checkpoints_dir: checkpoints",
                "logging:",
                "  level: INFO",
                "database:",
                "  path: ''",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="database.path"):
        load_app_config(empty_path)


def test_load_default_data_config() -> None:
    """Verify the repository data.yaml loads the configured Da Nang study areas."""
    config = load_data_config()

    assert config.study_area.name == "da_nang_central"
    assert config.study_area.places == (
        "Hai Chau, Da Nang, Vietnam",
        "Hoa Cuong, Da Nang, Vietnam",
        "An Hai, Da Nang, Vietnam",
    )
    assert config.collection.network_type == "drive"
    assert config.collection.graph_format == "graphml"
    assert config.collection.raw_filename == "road_network.graphml"
    assert config.preprocessing.parallel_edge_rule == "min_length"
    assert config.preprocessing.extract_lcc is True
    assert config.preprocessing.projected_crs == "auto"


def test_load_yaml_missing_file_raises(tmp_path: Path) -> None:
    """Missing configuration files must raise ConfigurationError."""
    with pytest.raises(ConfigurationError, match="not found"):
        load_yaml(tmp_path / "missing.yaml")


def test_load_yaml_non_mapping_root_raises(tmp_path: Path) -> None:
    """YAML files without a mapping at the root must be rejected."""
    bad_file = tmp_path / "list.yaml"
    bad_file.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="YAML mapping"):
        load_yaml(bad_file)


def test_load_app_config_invalid_seed_raises(tmp_path: Path) -> None:
    """Negative or boolean seeds must raise ConfigurationError."""
    bad_config = tmp_path / "default.yaml"
    bad_config.write_text(
        """
project:
  name: urban-traffic-resilience
  application_name: UrbanResilience
  random_seed: -1
paths:
  data_dir: data
  raw_dir: data/raw
  interim_dir: data/interim
  processed_dir: data/processed
  results_dir: results
  checkpoints_dir: checkpoints
logging:
  level: INFO
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="random_seed"):
        load_app_config(config_path=bad_config, project_root=tmp_path)


def test_load_app_config_invalid_log_level_raises(tmp_path: Path) -> None:
    """Unrecognized logging levels must raise ConfigurationError."""
    bad_config = tmp_path / "default.yaml"
    bad_config.write_text(
        """
project:
  name: urban-traffic-resilience
  application_name: UrbanResilience
  random_seed: 42
paths:
  data_dir: data
  raw_dir: data/raw
  interim_dir: data/interim
  processed_dir: data/processed
  results_dir: results
  checkpoints_dir: checkpoints
logging:
  level: VERBOSE
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="logging.level"):
        load_app_config(config_path=bad_config, project_root=tmp_path)


def test_load_data_config_empty_places_raises(tmp_path: Path) -> None:
    """An empty study_area.places list must raise ConfigurationError."""
    bad_config = tmp_path / "data.yaml"
    bad_config.write_text(
        """
study_area:
  name: test_area
  description: Test study area
  places: []
collection:
  network_type: drive
  graph_format: graphml
  raw_filename: road_network.graphml
  metadata_filename: road_network_metadata.json
  simplify: true
  retain_all: true
  use_cache: true
preprocessing:
  parallel_edge_rule: min_length
  remove_self_loops: true
  extract_lcc: true
  projected_crs: auto
  directed_graph_filename: road_network_directed.graphml
  undirected_graph_filename: road_network_undirected.graphml
  lcc_graph_filename: road_network_lcc.graphml
  nodes_filename: nodes.csv
  edges_filename: edges.csv
  geopackage_filename: road_network.gpkg
  summary_filename: preprocessing_summary.json
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="places"):
        load_data_config(config_path=bad_config, project_root=tmp_path)


def test_load_data_config_invalid_network_type_raises(tmp_path: Path) -> None:
    """Unsupported OSMnx network_type values must raise ConfigurationError."""
    bad_config = tmp_path / "data.yaml"
    bad_config.write_text(
        """
study_area:
  name: test_area
  description: Test study area
  places:
    - "Hai Chau, Da Nang, Vietnam"
collection:
  network_type: submarine
  graph_format: graphml
  raw_filename: road_network.graphml
  metadata_filename: road_network_metadata.json
  simplify: true
  retain_all: true
  use_cache: true
preprocessing:
  parallel_edge_rule: min_length
  remove_self_loops: true
  extract_lcc: true
  projected_crs: auto
  directed_graph_filename: road_network_directed.graphml
  undirected_graph_filename: road_network_undirected.graphml
  lcc_graph_filename: road_network_lcc.graphml
  nodes_filename: nodes.csv
  edges_filename: edges.csv
  geopackage_filename: road_network.gpkg
  summary_filename: preprocessing_summary.json
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="network_type"):
        load_data_config(config_path=bad_config, project_root=tmp_path)


def test_load_data_config_invalid_parallel_edge_rule_raises(tmp_path: Path) -> None:
    """Unsupported parallel_edge_rule values must raise ConfigurationError."""
    bad_config = tmp_path / "data.yaml"
    bad_config.write_text(
        """
study_area:
  name: test_area
  description: Test study area
  places:
    - "Hai Chau, Da Nang, Vietnam"
collection:
  network_type: drive
  graph_format: graphml
  raw_filename: road_network.graphml
  metadata_filename: road_network_metadata.json
  simplify: true
  retain_all: true
  use_cache: true
preprocessing:
  parallel_edge_rule: average_magic
  remove_self_loops: true
  extract_lcc: true
  projected_crs: auto
  directed_graph_filename: road_network_directed.graphml
  undirected_graph_filename: road_network_undirected.graphml
  lcc_graph_filename: road_network_lcc.graphml
  nodes_filename: nodes.csv
  edges_filename: edges.csv
  geopackage_filename: road_network.gpkg
  summary_filename: preprocessing_summary.json
""".strip(),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match="parallel_edge_rule"):
        load_data_config(config_path=bad_config, project_root=tmp_path)
