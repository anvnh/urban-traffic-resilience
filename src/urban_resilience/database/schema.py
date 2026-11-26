"""SQLite database schema definitions and connection helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from urban_resilience.utils.paths import ensure_directory

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    places_json TEXT NOT NULL,
    network_type TEXT NOT NULL,
    retrieved_at_utc TEXT,
    geographic_crs TEXT NOT NULL,
    projected_crs TEXT NOT NULL,
    raw_graph_path TEXT NOT NULL,
    processed_graph_path TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_statistics (
    dataset_id TEXT PRIMARY KEY,
    representation TEXT NOT NULL,
    node_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    average_degree REAL NOT NULL,
    density REAL NOT NULL,
    connected_component_count INTEGER NOT NULL,
    largest_component_size INTEGER NOT NULL,
    average_clustering REAL NOT NULL,
    transitivity REAL NOT NULL,
    articulation_point_count INTEGER NOT NULL,
    total_edge_length_m REAL,
    mean_edge_length_m REAL,
    aspl_hops REAL,
    aspl_weighted_m REAL,
    community_count INTEGER NOT NULL,
    modularity REAL NOT NULL,
    summary_json TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS node_analysis (
    dataset_id TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    lon REAL NOT NULL,
    lat REAL NOT NULL,
    x_proj REAL,
    y_proj REAL,
    degree INTEGER NOT NULL,
    in_degree INTEGER,
    out_degree INTEGER,
    street_count INTEGER,
    highway TEXT,
    local_clustering REAL,
    degree_centrality REAL,
    betweenness_centrality REAL,
    betweenness_centrality_weighted REAL,
    closeness_centrality REAL,
    closeness_centrality_weighted REAL,
    is_articulation_point INTEGER,
    community_id INTEGER NOT NULL,
    importance_rank INTEGER NOT NULL,
    PRIMARY KEY (dataset_id, node_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_experiments (
    experiment_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    config_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    is_gnn INTEGER NOT NULL,
    stage TEXT NOT NULL,
    random_seed INTEGER NOT NULL,
    parameter_count INTEGER,
    best_epoch INTEGER,
    epochs_trained INTEGER,
    training_duration_seconds REAL,
    val_mae REAL,
    val_rmse REAL,
    val_r2 REAL,
    val_spearman_rho REAL,
    val_pearson_r REAL,
    val_precision_at_20 REAL,
    test_mae REAL,
    test_rmse REAL,
    test_r2 REAL,
    test_spearman_rho REAL,
    test_pearson_r REAL,
    test_precision_at_20 REAL,
    is_selected_gnn INTEGER NOT NULL DEFAULT 0,
    checkpoint_dir TEXT,
    metadata_json TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS node_predictions (
    experiment_id TEXT NOT NULL,
    node_id INTEGER NOT NULL,
    dataset_id TEXT NOT NULL,
    tensor_index INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    split TEXT NOT NULL,
    predicted_importance REAL NOT NULL,
    reference_importance REAL NOT NULL,
    predicted_rank INTEGER NOT NULL,
    reference_rank INTEGER NOT NULL,
    PRIMARY KEY (experiment_id, node_id),
    FOREIGN KEY (experiment_id) REFERENCES model_experiments(experiment_id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS simulation_runs (
    simulation_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    gnn_experiment_id TEXT,
    gnn_model_name TEXT,
    initial_node_count INTEGER NOT NULL,
    initial_edge_count INTEGER NOT NULL,
    random_repetitions INTEGER NOT NULL,
    base_seed INTEGER NOT NULL,
    targeted_ranking_type TEXT NOT NULL,
    efficiency_weighted INTEGER NOT NULL,
    efficiency_normalization TEXT NOT NULL,
    executed_at_utc TEXT NOT NULL,
    auc_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS simulation_summary (
    simulation_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    ranking_type TEXT NOT NULL,
    removed_fraction REAL NOT NULL,
    run_count INTEGER NOT NULL,
    removed_count_mean REAL NOT NULL,
    remaining_nodes_mean REAL NOT NULL,
    remaining_edges_mean REAL NOT NULL,
    largest_component_size_mean REAL NOT NULL,
    relative_largest_component_size_mean REAL NOT NULL,
    relative_largest_component_size_std REAL NOT NULL,
    connected_components_mean REAL NOT NULL,
    global_efficiency_mean REAL,
    global_efficiency_std REAL,
    global_efficiency_surviving_norm_mean REAL,
    PRIMARY KEY (simulation_id, strategy, removed_fraction),
    FOREIGN KEY (simulation_id) REFERENCES simulation_runs(simulation_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_node_analysis_community
    ON node_analysis(dataset_id, community_id);
CREATE INDEX IF NOT EXISTS idx_node_analysis_rank
    ON node_analysis(dataset_id, importance_rank);
CREATE INDEX IF NOT EXISTS idx_experiments_dataset_model
    ON model_experiments(dataset_id, model_name);
CREATE INDEX IF NOT EXISTS idx_predictions_rank
    ON node_predictions(experiment_id, predicted_rank);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign-key enforcement and dictionary-like rows."""
    ensure_directory(db_path.parent)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def initialize_database(db_path: Path) -> None:
    """Create all project tables and indexes idempotently."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
