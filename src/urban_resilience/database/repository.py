"""Parameterized SQLite repository and idempotent pipeline artifact synchronization."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from urban_resilience.config import (
    AnalysisConfig,
    AppConfig,
    DataConfig,
    DatasetConfig,
    SimulationConfig,
)
from urban_resilience.database.schema import get_connection, initialize_database

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when SQLite validation, persistence, or querying fails."""


@dataclass(frozen=True)
class DatabaseSyncResult:
    """Counts and target path produced by synchronizing artifacts into SQLite."""

    database_path: Path
    dataset_id: str
    node_analysis_rows: int
    experiment_rows: int
    prediction_rows: int
    simulation_summary_rows: int


def _require_non_empty_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatabaseError(f"{label} must be a non-empty string.")
    return value.strip()


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    numeric = float(val)
    return numeric if math.isfinite(numeric) else None


def _clean_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    return int(val)


def _clean_str(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    return text if text else None


class DatabaseRepository:
    """Parameterized SQLite persistence and query interface decoupled from UI components."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        initialize_database(self.db_path)

    def upsert_dataset(
        self,
        *,
        dataset_id: str,
        description: str,
        places: list[str] | tuple[str, ...],
        network_type: str,
        retrieved_at_utc: str | None,
        geographic_crs: str,
        projected_crs: str,
        raw_graph_path: str,
        processed_graph_path: str,
        metadata: dict[str, Any],
    ) -> None:
        """Insert or update a study area dataset metadata record."""
        clean_id = _require_non_empty_identifier(dataset_id, "dataset_id")
        now_utc = datetime.now(UTC).isoformat()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, description, places_json, network_type, retrieved_at_utc,
                    geographic_crs, projected_crs, raw_graph_path, processed_graph_path,
                    metadata_json, updated_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    description = excluded.description,
                    places_json = excluded.places_json,
                    network_type = excluded.network_type,
                    retrieved_at_utc = excluded.retrieved_at_utc,
                    geographic_crs = excluded.geographic_crs,
                    projected_crs = excluded.projected_crs,
                    raw_graph_path = excluded.raw_graph_path,
                    processed_graph_path = excluded.processed_graph_path,
                    metadata_json = excluded.metadata_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    clean_id,
                    description,
                    json.dumps(list(places), ensure_ascii=False),
                    network_type,
                    retrieved_at_utc,
                    geographic_crs,
                    projected_crs,
                    raw_graph_path,
                    processed_graph_path,
                    json.dumps(metadata, ensure_ascii=False),
                    now_utc,
                ),
            )

    def upsert_graph_statistics(
        self,
        *,
        dataset_id: str,
        graph_stats: dict[str, Any],
        community_summary: dict[str, Any],
    ) -> None:
        """Insert or update graph-level network statistics and Louvain summary."""
        clean_id = _require_non_empty_identifier(dataset_id, "dataset_id")
        summary_payload = {
            "graph_statistics": graph_stats,
            "community_summary": community_summary,
        }
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO graph_statistics (
                    dataset_id, representation, node_count, edge_count, average_degree, density,
                    connected_component_count, largest_component_size, average_clustering,
                    transitivity, articulation_point_count, total_edge_length_m,
                    mean_edge_length_m, aspl_hops, aspl_weighted_m, community_count,
                    modularity, summary_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    representation = excluded.representation,
                    node_count = excluded.node_count,
                    edge_count = excluded.edge_count,
                    average_degree = excluded.average_degree,
                    density = excluded.density,
                    connected_component_count = excluded.connected_component_count,
                    largest_component_size = excluded.largest_component_size,
                    average_clustering = excluded.average_clustering,
                    transitivity = excluded.transitivity,
                    articulation_point_count = excluded.articulation_point_count,
                    total_edge_length_m = excluded.total_edge_length_m,
                    mean_edge_length_m = excluded.mean_edge_length_m,
                    aspl_hops = excluded.aspl_hops,
                    aspl_weighted_m = excluded.aspl_weighted_m,
                    community_count = excluded.community_count,
                    modularity = excluded.modularity,
                    summary_json = excluded.summary_json
                """,
                (
                    clean_id,
                    str(graph_stats["representation"]),
                    int(graph_stats["node_count"]),
                    int(graph_stats["edge_count"]),
                    float(graph_stats["average_degree"]),
                    float(graph_stats["density"]),
                    int(graph_stats["connected_component_count"]),
                    int(graph_stats["largest_component_size"]),
                    float(graph_stats["average_clustering"]),
                    float(graph_stats["transitivity"]),
                    int(graph_stats["articulation_point_count"]),
                    _clean_float(graph_stats.get("total_edge_length_m")),
                    _clean_float(graph_stats.get("mean_edge_length_m")),
                    _clean_float(graph_stats.get("lcc_average_shortest_path_length_hops")),
                    _clean_float(graph_stats.get("lcc_average_shortest_path_length_weighted_m")),
                    int(community_summary["community_count"]),
                    float(community_summary["modularity"]),
                    json.dumps(summary_payload, ensure_ascii=False),
                ),
            )

    def replace_node_analysis(self, dataset_id: str, node_df: pd.DataFrame) -> int:
        """Transactionally replace node analysis and community assignments for ``dataset_id``."""
        clean_id = _require_non_empty_identifier(dataset_id, "dataset_id")
        rows = [
            (
                clean_id,
                int(row.node_id),
                float(row.lon),
                float(row.lat),
                _clean_float(getattr(row, "x_proj", None)),
                _clean_float(getattr(row, "y_proj", None)),
                int(row.degree),
                _clean_int(getattr(row, "in_degree", None)),
                _clean_int(getattr(row, "out_degree", None)),
                _clean_int(getattr(row, "street_count", None)),
                _clean_str(getattr(row, "highway", None)),
                _clean_float(getattr(row, "local_clustering", None)),
                _clean_float(getattr(row, "degree_centrality", None)),
                _clean_float(getattr(row, "betweenness_centrality", None)),
                _clean_float(getattr(row, "betweenness_centrality_weighted", None)),
                _clean_float(getattr(row, "closeness_centrality", None)),
                _clean_float(getattr(row, "closeness_centrality_weighted", None)),
                int(bool(getattr(row, "is_articulation_point", False))),
                int(row.community_id),
                int(row.importance_rank),
            )
            for row in node_df.itertuples(index=False)
        ]

        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM node_analysis WHERE dataset_id = ?", (clean_id,))
            conn.executemany(
                """
                INSERT INTO node_analysis (
                    dataset_id, node_id, lon, lat, x_proj, y_proj, degree, in_degree, out_degree,
                    street_count, highway, local_clustering, degree_centrality,
                    betweenness_centrality, betweenness_centrality_weighted,
                    closeness_centrality, closeness_centrality_weighted,
                    is_articulation_point, community_id, importance_rank
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def upsert_model_experiments(self, records: list[dict[str, Any]]) -> int:
        """Insert or update model experiment metadata and validation/test metrics."""
        if not records:
            return 0

        params: list[tuple[Any, ...]] = []
        for rec in records:
            exp_id = _require_non_empty_identifier(str(rec["experiment_id"]), "experiment_id")
            dataset_id = _require_non_empty_identifier(str(rec["dataset_id"]), "dataset_id")
            params.append(
                (
                    exp_id,
                    dataset_id,
                    str(rec["config_id"]),
                    str(rec["model_name"]),
                    int(bool(rec["is_gnn"])),
                    str(rec["stage"]),
                    int(rec["random_seed"]),
                    _clean_int(rec.get("parameter_count")),
                    _clean_int(rec.get("best_epoch")),
                    _clean_int(rec.get("epochs_trained")),
                    _clean_float(rec.get("training_duration_seconds")),
                    _clean_float(rec.get("val_mae")),
                    _clean_float(rec.get("val_rmse")),
                    _clean_float(rec.get("val_r2")),
                    _clean_float(rec.get("val_spearman_rho")),
                    _clean_float(rec.get("val_pearson_r")),
                    _clean_float(rec.get("val_precision_at_20")),
                    _clean_float(rec.get("test_mae")),
                    _clean_float(rec.get("test_rmse")),
                    _clean_float(rec.get("test_r2")),
                    _clean_float(rec.get("test_spearman_rho")),
                    _clean_float(rec.get("test_pearson_r")),
                    _clean_float(rec.get("test_precision_at_20")),
                    int(bool(rec.get("is_selected_gnn", False))),
                    _clean_str(rec.get("checkpoint_dir")),
                    json.dumps(rec.get("metadata", {}), ensure_ascii=False),
                )
            )

        with get_connection(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO model_experiments (
                    experiment_id, dataset_id, config_id, model_name, is_gnn, stage,
                    random_seed, parameter_count, best_epoch, epochs_trained,
                    training_duration_seconds, val_mae, val_rmse, val_r2, val_spearman_rho,
                    val_pearson_r, val_precision_at_20, test_mae, test_rmse, test_r2,
                    test_spearman_rho, test_pearson_r, test_precision_at_20,
                    is_selected_gnn, checkpoint_dir, metadata_json
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(experiment_id) DO UPDATE SET
                    dataset_id = excluded.dataset_id,
                    config_id = excluded.config_id,
                    model_name = excluded.model_name,
                    is_gnn = excluded.is_gnn,
                    stage = excluded.stage,
                    random_seed = excluded.random_seed,
                    parameter_count = excluded.parameter_count,
                    best_epoch = excluded.best_epoch,
                    epochs_trained = excluded.epochs_trained,
                    training_duration_seconds = excluded.training_duration_seconds,
                    val_mae = excluded.val_mae,
                    val_rmse = excluded.val_rmse,
                    val_r2 = excluded.val_r2,
                    val_spearman_rho = excluded.val_spearman_rho,
                    val_pearson_r = excluded.val_pearson_r,
                    val_precision_at_20 = excluded.val_precision_at_20,
                    test_mae = excluded.test_mae,
                    test_rmse = excluded.test_rmse,
                    test_r2 = excluded.test_r2,
                    test_spearman_rho = excluded.test_spearman_rho,
                    test_pearson_r = excluded.test_pearson_r,
                    test_precision_at_20 = excluded.test_precision_at_20,
                    is_selected_gnn = excluded.is_selected_gnn,
                    checkpoint_dir = excluded.checkpoint_dir,
                    metadata_json = excluded.metadata_json
                """,
                params,
            )
        return len(params)

    def replace_node_predictions(
        self,
        *,
        experiment_id: str,
        dataset_id: str,
        predictions_df: pd.DataFrame,
    ) -> int:
        """Transactionally replace node predictions for ``experiment_id``."""
        clean_exp = _require_non_empty_identifier(experiment_id, "experiment_id")
        clean_ds = _require_non_empty_identifier(dataset_id, "dataset_id")
        rows = [
            (
                clean_exp,
                int(row.node_id),
                clean_ds,
                int(row.tensor_index),
                str(row.model_name),
                str(row.split),
                float(row.predicted_importance),
                float(row.reference_importance),
                int(row.predicted_rank),
                int(row.reference_rank),
            )
            for row in predictions_df.itertuples(index=False)
        ]

        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM node_predictions WHERE experiment_id = ?", (clean_exp,))
            conn.executemany(
                """
                INSERT INTO node_predictions (
                    experiment_id, node_id, dataset_id, tensor_index, model_name, split,
                    predicted_importance, reference_importance, predicted_rank, reference_rank
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def upsert_simulation(
        self,
        *,
        simulation_id: str,
        dataset_id: str,
        metadata: dict[str, Any],
        auc_summary: dict[str, Any],
        summary_df: pd.DataFrame,
    ) -> int:
        """Transactionally store simulation run metadata and aggregated summary rows."""
        clean_sim = _require_non_empty_identifier(simulation_id, "simulation_id")
        clean_ds = _require_non_empty_identifier(dataset_id, "dataset_id")
        eff_def = metadata.get("efficiency_definition", {})

        summary_rows = [
            (
                clean_sim,
                str(row.strategy),
                str(row.ranking_type),
                float(row.removed_fraction),
                int(row.run_count),
                float(row.removed_count_mean),
                float(row.remaining_nodes_mean),
                float(row.remaining_edges_mean),
                float(row.largest_component_size_mean),
                float(row.relative_largest_component_size_mean),
                float(row.relative_largest_component_size_std),
                float(row.connected_components_mean),
                _clean_float(getattr(row, "global_efficiency_mean", None)),
                _clean_float(getattr(row, "global_efficiency_std", None)),
                _clean_float(getattr(row, "global_efficiency_surviving_norm_mean", None)),
            )
            for row in summary_df.itertuples(index=False)
        ]

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO simulation_runs (
                    simulation_id, dataset_id, gnn_experiment_id, gnn_model_name,
                    initial_node_count, initial_edge_count, random_repetitions, base_seed,
                    targeted_ranking_type, efficiency_weighted, efficiency_normalization,
                    executed_at_utc, auc_json, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(simulation_id) DO UPDATE SET
                    dataset_id = excluded.dataset_id,
                    gnn_experiment_id = excluded.gnn_experiment_id,
                    gnn_model_name = excluded.gnn_model_name,
                    initial_node_count = excluded.initial_node_count,
                    initial_edge_count = excluded.initial_edge_count,
                    random_repetitions = excluded.random_repetitions,
                    base_seed = excluded.base_seed,
                    targeted_ranking_type = excluded.targeted_ranking_type,
                    efficiency_weighted = excluded.efficiency_weighted,
                    efficiency_normalization = excluded.efficiency_normalization,
                    executed_at_utc = excluded.executed_at_utc,
                    auc_json = excluded.auc_json,
                    metadata_json = excluded.metadata_json
                """,
                (
                    clean_sim,
                    clean_ds,
                    _clean_str(metadata.get("gnn_experiment_id")),
                    _clean_str(metadata.get("gnn_model_name")),
                    int(metadata["initial_node_count"]),
                    int(metadata["initial_edge_count"]),
                    int(metadata["random_repetitions"]),
                    int(metadata["base_seed"]),
                    str(metadata["targeted_ranking_type"]),
                    int(bool(eff_def.get("weighted", False))),
                    str(eff_def.get("primary_normalization", "original_network_size")),
                    str(metadata["executed_at_utc"]),
                    json.dumps(auc_summary, ensure_ascii=False),
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
            conn.execute("DELETE FROM simulation_summary WHERE simulation_id = ?", (clean_sim,))
            conn.executemany(
                """
                INSERT INTO simulation_summary (
                    simulation_id, strategy, ranking_type, removed_fraction, run_count,
                    removed_count_mean, remaining_nodes_mean, remaining_edges_mean,
                    largest_component_size_mean, relative_largest_component_size_mean,
                    relative_largest_component_size_std, connected_components_mean,
                    global_efficiency_mean, global_efficiency_std,
                    global_efficiency_surviving_norm_mean
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                summary_rows,
            )
        return len(summary_rows)

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return stored study area dataset records."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY dataset_id").fetchall()
        return [dict(row) for row in rows]

    def get_graph_statistics(self, dataset_id: str) -> dict[str, Any] | None:
        """Fetch graph-level statistics for ``dataset_id``."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM graph_statistics WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def query_node_analysis(self, dataset_id: str) -> pd.DataFrame:
        """Fetch node analysis and community assignments ordered by importance rank."""
        with get_connection(self.db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM node_analysis
                WHERE dataset_id = ?
                ORDER BY importance_rank ASC, node_id ASC
                """,
                conn,
                params=(dataset_id,),
            )

    def query_model_experiments(self, dataset_id: str) -> pd.DataFrame:
        """Fetch all model experiment summaries for ``dataset_id``."""
        with get_connection(self.db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM model_experiments
                WHERE dataset_id = ?
                ORDER BY is_selected_gnn DESC, val_spearman_rho DESC, experiment_id ASC
                """,
                conn,
                params=(dataset_id,),
            )

    def query_node_predictions(self, experiment_id: str) -> pd.DataFrame:
        """Fetch mapped node predictions for ``experiment_id``."""
        with get_connection(self.db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM node_predictions
                WHERE experiment_id = ?
                ORDER BY predicted_rank ASC, node_id ASC
                """,
                conn,
                params=(experiment_id,),
            )

    def list_simulation_runs(self, dataset_id: str) -> list[dict[str, Any]]:
        """List stored simulation run metadata for ``dataset_id``."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM simulation_runs WHERE dataset_id = ? ORDER BY executed_at_utc DESC",
                (dataset_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def query_simulation_summary(self, simulation_id: str) -> pd.DataFrame:
        """Fetch aggregated resilience summary rows for ``simulation_id``."""
        with get_connection(self.db_path) as conn:
            return pd.read_sql_query(
                """
                SELECT * FROM simulation_summary
                WHERE simulation_id = ?
                ORDER BY strategy ASC, removed_fraction ASC
                """,
                conn,
                params=(simulation_id,),
            )


def _load_json_required(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DatabaseError(f"Required JSON artifact not found: '{path}'.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatabaseError(f"Failed to read JSON artifact '{path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise DatabaseError(f"Expected JSON object in '{path}'.")
    return payload


def _collect_experiment_records(
    app_config: AppConfig,
    dataset_id: str,
) -> list[dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    results_dir = app_config.paths.results_dir

    # Phase 06 historical experiment-001 (if present)
    exp01_dir = results_dir / "experiment-001"
    if (exp01_dir / "metrics.json").is_file() and (
        exp01_dir / "experiment_metadata.json"
    ).is_file():
        exp01_metrics = _load_json_required(exp01_dir / "metrics.json")
        exp01_meta = _load_json_required(exp01_dir / "experiment_metadata.json")
        gcn_m = exp01_metrics["metrics_by_model"].get("gcn", {})
        val_m = gcn_m.get("validation", {})
        test_m = gcn_m.get("test", {})
        records_by_id["experiment-001"] = {
            "experiment_id": "experiment-001",
            "dataset_id": dataset_id,
            "config_id": "phase06-reference-gcn",
            "model_name": "gcn",
            "is_gnn": True,
            "stage": "phase06_reference",
            "random_seed": int(exp01_meta.get("random_seed", app_config.project.random_seed)),
            "parameter_count": exp01_meta.get("parameter_count"),
            "best_epoch": exp01_meta.get("best_epoch"),
            "epochs_trained": exp01_meta.get("epochs_trained"),
            "training_duration_seconds": exp01_meta.get("training_duration_seconds"),
            "val_mae": val_m.get("mae"),
            "val_rmse": val_m.get("rmse"),
            "val_r2": val_m.get("r2"),
            "val_spearman_rho": val_m.get("spearman_rho"),
            "val_pearson_r": val_m.get("pearson_r"),
            "val_precision_at_20": val_m.get("precision_at_20"),
            "test_mae": test_m.get("mae"),
            "test_rmse": test_m.get("rmse"),
            "test_r2": test_m.get("r2"),
            "test_spearman_rho": test_m.get("spearman_rho"),
            "test_pearson_r": test_m.get("pearson_r"),
            "test_precision_at_20": test_m.get("precision_at_20"),
            "is_selected_gnn": False,
            "checkpoint_dir": "checkpoints/gcn/experiment-001",
            "metadata": exp01_meta,
        }

    # Phase 07 experiment suite runs
    exp_root = results_dir / "experiments"
    comp_csv = exp_root / "model_comparison.csv"
    best_json_path = exp_root / "best_model.json"
    final_eval_path = results_dir / "evaluation" / "final_evaluation.json"

    selected_gnn_id: str | None = None
    if best_json_path.is_file():
        best_payload = _load_json_required(best_json_path)
        selected_gnn_id = _clean_str(best_payload.get("selected_gnn", {}).get("experiment_id"))

    final_test_lookup: dict[str, dict[str, Any]] = {}
    if final_eval_path.is_file():
        final_eval = _load_json_required(final_eval_path)
        for label, split_map in final_eval.get("final_metrics_by_model", {}).items():
            final_test_lookup[label] = split_map.get("test", {})

    if comp_csv.is_file():
        comp_df = pd.read_csv(comp_csv)
        for row in comp_df.itertuples(index=False):
            exp_id = str(row.experiment_id)
            model_name = str(row.model)
            # Attach final test metrics if this exact run was evaluated in final_evaluation.json
            test_m: dict[str, Any] = {}
            for label, tm in final_test_lookup.items():
                if exp_id in label or (
                    exp_id.startswith(f"baseline-{model_name}-s42") and label == model_name
                ):
                    test_m = tm
                    break
            if (
                not test_m
                and exp_id.startswith("exp07-mlp-")
                and exp_id.endswith("-s42")
                and "mlp" in final_test_lookup
            ):
                test_m = final_test_lookup["mlp"]

            records_by_id[exp_id] = {
                "experiment_id": exp_id,
                "dataset_id": dataset_id,
                "config_id": str(row.config_id),
                "model_name": model_name,
                "is_gnn": bool(row.is_gnn),
                "stage": str(row.stage),
                "random_seed": int(row.seed),
                "parameter_count": _clean_int(row.parameter_count),
                "best_epoch": _clean_int(row.best_epoch),
                "epochs_trained": _clean_int(row.epochs_trained),
                "training_duration_seconds": _clean_float(row.training_duration_seconds),
                "val_mae": _clean_float(row.val_mae),
                "val_rmse": _clean_float(row.val_rmse),
                "val_r2": _clean_float(row.val_r2),
                "val_spearman_rho": _clean_float(row.val_spearman_rho),
                "val_pearson_r": _clean_float(row.val_pearson_r),
                "val_precision_at_20": _clean_float(row.val_precision_at_20),
                "test_mae": _clean_float(test_m.get("mae")),
                "test_rmse": _clean_float(test_m.get("rmse")),
                "test_r2": _clean_float(test_m.get("r2")),
                "test_spearman_rho": _clean_float(test_m.get("spearman_rho")),
                "test_pearson_r": _clean_float(test_m.get("pearson_r")),
                "test_precision_at_20": _clean_float(test_m.get("precision_at_20")),
                "is_selected_gnn": exp_id == selected_gnn_id,
                "checkpoint_dir": _clean_str(row.checkpoint_dir),
                "metadata": {"config_id": str(row.config_id), "stage": str(row.stage)},
            }

    return list(records_by_id.values())


def sync_artifacts_to_database(
    app_config: AppConfig,
    data_config: DataConfig,
    analysis_config: AnalysisConfig,
    dataset_config: DatasetConfig,
    simulation_config: SimulationConfig,
    *,
    db_path: Path | None = None,
) -> DatabaseSyncResult:
    """Persist validated artifacts from Phases 02–08 idempotently into SQLite."""
    del dataset_config  # Reserved for future dataset-version metadata lookup
    resolved_db = (
        db_path
        or app_config.paths.database_path
        or (app_config.paths.data_dir / "urban_resilience.sqlite")
    )
    repo = DatabaseRepository(resolved_db)

    dataset_id = _require_non_empty_identifier(data_config.study_area.name, "dataset_id")
    raw_meta = _load_json_required(
        app_config.paths.raw_dir / data_config.collection.metadata_filename
    )
    prep_summary = _load_json_required(
        app_config.paths.processed_dir / data_config.preprocessing.summary_filename
    )
    net_stats = _load_json_required(
        app_config.paths.results_dir / analysis_config.outputs.metrics_summary_filename
    )
    comm_summary = _load_json_required(
        app_config.paths.results_dir / analysis_config.outputs.community_summary_filename
    )

    repo.upsert_dataset(
        dataset_id=dataset_id,
        description=data_config.study_area.description,
        places=data_config.study_area.places,
        network_type=data_config.collection.network_type,
        retrieved_at_utc=_clean_str(raw_meta.get("retrieved_at_utc")),
        geographic_crs=str(prep_summary["coordinate_systems"]["geographic_crs"]),
        projected_crs=str(prep_summary["coordinate_systems"]["projected_crs"]),
        raw_graph_path=str(raw_meta["artifacts"]["graphml"]),
        processed_graph_path=str(prep_summary["artifacts"]["lcc_graph"]),
        metadata={"raw_metadata": raw_meta, "preprocessing_summary": prep_summary},
    )
    repo.upsert_graph_statistics(
        dataset_id=dataset_id,
        graph_stats=net_stats["graph_statistics"],
        community_summary=comm_summary,
    )

    node_analysis_path = (
        app_config.paths.results_dir / analysis_config.outputs.node_analysis_filename
    )
    if not node_analysis_path.is_file():
        raise DatabaseError(f"Missing node analysis CSV: '{node_analysis_path}'.")
    node_analysis_df = pd.read_csv(node_analysis_path)
    node_rows = repo.replace_node_analysis(dataset_id, node_analysis_df)

    experiment_records = _collect_experiment_records(app_config, dataset_id)
    exp_rows = repo.upsert_model_experiments(experiment_records)

    pred_csv_path = app_config.paths.results_dir / "predictions" / "node_predictions.csv"
    pred_meta_path = app_config.paths.results_dir / "predictions" / "prediction_metadata.json"
    pred_rows = 0
    if pred_csv_path.is_file() and pred_meta_path.is_file():
        pred_meta = _load_json_required(pred_meta_path)
        pred_df = pd.read_csv(pred_csv_path)
        pred_exp_id = str(pred_meta["experiment_id"])
        pred_rows = repo.replace_node_predictions(
            experiment_id=pred_exp_id,
            dataset_id=dataset_id,
            predictions_df=pred_df,
        )

    sim_dir = app_config.paths.results_dir / "simulation"
    sim_summary_path = sim_dir / simulation_config.outputs.summary_results_filename
    sim_auc_path = sim_dir / simulation_config.outputs.auc_summary_filename
    sim_meta_path = sim_dir / simulation_config.outputs.metadata_filename
    sim_rows = 0
    if sim_summary_path.is_file() and sim_auc_path.is_file() and sim_meta_path.is_file():
        sim_summary_df = pd.read_csv(sim_summary_path)
        sim_auc = _load_json_required(sim_auc_path)
        sim_meta = _load_json_required(sim_meta_path)
        sim_id = f"{dataset_id}__{sim_meta.get('gnn_experiment_id') or 'static'}"
        sim_rows = repo.upsert_simulation(
            simulation_id=sim_id,
            dataset_id=dataset_id,
            metadata=sim_meta,
            auc_summary=sim_auc,
            summary_df=sim_summary_df,
        )

    logger.info(
        "Synchronized SQLite database '%s': nodes=%d, experiments=%d, predictions=%d, sim_rows=%d.",
        resolved_db,
        node_rows,
        exp_rows,
        pred_rows,
        sim_rows,
    )
    return DatabaseSyncResult(
        database_path=resolved_db,
        dataset_id=dataset_id,
        node_analysis_rows=node_rows,
        experiment_rows=exp_rows,
        prediction_rows=pred_rows,
        simulation_summary_rows=sim_rows,
    )
