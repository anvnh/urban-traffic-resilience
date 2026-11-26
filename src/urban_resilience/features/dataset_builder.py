"""Leakage-free node feature extraction and PyTorch Geometric dataset builder."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch_geometric.data import Data

from urban_resilience.config import AnalysisConfig, AppConfig, DataConfig, DatasetConfig
from urban_resilience.graph import GraphProcessingError, load_structural_graph
from urban_resilience.utils.paths import ensure_directory

logger = logging.getLogger(__name__)

FORBIDDEN_LEAKAGE_FEATURES = frozenset(
    {
        "betweenness_centrality",
        "betweenness_centrality_weighted",
        "closeness_centrality",
        "closeness_centrality_weighted",
        "eigenvector_centrality",
        "pagerank",
        "is_articulation_point",
        "importance_rank",
        "community_id",
        "target",
        "y",
    }
)


class DatasetEngineeringError(RuntimeError):
    """Raised when feature generation, splitting, or PyG dataset validation fails."""


@dataclass(frozen=True)
class DatasetBuildResult:
    """Artifacts and summary returned by dataset engineering."""

    data: Data
    feature_names: tuple[str, ...]
    features_df: pd.DataFrame
    node_mapping_df: pd.DataFrame
    metadata: dict[str, Any]
    dataset_path: Path
    features_csv_path: Path
    node_mapping_path: Path
    metadata_path: Path


def _node_sort_key(node_id: Any) -> tuple[int, Any]:
    if isinstance(node_id, int) and not isinstance(node_id, bool):
        return (0, node_id)
    return (1, str(node_id))


def _assert_no_leakage(feature_names: list[str], target_column: str) -> None:
    forbidden_hits = set(feature_names) & FORBIDDEN_LEAKAGE_FEATURES
    if forbidden_hits:
        raise DatasetEngineeringError(
            "Leakage detected: forbidden global/target columns in features: "
            f"{sorted(forbidden_hits)}"
        )
    if target_column in feature_names:
        raise DatasetEngineeringError(
            f"Leakage detected: target column '{target_column}' present in input features."
        )


def compute_local_node_features(
    graph: nx.Graph,
    *,
    include_spatial_features: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute strictly local structural and optional spatial features for each node.

    All features depend only on local ego-network topology, directed intersection
    degrees, incident road lengths, and (optionally) projected coordinates. Global
    shortest-path centralities, rankings, and target labels are never accessed.

    Parameters
    ----------
    graph:
        Undirected structural road network graph.
    include_spatial_features:
        Whether to include projected coordinates (``x_proj``, ``y_proj``) in the
        model input features for a transductive single-graph setting.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        Node-level feature DataFrame sorted deterministically by ``node_id`` and the
        ordered list of model input feature column names.
    """
    if graph.is_directed() or graph.is_multigraph():
        raise DatasetEngineeringError(
            f"Expected an undirected simple nx.Graph, got {type(graph).__name__}."
        )
    if graph.number_of_nodes() == 0:
        raise DatasetEngineeringError("Cannot extract features from an empty graph.")

    ordered_nodes = sorted(graph.nodes(), key=_node_sort_key)
    degrees = dict(graph.degree())
    clustering = nx.clustering(graph)

    rows: list[dict[str, Any]] = []
    for node_id in ordered_nodes:
        attrs = graph.nodes[node_id]
        deg = int(degrees[node_id])
        in_deg = float(attrs.get("in_degree", deg))
        out_deg = float(attrs.get("out_degree", deg))
        street_count = float(attrs.get("street_count", deg))

        neighbors = list(graph.neighbors(node_id))
        if neighbors:
            nbr_degs = np.array([float(degrees[nbr]) for nbr in neighbors], dtype=np.float64)
            nbr_deg_mean = float(np.mean(nbr_degs))
            nbr_deg_min = float(np.min(nbr_degs))
            nbr_deg_max = float(np.max(nbr_degs))
            nbr_deg_std = float(np.std(nbr_degs))
        else:
            nbr_deg_mean = 0.0
            nbr_deg_min = 0.0
            nbr_deg_max = 0.0
            nbr_deg_std = 0.0

        incident_lengths: list[float] = []
        bidirectional_count = 0
        for nbr in neighbors:
            edge_attrs = graph[node_id][nbr]
            length = edge_attrs.get("length")
            if length is not None:
                numeric_len = float(length)
                if not math.isfinite(numeric_len) or numeric_len < 0.0:
                    raise DatasetEngineeringError(
                        f"Invalid edge length {length!r} on edge ({node_id!r}, {nbr!r})."
                    )
                incident_lengths.append(numeric_len)
            if bool(edge_attrs.get("has_bidirectional_edges", False)):
                bidirectional_count += 1

        if incident_lengths:
            len_arr = np.array(incident_lengths, dtype=np.float64)
            len_sum = float(np.sum(len_arr))
            len_mean = float(np.mean(len_arr))
            len_min = float(np.min(len_arr))
            len_max = float(np.max(len_arr))
            len_std = float(np.std(len_arr))
        else:
            len_sum = 0.0
            len_mean = 0.0
            len_min = 0.0
            len_max = 0.0
            len_std = 0.0

        bidirectional_ratio = float(bidirectional_count / len(neighbors)) if neighbors else 0.0

        ego_1 = nx.ego_graph(graph, node_id, radius=1)
        ego_edge_count = float(ego_1.number_of_edges())

        two_hop_nodes: set[Any] = set(neighbors)
        for nbr in neighbors:
            two_hop_nodes.update(graph.neighbors(nbr))
        two_hop_nodes.discard(node_id)
        two_hop_neighbor_count = float(len(two_hop_nodes))

        row: dict[str, Any] = {
            "node_id": node_id,
            "degree": float(deg),
            "in_degree": in_deg,
            "out_degree": out_deg,
            "street_count": street_count,
            "local_clustering": float(clustering[node_id]),
            "neighbor_degree_mean": nbr_deg_mean,
            "neighbor_degree_min": nbr_deg_min,
            "neighbor_degree_max": nbr_deg_max,
            "neighbor_degree_std": nbr_deg_std,
            "incident_length_sum": len_sum,
            "incident_length_mean": len_mean,
            "incident_length_min": len_min,
            "incident_length_max": len_max,
            "incident_length_std": len_std,
            "bidirectional_incident_ratio": bidirectional_ratio,
            "ego_edge_count": ego_edge_count,
            "two_hop_neighbor_count": two_hop_neighbor_count,
        }

        if include_spatial_features:
            x_proj = attrs.get("x_proj", attrs.get("lon", attrs.get("x")))
            y_proj = attrs.get("y_proj", attrs.get("lat", attrs.get("y")))
            if x_proj is None or y_proj is None:
                raise DatasetEngineeringError(
                    f"Node {node_id!r} lacks spatial coordinates required by "
                    "'include_spatial_features=True'."
                )
            row["x_proj"] = float(x_proj)
            row["y_proj"] = float(y_proj)

        rows.append(row)

    features_df = pd.DataFrame(rows)
    feature_names = [col for col in features_df.columns if col != "node_id"]

    if features_df[feature_names].isna().any().any():
        raise DatasetEngineeringError("Extracted node features contain NaN values.")
    if not np.isfinite(features_df[feature_names].to_numpy(dtype=np.float64)).all():
        raise DatasetEngineeringError("Extracted node features contain non-finite values.")

    return features_df, feature_names


def create_transductive_masks(
    num_nodes: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create deterministic, disjoint boolean split masks for a transductive graph split."""
    if num_nodes < 3:
        raise DatasetEngineeringError(
            f"At least 3 nodes are required for train/val/test split, got {num_nodes}."
        )
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise DatasetEngineeringError("Split ratios must sum to 1.0.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_nodes)

    n_train = max(1, int(round(num_nodes * train_ratio)))
    n_val = max(1, int(round(num_nodes * val_ratio)))
    if n_train + n_val >= num_nodes:
        n_train = max(1, num_nodes - 2)
        n_val = 1
    n_test = num_nodes - n_train - n_val
    if n_test < 1:
        raise DatasetEngineeringError("Unable to allocate at least one test node.")

    train_mask = np.zeros(num_nodes, dtype=bool)
    val_mask = np.zeros(num_nodes, dtype=bool)
    test_mask = np.zeros(num_nodes, dtype=bool)

    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train : n_train + n_val]] = True
    test_mask[perm[n_train + n_val :]] = True

    return train_mask, val_mask, test_mask


def fit_transform_features(
    raw_features: np.ndarray,
    train_mask: np.ndarray,
    scaler_type: str = "standard",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit feature scaling strictly on ``train_mask`` rows and transform all nodes.

    Fitting exclusively on training nodes prevents validation/test distribution
    leakage into training inputs.
    """
    if raw_features.ndim != 2:
        raise DatasetEngineeringError(
            f"Expected 2D feature matrix, got shape {raw_features.shape}."
        )
    if train_mask.dtype != bool or train_mask.shape != (raw_features.shape[0],):
        raise DatasetEngineeringError("train_mask must be a 1D boolean mask matching node count.")
    if not np.any(train_mask):
        raise DatasetEngineeringError("train_mask must select at least one training node.")

    normalized_scaler = scaler_type.lower()
    if normalized_scaler == "none":
        return raw_features.astype(np.float32), {"type": "none"}

    train_subset = raw_features[train_mask]
    if normalized_scaler == "standard":
        scaler = StandardScaler()
        scaler.fit(train_subset)
        transformed = scaler.transform(raw_features).astype(np.float32)
        scaler_info = {
            "type": "standard",
            "fit_node_count": int(np.sum(train_mask)),
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
        }
        return transformed, scaler_info

    if normalized_scaler == "minmax":
        scaler = MinMaxScaler()
        scaler.fit(train_subset)
        transformed = scaler.transform(raw_features).astype(np.float32)
        scaler_info = {
            "type": "minmax",
            "fit_node_count": int(np.sum(train_mask)),
            "data_min": [float(v) for v in scaler.data_min_],
            "data_max": [float(v) for v in scaler.data_max_],
            "scale": [float(v) for v in scaler.scale_],
            "min_offset": [float(v) for v in scaler.min_],
        }
        return transformed, scaler_info

    raise DatasetEngineeringError(f"Unsupported scaler type: '{scaler_type}'.")


def build_pyg_data(
    graph: nx.Graph,
    ordered_node_ids: list[Any],
    scaled_features: np.ndarray,
    targets: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
) -> Data:
    """Assemble a PyTorch Geometric ``Data`` object with deterministic edge and node ordering."""
    node_to_idx = {node_id: idx for idx, node_id in enumerate(ordered_node_ids)}

    edge_pairs: list[tuple[int, int, float]] = []
    for u, v, attrs in graph.edges(data=True):
        u_idx = node_to_idx[u]
        v_idx = node_to_idx[v]
        length = float(attrs.get("length", 1.0))
        if not math.isfinite(length) or length < 0.0:
            raise DatasetEngineeringError(
                f"Edge ({u!r}, {v!r}) has invalid length {attrs.get('length')!r}."
            )
        edge_pairs.append((u_idx, v_idx, length))
        if u_idx != v_idx:
            edge_pairs.append((v_idx, u_idx, length))

    edge_pairs.sort(key=lambda item: (item[0], item[1]))
    if edge_pairs:
        src = [item[0] for item in edge_pairs]
        dst = [item[1] for item in edge_pairs]
        lengths = [[item[2]] for item in edge_pairs]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(lengths, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float32)

    positions: list[list[float]] = []
    for node_id in ordered_node_ids:
        attrs = graph.nodes[node_id]
        lon = attrs.get("lon", attrs.get("x"))
        lat = attrs.get("lat", attrs.get("y"))
        if lon is None or lat is None:
            raise DatasetEngineeringError(
                f"Node {node_id!r} is missing geographic coordinates ('lon', 'lat')."
            )
        positions.append([float(lon), float(lat)])

    data = Data(
        x=torch.tensor(scaled_features, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(targets, dtype=torch.float32).reshape(-1, 1),
        pos=torch.tensor(positions, dtype=torch.float32),
        node_ids=torch.tensor([int(n) for n in ordered_node_ids], dtype=torch.long),
        train_mask=torch.tensor(train_mask, dtype=torch.bool),
        val_mask=torch.tensor(val_mask, dtype=torch.bool),
        test_mask=torch.tensor(test_mask, dtype=torch.bool),
    )
    validate_pyg_data(data, expected_num_features=scaled_features.shape[1])
    return data


def validate_pyg_data(data: Data, expected_num_features: int | None = None) -> None:
    """Validate tensor shapes, values, edge bounds, mask disjointness, and node ID uniqueness."""
    if data.x is None or data.x.ndim != 2 or data.x.shape[0] == 0:
        raise DatasetEngineeringError("PyG Data.x must be a non-empty 2D tensor.")
    num_nodes, num_features = data.x.shape
    if expected_num_features is not None and num_features != expected_num_features:
        raise DatasetEngineeringError(
            f"Expected {expected_num_features} features in Data.x, got {num_features}."
        )
    if not torch.isfinite(data.x).all():
        raise DatasetEngineeringError("PyG Data.x contains non-finite values.")

    if data.y is None or data.y.shape != (num_nodes, 1):
        raise DatasetEngineeringError(
            f"PyG Data.y must have shape ({num_nodes}, 1), got "
            f"{None if data.y is None else tuple(data.y.shape)}."
        )
    if not torch.isfinite(data.y).all():
        raise DatasetEngineeringError("PyG Data.y contains non-finite values.")

    if data.edge_index is None or data.edge_index.ndim != 2 or data.edge_index.shape[0] != 2:
        raise DatasetEngineeringError("PyG Data.edge_index must have shape (2, num_edges).")
    if data.edge_index.numel() > 0:
        min_idx = int(data.edge_index.min().item())
        max_idx = int(data.edge_index.max().item())
        if min_idx < 0 or max_idx >= num_nodes:
            raise DatasetEngineeringError(
                f"PyG Data.edge_index out of bounds [0, {num_nodes - 1}]: "
                f"min={min_idx}, max={max_idx}."
            )

    if data.edge_attr is not None:
        if data.edge_attr.shape[0] != data.edge_index.shape[1]:
            raise DatasetEngineeringError("PyG Data.edge_attr row count must match edge_index.")
        if not torch.isfinite(data.edge_attr).all():
            raise DatasetEngineeringError("PyG Data.edge_attr contains non-finite values.")

    if data.pos is None or data.pos.shape != (num_nodes, 2) or not torch.isfinite(data.pos).all():
        raise DatasetEngineeringError(f"PyG Data.pos must be finite with shape ({num_nodes}, 2).")

    if data.node_ids is None or data.node_ids.shape != (num_nodes,):
        raise DatasetEngineeringError(f"PyG Data.node_ids must have shape ({num_nodes},).")
    if len(torch.unique(data.node_ids)) != num_nodes:
        raise DatasetEngineeringError("PyG Data.node_ids contains duplicate identifiers.")

    for mask_name in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, mask_name, None)
        if mask is None or mask.dtype != torch.bool or mask.shape != (num_nodes,):
            raise DatasetEngineeringError(
                f"PyG Data.{mask_name} must be a bool tensor with shape ({num_nodes},)."
            )
        if int(mask.sum().item()) == 0:
            raise DatasetEngineeringError(f"PyG Data.{mask_name} must select at least one node.")

    if (
        (data.train_mask & data.val_mask).any()
        or (data.train_mask & data.test_mask).any()
        or (data.val_mask & data.test_mask).any()
    ):
        raise DatasetEngineeringError("train_mask, val_mask, and test_mask must be disjoint.")

    if not (data.train_mask | data.val_mask | data.test_mask).all():
        raise DatasetEngineeringError("Split masks must cover every node in the graph.")


def save_pyg_dataset_tensors(data: Data, path: Path) -> None:
    """Persist PyG dataset as a portable dict of plain CPU tensors for safe loading."""
    ensure_directory(path.parent)
    payload: dict[str, torch.Tensor] = {}
    for key in (
        "x",
        "edge_index",
        "edge_attr",
        "y",
        "pos",
        "node_ids",
        "train_mask",
        "val_mask",
        "test_mask",
    ):
        tensor = getattr(data, key, None)
        if tensor is not None:
            payload[key] = tensor.detach().cpu()
    torch.save(payload, path)


def load_pyg_dataset(path: Path) -> Data:
    """Load and validate a PyTorch Geometric ``Data`` object from a saved tensor dictionary."""
    if not path.is_file():
        raise DatasetEngineeringError(f"PyG dataset file not found: '{path}'.")

    try:
        tensors = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise DatasetEngineeringError(f"Failed to load PyG dataset '{path}': {exc}") from exc

    if not isinstance(tensors, dict):
        raise DatasetEngineeringError(
            f"Expected tensor dictionary in '{path}', got {type(tensors).__name__}."
        )

    data = Data(**tensors)
    validate_pyg_data(data)
    return data


def _align_targets_by_node_id(
    ordered_node_ids: list[Any],
    node_analysis_df: pd.DataFrame,
    target_column: str,
) -> np.ndarray:
    if "node_id" not in node_analysis_df.columns:
        raise DatasetEngineeringError("node_analysis table is missing 'node_id' column.")
    if target_column not in node_analysis_df.columns:
        raise DatasetEngineeringError(
            f"Target column '{target_column}' not found in node analysis table."
        )
    if node_analysis_df["node_id"].duplicated().any():
        raise DatasetEngineeringError("node_analysis table contains duplicate 'node_id' entries.")

    target_series = node_analysis_df.set_index("node_id")[target_column]
    missing_nodes = [n for n in ordered_node_ids if n not in target_series.index]
    if missing_nodes:
        raise DatasetEngineeringError(
            f"Target values missing for {len(missing_nodes)} graph nodes "
            f"(first missing: {missing_nodes[:5]})."
        )

    aligned = target_series.loc[ordered_node_ids].to_numpy(dtype=np.float32)
    if not np.isfinite(aligned).all():
        raise DatasetEngineeringError(
            f"Target column '{target_column}' contains non-finite values."
        )
    return aligned


def build_dataset(
    app_config: AppConfig,
    data_config: DataConfig,
    dataset_config: DatasetConfig,
    analysis_config: AnalysisConfig,
    *,
    graph_path: Path | None = None,
    node_analysis_path: Path | None = None,
) -> DatasetBuildResult:
    """Build and persist a leakage-free PyTorch Geometric dataset and metadata bundle.

    Parameters
    ----------
    app_config:
        Application configuration containing directory paths and random seed.
    data_config:
        Data and preprocessing configuration.
    dataset_config:
        Feature selection, scaling, split ratio, and dataset output configuration.
    analysis_config:
        Analysis configuration identifying the target graph and node analysis CSV.
    graph_path:
        Optional override path to structural GraphML file.
    node_analysis_path:
        Optional override path to Phase 04 ``node_analysis.csv``.

    Returns
    -------
    DatasetBuildResult
        Validated PyG ``Data``, tabular feature/mapping DataFrames, metadata, and file paths.
    """
    if graph_path is not None:
        resolved_graph_path = graph_path
    elif analysis_config.use_lcc:
        resolved_graph_path = (
            app_config.paths.processed_dir / data_config.preprocessing.lcc_graph_filename
        )
    else:
        resolved_graph_path = (
            app_config.paths.interim_dir / data_config.preprocessing.undirected_graph_filename
        )

    resolved_analysis_path = (
        node_analysis_path
        or app_config.paths.results_dir / analysis_config.outputs.node_analysis_filename
    )
    if not resolved_analysis_path.is_file():
        raise DatasetEngineeringError(
            f"Node analysis CSV not found at '{resolved_analysis_path}'. "
            "Run Phase 04 (scripts/analyze_network.py) first."
        )

    try:
        graph = load_structural_graph(resolved_graph_path)
    except GraphProcessingError as exc:
        raise DatasetEngineeringError(f"Failed to load structural graph: {exc}") from exc

    node_analysis_df = pd.read_csv(resolved_analysis_path)
    features_df, feature_names = compute_local_node_features(
        graph,
        include_spatial_features=dataset_config.include_spatial_features,
    )
    _assert_no_leakage(feature_names, dataset_config.target_column)

    ordered_node_ids = features_df["node_id"].tolist()
    targets = _align_targets_by_node_id(
        ordered_node_ids=ordered_node_ids,
        node_analysis_df=node_analysis_df,
        target_column=dataset_config.target_column,
    )

    train_mask, val_mask, test_mask = create_transductive_masks(
        num_nodes=len(ordered_node_ids),
        train_ratio=dataset_config.split.train,
        val_ratio=dataset_config.split.validation,
        test_ratio=dataset_config.split.test,
        seed=app_config.project.random_seed,
    )

    raw_matrix = features_df[feature_names].to_numpy(dtype=np.float64)
    scaled_matrix, scaler_info = fit_transform_features(
        raw_features=raw_matrix,
        train_mask=train_mask,
        scaler_type=dataset_config.scaler,
    )

    pyg_data = build_pyg_data(
        graph=graph,
        ordered_node_ids=ordered_node_ids,
        scaled_features=scaled_matrix,
        targets=targets,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

    split_labels = np.where(train_mask, "train", np.where(val_mask, "val", "test"))
    node_mapping_df = pd.DataFrame(
        {
            "tensor_idx": np.arange(len(ordered_node_ids), dtype=np.int64),
            "node_id": ordered_node_ids,
            "lon": pyg_data.pos[:, 0].numpy(),
            "lat": pyg_data.pos[:, 1].numpy(),
            "split": split_labels,
            dataset_config.target_column: targets,
        }
    )

    export_features_df = features_df.copy()
    export_features_df.insert(0, "tensor_idx", np.arange(len(ordered_node_ids), dtype=np.int64))
    export_features_df["split"] = split_labels
    export_features_df[dataset_config.target_column] = targets

    processed_dir = ensure_directory(app_config.paths.processed_dir)
    dataset_path = processed_dir / dataset_config.outputs.dataset_filename
    features_csv_path = processed_dir / dataset_config.outputs.features_filename
    node_mapping_path = processed_dir / dataset_config.outputs.node_mapping_filename
    metadata_path = processed_dir / dataset_config.outputs.metadata_filename

    metadata: dict[str, Any] = {
        "study_area": data_config.study_area.name,
        "learning_setting": "transductive_single_graph",
        "learning_setting_note": (
            "Full graph topology and node input features are observed during training; "
            "target labels are masked to train_mask during optimization, val_mask for model "
            "selection, and test_mask for final evaluation. Do not claim inductive "
            "cross-city generalization from this split."
        ),
        "source_graph": str(resolved_graph_path.relative_to(app_config.project_root))
        if resolved_graph_path.is_relative_to(app_config.project_root)
        else str(resolved_graph_path),
        "target_column": dataset_config.target_column,
        "target_semantics": (
            "Structural proxy (normalized betweenness centrality), not observed traffic volume."
        ),
        "random_seed": app_config.project.random_seed,
        "num_nodes": int(pyg_data.num_nodes),
        "num_directed_edges_pyg": int(pyg_data.edge_index.shape[1]),
        "num_undirected_edges": int(graph.number_of_edges()),
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "include_spatial_features": dataset_config.include_spatial_features,
        "forbidden_leakage_features_checked": sorted(FORBIDDEN_LEAKAGE_FEATURES),
        "scaler": scaler_info,
        "split": {
            "train_ratio_config": dataset_config.split.train,
            "validation_ratio_config": dataset_config.split.validation,
            "test_ratio_config": dataset_config.split.test,
            "train_count": int(pyg_data.train_mask.sum().item()),
            "validation_count": int(pyg_data.val_mask.sum().item()),
            "test_count": int(pyg_data.test_mask.sum().item()),
        },
        "target_summary": {
            "min": float(pyg_data.y.min().item()),
            "max": float(pyg_data.y.max().item()),
            "mean": float(pyg_data.y.mean().item()),
            "std": float(pyg_data.y.std().item()),
        },
        "artifacts": {
            "pyg_dataset": str(dataset_path.relative_to(app_config.project_root)),
            "node_features_csv": str(features_csv_path.relative_to(app_config.project_root)),
            "node_mapping_csv": str(node_mapping_path.relative_to(app_config.project_root)),
            "metadata_json": str(metadata_path.relative_to(app_config.project_root)),
        },
    }

    try:
        save_pyg_dataset_tensors(pyg_data, dataset_path)
        export_features_df.to_csv(features_csv_path, index=False)
        node_mapping_df.to_csv(node_mapping_path, index=False)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:
        raise DatasetEngineeringError(f"Failed to export dataset artifacts: {exc}") from exc

    logger.info(
        "Built PyG dataset (%d nodes, %d directed PyG edges, %d features; split=%d/%d/%d) -> %s",
        pyg_data.num_nodes,
        pyg_data.edge_index.shape[1],
        len(feature_names),
        metadata["split"]["train_count"],
        metadata["split"]["validation_count"],
        metadata["split"]["test_count"],
        dataset_path,
    )
    return DatasetBuildResult(
        data=pyg_data,
        feature_names=tuple(feature_names),
        features_df=export_features_df,
        node_mapping_df=node_mapping_df,
        metadata=metadata,
        dataset_path=dataset_path,
        features_csv_path=features_csv_path,
        node_mapping_path=node_mapping_path,
        metadata_path=metadata_path,
    )
