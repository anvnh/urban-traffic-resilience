"""PyTorch Geometric GNN architectures (GCN, GraphSAGE, GAT, Residual GCN) and MLP."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class ModelConfigurationError(ValueError):
    """Raised when model architecture hyperparameters are invalid."""


def _validate_architecture_args(
    in_channels: int,
    hidden_channels: int,
    num_layers: int,
    dropout: float,
) -> None:
    if in_channels <= 0:
        raise ModelConfigurationError(f"in_channels must be positive, got {in_channels}.")
    if hidden_channels <= 0:
        raise ModelConfigurationError(f"hidden_channels must be positive, got {hidden_channels}.")
    if num_layers < 2:
        raise ModelConfigurationError(f"num_layers must be at least 2, got {num_layers}.")
    if not (0.0 <= dropout < 1.0):
        raise ModelConfigurationError(f"dropout must be in [0.0, 1.0), got {dropout}.")


def count_trainable_parameters(model: nn.Module) -> int:
    """Count total trainable scalar parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


class GCNRegressor(nn.Module):
    """Graph Convolutional Network for node-level importance regression.

    Architecture for the default 2-layer configuration:
    ``GCNConv(in_channels -> hidden) -> ReLU -> Dropout -> GCNConv(hidden -> 1)``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        _validate_architecture_args(in_channels, hidden_channels, num_layers, dropout)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout

        layers = [GCNConv(in_channels, hidden_channels)]
        for _ in range(num_layers - 2):
            layers.append(GCNConv(hidden_channels, hidden_channels))
        layers.append(GCNConv(hidden_channels, 1))
        self.convs = nn.ModuleList(layers)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Compute one scalar importance prediction per node with shape ``(N, 1)``."""
        hidden = x
        for conv in self.convs[:-1]:
            hidden = conv(hidden, edge_index)
            hidden = F.relu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.convs[-1](hidden, edge_index)


class GraphSAGERegressor(nn.Module):
    """GraphSAGE regressor combining self representations with neighborhood aggregation."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        aggr: str = "mean",
    ) -> None:
        super().__init__()
        _validate_architecture_args(in_channels, hidden_channels, num_layers, dropout)
        if aggr not in {"mean", "max", "add"}:
            raise ModelConfigurationError(f"Unsupported SAGE aggregation '{aggr}'.")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.aggr = aggr

        layers = [SAGEConv(in_channels, hidden_channels, aggr=aggr)]
        for _ in range(num_layers - 2):
            layers.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
        layers.append(SAGEConv(hidden_channels, 1, aggr=aggr))
        self.convs = nn.ModuleList(layers)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Compute one scalar importance prediction per node with shape ``(N, 1)``."""
        hidden = x
        for conv in self.convs[:-1]:
            hidden = conv(hidden, edge_index)
            hidden = F.relu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.convs[-1](hidden, edge_index)


class GATRegressor(nn.Module):
    """Graph Attention Network regressor with configurable multi-head attention.

    Hidden layers concatenate head representations (``hidden_channels * heads``);
    the final output layer uses a single averaged output head (``concat=False``)
    producing shape ``(N, 1)``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        heads: int = 4,
    ) -> None:
        super().__init__()
        _validate_architecture_args(in_channels, hidden_channels, num_layers, dropout)
        if heads <= 0:
            raise ModelConfigurationError(f"heads must be positive, got {heads}.")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.heads = heads

        concat_dim = hidden_channels * heads
        layers = [
            GATConv(
                in_channels,
                hidden_channels,
                heads=heads,
                concat=True,
                dropout=dropout,
            )
        ]
        for _ in range(num_layers - 2):
            layers.append(
                GATConv(
                    concat_dim,
                    hidden_channels,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                )
            )
        layers.append(
            GATConv(
                concat_dim,
                1,
                heads=1,
                concat=False,
                dropout=dropout,
            )
        )
        self.convs = nn.ModuleList(layers)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Compute one scalar importance prediction per node with shape ``(N, 1)``."""
        hidden = x
        for conv in self.convs[:-1]:
            hidden = conv(hidden, edge_index)
            hidden = F.elu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.convs[-1](hidden, edge_index)


class ResidualGCNRegressor(nn.Module):
    """Deeper GCN variant with linear input projection and explicit residual connections.

    Architecture:
    ``Linear(in_channels -> hidden) -> [LayerNorm -> GCNConv -> ReLU -> Dropout + residual] x L
    -> Linear(hidden -> 1)``.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        _validate_architecture_args(in_channels, hidden_channels, num_layers, dropout)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout

        self.input_projection = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList(
            [GCNConv(hidden_channels, hidden_channels) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(num_layers)])
        self.output_head = nn.Linear(hidden_channels, 1)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Compute one scalar importance prediction per node with shape ``(N, 1)``."""
        hidden = F.relu(self.input_projection(x))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)

        for norm, conv in zip(self.norms, self.convs, strict=True):
            residual = hidden
            block = norm(hidden)
            block = conv(block, edge_index)
            block = F.relu(block)
            block = F.dropout(block, p=self.dropout, training=self.training)
            hidden = residual + block

        return self.output_head(hidden)


class MLPRegressor(nn.Module):
    """Multilayer Perceptron baseline without graph message passing.

    Mirrors the depth, hidden width, and dropout structure of ``GCNRegressor`` so
    comparisons directly isolate the effect of neighborhood message passing.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        _validate_architecture_args(in_channels, hidden_channels, num_layers, dropout)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout

        layers = [nn.Linear(in_channels, hidden_channels)]
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_channels, hidden_channels))
        layers.append(nn.Linear(hidden_channels, 1))
        self.linears = nn.ModuleList(layers)

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        """Compute one scalar prediction per node from node features alone."""
        del edge_index  # Ignored intentionally to disable graph message passing.
        hidden = x
        for linear in self.linears[:-1]:
            hidden = linear(hidden)
            hidden = F.relu(hidden)
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.linears[-1](hidden)


def build_torch_model(
    model_name: str,
    *,
    in_channels: int,
    hidden_channels: int,
    num_layers: int,
    dropout: float,
    gat_heads: int = 4,
    sage_aggr: str = "mean",
) -> nn.Module:
    """Instantiate a configured PyTorch regression model by registry identifier."""
    normalized = model_name.strip().lower()
    if normalized == "gcn":
        return GCNRegressor(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
        )
    if normalized == "graphsage":
        return GraphSAGERegressor(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
            aggr=sage_aggr,
        )
    if normalized == "gat":
        return GATRegressor(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
            heads=gat_heads,
        )
    if normalized == "residual_gcn":
        return ResidualGCNRegressor(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
        )
    if normalized == "mlp":
        return MLPRegressor(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            dropout=dropout,
        )
    raise ModelConfigurationError(f"Unsupported PyTorch model architecture: '{model_name}'.")
