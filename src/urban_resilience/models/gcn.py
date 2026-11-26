"""PyTorch Geometric GCN and message-passing-free MLP regression architectures."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import GCNConv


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
) -> nn.Module:
    """Instantiate a configured PyTorch regression model by name."""
    normalized = model_name.strip().lower()
    if normalized == "gcn":
        return GCNRegressor(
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
