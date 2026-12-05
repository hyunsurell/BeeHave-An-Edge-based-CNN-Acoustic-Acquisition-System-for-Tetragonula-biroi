"""PyTorch implementation of the edge-conscious BeeHave CNN."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    input_channels: int = 1
    base_filters: int = 16
    num_blocks: int = 4
    convs_per_block: int = 1
    filter_growth: float = 1.5
    kernel_size: int = 5
    pooling: str = "max"
    spatial_dropout: float = 0.10
    dense_units: int = 64
    dropout: float = 0.15
    l2_strength: float = 3.082096326084576e-05
    optimizer_name: str = "rmsprop"
    learning_rate: float = 0.001185782568514939
    batch_size: int = 32

    def to_dict(self) -> dict:
        return asdict(self)


def block_filters(config: ModelConfig) -> list[int]:
    return [
        min(128, int(round(config.base_filters * (config.filter_growth**index))))
        for index in range(config.num_blocks)
    ]


class BeeHaveCNN(nn.Module):
    """NCHW CNN matching the finalized Keras architecture."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.pooling not in {"max", "average"}:
            raise ValueError(f"Unsupported pooling: {config.pooling}")
        layers: list[nn.Module] = []
        in_channels = config.input_channels
        padding = config.kernel_size // 2
        for out_channels in block_filters(config):
            for _ in range(config.convs_per_block):
                layers.extend(
                    [
                        nn.Conv2d(
                            in_channels,
                            out_channels,
                            config.kernel_size,
                            padding=padding,
                            bias=False,
                        ),
                        nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
                        nn.ReLU(inplace=False),
                    ]
                )
                in_channels = out_channels
            if config.spatial_dropout > 0:
                layers.append(nn.Dropout2d(config.spatial_dropout))
            pool = nn.MaxPool2d(2) if config.pooling == "max" else nn.AvgPool2d(2)
            layers.append(pool)

        self.features = nn.Sequential(*layers)
        self.global_average_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dense = nn.Linear(in_channels, config.dense_units, bias=False)
        self.dense_bn = nn.BatchNorm1d(config.dense_units, eps=1e-3, momentum=0.01)
        self.dense_relu = nn.ReLU(inplace=False)
        self.dropout = nn.Dropout(config.dropout)
        self.bee_logit = nn.Linear(config.dense_units, 1, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear) and module is self.dense:
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(module, nn.Linear) and module is self.bee_logit:
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.features(inputs)
        x = self.global_average_pool(x).flatten(1)
        x = self.dense_relu(self.dense_bn(self.dense(x)))
        x = self.dropout(x)
        return self.bee_logit(x).squeeze(1)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def keras_equivalent_parameter_count(model: nn.Module) -> int:
    """Include BN running mean/variance, but exclude PyTorch batch counters."""
    total = trainable_parameter_count(model)
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            total += module.running_mean.numel() + module.running_var.numel()
    return total


def optimizer_parameter_groups(model: BeeHaveCNN, l2_strength: float) -> list[dict]:
    """Match Keras L2: regularize hidden Conv/Dense kernels only.

    Keras adds l2 * sum(w^2) to the loss, whose gradient is 2*l2*w.
    PyTorch optimizer weight_decay is therefore set to 2*l2 for those kernels.
    """
    regularized_ids = {id(module.weight) for module in model.modules() if isinstance(module, nn.Conv2d)}
    regularized_ids.add(id(model.dense.weight))
    regularized = []
    unregularized = []
    for parameter in model.parameters():
        (regularized if id(parameter) in regularized_ids else unregularized).append(parameter)
    return [
        {"params": regularized, "weight_decay": 2.0 * l2_strength},
        {"params": unregularized, "weight_decay": 0.0},
    ]


def build_optimizer(model: BeeHaveCNN, config: ModelConfig) -> torch.optim.Optimizer:
    groups = optimizer_parameter_groups(model, config.l2_strength)
    name = config.optimizer_name.lower()
    if name == "rmsprop":
        return torch.optim.RMSprop(
            groups,
            lr=config.learning_rate,
            alpha=0.9,
            eps=1e-7,
            momentum=0.0,
            centered=False,
        )
    if name == "adam":
        return torch.optim.Adam(
            groups,
            lr=config.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-7,
        )
    raise ValueError(f"Unsupported optimizer: {config.optimizer_name}")
