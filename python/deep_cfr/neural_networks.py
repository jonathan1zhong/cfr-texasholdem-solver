from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from deep_cfr import (
    ACTION_COUNT,
    BETTING_FEATURE_DIM,
    BETTING_FEATURE_START,
    CARD_FEATURE_END,
    CARD_FEATURE_START,
    CONTEXT_FEATURE_DIM,
    FEATURE_DIM,
    SCHEMA_VERSION,
)

NETWORK_ARCHITECTURE = "structured_card_betting_v1"
CARD_FEATURE_DIM = CARD_FEATURE_END - CARD_FEATURE_START


class _ResidualBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(values) + values)


class _StructuredDeepCfrNetwork(nn.Module):
    def __init__(
        self,
        hidden_size: int = 128,
        hidden_layers: int = 3,
    ) -> None:
        super().__init__()
        self.card_branch = nn.Sequential(
            nn.Linear(CARD_FEATURE_DIM, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.betting_branch = nn.Sequential(
            nn.Linear(BETTING_FEATURE_DIM, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.combined_input = nn.Linear(
            CONTEXT_FEATURE_DIM + 2 * hidden_size,
            hidden_size,
        )
        self.combined_blocks = nn.ModuleList(
            [_ResidualBlock(hidden_size) for _ in range(hidden_layers)]
        )
        self.normalization = nn.LayerNorm(hidden_size)
        self.action_head = nn.Linear(hidden_size, ACTION_COUNT)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != FEATURE_DIM:
            raise ValueError(
                f"expected {FEATURE_DIM} features, got {features.shape[-1]}"
            )

        context = features[:, :CONTEXT_FEATURE_DIM]
        card_features = features[:, CARD_FEATURE_START:CARD_FEATURE_END]
        betting_features = features[:, BETTING_FEATURE_START:]
        card_representation = self.card_branch(card_features)
        betting_representation = self.betting_branch(betting_features)
        combined = torch.cat(
            [context, card_representation, betting_representation],
            dim=1,
        )
        combined = torch.relu(self.combined_input(combined))
        for block in self.combined_blocks:
            combined = block(combined)
        return self.action_head(self.normalization(combined))


class AdvantageNet(_StructuredDeepCfrNetwork):
    pass


class StrategyNet(_StructuredDeepCfrNetwork):
    pass


def masked_softmax(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(legal_mask <= 0, -1e9)
    probabilities = torch.softmax(masked_logits, dim=-1)
    return probabilities * legal_mask


def checkpoint_payload(
    model: nn.Module,
    model_type: str,
    hidden_size: int,
    hidden_layers: int,
    players: Iterable[int],
    min_iteration: int,
    max_iteration: int,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_count": ACTION_COUNT,
        "network_architecture": NETWORK_ARCHITECTURE,
        "model_type": model_type,
        "hidden_size": hidden_size,
        "hidden_layers": hidden_layers,
        "players": list(players),
        "min_iteration": min_iteration,
        "max_iteration": max_iteration,
        "state_dict": model.state_dict(),
    }


def load_advantage_checkpoint(path: str, device: str = "cpu") -> AdvantageNet:
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("advantage checkpoint schema version does not match")
    if checkpoint.get("feature_dim") != FEATURE_DIM:
        raise ValueError("advantage checkpoint feature dimension does not match")
    if checkpoint.get("action_count") != ACTION_COUNT:
        raise ValueError("advantage checkpoint action count does not match")
    if checkpoint.get("network_architecture") != NETWORK_ARCHITECTURE:
        raise ValueError(
            "advantage checkpoint uses an incompatible network architecture; "
            "retrain it with the current trainer"
        )
    if checkpoint.get("model_type") != "advantage":
        raise ValueError("checkpoint is not an advantage network")

    model = AdvantageNet(
        hidden_size=int(checkpoint["hidden_size"]),
        hidden_layers=int(checkpoint["hidden_layers"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model
