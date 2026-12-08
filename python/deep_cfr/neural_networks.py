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
    PRIVATE_CARD_FEATURE_DIM,
    BOARD_PRESENCE_FEATURE_DIM,
    SCHEMA_VERSION,
)

NETWORK_ARCHITECTURE = "structured_card_betting_v2"
LEDUC_ARCHITECTURE = "leduc_rank_pair_v1"
CARD_FEATURE_DIM = CARD_FEATURE_END - CARD_FEATURE_START


class _ResidualBlock(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(values) + values)


def _branch(input_size: int, hidden_size: int, layer_count: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(input_size, hidden_size), nn.ReLU()]
    for _ in range(layer_count - 1):
        layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
    return nn.Sequential(*layers)


class _StructuredDeepCfrNetwork(nn.Module):
    def __init__(
        self,
        hidden_size: int = 256,
        residual_blocks: int = 2,
        leduc_cards: bool = False,
    ) -> None:
        super().__init__()
        self.leduc_cards = leduc_cards
        self.card_branch = _branch(7 if leduc_cards else CARD_FEATURE_DIM, hidden_size, 3)
        self.betting_branch = _branch(BETTING_FEATURE_DIM, hidden_size, 2)
        self.combined_input = nn.Linear(
            CONTEXT_FEATURE_DIM + 2 * hidden_size,
            hidden_size,
        )
        self.combined_blocks = nn.ModuleList(
            [_ResidualBlock(hidden_size) for _ in range(residual_blocks)]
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
        if self.leduc_cards:
            # Leduc card IDs 0..5 are consecutive pairs of the same rank.
            board = PRIVATE_CARD_FEATURE_DIM + BOARD_PRESENCE_FEATURE_DIM
            private_rank = card_features[:, :6].reshape(-1, 3, 2).sum(-1)
            public_rank = card_features[:, board:board + 6].reshape(-1, 3, 2).sum(-1)
            pair = (private_rank * public_rank).sum(1, keepdim=True)
            card_features = torch.cat((private_rank, public_rank, pair), dim=1)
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


def checkpoint_payload(
    model: nn.Module,
    model_type: str,
    hidden_size: int,
    residual_blocks: int,
    players: Iterable[int],
    min_iteration: int,
    max_iteration: int,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "feature_dim": FEATURE_DIM,
        "action_count": ACTION_COUNT,
        "network_architecture": LEDUC_ARCHITECTURE if model.leduc_cards else NETWORK_ARCHITECTURE,
        "model_type": model_type,
        "hidden_size": hidden_size,
        "residual_blocks": residual_blocks,
        "players": list(players),
        "min_iteration": min_iteration,
        "max_iteration": max_iteration,
        "state_dict": model.state_dict(),
    }


def load_advantage_checkpoint(path: str, device: str = "cpu", *, player=None) -> AdvantageNet:
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("advantage checkpoint schema version does not match")
    if checkpoint.get("feature_dim") != FEATURE_DIM:
        raise ValueError("advantage checkpoint feature dimension does not match")
    if checkpoint.get("action_count") != ACTION_COUNT:
        raise ValueError("advantage checkpoint action count does not match")
    architecture = checkpoint.get("network_architecture")
    if architecture not in (NETWORK_ARCHITECTURE, LEDUC_ARCHITECTURE):
        raise ValueError(
            "advantage checkpoint uses an incompatible network architecture; "
            "retrain it with the current trainer"
        )
    if checkpoint.get("model_type") != "advantage":
        raise ValueError("checkpoint is not an advantage network")
    if player is not None and player not in checkpoint["players"]:
        raise ValueError("checkpoint does not belong to the selected player")

    model = AdvantageNet(
        hidden_size=int(checkpoint["hidden_size"]),
        residual_blocks=int(checkpoint["residual_blocks"]),
        leduc_cards=architecture == LEDUC_ARCHITECTURE,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model
