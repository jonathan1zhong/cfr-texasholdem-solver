from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

from deep_cfr import ACTION_COUNT, FEATURE_DIM, SCHEMA_VERSION


@dataclass
class SampleData:
    features: List[List[float]]
    legal_masks: List[List[float]]
    targets: List[List[float]]
    weights: List[float]
    players: List[int]
    iterations: List[int]

    def __len__(self) -> int:
        return len(self.features)

    def to_tensors(self):
        import torch

        return {
            "features": torch.tensor(self.features, dtype=torch.float32),
            "legal_masks": torch.tensor(self.legal_masks, dtype=torch.float32),
            "targets": torch.tensor(self.targets, dtype=torch.float32),
            "weights": torch.tensor(self.weights, dtype=torch.float32),
            "players": torch.tensor(self.players, dtype=torch.long),
            "iterations": torch.tensor(self.iterations, dtype=torch.long),
        }


def expected_header() -> List[str]:
    return (
        ["schema_version", "iteration", "player", "weight"]
        + [f"feature_{index}" for index in range(FEATURE_DIM)]
        + [f"mask_{index}" for index in range(ACTION_COUNT)]
        + [f"target_{index}" for index in range(ACTION_COUNT)]
    )


def load_samples(path: str | Path, player: int | None = None) -> SampleData:
    sample_path = Path(path)
    features: List[List[float]] = []
    legal_masks: List[List[float]] = []
    targets: List[List[float]] = []
    weights: List[float] = []
    players: List[int] = []
    iterations: List[int] = []

    with sample_path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header != expected_header():
            raise ValueError(f"unexpected Deep CFR schema in {sample_path}")

        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"{sample_path}:{line_number} has {len(row)} columns; "
                    f"expected {len(header)}"
                )
            if int(row[0]) != SCHEMA_VERSION:
                raise ValueError(
                    f"{sample_path}:{line_number} has unsupported schema {row[0]}"
                )

            row_player = int(row[2])
            if player is not None and row_player != player:
                continue

            feature_start = 4
            mask_start = feature_start + FEATURE_DIM
            target_start = mask_start + ACTION_COUNT
            features.append([float(value) for value in row[feature_start:mask_start]])
            legal_masks.append([float(value) for value in row[mask_start:target_start]])
            targets.append([float(value) for value in row[target_start:]])
            weights.append(float(row[3]))
            players.append(row_player)
            iterations.append(int(row[1]))

    if not features:
        raise ValueError(f"no matching samples in {sample_path}")

    return SampleData(
        features=features,
        legal_masks=legal_masks,
        targets=targets,
        weights=weights,
        players=players,
        iterations=iterations,
    )


def validate_legal_targets(data: SampleData, tolerance: float = 1e-6) -> None:
    for row_index, (mask, targets) in enumerate(
        zip(data.legal_masks, data.targets)
    ):
        for action_index, (is_legal, target) in enumerate(zip(mask, targets)):
            if is_legal == 0.0 and abs(target) > tolerance:
                raise ValueError(
                    f"row {row_index} has nonzero target for illegal action "
                    f"{action_index}"
                )
