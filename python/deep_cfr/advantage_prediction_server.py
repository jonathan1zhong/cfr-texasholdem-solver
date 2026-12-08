from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_cfr import ACTION_COUNT, FEATURE_DIM


def load_models(checkpoints: Dict[int, str]):
    if not any(checkpoints.values()):
        return {0: None, 1: None}

    from deep_cfr.neural_networks import load_advantage_checkpoint

    return {
        player: load_advantage_checkpoint(path, player=player) if path else None
        for player, path in checkpoints.items()
    }


def predict(model, features):
    if model is None:
        return [0.0] * ACTION_COUNT

    import torch

    with torch.no_grad():
        tensor = torch.tensor([features], dtype=torch.float32)
        values = model(tensor)[0].tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("model returned non-finite advantages")
    return values


def serve(models) -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if line == "QUIT":
            return
        try:
            fields = line.split()
            if len(fields) < 3 or fields[0] != "ADV":
                raise ValueError("expected ADV request")
            acting_player = int(fields[1])
            feature_dim = int(fields[2])
            if acting_player not in (0, 1):
                raise ValueError("player must be 0 or 1")
            if feature_dim != FEATURE_DIM:
                raise ValueError("feature dimension mismatch")
            if len(fields) != 3 + FEATURE_DIM:
                raise ValueError("wrong feature count")
            features = [float(value) for value in fields[3:]]
            advantages = predict(models[acting_player], features)
            print("OK " + " ".join(f"{value:.9g}" for value in advantages), flush=True)
        except Exception as error:
            print(f"ERR {error}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-p0", default="")  # Player 0 advantage checkpoint.
    parser.add_argument("--checkpoint-p1", default="")  # Player 1 advantage checkpoint.
    args = parser.parse_args()
    models = load_models({0: args.checkpoint_p0, 1: args.checkpoint_p1})
    serve(models)


if __name__ == "__main__":
    main()
