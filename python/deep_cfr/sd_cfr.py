from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import subprocess
import sys
from pathlib import Path

CHECKPOINT_NAME = re.compile(r"iteration_(\d+)\.pt$")


def _checkpoint_share(iteration: int, total: int) -> float:
    return max(iteration / total, 0.05)


def checkpoint_path(model_buffer: Path, player: int, iteration: int) -> Path:
    return model_buffer / f"player_{player}" / f"iteration_{iteration}.pt"


def sample_checkpoint(
    model_buffer: Path,
    player: int,
    rng: random.Random,
) -> Path:
    checkpoints: list[tuple[int, Path]] = []
    for path in (model_buffer / f"player_{player}").glob("iteration_*.pt"):
        match = CHECKPOINT_NAME.fullmatch(path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    if not checkpoints:
        raise FileNotFoundError(f"no SD-CFR checkpoints for player {player}")
    checkpoints.sort()
    remaining, total = 1.0, sum(t for t, _ in checkpoints)
    weights = []
    for t, _ in reversed(checkpoints):
        share = _checkpoint_share(t, total)
        weights.append(remaining * share)
        remaining *= 1 - share
        total -= t
    return rng.choices(
        [path for _, path in checkpoints],
        weights=weights[::-1],
        k=1,
    )[0]


def sample_trajectory_models(
    model_buffer: Path,
    seed: int = 0,
) -> tuple[Path, Path]:
    rng = random.Random(seed)
    return (
        sample_checkpoint(model_buffer, 0, rng),
        sample_checkpoint(model_buffer, 1, rng),
    )


def evaluate_leduc_exploitability(
    work_dir: str | Path,
    *,
    max_iteration: int | None = None,
) -> list[dict]:
    """Exact saved-policy curve, in chips/hand; no sampling or retraining."""
    root = Path(__file__).resolve().parents[2]
    work_dir = (root / work_dir).resolve()
    state = json.loads((work_dir / "reservoir_state.json").read_text())
    if state.get("game") != "leduc" or state.get("algorithm") != "sd-cfr":
        raise ValueError("evaluation requires a Leduc SD-CFR run")
    completed = int(state["last_iteration"])
    last_iteration = completed if max_iteration is None else max_iteration
    if not isinstance(last_iteration, int) or not 1 <= last_iteration <= completed:
        raise ValueError("max_iteration must select a completed iteration")
    executable = root / "bin/leduc_exploitability"
    if not executable.is_file():
        raise FileNotFoundError("build the evaluator from the repository root with: make deep")
    result = subprocess.run(
        [str(executable), str(work_dir / "model_buffer"), str(last_iteration),
         sys.executable, str(Path(__file__).with_name("advantage_prediction_server.py"))],
        input="\n".join(str(_checkpoint_share(t, t * (t + 1) // 2)) for t in range(1, last_iteration + 1)),
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return [
        {key: int(value) if key == "iteration" else float(value) for key, value in row.items()}
        for row in csv.DictReader(io.StringIO(result.stdout))
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-buffer", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    player0, player1 = sample_trajectory_models(args.model_buffer, args.seed)
    print(f"player 0: {player0}")
    print(f"player 1: {player1}")


if __name__ == "__main__":
    main()
