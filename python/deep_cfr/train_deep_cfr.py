from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_cfr.reservoir_memory import merge_reservoir


def run(command, environment) -> None:
    print(" ".join(str(part) for part in command), flush=True)
    subprocess.run(command, check=True, env=environment)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", default="bin/deep_cfr_generate")  # C++ generator path.
    parser.add_argument("--game", choices=("kuhn", "leduc", "poker"), default="kuhn")  # Rules.
    parser.add_argument("--work-dir")  # Defaults to data/deep_cfr/<game>.
    parser.add_argument("--iterations", type=int, default=10)  # Target outer Deep CFR iteration.
    parser.add_argument("--traversals", type=int, default=1000)  # Traversals per player/iteration.
    parser.add_argument("--advantage-capacity", type=int, default=100000)  # Per-player memory limit.
    parser.add_argument("--strategy-capacity", type=int, default=200000)  # Shared policy memory limit.
    parser.add_argument("--epochs", type=int, default=50)  # Training epochs after each iteration.
    parser.add_argument("--batch-size", type=int, default=256)  # Trainer minibatch size.
    parser.add_argument("--seed", type=int, default=0)  # Reservoir and network seed base.
    parser.add_argument("--skip-training", action="store_true")  # Generate uniform-policy data only.
    args = parser.parse_args()

    if args.iterations <= 0 or args.traversals <= 0:
        parser.error("iterations and traversals must be positive")

    package_root = Path(__file__).resolve().parents[1]
    repository_root = package_root.parent
    generator = (repository_root / args.generator).resolve()
    work_dir_name = args.work_dir or f"data/deep_cfr/{args.game}"
    work_dir = (repository_root / work_dir_name).resolve()
    generated_dir = work_dir / "generated"
    memory_dir = work_dir / "memory"
    checkpoint_dir = work_dir / "checkpoints"
    state_path = work_dir / "reservoir_state.json"
    server_script = Path(__file__).resolve().with_name(
        "advantage_prediction_server.py"
    )

    environment = os.environ.copy()
    existing_python_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(package_root) + (
        os.pathsep + existing_python_path if existing_python_path else ""
    )

    state = {
        "game": args.game,
        "last_iteration": 0,
        "advantage_p0_seen": 0,
        "advantage_p1_seen": 0,
        "strategy_seen": 0,
    }
    if state_path.exists():
        saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        if saved_state.get("game", args.game) != args.game:
            raise ValueError(
                f"{state_path} belongs to game {saved_state['game']}, "
                f"not {args.game}"
            )
        state.update(saved_state)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    p0_checkpoint = checkpoint_dir / "advantage_p0.pt"
    p1_checkpoint = checkpoint_dir / "advantage_p1.pt"

    first_iteration = int(state["last_iteration"]) + 1
    for iteration in range(first_iteration, args.iterations + 1):
        iteration_dir = generated_dir / f"iteration_{iteration}"
        command = [
            str(generator),
            args.game,
            str(iteration_dir),
            str(iteration),
            str(args.traversals),
        ]
        if p0_checkpoint.exists() or p1_checkpoint.exists():
            command.extend(
                [
                    sys.executable,
                    str(server_script),
                    str(p0_checkpoint) if p0_checkpoint.exists() else "",
                    str(p1_checkpoint) if p1_checkpoint.exists() else "",
                ]
            )
        run(command, environment)

        for updating_player in (0, 1):
            key = f"advantage_p{updating_player}_seen"
            state[key] = merge_reservoir(
                memory_dir / f"advantage_p{updating_player}.csv",
                iteration_dir / f"advantage_p{updating_player}.csv",
                args.advantage_capacity,
                int(state[key]),
                args.seed + iteration * 10 + updating_player,
            )
        state["strategy_seen"] = merge_reservoir(
            memory_dir / "strategy.csv",
            iteration_dir / "strategy.csv",
            args.strategy_capacity,
            int(state["strategy_seen"]),
            args.seed + iteration * 10 + 2,
        )
        state["last_iteration"] = iteration
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

        if args.skip_training:
            continue
        for updating_player, checkpoint in ((0, p0_checkpoint), (1, p1_checkpoint)):
            run(
                [
                    sys.executable,
                    "-m",
                    "deep_cfr.train_advantage",
                    "--input",
                    str(memory_dir / f"advantage_p{updating_player}.csv"),
                    "--output",
                    str(checkpoint),
                    "--player",
                    str(updating_player),
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    str(args.batch_size),
                    "--seed",
                    str(args.seed + iteration + updating_player),
                ],
                environment,
            )

    if not args.skip_training:
        run(
            [
                sys.executable,
                "-m",
                "deep_cfr.train_strategy",
                "--input",
                str(memory_dir / "strategy.csv"),
                "--output",
                str(checkpoint_dir / "average_strategy.pt"),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--seed",
                str(args.seed),
            ],
            environment,
        )


if __name__ == "__main__":
    main()
