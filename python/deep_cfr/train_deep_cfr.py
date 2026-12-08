from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_cfr.reservoir_memory import merge_reservoir
from deep_cfr.sd_cfr import checkpoint_path, evaluate_leduc_exploitability
from deep_cfr.training import TrainingConfig, train_advantage


def run(command, environment) -> None:
    print(" ".join(str(part) for part in command), flush=True)
    subprocess.run(command, check=True, env=environment)


def run_training(
    training_config: TrainingConfig | None = None,
    *,
    game: str = "leduc",
    work_dir: str | None = None,
    generator: str = "bin/deep_cfr_generate",
    iterations: int = 10,
    traversals: int = 10000,
    advantage_capacity: int = 40000000,
    skip_training: bool = False,
    keep_generated: bool = False,
) -> Path:
    algorithm = "sd-cfr"
    training_config = training_config or TrainingConfig()
    if game not in ("kuhn", "leduc", "poker"):
        raise ValueError("unsupported algorithm or game")
    if iterations <= 0 or traversals <= 0:
        raise ValueError("iterations and traversals must be positive")

    package_root = Path(__file__).resolve().parents[1]
    repository_root = package_root.parent
    generator = (repository_root / generator).resolve()
    default_root = "sd_cfr"
    work_dir_name = work_dir or f"data/{default_root}/{game}"
    work_dir = (repository_root / work_dir_name).resolve()
    generated_dir = work_dir / "generated"
    memory_dir = work_dir / "memory"
    model_buffer_dir = work_dir / "model_buffer"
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
        "algorithm": algorithm,
        "game": game,
        "last_iteration": 0,
        "advantage_p0_seen": 0,
        "advantage_p1_seen": 0,
    }
    if state_path.exists():
        saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        saved_algorithm = saved_state.get("algorithm", "deep-cfr")
        if saved_algorithm != algorithm:
            raise ValueError(
                f"{state_path} belongs to {saved_algorithm}, not {algorithm}"
            )
        if saved_state.get("game", game) != game:
            raise ValueError(
                f"{state_path} belongs to game {saved_state['game']}, "
                f"not {game}"
            )
        state.update(saved_state)

    last_iteration = int(state["last_iteration"])
    p0_checkpoint = checkpoint_path(model_buffer_dir, 0, last_iteration)
    p1_checkpoint = checkpoint_path(model_buffer_dir, 1, last_iteration)

    pending_iteration = state.get("pending_iteration")
    first_iteration = pending_iteration or last_iteration + 1
    for iteration in range(first_iteration, iterations + 1):
        iteration_dir = generated_dir / f"iteration_{iteration}"
        if pending_iteration != iteration:
            command = [
                str(generator), game, str(iteration_dir), str(iteration),
                str(traversals),
            ]
            if p0_checkpoint.exists() or p1_checkpoint.exists():
                command.extend([
                    sys.executable, str(server_script),
                    str(p0_checkpoint) if p0_checkpoint.exists() else "",
                    str(p1_checkpoint) if p1_checkpoint.exists() else "",
                ])
            command.append("--no-strategy")
            run(command, environment)

            for updating_player in (0, 1):
                key = f"advantage_p{updating_player}_seen"
                state[key] = merge_reservoir(
                    memory_dir / f"advantage_p{updating_player}.csv",
                    iteration_dir / f"advantage_p{updating_player}.csv",
                    advantage_capacity,
                    int(state[key]),
                    training_config.seed + iteration * 10 + updating_player,
                )
            state["pending_iteration"] = iteration
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            if not keep_generated:
                for updating_player in (0, 1):
                    (iteration_dir / f"advantage_p{updating_player}.csv").unlink()
                iteration_dir.rmdir()

        if not skip_training:
            for updating_player in (0, 1):
                output_checkpoint = checkpoint_path(model_buffer_dir, updating_player, iteration)
                if pending_iteration == iteration and output_checkpoint.exists():
                    continue
                train_advantage(
                    str(memory_dir / f"advantage_p{updating_player}.csv"),
                    str(output_checkpoint),
                    replace(
                        training_config,
                        seed=training_config.seed + iteration + updating_player,
                    ),
                    player=updating_player,
                    leduc_cards=game == "leduc",
                )
        state["last_iteration"] = iteration
        state.pop("pending_iteration", None)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        p0_checkpoint = checkpoint_path(model_buffer_dir, 0, iteration)
        p1_checkpoint = checkpoint_path(model_buffer_dir, 1, iteration)
        pending_iteration = None
        if game == "leduc" and not skip_training:
            score = evaluate_leduc_exploitability(work_dir, max_iteration=iteration)[-1]
            print(f"T={iteration} | exploitability={score['exploitability']:.6g} chips/hand | "
                  f"NashConv={score['nash_conv']:.6g}", flush=True)

    return work_dir
