from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from deep_cfr.sample_data import load_samples, validate_legal_targets
from deep_cfr.neural_networks import AdvantageNet, checkpoint_payload

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

DEFAULT_INPUT = os.environ["DEEP_CFR_ADVANTAGE_INPUT"]
DEFAULT_OUTPUT = os.environ["DEEP_CFR_ADVANTAGE_OUTPUT"]
DEFAULT_PLAYER = int(os.environ["DEEP_CFR_ADVANTAGE_PLAYER"])
DEFAULT_EPOCHS = int(os.environ["DEEP_CFR_ADVANTAGE_EPOCHS"])
DEFAULT_BATCH_SIZE = int(os.environ["DEEP_CFR_ADVANTAGE_BATCH_SIZE"])
DEFAULT_LEARNING_RATE = float(os.environ["DEEP_CFR_ADVANTAGE_LEARNING_RATE"])
DEFAULT_HIDDEN_SIZE = int(os.environ["DEEP_CFR_ADVANTAGE_HIDDEN_SIZE"])
DEFAULT_HIDDEN_LAYERS = int(os.environ["DEEP_CFR_ADVANTAGE_HIDDEN_LAYERS"])
DEFAULT_SEED = int(os.environ["DEEP_CFR_ADVANTAGE_SEED"])
DEFAULT_LOSS_PLOT = os.environ["DEEP_CFR_ADVANTAGE_LOSS_PLOT"]


def train_advantage(
    input_path: str = DEFAULT_INPUT,
    output_path: str = DEFAULT_OUTPUT,
    updating_player: int = DEFAULT_PLAYER,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    hidden_layers: int = DEFAULT_HIDDEN_LAYERS,
    seed: int = DEFAULT_SEED,
    loss_plot_path: str = DEFAULT_LOSS_PLOT,
) -> float:
    torch.manual_seed(seed)
    data = load_samples(input_path, player=updating_player)
    validate_legal_targets(data)
    tensors = data.to_tensors()
    dataset = TensorDataset(
        tensors["features"],
        tensors["legal_masks"],
        tensors["targets"],
        tensors["weights"],
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = AdvantageNet(hidden_size=hidden_size, hidden_layers=hidden_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    final_loss = float("nan")
    epoch_losses: list[float] = []

    model.train()
    for _ in range(epochs):
        epoch_loss_sum = 0.0
        for features, legal_mask, targets, weights in loader:
            predictions = model(features)
            normalized_weights = weights / weights.mean().clamp_min(1e-8)
            weighted_mask = legal_mask * normalized_weights.unsqueeze(1)
            squared_error = (predictions - targets).square()
            loss = (squared_error * weighted_mask).sum() / weighted_mask.sum().clamp_min(1.0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
            epoch_loss_sum += final_loss * features.shape[0]

        final_loss = epoch_loss_sum / len(dataset)
        epoch_losses.append(final_loss)

    if not torch.isfinite(torch.tensor(final_loss)):
        raise RuntimeError("advantage training produced a non-finite loss")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model,
            "advantage",
            hidden_size,
            hidden_layers,
            [updating_player],
            min(data.iterations),
            max(data.iterations),
        ),
        output,
    )

    plot_output = (
        Path(loss_plot_path)
        if loss_plot_path
        else output.with_name(f"{output.stem}_loss.png")
    )
    plot_output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot(range(1, epochs + 1), epoch_losses)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title(f"Player {updating_player} Advantage Network Training Loss")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(plot_output, dpi=150)
    plt.close(figure)

    return final_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)  # Advantage-sample CSV from C++.
    parser.add_argument("--output", default=DEFAULT_OUTPUT)  # Destination .pt checkpoint.
    parser.add_argument("--player", type=int, choices=(0, 1), default=DEFAULT_PLAYER)  # Owner.
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)  # Full passes over memory.
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)  # Samples per step.
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)  # Adam rate.
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)  # Branch/trunk width.
    parser.add_argument("--hidden-layers", type=int, default=DEFAULT_HIDDEN_LAYERS)  # Residual blocks.
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)  # Initialization/shuffle seed.
    parser.add_argument("--loss-plot", default=DEFAULT_LOSS_PLOT)  # PNG path; defaults by checkpoint.
    args = parser.parse_args()

    loss = train_advantage(
        args.input,
        args.output,
        args.player,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.hidden_size,
        args.hidden_layers,
        args.seed,
        args.loss_plot,
    )
    print(f"final advantage loss: {loss:.8g}")
    plot_path = (
        Path(args.loss_plot)
        if args.loss_plot
        else Path(args.output).with_name(f"{Path(args.output).stem}_loss.png")
    )
    print(f"advantage loss graph: {plot_path}")


if __name__ == "__main__":
    main()
