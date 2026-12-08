from __future__ import annotations

import os
import copy
from dataclasses import dataclass
from pathlib import Path

for line in (Path(__file__).resolve().parents[2] / ".env").read_text().splitlines():
    if line and not line.startswith("#"):
        name, value = line.split("=", 1)
        os.environ.setdefault(name, value)


@dataclass(frozen=True)
class TrainingConfig:
    training_steps: int = int(os.environ["DEEP_CFR_TRAINING_STEPS"])
    batch_size: int = int(os.environ["DEEP_CFR_BATCH_SIZE"])
    learning_rate: float = float(os.environ["DEEP_CFR_LEARNING_RATE"])
    hidden_size: int = int(os.environ["DEEP_CFR_HIDDEN_SIZE"])
    residual_blocks: int = int(os.environ["DEEP_CFR_RESIDUAL_BLOCKS"])
    gradient_clip: float = float(os.environ["DEEP_CFR_GRADIENT_CLIP"])
    seed: int = int(os.environ["DEEP_CFR_SEED"])
    device: str = "auto"
    validation_interval: int = 100
    patience: int = 10
    min_relative_improvement: float = 0.001
    compare_baselines: bool = False

    def __post_init__(self) -> None:
        if min(
            self.training_steps,
            self.batch_size,
            self.hidden_size,
            self.residual_blocks,
            self.validation_interval,
            self.patience,
        ) <= 0:
            raise ValueError("training sizes must be positive")
        if self.learning_rate <= 0 or self.gradient_clip <= 0:
            raise ValueError("learning rate and gradient clip must be positive")
        if not 0 <= self.min_relative_improvement < 1:
            raise ValueError("relative improvement must be in [0, 1)")


def validation_baselines(data, training_indices, validation_indices):
    # One weighted sum and weight per legal action, fitted only on training rows.
    table = {}
    for i in training_indices:
        key = tuple(data.features[i])
        if key not in table:
            table[key] = [[0.0, 0.0] for _ in data.targets[i]]
        for action, (total, weight) in enumerate(table[key]):
            w = data.weights[i] * data.legal_masks[i][action]
            table[key][action] = [total + w * data.targets[i][action], weight + w]

    zero_error = mean_error = total_weight = 0.0
    seen = 0
    for i in validation_indices:
        stats = table.get(tuple(data.features[i]))
        seen += stats is not None
        for action, target in enumerate(data.targets[i]):
            w = data.weights[i] * data.legal_masks[i][action]
            total, weight = stats[action] if stats is not None else (0, 0)
            prediction = total / weight if weight else 0.0
            zero_error += w * target ** 2
            mean_error += w * (prediction - target) ** 2
            total_weight += w
    if total_weight <= 0:
        raise ValueError("validation set has no positive legal-action weight")
    return zero_error / total_weight, mean_error / total_weight, seen


def _load_split(input_path, player):
    import torch
    from torch.utils.data import TensorDataset, random_split
    from deep_cfr.sample_data import load_samples, validate_legal_targets

    data = load_samples(input_path, player=player)
    validate_legal_targets(data)
    tensors = data.to_tensors()
    dataset = TensorDataset(
        tensors["features"],
        tensors["legal_masks"],
        tensors["targets"],
        tensors["weights"],
    )
    if len(dataset) < 2:
        raise ValueError("training/validation split requires at least two samples")
    validation_size = max(1, round(len(dataset) * 0.2))
    training_set, validation_set = random_split(
        dataset, [len(dataset) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(0),
    )
    return data, training_set, validation_set


def _evaluate(model, loader, device, include_zero=False):
    import torch

    numerator = denominator = zero_numerator = 0.0
    with torch.no_grad():
        for features, masks, targets, weights in loader:
            features, masks, targets, weights = (
                tensor.to(device) for tensor in (features, masks, targets, weights)
            )
            weighted_mask = masks * weights.unsqueeze(1)
            numerator += float(((model(features) - targets).square() * weighted_mask).sum())
            if include_zero:
                zero_numerator += float((targets.square() * weighted_mask).sum())
            denominator += float(weighted_mask.sum())
    if denominator <= 0:
        raise ValueError("evaluation set has no positive legal-action weight")
    mse = numerator / denominator
    return (mse, zero_numerator / denominator) if include_zero else mse


def evaluate_checkpoint(checkpoint, reservoir_csv, *, player, batch_size=10000, device="cpu"):
    from torch.utils.data import DataLoader
    from deep_cfr.neural_networks import load_advantage_checkpoint

    model = load_advantage_checkpoint(checkpoint, device, player=player)
    data, training, validation = _load_split(reservoir_csv, player)
    network = _evaluate(model, DataLoader(validation, batch_size=batch_size), device)
    zero, mean, seen = validation_baselines(data, training.indices, validation.indices)
    return {"network_mse": network, "zero_mse": zero, "infoset_mean_mse": mean,
            "seen_validation_rows": seen, "validation_rows": len(validation)}


def train_advantage(
    input_path: str,
    output_path: str,
    config: TrainingConfig,
    player: int | None = None,
    loss_plot_path: str = "",
    *,
    leduc_cards: bool = False,
) -> tuple[float, Path]:
    import matplotlib
    import torch
    from torch.utils.data import DataLoader

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from deep_cfr.neural_networks import (
        AdvantageNet,
        checkpoint_payload,
    )

    if player not in (0, 1):
        raise ValueError("player must be 0 or 1")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if config.device == "auto" else torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select a GPU kernel with CUDA-enabled PyTorch or use device='cpu'")
    print(f"Training device: {device}")
    torch.manual_seed(config.seed)
    data, training_set, validation_set = _load_split(input_path, player)
    loader = DataLoader(training_set, batch_size=config.batch_size, shuffle=True)
    evaluation_loaders = [
        DataLoader(subset, batch_size=config.batch_size)
        for subset in (training_set, validation_set)
    ]
    model = AdvantageNet(config.hidden_size, config.residual_blocks, leduc_cards=leduc_cards).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history = []
    best_loss = float("inf")
    significant_best = float("inf")
    stale_checks = 0
    best_state = None
    zero_mse = None
    run_label = f"iteration {max(data.iterations)} P{player}"

    batches = iter(loader)
    model.train()
    for step in range(1, config.training_steps + 1):
        try:
            features, legal_mask, targets, weights = next(batches)
        except StopIteration:
            batches = iter(loader)
            features, legal_mask, targets, weights = next(batches)

        features, legal_mask, targets, weights = (
            tensor.to(device) for tensor in (features, legal_mask, targets, weights)
        )
        predictions = model(features)
        normalized_weights = weights / weights.mean().clamp_min(1e-8)
        weighted_mask = legal_mask * normalized_weights.unsqueeze(1)
        loss = ((predictions - targets).square() * weighted_mask).sum() / weighted_mask.sum().clamp_min(1.0)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        if step % config.validation_interval == 0 or step == config.training_steps:
            model.eval()
            training_loss = _evaluate(model, evaluation_loaders[0], device)
            result = _evaluate(model, evaluation_loaders[1], device, include_zero=zero_mse is None)
            if zero_mse is None:
                validation_loss, zero_mse = result
            else:
                validation_loss = result
            if not all(torch.isfinite(torch.tensor(value)) for value in (training_loss, validation_loss)):
                raise RuntimeError("training produced a non-finite loss")
            history.append((step, training_loss, validation_loss))
            improvement = f"{1 - validation_loss / zero_mse:.1%}" if zero_mse else "n/a"
            print(f"{run_label} | step {step}: train MSE={training_loss:.6g} "
                  f"validation MSE={validation_loss:.6g} "
                  f"improvement vs zero={improvement}")
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = copy.deepcopy(model.state_dict())
            if validation_loss < significant_best * (1 - config.min_relative_improvement):
                significant_best = validation_loss
                stale_checks = 0
            else:
                stale_checks += 1
            if stale_checks >= config.patience:
                print(f"{run_label} | Early stopping at step {step}; best validation loss={best_loss:.6g}")
                break
            model.train()

    model.load_state_dict(best_state)
    model.cpu()
    if config.compare_baselines:
        zero_mse, mean_mse, seen = validation_baselines(
            data, training_set.indices, validation_set.indices,
        )
        print(f"P{player} validation MSE: zero={zero_mse:.6g}, infoset mean={mean_mse:.6g}, "
              f"best network={best_loss:.6g}. Seen infosets: {seen}/{len(validation_set)} validation rows.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model,
            "advantage",
            config.hidden_size,
            config.residual_blocks,
            [player] if player is not None else [0, 1],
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
    steps, training_losses, validation_losses = zip(*history)
    axis.plot(steps, training_losses, label="Training")
    axis.plot(steps, validation_losses, label="Validation")
    if config.compare_baselines:
        axis.axhline(zero_mse, linestyle=":", color="gray", label="Validation: zero")
        axis.axhline(mean_mse, linestyle="--", color="green", label="Validation: infoset mean")
    axis.legend()
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Loss")
    axis.set_title("Advantage Network Training Loss")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(plot_output, dpi=150)
    plt.close(figure)
    return best_loss, plot_output
