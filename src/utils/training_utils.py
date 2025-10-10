"""src/utils/training_utils.py
Utility functions for model training and evaluation.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


def make_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> optim.Optimizer:
    """Create an AdamW optimizer for a model.

    Filters out frozen parameters (those with `requires_grad=False`)
    and initializes an AdamW optimizer for the remaining ones.

    Args:
        model (nn.Module): The model containing parameters to optimize.
        lr (float): Learning rate.
        weight_decay (float): L2 regularization factor.

    Returns:
        torch.optim.Optimizer: Configured AdamW optimizer instance.
    """
    return optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    clip_norm: float,
    max_steps_per_epoch: int | None = None,
) -> tuple[float, float]:
    """Train a model for one epoch.

    Iterates over one full epoch of training data, computes loss and accuracy,
    applies gradient clipping, and updates model weights.

    Args:
        model (nn.Module): The model to train.
        loader (torch.utils.data.DataLoader): DataLoader providing training batches.
        device (torch.device): Computation device (`"cpu"` or `"cuda"`).
        optimizer (torch.optim.Optimizer): Optimizer for model parameters.
        criterion (nn.Module): Loss function (e.g., CrossEntropyLoss).
        clip_norm (float): Maximum gradient norm for clipping.
        max_steps_per_epoch (int | None, optional): Maximum number of steps to run in one epoch.
            Useful for debugging or quick experiments. Defaults to None.

    Returns:
        tuple[float, float]:
            - `avg_loss` (float): Mean training loss across all batches.
            - `avg_acc` (float): Mean training accuracy across all batches.
    """
    model.train()
    total_loss = total_correct = total_samples = 0
    steps = 0

    for imgs, _, targets in tqdm(loader, desc="Training", leave=False):
        imgs, targets = imgs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        outputs = model(imgs)
        loss = criterion(outputs, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_correct += (outputs.argmax(1) == targets).sum().item()
        total_samples += bs
        steps += 1

        if max_steps_per_epoch and steps >= max_steps_per_epoch:
            break

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    max_steps_per_epoch: int | None = None,
) -> tuple[float, float]:
    """Evaluate a model on a validation or test dataset.

    Runs a forward-only pass (no gradient computation) to compute
    average loss and accuracy over the dataset.

    Args:
        model (nn.Module): Model to evaluate.
        loader (torch.utils.data.DataLoader): DataLoader providing validation/test batches.
        device (torch.device): Computation device (`"cpu"` or `"cuda"`).
        criterion (nn.Module): Loss function (e.g., CrossEntropyLoss).
        max_steps_per_epoch (int | None, optional): Maximum number of batches to evaluate.
            Defaults to None.

    Returns:
        tuple[float, float]:
            - `avg_loss` (float): Mean loss over the evaluation set.
            - `avg_acc` (float): Mean accuracy over the evaluation set.
    """
    model.eval()
    total_loss = total_correct = total_samples = 0
    steps = 0

    for imgs, _, targets in tqdm(loader, desc="Evaluating", leave=False):
        imgs, targets = imgs.to(device), targets.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, targets)

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_correct += (outputs.argmax(1) == targets).sum().item()
        total_samples += bs
        steps += 1

        if max_steps_per_epoch and steps >= max_steps_per_epoch:
            break

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc
