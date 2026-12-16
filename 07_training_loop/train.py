"""
Lesson 07 — A complete training loop, with validation.

Run me:  python 07_training_loop/train.py
"""

import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split


def make_spirals(n_per_class: int = 400, classes: int = 3, turns: float = 0.75):
    """Interleaved spiral arms, one per class. No straight line separates them."""
    points, labels = [], []
    for c in range(classes):
        r = torch.linspace(0.05, 1, n_per_class)            # distance from center
        angle = 2 * math.pi * (turns * r + c / classes)     # each arm is rotated
        angle = angle + 0.12 * torch.randn(n_per_class)     # a little noise
        points.append(torch.stack([r * angle.cos(), r * angle.sin()], dim=1))
        labels.append(torch.full((n_per_class,), c))        # int64 class ids
    return torch.cat(points), torch.cat(labels)


def train_one_epoch(model, loader, loss_fn, optimizer) -> float:
    model.train()                               # training mode (matters for dropout)
    total = 0.0
    for xb, yb in loader:
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)          # .item() so we keep a plain number
    return total / len(loader.dataset)


@torch.no_grad()                                # no gradients needed to evaluate
def accuracy(model, loader) -> float:
    model.eval()                                # evaluation mode
    correct = 0
    for xb, yb in loader:
        guesses = model(xb).argmax(dim=1)       # highest score wins
        correct += (guesses == yb).sum().item()
    return correct / len(loader.dataset)


def main() -> None:
    torch.manual_seed(0)
    train_set, val_set = random_split(TensorDataset(*make_spirals()), [960, 240])
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)

    model = nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 3),                       # 3 classes -> 3 logits, no softmax
    )
    loss_fn = nn.CrossEntropyLoss()
    # Adam adapts the step size for each parameter. It's a solid default.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    print(f"before training: accuracy {accuracy(model, val_loader):.1%} (guessing = 33%)\n")
    for epoch in range(1, 41):
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:2d}  train loss {loss:.4f}  "
                  f"val accuracy {accuracy(model, val_loader):.1%}")

    # To report probabilities, apply softmax now, AFTER training.
    x, y = val_set[0]
    with torch.no_grad():
        probs = model(x.unsqueeze(0)).softmax(dim=1).squeeze(0)
    print("\none prediction:", [f"{p:.2f}" for p in probs.tolist()], "| true class:", y.item())


if __name__ == "__main__":
    main()
