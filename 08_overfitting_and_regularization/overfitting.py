"""
Lesson 08 — Cause overfitting on purpose, then fight it.

Run me:  python 08_overfitting_and_regularization/overfitting.py
"""

import copy

import torch
from torch import nn


def make_data(n: int, seed: int):
    """Label depends on 2 of 20 features. The other 18 are pure distraction."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 20, generator=g)
    noise = 0.5 * torch.randn(n, generator=g)
    y = (x[:, 0] + x[:, 1] + noise > 0).long()
    return x, y


def make_model(dropout: float) -> nn.Module:
    # Far too big for 60 examples, which makes memorizing easy.
    return nn.Sequential(
        nn.Linear(20, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 2),
    )


def run(name: str, dropout: float, weight_decay: float, n_train: int = 60) -> None:
    torch.manual_seed(0)
    x_train, y_train = make_data(n_train, seed=1)
    x_val, y_val = make_data(2000, seed=2)

    model = make_model(dropout)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    best_loss, best_epoch, best_state = float("inf"), 0, None

    print(f"\n--- {name} ---")
    for epoch in range(1, 201):
        model.train()                           # dropout ON
        loss = loss_fn(model(x_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()                            # dropout OFF
        with torch.no_grad():
            train_loss = loss_fn(model(x_train), y_train).item()
            val_loss = loss_fn(model(x_val), y_val).item()

        # Early stopping: remember the best version we've seen. deepcopy is
        # needed because training keeps changing the live weights.
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch in (1, 10, 25, 50, 100, 200):
            print(f"  epoch {epoch:3d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}")

    def val_accuracy() -> float:
        with torch.no_grad():
            return (model(x_val).argmax(dim=1) == y_val).float().mean().item()

    final = val_accuracy()
    model.load_state_dict(best_state)           # rewind to the best epoch
    print(f"  best val loss {best_loss:.3f} at epoch {best_epoch}")
    print(f"  val accuracy: best epoch {val_accuracy():.1%}, final epoch {final:.1%}")


def main() -> None:
    run("no regularization", dropout=0.0, weight_decay=0.0)
    run("dropout + weight decay", dropout=0.5, weight_decay=0.1)
    print("\nWatch the val loss column: it falls, then climbs while train loss")
    print("heads for zero. Regularization delays the climb and reaches a slightly lower")
    print("low point, but doesn't prevent it. Early stopping keeps that low point.")
    print("\nAccuracy hardly moves, though. The overfit model isn't wrong much more")
    print("often; it's far too CONFIDENT when it is wrong, and loss punishes that.")
    print("To raise accuracy here, you'd need more data (see exercise 1).")


if __name__ == "__main__":
    main()
