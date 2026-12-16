"""
Lesson 09a — Save a model, load it back, and resume training.

Run me:  python 09_saving_and_devices/checkpoint.py
"""

import tempfile
from pathlib import Path

import torch
from torch import nn


def make_model() -> nn.Module:
    return nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))


def train(model, optimizer, x, y, steps: int) -> float:
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(256, 4)
    y = (x ** 2).sum(dim=1, keepdim=True)

    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    print(f"loss after 100 steps: {train(model, optimizer, x, y, 100):.4f}")

    # A temporary folder cleans itself up. In a real project, use a real path.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checkpoint.pt"
        torch.save({"step": 100,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict()}, path)
        print(f"saved {path.name} ({path.stat().st_size / 1024:.1f} KB)")
        ckpt = torch.load(path, weights_only=True)

    # Rebuild from nothing. A fresh model has different random weights...
    restored = make_model()
    with torch.no_grad():
        print("same answers before loading?", torch.allclose(model(x), restored(x)))
        # ...until we load the saved ones.
        restored.load_state_dict(ckpt["model"])
        print("same answers after loading? ", torch.allclose(model(x), restored(x)))

    # Restoring the optimizer too lets training continue as if it never stopped.
    restored_opt = torch.optim.Adam(restored.parameters(), lr=0.01)
    restored_opt.load_state_dict(ckpt["optimizer"])
    a = train(model, optimizer, x, y, 100)
    b = train(restored, restored_opt, x, y, 100)
    print(f"\nafter {ckpt['step']} more steps: original {a:.4f}, resumed {b:.4f}")


if __name__ == "__main__":
    main()
