"""
Lesson 05 — nn.Module, and why networks need nonlinearities.

Run me:  python 05_nn_modules/modules.py
"""

import torch
from torch import nn


class TinyNet(nn.Module):
    """2 inputs -> hidden layer -> 1 output, with an optional ReLU."""

    def __init__(self, hidden: int = 8, use_relu: bool = True):
        super().__init__()                      # always call this first
        # Layers assigned to `self` are registered automatically, which is how
        # model.parameters() finds them.
        self.layer1 = nn.Linear(2, hidden)
        self.act = nn.ReLU() if use_relu else nn.Identity()  # Identity = do nothing
        self.layer2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)                      # (N, 2)      -> (N, hidden)
        x = self.act(x)                         # shape unchanged
        return self.layer2(x)                   # (N, hidden) -> (N, 1)


def train_xor(use_relu: bool) -> torch.Tensor:
    torch.manual_seed(0)
    # XOR: the answer is 1 when exactly one input is 1.
    x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([[0.], [1.], [1.], [0.]])

    model = TinyNet(use_relu=use_relu)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()
    for _ in range(500):
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():                       # just predicting, no training
        return model(x).squeeze(1)


def main() -> None:
    model = TinyNet()
    print(model)
    print("\nparameters:")
    for name, p in model.named_parameters():
        print(f"  {name:15s} {str(tuple(p.shape)):8s} = {p.numel()} numbers")
    print("  total:", sum(p.numel() for p in model.parameters()))

    # For simple "one layer after another" models, nn.Sequential is shorter.
    same_thing = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
    print("  nn.Sequential version:", sum(p.numel() for p in same_thing.parameters()))

    print("\nXOR, correct answers : 0, 1, 1, 0")
    for use_relu in (False, True):
        out = ", ".join(f"{v:.2f}" for v in train_xor(use_relu).tolist())
        print(f"  {'with' if use_relu else 'without'} ReLU: {out}")
    print("\nWithout ReLU the best it can do is answer 0.5 to everything.")


if __name__ == "__main__":
    main()
