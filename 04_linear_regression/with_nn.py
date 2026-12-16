"""
Lesson 04b — The same linear regression, the way PyTorch code usually looks.

Compare this line by line with by_hand.py.

Run me:  python 04_linear_regression/with_nn.py
"""

import torch
from torch import nn


def main() -> None:
    torch.manual_seed(0)
    x = torch.rand(200, 1) * 4 - 2
    y = 2 * x + 1 + 0.3 * torch.randn(200, 1)

    model = nn.Linear(1, 1)                     # holds w and b for us
    loss_fn = nn.MSELoss()                      # mean squared error
    # The optimizer is told which numbers it is allowed to change.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for step in range(1, 101):
        pred = model(x)                         # 1. predict
        loss = loss_fn(pred, y)                 # 2. measure how wrong we are
        optimizer.zero_grad()                   # 3. clear old gradients
        loss.backward()                         # 4. compute new gradients
        optimizer.step()                        # 5. step downhill
        if step == 1 or step % 20 == 0:
            print(f"step {step:3d}  loss={loss.item():.4f}")

    print(f"\nlearned: y = {model.weight.item():.2f}x + {model.bias.item():.2f}")
    print("truth  : y = 2.00x + 1.00")


if __name__ == "__main__":
    main()
