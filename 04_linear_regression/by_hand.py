"""
Lesson 04a — Linear regression using only tensors and autograd.

Run me:  python 04_linear_regression/by_hand.py
"""

import torch


def main() -> None:
    torch.manual_seed(0)

    # Fake data from a line we know, plus noise: y = 2x + 1.
    # Because we know the answer, we can check the model's work.
    x = torch.rand(200, 1) * 4 - 2              # 200 points from -2 to 2
    y = 2 * x + 1 + 0.3 * torch.randn(200, 1)

    # Start with a bad guess.
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    lr = 0.1

    for step in range(1, 101):
        pred = w * x + b                        # 1. predict
        loss = ((pred - y) ** 2).mean()         # 2. measure how wrong we are
        w.grad, b.grad = None, None             # 3. clear old gradients
        loss.backward()                         # 4. compute new gradients
        with torch.no_grad():                   # 5. step downhill
            w -= lr * w.grad
            b -= lr * b.grad
        if step == 1 or step % 20 == 0:
            print(f"step {step:3d}  loss={loss.item():.4f}  w={w.item():.3f}  b={b.item():.3f}")

    print(f"\nlearned: y = {w.item():.2f}x + {b.item():.2f}")
    print("truth  : y = 2.00x + 1.00")
    # The loss stops near 0.09, not 0. That's the noise (0.3 squared), which
    # no line can explain.


if __name__ == "__main__":
    main()
