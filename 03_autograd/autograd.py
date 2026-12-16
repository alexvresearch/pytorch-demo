"""
Lesson 03 — Autograd: derivatives without the calculus homework.

Run me:  python 03_autograd/autograd.py
"""

import torch


def section(title: str) -> None:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


def main() -> None:
    section("1. gradients of a tiny model")
    # One example: input 2, target 10. Our model is pred = w * x + b.
    x, y = torch.tensor(2.0), torch.tensor(10.0)
    w = torch.tensor(3.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)

    pred = w * x + b                # 3*2 + 1 = 7
    loss = (pred - y) ** 2          # (7 - 10)^2 = 9
    loss.backward()

    # By hand:  dloss/dw = 2 * (pred - y) * x = 2 * -3 * 2 = -12
    #           dloss/db = 2 * (pred - y)     = 2 * -3     = -6
    print(f"loss = {loss.item()}")
    print(f"dloss/dw: autograd = {w.grad.item()}, by hand = {2 * (7 - 10) * 2}")
    print(f"dloss/db: autograd = {b.grad.item()}, by hand = {2 * (7 - 10)}")
    # Both are negative: raising w or b would LOWER the loss. That is exactly
    # the information training needs.

    section("2. the classic bug: gradients accumulate")
    v = torch.tensor(1.0, requires_grad=True)
    for i in range(3):
        (v * 2).backward()          # the true gradient is always 2
        print(f"  without reset, call {i + 1}: grad = {v.grad.item()}")
    for i in range(3):
        v.grad = None               # reset first
        (v * 2).backward()
        print(f"  with reset,    call {i + 1}: grad = {v.grad.item()}")

    section("3. gradient descent")
    # Find the x that minimizes (x - 3)^2. The answer is obviously 3, but
    # pretend we don't know. We just keep stepping downhill.
    x = torch.tensor(0.0, requires_grad=True)
    lr = 0.1                        # learning rate: how big each step is
    for step in range(1, 31):
        loss = (x - 3) ** 2
        x.grad = None               # 1. clear the old gradient
        loss.backward()             # 2. compute the new one
        with torch.no_grad():       # 3. update without recording it
            x -= lr * x.grad        #    minus, because we go DOWNhill
        if step in (1, 5, 10, 20, 30):
            print(f"  step {step:2d}: x = {x.item():.4f}  loss = {loss.item():.5f}")

    print("\nThose three steps inside the loop train every neural network there is.")


if __name__ == "__main__":
    main()
