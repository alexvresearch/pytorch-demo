# 04 · Linear regression, twice

We fit a line to noisy points, first by hand and then the standard PyTorch way. Same
algorithm, less typing.

## The big idea

| By hand | PyTorch's version |
|---|---|
| `w`, `b` tensors | `nn.Linear(1, 1)` |
| `((pred - y) ** 2).mean()` | `nn.MSELoss()` |
| `w.grad = None` | `optimizer.zero_grad()` |
| `w -= lr * w.grad` | `optimizer.step()` |

Once you see that the right-hand column is only shorthand for the left, PyTorch
training code stops looking like magic.

## Run it

```bash
python 04_linear_regression/by_hand.py
python 04_linear_regression/with_nn.py
```

Both should land close to the true line, `y = 2x + 1`.

## What you should be able to do after this

- Write a training loop from memory: predict, loss, zero, backward, step.
- Explain what an optimizer actually does.

## Exercises

1. Try learning rates of `0.001` and `1.5`. One is too slow. What does the other do?
2. Swap `torch.optim.SGD` for `torch.optim.Adam`. Does it need a different learning rate?
3. Make the true line `y = -4x + 7` and check that both scripts find it.
