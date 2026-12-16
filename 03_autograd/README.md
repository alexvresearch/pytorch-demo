# 03 · Autograd

In the NumPy version of this course, the final lesson worked out every gradient by
hand. Autograd does that for you, for any model.

## The big idea

A **gradient** answers: "if I nudge this number up slightly, how does the result
change?" Training is just using that answer to nudge numbers in the right direction.

As you do math on a tensor with `requires_grad=True`, PyTorch records each step.
`backward()` then walks the record in reverse, applying the chain rule:

```
forward:    w ──→ w*x ──→ + b ──→ (pred - y)² = loss
backward:   w.grad ←───── b.grad ←──────────── loss.backward()
```

## Three rules

1. **Gradients add up.** Each `backward()` adds to `.grad`, so reset it between steps.
2. **Updates go inside `torch.no_grad()`.** Otherwise PyTorch records those too.
3. **Call `backward()` on a single number**, which is normally the loss.

## Run it

```bash
python 03_autograd/autograd.py
```

## What you should be able to do after this

- Explain what `requires_grad`, `backward()` and `.grad` do.
- Spot the classic bug of forgetting to reset gradients.

## Exercises

1. Compute the gradient of `sin(x)` at `x = 0`. What should it be?
2. Set the learning rate in the descent example to `1.1`. What happens, and why?
3. Minimize `(x - 3)² + (y + 1)²` with two tensors.
