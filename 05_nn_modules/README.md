# 05 · Building models with `nn.Module`

A line can only fit a line. To learn curves we stack layers with something
**nonlinear** between them.

## The big idea

Every PyTorch model is a class with two parts:

```python
class MyModel(nn.Module):
    def __init__(self):          # what the pieces ARE
        super().__init__()
        self.layer = nn.Linear(2, 1)

    def forward(self, x):        # how data FLOWS through them
        return self.layer(x)
```

Call it as `model(x)`, not `model.forward(x)`.

## Why the nonlinearity matters

Two linear layers in a row collapse into one: `(x W1) W2 = x (W1 W2)`. Put a `ReLU`
(which turns negatives into zero) between them and the network can bend.

We prove it on **XOR**, a four-point puzzle no straight line can solve.

## Run it

```bash
python 05_nn_modules/modules.py
```

## What you should be able to do after this

- Write your own `nn.Module`.
- Count a model's parameters and explain where each one comes from.

## Exercises

1. How many parameters does `nn.Linear(10, 5)` have? Work it out, then check.
2. Replace `nn.ReLU()` with `nn.Tanh()`. Does XOR still get solved?
3. Shrink the hidden layer to 2 units and try several seeds. Why is it less reliable?
