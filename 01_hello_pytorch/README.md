# 01 · Hello, PyTorch

The smallest useful PyTorch program, and the reason PyTorch exists.

## The big idea

A **tensor** is an array of numbers, just like a NumPy `ndarray`. PyTorch adds two
things on top:

1. **Autograd**: it can work out derivatives for you (lesson 03).
2. **Devices**: the same code can run on a CPU or a GPU (lesson 09).

```
NumPy array  +  automatic gradients  +  GPU support  =  PyTorch tensor
```

Everything else in PyTorch (layers, optimizers, data loaders) is convenience built
around those two features.

## Run it

```bash
python 01_hello_pytorch/hello.py
```

## What you should be able to do after this

- Create a tensor and read its `shape`, `dtype` and `device`.
- Say what PyTorch gives you that NumPy doesn't.

## Exercises

1. Make a `(2, 3)` tensor of your own and multiply it by 10.
2. Change `x` in the gradient example to `5.0`. Predict the gradient before you run it.
