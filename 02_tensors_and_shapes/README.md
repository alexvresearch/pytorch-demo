# 02 · Tensors & shapes

Most PyTorch errors are **shape errors**. Get comfortable with shapes now and
everything later is easier.

## The big idea

Read a shape out loud, with meaning attached to each axis:

```
(32, 10)           32 examples, 10 features each
(32, 3, 64, 64)    32 images, 3 color channels, 64 x 64 pixels
(32, 20, 128)      32 sentences, 20 tokens each, 128 numbers per token
```

The first axis is nearly always the **batch**: how many examples you process at once.

| Operation | What it does |
|---|---|
| `reshape` | Same numbers, new shape |
| `unsqueeze` / `squeeze` | Add / remove an axis of length 1 |
| `transpose` / `permute` | Reorder axes |
| `cat` / `stack` | Join along an existing / a new axis |
| `@` | Matrix multiply: `(n, k) @ (k, m) -> (n, m)` |

## Run it

```bash
python 02_tensors_and_shapes/tensors.py
```

## What you should be able to do after this

- Predict the shape that comes out of a reshape, a broadcast or a matrix multiply.
- Convert between NumPy and PyTorch, and know when they share memory.

## Exercises

1. Turn a `(28, 28)` image into a batch of one single-channel image: `(1, 1, 28, 28)`.
2. Why does `(4, 3) @ (4, 3)` fail? Fix it with a transpose. There are two valid answers.
3. Subtract the mean of each **row** of a `(4, 3)` tensor. (Hint: `keepdim=True`.)
