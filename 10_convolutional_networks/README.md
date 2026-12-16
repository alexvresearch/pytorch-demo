# 10 · Convolutional networks

How computers learned to see. We classify tiny pictures of squares, crosses and
diagonal lines, drawn at random positions.

## The big idea

A plain network treats every pixel as unrelated to the next. A **convolution** slides
one small filter across the whole image instead:

```
image            3x3 filter          feature map
┌──────────┐     ┌───┐               "how strongly does the
│ ▓▓▓      │  *  │   │ slides  ──→    pattern appear HERE?"
│ ▓ ▓      │     └───┘ everywhere
└──────────┘
```

That gives it two advantages:
- **Fewer parameters**, because the filter is reused at every position.
- **Position doesn't matter much**: a pattern learned in one corner is recognized
  in the others.

A typical block is `Conv2d → ReLU → MaxPool2d`, where pooling halves the image size.

## Run it

```bash
python 10_convolutional_networks/cnn.py
```

The CNN should beat the plain network with far fewer parameters.

## What you should be able to do after this

- Follow the shape of an image through a CNN: `(N, channels, height, width)`.
- Explain why convolutions suit images.

## Exercises

1. Raise the noise to `0.6`. Which model suffers more?
2. Remove one conv block. What else has to change?
3. Add a fourth shape, such as a horizontal line.
