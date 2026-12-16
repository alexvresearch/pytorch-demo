"""
Lesson 02 — Creating tensors and controlling their shape.

Run me:  python 02_tensors_and_shapes/tensors.py
"""

import numpy as np
import torch


def section(title: str) -> None:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


def main() -> None:
    # A seed makes "random" numbers repeatable, so you see what we see.
    torch.manual_seed(0)

    section("creating tensors")
    print("zeros :", torch.zeros(3))
    print("arange:", torch.arange(5))          # whole numbers -> int64
    print("randn :", torch.randn(3))           # random, mean 0, std 1

    # dtypes matter: model inputs are usually float32, class labels int64.
    labels = torch.tensor([0, 2, 1])
    print("labels dtype:", labels.dtype, "-> as float:", labels.float().dtype)

    section("reshaping")
    a = torch.arange(12)
    print("a.reshape(3, 4):\n", a.reshape(3, 4))
    # -1 means "work this one out for me".
    print("a.reshape(2, -1).shape:", tuple(a.reshape(2, -1).shape))

    section("adding, removing and reordering axes")
    image = torch.zeros(64, 48, 3)             # height, width, channels
    chw = image.permute(2, 0, 1)               # PyTorch wants channels first
    batch = chw.unsqueeze(0)                   # add a batch axis at the front
    print("image (H, W, C)   :", tuple(image.shape))
    print("permuted (C, H, W):", tuple(chw.shape))
    print("batched (N,C,H,W) :", tuple(batch.shape))
    print("squeeze(0) undoes :", tuple(batch.squeeze(0).shape))

    section("joining")
    p, q = torch.zeros(2, 3), torch.ones(2, 3)
    print("cat   along axis 0:", tuple(torch.cat([p, q], dim=0).shape))
    print("stack on new axis :", tuple(torch.stack([p, q]).shape))

    section("broadcasting")
    # Shapes are compared from the right. Axes must match, or one must be 1.
    #   (4, 3) - (3,)  ->  the (3,) row is reused for all 4 rows.
    data = torch.randn(4, 3) * 5 + 10
    col_means = data.mean(dim=0)               # dim=0 collapses the rows
    centered = data - col_means
    print("data:", tuple(data.shape), " col_means:", tuple(col_means.shape))
    print("means after centering are ~0:", centered.mean(dim=0).abs().max().item() < 1e-5)

    section("matrix multiply")
    # This one line IS a neural network layer: 4 examples with 3 features,
    # turned into 4 examples with 2 outputs.
    x, w = torch.randn(4, 3), torch.randn(3, 2)
    print("(4, 3) @ (3, 2) ->", tuple((x @ w).shape))

    # See what a shape error looks like while the stakes are low.
    try:
        x @ x
    except RuntimeError as err:
        print("x @ x fails:", err)

    section("NumPy <-> PyTorch")
    arr = np.array([1.0, 2.0, 3.0])
    shared = torch.from_numpy(arr)             # shares memory, no copy
    copied = torch.tensor(arr)                 # always a copy
    arr[0] = 99
    print("from_numpy sees the change:", shared)
    print("torch.tensor does not     :", copied)
    print("back to NumPy:", type(copied.numpy()).__name__)


if __name__ == "__main__":
    main()
