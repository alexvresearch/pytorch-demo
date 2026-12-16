"""
Lesson 11 — Attention from scratch.

Run me:  python 11_attention/attention.py
"""

import math

import torch
from torch.nn import functional as F


def attention(q, k, v, causal: bool = False):
    """q, k, v: (tokens, d). Returns the output and the attention weights."""
    d = q.shape[-1]
    # (T, d) @ (d, T) -> (T, T): one score for every pair of tokens.
    # Dividing by sqrt(d) stops big dot products from making softmax too extreme.
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    if causal:
        t = scores.shape[-1]
        # True above the diagonal = positions in the future.
        future = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
    weights = scores.softmax(dim=-1)            # each row now adds up to 1
    return weights @ v, weights                 # (T, T) @ (T, d) -> (T, d)


def show(weights: torch.Tensor, names: list) -> None:
    print("        " + "".join(f"{n:>7s}" for n in names))
    for name, row in zip(names, weights):
        print(f"{name:>7s} " + "".join(f"{w:7.0%}" for w in row.tolist()))


def main() -> None:
    torch.manual_seed(0)

    # --- 1. A hand-made example, so we can see it working. ---
    # Give each word a made-up 2-number key: [is it an animal?, is it an action?]
    words = ["the", "cat", "sat", "it"]
    keys = torch.tensor([[0., 0.], [4., 0.], [0., 4.], [1., 0.]])
    # "it" is looking for an animal.
    query = torch.tensor([[2., 0.]])
    _, w = attention(query, keys, keys)
    print('"it" asks: which word is an animal?')
    for word, pct in zip(words, w[0].tolist()):
        print(f"  {word:4s} {pct:6.1%} {'#' * round(pct * 40)}")

    # --- 2. Self-attention: q, k and v all come from the same tokens. ---
    # In a real model the three projection matrices are learned. Here: random.
    d = 8
    x = torch.randn(4, d)
    q, k, v = (x @ torch.randn(d, d) / math.sqrt(d) for _ in range(3))

    print("\nwithout a mask, every token sees every token:")
    _, w = attention(q, k, v)
    show(w, words)
    print("\nwith a causal mask, tokens only see themselves and the past:")
    out, w = attention(q, k, v, causal=True)
    show(w, words)

    # --- 3. Check our version against PyTorch's optimized one. ---
    official = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    print("\nmatches PyTorch's built-in version:", torch.allclose(out, official, atol=1e-5))


if __name__ == "__main__":
    main()
