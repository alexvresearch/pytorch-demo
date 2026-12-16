"""
Lesson 12 — A character-level GPT, small enough to train on a laptop CPU.

Run me:  python 12_mini_gpt/mini_gpt.py
"""

import random
import time

import torch
from torch import nn
from torch.nn import functional as F

# Settings. Bigger numbers = smarter and slower.
BLOCK = 48          # how many characters of context the model can see
DIM = 64            # size of the vector representing each character
HEADS = 4           # attention heads per block
LAYERS = 2          # number of blocks
STEPS = 600
BATCH = 32


def make_text(n_sentences: int = 4000) -> str:
    """Random sentences from a tiny grammar."""
    rng = random.Random(0)
    adjectives = ["small", "brave", "sleepy", "clever", "hungry", "quiet"]
    animals = ["cat", "dog", "fox", "owl", "bear", "rabbit"]
    verbs = ["chased", "followed", "found", "watched", "helped"]
    places = ["in the forest", "by the river", "under the moon", "near the old barn"]
    return "\n".join(
        f"the {rng.choice(adjectives)} {rng.choice(animals)} {rng.choice(verbs)} "
        f"the {rng.choice(animals)} {rng.choice(places)}."
        for _ in range(n_sentences))


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)      # makes q, k and v in one go
        self.out = nn.Linear(DIM, DIM)

    def forward(self, x):
        n, t, d = x.shape                       # batch, tokens, DIM
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # Split DIM into HEADS smaller pieces: (n, t, d) -> (n, heads, t, d/heads)
        q, k, v = (z.view(n, t, HEADS, d // HEADS).transpose(1, 2) for z in (q, k, v))
        # The same math you wrote in lesson 11, in optimized form.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(n, t, d))     # glue heads together


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(DIM), SelfAttention()
        self.norm2 = nn.LayerNorm(DIM)
        self.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))        # look at other tokens
        return x + self.mlp(self.norm2(x))      # process what was found


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, DIM)  # what each character is
        self.pos_emb = nn.Embedding(BLOCK, DIM)         # where it sits
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, vocab_size)          # a score per character

    def forward(self, idx):                             # idx: (N, T) character ids
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)
        return self.head(self.norm(self.blocks(x)))     # (N, T, vocab_size)

    @torch.no_grad()
    def generate(self, idx, n_new: int, temperature: float = 0.8):
        for _ in range(n_new):
            logits = self(idx[:, -BLOCK:])[:, -1]       # scores after the last char
            # Low temperature = play it safe. High = take risks.
            probs = (logits / temperature).softmax(dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)      # append and go again
        return idx


def get_batch(data: torch.Tensor):
    """Random chunks of text. The target is the same chunk shifted by one."""
    starts = torch.randint(0, len(data) - BLOCK, (BATCH,)).tolist()
    x = torch.stack([data[s:s + BLOCK] for s in starts])            # "the ca"
    y = torch.stack([data[s + 1:s + BLOCK + 1] for s in starts])    # "he cat"
    return x, y


def loss_on(model, data) -> torch.Tensor:
    x, y = get_batch(data)
    logits = model(x)
    # cross_entropy wants (examples, classes), so merge batch and time.
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def main() -> None:
    torch.manual_seed(0)
    text = make_text()
    chars = sorted(set(text))
    to_id = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([to_id[c] for c in text])
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]

    model = MiniGPT(len(chars))
    print(f"{len(text):,} characters of text, {len(chars)} unique")
    print(f"model has {sum(p.numel() for p in model.parameters()):,} parameters\n")

    def sample(n: int = 150) -> str:
        start = torch.tensor([[to_id["\n"]]])           # begin on a fresh line
        ids = model.generate(start, n)[0].tolist()
        return "".join(chars[i] for i in ids).strip()

    print("BEFORE training:\n" + repr(sample(80)) + "\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    start = time.perf_counter()
    for step in range(1, STEPS + 1):
        loss = loss_on(model, train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0:
            with torch.no_grad():
                val_loss = loss_on(model, val)
            print(f"step {step:4d}  train loss {loss.item():.3f}  val loss {val_loss.item():.3f}")
    print(f"trained in {time.perf_counter() - start:.0f}s\n")

    print("AFTER training:\n" + sample(300))
    print("\n(The last line is cut off because we stop after a fixed number of characters.)")
    print("\nYou just trained a language model. The big ones use this same recipe,")
    print("with far more data, far more parameters and a lot of engineering.")


if __name__ == "__main__":
    main()
