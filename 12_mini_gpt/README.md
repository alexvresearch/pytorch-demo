# 12 · A mini GPT

The grand finale: a small version of the architecture behind modern language models,
trained on your own machine.

## The big idea

A GPT does one thing: **given some text, predict the next token**. Here a token is a
single character. To write, it predicts one, appends it, and repeats.

```
characters → embeddings + positions → [ Block ] × 2 → scores for the next character

Block:  x = x + attention(x)      tokens share information   (lesson 11)
        x = x + feedforward(x)    each token thinks it over  (lesson 05)
```

New pieces:
- **`nn.Embedding`**: a lookup table giving each character a learned vector.
- **Multi-head attention**: several attentions side by side, each free to look for
  something different.
- **Residual connections** (`x + ...`): shortcuts that help deep networks train.
- **`LayerNorm`**: keeps the numbers at a sensible scale.

The training text is generated from a tiny grammar, so there's nothing to download.

## Run it

```bash
python 12_mini_gpt/mini_gpt.py
```

It begins by printing gibberish and ends by writing sentences in the style of its
training text. Nobody tells it what a word is; it works that out from characters.

## What you should be able to do after this

- Explain every line of a small GPT.
- Describe how text generation works, including what temperature does.

## Exercises

1. Generate with temperature `0.2`, then `2.0`. How does the writing change?
2. Replace `make_text()` with any plain text file you like. What else needs changing?
3. Remove the position embedding. How much worse does the loss get?

## Where to go next

- Train on real data with `torchvision` or Hugging Face `datasets`.
- Fine-tune a pretrained model rather than starting from zero.
- Read about `torch.compile` and mixed precision to speed up training.
