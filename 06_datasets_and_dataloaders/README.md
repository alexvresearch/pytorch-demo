# 06 · Datasets & DataLoaders

Real datasets don't fit in one giant tensor operation. We feed them to the model in
small, shuffled **batches**.

## The big idea

- A **`Dataset`** answers two questions: how many examples are there, and what is
  example number `i`?
- A **`DataLoader`** wraps a dataset and handles batching and shuffling.

```
Dataset ──→ DataLoader ──→ (32 inputs, 32 labels)
 one at a      shuffles     (32 inputs, 32 labels)  ...
  time        + batches
```

Vocabulary you'll see everywhere: one **step** is one batch, and one **epoch** is one
full pass through the data.

## Run it

```bash
python 06_datasets_and_dataloaders/data.py
```

## What you should be able to do after this

- Write a custom `Dataset`.
- Split data into training and validation sets, and say why you need both.

## Exercises

1. Predict the number of batches for 1,000 examples with `batch_size=64`. Then check.
2. Add `drop_last=True` to the loader. What changes?
3. Write a `Dataset` that returns `(n, n squared)` pairs.
