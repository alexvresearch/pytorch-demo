# 07 · The full training loop

Everything so far, assembled into the template you'll reuse for almost any project.
The task: sort points from three tangled spirals into their classes.

## The big idea

```
for each epoch:
    model.train()
    for each training batch:   predict → loss → zero_grad → backward → step
    model.eval()
    check accuracy on the validation data
```

## Classification in two sentences

The model outputs one raw score per class, called **logits**; the highest one is its
answer. `nn.CrossEntropyLoss` takes those raw logits and integer labels directly, so
**don't apply softmax first**. It's a common bug, and it fails quietly.

## Run it

```bash
python 07_training_loop/train.py
```

Validation accuracy starts poor and should finish above 95%.

## What you should be able to do after this

- Write this loop for a new dataset without looking.
- Explain the difference between `model.train()` and `model.eval()`.

## Exercises

1. Remove the hidden layers, leaving a single `nn.Linear(2, 3)`. How high can it get?
2. Add a softmax before the loss. It still runs. What happens to the training?
3. Set `turns=2.0` in `make_spirals`. What do you have to change to keep up?
