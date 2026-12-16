# 08 · Overfitting & regularization

A model can get a perfect score on its training data and still be useless. This
lesson makes that happen on purpose, then shows what the usual fixes can and can't do.

## The big idea

**Overfitting** is memorizing instead of learning. The sign to look for: training loss
keeps falling while validation loss starts **rising**.

```
loss │╲
     │ ╲ ╲__      ___--- validation   ← getting worse
     │  ╲   ‾‾‾‾‾‾
     │   ╲_________________ training  ← still "improving"
     └────────↑───────────────── epochs
          stop here
```

| Fix | How |
|---|---|
| More data | The best fix, when you can get it |
| Early stopping | Keep the model from the epoch with the best validation loss |
| Dropout | Randomly switch off units while training |
| Weight decay | Gently pull weights towards zero |

## Run it

```bash
python 08_overfitting_and_regularization/overfitting.py
```

## What you should be able to do after this

- Diagnose overfitting from two columns of numbers.
- Explain why `model.eval()` matters once dropout is involved.

## Exercises

1. Raise `n_train` from 60 to 2,000 and remove the regularization. Is it still needed?
2. Use weight decay without dropout, then dropout without weight decay. Which helps more?
3. Comment out `model.eval()`. What happens to the validation numbers?
