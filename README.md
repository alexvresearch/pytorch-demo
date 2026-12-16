# pytorch-demo

A hands-on tour of **PyTorch**, from your first tensor to training a tiny GPT on your
own laptop. It's the sequel to `numpy-demo`, but you can start here if you know basic
Python.

Every lesson is a self-contained folder with:
- a short `README.md` explaining the idea,
- one or two commented `.py` scripts you can just run,
- a checklist and a few exercises.

> No notebooks, no dataset downloads and no GPU needed. Every lesson makes its own data.

---

## Quick start

```bash
# 1. make a virtual environment (from inside this folder)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install requirements
pip install -r requirements.txt

# 3. run any lesson
python 01_hello_pytorch/hello.py
```

---

## Curriculum

Do the lessons **in order**. Each one builds on the last.

### Part 1 — Foundations (lessons 01–04)
| # | Folder | What you'll learn |
|---|---|---|
| 01 | `01_hello_pytorch` | What a tensor is, and what PyTorch adds to NumPy |
| 02 | `02_tensors_and_shapes` | Shapes, broadcasting, matrix multiply |
| 03 | `03_autograd` | Automatic gradients and gradient descent |
| 04 | `04_linear_regression` | The same model by hand, then with `nn` and `optim` |

### Part 2 — Training real models (lessons 05–09)
| # | Folder | What you'll learn |
|---|---|---|
| 05 | `05_nn_modules` | Writing your own models; why ReLU matters |
| 06 | `06_datasets_and_dataloaders` | Batches, shuffling, validation splits |
| 07 | `07_training_loop` | The full template you'll reuse everywhere |
| 08 | `08_overfitting_and_regularization` | Dropout, weight decay, early stopping |
| 09 | `09_saving_and_devices` | Checkpoints and running on a GPU |

### Part 3 — Modern architectures (lessons 10–12)
| # | Folder | What you'll learn |
|---|---|---|
| 10 | `10_convolutional_networks` | CNNs for images |
| 11 | `11_attention` | The idea behind modern language models |
| 12 | `12_mini_gpt` | Build and train a small GPT that writes sentences |

---

## The whole thing in five lines

Nearly every lesson is a variation on this loop. If you remember one thing, make it this:

```python
pred = model(x)              # 1. predict
loss = loss_fn(pred, y)      # 2. measure how wrong it was
optimizer.zero_grad()        # 3. clear the old gradients
loss.backward()              # 4. work out which way to adjust
optimizer.step()             # 5. adjust
```

---

## How to read this repo

1. Open the lesson's `README.md` for the idea.
2. Run the script.
3. **Read the comments in the code.** They're the real lesson.
4. Try the exercises. Change things and break things.

---

## License

MIT — do whatever you want with it.
