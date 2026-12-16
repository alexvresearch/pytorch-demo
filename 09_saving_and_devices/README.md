# 09 · Saving models & using a GPU

Two practical skills: keeping a trained model, and making training faster.

## Saving

A model's learned numbers live in its **`state_dict`**, a dictionary of tensors. Save
that rather than the whole model object:

```python
torch.save(model.state_dict(), "model.pt")

model = MyModel()                                # rebuild the same structure
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
```

To **resume training**, save the optimizer's `state_dict` too.

> Only load model files you trust. Older `.pt` loading could run code hidden inside
> the file. `weights_only=True` guards against that.

## Devices

```python
model = model.to(device)     # the model...
xb = xb.to(device)           # ...and every batch must be in the same place
```

A GPU isn't always faster. Moving data has a cost, so small jobs often run best on
the CPU.

## Run it

```bash
python 09_saving_and_devices/checkpoint.py
python 09_saving_and_devices/devices.py
```

## What you should be able to do after this

- Save a model, load it, and confirm that it gives the same answers.
- Write code that uses a GPU if there is one and still works if there isn't.

## Exercises

1. Load the checkpoint into a model with a different hidden size. Read the error.
2. Find the matrix size where your GPU starts to beat your CPU.
3. Add checkpointing to lesson 07's training loop.
