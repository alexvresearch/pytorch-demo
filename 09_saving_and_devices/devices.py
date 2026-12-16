"""
Lesson 09b — Run on whatever hardware is available.

Run me:  python 09_saving_and_devices/devices.py
"""

import time

import torch
from torch import nn


def pick_device() -> torch.device:
    """Best available device. Copy this into your own projects."""
    if torch.cuda.is_available():
        return torch.device("cuda")             # NVIDIA GPU
    if torch.backends.mps.is_available():
        return torch.device("mps")              # Apple Silicon GPU
    return torch.device("cpu")


def time_matmul(n: int, device: torch.device, repeats: int = 10) -> float:
    """Average milliseconds for one (n, n) matrix multiply."""
    a = torch.randn(n, n, device=device)
    (a @ a).sum().item()                        # warm-up; the first call is slow
    start = time.perf_counter()
    for _ in range(repeats):
        out = a @ a
    # GPUs work in the background, so Python can race ahead of them. Asking for
    # a result with .item() forces a wait. Without it, the timing is fiction.
    out.sum().item()
    return (time.perf_counter() - start) / repeats * 1000


def main() -> None:
    device = pick_device()
    print("using device:", device)

    # The model and its input must be on the same device.
    model = nn.Linear(8, 2).to(device)
    x = torch.randn(4, 8).to(device)
    out = model(x)
    print("output lives on:", out.device)
    # NumPy only understands the CPU, so come back before converting.
    print("back on the CPU:", out.detach().cpu().numpy().shape)

    if device.type == "cpu":
        print("\nNo GPU found, so there's nothing to race. Everything still works.")
        return

    cpu = torch.device("cpu")
    print(f"\nmatrix multiply, ms each\n{'size':>6} {'cpu':>9} {device.type:>9}")
    for n in (64, 256, 1024, 2048):
        print(f"{n:6d} {time_matmul(n, cpu):9.3f} {time_matmul(n, device):9.3f}")
    print("\nCompare the rows: a GPU's advantage depends on the size of the job.")


if __name__ == "__main__":
    main()
