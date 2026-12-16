"""
Lesson 01 — Hello, PyTorch.

  1. Create a tensor and inspect it.
  2. See which devices this machine has.
  3. Get a sneak peek at automatic gradients.

Run me:  python 01_hello_pytorch/hello.py
"""

# The package is called PyTorch, but you import it as `torch`.
import torch


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Your first tensor.
    # ------------------------------------------------------------------
    x = torch.tensor([[1.0, 2.0, 3.0],
                      [4.0, 5.0, 6.0]])

    print("Hello, PyTorch!", torch.__version__)
    print("x =\n", x)
    print("shape  =", tuple(x.shape))   # (rows, columns)
    print("dtype  =", x.dtype)          # float32 is the default for decimals
    print("device =", x.device)         # where the numbers live: cpu
    print()

    # Math works on every element at once, with no loops, exactly like NumPy.
    print("x * 2 =\n", x * 2)
    print("x.sum() =", x.sum())         # still a tensor, with a single value
    print("x.sum().item() =", x.sum().item())  # .item() -> plain Python number
    print()

    # ------------------------------------------------------------------
    # 2. What hardware can we use?
    # ------------------------------------------------------------------
    print("NVIDIA GPU (cuda) available:", torch.cuda.is_available())
    print("Apple GPU  (mps)  available:", torch.backends.mps.is_available())
    print("(Neither? That's fine. Every lesson here runs on a CPU.)")
    print()

    # ------------------------------------------------------------------
    # 3. The magic trick: automatic gradients.
    # ------------------------------------------------------------------
    # requires_grad=True says "remember what happens to this tensor".
    w = torch.tensor(3.0, requires_grad=True)
    y = w ** 2          # y = w^2
    y.backward()        # work out dy/dw

    # Calculus says dy/dw = 2w = 6. PyTorch agrees.
    print("y = w^2 at w = 3  ->  dy/dw =", w.grad.item())
    print("\nLesson: PyTorch is NumPy that can compute its own derivatives.")


if __name__ == "__main__":
    main()
