"""
Lesson 10 — A convolutional network vs. a plain one, on tiny images.

Run me:  python 10_convolutional_networks/cnn.py
"""

import torch
from torch import nn

CLASSES = ["square", "cross", "diagonal"]
SIZE = 16                                       # images are 16 x 16 pixels


def make_images(n: int, seed: int, noise: float = 0.3):
    """Draw a random 5x5 shape at a random spot on a noisy background."""
    g = torch.Generator().manual_seed(seed)
    stamps = torch.zeros(3, 5, 5)
    stamps[0, [0, 4], :] = 1                    # square: top and bottom edges
    stamps[0, :, [0, 4]] = 1                    #         left and right edges
    stamps[1, 2, :] = 1                         # cross: horizontal bar
    stamps[1, :, 2] = 1                         #        vertical bar
    stamps[2] = torch.eye(5)                    # diagonal line

    labels = torch.randint(0, 3, (n,), generator=g)
    images = noise * torch.randn(n, 1, SIZE, SIZE, generator=g)
    corners = torch.randint(0, SIZE - 5 + 1, (n, 2), generator=g)
    for i in range(n):
        r, c = corners[i].tolist()
        images[i, 0, r:r + 5, c:c + 5] += stamps[labels[i]]
    return images, labels


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(                    # (N,  1, 16, 16)
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # (N, 16, 16, 16)
            nn.ReLU(),
            nn.MaxPool2d(2),                              # (N, 16,  8,  8)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # (N, 32,  8,  8)
            nn.ReLU(),
            nn.AdaptiveMaxPool2d(1),                      # (N, 32,  1,  1)
        )
        # The last pool keeps each filter's strongest response anywhere in the
        # image: "did you see this pattern at all?"
        self.classifier = nn.Linear(32, 3)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(start_dim=1))


def train_and_test(name: str, model: nn.Module, train, test, epochs: int = 15) -> None:
    x, y = train
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(64):      # shuffled mini-batches
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def acc(xs, ys) -> float:
        with torch.no_grad():
            return (model(xs).argmax(dim=1) == ys).float().mean().item()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name:14s} {n_params:7,d} parameters   "
          f"train {acc(*train):6.1%}   test {acc(*test):6.1%}")


def main() -> None:
    torch.manual_seed(0)
    train, test = make_images(1500, seed=1), make_images(500, seed=2)

    print("a training image, drawn as text:", CLASSES[train[1][0]])
    for row in train[0][0, 0]:
        print("   ", "".join("██" if v > 0.6 else "· " for v in row.tolist()))
    print()

    plain = nn.Sequential(nn.Flatten(), nn.Linear(SIZE * SIZE, 128), nn.ReLU(), nn.Linear(128, 3))
    train_and_test("plain network", plain, train, test)
    train_and_test("CNN", CNN(), train, test)
    print("\nThe plain network memorizes pixels. The CNN learns shapes.")


if __name__ == "__main__":
    main()
