"""
Lesson 06 — Feeding data to a model in batches.

Run me:  python 06_datasets_and_dataloaders/data.py
"""

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split


class CircleDataset(Dataset):
    """Random 2D points, labelled 1 if they fall inside a circle, else 0."""

    def __init__(self, n: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.points = torch.rand(n, 2, generator=g) * 2 - 1     # from -1 to 1
        self.labels = (self.points.norm(dim=1) < 0.75).long()   # distance from 0

    # A Dataset needs exactly these two methods.
    def __len__(self) -> int:
        return len(self.points)

    def __getitem__(self, i: int):
        # With real data, this is where you'd open image number i.
        return self.points[i], self.labels[i]


def main() -> None:
    dataset = CircleDataset(1000)
    point, label = dataset[0]
    print("dataset size :", len(dataset))
    print("one example  :", point.tolist(), "-> label", label.item())

    # Hold some data back. The model never trains on it, so it tells us
    # whether the model learned the pattern or only memorized the examples.
    split_rng = torch.Generator().manual_seed(0)
    train_set, val_set = random_split(dataset, [800, 200], generator=split_rng)
    print(f"split        : {len(train_set)} train / {len(val_set)} validation")

    # Shuffle training data so batches differ each epoch. Validation order
    # doesn't matter, so leave it alone.
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64)

    print(f"\n{len(train_loader)} training batches per epoch, {len(val_loader)} validation")
    for i, (xb, yb) in enumerate(train_loader):
        if i < 2 or i == len(train_loader) - 1:
            print(f"  batch {i:2d}: inputs {tuple(xb.shape)}, labels {tuple(yb.shape)}")
    print("  (the last batch is smaller: 800 doesn't divide evenly by 64)")

    # Shortcut: if your data is already in tensors, skip the custom class.
    quick = TensorDataset(dataset.points, dataset.labels)
    print("\nTensorDataset gives the same example:", torch.equal(quick[0][0], point))


if __name__ == "__main__":
    main()
