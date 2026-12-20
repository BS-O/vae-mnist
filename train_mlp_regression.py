"""Train an MLP regression on MNIST: input = image (784), target = digit (0-9)."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-dir", type=str, default="./outputs_mlp_regression")
    return p.parse_args()


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()
    ds = datasets.MNIST("./data", train=True, download=True, transform=transform)
    from torch.utils.data import Subset
    train_set = Subset(ds, list(range(50000)))
    val_set = Subset(ds, list(range(50000, 60000)))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            out = model(x.view(x.size(0), -1))
            target = y.float().reshape(-1, 1)
            loss = loss_fn(out, target)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        model.eval()
        with torch.no_grad():
            se = 0.0
            n = 0
            for x, y in val_loader:
                out = model(x.view(x.size(0), -1))
                target = y.float().reshape(-1, 1)
                se += ((out - target) ** 2).sum().item()
                n += y.size(0)
        rmse = (se / n) ** 0.5
        print(f"epoch {epoch:02d} | val_rmse={rmse:.3f} | total={total:.2f}", flush=True)

    torch.save({"model_state": model.state_dict(), "epochs": args.epochs}, out_dir / "mlp_regression.pth")
    print(f"done in {time.time() - start:.1f}s | outputs in {out_dir}")


if __name__ == "__main__":
    main()
