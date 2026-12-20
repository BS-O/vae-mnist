"""Train a small CNN classifier on CIFAR-10 (10 classes)."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-dir", type=str, default="./outputs_cifar_cnn")
    return p.parse_args()


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 32 * 32, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()
    ds = datasets.CIFAR10("./data", train=True, download=False, transform=transform)
    # 45000 train / 5000 val
    from torch.utils.data import Subset
    train_set = Subset(ds, list(range(45000)))
    val_set = Subset(ds, list(range(45000, 50000)))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = CNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        model.eval()
        correct = total_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total_n += y.size(0)
        acc = correct / total_n
        print(f"epoch {epoch:02d} | val_acc={acc:.4f} | total={total:.2f}", flush=True)

    # save final model
    torch.save({"model_state": model.state_dict(), "epochs": args.epochs}, out_dir / "cifar_cnn.pth")
    print(f"done in {time.time() - start:.1f}s | outputs in {out_dir}")


if __name__ == "__main__":
    main()
