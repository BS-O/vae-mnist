"""Sequence classification with a tiny synthetic dataset and an LSTM."""

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-samples", type=int, default=2000)
    return p.parse_args()


def make_data(n, seq_len=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 10, size=(n, seq_len)).astype(np.float32)
    y = X[:, 0].astype(np.int64)  # class = first element (0..2 since values 0..9? use 0..2)
    # restrict to 3 classes for clean 3-way classification
    keep = (y < 3)
    X, y = X[keep], y[keep]
    return TensorDataset(torch.tensor(X), torch.tensor(y))


def main():
    args = parse_args()
    ds = make_data(args.n_samples)
    from torch.utils.data import Subset
    n = len(ds)
    train_ds = Subset(ds, list(range(int(n * 0.8))))
    val_ds = Subset(ds, list(range(int(n * 0.8), n)))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    class LSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=16, num_layers=1, batch_first=True)
            self.fc = nn.Linear(16, 3)

        def forward(self, x):
            x = x.unsqueeze(-1)  # (batch, seq_len) -> (batch, seq_len, 1)
            out, _ = self.lstm(x)
            out = out[:, -1, :]
            return self.fc(out)

    model = LSTM()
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
        print(f"epoch {epoch:02d} | val_acc={correct / total_n:.4f} | total={total:.2f}", flush=True)

    import os
    os.makedirs("./outputs_seq_classifier", exist_ok=True)
    torch.save({"model_state": model.state_dict(), "epochs": args.epochs}, "./outputs_seq_classifier/lstm_seq.pth")
    print(f"done in {time.time() - start:.1f}s | outputs in ./outputs_seq_classifier")


if __name__ == "__main__":
    main()
