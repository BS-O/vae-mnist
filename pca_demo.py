"""PCA demo on a subset of CIFAR-10 (no training, pure dimensionality reduction)."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--n-components", type=int, default=16)
    p.add_argument("--out-dir", type=str, default="./outputs_pca")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()
    ds = datasets.CIFAR10("./data", train=True, download=False, transform=transform)
    from torch.utils.data import Subset
    subset = Subset(ds, list(range(args.n_samples)))

    X = torch.stack([x for x, _ in subset]).view(-1, 3, 32, 32).reshape(args.n_samples, -1).numpy().astype(np.float64)
    mean = X.mean(axis=0)
    Xc = X - mean

    # covariance matrix
    C = Xc.T @ Xc / (len(Xc) - 1)
    # eigh
    w, V = np.linalg.eigh(C)
    # eigenvectors: columns of V; sort descending
    idx = np.argsort(w)[::-1]
    w = w[idx]
    V = V[:, idx]
    explained = w / (w.sum())
    print("explained variance ratio (first 10):", np.round(explained[:10], 4))

    # project data
    Xc_centered_proj = Xc @ V[:, : args.n_components]
    # save mean image
    import io
    from PIL import Image
    mean_img = (mean.reshape(3, 32, 32) * 255).astype(np.uint8)
    Image.fromarray(np.transpose(mean_img, (1, 2, 0))).save(out_dir / "pca_mean.png")

    np.savez(out_dir / "pca.npz", mean=mean, components=V[:, : args.n_components], explained_ratio=explained)
    print(f"saved pca to {out_dir}")


if __name__ == "__main__":
    main()
