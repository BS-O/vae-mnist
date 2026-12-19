"""Train an improved VAE on CIFAR-10 (32x32 RGB colour images).

Improvements over train_vae_cifar.py:
  - larger latent space (128 dims instead of 32)
  - MSE reconstruction loss (sharper colour images than pixel BCE)
  - extra conv layer at the 4x4 bottleneck for more capacity
  - cosine learning-rate decay
  - more epochs

Usage:
    python train_vae_cifar_v2.py --epochs 20
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils


def parse_args():
    parser = argparse.ArgumentParser(description="Train an improved VAE on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs_cifar_v2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class VAE(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 3x32x32 -> 32x16x16 -> 64x8x8 -> 64x4x4 -> 64x4x4 -> 256 -> (mu, logvar)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),      # 16x16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),     # 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),     # 4x4
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),               # 4x4 (extra capacity)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # Decoder: z -> 64x4x4 -> 64x4x4 -> 64x8x8 -> 32x16x16 -> 3x32x32
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.ReLU(inplace=True),
            nn.Unflatten(1, (64, 4, 4)),
            nn.Conv2d(64, 64, 3, padding=1),               # 4x4 (extra capacity)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, 3, stride=2, padding=1, output_padding=1),  # 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # 16x16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 3, stride=2, padding=1, output_padding=1),   # 32x32
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0, mse_scale=1.0):
    # MSE summed over pixels & channels; keep it strong enough to prevent
    # posterior collapse (a scaled-down version made the decoder ignore z).
    recon_loss = F.mse_loss(recon, x, reduction="sum") / mse_scale
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss.item(), kl.item()


@torch.no_grad()
def save_reconstructions(model, x, path, device):
    model.eval()
    recon, _, _ = model(x.to(device))
    grid = torch.cat([x, recon.cpu()], dim=0)
    utils.save_image(grid, path, nrow=8, padding=2)


@torch.no_grad()
def save_random_samples(model, path, device, n=64, seed=0):
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, model.latent_dim, generator=g).to(device)
    samples = model.decode(z).cpu()
    utils.save_image(samples, path, nrow=8, padding=2)


@torch.no_grad()
def save_interpolation(model, x1, x2, path, device, steps=10):
    model.eval()
    mu1, _ = model.encode(x1.unsqueeze(0).to(device))
    mu2, _ = model.encode(x2.unsqueeze(0).to(device))
    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    z = (1 - alphas) * mu1 + alphas * mu2
    frames = model.decode(z).cpu()
    utils.save_image(frames, path, nrow=steps, padding=2)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {device} | epochs: {args.epochs} | latent_dim: {args.latent_dim}", flush=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(),
    ])
    train_set = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=transform)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)

    eval_set = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transforms.ToTensor())
    fixed_x, _ = next(iter(DataLoader(eval_set, batch_size=16, shuffle=False)))
    interp_set = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transforms.ToTensor())
    interp_loader = DataLoader(interp_set, batch_size=2, shuffle=True)
    interp_x, _ = next(iter(interp_loader))

    model = VAE(latent_dim=args.latent_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = total_recon = total_kl = 0.0
        for x, _ in loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss, recon_l, kl_l = vae_loss(recon, x, mu, logvar)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_l
            total_kl += kl_l
        scheduler.step()

        n = len(train_set)
        elapsed = time.time() - start
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"loss={total_loss / n:.2f} | "
            f"recon={total_recon / n:.2f} | kl={total_kl / n:.2f} | "
            f"lr={lr_now:.5f} | time={elapsed:.1f}s",
            flush=True,
        )
        save_random_samples(model, out_dir / f"samples_epoch{epoch:02d}.png", device, seed=epoch)

    save_random_samples(model, out_dir / "generated.png", device, n=64, seed=123)
    save_reconstructions(model, fixed_x, out_dir / "reconstructions.png", device)
    save_interpolation(model, interp_x[0], interp_x[1], out_dir / "interpolation.png", device)
    torch.save({"model_state": model.state_dict(), "latent_dim": args.latent_dim}, out_dir / "vae_cifar_v2.pth")
    print(f"done in {time.time() - start:.1f}s | outputs saved to {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
