"""Train a 128x128 VAE (v3) on CIFAR-10 upscaled to 128x128.

Notes:
  - CIFAR-10 is 32x32; images are bicubically upscaled on the fly to 128x128.
    This gives a native 128x128 generator, but detail is inherently limited by
    the source data (expect a smooth/soft look, not photo sharpness).
  - Architecture: 4 stride-2 downsampling stages (128 -> 8) + a small MLP head,
    latent vector (default 128 dims); mirrored transposed-conv decoder.
    Widths (16, 24, 32, 48) keep it ~1.37M params so CPU training is feasible.
  - Each epoch samples a random subset (default 25000) of the 50k training set
    to keep an epoch around 10-12 minutes on this 2-core CPU.
  - MSE reconstruction loss (sum) + KL, cosine LR, checkpoint every epoch.
  - Runs in channels_last memory format, which is noticeably faster on CPU.

Usage:
    python train_vae_cifar_v3.py --epochs 15
    python train_vae_cifar_v3.py --epochs 15 --resume
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

IMG_SIZE = 128


def parse_args():
    parser = argparse.ArgumentParser(description="Train a 128x128 VAE on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--out-dir", type=str, default="./outputs_cifar_v3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample-every", type=int, default=1, help="save sample grid every N epochs")
    parser.add_argument("--max-batches", type=int, default=0, help="debug: limit batches per epoch (0 = all)")
    parser.add_argument("--samples-per-epoch", type=int, default=25000,
                        help="random subset size per epoch (0 = full 50000); keeps CPU epochs tractable")
    return parser.parse_args()


class VAE128(nn.Module):
    """128x128 VAE: 4 x stride-2 encoder, latent vector, 4 x stride-2 decoder."""

    def __init__(self, latent_dim=128, widths=(16, 24, 32, 48)):
        super().__init__()
        self.latent_dim = latent_dim
        a, b, c, d = widths

        # 3x128x128 -> a x64 -> b x32 -> c x16 -> d x8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, a, 4, stride=2, padding=1), nn.BatchNorm2d(a), nn.ReLU(inplace=True),
            nn.Conv2d(a, b, 4, stride=2, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, c, 4, stride=2, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, d, 4, stride=2, padding=1), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(d * 8 * 8, 256), nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # z -> d x8x8 -> d x16 -> c x32 -> b x64 -> 3x128
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, d * 8 * 8), nn.ReLU(inplace=True),
            nn.Unflatten(1, (d, 8, 8)),
            nn.ConvTranspose2d(d, d, 4, stride=2, padding=1), nn.BatchNorm2d(d), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(d, c, 4, stride=2, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, b, 4, stride=2, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(b, 3, 4, stride=2, padding=1),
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


def vae_loss(recon, x, mu, logvar, beta=1.0):
    """Returns total (per batch), recon sum (per batch, normalized per image), kl (per image)."""
    batch = x.size(0)
    recon_sum = F.mse_loss(recon, x, reduction="sum")
    kl_sum = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    loss = (recon_sum + beta * kl_sum) / batch
    return loss, recon_sum.item() / batch, kl_sum.item() / batch


def upscale(x):
    """Bilinearly upscale a [N,3,32,32] tensor in [0,1] to 128x128 (fast on CPU)."""
    return F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def to_cl(x):
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def save_reconstructions(model, x32, path, device):
    model.eval()
    x = to_cl(upscale(x32).to(device))
    recon, _, _ = model(x)
    grid = torch.cat([x.cpu(), recon.cpu()], dim=0)
    utils.save_image(grid, path, nrow=8, padding=2)


@torch.no_grad()
def save_random_samples(model, path, device, n=64, seed=0):
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, model.latent_dim, generator=g).to(device)
    samples = model.decode(z).cpu()
    utils.save_image(samples, path, nrow=8, padding=2)


@torch.no_grad()
def save_interpolation(model, x32, path, device, steps=10):
    model.eval()
    x = to_cl(upscale(x32).to(device))
    mu1, _ = model.encode(x[0:1])
    mu2, _ = model.encode(x[1:2])
    alphas = torch.linspace(0, 1, steps, device=device).view(-1, 1)
    z = (1 - alphas) * mu1 + alphas * mu2
    frames = model.decode(z).cpu()
    utils.save_image(frames, path, nrow=steps, padding=2)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"device: {device} | image: {IMG_SIZE}x{IMG_SIZE} | epochs: {args.epochs} | "
        f"batch: {args.batch_size} | latent_dim: {args.latent_dim} | threads: {args.threads}",
        flush=True,
    )

    train_transform = transforms.Compose([transforms.ToTensor(), transforms.RandomHorizontalFlip()])
    train_set = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=train_transform)

    eval_set = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=transforms.ToTensor())
    fixed_x32, _ = next(iter(DataLoader(eval_set, batch_size=16, shuffle=False)))
    interp_x32, _ = next(iter(DataLoader(eval_set, batch_size=2, shuffle=True)))

    model = VAE128(latent_dim=args.latent_dim).to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    ckpt_path = out_dir / "vae_cifar_v3_checkpoint.pth"
    start_epoch = 0
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"]
        print(f"resumed from epoch {start_epoch}", flush=True)

    start = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        total_loss = total_recon = total_kl = 0.0
        seen = 0
        n_avail = len(train_set)
        n_use = n_avail if args.samples_per_epoch <= 0 else min(args.samples_per_epoch, n_avail)
        g = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        sampler = torch.utils.data.RandomSampler(train_set, num_samples=n_use, replacement=False, generator=g)
        loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=False)
        epoch_start = time.time()
        for i, (x32, _) in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            x = to_cl(upscale(x32).to(device))
            optimizer.zero_grad(set_to_none=True)
            recon, mu, logvar = model(x)
            loss, recon_l, kl_l = vae_loss(recon, x, mu, logvar, beta=args.beta)
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            total_loss += loss.item() * bs
            total_recon += recon_l * bs
            total_kl += kl_l * bs
            seen += bs
        scheduler.step()

        elapsed = time.time() - start
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:02d}/{args.epochs} | "
            f"loss={total_loss / seen:.2f} | "
            f"recon={total_recon / seen:.2f} | kl={total_kl / seen:.2f} | "
            f"lr={lr_now:.5f} | seen={seen} | epoch_time={time.time() - epoch_start:.1f}s | total={elapsed:.1f}s",
            flush=True,
        )

        if args.sample_every > 0 and (epoch % args.sample_every == 0 or epoch == args.epochs):
            save_random_samples(model, out_dir / f"samples_epoch{epoch:02d}.png", device, seed=epoch)

        torch.save({
            "model_state": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "latent_dim": args.latent_dim,
        }, ckpt_path)

    save_random_samples(model, out_dir / "generated.png", device, n=64, seed=123)
    save_reconstructions(model, fixed_x32, out_dir / "reconstructions.png", device)
    save_interpolation(model, interp_x32, out_dir / "interpolation.png", device)
    torch.save({"model_state": model.state_dict(), "latent_dim": args.latent_dim}, out_dir / "vae_cifar_v3.pth")
    print(f"done in {time.time() - start:.1f}s | outputs saved to {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
