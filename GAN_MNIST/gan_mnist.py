"""DCGAN trained on the local MNIST dataset to generate handwritten digits.

Design highlights (see README.md for the rationale):
  * Adam betas = (0.5, 0.999), lr_G = 2e-4, lr_D = 1.5e-4 (D slightly slower)
  * n_critic = 2 discriminator updates per generator update to avoid D dominating
  * Dropout in the discriminator and one-sided label smoothing (real -> 0.9)
  * No BatchNorm on the generator's output layer (Tanh stays full-range)
  * A fixed noise vector is sampled once and rendered every epoch for monitoring
  * Diversity of the fixed samples is logged to catch mode collapse

Usage:
    python gan_mnist.py                     # 50 epochs, auto device
    python gan_mnist.py --epochs 30 --n-critic 3
    python gan_mnist.py --resume outputs/checkpoints/last.pt
"""

from __future__ import annotations

import argparse
import csv
import gzip
import random
import struct
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Local MNIST loader (reads the original IDX files, no network access)
# ---------------------------------------------------------------------------
def _open_idx(path: Path):
    if path.exists():
        return open(path, "rb")
    gz = path.with_suffix(path.suffix + ".gz")
    if gz.exists():
        return gzip.open(gz, "rb")
    raise FileNotFoundError(
        f"MNIST file not found: {path} (or {gz.name}). "
        "Expect <data-dir>/raw/train-images-idx3-ubyte."
    )


def _read_images(path: Path) -> np.ndarray:
    with _open_idx(path) as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad magic number {magic} in {path}")
        buf = f.read()
    return np.frombuffer(buf, dtype=np.uint8).reshape(n, rows, cols).copy()


def _read_labels(path: Path) -> np.ndarray:
    with _open_idx(path) as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad magic number {magic} in {path}")
        buf = f.read()
    return np.frombuffer(buf, dtype=np.uint8).reshape(n).copy()


class MNISTDataset(Dataset):
    """MNIST in [-1, 1], loaded fully into memory (47 MB) for fast epochs."""

    def __init__(self, root: str | Path, train: bool = True) -> None:
        root = Path(root)
        raw = root / "raw"
        if not raw.is_dir() and (root / "MNIST" / "raw").is_dir():
            raw = root / "MNIST" / "raw"  # also accept the parent folder
        prefix = "train" if train else "t10k"
        images = _read_images(raw / f"{prefix}-images-idx3-ubyte")
        labels = _read_labels(raw / f"{prefix}-labels-idx1-ubyte")
        self.images = torch.from_numpy(images).float().unsqueeze(1).div_(127.5).sub_(1.0)
        self.labels = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class Generator(nn.Module):
    """z (100) -> 7x7x256 -> 14x14x128 -> 28x28x64 -> 28x28x1 (Tanh)."""

    def __init__(self, z_dim: int = 100) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256 * 7 * 7),
            nn.Unflatten(1, (256, 7, 7)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Output layer: deliberately NO BatchNorm before/after Tanh.
            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    """28x28x1 -> 14x14x64 -> 7x7x128 -> 3x3x256 -> logit."""

    def __init__(self, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout),
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def weights_init(module: nn.Module) -> None:
    """DCGAN-style init: N(0, 0.02), BatchNorm scale N(1, 0.02)."""
    classname = module.__class__.__name__
    if classname.find("Conv") != -1 or classname.find("Linear") != -1:
        nn.init.normal_(module.weight, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
    elif classname.find("BatchNorm") != -1:
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# Visualization / metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def render_grid(images: torch.Tensor, path: Path, nrow: int = 8, title: str | None = None) -> np.ndarray:
    """Save a square grid of images in [-1, 1] and return it as a numpy array."""
    images = (images.detach().cpu() * 0.5 + 0.5).clamp(0, 1)
    n = images.size(0)
    ncol = nrow
    nrows = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrows, ncol, figsize=(ncol * 1.15, nrows * 1.15))
    axes = np.atleast_2d(axes)
    for idx in range(nrows * ncol):
        ax = axes[idx // ncol, idx % ncol]
        ax.axis("off")
        if idx < n:
            ax.imshow(images[idx, 0].numpy(), cmap="gray", vmin=0, vmax=1)
    if title:
        fig.suptitle(title, fontsize=13)
    # Leave room above the grid so the suptitle cannot overlap the first row.
    top = 0.82 if nrows == 1 else 0.88 if nrows == 2 else 0.93
    fig.subplots_adjust(wspace=0.02, hspace=0.02, top=top if title else 0.98)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return images.numpy()


def diversity_score(images: torch.Tensor, max_samples: int = 64) -> float:
    """Mean pairwise L1 distance between generated images (per-pixel, 0..1).

    A collapsing generator produces near-identical samples, so this value
    falls towards 0.  It is a cheap, label-free mode-collapse monitor.
    """
    x = (images.detach().float().cpu() * 0.5 + 0.5).clamp(0, 1)
    x = x[:max_samples].reshape(x.size(0), -1)
    n = x.size(0)
    if n < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(n - 1):
        total += (x[i + 1 :] - x[i]).abs().mean(dim=1).sum().item()
        count += n - i - 1
    return total / count


def plot_metrics(history: list[dict], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, [r["d_loss"] for r in history], label="D loss")
    axes[0].plot(epochs, [r["g_loss"] for r in history], label="G loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].set_title("Adversarial losses")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [r["d_real_acc"] for r in history], label="real -> real")
    axes[1].plot(epochs, [r["d_fake_acc"] for r in history], label="fake -> real")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("fraction predicted real")
    axes[1].set_title("Discriminator predictions")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [r["diversity"] for r in history], color="tab:green")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("mean pairwise L1")
    axes[2].set_title("Sample diversity (higher = less collapse)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_progress(snapshots: list[tuple[int, np.ndarray]], path: Path, cols: int = 10,
                  max_rows: int = 10) -> None:
    """Rows = selected epochs, columns = the same fixed-noise samples."""
    if not snapshots:
        return
    keep = set(select_milestones([epoch for epoch, _ in snapshots], max_rows=max_rows))
    snapshots = [(epoch, imgs) for epoch, imgs in snapshots if epoch in keep]
    rows = len(snapshots)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.05, rows * 1.2))
    axes = np.atleast_2d(axes)
    for r, (epoch, imgs) in enumerate(snapshots):
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < imgs.shape[0]:
                ax.imshow(imgs[c, 0], cmap="gray", vmin=0, vmax=1)
        axes[r, 0].set_ylabel(f"Epoch {epoch}", rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle("Fixed-noise samples during training", fontsize=13)
    fig.subplots_adjust(wspace=0.02, hspace=0.05)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def select_milestones(epochs: list[int], max_rows: int = 10) -> list[int]:
    if len(epochs) <= max_rows:
        return epochs
    idx = np.linspace(0, len(epochs) - 1, max_rows).round().astype(int)
    return sorted({epochs[i] for i in idx})


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DCGAN on local MNIST (offline, with mode-collapse monitoring)"
    )
    # data / output
    parser.add_argument("--data-dir", type=str, default=str(Path(__file__).parent / "MNIST"))
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "outputs"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    # model
    parser.add_argument("--z-dim", type=int, default=100)
    parser.add_argument("--dropout", type=float, default=0.2, help="discriminator dropout")
    # optimisation
    parser.add_argument("--g-lr", type=float, default=2e-4)
    parser.add_argument("--d-lr", type=float, default=1.5e-4, help="slightly below g-lr")
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--n-critic", type=int, default=2, help="D updates per G update")
    parser.add_argument("--real-label", type=float, default=0.9, help="one-sided label smoothing")
    parser.add_argument(
        "--d-lr-decay-at", type=float, default=0.6,
        help="fraction of training after which D lr is reduced (<=0 disables)",
    )
    parser.add_argument("--d-lr-decay-factor", type=float, default=0.5)
    # logging
    parser.add_argument("--log-every", type=int, default=100, help="batches between console logs")
    parser.add_argument("--sample-every", type=int, default=1, help="epochs between sample grids")
    parser.add_argument("--resume", type=str, default=None, help="path to last.pt")
    return parser.parse_args(argv)


def make_loader(args: argparse.Namespace) -> DataLoader:
    dataset = MNISTDataset(args.data_dir, train=True)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )


def save_checkpoint(path: Path, G, D, opt_G, opt_D, fixed_z, epoch, args) -> None:
    torch.save(
        {
            "epoch": epoch,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "fixed_z": fixed_z.cpu(),
            "config": vars(args),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    sample_dir = out_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    loader = make_loader(args)
    G = Generator(args.z_dim).to(device)
    D = Discriminator(args.dropout).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    opt_G = optim.Adam(G.parameters(), lr=args.g_lr, betas=(args.beta1, args.beta2))
    opt_D = optim.Adam(D.parameters(), lr=args.d_lr, betas=(args.beta1, args.beta2))
    criterion = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(64, args.z_dim, device=device)
    start_epoch = 1
    history: list[dict] = []
    metrics_path = out_dir / "metrics.csv"
    if not args.resume:
        # A fresh run should not append to a previous run's log or leave its
        # sample grids behind.
        if metrics_path.exists():
            metrics_path.unlink()
        for old in sample_dir.glob("epoch_*.png"):
            old.unlink()
        for old in sample_dir.glob("fixed_*.pt"):
            old.unlink()

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        fixed_z = ckpt["fixed_z"].to(device)
        start_epoch = ckpt["epoch"] + 1
        if metrics_path.exists():
            with open(metrics_path, newline="") as f:
                history = [
                    {k: float(v) for k, v in row.items() if k != "epoch"}
                    | {"epoch": int(row["epoch"])}
                    for row in csv.DictReader(f)
                ]
            history = [h for h in history if h["epoch"] < start_epoch]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    print(f"Device       : {device}")
    print(f"Train images : {len(loader.dataset)}  batches/epoch: {len(loader)}")
    print(f"n_critic     : {args.n_critic}   beta=({args.beta1}, {args.beta2})")
    print(f"lr_G / lr_D  : {args.g_lr:g} / {args.d_lr:g}")
    print(f"Label smooth : real={args.real_label}, fake=0.0")
    if torch.cuda.is_available():
        print(f"GPU          : {torch.cuda.get_device_name(0)}")

    d_lr_decayed = bool(args.resume and opt_D.param_groups[0]["lr"] < args.d_lr)
    snapshots: list[tuple[int, np.ndarray]] = []
    for epoch in range(start_epoch, args.epochs + 1):
        # Late-training D lr decay to keep the two players balanced.
        if (
            args.d_lr_decay_at > 0
            and not d_lr_decayed
            and epoch >= max(2, int(round(args.epochs * args.d_lr_decay_at)))
        ):
            for group in opt_D.param_groups:
                group["lr"] *= args.d_lr_decay_factor
            d_lr_decayed = True
            print(f"[epoch {epoch}] decayed D lr to {opt_D.param_groups[0]['lr']:g}")

        t0 = time.time()
        G.train()
        D.train()
        stats = {
            "d_loss": 0.0, "g_loss": 0.0, "d_real": 0.0, "d_fake": 0.0,
            "d_real_acc": 0.0, "d_fake_acc": 0.0, "d_steps": 0,
        }

        for batch_idx, (real, _) in enumerate(loader, start=1):
            real = real.to(device, non_blocking=True)
            batch_size = real.size(0)

            # ---- Discriminator: n_critic updates per batch ----
            for _ in range(args.n_critic):
                z = torch.randn(batch_size, args.z_dim, device=device)
                fake = G(z).detach()
                opt_D.zero_grad(set_to_none=True)
                real_logits = D(real)
                fake_logits = D(fake)
                real_targets = torch.full_like(real_logits, args.real_label)
                fake_targets = torch.zeros_like(fake_logits)
                loss_real = criterion(real_logits, real_targets)
                loss_fake = criterion(fake_logits, fake_targets)
                d_loss = 0.5 * (loss_real + loss_fake)
                d_loss.backward()
                opt_D.step()

                stats["d_loss"] += d_loss.item()
                stats["d_real"] += loss_real.item()
                stats["d_fake"] += loss_fake.item()
                stats["d_real_acc"] += (real_logits > 0).float().mean().item()
                stats["d_fake_acc"] += (fake_logits > 0).float().mean().item()
                stats["d_steps"] += 1

            # ---- Generator: one update per batch ----
            z = torch.randn(batch_size, args.z_dim, device=device)
            opt_G.zero_grad(set_to_none=True)
            fake = G(z)
            g_logits = D(fake)
            g_loss = criterion(g_logits, torch.ones_like(g_logits))
            g_loss.backward()
            opt_G.step()
            stats["g_loss"] += g_loss.item()

            if args.log_every > 0 and batch_idx % args.log_every == 0:
                ds = max(1, stats["d_steps"])
                print(
                    f"epoch {epoch:3d}/{args.epochs} | batch {batch_idx:4d}/{len(loader)} | "
                    f"D {stats['d_loss']/ds:.3f} | G {stats['g_loss']/batch_idx:.3f} | "
                    f"acc(real/fake) {stats['d_real_acc']/ds:.2f}/{stats['d_fake_acc']/ds:.2f}"
                )

        ds = max(1, stats["d_steps"])
        epoch_time = time.time() - t0
        row = {
            "epoch": epoch,
            "d_loss": stats["d_loss"] / ds,
            "g_loss": stats["g_loss"] / len(loader),
            "d_real": stats["d_real"] / ds,
            "d_fake": stats["d_fake"] / ds,
            "d_real_acc": stats["d_real_acc"] / ds,
            "d_fake_acc": stats["d_fake_acc"] / ds,
            "diversity": 0.0,
            "g_lr": opt_G.param_groups[0]["lr"],
            "d_lr": opt_D.param_groups[0]["lr"],
            "time_s": epoch_time,
        }

        # Fixed noise: same z every epoch, so the grid shows genuine progress.
        if epoch % args.sample_every == 0 or epoch == args.epochs:
            G.eval()
            with torch.no_grad():
                fixed_raw = G(fixed_z)
            fixed_imgs = (fixed_raw * 0.5 + 0.5).clamp(0, 1).cpu()
            render_grid(
                fixed_raw, sample_dir / f"epoch_{epoch:03d}.png", nrow=8,
                title=f"Epoch {epoch} - fixed noise",
            )
            row["diversity"] = diversity_score(fixed_raw)
            snapshots.append((epoch, fixed_imgs[:10].numpy()))
            torch.save(fixed_imgs[:10], sample_dir / f"fixed_{epoch:03d}.pt")
            G.train()

        history.append(row)
        with open(metrics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

        print(
            f"== epoch {epoch:3d} done in {epoch_time:5.1f}s | "
            f"D {row['d_loss']:.3f} | G {row['g_loss']:.3f} | "
            f"acc {row['d_real_acc']:.2f}/{row['d_fake_acc']:.2f} | "
            f"diversity {row['diversity']:.3f} | D lr {row['d_lr']:g}"
        )

        save_checkpoint(
            ckpt_dir / "last.pt", G, D, opt_G, opt_D, fixed_z, epoch, args
        )
        if epoch % 10 == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch:03d}.pt", G, D, opt_G, opt_D, fixed_z, epoch, args
            )

    # ----- final artefacts -----
    G.eval()
    torch.save(G.state_dict(), ckpt_dir / "generator.pt")
    torch.save(D.state_dict(), ckpt_dir / "discriminator.pt")

    with torch.no_grad():
        z100 = torch.randn(100, args.z_dim, device=device)
        final_raw = G(z100)
        render_grid(final_raw, out_dir / "final_samples.png", nrow=10,
                    title="Generated digits (100 samples)")
        fixed_raw = G(fixed_z)
        render_grid(fixed_raw, out_dir / "fixed_noise_samples.png", nrow=8,
                    title="Fixed-noise samples")

    plot_metrics(history, out_dir / "loss_curve.png")
    # Prefer the per-epoch snapshots on disk: they survive --resume, whereas
    # the in-memory list only covers the current process.
    file_snapshots = []
    for f in sorted(sample_dir.glob("fixed_*.pt")):
        epoch = int(f.stem.split("_")[1])
        file_snapshots.append((epoch, torch.load(f, map_location="cpu").numpy()))
    if file_snapshots:
        snapshots = file_snapshots
    save_progress(snapshots, out_dir / "progress.png", cols=10)
    print(f"Done. Outputs written to {out_dir.resolve()}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
