"""Conditional DCGAN on the local MNIST dataset.

Unlike the unconditional model in ``gan_mnist.py``, both the generator and the
discriminator receive a digit label (0-9).  At inference time you can therefore
ask for a specific digit:

    python generate_digit.py --digit 7 --num 10

Design notes:
  * G: label embedding (10 x 50) concatenated with z before the first FC layer.
  * D: label embedding reshaped to a 28x28 map and concatenated with the image
    as an extra input channel, so the critic sees the requested class directly.
  * Adam betas=(0.5, 0.999), lr_G=2e-4, lr_D=1.5e-4, n_critic=2.
  * Dropout in D and one-sided label smoothing (real -> 0.9).
  * No BatchNorm on the generator's output layer (Tanh stays full-range).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from gan_mnist import (
    MNISTDataset,
    plot_metrics,
    select_milestones,
    set_seed,
    weights_init,
)

NUM_CLASSES = 10


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class ConditionalGenerator(nn.Module):
    """(z, digit) -> 28x28x1 image in [-1, 1]."""

    def __init__(self, z_dim: int = 100, num_classes: int = NUM_CLASSES,
                 label_dim: int = 50) -> None:
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, label_dim)
        self.net = nn.Sequential(
            nn.Linear(z_dim + label_dim, 256 * 7 * 7),
            nn.Unflatten(1, (256, 7, 7)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # No BatchNorm here: keep the Tanh output full-range.
            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        label = self.label_emb(labels)
        return self.net(torch.cat([z, label], dim=1))


class ConditionalDiscriminator(nn.Module):
    """(image, digit) -> logit. The label is an extra 28x28 input channel."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 28 * 28)
        self.net = nn.Sequential(
            nn.Conv2d(2, 64, 4, 2, 1),          # image + label map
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

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        label_map = self.label_emb(labels).view(-1, 1, 28, 28)
        return self.net(torch.cat([x, label_map], dim=1))


# ---------------------------------------------------------------------------
# Visualization / metrics
# ---------------------------------------------------------------------------
def render_digit_rows(images: torch.Tensor, path: Path, title: str | None = None) -> None:
    """Render 10 rows (digits 0-9) x 10 columns. Images are in [0, 1]."""
    images = images.detach().cpu()
    fig, axes = plt.subplots(10, 10, figsize=(10.5, 12))
    for digit in range(10):
        for col in range(10):
            ax = axes[digit, col]
            ax.axis("off")
            ax.imshow(images[digit * 10 + col, 0], cmap="gray", vmin=0, vmax=1)
    fig.subplots_adjust(wspace=0.02, hspace=0.02, left=0.07)
    for digit in range(10):
        pos = axes[digit, 0].get_position()
        fig.text(
            0.012, (pos.y0 + pos.y1) / 2, str(digit),
            ha="left", va="center", fontsize=10,
        )
    if title:
        fig.suptitle(title, fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _mean_pairwise_l1(x: torch.Tensor) -> float:
    n = x.size(0)
    if n < 2:
        return 0.0
    total, count = 0.0, 0
    for i in range(n - 1):
        total += (x[i + 1 :] - x[i]).abs().mean(dim=1).sum().item()
        count += n - i - 1
    return total / count


def diversity_metrics(images: torch.Tensor) -> tuple[float, float]:
    """Overall diversity plus the mean within-digit diversity.

    ``images`` has shape [100, 1, 28, 28] in [0, 1], grouped by digit
    (indices 0-9 = digit 0, 10-19 = digit 1, ...).
    """
    x = images.detach().float().cpu().reshape(images.size(0), -1)
    overall = _mean_pairwise_l1(x)
    per_digit = [
        _mean_pairwise_l1(x[d * 10 : (d + 1) * 10]) for d in range(10)
    ]
    return overall, float(sum(per_digit) / len(per_digit))


def save_conditional_progress(
    snapshots: list[tuple[int, torch.Tensor]], path: Path, max_rows: int = 10
) -> None:
    """Rows = epochs, columns = one sample of each requested digit."""
    if not snapshots:
        return
    keep = set(select_milestones([epoch for epoch, _ in snapshots], max_rows=max_rows))
    snapshots = [(epoch, images) for epoch, images in snapshots if epoch in keep]
    fig, axes = plt.subplots(
        len(snapshots), 10, figsize=(10 * 1.05, len(snapshots) * 1.2)
    )
    axes = np.atleast_2d(axes)
    for row, (epoch, images) in enumerate(snapshots):
        for digit in range(10):
            ax = axes[row, digit]
            ax.axis("off")
            ax.imshow(images[digit * 10, 0], cmap="gray", vmin=0, vmax=1)
    fig.subplots_adjust(wspace=0.02, hspace=0.05, left=0.10)
    for row, (epoch, _) in enumerate(snapshots):
        pos = axes[row, 0].get_position()
        fig.text(
            0.012, (pos.y0 + pos.y1) / 2, f"Epoch {epoch}",
            ha="left", va="center", fontsize=9,
        )
    for digit in range(10):
        axes[0, digit].set_title(str(digit), fontsize=9)
    fig.suptitle("One fixed sample per requested digit", fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conditional DCGAN on local MNIST")
    parser.add_argument("--data-dir", type=str, default=str(Path(__file__).parent / "MNIST"))
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "outputs_cgan"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--z-dim", type=int, default=100)
    parser.add_argument("--label-dim", type=int, default=50, help="G label embedding size")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--g-lr", type=float, default=2e-4)
    parser.add_argument("--d-lr", type=float, default=1.5e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--n-critic", type=int, default=2)
    parser.add_argument("--real-label", type=float, default=0.9)
    parser.add_argument("--d-lr-decay-at", type=float, default=0.6)
    parser.add_argument("--d-lr-decay-factor", type=float, default=0.5)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args(argv)


def save_checkpoint(path: Path, G, D, opt_G, opt_D, fixed_z, fixed_labels,
                    epoch, args) -> None:
    torch.save(
        {
            "epoch": epoch,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "fixed_z": fixed_z.cpu(),
            "fixed_labels": fixed_labels.cpu(),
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

    dataset = MNISTDataset(args.data_dir, train=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    G = ConditionalGenerator(args.z_dim, NUM_CLASSES, args.label_dim).to(device)
    D = ConditionalDiscriminator(NUM_CLASSES, args.dropout).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    opt_G = optim.Adam(G.parameters(), lr=args.g_lr, betas=(args.beta1, args.beta2))
    opt_D = optim.Adam(D.parameters(), lr=args.d_lr, betas=(args.beta1, args.beta2))
    criterion = nn.BCEWithLogitsLoss()

    fixed_z = torch.randn(100, args.z_dim, device=device)
    fixed_labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)
    start_epoch = 1
    history: list[dict] = []
    metrics_path = out_dir / "metrics.csv"

    if not args.resume:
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
        fixed_labels = ckpt["fixed_labels"].to(device)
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
    print(f"Train images : {len(dataset)}  batches/epoch: {len(loader)}")
    print(f"n_critic     : {args.n_critic}   beta=({args.beta1}, {args.beta2})")
    print(f"lr_G / lr_D  : {args.g_lr:g} / {args.d_lr:g}")
    print(f"Label smooth : real={args.real_label}, fake=0.0")
    print("Conditioning : G label embedding + D label channel")
    if torch.cuda.is_available():
        print(f"GPU          : {torch.cuda.get_device_name(0)}")

    d_lr_decayed = bool(args.resume and opt_D.param_groups[0]["lr"] < args.d_lr)
    for epoch in range(start_epoch, args.epochs + 1):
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

        for batch_idx, (real, labels) in enumerate(loader, start=1):
            real = real.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = real.size(0)

            # ---- Discriminator: n_critic updates per batch ----
            for _ in range(args.n_critic):
                z = torch.randn(batch_size, args.z_dim, device=device)
                fake_labels = torch.randint(
                    0, NUM_CLASSES, (batch_size,), device=device
                )
                fake = G(z, fake_labels).detach()
                opt_D.zero_grad(set_to_none=True)
                real_logits = D(real, labels)
                fake_logits = D(fake, fake_labels)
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
            gen_labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)
            fake = G(z, gen_labels)
            g_logits = D(fake, gen_labels)
            g_loss = criterion(g_logits, torch.ones_like(g_logits))
            opt_G.zero_grad(set_to_none=True)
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
            "class_diversity": 0.0,
            "g_lr": opt_G.param_groups[0]["lr"],
            "d_lr": opt_D.param_groups[0]["lr"],
            "time_s": epoch_time,
        }

        if epoch % args.sample_every == 0 or epoch == args.epochs:
            G.eval()
            with torch.no_grad():
                fixed_raw = G(fixed_z, fixed_labels)
            fixed_imgs = (fixed_raw * 0.5 + 0.5).clamp(0, 1).cpu()
            render_digit_rows(
                fixed_imgs,
                sample_dir / f"epoch_{epoch:03d}.png",
                title=f"Epoch {epoch} - fixed z, rows = requested digit",
            )
            row["diversity"], row["class_diversity"] = diversity_metrics(fixed_imgs)
            torch.save(fixed_imgs, sample_dir / f"fixed_{epoch:03d}.pt")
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
            f"div {row['diversity']:.3f}/{row['class_diversity']:.3f} | "
            f"D lr {row['d_lr']:g}"
        )

        save_checkpoint(
            ckpt_dir / "last.pt", G, D, opt_G, opt_D, fixed_z, fixed_labels,
            epoch, args,
        )
        if epoch % 10 == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch:03d}.pt", G, D, opt_G, opt_D,
                fixed_z, fixed_labels, epoch, args,
            )

    # ----- final artefacts -----
    G.eval()
    torch.save(G.state_dict(), ckpt_dir / "generator.pt")
    torch.save(D.state_dict(), ckpt_dir / "discriminator.pt")

    with torch.no_grad():
        z = torch.randn(100, args.z_dim, device=device)
        labels = torch.arange(NUM_CLASSES, device=device).repeat_interleave(10)
        raw = G(z, labels)
        render_digit_rows(
            (raw * 0.5 + 0.5).clamp(0, 1).cpu(),
            out_dir / "final_samples.png",
            title="Conditional samples: each row is the requested digit",
        )

    plot_metrics(history, out_dir / "loss_curve.png")

    snapshots: list[tuple[int, torch.Tensor]] = []
    for f in sorted(sample_dir.glob("fixed_*.pt")):
        epoch = int(f.stem.split("_")[1])
        snapshots.append((epoch, torch.load(f, map_location="cpu")))
    save_conditional_progress(snapshots, out_dir / "progress.png", max_rows=10)
    print(f"Done. Outputs written to {out_dir.resolve()}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
