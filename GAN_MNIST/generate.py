"""Generate digit samples from a trained generator checkpoint.

Example:
    python generate.py --checkpoint outputs/checkpoints/generator.pt --num 100
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from gan_mnist import Generator, render_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample digits from a trained DCGAN generator")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/generator.pt")
    parser.add_argument("--num", type=int, default=100)
    parser.add_argument("--z-dim", type=int, default=100)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=str, default="outputs/generated.png")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    generator = Generator(args.z_dim).to(device)
    generator.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    generator.eval()

    g = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.randn(args.num, args.z_dim, device=device, generator=g)
    images = generator(z)
    nrow = int(math.ceil(math.sqrt(args.num)))
    render_grid(images, Path(args.out), nrow=nrow, title=f"Generated digits ({args.num} samples)")
    print(f"Saved {args.num} samples to {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
