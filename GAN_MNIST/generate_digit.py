"""Generate images of a requested digit with the conditional generator.

Examples:
    python generate_digit.py --digit 7 --num 10
    python generate_digit.py --digit 3 --num 100 --out outputs_cgan/digit_3.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from cgan_mnist import ConditionalGenerator
from gan_mnist import render_grid

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a requested digit (0-9) with a conditional DCGAN"
    )
    parser.add_argument(
        "--digit", type=int, default=None,
        help="digit to generate (0-9); if omitted, the program asks for it",
    )
    parser.add_argument("--num", type=int, default=10, help="number of samples")
    default_ckpt = BASE_DIR / "outputs_cgan" / "checkpoints" / "generator.pt"
    if not default_ckpt.exists():
        alt = BASE_DIR / "outputs_cgan" / "checkpoints" / "last.pt"
        if alt.exists():
            default_ckpt = alt
    parser.add_argument("--checkpoint", type=str, default=str(default_ckpt))
    parser.add_argument("--z-dim", type=int, default=100)
    parser.add_argument("--label-dim", type=int, default=50, help="must match training")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    if args.digit is None:
        try:
            args.digit = int(input("Enter digit to generate (0-9): ").strip())
        except ValueError:
            raise SystemExit("Please enter an integer between 0 and 9.")
    if not 0 <= args.digit <= 9:
        raise SystemExit("--digit / 输入必须是 0-9")
    if args.num < 1:
        raise SystemExit("--num must be at least 1")

    device = torch.device(args.device)
    generator = ConditionalGenerator(args.z_dim, label_dim=args.label_dim).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "G" in state:
        state = state["G"]  # full training checkpoint (last.pt / epoch_XXX.pt)
    generator.load_state_dict(state)
    generator.eval()

    g = torch.Generator(device=device).manual_seed(args.seed)
    z = torch.randn(args.num, args.z_dim, device=device, generator=g)
    labels = torch.full((args.num,), args.digit, dtype=torch.long, device=device)
    images = generator(z, labels)

    out = (
        Path(args.out)
        if args.out
        else BASE_DIR / "outputs_cgan" / f"digit_{args.digit}.png"
    )
    if args.num <= 5:
        nrow = args.num
    elif args.num <= 10:
        nrow = 5
    elif args.num <= 100:
        nrow = 10
    else:
        nrow = int(math.ceil(math.sqrt(args.num)))
    render_grid(
        images,
        out,
        nrow=nrow,
        title=f"Requested digit: {args.digit} ({args.num} samples)",
    )
    print(f"Saved {args.num} samples of digit {args.digit} to {out.resolve()}")


if __name__ == "__main__":
    main()
