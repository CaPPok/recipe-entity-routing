"""Member B joint baseline. Smoke mode is always isolated from E1."""
import argparse
from pathlib import Path

from src.training.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/joint.yaml")
    parser.add_argument("--seed", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Random BERT, 128 train windows, one epoch")
    mode.add_argument("--resume", type=Path, help="Incomplete run directory. Reuses its resolved config.")
    args = parser.parse_args()
    if args.resume and args.seed is not None:
        parser.error("Resume uses the recorded seed")
    train(args.config, args.seed, args.smoke, args.resume)


if __name__ == "__main__":
    main()
