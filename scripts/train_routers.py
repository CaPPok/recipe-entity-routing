"""Run the four predeclared selector objectives with matched initialization."""
import argparse

from src.data.io import config
from src.training.router import train_routers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/routing.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true", help="Run E5 on 128 train sentences for one epoch")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    base = config("configs/full_ka.yaml")
    train_routers(cfg, {k: base[k] for k in ("device", "backbone", "revision", "release_id")}, args.smoke)


if __name__ == "__main__":
    main()
