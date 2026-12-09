"""Assign gold splits, or publish the encoded dataset after EDA."""
import argparse

from src.data.eda import run_eda
from src.data.io import config
from src.data.pipeline import split_gold
from src.data.release import build_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--stage", choices=("split","encode","all"), default="all")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.stage in ("split", "all"):
        print(split_gold(cfg))
    if args.stage == "all":
        print(run_eda(cfg))
    if args.stage in ("encode", "all"):
        print(build_release(cfg))


if __name__ == "__main__":
    main()
