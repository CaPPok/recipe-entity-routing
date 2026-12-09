"""Regenerate gold EDA and optional bounded Silver diagnostics."""
import argparse

from src.data.eda import run_eda
from src.data.io import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--split", choices=("train","val"), default="train")
    parser.add_argument("--download-silver", action="store_true")
    args = parser.parse_args()
    print(run_eda(config(args.config), args.split, args.download_silver))


if __name__ == "__main__":
    main()
