"""Verify pinned inputs and audit gold recipes and duplicate candidates."""
import argparse

from src.data.io import config
from src.data.pipeline import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(audit(config(args.config), args.download))


if __name__ == "__main__":
    main()
