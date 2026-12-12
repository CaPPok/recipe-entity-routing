"""Reload an E1 checkpoint and verify the entire validation prediction stream."""
import argparse
import json
from pathlib import Path

from src.training.trainer import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", choices=["val"], default="val")
    args = parser.parse_args()
    print(json.dumps(replay(args.run), indent=2))


if __name__ == "__main__":
    main()
