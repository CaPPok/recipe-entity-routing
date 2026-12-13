"""Run a supplementary validation comparison without changing the primary selection."""
import argparse
from pathlib import Path

from src.evaluation.paired import paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    paired(args.comparison, args.threshold)


if __name__ == "__main__":
    main()
