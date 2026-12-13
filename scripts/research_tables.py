"""Publish validation tables and figures. Supply two analysis folders and one efficiency folder."""
import argparse
from pathlib import Path

from src.evaluation.reporting import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", nargs=2, type=Path, required=True)
    parser.add_argument("--efficiency", type=Path, required=True)
    args = parser.parse_args()
    build(args.analysis, args.efficiency)


if __name__ == "__main__":
    main()
