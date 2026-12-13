"""Regenerate the validation trade-off figure from a completed comparison."""
import argparse
from pathlib import Path

from src.evaluation.figure import plot_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    plot_comparison(parser.parse_args().run)


if __name__ == "__main__":
    main()
