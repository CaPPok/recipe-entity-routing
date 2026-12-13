"""Replicate supplementary validation points, example predictions and ablations."""
import argparse

from src.data.io import config
from src.evaluation.analysis import analyze
from src.evaluation.study import STUDY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    study = config(STUDY)
    for seed in args.seeds or study["seeds"]:
        analyze(study, seed)


if __name__ == "__main__":
    main()
