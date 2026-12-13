"""Select validation operating points and benchmark all seven methods."""
import argparse
from pathlib import Path

from src.data.io import config
from src.evaluation.comparison import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--ka", type=Path, required=True)
    parser.add_argument("--routers", type=Path, nargs=4, required=True)
    parser.add_argument("--config", default="configs/routing.yaml")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    plan = config(args.config)
    if args.seed is not None:
        plan["seed"] = args.seed
    runs = {"E1": args.joint, "E2": args.ka}
    for path in args.routers:
        name = config(path / "config.yaml")["experiment"]
        if name not in plan["variants"] or name in runs:
            parser.error(f"Unexpected or duplicate router {name}")
        runs[name] = path
    compare(runs, plan)


if __name__ == "__main__":
    main()
