"""Run a joint, full-KA or routed checkpoint on an unmodified passage."""
import argparse
import json
from pathlib import Path

from src.data.encode import Encoder
from src.data.io import config
from src.inference.selective import passage
from src.training.router import load_router, train_priors
from src.training.runtime import restore_best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--router", type=Path)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--k", type=int, choices=range(1, 11))
    args = parser.parse_args()
    model, cfg, release, _ = restore_best(args.run)
    options = {}
    if args.router or args.k or args.threshold is not None:
        if cfg["experiment"] != "E2":
            parser.error("Routing requires a full E2 checkpoint")
        if args.router and args.threshold is not None and args.k is None and 0 <= args.threshold <= 1:
            options.update(router=load_router(args.router, release, cfg["seed"]), threshold=args.threshold)
        elif args.k and not args.router and args.threshold is None:
            options["fixed"] = train_priors(release)[0][:args.k]
        else:
            parser.error("Use --router with --threshold in [0,1], or --k alone")
    result = passage(model, Encoder(config("configs/data.yaml")), cfg, args.text, **options)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
