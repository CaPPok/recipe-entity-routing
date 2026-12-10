"""Check CUDA and BERT forward/backward in FP32 and AMP without training."""
import argparse
import json
from pathlib import Path

from src.utils.cuda_smoke import check_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(check_cuda(), indent=2, sort_keys=True)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
