"""Use a local joint checkpoint on an unmodified sentence or passage."""
import argparse
import json
from pathlib import Path

from src.data.encode import Encoder
from src.data.io import config
from src.inference.joint import predict_text
from src.training.runtime import restore_best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    model, cfg, _, _ = restore_best(args.run)
    print(json.dumps(predict_text(model, Encoder(config("configs/data.yaml")), args.text, cfg),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
