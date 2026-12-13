"""Export an already completed test campaign without running models."""
import argparse

from src.reporting.heldout import export


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-predictions", action="store_true",
                        help="Compare saved E2, selective E5 and E6b spans without gold.")
    print(export(parser.parse_args().audit_predictions))
