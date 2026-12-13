"""Prepare, check, rehearse or run the single preregistered campaign."""
import argparse

from src.evaluation.campaign import execute, freeze, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "check", "rehearse", "run"])
    action = parser.parse_args().action
    if action == "freeze":
        freeze()
    elif action == "check":
        lock = verify()
        print("Single-run amendment verified" if lock.get("authorization") else
              "Both approvals verified", lock["digest"])
    else:
        execute(rehearse=action == "rehearse")


if __name__ == "__main__":
    main()
