"""Measure supplementary validation latency and stage profiles."""
from src.data.io import config
from src.evaluation.efficiency import run_efficiency
from src.evaluation.study import STUDY

if __name__ == "__main__":
    run_efficiency(config(STUDY))
