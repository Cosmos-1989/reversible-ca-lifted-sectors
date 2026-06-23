from __future__ import annotations

import argparse
import json

from _bootstrap import ROOT
from cell_auto.experiments import run_two_species_experiment
from cell_auto.io_utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-species RCA experiments.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(ROOT / args.config if not args.config.startswith("/") else args.config)
    summary = run_two_species_experiment(config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
