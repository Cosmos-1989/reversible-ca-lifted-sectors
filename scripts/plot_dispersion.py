from __future__ import annotations

import argparse

import numpy as np

from _bootstrap import ROOT
from cell_auto.io_utils import load_json
from cell_auto.plotting import plot_dispersion


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dispersion figure.")
    parser.add_argument("--input", required=True, help="Dispersion summary JSON.")
    parser.add_argument("--output", required=True, help="Output path without suffix.")
    args = parser.parse_args()

    summary = load_json(ROOT / args.input if not args.input.startswith("/") else args.input)
    plot_dispersion(
        k_values=np.asarray(summary["k_values"], dtype=np.float64),
        omega_values=np.asarray(summary["omega_values"], dtype=np.float64),
        theory_values=np.asarray(summary["omega_theory"], dtype=np.float64),
        residual_values=np.asarray(summary["delta_lv"], dtype=np.float64),
        output_base=ROOT / args.output if not args.output.startswith("/") else args.output,
        title=summary["experiment"],
    )


if __name__ == "__main__":
    main()
