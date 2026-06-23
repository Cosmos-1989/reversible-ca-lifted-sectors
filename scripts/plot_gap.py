from __future__ import annotations

import argparse

import numpy as np

from _bootstrap import ROOT
from cell_auto.io_utils import load_json
from cell_auto.plotting import plot_gap_scaling


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot gap scaling figure.")
    parser.add_argument("--input", required=True, help="Gap scaling summary JSON.")
    parser.add_argument("--output", required=True, help="Output path without suffix.")
    args = parser.parse_args()

    summary = load_json(ROOT / args.input if not args.input.startswith("/") else args.input)
    L_values = np.asarray(summary["L_values"], dtype=np.float64)
    omega_values = np.asarray(summary["omega_values"], dtype=np.float64)
    theory_values = np.asarray(summary["omega_theory"], dtype=np.float64)
    fit = summary["fit"]
    plot_gap_scaling(
        L_values=L_values,
        omega_values=omega_values,
        theory_values=theory_values,
        fit_prefactor=float(fit["prefactor"]),
        fit_exponent=float(fit["exponent"]),
        output_base=ROOT / args.output if not args.output.startswith("/") else args.output,
        nowrap_mask=np.asarray(summary["nowrap_pass"], dtype=bool),
    )


if __name__ == "__main__":
    main()
