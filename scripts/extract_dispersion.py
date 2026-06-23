from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from _bootstrap import ROOT
from cell_auto.fitting import fit_continuum_dispersion
from cell_auto.io_utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract continuum dispersion fit.")
    parser.add_argument("--input", required=True, help="Dispersion summary JSON.")
    parser.add_argument("--output", default="results/dispersion_fit", help="Output prefix without suffix.")
    args = parser.parse_args()

    summary = load_json(ROOT / args.input if not args.input.startswith("/") else args.input)
    k_values = np.asarray(summary["k_values"], dtype=np.float64)
    omega_values = np.asarray(summary["omega_values"], dtype=np.float64)
    fit = fit_continuum_dispersion(k_values, omega_values)
    residual = omega_values**2 - (
        fit["m_fit_sq"] + fit["c_fit_sq"] * k_values**2
    )
    output = ROOT / args.output if not args.output.startswith("/") else Path(args.output)
    save_json(
        output.with_suffix(".json"),
        {"fit": fit, "delta_lv": residual.tolist(), "summary_input": str(args.input)},
    )
    rows = [
        {"k": float(k), "omega": float(omega), "delta_lv": float(delta)}
        for k, omega, delta in zip(k_values, omega_values, residual)
    ]
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["k", "omega", "delta_lv"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
