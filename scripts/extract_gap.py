from __future__ import annotations

import argparse
import csv
from pathlib import Path

from _bootstrap import ROOT
from cell_auto.fitting import fit_power_law
from cell_auto.io_utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract gap-scaling fit from summary JSON.")
    parser.add_argument("--input", required=True, help="Gap scaling summary JSON.")
    parser.add_argument("--output", default="results/gap_fit", help="Output prefix without suffix.")
    args = parser.parse_args()

    summary = load_json(ROOT / args.input if not args.input.startswith("/") else args.input)
    rows = [
        {"L": L, "omega": omega, "nowrap_pass": nowrap}
        for L, omega, nowrap in zip(
            summary["L_values"],
            summary["omega_values"],
            summary["nowrap_pass"],
        )
    ]
    valid_rows = [row for row in rows if row["nowrap_pass"]]
    fit = fit_power_law(
        [row["L"] for row in valid_rows],
        [row["omega"] for row in valid_rows],
    )
    output = ROOT / args.output if not args.output.startswith("/") else Path(args.output)
    save_json(output.with_suffix(".json"), {"fit": fit, "summary_input": str(args.input)})
    with output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["L", "omega", "nowrap_pass"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
