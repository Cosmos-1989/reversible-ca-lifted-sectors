from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _bootstrap import ROOT
from cell_auto.io_utils import load_json
from cell_auto.plotting import plot_two_collision, plot_two_locked


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot two-species figures.")
    parser.add_argument("--input", required=True, help="Two-species summary JSON.")
    parser.add_argument("--output", required=True, help="Output path without suffix.")
    parser.add_argument("--data", default=None, help="Optional explicit .npz path.")
    args = parser.parse_args()

    summary = load_json(ROOT / args.input if not args.input.startswith("/") else args.input)
    output = ROOT / args.output if not args.output.startswith("/") else args.output
    if summary["experiment"] == "locked_branches":
        plot_two_locked(
            k_values=np.asarray(summary["k_values"], dtype=np.float64),
            omega_u=np.asarray(summary["omega_u"], dtype=np.float64),
            omega_v=np.asarray(summary["omega_v"], dtype=np.float64),
            theory_u=np.asarray(summary["omega_u_theory"], dtype=np.float64),
            theory_v=np.asarray(summary["omega_v_theory"], dtype=np.float64),
            output_base=output,
        )
        return
    if summary["experiment"] == "nonlinear_collision":
        if args.data is None:
            data_path = (ROOT / args.input).with_name("two_collision_data.npz") if not args.input.startswith("/") else Path(args.input).with_name("two_collision_data.npz")
        else:
            data_path = ROOT / args.data if not args.data.startswith("/") else Path(args.data)
        payload = np.load(data_path)
        plot_two_collision(
            u_history=payload["u_interacting"],
            transfer_ratio=payload["transfer_ratio"],
            output_base=output,
        )
        return
    raise ValueError(f"Unsupported experiment for plotting: {summary['experiment']}")


if __name__ == "__main__":
    main()
