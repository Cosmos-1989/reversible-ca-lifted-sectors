from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from _bootstrap import ROOT
from cell_auto.io_utils import load_json
from cell_auto.plotting import plot_causal_cone


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot causal-cone figure.")
    parser.add_argument("--input", required=True, help="Causal summary JSON.")
    parser.add_argument("--output", required=True, help="Output path without suffix.")
    parser.add_argument("--data", default=None, help="Optional explicit .npz path.")
    args = parser.parse_args()

    summary = load_json(ROOT / args.input if not args.input.startswith("/") else args.input)
    if args.data is None:
        data_path = (ROOT / args.input).with_name("causal_cone_data.npz") if not args.input.startswith("/") else Path(args.input).with_name("causal_cone_data.npz")
    else:
        data_path = ROOT / args.data if not args.data.startswith("/") else Path(args.data)
    payload = np.load(data_path)
    plot_causal_cone(
        diff_history=payload["diff_history"],
        front_positions=np.asarray(summary["front_positions"], dtype=np.int64),
        output_base=ROOT / args.output if not args.output.startswith("/") else args.output,
    )


if __name__ == "__main__":
    main()
