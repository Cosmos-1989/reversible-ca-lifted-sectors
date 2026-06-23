from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import ROOT
from cell_auto.io_utils import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate results/summary.md from summary JSON files.")
    parser.add_argument("--results-dir", default="results", help="Results root directory.")
    parser.add_argument("--output", default="results/summary.md", help="Markdown output path.")
    args = parser.parse_args()

    results_dir = ROOT / args.results_dir if not args.results_dir.startswith("/") else Path(args.results_dir)
    output = ROOT / args.output if not args.output.startswith("/") else Path(args.output)
    lines = ["# Experiment Summary", ""]

    for path in sorted(results_dir.rglob("*_summary.json")):
        summary = load_json(path)
        lines.append(f"## {summary['experiment']}")
        lines.append(f"- Source: `{path.relative_to(ROOT)}`")
        if summary["experiment"] == "gap_scaling":
            lines.append(f"- Fitted z: {summary['fit']['exponent']:.6f}")
            lines.append(f"- L values: {summary['L_values']}")
        elif summary["experiment"] == "dispersion":
            lines.append(f"- Fitted mass: {summary['continuum_fit']['m_fit']:.6f}")
            lines.append(f"- Fitted speed: {summary['continuum_fit']['c_fit']:.6f}")
        elif summary["experiment"] == "causal_cone":
            lines.append(f"- Max front violation: {summary['max_front_violation']}")
        elif summary["experiment"] == "locked_branches":
            lines.append(f"- Eta: {summary['eta']}")
            lines.append(f"- Light branch samples: {summary['omega_u']}")
        elif summary["experiment"] == "nonlinear_collision":
            lines.append(
                f"- Peak branch transfer: {max(summary['transfer_ratio']) if summary['transfer_ratio'] else 0.0:.6f}"
            )
        elif summary["experiment"] == "velocity_locking":
            lines.append(f"- Delta c samples: {summary['delta_c']}")
        lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
