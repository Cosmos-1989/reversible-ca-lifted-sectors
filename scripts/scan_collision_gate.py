from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy

from _bootstrap import ROOT
from cell_auto.experiments import run_two_nonlinear_collision
from cell_auto.io_utils import ensure_dir, load_config, save_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan collision-gated quartic windows for Experiment E."
    )
    parser.add_argument("--config", required=True, help="Base YAML config path.")
    parser.add_argument(
        "--windows",
        default="1,3,5,9",
        help="Comma-separated odd window lengths centered at collision_start.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/two_collision_gate_scan",
        help="Directory for scan table and summary.",
    )
    args = parser.parse_args()

    base = load_config(ROOT / args.config if not args.config.startswith("/") else args.config)
    collision_start = int(base["simulation"]["collision_start"])
    period = int(base["clock"]["period"])
    windows = [int(item.strip()) for item in args.windows.split(",") if item.strip()]

    rows: list[dict[str, float | int | bool | str]] = []
    for window in windows:
        if window <= 0 or window % 2 == 0:
            raise ValueError(f"Window must be a positive odd integer, got {window}.")
        half = window // 2
        active = list(range(max(0, collision_start - half), min(period, collision_start + half + 1)))

        config = deepcopy(base)
        output_dir = ensure_dir(ROOT / args.output_dir / f"window_{window:02d}")
        config["output_dir"] = str(output_dir)
        config["clock"]["lambda_phi"] = active
        config["clock"]["lambda_chi"] = active
        config["clock"]["g"] = active

        summary = run_two_nonlinear_collision(config)
        rows.append(
            {
                "window": window,
                "active_start": active[0],
                "active_end": active[-1],
                "nowrap_pass": bool(summary["audit_interacting"]["nowrap_pass"]),
                "paired_consistent": bool(summary["audit_interacting"]["paired_consistent"]),
                "max_difference": float(summary["max_difference"]),
                "max_collision_excess": float(summary.get("max_collision_excess", 0.0)),
                "pre_collision_excess": float(summary.get("pre_collision_excess", 0.0)),
                "post_collision_excess": float(summary.get("post_collision_excess", 0.0)),
                "collision_gain": float(summary.get("collision_gain", 0.0)),
                "collision_enhancement_ratio": float(summary.get("collision_enhancement_ratio", 0.0)),
                "max_transfer_excess_ratio": float(summary.get("max_transfer_excess_ratio", 0.0)),
                "max_v_channel_excess": float(summary.get("max_v_channel_excess", 0.0)),
            }
        )

    rows.sort(
        key=lambda row: (
            bool(row["nowrap_pass"]) and bool(row["paired_consistent"]),
            float(row["collision_gain"]),
            float(row["max_collision_excess"]),
            float(row["max_difference"]),
        ),
        reverse=True,
    )

    output_root = ensure_dir(ROOT / args.output_dir)
    with (output_root / "gate_scan_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    save_json(
        output_root / "gate_scan_summary.json",
        {
            "base_config": args.config,
            "windows": windows,
            "best": rows[0],
            "rows": rows,
        },
    )

    print(json.dumps({"best": rows[0], "rows": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
