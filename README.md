# Reversible-CA Lorentz Numerical Experiments

This repository implements the numerical program described in
`emergent_lorentz_rca_advanced.tex` for reversible cellular automata with an
emergent Lorentz-symmetric infrared sector.

## Scope

The project currently provides:

- exact finite-state updates for the one-species RKG-CA;
- exact finite-state updates for the interacting two-species automaton;
- lifted integer evolution and paired `mod`/`lifted` consistency checks;
- no-wrap auditing for every lifted or paired run;
- Fourier-mode spectroscopy, gap fitting, causal-cone diagnostics, and
  nonlinear branch-transfer observables;
- command-line experiment scripts for experiments A-E from the manuscript;
- plotting scripts that generate both `.png` and `.pdf` figures;
- pytest coverage for reversibility, translation invariance, no-wrap
  consistency, frequency extraction, and the heavy-branch gap.

The optional clocked extension is implemented in a minimal synchronized form.
It supports duty-cycled gradient and interaction kicks for exploratory
multi-speed experiments.

## Layout

```text
configs/   Default YAML experiment configurations
results/   Generated outputs and summary report
scripts/   Command-line entry points for simulations, extraction, and plotting
src/       Numerical kernels, observables, fitting, plotting, and I/O helpers
tests/     Pytest suite
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Typical Workflow

Run a simulation:

```bash
python scripts/run_single.py --config configs/single_gap.yaml
python scripts/run_two_species.py --config configs/two_locked.yaml
```

Extract summaries:

```bash
python scripts/extract_gap.py --input results/single_gap_scaling/gap_scaling_summary.json
python scripts/extract_dispersion.py --input results/single_dispersion/single_dispersion_summary.json
```

Generate figures:

```bash
python scripts/plot_gap.py --input results/single_gap_scaling/gap_fit.json --output results/fig_single_gap_scaling
python scripts/plot_dispersion.py --input results/single_dispersion/single_dispersion_summary.json --output results/fig_single_dispersion
python scripts/plot_causal.py --input results/single_causal_cone/causal_cone_summary.json --output results/fig_single_causal_cone
python scripts/plot_two_species.py --input results/two_locked_branches/two_locked_summary.json --output results/fig_two_species_locked_branches
python scripts/plot_two_species.py --input results/two_nonlinear_collision/two_collision_summary.json --output results/fig_two_species_nonlinear_collision
```

Produce the project-level summary:

```bash
python scripts/generate_summary.py --results-dir results --output results/summary.md
```

## Notes on Exactness

- Ontological updates are always performed with integer arrays.
- Floating point is only used for FFTs, fits, and plotting.
- Couplings in the base automata are integer-valued to preserve exact modular
  updates.
- The optional clocked extension can realize effective rational couplings by
  activating selected kicks on a subset of phases in a period.

## Main Output Files

- `run_metadata.json`: config, command line, timing, no-wrap audit
- `*.npz`: raw trajectories or summary arrays
- `*.json`: extracted observables and fitted parameters
- `*.csv`: tabular summaries for scans
- `results/summary.md`: short experiment report
