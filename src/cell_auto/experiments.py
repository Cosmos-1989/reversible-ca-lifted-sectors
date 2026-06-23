from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .clocks import ClockSchedule
from .fitting import (
    estimate_frequency_fft,
    estimate_frequency_phase,
    estimate_frequency_recurrence,
    fit_continuum_dispersion,
    fit_power_law,
    quasifrequency_theory_locked_v,
    quasifrequency_theory_single,
    reconcile_frequency,
)
from .initial_conditions import (
    compact_support_state,
    counter_propagating_packets,
    gaussian_wave_packet,
    locked_branch_packet,
    locked_branch_mode,
    single_fourier_mode,
)
from .io_utils import build_run_metadata, ensure_dir, save_json, save_npz
from .lifted import simulate_single, simulate_two_species
from .models import SingleSpeciesParams, TwoSpeciesParams
from .observables import (
    branch_transfer_ratio,
    difference_norm_single,
    front_positions,
    mode_timeseries,
    rotate_uv,
)


def run_single_experiment(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    if experiment == "gap_scaling":
        return run_gap_scaling(config)
    if experiment == "dispersion":
        return run_single_dispersion(config)
    if experiment == "causal_cone":
        return run_single_causal_cone(config)
    raise ValueError(f"Unsupported single-species experiment: {experiment}")


def run_two_species_experiment(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    if experiment == "locked_branches":
        return run_two_locked_branches(config)
    if experiment == "nonlinear_collision":
        return run_two_nonlinear_collision(config)
    if experiment == "velocity_locking":
        return run_velocity_locking(config)
    raise ValueError(f"Unsupported two-species experiment: {experiment}")


def run_gap_scaling(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    model = config["model"]
    sim = config["simulation"]
    init = config["initial_condition"]
    mode = sim.get("mode", "paired")
    save_stride = int(sim.get("save_stride", 1))
    mode_number = int(init.get("mode_number", 1))

    rows: list[dict[str, Any]] = []
    for L in model["L_values"]:
        params = SingleSpeciesParams(L=int(L), N=int(model["N"]), m0_sq=int(model["m0_sq"]))
        steps = int(sim.get("steps", sim.get("steps_factor", 6) * params.L))
        phi0, pi0 = single_fourier_mode(
            L=params.L,
            amplitude=int(init["amplitude"]),
            mode_number=mode_number,
            m0_sq=params.m0_sq,
            phase=float(init.get("phase", 0.0)),
            direction=str(init.get("direction", "forward")),
        )
        result = simulate_single(params, phi0, pi0, steps=steps, mode=mode, save_stride=save_stride)
        history = _history(result, "phi")
        times = result["times"].astype(np.float64)
        series = mode_timeseries(history, mode_number)
        start = max(1, len(times) // 4)
        recur_est = estimate_frequency_recurrence(series[start:])
        phase_est = estimate_frequency_phase(series[start:], times[start:])
        fft_est = estimate_frequency_fft(series[start:])
        recon = {"omega": recur_est["omega"], "spread": float("nan")}
        theory = float(quasifrequency_theory_single(2.0 * np.pi * mode_number / params.L, params.m0_sq))
        rows.append(
            {
                "L": params.L,
                "omega_recurrence": recur_est["omega"],
                "omega_phase": phase_est["omega"],
                "omega_fft": fft_est["omega"],
                "omega": recon["omega"],
                "omega_spread": recon["spread"],
                "omega_theory": theory,
                "nowrap_pass": bool(_audit(result).get("nowrap_pass", False)),
                "paired_consistent": bool(_audit(result).get("paired_consistent", False)),
            }
        )

    rows = sorted(rows, key=lambda item: item["L"])
    L_values = np.asarray([row["L"] for row in rows], dtype=np.float64)
    omega_values = np.asarray([row["omega"] for row in rows], dtype=np.float64)
    omega_theory = np.asarray([row["omega_theory"] for row in rows], dtype=np.float64)
    nowrap_pass = np.asarray([row["nowrap_pass"] for row in rows], dtype=bool)
    paired_consistent = np.asarray([row["paired_consistent"] for row in rows], dtype=bool)
    fit = fit_power_law(L_values[nowrap_pass], omega_values[nowrap_pass]) if np.any(nowrap_pass) else {
        "prefactor": float("nan"),
        "exponent": float("nan"),
    }
    summary = {
        "experiment": "gap_scaling",
        "L_values": L_values.tolist(),
        "omega_values": omega_values.tolist(),
        "omega_theory": omega_theory.tolist(),
        "nowrap_pass": nowrap_pass.tolist(),
        "paired_consistent": paired_consistent.tolist(),
        "fit": fit,
    }
    _write_csv(output_dir / "gap_scaling_table.csv", rows)
    save_json(output_dir / "gap_scaling_summary.json", summary)
    save_json(output_dir / "run_metadata.json", build_run_metadata(config, {"scans": rows}))
    save_npz(
        output_dir / "gap_scaling_data.npz",
        L_values=L_values,
        omega_values=omega_values,
        omega_theory=omega_theory,
        nowrap_pass=nowrap_pass,
    )
    return summary


def run_single_dispersion(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    model = config["model"]
    sim = config["simulation"]
    init = config["initial_condition"]
    params = SingleSpeciesParams(L=int(model["L"]), N=int(model["N"]), m0_sq=int(model["m0_sq"]))
    steps = int(sim["steps"])
    save_stride = int(sim.get("save_stride", 1))

    rows: list[dict[str, Any]] = []
    for mode_number in model["mode_numbers"]:
        k = 2.0 * np.pi * int(mode_number) / params.L
        phi0, pi0 = single_fourier_mode(
            L=params.L,
            amplitude=int(init["amplitude"]),
            mode_number=int(mode_number),
            m0_sq=params.m0_sq,
            phase=float(init.get("phase", 0.0)),
            direction=str(init.get("direction", "forward")),
        )
        result = simulate_single(params, phi0, pi0, steps=steps, mode=sim.get("mode", "paired"), save_stride=save_stride)
        history = _history(result, "phi")
        times = result["times"].astype(np.float64)
        series = mode_timeseries(history, int(mode_number))
        start = max(1, len(times) // 4)
        recur_est = estimate_frequency_recurrence(series[start:])
        phase_est = estimate_frequency_phase(series[start:], times[start:])
        fft_est = estimate_frequency_fft(series[start:])
        recon = {"omega": recur_est["omega"], "spread": float("nan")}
        theory = float(quasifrequency_theory_single(k, params.m0_sq))
        rows.append(
            {
                "mode_number": int(mode_number),
                "k": k,
                "omega": recon["omega"],
                "omega_recurrence": recur_est["omega"],
                "omega_phase": phase_est["omega"],
                "omega_fft": fft_est["omega"],
                "omega_theory": theory,
                "nowrap_pass": bool(_audit(result).get("nowrap_pass", False)),
            }
        )

    rows = sorted(rows, key=lambda item: item["mode_number"])
    k_values = np.asarray([row["k"] for row in rows], dtype=np.float64)
    omega_values = np.asarray([row["omega"] for row in rows], dtype=np.float64)
    omega_theory = np.asarray([row["omega_theory"] for row in rows], dtype=np.float64)
    nowrap_pass = np.asarray([row["nowrap_pass"] for row in rows], dtype=bool)
    fit = fit_continuum_dispersion(k_values, omega_values)
    residual = omega_values**2 - (
        fit["m_fit_sq"] + fit["c_fit_sq"] * k_values**2
    )
    summary = {
        "experiment": "dispersion",
        "L": params.L,
        "m0_sq": params.m0_sq,
        "mode_numbers": [row["mode_number"] for row in rows],
        "k_values": k_values.tolist(),
        "omega_values": omega_values.tolist(),
        "omega_theory": omega_theory.tolist(),
        "nowrap_pass": nowrap_pass.tolist(),
        "continuum_fit": fit,
        "delta_lv": residual.tolist(),
    }
    _write_csv(output_dir / "single_dispersion_table.csv", rows)
    save_json(output_dir / "single_dispersion_summary.json", summary)
    save_json(output_dir / "run_metadata.json", build_run_metadata(config, {"scans": rows}))
    save_npz(
        output_dir / "single_dispersion_data.npz",
        k_values=k_values,
        omega_values=omega_values,
        omega_theory=omega_theory,
        delta_lv=residual,
    )
    return summary


def run_single_causal_cone(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    model = config["model"]
    sim = config["simulation"]
    init = config["initial_condition"]
    perturb = config["perturbation"]
    params = SingleSpeciesParams(L=int(model["L"]), N=int(model["N"]), m0_sq=int(model["m0_sq"]))

    base_phi, base_pi = compact_support_state(
        L=params.L,
        site=int(init["site"]),
        amplitude=int(init["amplitude"]),
        width=int(init.get("width", 1)),
        field=str(perturb.get("field", "phi")),
    )
    pert_phi = base_phi.copy()
    pert_pi = base_pi.copy()
    if perturb.get("field", "phi") == "phi":
        pert_phi[int(perturb["site"]) % params.L] += int(perturb["amplitude"])
    else:
        pert_pi[int(perturb["site"]) % params.L] += int(perturb["amplitude"])

    result_a = simulate_single(params, base_phi, base_pi, steps=int(sim["steps"]), mode=sim.get("mode", "paired"), save_stride=int(sim.get("save_stride", 1)))
    result_b = simulate_single(params, pert_phi, pert_pi, steps=int(sim["steps"]), mode=sim.get("mode", "paired"), save_stride=int(sim.get("save_stride", 1)))

    phi_key = "phi_mod" if result_a["phi_mod"] is not None else "phi_lifted"
    pi_key = "pi_mod" if result_a["pi_mod"] is not None else "pi_lifted"
    diff = difference_norm_single(
        result_a[phi_key],
        result_a[pi_key],
        result_b[phi_key],
        result_b[pi_key],
        modulus=params.N if phi_key == "phi_mod" else None,
    )
    fronts = front_positions(diff, origin=int(perturb["site"]))
    summary = {
        "experiment": "causal_cone",
        "front_positions": fronts.tolist(),
        "times": result_a["times"].tolist(),
        "max_front_violation": int(np.max(fronts - result_a["times"])),
        "audit_a": result_a["audit"],
        "audit_b": result_b["audit"],
    }
    save_json(output_dir / "causal_cone_summary.json", summary)
    save_json(output_dir / "run_metadata.json", build_run_metadata(config, {"audit_a": result_a["audit"], "audit_b": result_b["audit"]}))
    save_npz(output_dir / "causal_cone_data.npz", diff_history=diff, times=result_a["times"], front_positions=fronts)
    return summary


def run_two_locked_branches(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    model = config["model"]
    sim = config["simulation"]
    init = config["initial_condition"]
    params = TwoSpeciesParams(
        L=int(model["L"]),
        N=int(model["N"]),
        m_phi_sq=int(model["m_phi_sq"]),
        m_chi_sq=int(model["m_chi_sq"]),
        eta=int(model["eta"]),
        lambda_phi=int(model["lambda_phi"]),
        lambda_chi=int(model["lambda_chi"]),
        g=int(model["g"]),
    )

    rows_u: list[dict[str, Any]] = []
    rows_v: list[dict[str, Any]] = []
    branch_cfg = config.get("branch_settings", {})
    for branch, target_rows in (("u", rows_u), ("v", rows_v)):
        branch_opts = branch_cfg.get(branch, {})
        amplitude = int(branch_opts.get("amplitude", init["amplitude"]))
        steps = int(branch_opts.get("steps", sim["steps"]))
        for mode_number in model["mode_numbers"]:
            phi0, pi0, chi0, rho0 = locked_branch_mode(
                L=params.L,
                amplitude=amplitude,
                mode_number=int(mode_number),
                branch=branch,
                eta=params.eta,
                phase=float(init.get("phase", 0.0)),
                direction=str(init.get("direction", "forward")),
            )
            result = simulate_two_species(
                params,
                phi0,
                pi0,
                chi0,
                rho0,
                steps=steps,
                mode=sim.get("mode", "paired"),
                save_stride=int(sim.get("save_stride", 1)),
            )
            phi_hist = _history(result, "phi")
            chi_hist = _history(result, "chi")
            u_hist, v_hist = rotate_uv(phi_hist, chi_hist)
            target = u_hist if branch == "u" else v_hist
            series = mode_timeseries(target, int(mode_number))
            times = result["times"].astype(np.float64)
            start = int(branch_opts.get("trim_start", max(1, len(times) // 4)))
            recur_est = estimate_frequency_recurrence(series[start:])
            phase_est = estimate_frequency_phase(series[start:], times[start:])
            fft_est = estimate_frequency_fft(series[start:])
            recon = {"omega": recur_est["omega"], "spread": float("nan")}
            k = 2.0 * np.pi * int(mode_number) / params.L
            theory = float(abs(k) if branch == "u" else quasifrequency_theory_locked_v(k, params.eta))
            target_rows.append(
                {
                    "mode_number": int(mode_number),
                    "k": k,
                    "omega": recon["omega"],
                    "omega_recurrence": recur_est["omega"],
                    "omega_phase": phase_est["omega"],
                    "omega_fft": fft_est["omega"],
                    "omega_theory": theory,
                    "nowrap_pass": bool(_audit(result).get("nowrap_pass", False)),
                }
            )

    rows_u = sorted(rows_u, key=lambda item: item["mode_number"])
    rows_v = sorted(rows_v, key=lambda item: item["mode_number"])
    summary = {
        "experiment": "locked_branches",
        "eta": params.eta,
        "k_values": [row["k"] for row in rows_u],
        "omega_u": [row["omega"] for row in rows_u],
        "omega_v": [row["omega"] for row in rows_v],
        "omega_u_theory": [row["omega_theory"] for row in rows_u],
        "omega_v_theory": [row["omega_theory"] for row in rows_v],
    }
    _write_csv(output_dir / "two_locked_u_table.csv", rows_u)
    _write_csv(output_dir / "two_locked_v_table.csv", rows_v)
    save_json(output_dir / "two_locked_summary.json", summary)
    save_json(output_dir / "run_metadata.json", build_run_metadata(config, {"u_rows": rows_u, "v_rows": rows_v}))
    save_npz(
        output_dir / "two_locked_data.npz",
        k_values=np.asarray(summary["k_values"], dtype=np.float64),
        omega_u=np.asarray(summary["omega_u"], dtype=np.float64),
        omega_v=np.asarray(summary["omega_v"], dtype=np.float64),
        omega_u_theory=np.asarray(summary["omega_u_theory"], dtype=np.float64),
        omega_v_theory=np.asarray(summary["omega_v_theory"], dtype=np.float64),
    )
    return summary


def run_two_nonlinear_collision(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    model = config["model"]
    sim = config["simulation"]
    init = config["initial_condition"]
    schedule = ClockSchedule.from_mapping(config.get("clock"))
    params = TwoSpeciesParams(
        L=int(model["L"]),
        N=int(model["N"]),
        m_phi_sq=int(model["m_phi_sq"]),
        m_chi_sq=int(model["m_chi_sq"]),
        eta=int(model["eta"]),
        lambda_phi=int(model["lambda_phi"]),
        lambda_chi=int(model["lambda_chi"]),
        g=int(model["g"]),
    )
    control = TwoSpeciesParams(
        L=params.L,
        N=params.N,
        m_phi_sq=params.m_phi_sq,
        m_chi_sq=params.m_chi_sq,
        eta=params.eta,
        lambda_phi=0,
        lambda_chi=0,
        g=0,
    )
    init_kind = str(init.get("kind", "counter_packets"))
    if init_kind == "counter_locked_packets":
        left_packet = locked_branch_packet(
            L=params.L,
            amplitude=int(init["amplitude"]),
            center=float(init["left_center"]),
            width=float(init["width"]),
            carrier_mode=int(init["carrier_mode"]),
            branch=str(init.get("branch", "u")),
            eta=params.eta,
        )
        right_packet = locked_branch_packet(
            L=params.L,
            amplitude=int(init["amplitude"]),
            center=float(init["right_center"]),
            width=float(init["width"]),
            carrier_mode=-int(init["carrier_mode"]),
            branch=str(init.get("branch", "u")),
            eta=params.eta,
        )
        phi0 = left_packet[0] + right_packet[0]
        pi0 = left_packet[1] + right_packet[1]
        chi0 = left_packet[2] + right_packet[2]
        rho0 = left_packet[3] + right_packet[3]
    else:
        phi0, pi0, chi0, rho0 = counter_propagating_packets(
            L=params.L,
            amplitude=int(init["amplitude"]),
            width=float(init["width"]),
            left_center=float(init["left_center"]),
            right_center=float(init["right_center"]),
            carrier_mode=int(init["carrier_mode"]),
        )

    seed_cfg = config.get("symmetry_breaking_seed")
    if seed_cfg is not None:
        seed_phi, seed_pi, seed_chi, seed_rho = locked_branch_mode(
            L=params.L,
            amplitude=int(seed_cfg["amplitude"]),
            mode_number=int(seed_cfg["mode_number"]),
            branch=str(seed_cfg.get("branch", "v")),
            eta=params.eta,
            phase=float(seed_cfg.get("phase", 0.0)),
            direction=str(seed_cfg.get("direction", "forward")),
        )
        phi0 = phi0 + seed_phi
        pi0 = pi0 + seed_pi
        chi0 = chi0 + seed_chi
        rho0 = rho0 + seed_rho
    result_int = simulate_two_species(
        params,
        phi0,
        pi0,
        chi0,
        rho0,
        steps=int(sim["steps"]),
        mode=sim.get("mode", "paired"),
        save_stride=int(sim.get("save_stride", 1)),
        schedule=schedule,
    )
    result_ctl = simulate_two_species(
        control,
        phi0,
        pi0,
        chi0,
        rho0,
        steps=int(sim["steps"]),
        mode=sim.get("mode", "paired"),
        save_stride=int(sim.get("save_stride", 1)),
    )
    u_int, v_int = rotate_uv(_history(result_int, "phi"), _history(result_int, "chi"))
    u_ctl, v_ctl = rotate_uv(_history(result_ctl, "phi"), _history(result_ctl, "chi"))
    transfer = branch_transfer_ratio(u_int, v_int)
    control_transfer = branch_transfer_ratio(u_ctl, v_ctl)
    transfer_excess = transfer - control_transfer
    v_channel_excess = np.linalg.norm(v_int - v_ctl, axis=1)
    shift = np.linalg.norm(u_int - u_ctl, axis=1)
    times = result_int["times"]
    collision_start = int(sim.get("collision_start", times[len(times) // 2]))
    post_mask = times >= collision_start
    collision_excess = None
    if bool(config.get("collision_excess", False)):
        left_q, left_p = gaussian_wave_packet(
            L=params.L,
            amplitude=int(init["amplitude"]),
            center=float(init["left_center"]),
            width=float(init["width"]),
            carrier_mode=int(init["carrier_mode"]),
        )
        right_q, right_p = gaussian_wave_packet(
            L=params.L,
            amplitude=int(init["amplitude"]),
            center=float(init["right_center"]),
            width=float(init["width"]),
            carrier_mode=-int(init["carrier_mode"]),
        )
        result_left = simulate_two_species(
            params,
            left_q,
            left_p,
            left_q,
            left_p,
            steps=int(sim["steps"]),
            mode=sim.get("mode", "paired"),
            save_stride=int(sim.get("save_stride", 1)),
            schedule=schedule,
        )
        result_right = simulate_two_species(
            params,
            right_q,
            right_p,
            right_q,
            right_p,
            steps=int(sim["steps"]),
            mode=sim.get("mode", "paired"),
            save_stride=int(sim.get("save_stride", 1)),
            schedule=schedule,
        )
        u_left, _ = rotate_uv(_history(result_left, "phi"), _history(result_left, "chi"))
        u_right, _ = rotate_uv(_history(result_right, "phi"), _history(result_right, "chi"))
        collision_excess = np.linalg.norm(u_int - (u_left + u_right), axis=1)
    summary = {
        "experiment": "nonlinear_collision",
        "times": times.tolist(),
        "transfer_ratio": transfer.tolist(),
        "control_transfer_ratio": control_transfer.tolist(),
        "transfer_excess_ratio": transfer_excess.tolist(),
        "v_channel_excess": v_channel_excess.tolist(),
        "interaction_control_difference": shift.tolist(),
        "max_transfer_ratio": float(np.max(transfer)),
        "max_control_transfer_ratio": float(np.max(control_transfer)),
        "max_transfer_excess_ratio": float(np.max(transfer_excess)),
        "max_v_channel_excess": float(np.max(v_channel_excess)),
        "max_difference": float(np.max(shift)),
        "final_difference": float(shift[-1]),
        "max_post_collision_difference": float(np.max(shift[post_mask])),
        "clock": config.get("clock"),
        "audit_interacting": result_int["audit"],
        "audit_control": result_ctl["audit"],
    }
    if collision_excess is not None:
        summary["collision_excess"] = collision_excess.tolist()
        summary["max_collision_excess"] = float(np.max(collision_excess))
        summary["pre_collision_excess"] = float(np.max(collision_excess[times < collision_start]))
        summary["post_collision_excess"] = float(np.max(collision_excess[post_mask]))
        summary["collision_gain"] = float(summary["post_collision_excess"] - summary["pre_collision_excess"])
        summary["collision_enhancement_ratio"] = (
            float(summary["post_collision_excess"] / summary["pre_collision_excess"])
            if summary["pre_collision_excess"] > 0.0
            else float("inf")
        )
    save_json(output_dir / "two_collision_summary.json", summary)
    save_json(output_dir / "run_metadata.json", build_run_metadata(config, {"audit_interacting": result_int["audit"], "audit_control": result_ctl["audit"]}))
    npz_payload = {
        "u_interacting": u_int,
        "v_interacting": v_int,
        "u_control": u_ctl,
        "transfer_ratio": transfer,
        "control_transfer_ratio": control_transfer,
        "transfer_excess_ratio": transfer_excess,
        "v_channel_excess": v_channel_excess,
        "interaction_control_difference": shift,
        "times": times,
    }
    if collision_excess is not None:
        npz_payload["collision_excess"] = collision_excess
    save_npz(output_dir / "two_collision_data.npz", **npz_payload)
    return summary


def run_velocity_locking(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = ensure_dir(config["output_dir"])
    model = config["model"]
    sim = config["simulation"]
    init = config["initial_condition"]
    params = TwoSpeciesParams(
        L=int(model["L"]),
        N=int(model["N"]),
        m_phi_sq=int(model["m_phi_sq"]),
        m_chi_sq=int(model["m_chi_sq"]),
        eta=int(model["eta"]),
        lambda_phi=int(model["lambda_phi"]),
        lambda_chi=int(model["lambda_chi"]),
        g=int(model["g"]),
    )
    schedule = ClockSchedule.from_mapping(config.get("clock"))
    rows: list[dict[str, Any]] = []
    for branch in ("phi", "chi"):
        for mode_number in model["mode_numbers"]:
            phi0, pi0, chi0, rho0 = locked_branch_mode(
                L=params.L,
                amplitude=int(init["amplitude"]),
                mode_number=int(mode_number),
                branch=branch,
                eta=params.eta,
                phase=float(init.get("phase", 0.0)),
                direction=str(init.get("direction", "forward")),
            )
            result = simulate_two_species(
                params,
                phi0,
                pi0,
                chi0,
                rho0,
                steps=int(sim["steps"]),
                mode=sim.get("mode", "paired"),
                save_stride=int(sim.get("save_stride", 1)),
                schedule=schedule,
            )
            target = _history(result, branch)
            series = mode_timeseries(target, int(mode_number))
            times = result["times"].astype(np.float64)
            start = max(1, len(times) // 4)
            recur_est = estimate_frequency_recurrence(series[start:])
            phase_est = estimate_frequency_phase(series[start:], times[start:])
            fft_est = estimate_frequency_fft(series[start:])
            recon = {"omega": recur_est["omega"], "spread": float("nan")}
            k = 2.0 * np.pi * int(mode_number) / params.L
            rows.append(
                {
                    "branch": branch,
                    "mode_number": int(mode_number),
                    "k": k,
                    "omega": recon["omega"],
                    "omega_recurrence": recur_est["omega"],
                    "omega_phase": phase_est["omega"],
                    "omega_fft": fft_est["omega"],
                    "velocity": float(recon["omega"] / k) if k != 0 else float("nan"),
                }
            )

    rows = sorted(rows, key=lambda item: (item["branch"], item["mode_number"]))
    phi_rows = [row for row in rows if row["branch"] == "phi"]
    chi_rows = [row for row in rows if row["branch"] == "chi"]
    delta_c = np.abs(
        np.asarray([row["velocity"] for row in phi_rows], dtype=np.float64)
        - np.asarray([row["velocity"] for row in chi_rows], dtype=np.float64)
    )
    summary = {
        "experiment": "velocity_locking",
        "mode_numbers": [row["mode_number"] for row in phi_rows],
        "k_values": [row["k"] for row in phi_rows],
        "c_phi": [row["velocity"] for row in phi_rows],
        "c_chi": [row["velocity"] for row in chi_rows],
        "delta_c": delta_c.tolist(),
    }
    _write_csv(output_dir / "velocity_locking_table.csv", rows)
    save_json(output_dir / "velocity_locking_summary.json", summary)
    save_json(output_dir / "run_metadata.json", build_run_metadata(config, {"clock": config.get("clock"), "rows": rows}))
    save_npz(
        output_dir / "velocity_locking_data.npz",
        k_values=np.asarray(summary["k_values"], dtype=np.float64),
        c_phi=np.asarray(summary["c_phi"], dtype=np.float64),
        c_chi=np.asarray(summary["c_chi"], dtype=np.float64),
        delta_c=delta_c,
    )
    return summary


def _history(result: dict[str, Any], field: str) -> np.ndarray:
    lifted = result.get(f"{field}_lifted")
    if lifted is not None:
        return lifted.astype(np.float64)
    mod = result.get(f"{field}_mod")
    if mod is None:
        raise KeyError(f"Missing trajectory field {field!r}")
    return mod.astype(np.float64)


def _audit(result: dict[str, Any]) -> dict[str, Any]:
    return result.get("audit") or {}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
