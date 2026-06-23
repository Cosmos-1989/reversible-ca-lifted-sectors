from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_gap_scaling(
    L_values: np.ndarray,
    omega_values: np.ndarray,
    theory_values: np.ndarray,
    fit_prefactor: float,
    fit_exponent: float,
    output_base: str | Path,
    nowrap_mask: np.ndarray | None = None,
) -> None:
    output_base = Path(output_base)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(L_values, omega_values, "o-", label="numerical")
    ax.loglog(L_values, theory_values, "--", label="theory")
    ax.loglog(
        L_values,
        fit_prefactor * L_values ** (-fit_exponent),
        ":",
        label=rf"fit $aL^{{-z}}$, $z={fit_exponent:.3f}$",
    )
    if nowrap_mask is not None:
        invalid = ~nowrap_mask.astype(bool)
        if np.any(invalid):
            ax.scatter(L_values[invalid], omega_values[invalid], marker="x", s=70, label="nowrap fail")
    ax.set_xlabel("L")
    ax.set_ylabel(r"$\omega_{\min}(L)$")
    ax.legend()
    _save(fig, output_base)


def plot_dispersion(
    k_values: np.ndarray,
    omega_values: np.ndarray,
    theory_values: np.ndarray,
    residual_values: np.ndarray,
    output_base: str | Path,
    title: str = "Dispersion Extraction",
) -> None:
    output_base = Path(output_base)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(k_values, omega_values, "o", label="numerical")
    axes[0].plot(k_values, theory_values, "-", label="theory")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel(r"$\omega(k)$")
    axes[0].set_title(title)
    axes[0].legend()
    axes[1].plot(k_values, residual_values, "o-")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xlabel("k")
    axes[1].set_ylabel(r"$\delta_{\mathrm{LV}}$")
    _save(fig, output_base)


def plot_causal_cone(
    diff_history: np.ndarray,
    front_positions: np.ndarray,
    output_base: str | Path,
) -> None:
    output_base = Path(output_base)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    im = axes[0].imshow(diff_history.T, aspect="auto", origin="lower", cmap="magma")
    fig.colorbar(im, ax=axes[0], label="difference norm")
    axes[0].set_xlabel("time step")
    axes[0].set_ylabel("site")
    axes[0].set_title("Difference Heatmap")
    t = np.arange(diff_history.shape[0])
    axes[1].plot(t, front_positions, label="observed front")
    axes[1].plot(t, t, "--", label="|x-x0| = t")
    axes[1].set_xlabel("time step")
    axes[1].set_ylabel("front distance")
    axes[1].legend()
    _save(fig, output_base)


def plot_two_locked(
    k_values: np.ndarray,
    omega_u: np.ndarray,
    omega_v: np.ndarray,
    theory_u: np.ndarray,
    theory_v: np.ndarray,
    output_base: str | Path,
) -> None:
    output_base = Path(output_base)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, omega_u, "o", label="u numerical")
    ax.plot(k_values, theory_u, "-", label="u theory")
    ax.plot(k_values, omega_v, "s", label="v numerical")
    ax.plot(k_values, theory_v, "--", label="v theory")
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\omega(k)$")
    ax.legend()
    _save(fig, output_base)


def plot_two_collision(
    u_history: np.ndarray,
    transfer_ratio: np.ndarray,
    output_base: str | Path,
) -> None:
    output_base = Path(output_base)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    im = axes[0].imshow(u_history.T, aspect="auto", origin="lower", cmap="coolwarm")
    fig.colorbar(im, ax=axes[0], label="u amplitude")
    axes[0].set_xlabel("time step")
    axes[0].set_ylabel("site")
    axes[0].set_title("u-channel spacetime")
    axes[1].plot(np.arange(transfer_ratio.size), transfer_ratio, label=r"$R_{u\to v}(t)$")
    axes[1].set_xlabel("time step")
    axes[1].set_ylabel("branch transfer")
    axes[1].legend()
    _save(fig, output_base)


def _save(fig: plt.Figure, output_base: Path) -> None:
    fig.tight_layout()
    fig.savefig(output_base.with_suffix(".png"), dpi=200)
    fig.savefig(output_base.with_suffix(".pdf"))
    plt.close(fig)
