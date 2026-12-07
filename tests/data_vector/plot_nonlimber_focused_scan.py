"""Plot the saved Roman real-space 25-point non-Limber cap scan.

This redraws the figure from the committed pointwise TSV. It does not
re-evaluate CAMB or CosmoLike.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "figures/nonlimber_settings_scan_focused.pointwise.tsv"
DEFAULT_OUTPUT = HERE / "figures/nonlimber_settings_scan_focused.png"
CAPS = (225, 400, 600, 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = np.genfromtxt(args.input, names=True, delimiter="\t",
                         comments="#", skip_header=1)
    if len(rows) != 25 or not np.array_equal(rows["row"], np.arange(25)):
        raise ValueError("Expected all 25 focused points in their saved order")
    distances = np.column_stack(
        [rows[f"delta_chi2_cap{cap}_gs0_gg0"] for cap in CAPS]
    )
    times = np.column_stack([rows[f"time_ms_cap{cap}_gs0_gg0"] for cap in CAPS])
    if not np.all(np.isfinite(distances)) or not np.all(np.isfinite(times)):
        raise ValueError("The saved scan contains nonfinite distances or times")
    if not np.all(distances >= 0) or not np.all(times > 0):
        raise ValueError("The saved scan contains invalid distances or times")
    if not np.array_equal(distances[:, -1], np.zeros(25)):
        raise ValueError("Cap 1000 must be the exact reference")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), constrained_layout=True)
    fig.suptitle(
        "Roman real space: non-Limber cap accuracy and cost\n"
        "25 MCMC-focused points; FKEM with radial boost 4 and early exits off",
        fontsize=13,
    )
    positions = np.arange(len(CAPS))
    rng = np.random.default_rng(137)
    jitter = rng.uniform(-0.14, 0.14, size=(25, len(CAPS)))

    ax = axes[0]
    for col, cap in enumerate(CAPS[:-1]):
        ax.scatter(positions[col] + jitter[:, col], distances[:, col],
                   s=18, color="#4477aa", alpha=0.6, linewidth=0)
        ax.scatter(positions[col], distances[:, col].max(), marker="D", s=66,
                   color="#173f6a", zorder=4,
                   label="Largest of 25" if col == 0 else None)
    ax.scatter(positions[-1] + jitter[:, -1], np.full(25, 1e-5),
               marker="x", s=20, color="#4477aa", alpha=0.6)
    ax.annotate("0 by definition", (positions[-1], 1e-5),
                xytext=(-60, 17), textcoords="offset points", fontsize=9)
    ax.axhline(0.2, color="#bd572a", linestyle="--", linewidth=1.4,
               label=r"MCMC limit $\Delta\chi^2=0.2$")
    ax.set_yscale("log")
    ax.set_ylim(7e-6, 0.5)
    ax.set_ylabel(r"Prediction distance $\Delta\chi^2$ vs cap 1000")
    ax.legend(loc="upper right", fontsize=9, frameon=False)

    ax = axes[1]
    for col in range(len(CAPS)):
        ax.scatter(positions[col] + jitter[:, col], times[:, col],
                   s=18, color="#888888", alpha=0.55, linewidth=0)
        ax.scatter(positions[col], times[:, col].mean(), marker="D", s=70,
                   color="#173f6a", zorder=4,
                   label="Mean of 25" if col == 0 else None)
    ax.set_ylabel("Data-vector evaluation time (ms)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=9, frameon=False)

    for ax in axes:
        ax.set_xticks(positions, [str(cap) for cap in CAPS])
        ax.set_xlabel(r"Non-Limber cap $\ell_{\max}$")
        ax.axvspan(-0.35, 0.35, color="#173f6a", alpha=0.08, zorder=-1)
        ax.set_xlim(-0.45, 3.45)
        ax.grid(axis="y", alpha=0.15)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
