"""Draw the 75 points of the N-random-models check.

One triangle shows the 25 broad draws (orange squares), the 25 held
draws (black triangles: broad draws with Omega_m, A_s and the lens
biases at the fiducial) and the 25 focused draws (blue circles), over
the 68% and 95% regions of the LCDM Fisher matrix the focused draws come
from. The shaded bands are what the prior excludes. The check runs in
LCDM, so the panels leave out w0 and w0 + wa. The panels of cosmological
parameters also shade where sigma8 < 0.6 and where sigma8 > 1 (the
Eisenstein & Hu approximation, the other parameters at the Fisher center).

Inputs (read only, under tests/): nmodels_points_example2.npz (the
broad and held draws), nmodels_focused_example2.npz (the focused draws,
with the Fisher center and precision they were drawn from) and
fisher_reference/benchmark.yaml (the prior box). In a run of
run_end_to_end.sh (COCOA_TEST_RUN set) each is read from the run's copy
of tests/ (RUN/tests/) where it holds one.

Output: nmodels_points.png in --output (default
projects/PROJECT/chains/plot_nmodels_points/, which git does not track).

To run (from the Cocoa/ folder, cocoa environment active):

    python projects/PROJECT/tests/data_vector/plot_nmodels_points.py

and to redraw the published figure in tests/data_vector/figures:

    python projects/PROJECT/tests/data_vector/plot_nmodels_points.py \\
        --output projects/PROJECT/tests/data_vector/figures
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
from getdist import plots
from getdist.gaussian_mixtures import GaussianND
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'

# The prior box and its caps, read the way Figure 1 reads them, and
# Figure 1's sigma8 shading.
from plot_test_points import allowed_region, EXCLUDED_COLOR, shade_sigma8, sigma8_handles
# tests_input: a saved input under tests/, the copy of a run of
# run_end_to_end.sh first (COCOA_TEST_RUN set)
from plot_test_points import tests_input

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
# The default folder of the figure, in the project's chains/ (git does not
# track it); --output names the published folder to redraw that one.
OUTPUT = os.path.join(os.path.dirname(TESTS), "chains", "plot_nmodels_points")

# The panel parameters and labels: the LCDM cosmology and the NLA pair,
# found by suffix (..._A1_1, ..._A1_2).
COSMOLOGY = (("omegam", r"\Omega_m"), ("As_1e9", r"10^9 A_s"), ("ns", r"n_s"),
             ("H0", r"H_0"), ("omegab", r"\Omega_b"))

# Okabe-Ito colors with redundant markers.
FOCUSED_COLOR = "#0072B2"
BROAD_COLOR = "#E69F00"
HELD_COLOR = "black"


def main(output):
    """Draw the broad, held and focused points over the LCDM Fisher regions.

    Arguments:
      output = folder of nmodels_points.png (created when missing).

    Returns:
      nothing; writes output/nmodels_points.png.
    """
    # Step 1: the point tables.
    with np.load(tests_input("nmodels_points_example2.npz"),
                 allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        held = table["held"].astype(bool)
    with np.load(tests_input("nmodels_focused_example2.npz"),
                 allow_pickle=False) as table:
        focused_names = table["names"].tolist()
        focused_values = table["values"]
        center_all = table["center"]
        precision = table["fisher_precision"]

    # Step 2: the panel parameters, cosmology first, then the NLA pair.
    params = [name for name, _ in COSMOLOGY if name in focused_names]
    labels = [label for name, label in COSMOLOGY if name in focused_names]
    for suffix, label in (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2")):
        match = [name for name in focused_names if name.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)

    # Step 3: the Fisher region of the focused draws, marginalized to the
    # panel parameters (the inverse precision, then its panel block).
    index = [focused_names.index(p) for p in params]
    covariance = np.linalg.inv(precision)[np.ix_(index, index)]
    center = center_all[index]
    gauss = GaussianND(center, covariance, names=params, labels=labels)

    # Step 4: the three point sets in panel order.
    columns = [names.index(p) for p in params]
    broad = values[~held][:, columns]
    held_points = values[held][:, columns]
    focused = focused_values[:, index]

    # Step 5: axis ranges that hold every point and the Fisher 95% region,
    # cut at the prior box.
    sigma = np.sqrt(np.diag(covariance))
    raw, box, _ = allowed_region(tests_input("fisher_reference"))
    every = np.vstack((broad, held_points, focused))
    limits = {}
    for k, p in enumerate(params):
        low = min(every[:, k].min(), center[k] - 2.5 * sigma[k])
        high = max(every[:, k].max(), center[k] + 2.5 * sigma[k])
        pad = 0.08 * (high - low)
        limits[p] = (low - pad, high + pad)
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))

    # Step 6: the Fisher regions in the lower triangle, the diagonal hidden.
    g = plots.get_subplot_plotter(width_inch=7)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([gauss], params, filled=True, contour_colors=["gray"],
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)

    # Step 7: the sigma8 shading and the excluded regions, then the points.
    panel_center = dict(zip(params, center))
    for i in range(1, n):
        for j in range(i):
            ax = g.subplots[i, j]
            x, y = params[j], params[i]
            shade_sigma8(ax, x, y, limits[x], limits[y], panel_center)
            for name, (low, high), axis in ((x, limits[x], "x"), (y, limits[y], "y")):
                if name not in box:
                    continue
                for a, b in ((low, box[name][0]), (box[name][1], high)):
                    if b > a:
                        span = ax.axvspan if "x" == axis else ax.axhspan
                        span(a, b, color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
            ax.scatter(broad[:, j], broad[:, i], s=14, marker="s",
                       color=BROAD_COLOR, edgecolors="none", zorder=5)
            ax.scatter(held_points[:, j], held_points[:, i], s=20, marker="^",
                       color=HELD_COLOR, edgecolors="none", zorder=6)
            ax.scatter(focused[:, j], focused[:, i], s=12, marker="o",
                       color=FOCUSED_COLOR, edgecolors="none", zorder=7)
            ax.set_xlim(limits[x])
            ax.set_ylim(limits[y])

    # Step 8: one legend in the empty upper triangle.
    for legend in list(g.fig.legends):
        legend.remove()
    handles = [Patch(color="gray", alpha=0.6, label="ΛCDM Fisher 68% and 95%"),
               Line2D([], [], ls="none", marker="o", color=FOCUSED_COLOR,
                      label="focused draws"),
               Line2D([], [], ls="none", marker="s", color=BROAD_COLOR,
                      label="broad draws"),
               Line2D([], [], ls="none", marker="^", color=HELD_COLOR,
                      label="held draws"),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior"),
               *sigma8_handles()]
    # anchored at the top edge of the first drawn panel row (row 0 is the
    # hidden diagonal), at the right edge of
    # the last column, so it hangs into the empty upper triangle instead of
    # sitting above the panels (which would make the saved figure taller)
    top = g.subplots[1, 0].get_position().y1
    right = g.subplots[-1, -1].get_position().x1
    g.fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, top),
                 frameon=False, fontsize=11)
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, "nmodels_points.png")
    g.fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}", flush=True)


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of nmodels_points.png (default chains/plot_nmodels_points "
             "in the project; tests/data_vector/figures redraws the published "
             "figure)",
    )
    args = parser.parse_args()
    main(output=args.output)
