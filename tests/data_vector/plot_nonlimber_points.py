"""Draw the points of the non-Limber checks in LCDM.

Two figures, in the style of Figure 1 (one triangle, the diagonal
hidden, the regions the prior excludes shaded):

  - nonlimber_bias_points.png: the 25 broad and 25 focused draws
    of the low-rank clustering study (figures/nonlimber_bias225/
    bias_points.npz), over the 68% and 95% regions of the Fisher matrix
    the focused draws come from (figures/nonlimber_bias225/fisher.npz).
    The panels add the second-order biases of the first and last lens
    bins, which this study varies and the other checks do not.
  - nonlimber_tolerance_points.png: the points of the settings
    scan and the joint refinement, which are the N-random-models points
    (25 focused, 25 broad, 25 held; tests/nmodels_*_example2.npz) plus
    the three boundary points of the joint refinement
    (figures/nonlimber_cap_reference.json), over the LCDM 3x2pt Fisher
    regions of the focused draws.

Every check runs in LCDM, so the panels leave out w0 and w0 + wa. The
panels of cosmological parameters also shade where sigma8 < 0.6 and where
sigma8 > 1 (the Eisenstein & Hu approximation, the other parameters at
the Fisher center).

Both figures go to --output (default
projects/PROJECT/chains/plot_nonlimber_points/, which git does not track).
In a run of run_end_to_end.sh (COCOA_TEST_RUN set) the inputs are read
from the run's copy of tests/ (RUN/tests/) where it holds them.
To run (from the Cocoa/ folder, cocoa environment active):

    python projects/PROJECT/tests/data_vector/plot_nonlimber_points.py

and to redraw the published figures in tests/data_vector/figures:

    python projects/PROJECT/tests/data_vector/plot_nonlimber_points.py \\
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
# The default folder of the figures, in the project's chains/ (git does
# not track it); --output names the published folder to redraw those.
OUTPUT = os.path.join(os.path.dirname(TESTS), "chains", "plot_nonlimber_points")

# The LCDM cosmology of the panels, then parameters found by suffix.
COSMOLOGY = (("omegam", r"\Omega_m"), ("As_1e9", r"10^9 A_s"), ("ns", r"n_s"),
             ("H0", r"H_0"), ("omegab", r"\Omega_b"))
ALIGNMENT = (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2"))

# Okabe-Ito colors with redundant markers.
FOCUSED = dict(marker="o", color="#0072B2", s=12, zorder=7)
BROAD = dict(marker="s", color="#E69F00", s=14, zorder=5)
HELD = dict(marker="^", color="black", s=20, zorder=6)
BOUNDARY = dict(marker="*", color="#D55E00", s=120, zorder=8, clip_on=False)


def panels(names, extra=()):
    """Return the panel parameters and labels found in names."""
    params = [n for n, _ in COSMOLOGY if n in names]
    labels = [l for n, l in COSMOLOGY if n in names]
    for suffix, label in (*ALIGNMENT, *extra):
        match = [n for n in names if n.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)
    return params, labels


def triangle(params, labels, center, covariance, sets, handles, output, bounds=None):
    """Draw the Fisher regions and the point sets into one triangle.

    Arguments:
      params, labels = panel parameters and their LaTeX labels.
      center, covariance = the Fisher Gaussian in the panel parameters.
      sets = list of (points array in panel order, scatter style).
      handles = legend entries.
      output = path of the PNG.
      bounds = optional {parameter: (lower, upper)} that also cut the axes
               (a study's own prior, for parameters the benchmark lacks).
    """
    gauss = GaussianND(center, covariance, names=params, labels=labels)
    sigma = np.sqrt(np.diag(covariance))
    every = np.vstack([points for points, _ in sets])
    raw, box, _ = allowed_region(tests_input("fisher_reference"))
    limits = {}
    for k, p in enumerate(params):
        low = min(every[:, k].min(), center[k] - 2.5 * sigma[k])
        high = max(every[:, k].max(), center[k] + 2.5 * sigma[k])
        pad = 0.1 * (high - low)
        limits[p] = (low - pad, high + pad)
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))
        if bounds is not None and p in bounds:
            limits[p] = (max(limits[p][0], bounds[p][0]), min(limits[p][1], bounds[p][1]))

    g = plots.get_subplot_plotter(width_inch=7.5)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([gauss], params, filled=True, contour_colors=["gray"],
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)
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
            for points, style in sets:
                ax.scatter(points[:, j], points[:, i], edgecolors="none", **style)
            ax.set_xlim(limits[x])
            ax.set_ylim(limits[y])
    for legend in list(g.fig.legends):
        legend.remove()
    # anchored at the top edge of the first drawn panel row (row 0 is the
    # hidden diagonal) and the right edge of the last column, so it hangs
    # into the empty upper triangle instead of making the figure taller
    top = g.subplots[1, 0].get_position().y1
    right = g.subplots[-1, -1].get_position().x1
    g.fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, top),
                 frameon=False, fontsize=11)
    g.fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"wrote {output}", flush=True)


def bias_points(output):
    """Draw the 50 points of the low-rank clustering study.

    Arguments:
      output = folder of nonlimber_bias_points.png.
    """
    folder = tests_input("data_vector/figures/nonlimber_bias225")
    with np.load(os.path.join(folder, "bias_points.npz"), allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        group = table["group"]
    with np.load(os.path.join(folder, "fisher.npz"), allow_pickle=False) as fisher:
        fisher_names = [str(n) for n in fisher["names"]]
        center_all = fisher["center"]
        precision = fisher["fisher"]
        # the study's own prior box (b_2 is flat in -3 < b_2 < 3)
        bounds = {n: (lo, hi) for n, lo, hi in zip(fisher_names, fisher["lower"], fisher["upper"])}
    params, labels = panels(names, extra=(("_B2_1", "b_2^1"), ("_B2_8", "b_2^8")))
    index = [fisher_names.index(p) for p in params]
    covariance = np.linalg.inv(precision)[np.ix_(index, index)]
    columns = [names.index(p) for p in params]
    sets = [(values["prior" == group][:, columns], BROAD),
            (values["focused" == group][:, columns], FOCUSED)]
    handles = [Patch(color="gray", alpha=0.6, label="study Fisher 68% and 95%"),
               Line2D([], [], ls="none", label="focused draws", **_legend(FOCUSED)),
               Line2D([], [], ls="none", label="broad draws", **_legend(BROAD)),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior"),
               *sigma8_handles()]
    triangle(params, labels, center_all[index], covariance, sets, handles,
             os.path.join(output, "nonlimber_bias_points.png"), bounds=bounds)


def tolerance_points(output):
    """Draw the N-random-models points and the three boundary points.

    Arguments:
      output = folder of nonlimber_tolerance_points.png.
    """
    with np.load(tests_input("nmodels_points_example2.npz"), allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        held = table["held"].astype(bool)
    with np.load(tests_input("nmodels_focused_example2.npz"), allow_pickle=False) as table:
        focused_names = table["names"].tolist()
        focused_values = table["values"]
        center_all = table["center"]
        precision = table["fisher_precision"]
    with open(tests_input("data_vector/figures/nonlimber_cap_reference.json")) as stream:
        record = json.load(stream)
    params, labels = panels(focused_names)
    index = [focused_names.index(p) for p in params]
    covariance = np.linalg.inv(precision)[np.ix_(index, index)]
    columns = [names.index(p) for p in params]
    boundary = np.array([[row["point"][p] for p in params]
                         for row in record["points"] if "boundary" == row["kind"]])
    sets = [(values[~held][:, columns], BROAD), (values[held][:, columns], HELD),
            (focused_values[:, index], FOCUSED), (boundary, BOUNDARY)]
    handles = [Patch(color="gray", alpha=0.6, label="ΛCDM Fisher 68% and 95%"),
               Line2D([], [], ls="none", label="focused draws", **_legend(FOCUSED)),
               Line2D([], [], ls="none", label="broad draws", **_legend(BROAD)),
               Line2D([], [], ls="none", label="held draws", **_legend(HELD)),
               Line2D([], [], ls="none", label="boundary points",
                      **_legend(BOUNDARY)),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior"),
               *sigma8_handles()]
    triangle(params, labels, center_all[index], covariance, sets, handles,
             os.path.join(output, "nonlimber_tolerance_points.png"))


def _legend(style):
    """Return the Line2D marker arguments of a scatter style."""
    return {"marker": style["marker"], "color": style["color"],
            "markersize": 11 if "*" == style["marker"] else 6}


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of the two figures (default chains/plot_nonlimber_points "
             "in the project; tests/data_vector/figures redraws the published "
             "figures)",
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    bias_points(output=args.output)
    tolerance_points(output=args.output)
