"""Draw the test points of the native integration checks.

For each probe (cosmic shear and 3x2pt) one triangle of the figure shows the 25 focused
points and the 25 broad points that the check evaluates, over the 68%
and 95% regions of the Fisher forecast the focused points are drawn
from. The panels are the cosmological parameters and the two NLA
intrinsic-alignment parameters (amplitude and redshift slope).

Figure 1, test_points.png (Lambda-CDM): the focused points and
the Fisher regions come from the focused tables
tests/fisher_reference/lcdm_forecast/focused_native_<probe>.npz (rows,
Fisher center and the conditional Lambda-CDM Fisher precision, whose
inverse is the drawn covariance); the broad points of both triangles
are the 3x2pt broad table tests/fisher_reference/3x2pt/prior_25_joint.txt,
which every likelihood of the check evaluates at w0 = -1, wa = 0.

Second figure, test_points_w0wa.png: the points of the w0wa
checks over the w0wa Fisher regions, from tests/fisher_reference/mcmc_w0wa/
(reference.json, bounded_covariance.txt, focused_25_joint.txt and the
broad table prior_25.txt).

Cosmic shear is in the lower triangle and 3x2pt in the upper triangle.

Every panel with a parameter that sigma8 depends on also shades where
sigma8 < 0.6 and where sigma8 > 1, the window the broad draws apply. That
sigma8 is the Eisenstein & Hu approximation of sigma8_eisenstein_hu.py,
on a grid over the panel with every other parameter at the Fisher center.

Both figures go to --output (default
projects/PROJECT/chains/plot_test_points/, which git does not track).
In a run of run_end_to_end.sh (COCOA_TEST_RUN set) the tables are read
from the run's copy of tests/ (RUN/tests/), which holds the run's points.
To run (from the Cocoa/ folder, cocoa environment active):

    python projects/PROJECT/tests/data_vector/plot_test_points.py

and to redraw the published figures in tests/data_vector/figures:

    python projects/PROJECT/tests/data_vector/plot_test_points.py \\
        --output projects/PROJECT/tests/data_vector/figures
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
from getdist import plots
from getdist.gaussian_mixtures import GaussianND
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sigma8_eisenstein_hu import SIGMA8_WINDOW, sigma8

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

# The folders of this file and of the saved point tables.
HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
# The default folder of the figures, in the project's chains/ (git does
# not track it); --output names the published folder to redraw those.
OUTPUT = os.path.join(os.path.dirname(TESTS), "chains", "plot_test_points")
# The folder of the shared test helpers: Cocoa/ is three levels above
# tests/ (tests -> roman_real -> projects -> Cocoa).
CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(TESTS))),
                    "external_modules", "code", "cosmolike_core")

# The cosmological parameters of the panels and their labels; the two
# intrinsic-alignment parameters are found by name (..._A1_1, ..._A1_2).
COSMOLOGY = (("omegam", r"\Omega_m"), ("As_1e9", r"10^9 A_s"), ("ns", r"n_s"),
             ("H0", r"H_0"), ("omegab", r"\Omega_b"), ("w", r"w_0"),
             ("w0pwa", r"w_0+w_a"))

# Okabe-Ito colors: focused points blue circles, broad points orange squares.
FOCUSED_COLOR = "#0072B2"
BROAD_COLOR = "#E69F00"
# reddish purple: the regions the prior excludes
EXCLUDED_COLOR = "#CC79A7"

# The sigma8 window of the broad draws, shaded where sigma8 leaves it:
# light sky blue with backslash hatching below 0.6, light yellow with
# slash hatching above 1 (the hatching tells them apart in grayscale).
# Each entry holds the fill color, the hatch color and the hatch pattern.
SIGMA8_LOW_STYLE = (to_rgba("#56B4E9", 0.16), to_rgba("#56B4E9", 0.55), "\\\\\\")
SIGMA8_HIGH_STYLE = (to_rgba("#F0E442", 0.30), to_rgba("#C9B800", 0.55), "///")

# The parameters sigma8 depends on, with the values of the Lambda-CDM
# examples for those a figure does not draw (w0 = -1, w0 + wa = -1).
SIGMA8_PARAMS = {"omegam": None, "As_1e9": None, "ns": None, "H0": None,
                 "omegab": None, "w": -1.0, "w0pwa": -1.0}


def tests_input(relative):
    """Return the path of a saved input under tests/, the run's copy first.

    A run of run_end_to_end.sh copies the published inputs into its run
    folder (RUN/tests/, named by COCOA_TEST_RUN) and redraws some of them,
    for example the focused tables; its figures must show the run's
    points. shared_test_units.baseline_yamls.test_input returns
    RUN/tests/<relative> when that path exists, else tests/<relative>.

    Arguments:
      relative = the path relative to tests/, for example "fisher_reference".

    Returns:
      the absolute path (str).
    """
    # this script runs without the project's test utilities, which
    # otherwise put the cosmolike_core folder on the import path
    if CORE not in sys.path:
        sys.path.insert(0, CORE)
    from shared_test_units.baseline_yamls import test_input

    return test_input(tests_dir=TESTS, relative=relative)


def read_table(path):
    """Return (column names, rows) of a saved point table."""
    with open(path) as stream:
        names = stream.readline().removeprefix("#").split()
    return names, np.loadtxt(path, ndmin=2)


def allowed_region(folder):
    """Return the prior's box, its allowed range and its Omega_b h^2 cap.

    The range is the parameter box of benchmark.yaml, tightened by every
    external prior of the form "lambda X: 0.0 if X <= value" or ">=";
    the Omega_b h^2 cap is the value of "omegab*(H0/100)**2 < value", or
    None. Other external priors (for example the amplitude-bias cuts,
    which involve galaxy biases not drawn here) are left out.
    """
    import re

    import yaml

    with open(os.path.join(folder, "benchmark.yaml")) as stream:
        info = yaml.safe_load(stream)
    box = {}
    for name, spec in info["params"].items():
        if isinstance(spec, dict) and isinstance(spec.get("prior"), dict) \
                and "min" in spec["prior"]:
            box[name] = [float(spec["prior"]["min"]), float(spec["prior"]["max"])]
    raw = {name: list(limits) for name, limits in box.items()}
    omegabh2 = None
    one_side = re.compile(r"lambda (\w+): 0\.0 if \1 (<=|>=|<|>) ([-0-9.e]+) else")
    for text in (info.get("prior") or {}).values():
        match = one_side.search(text)
        if match and match.group(1) in box:
            value = float(match.group(3))
            if "<" in match.group(2):
                box[match.group(1)][1] = min(box[match.group(1)][1], value)
            else:
                box[match.group(1)][0] = max(box[match.group(1)][0], value)
        match = re.search(r"omegab\*\(H0/100\)\*\*2 < ([-0-9.e]+)", text)
        if match:
            omegabh2 = float(match.group(1))
    return raw, box, omegabh2


def sigma8_handles():
    """Return the two legend entries of the sigma8 shading."""
    low, high = SIGMA8_WINDOW
    return [Patch(facecolor=SIGMA8_LOW_STYLE[0], edgecolor=SIGMA8_LOW_STYLE[1],
                  hatch=SIGMA8_LOW_STYLE[2], lw=0, label=rf"$\sigma_8 < {low:g}$"),
            Patch(facecolor=SIGMA8_HIGH_STYLE[0], edgecolor=SIGMA8_HIGH_STYLE[1],
                  hatch=SIGMA8_HIGH_STYLE[2], lw=0, label=rf"$\sigma_8 > {high:g}$")]


def shade_sigma8(ax, x, y, xlim, ylim, center, points=90):
    """Shade where sigma8 leaves the window of the broad draws in one panel.

    sigma8 is the Eisenstein & Hu approximation, on a points x points
    grid over the panel; every parameter other than x and y sits at
    center (missing ones at the SIGMA8_PARAMS values). A panel whose
    two parameters sigma8 does not depend on stays unshaded. The shading
    sits behind the contours and the points (zorder 0).

    Arguments:
      ax = the panel; x, y = its parameter names; xlim, ylim = its ranges.
      center = {parameter: value} of the panel's Fisher center.
    """
    if x not in SIGMA8_PARAMS and y not in SIGMA8_PARAMS:
        return

    # Step 1: the grid over the panel and every sigma8 parameter on it.
    grid_x, grid_y = np.meshgrid(np.linspace(xlim[0], xlim[1], points),
                                 np.linspace(ylim[0], ylim[1], points))
    values = {}
    for name, default in SIGMA8_PARAMS.items():
        value = center.get(name, default)
        values[name] = np.full(grid_x.shape, np.nan if value is None else value)
    for name, grid in ((x, grid_x), (y, grid_y)):
        if name in values:
            values[name] = grid
    if any(np.isnan(v).any() for v in values.values()):
        raise ValueError(f"shade_sigma8: the center lacks a sigma8 parameter: {center}")

    # Step 2: sigma8 on the grid (wa = (w0 + wa) - w0).
    result = sigma8(values["As_1e9"], values["ns"], values["H0"], values["omegab"],
                    values["omegam"], values["w"], values["w0pwa"] - values["w"])

    # Step 3: the two regions, each filled and hatched.
    low, high = SIGMA8_WINDOW
    for (fill, hatch_color, hatch), region in ((SIGMA8_LOW_STYLE, (0.0, low)),
                                               (SIGMA8_HIGH_STYLE, (high, np.inf))):
        inside = (result >= region[0]) & (result <= region[1])
        if not inside.any():
            continue
        levels = [region[0], min(region[1], 1.0 + result.max())]
        shading = ax.contourf(grid_x, grid_y, result, levels=levels, colors=[fill],
                              hatches=[hatch], zorder=0, antialiased=True)
        shading.set_edgecolor(hatch_color)
        shading.set_linewidth(0.0)


def probe_inputs(folder, broad_table="prior_25_joint.txt", focused_npz=None):
    """Return the panel parameters, labels, Fisher Gaussian and point sets of one probe.

    With focused_npz (a focused table of the Lambda-CDM native check), the
    Fisher center, names, covariance and focused rows come from that
    table, and only the broad rows from folder/broad_table.
    """
    # Step 1: the Fisher center, names and covariance: of the benchmark,
    # or of the focused table (the inverse of its Fisher precision).
    if focused_npz is None:
        with open(os.path.join(folder, "reference.json")) as stream:
            reference = json.load(stream)
        names = reference["names"]
        center = np.asarray(reference["center"], dtype=float)
        covariance = np.loadtxt(os.path.join(folder, "bounded_covariance.txt"))
    else:
        table = np.load(focused_npz, allow_pickle=False)
        names = [str(name) for name in table["names"]]
        center = np.asarray(table["center"], dtype=float)
        covariance = np.linalg.inv(np.asarray(table["fisher_precision"], dtype=float))

    # Step 2: the panel parameters, cosmology first, then the NLA pair.
    params = [name for name, _ in COSMOLOGY if name in names]
    labels = [label for name, label in COSMOLOGY if name in names]
    for suffix, label in (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2")):
        match = [name for name in names if name.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)
    index = [names.index(p) for p in params]

    # Step 3: the Fisher region as a Gaussian in the panel parameters.
    gauss = GaussianND(center[index], covariance[np.ix_(index, index)],
                       names=params, labels=labels)

    # Step 4: the two point sets, columns in panel order.
    if focused_npz is None:
        focused_names, focused = read_table(os.path.join(folder, "focused_25_joint.txt"))
    else:
        focused_names, focused = names, np.asarray(table["values"], dtype=float)
    broad_names, broad = read_table(os.path.join(folder, broad_table))
    focused = focused[:, [focused_names.index(p) for p in params]]
    broad = broad[:, [broad_names.index(p) for p in params]]
    sigma = np.sqrt(np.diag(covariance)[index])
    return params, labels, gauss, focused, broad, center[index], sigma


def draw(shear_folder, joint_folder, output, broad_table="prior_25_joint.txt",
         focused_tables=(None, None)):
    """Draw cosmic shear (lower triangle) and 3x2pt (upper triangle) into output.

    focused_tables: the (shear, 3x2pt) focused tables of the Lambda-CDM
    native check, or (None, None) for the benchmark folders' own tables.
    """
    lower = probe_inputs(shear_folder, broad_table, focused_tables[0])
    upper = probe_inputs(joint_folder, broad_table, focused_tables[1])
    if lower[0] != upper[0]:
        raise ValueError(f"The probes have different panel parameters: {lower[0]} {upper[0]}")
    params = lower[0]

    # Step 5: axis ranges that hold every point and both Fisher 95%
    # regions, cut at the prior box.
    limits = {}
    for k, p in enumerate(params):
        values = []
        for _, _, _, focused, broad, center, sigma in (lower, upper):
            values += [focused[:, k].min(), broad[:, k].min(), center[k] - 2.5 * sigma[k],
                       focused[:, k].max(), broad[:, k].max(), center[k] + 2.5 * sigma[k]]
        pad = 0.08 * (max(values) - min(values))
        limits[p] = (min(values) - pad, max(values) + pad)
    # no axis reaches past the prior box: no point can lie there
    raw, box, omegabh2 = allowed_region(shear_folder)
    for p in params:
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))

    # Step 6: both triangles of Fisher regions, the diagonal hidden.
    g = plots.get_subplot_plotter(width_inch=9)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([lower[2]], params, filled=True, contour_colors=["gray"],
                    upper_roots=[upper[2]], upper_kwargs={"contour_colors": ["gray"]},
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)

    # Step 6b: the regions the prior excludes inside the axis ranges (which
    # stop at the parameter box), shaded in every panel: the emulator caps
    # and the Omega_b h^2 cap in the H0-Omega_b panels. Both probes share
    # these limits. Then the sigma8 shading, with the center of the
    # panel's own triangle.
    centers = [dict(zip(params, probe[5])) for probe in (lower, upper)]
    for i in range(n):
        for j in range(n):
            ax = g.subplots[i, j]
            if i == j or ax is None:
                continue
            x, y = params[j], params[i]
            xlim, ylim = limits[x], limits[y]
            shade_sigma8(ax, x, y, xlim, ylim, centers[0] if i > j else centers[1])
            for name, (low, high), axis in ((x, xlim, "x"), (y, ylim, "y")):
                if name not in box:
                    continue
                for a, b in ((low, box[name][0]), (box[name][1], high)):
                    if b > a:
                        if "x" == axis:
                            ax.axvspan(a, b, color=EXCLUDED_COLOR, alpha=0.18,
                                       lw=0, zorder=0)
                        else:
                            ax.axhspan(a, b, color=EXCLUDED_COLOR, alpha=0.18,
                                       lw=0, zorder=0)
            if omegabh2 is not None and {x, y} == {"H0", "omegab"}:
                h0 = np.linspace(limits["H0"][0], limits["H0"][1], 200)
                cap = omegabh2 / (h0 / 100.0) ** 2
                if "H0" == x:
                    ax.fill_between(h0, cap, limits["omegab"][1],
                                    color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
                else:
                    ax.fill_betweenx(h0, cap, limits["omegab"][1],
                                     color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

    # Step 7: the points; lower panel (i, j) has x = param j, y = param i,
    # upper panel (i, j) has x = param j, y = param i as well.
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            _, _, _, focused, broad, _, _ = lower if i > j else upper
            ax = g.subplots[i, j]
            if ax is None:
                continue
            ax.scatter(broad[:, j], broad[:, i], s=14, marker="s",
                       color=BROAD_COLOR, edgecolors="none", zorder=5)
            ax.scatter(focused[:, j], focused[:, i], s=12, marker="o",
                       color=FOCUSED_COLOR, edgecolors="none", zorder=6)

    # Step 8: getdist's own legend names its sample objects; replace it
    # by one legend above the figure, with the probe of each triangle.
    for legend in list(g.fig.legends):
        legend.remove()
    handles = [Patch(color="gray", alpha=0.6, label="Fisher 68% and 95%"),
               Line2D([], [], ls="none", marker="o", color=FOCUSED_COLOR,
                      label="focused points"),
               Line2D([], [], ls="none", marker="s", color=BROAD_COLOR,
                      label="broad points"),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior"),
               *sigma8_handles()]
    legend = g.fig.legend(handles=handles, loc="lower center",
                          bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                          fontsize=13)
    # the title sits just above the legend's measured top edge
    g.fig.canvas.draw()
    top = legend.get_window_extent().transformed(g.fig.transFigure.inverted()).y1
    title = g.fig.text(0.5, top + 0.01, "lower triangle: cosmic shear;  upper triangle: 3×2pt",
                       fontsize=14, ha="center", va="bottom",
                       transform=g.fig.transFigure)

    # Step 9: the last column has no bottom panel (its diagonal cell is
    # hidden), so the panel above that cell carries the column's x label.
    # (label and tick sizes copied from a bottom-row panel, which getdist
    # sized itself)
    bottom = g.subplots[n - 1, 0]
    tick_size = bottom.xaxis.get_ticklabels()[0].get_fontsize()
    corner = g.subplots[n - 2, n - 1]
    corner.tick_params(axis="x", labelbottom=True, labelsize=tick_size)
    corner.set_xlabel(f"${upper[1][n - 1]}$",
                      fontsize=bottom.xaxis.label.get_fontsize())
    # savefig, not g.export: the legend and the title sit above the
    # panels, and bbox_extra_artists keeps them inside the saved image
    g.fig.savefig(output, dpi=150, bbox_inches="tight",
                  bbox_extra_artists=[legend, title])
    print(f"wrote {output}", flush=True)


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of the two figures (default chains/plot_test_points in "
             "the project; tests/data_vector/figures redraws the published "
             "figures)",
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    # Figure 1: the Lambda-CDM native check; both triangles take the 3x2pt
    # broad points, which every likelihood of the check evaluates
    # (the run's copy of fisher_reference/ in a run of run_end_to_end.sh)
    fisher = tests_input("fisher_reference")
    lcdm = os.path.join(fisher, "lcdm_forecast")
    draw(shear_folder=fisher,
         joint_folder=os.path.join(fisher, "3x2pt"),
         output=os.path.join(args.output, "test_points.png"),
         focused_tables=(os.path.join(lcdm, "focused_native_shear.npz"),
                         os.path.join(lcdm, "focused_native_3x2pt.npz")))
    # the w0waCDM checks: the points of the w0wa examples over the w0wa
    # Fisher regions (fisher_reference/mcmc_w0wa/; broad table prior_25.txt)
    draw(shear_folder=os.path.join(fisher, "mcmc_w0wa", "shear"),
         joint_folder=os.path.join(fisher, "mcmc_w0wa", "3x2pt"),
         output=os.path.join(args.output, "test_points_w0wa.png"),
         broad_table="prior_25.txt")
