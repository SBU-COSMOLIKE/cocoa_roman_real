"""Draw the test points of the native and hybrid-emulator checks.

For each probe (cosmic shear and 3x2pt) one triangle of the figure shows the 25 focused
points and the 25 broad points that both checks evaluate, over the 68%
and 95% regions of the Fisher forecast the focused points are drawn
from. The panels are the cosmological parameters and the two NLA
intrinsic-alignment parameters (amplitude and redshift slope).

Inputs (read only, under tests/fisher_reference/ and its 3x2pt/
subfolder): reference.json (Fisher center and parameter names),
bounded_covariance.txt (Fisher covariance), focused_25_joint.txt and
prior_25_joint.txt (the point tables the checks read).

Output: tests/data_vector/figures/test_points.png, cosmic shear in the
lower triangle and 3x2pt in the upper triangle.

To run (from the Cocoa/ folder, cocoa environment active):

    python projects/PROJECT/tests/data_vector/plot_test_points.py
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

# The folders of this file and of the saved point tables.
HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)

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


def probe_inputs(folder):
    """Return the panel parameters, labels, Fisher Gaussian and point sets of one probe."""
    # Step 1: the Fisher center, names and covariance of the benchmark.
    with open(os.path.join(folder, "reference.json")) as stream:
        reference = json.load(stream)
    names = reference["names"]
    center = np.asarray(reference["center"], dtype=float)
    covariance = np.loadtxt(os.path.join(folder, "bounded_covariance.txt"))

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
    focused_names, focused = read_table(os.path.join(folder, "focused_25_joint.txt"))
    broad_names, broad = read_table(os.path.join(folder, "prior_25_joint.txt"))
    focused = focused[:, [focused_names.index(p) for p in params]]
    broad = broad[:, [broad_names.index(p) for p in params]]
    sigma = np.sqrt(np.diag(covariance)[index])
    return params, labels, gauss, focused, broad, center[index], sigma


def draw(shear_folder, joint_folder, output):
    """Draw cosmic shear (lower triangle) and 3x2pt (upper triangle) into output."""
    lower = probe_inputs(shear_folder)
    upper = probe_inputs(joint_folder)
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
    # these limits.
    for i in range(n):
        for j in range(n):
            ax = g.subplots[i, j]
            if i == j or ax is None:
                continue
            x, y = params[j], params[i]
            xlim, ylim = limits[x], limits[y]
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
                      label="25 focused points"),
               Line2D([], [], ls="none", marker="s", color=BROAD_COLOR,
                      label="25 broad points"),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior")]
    legend = g.fig.legend(handles=handles, loc="lower center",
                          bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
                          fontsize=13)
    title = g.fig.text(0.5, 1.05, "lower triangle: cosmic shear;  upper triangle: 3×2pt",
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
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    draw(shear_folder=os.path.join(TESTS, "fisher_reference"),
         joint_folder=os.path.join(TESTS, "fisher_reference", "3x2pt"),
         output=os.path.join(HERE, "figures", "test_points.png"))
