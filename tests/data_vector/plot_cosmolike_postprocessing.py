"""Plot the CosmoLike postprocessing scan of both w0wa probes.

The scan (test_w0wa_accuracy.py --cosmolike-postprocessing) writes
w0wa_accuracy/<probe>/cosmolike_postprocessing.json. This script draws
one column of four panels sharing the row axis from those records
alone (no likelihood is evaluated); per probe (cosmic shear, then 3x2pt):
  - a delta chi2 panel: the largest (large marker) and the median (small
    triangle) delta chi2 over the broad points of each row against the
    reference, joined by a thin gray line (log scale; dashed line = the
    0.2 limit);
  - a time panel: the mean CosmoLike time per evaluation of each row,
    divided by the time of the MCMC setting (the grid row with the MCMC
    integration controls).
The rows are the integration grid (filled markers), then the control
rungs (open markers) and the combined rows, "all three" raised controls
with each grid setting (open hexagons), each group after a thin divider
when the record has it. The light gray band marks the row the scan
selected.

    python projects/roman_real/tests/data_vector/plot_cosmolike_postprocessing.py \
      [--records FOLDER] [--output FOLDER]

--records is the folder that holds <probe>/cosmolike_postprocessing.json
(default w0wa_accuracy next to this script); the figure goes to
--output/cosmolike_postprocessing.png and .pdf (default: --records).
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


RECORDS = Path(__file__).resolve().with_name("w0wa_accuracy")
# probe -> (column title, color, marker); Okabe-Ito colors as in the
# native integration figure
PROBES = {
    "shear": ("cosmic shear", "#0072B2", "o"),
    "3x2pt": (r"3$\times$2pt", "#CC79A7", "D"),
}
# row groups of a record, in drawing order: (record key, legend text,
# marker, filled); None takes the probe marker
GROUPS = (("candidates", "integration grid", None, True),
          ("rungs", "controls", None, False),
          ("combined", "all three +", "h", False))
# the name of each row group, written once above the top panel
GROUP_NAMES = {"candidates": "integration grid", "rungs": "controls",
               "combined": "all three +"}
# short tick names of the controls a rung changes
SHORT = {"accuracyboost": "boost", "internal_accuracyboost": "internal boost",
         "lmax": "lmax"}


def tick_label(row):
    """Return the x tick text of one table row of a record.

    A grid row reads "(level,ss,gs,gg)". A rung reads its changed controls
    ("boost 2", "lmax 200000"); the rung that changes accuracyboost,
    internal_accuracyboost and lmax together reads "all three". A combined
    row keeps its label ("all three + (4,1,1,1)"). Records written before
    the combined rows end with a rung "all three" + "grid best" setting.
    """
    if "control" not in row:
        return "(" + ",".join(f"{float(value):g}" for value in row["integration"]) + ")"
    if row["control"].startswith("all three"):
        return row["control"]
    words = []
    grid = ""
    for part in row["control"].split("+"):
        key, value = part.split("=", 1)
        if "grid_best" == key:
            grid = " + grid best " + value
        elif "integration" == key:
            grid = " + " + value
        else:
            words.append(f"{SHORT.get(key, key)} {value}")
    if 3 == len(words):
        return "all three" + grid
    return ", ".join(words) + grid


def load(path):
    """Read one record and return what the figure draws.

    Returns:
      dict with 'labels' (tick texts), 'largest', 'median' and 'time' (one
      value per row: the largest and the median delta chi2 and the time
      over the MCMC time), 'ticks' (short tick texts: a combined row reads
      "+(l,ss,gs,gg)"), 'names' ({first row of a group: group name}),
      'groups' (one (start, stop, legend text, marker, filled) per row
      group of GROUPS the record has), 'selected' (row index) and
      'threshold'.

    Raises:
      ValueError when the MCMC integration setting is not a grid row or a
      value is not finite and positive.
    """
    record = json.loads(path.read_text())
    rows = []
    groups = []
    ticks = []
    names = {}
    for key, text, marker, filled in GROUPS:
        if record.get(key):
            names[len(rows)] = GROUP_NAMES[key]
            groups.append((len(rows), len(rows) + len(record[key]), text, marker, filled))
            rows += record[key]
            for row in record[key]:
                tick = tick_label(row)
                if "combined" == key:
                    tick = "+" + tick_label({"integration": row["integration"]})
                ticks.append(tick)
    mcmc = [float(record["mcmc_controls"]["likelihood"][key]) for key in record["keys"]]
    base = None
    for row in record["candidates"]:
        if [float(value) for value in row["integration"]] == mcmc:
            base = row["cosmolike_seconds"]
    if base is None:
        raise ValueError(f"{path}: no grid row has the MCMC integration setting {mcmc}")
    largest = np.array([row["max_delta_chi2"] for row in rows])
    median = np.array([row["median_delta_chi2"] for row in rows])
    time = np.array([row["cosmolike_seconds"] for row in rows]) / base
    if not (np.isfinite(largest).all() and np.isfinite(median).all()
            and np.isfinite(time).all() and (time > 0).all()):
        raise ValueError(f"{path}: a delta chi2 or a time is not finite and positive")
    return {"labels": [tick_label(row) for row in rows], "ticks": ticks,
            "names": names, "largest": largest,
            "median": median, "time": time, "groups": groups, "selected": record["post"],
            "threshold": record["threshold"]}


def log_range(values, include, margin):
    """Return a log-axis range around the values and include, times margin."""
    low = max(min(np.min(values), *include), 1.e-14)
    high = max(np.max(values), *include)
    return low / margin, high * margin


def plot(records, output):
    """Draw the figure from <records>/<probe>/cosmolike_postprocessing.json.

    One column of four panels sharing the row axis: per probe, the delta
    chi2 panel (largest and median) and the time panel below it. Each
    row group after the grid starts after a thin divider and is named once
    above the top panel; the probe name stands to the right of its pair of
    panels. Writes output/cosmolike_postprocessing.png (180 dpi) and .pdf.

    Raises:
      ValueError when a record fails load(), the probes have different
      rows, or the legend touches a panel or a group name.
    """
    data = {}
    for probe in PROBES:
        data[probe] = load(records / probe / "cosmolike_postprocessing.json")
    first = data[next(iter(PROBES))]
    ticks = list(first["ticks"])
    for entry in data.values():
        if [group[:2] for group in entry["groups"]] != [group[:2] for group in first["groups"]]:
            raise ValueError("The probes of the records have different row groups")
        # a row whose setting differs between the probes (the last rung of
        # an older record) keeps the text before its setting
        for row in range(len(ticks)):
            if entry["ticks"][row] != first["ticks"][row]:
                ticks[row] = first["ticks"][row].split("(")[0].strip() + " (per probe)"
    x = np.arange(len(first["labels"]))
    figure, axes = plt.subplots(2 * len(PROBES), 1, sharex=True,
                                figsize=(18, 4.0 * 2 * len(PROBES)),
                                gridspec_kw={"hspace": 0.08})
    threshold = first["threshold"]
    handles = []
    for index, (probe, (title, color, marker)) in enumerate(PROBES.items()):
        entry = data[probe]
        upper = axes[2 * index]
        lower = axes[2 * index + 1]
        for ax, values in ((upper, entry["largest"]), (lower, entry["time"])):
            # the selected row: a light gray band behind the data
            ax.axvspan(entry["selected"] - 0.45, entry["selected"] + 0.45,
                       color="0.9", linewidth=0, zorder=0)
            if ax is upper:
                # the median of each row joins its largest value by a thin
                # gray line, so each row reads as a range
                ax.vlines(x, entry["median"], entry["largest"], color="0.6",
                          linewidth=1.0, zorder=2)
            for start, stop, _, group_marker, filled in entry["groups"]:
                if 0 < start:
                    # a thin divider before every group after the grid
                    ax.axvline(start - 0.5, color="0.5", linewidth=0.8, zorder=1)
                face = color if filled else "white"
                shown = marker if group_marker is None else group_marker
                ax.scatter(x[start:stop], values[start:stop], s=90, marker=shown,
                           facecolors=face, edgecolors=color, linewidths=1.8, zorder=3)
                if ax is upper:
                    # the median: a small triangle, filled like its group
                    ax.scatter(x[start:stop], entry["median"][start:stop], s=45,
                               marker="v", facecolors=face, edgecolors=color,
                               linewidths=1.3, zorder=3)
            ax.set_yscale("log")
            ax.tick_params(axis="y", labelsize=19)
        upper.axhline(threshold, color="black", linestyle="--", linewidth=1.5, zorder=2)
        lower.axhline(1.0, color="0.5", linewidth=1.0, zorder=2)
        upper.set_ylim(*log_range(np.concatenate([entry["largest"], entry["median"]]),
                                  (threshold,), 2.0))
        lower.set_ylim(*log_range(entry["time"], (1.0,), 1.4))
        upper.set_ylabel(r"$\Delta\chi^2$", fontsize=24)
        lower.set_ylabel("time / MCMC", fontsize=24)
        for _, _, text, group_marker, filled in entry["groups"]:
            handles.append(Line2D([], [], linestyle="none",
                                  marker=marker if group_marker is None else group_marker,
                                  markersize=11, markeredgewidth=1.8,
                                  markerfacecolor=color if filled else "white",
                                  markeredgecolor=color, label=f"{title}: {text}"))
    axes[0].set_xlim(-0.6, len(x) - 0.4)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(ticks, rotation=90, fontsize=22)
    axes[-1].set_xlabel("setting", fontsize=24)
    # each group named once, above the top panel at its first row
    names = []
    for start, _, text, _, _ in first["groups"]:
        names.append(axes[0].text(start - 0.4, 1.03, first["names"][start], fontsize=20,
                                  ha="left", va="bottom",
                                  transform=axes[0].get_xaxis_transform()))
    # the two statistics, in neutral gray: they mark the statistic, not the probe
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=11,
                          color="0.4", label="largest"))
    handles.append(Line2D([], [], linestyle="none", marker="v", markersize=8,
                          color="0.4", label="median"))
    figure.canvas.draw()
    # the probe name to the right of its two panels, centred on them
    for index, (probe, (title, _, _)) in enumerate(PROBES.items()):
        top = axes[2 * index].get_position()
        bottom = axes[2 * index + 1].get_position()
        figure.text(top.x1 + 0.012, (top.y1 + bottom.y0) / 2, title, rotation=270,
                    fontsize=24, ha="left", va="center")
    name_top = max(name.get_window_extent().y1 for name in names)
    anchor = figure.transFigure.inverted().transform((0, name_top))[1] + 0.005
    legend = figure.legend(handles=handles, loc="lower center",
                           bbox_to_anchor=(0.5, anchor), ncol=4, frameon=False,
                           fontsize=22, handletextpad=0.3, columnspacing=1.2)
    # the legend sits above the group names and the panels, and the group
    # names stand side by side: stop when any of them touch
    figure.canvas.draw()
    box = legend.get_window_extent()
    for item in list(axes) + names:
        if box.overlaps(item.get_window_extent()):
            raise ValueError("The legend touches a panel or a group name")
    for left, right in zip(names[:-1], names[1:]):
        if left.get_window_extent().overlaps(right.get_window_extent()):
            raise ValueError("Two group names touch")
    output.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        figure.savefig(output / ("cosmolike_postprocessing" + suffix), dpi=180)
    plt.close(figure)


if "__main__" == __name__:
    parser = ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--records", type=Path, default=RECORDS,
                        help="folder of <probe>/cosmolike_postprocessing.json "
                             "(default w0wa_accuracy next to this script)")
    parser.add_argument("--output", type=Path, default=None,
                        help="folder of the figure (default: --records)")
    args = parser.parse_args()
    output = args.records if args.output is None else args.output
    plot(args.records, output)
    print(f"wrote {output / 'cosmolike_postprocessing.png'} and .pdf")
