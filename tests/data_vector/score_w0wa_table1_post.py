"""Score the postprocessing setting of Table 1 as one setting.

The postprocessing column of Table 1 (README, section "Summary of
recommended settings") joins two scans:
  - the CosmoLike keys come from the selected row of the CosmoLike
    postprocessing scan, which holds CAMB fixed
    (w0wa_accuracy/<probe>/cosmolike_postprocessing.json);
  - kmax_boltzmann and the CAMB keys come from the "high" candidate of
    the w0wa scan (test_w0wa_accuracy.py, candidates()).
Neither scan evaluated this combination. This script evaluates it at the
25 broad and the 25 focused w0wa points and scores it with the scan's
prediction distance,

    delta chi2 = (d - d_finer)^T C^-1 (d - d_finer),

against the scan's "finer" reference, read from the reference store. An
entry computed with older sources passes the store's row check first (one
reference row computed again, reference_store.check_stored_row); a
missing entry or a failed check stops the script, which never recomputes
a whole reference. It also
evaluates the MCMC setting (the ladder's "base") at the broad points, in
the same run, for the time ratios; the ratios are reported only.

Output: w0wa_accuracy/<probe>/table1_postprocessing.txt, with the setting,
the point checksums, the reference entries and one row per point.

To run (from Cocoa/, start_cocoa.sh sourced, OMP_NUM_THREADS set):

    python projects/roman_real/tests/data_vector/score_w0wa_table1_post.py --probe shear
    python projects/roman_real/tests/data_vector/score_w0wa_table1_post.py --probe 3x2pt

--dry-run builds the setting and looks up the references; it evaluates
nothing and writes nothing.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np

import test_w0wa_accuracy as accuracy

# The keys taken from the selected row of the CosmoLike postprocessing
# scan: the four integration keys, the non-Limber cap and both early exits
# (the 3x2pt row may raise the cap above the one of "high").
ROW_KEYS = ("integration_accuracy", "integration_accuracy_ss",
                    "integration_accuracy_gs", "integration_accuracy_gg",
                    "lmax_nonlimber", "nonlimber_tolerance_gg",
                    "nonlimber_tolerance_gs")


def table1_setting(probe, ladder, output_root):
    """Return the Table 1 postprocessing setting of one probe.

    The setting is the "high" candidate with the ROW_KEYS of the selected
    row of the CosmoLike postprocessing scan: the four integration keys,
    the non-Limber cap and both early exits. Every other CosmoLike key of
    that row (accuracyboost, internal_accuracyboost, lmax) must already
    equal the one of "high"; kmax_boltzmann is the only key taken from
    "high" against the row (the scan lowered it to hold CAMB fixed).

    Arguments:
      probe = 'shear' or '3x2pt'.
      ladder = (name, setting) pairs from accuracy.candidates().
      output_root = the folder of the w0wa records (w0wa_accuracy/).

    Returns:
      (setting, row_label): setting = {'likelihood': dict, 'camb': dict};
      row_label = the label of the selected row in the scan record.

    Raises:
      ValueError when another key of the selected row differs from "high".
    """
    path = output_root / probe / "cosmolike_postprocessing.json"
    record = json.loads(path.read_text())
    row = record["post_controls"]["likelihood"]
    setting = deepcopy(dict(ladder)["high"])
    for key in ROW_KEYS:
        # the shear row's non-Limber keys equal those of high (shear does
        # not read them)
        if key in row:
            setting["likelihood"][key] = row[key]
    differ = []
    for key, value in row.items():
        if "kmax_boltzmann" != key and setting["likelihood"].get(key) != value:
            differ.append(f"{key}: high {setting['likelihood'].get(key)}, row {value}")
    if differ:
        raise ValueError("The selected row and high differ beyond the integration "
                         "and non-Limber keys and kmax_boltzmann: " + "; ".join(differ))
    return setting, record["post_label"]


def summary(distance):
    """Return (largest, median, count >= LIMIT) of one set of distances."""
    return (float(np.max(distance)), float(np.median(distance)),
            int(np.count_nonzero(distance >= accuracy.LIMIT)))


def score(probe, output_root, work_root, dry_run):
    """Evaluate and score the Table 1 setting of one probe; write its record."""
    # Step 1: the w0wa example, the ladder, the finer reference and the
    # certified point banks, exactly as the w0wa scan builds them.
    info, like = accuracy.configuration(probe)
    ladder, finer = accuracy.candidates(info, like, probe)
    accuracy.verify_lcdm_start(probe)
    points = accuracy.bank(probe, info)
    setting, row_label = table1_setting(probe, ladder, output_root)
    # The score measures the setting only when the reference computes the
    # non-Limber terms over at least as many multipoles as the setting.
    cap = setting["likelihood"].get("lmax_nonlimber")
    reference_cap = finer["likelihood"].get("lmax_nonlimber")
    if cap is not None and reference_cap is not None and cap > reference_cap:
        raise ValueError(f"The Table 1 setting has the non-Limber cap {cap}, above the "
                         f"cap {reference_cap} of the finer reference; the score would "
                         "measure the reference's truncation, not the setting.")

    # Step 2: the finer references of the scan at both banks, from the
    # store: "finer" at the focused rows, "broad_finer" at the broad rows.
    # The keys are those of accuracy.stored_references; the lookup asks
    # for a row check (check=True) of an entry computed with older sources.
    from shared_test_units import reference_store
    store = reference_store.open_store(tests_dir=accuracy.TESTS, producer=__file__)
    stored = accuracy.stored_references(probe, like, ladder, finer, points, store)
    labels = {"broad": "broad_finer", "focused": "finer"}
    for rows, label in labels.items():
        entry = reference_store.lookup(context=store, key=stored[label]["key"],
                                       check=True)
        stored[label]["entry"] = entry
        if entry is None:
            raise ValueError(f"The reference store holds no {label} reference for the "
                             f"current computation ({stored[label]['key']['reason']}); "
                             "run test_w0wa_accuracy.py --run first")
        print(f"{probe} {rows} reference ({label}): {entry['file']}, row check "
              f"{'pending' if entry['check_pending'] else 'not needed'}", flush=True)
    # the likelihood keys of the setting that differ from the MCMC setting
    base = dict(ladder)["base"]["likelihood"]
    changed = {}
    for key, value in setting["likelihood"].items():
        if base.get(key) != value:
            changed[key] = value
    print(f"{probe} Table 1 setting, likelihood keys that differ from MCMC: {changed}; "
          f"CAMB AccuracyBoost {setting['camb']['AccuracyBoost']}, k_per_logint "
          f"{setting['camb']['k_per_logint']}, kmax {setting['camb']['kmax']}", flush=True)
    if dry_run:
        return

    # Step 3: the Table 1 setting at both banks and the MCMC setting at the
    # broad bank; each evaluate() call runs in a new process.
    work = work_root.resolve() / probe
    work.mkdir(parents=True, exist_ok=True)
    measured = {}
    for rows in ("broad", "focused"):
        measured[rows] = accuracy.evaluate(probe, setting, points[rows],
                                           work / f"table1_post_{rows}.npz")
    mcmc = accuracy.evaluate(probe, dict(ladder)["base"], points["broad"],
                             work / "table1_mcmc_broad.npz")

    # Step 4: delta chi2 against the stored finer reference. A pending
    # entry first passes the row check: the finer setting computed again
    # at one stored row (a new process), compared with the stored row.
    # reference_result then checks the stored precision digest, mask and
    # row count against the measured setting before lending them.
    distance = {}
    for rows, label in labels.items():
        entry = stored[label]["entry"]

        def finer_row(row):
            """Return the finer data vector at one stored row (n_data,)."""
            result = accuracy.evaluate(probe, finer, [points[rows][row]],
                                       work / f"table1_check_{label}.npz")
            return result["vectors"][0]

        passed = reference_store.check_stored_row(
            context=store, key=stored[label]["key"], entry=entry,
            precision=measured[rows]["precision"], evaluate_row=finer_row)
        print(f"{probe} {label}: {stored[label]['key']['reason']}", flush=True)
        if not passed:
            raise ValueError(f"The stored {label} reference failed its row check; "
                             "run test_w0wa_accuracy.py --run to compute it again")
        reference = accuracy.reference_result(stored[label], None, measured[rows],
                                              store, True)
        distance[rows] = accuracy.distances(measured[rows], reference)

    # Step 5: time ratios over the broad rows (report only), defined as in
    # Table 1: CosmoLike = ratio of the mean times, CAMB = median of the
    # per-row ratios. Column 0 of costs is CosmoLike, column 1 CAMB.
    post_costs = measured["broad"]["costs"]
    mcmc_costs = mcmc["costs"]
    cosmolike_ratio = float(np.mean(post_costs[:, 0]) / np.mean(mcmc_costs[:, 0]))
    camb_ratio = float(np.median(post_costs[:, 1] / mcmc_costs[:, 1]))
    total_ratio = float(np.median(post_costs.sum(axis=1) / mcmc_costs.sum(axis=1)))

    # Step 6: the record (paths relative to Cocoa/).
    script = str(Path(__file__).resolve().relative_to(accuracy.COCOA))
    folder = accuracy.REFERENCE / probe
    lines = [
        f"# roman_real w0wa {probe}: the Table 1 postprocessing setting scored as one "
        f"setting against the finer reference of the w0wa scan",
        f"# producer: {script}",
        f"# CosmoLike keys: the selected row of cosmolike_postprocessing.json "
        f"({row_label}); kmax_boltzmann and CAMB: the high candidate of the w0wa scan",
        f"# setting, likelihood keys that differ from the MCMC setting: "
        f"{json.dumps(changed, sort_keys=True)}",
        f"# setting, CAMB: AccuracyBoost {setting['camb']['AccuracyBoost']}, "
        f"k_per_logint {setting['camb']['k_per_logint']}, kmax {setting['camb']['kmax']}",
        f"# setting sha256 (canonical JSON): {accuracy.canonical(setting)}",
        f"# finer reference setting sha256 (canonical JSON): {accuracy.canonical(finer)}",
        f"# broad points: prior_25.txt sha256 {accuracy.digest(folder / 'prior_25.txt')}, "
        f"rows sha256 {accuracy.canonical(points['broad'])}",
        f"# focused points: focused_25_joint.txt sha256 "
        f"{accuracy.digest(folder / 'focused_25_joint.txt')}, "
        f"rows sha256 {accuracy.canonical(points['focused'])}",
    ]
    for line in reference_store.usage_lines(store):
        lines.append("# " + line)
    lines.append(f"# limit: delta chi2 < {accuracy.LIMIT:g} at every point")
    for rows in ("broad", "focused"):
        largest, median, failures = summary(distance[rows])
        lines.append(f"# {rows}: largest delta chi2 {largest:.6g}, median {median:.6g}, "
                     f"points >= {accuracy.LIMIT:g}: {failures} of {len(distance[rows])}")
    lines.append(f"# time over the MCMC setting at the broad points (report only, "
                 f"{os.environ['OMP_NUM_THREADS']} OpenMP threads): CosmoLike "
                 f"{cosmolike_ratio:.3g} (ratio of the means), CAMB {camb_ratio:.3g} "
                 f"(median of the per-point ratios), CosmoLike + CAMB {total_ratio:.3g} "
                 f"(median of the per-point ratios)")
    lines.append("# bank row delta_chi2 cosmolike_s camb_s")
    for rows in ("broad", "focused"):
        for index in range(len(distance[rows])):
            cost = measured[rows]["costs"][index]
            lines.append(f"{rows} {index} {distance[rows][index]:.17g} "
                         f"{cost[0]:.6g} {cost[1]:.6g}")
    output = output_root / probe / "table1_postprocessing.txt"
    output.write_text("\n".join(lines) + "\n")
    for line in lines:
        if line.startswith("#"):
            print(line, flush=True)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path, default=accuracy.OUTPUT)
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Folder of the evaluation files (default chains/w0wa_accuracy)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build the setting and look up the references only")
    arguments = parser.parse_args()
    score(arguments.probe, arguments.output, arguments.work, arguments.dry_run)
