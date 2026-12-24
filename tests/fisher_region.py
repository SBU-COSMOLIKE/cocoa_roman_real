"""Draw the focused test samples from the saved Fisher summaries, or recompute them.

A focused sample is the 25 points near the fiducial at which the accuracy
tests compare a calculation with a more accurate one: 13 inside the joint
68% region of a Fisher Gaussian and 12 between its 68% and 95% regions.
Each region comes from a small committed Fisher summary in
tests/fisher_reference/ (E5, N-models, native, w0wa banks); pins.json
holds the digest of every pinned table.

Usage (from the activated Cocoa/ folder):
    python projects/roman_real/tests/fisher_region.py MODE [options]

Modes:
  draw               redraw the focused tables (--tables e5,nmodels,native,w0wa;
                     --install writes the committed tables and pins)
  dry-run            check summarize and draw without a model (--output DIR)
  compute            recompute a Fisher summary (--kind e5|nmodels|w0wa,
                     --model tatt, --launcher, --install); hours
  summarize          the conditional LCDM summary of a Fisher archive
                     (--probe, --fisher, --model tatt, --install)
  matched-benchmark  write the matched w0wa benchmark (--probe, --install)
  joint-points       write a missing joint_points.json of each E5 folder
  publish            copy the text records of an E5 comparison or FoM
                     screen (--kind e5|fom --probe --run); --kind run
                     --run RUN publishes a test run into tests/ (developer);
                     it refuses a run that stopped early or holds a failed
                     step, unless --accept-failed STEP names that step
  check-receipt      print whether a FoM screen's receipt matches today's
                     (--kind fom --probe)

Without --install no committed file changes. Details: the FAQs of
tests/data_vector/README.md and the function of each mode.

A compute whose FoM verdict fails (the last two settings differ by 1% or
more) exits with a nonzero status. With --kind e5 or nmodels inside a
test run (COCOA_TEST_RUN set) and an output that holds every file,
--install first copies the new summary into the run's copy of tests/.
Outside a run a failed compute installs nothing.
"""

import os
import sys

# Thread ownership before NumPy, CAMB or the native library loads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import argparse
import shlex
import shutil
from pathlib import Path

TESTS = Path(__file__).resolve().parent
PROJECT = TESTS.parent
ROOT = PROJECT.parents[1]
# The committed N-models summary of each probe (the conditional Fisher
# of the example that probe's N-models check evaluates).
NMODELS_EXAMPLES = {
    "3x2pt": "example2",
}
# The frozen LCDM example of each probe: its conditional LCDM summary and
# the focused points of the native integration check (u.NATIVE_FOCUSED).
LCDM_EXAMPLES = {
    "shear": "example1",
    "3x2pt": "example2",
}

sys.path.insert(0, str(TESTS))
import cocoa_test_utils as u  # noqa: E402  (puts cosmolike_core on the path)
from shared_test_units.worker_process import run_worker
from shared_test_units.fisher_failure import (
    fisher_reference_complete, complete_failed_install_output,
)
from shared_test_units.baseline_yamls import chains_root
from run_output import display_paths  # noqa: E402


def display_path(text):
    """Shorten project paths on a terminal while retaining tee log paths."""
    if os.environ.get("COCOA_TEST_RUN"):
        return text
    return display_paths(text)

# the sigma8 window of every broad test sample (one definition)
SIGMA8_WINDOW = u.SIGMA8_WINDOW

# The saved Fisher references: in a run of run_end_to_end.sh its copy in
# RUN/tests/ (u.test_output), which the draws and publish write; else the
# committed folder.
REFERENCE = Path(u.test_output("fisher_reference"))
# Without --install, draw, joint-points and matched-benchmark write into
# CHAINS/<mode>/ (the project's chains/, which git does not track).
CHAINS = PROJECT / "chains" / "fisher_region"
# The saved E5 reference folder of each probe.
E5_FOLDERS = {
    "shear": REFERENCE,
    "3x2pt": REFERENCE / "3x2pt",
}


def run_existing(arguments, launcher, failed_output=None, failed_kind="contours"):
    """Run check_fom_convergence.py, the existing Fisher route, with arguments.

    Arguments:
      arguments = list of command-line arguments of check_fom_convergence.py.
      launcher  = MPI launcher text (for example "mpirun -n 2 --bind-to none"), or
                  None for one process.

    A complete failed FoM verdict is returned only inside COCOA_TEST_RUN,
    so compute can install the run-local reference before exiting nonzero.
    Other failures raise SystemExit with the route's exit status.
    """
    script = str(TESTS / "check_fom_convergence.py")
    command = [sys.executable, script, *arguments]
    if launcher:
        # the launcher runs the script under mpi4py; the route splits
        # its work across the ranks with --mpi
        command = [*shlex.split(launcher), sys.executable, "-m", "mpi4py",
                   script, *arguments, "--mpi"]
    if os.environ.get("COCOA_TEST_RUN"):
        # The driver logs this command before printing its short step title.
        print("Running: " + shlex.join(command), flush=True)
    else:
        probe = arguments[arguments.index("--probe") + 1]
        model = " with TATT" if "--tatt" in arguments else ""
        print(f"Computing the {probe} Fisher forecast{model}", flush=True)
    status = run_worker(command, cwd=ROOT, check=False).returncode
    if status and not (failed_output is not None and os.environ.get("COCOA_TEST_RUN")
                       and fisher_reference_complete(failed_output, failed_kind)):
        raise SystemExit(status)
    return status


def install_e5(output, probe):
    """Copy a new E5 Fisher summary (output/reference) into the probe's folder.

    The point tables and their records are not copied: draw writes the
    focused ones; the broad tables of the folder and joint_points.json,
    which records them, are kept.
    """
    target = E5_FOLDERS[probe]
    for path in sorted((output / "reference").iterdir()):
        name = path.name
        skip = (name.startswith("prior_") or name.startswith("focused_")
                or "joint_points.json" == name)
        if skip or not path.is_file():
            continue
        shutil.copyfile(path, target / name)
        if os.environ.get("COCOA_TEST_RUN"):
            print(f"Installed {target / name}", flush=True)


def summarize(fisher, probe, install, model="nla"):
    """Write the conditional LCDM Fisher summary of a Fisher archive (no model runs).

    model "tatt" summarizes a TATT Fisher (compute --model tatt): the
    TATT coefficients are sampled coordinates, the summary goes to
    u.NATIVE_FOCUSED_TATT and no contours are written.

    The summary is the sub-matrix of the frozen example's sampled
    coordinates (shared_test_units.suites.write_nmodels_fisher_summary):
    w and w0pwa sit at the Fisher center (-1, -1) and their rows and
    columns are dropped. The 3x2pt summary also defines the N-models
    region, so its contours are written too. Without install the files
    go next to the archive's folder; with install the summary replaces
    the committed one (u.NATIVE_FOCUSED) and its pin is written.
    """
    from shared_test_units.suites import write_nmodels_fisher_summary

    example = LCDM_EXAMPLES[probe]
    if "tatt" == model:
        relative = u.NATIVE_FOCUSED_TATT[example]
        output = fisher.parent.parent / f"lcdm_summary_{probe}_tatt.json"
        if install:
            output = Path(u.test_output(relative))
        digest = write_nmodels_fisher_summary(u=u, example=example, fisher_path=fisher,
                                              output=output, tatt=True)
        if install:
            u.write_focused_pin(relative, digest)
            next_draw("native")
        return
    output = fisher.parent.parent / f"lcdm_summary_{probe}.json"
    relative = u.NATIVE_FOCUSED[example][0]
    if install:
        output = Path(u.test_output(relative))
    digest = write_nmodels_fisher_summary(u=u, example=example,
                                          fisher_path=fisher, output=output)
    if probe in NMODELS_EXAMPLES:
        contours = output.with_name(f"nmodels_contours_{probe}.json")
        if install:
            contours = Path(u.test_output(u.EXAMPLES[example]["nmodels_focused_fisher"]))
        write_focused_contours(output, contours)
    if install:
        u.write_focused_pin(relative, digest)
        next_draw("nmodels,native")


def next_draw(tables):
    """Show the next command only when the caller runs the steps by hand."""
    if not os.environ.get("COCOA_TEST_RUN"):
        from run_output import highlight

        print(highlight(f"Next: fisher_region.py draw --tables {tables}"), flush=True)



def write_focused_contours(summary_path, output, table=None):
    """Save the marginal contours using the metric recorded in the summary."""
    import json
    from shared_test_units.figures import summary_ellipses

    summary = json.loads(Path(summary_path).read_text())
    names = summary["names"]
    levels = summary_ellipses(
        path=summary_path if table is None else table,
        pair=("omegam", "As_1e9"),
    )
    if levels is None:
        raise ValueError(f"{summary_path}: missing matter density or primordial amplitude")
    count = len(names)
    record = {
        "names": names,
        "panels": {"omegam": levels},
        "conditional_fisher_sha256": summary["provenance"]["source_sha256"],
        "definition": (
            "Two-dimensional marginal Gaussian levels of the fixed-LCDM "
            f"{count}-parameter Fisher approximation. Joint draws are limited by "
            f"the {count}-dimensional Gaussian 95% ellipsoid and the current prior. "
            "The contours use the covariance that generated the focused points."
        ),
    }
    Path(output).write_text(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"Wrote {display_path(str(output))}", flush=True)


def draw(tables, output=None, mpi_comm=None):
    """Redraw the selected focused tables from the committed summaries.

    Arguments:
      tables   = list of "e5", "nmodels", "native", "w0wa".
      mpi_comm = optional communicator for the CAMB sigma8 cuts.
      output   = None writes the committed tables and pins; a folder receives the e5
                 tables (one subfolder per probe), the nmodels and native tables and
                 their pin file pins.json instead.

    Raises:
      ValueError when a native draw's summary differs from its pin.
    """
    os.chdir(ROOT)
    pins_file = u.FOCUSED_PINS_FILE
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        pins_file = str(output / "pins.json")
    if "e5" in tables:
        from shared_test_units.readme_results import redraw_e5_focused_tables

        for probe, folder in E5_FOLDERS.items():
            destination = None
            if output is not None:
                destination = output / probe
                destination.mkdir(parents=True, exist_ok=True)
            digests = redraw_e5_focused_tables(
                project=PROJECT,
                reference=folder,
                sigma8_window=SIGMA8_WINDOW,
                tatt_point=u.TATT_POINT,
                destination=destination,
                mpi_comm=mpi_comm,
            )
            if mpi_comm is not None and 0 != mpi_comm.Get_rank():
                continue
            # the pin key is the committed path, relative to tests/
            # (fisher_reference/... whether folder is the committed one or
            # the run's copy)
            relative = str(Path("fisher_reference")
                           / (folder / "focused_nuisance_25.npz").relative_to(REFERENCE))
            u.write_focused_pin(relative, digests["focused_nuisance_25.npz"],
                                path=pins_file)
    if mpi_comm is not None and 0 != mpi_comm.Get_rank():
        return
    if "nmodels" in tables:
        from shared_test_units.suites import write_nmodels_focused_table

        for example in NMODELS_EXAMPLES.values():
            write_nmodels_focused_table(u=u, example=example, output_dir=output)
            table = u.NMODELS_FOCUSED_POINT_TABLES[example][0]
            contours = u.EXAMPLES[example]["nmodels_focused_fisher"]
            if output is None:
                table = u.test_output(table)
                contours = u.test_output(contours)
            else:
                table = output / table
                contours = output / Path(contours).name
            summary = u.test_input(u.NMODELS_FOCUSED_FISHER[example][0])
            write_focused_contours(summary, contours, table=table)
    if "native" in tables:
        from shared_test_units.suites import write_native_focused_table

        for example in LCDM_EXAMPLES.values():
            summary, table = u.NATIVE_FOCUSED[example]
            # the pinned summary: the run's copy in a test run
            summary_path = Path(u.test_input(summary))
            if u.sha256_of(summary_path) != u.focused_pin(summary):
                raise ValueError(f"{summary_path} differs from its pin in "
                                 f"{u.FOCUSED_PINS_FILE}; run summarize --install.")
            destination = Path(u.test_output(table))
            if output is not None:
                destination = output / Path(table).name
            digest = write_native_focused_table(
                u=u,
                example=example,
                summary_path=summary_path,
                output=destination,
            )
            u.write_focused_pin(table, digest, path=pins_file)
    if "w0wa" in tables:
        # the existing bank route, redrawing each bank in place
        for probe in ("shear", "3x2pt"):
            bank = str(REFERENCE / "mcmc_w0wa" / probe)
            run_existing(["--mcmc-w0wa", "--probe", probe,
                          "--bank-reference", bank, "--output", bank], None)


# The point tables of an E5 folder that joint_points.json records: the
# 25 broad points (drawn from the benchmark prior) and the 25 focused
# points (drawn from the Fisher region by draw).
JOINT_TABLES = ("prior_25_joint.txt", "focused_25_joint.txt")


def write_joint_points(output=None):
    """Write joint_points.json for every E5 folder that has none.

    joint_points.json records the columns, row counts and SHA-256 digests of
    the point tables of an E5 folder; draw needs it. This function builds the
    first file from prior_25_joint.txt and benchmark.yaml, without a model.
    An existing file is kept as it is.

    Arguments:
      output = None writes into each E5 folder; a folder receives
               <probe>/joint_points.json instead (dry runs).

    Returns:
      nothing; prints the path of every file written or kept.

    Raises:
      ValueError when the broad table is missing, its header differs
      from the benchmark's sampled names, or its row count is not 25.
    """
    import json

    import numpy as np
    from cobaya.yaml import yaml_load_file

    for probe, folder in E5_FOLDERS.items():
        destination = folder
        if output is not None:
            destination = output / probe
        path = destination / "joint_points.json"
        if path.exists():
            print(f"Kept {display_path(str(path))}", flush=True)
            continue
        broad = folder / JOINT_TABLES[0]
        if not broad.is_file():
            raise ValueError(f"{broad} is missing; joint_points.json records it.")
        # the header line "# name name ..." gives the columns
        with broad.open() as stream:
            columns = stream.readline().removeprefix("#").split()
        benchmark = folder / "benchmark.yaml"
        params = yaml_load_file(str(benchmark))["params"]
        sampled = []
        for name, specification in params.items():
            if isinstance(specification, dict) and "prior" in specification:
                sampled.append(name)
        if sorted(sampled) != columns:
            raise ValueError(
                f"The columns of {broad} {columns} must be the sorted sampled "
                f"parameters of {benchmark} {sorted(sampled)}.",
            )
        rows = np.loadtxt(broad, ndmin=2)
        if (25, len(columns)) != rows.shape:
            raise ValueError(f"{broad} holds {rows.shape} values; 25 rows of "
                             f"{len(columns)} columns are required.")
        digests = {}
        for name in JOINT_TABLES:
            if (folder / name).is_file():
                digests[name] = u.sha256_of(str(folder / name))
        record = {
            "probe": probe,
            "rows_per_table": len(rows),
            "columns": columns,
            "sha256": digests,
            "benchmark_at_generation": {
                "file": benchmark.name,
                "sha256": u.sha256_of(str(benchmark)),
            },
            "broad": {
                "source": JOINT_TABLES[0],
                "method": (
                    "The committed broad table, recorded by fisher_region.py "
                    "joint-points; the draw that wrote it is not part of "
                    "this record."
                ),
            },
        }
        destination.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Wrote {display_path(str(path))}", flush=True)


# The w0wa MCMC example each probe's matched benchmark copies, and the
# Evaluate example whose override gives its fiducial, read from their
# baseline copies (u.test_yaml), never from the user's examples. A copy
# lists every class option, so dict.update below gives the same block.
MATCHED_EXAMPLES = {
    "shear": ("mcmc/EXAMPLE_MCMC3.yaml", "EXAMPLE_EVALUATE1.yaml"),
    "3x2pt": ("mcmc/EXAMPLE_MCMC4.yaml", "EXAMPLE_EVALUATE2.yaml"),
}


def split_amplitude_cut(prior):
    """Return a prior block with the max-over-bins amplitude cut split per bin.

    The examples bound the clustering amplitude with one prior,
    (A/A0) max_i (b_i/b0_i)^2 <= L; the shared Fisher accepts each hard
    cut only in the per-bin form (A/A0)(b_i/b0_i)^2 <= L, one prior
    amplitude_cut_<b_i> per lens bin (shared_test_units.fisher.
    declared_amplitude_bias_cuts). The numbers keep the text of the
    example; the split is refused unless the per-bin cuts, joined again
    with max, give the original expression (same syntax tree).

    Arguments:
      prior = the prior block of the example ({name: lambda text}).

    Returns:
      a new block in the same order, amplitude_cut replaced by the
      per-bin priors; a block without amplitude_cut is returned as is.
    """
    import ast
    import re

    if "amplitude_cut" not in prior:
        return dict(prior)
    text = prior["amplitude_cut"]
    found = re.match(r"^lambda\s+(\w+),.*?:\s*0\.0\s+if\s+\(\s*\1\s*/\s*([^()\s]+)\s*\)"
                     r"\s*\*\s*max\((.*)\)\s*<=\s*(\S+)\s+else\s+-np\.inf$", text)
    if found is None:
        raise ValueError(f"Unknown amplitude_cut form: {text}")
    amplitude, reference, terms, limit = found.groups()
    pairs = re.findall(r"\(\s*(\w+)\s*/\s*([^()\s]+)\s*\)\*\*2", terms)
    names = ", ".join(bias for bias, _ in pairs)
    ratios = ", ".join(f"({bias}/{fiducial})**2" for bias, fiducial in pairs)
    joined = (f"lambda {amplitude}, {names}: 0.0 if ({amplitude}/{reference})*"
              f"max({ratios}) <= {limit} else -np.inf")
    if ast.dump(ast.parse(joined)) != ast.dump(ast.parse(text)):
        raise ValueError(f"amplitude_cut does not split per bin: {text}")
    split = {}
    for name, value in prior.items():
        if "amplitude_cut" != name:
            split[name] = value
            continue
        for bias, fiducial in pairs:
            split["amplitude_cut_" + bias] = (
                f"lambda {amplitude}, {bias}: 0.0 if ({amplitude}/{reference})*"
                f"({bias}/{fiducial})**2 <= {limit} else -np.inf")
    return split


def matched_benchmark(probe, output=None):
    """Write the matched w0wa benchmark of one probe from its MCMC example.

    The w0wa MCMC example written out for the Fisher route: the class-yaml
    likelihood block and params updated with the example's, the amplitude
    cut split per bin (split_amplitude_cut), and the Evaluate example's
    override as sampler.evaluate.override.

    Arguments:
      probe  = "shear" or "3x2pt".
      output = the yaml to write; None writes
               tests/fisher_reference/mcmc_w0wa/<probe>/benchmark.yaml.

    Returns:
      the path written.
    """
    import copy

    from cobaya.yaml import yaml_dump, yaml_load_file

    mcmc, evaluate = MATCHED_EXAMPLES[probe]
    example = yaml_load_file(str(PROJECT / u.test_yaml(mcmc)))
    fiducial = yaml_load_file(str(PROJECT / u.test_yaml(evaluate)))
    name = next(iter(example["likelihood"]))
    defaults = yaml_load_file(str(PROJECT / "likelihood" / (name.split(".")[-1] + ".yaml")))
    # deep copies: the two blocks must not share objects (yaml_dump would
    # write anchors and aliases for them)
    params = copy.deepcopy(defaults["params"])
    likelihood = copy.deepcopy(defaults)
    likelihood.update(example["likelihood"][name] or {})
    params.update(example["params"])
    override = {}
    for key, value in fiducial["sampler"]["evaluate"]["override"].items():
        override[key] = value
        if "omegam" == key:
            for dark in ("w0pwa", "w"):
                override[dark] = float(fiducial["params"][dark]["value"])
    benchmark = {}
    for key, value in example.items():
        if "likelihood" == key:
            value = {name: likelihood}
        elif "params" == key:
            value = params
        elif "prior" == key:
            value = split_amplitude_cut(value)
        elif "sampler" == key:
            value = {"evaluate": {"N": 1, "override": override}}
        elif "output" == key:
            value = f"./projects/{PROJECT.name}/chains/mcmc_w0wa_fisher/{probe}"
        benchmark[key] = value
    if output is None:
        output = REFERENCE / "mcmc_w0wa" / probe / "benchmark.yaml"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml_dump(benchmark))
    print(f"Wrote {display_path(str(output))}", flush=True)
    return output


# Where publish copies the text records of each kind of run, relative to
# tests/, and the suffixes it copies (small text records; arrays and
# figures stay in the run folder).
PUBLISH_FOLDERS = {
    "e5": "data_vector/figures/e5_{probe}",
    "fom": "fisher_reference/forecast_{probe}",
}
PUBLISH_SUFFIXES = (".txt", ".tsv", ".yaml", ".json")
# The README figures of an E5 run (Figures 11 and 12), which publish
# --kind e5 writes beside the published folder: copies of the run's
# fisher/emulator_fisher.png.
E5_FIGURES = {
    "shear": "emulator_precision.png",
    "3x2pt": "emulator_precision_3x2pt.png",
}
# A text record above this size (bytes) is refused: the published files
# are meant to be read and reviewed in git diff.
PUBLISH_LARGEST_FILE = 2 * 1024 * 1024
# The provenance file publish writes into every published folder; a
# folder without it was not written by publish and is never replaced.
PUBLISH_RECORD = "published_from.txt"


def publish(kind, probe, run, published=None):
    """Copy the text records of a finished E5 comparison or FoM screen.

    The published folder is replaced as a whole and gets PUBLISH_RECORD;
    files with a suffix of PUBLISH_SUFFIXES are copied with their layout.
    For kind e5 the run's fisher/emulator_fisher.png also goes to
    E5_FIGURES[probe].

    Arguments:
      kind      = "e5" or "fom".
      probe     = "shear" or "3x2pt".
      run       = the --output folder of the run (Path).
      published = destination folder, or None for the folder of PUBLISH_FOLDERS below
                  tests/.

    Returns:
      nothing; prints "CHANGED" or "unchanged" for the published folder.

    Raises:
      ValueError when the run did not finish, a file is too large, or the
      destination exists without PUBLISH_RECORD.
    """
    from shared_test_units.common import cocoa_relative_path

    run = Path(run).resolve()
    finished = run / "summary.txt"
    if "fom" == kind:
        finished = run / "fisher" / "fom_accuracy.tsv"
    if not finished.is_file():
        raise ValueError(f"{run} has no {finished.name}; the {kind} run did not finish.")
    if published is None:
        published = Path(u.test_output(PUBLISH_FOLDERS[kind].format(probe=probe)))
    published = Path(published)
    # List and hash the exact files before the replacement guard. A retry
    # may already have this run's deterministic provenance and receipt.
    files = []
    for path in sorted(run.rglob("*")):
        if not path.is_file() or path.suffix not in PUBLISH_SUFFIXES:
            continue
        if path.stat().st_size > PUBLISH_LARGEST_FILE:
            raise ValueError(
                f"{path} has {path.stat().st_size} bytes, above "
                f"{PUBLISH_LARGEST_FILE}; publish copies small text records only.")
        files.append(path)
    lines = [
        f"kind {kind}",
        f"probe {probe}",
        f"run {cocoa_relative_path(path=run, tests_dir=TESTS)}",
    ]
    for path in files:
        lines.append(f"{u.sha256_of(path)}  {path.relative_to(run)}")
    figure = run / "fisher" / "emulator_fisher.png"
    if "e5" == kind and figure.is_file():
        lines.append(f"{u.sha256_of(figure)}  ../{E5_FIGURES[probe]}")
    record_bytes = ("\n".join(lines) + "\n").encode()
    expected_files = {PUBLISH_RECORD: record_bytes}
    if "fom" == kind:
        import json

        receipt_bytes = (json.dumps({"parts": fom_receipt_parts(probe=probe)},
                                    indent=2, sort_keys=True) + "\n").encode()
        expected_files[FOM_RECEIPT] = receipt_bytes
    from shared_test_units.publication_guard import check_replacement

    check_replacement(
        project=PROJECT,
        source=run,
        target=published,
        figure=published.resolve().parent / E5_FIGURES[probe] if "e5" == kind else None,
        expected_files=expected_files,
    )
    # Step 3: the old folder, compared before it is replaced
    old = {}
    if published.exists():
        if not (published / PUBLISH_RECORD).is_file():
            raise ValueError(
                f"{published} exists without {PUBLISH_RECORD}; it was not written "
                "by publish. Move it away, then rerun.")
        for path in sorted(published.rglob("*")):
            # the record and the FoM receipt are written by publish, not
            # copied from the run, so they do not enter the comparison
            if path.is_file() and path.name not in (PUBLISH_RECORD, FOM_RECEIPT):
                old[str(path.relative_to(published))] = path.read_bytes()
        shutil.rmtree(published)
    # Step 4: the copies and the record
    new = {}
    for path in files:
        relative = path.relative_to(run)
        target = published / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        new[str(relative)] = path.read_bytes()
    if "e5" == kind:
        # the README figure: compare_emulator_camb.py drew it from the
        # records copied above (points.txt, distances.txt, local/ and
        # fisher/contours.json)
        name = E5_FIGURES[probe]
        if figure.is_file():
            target = published.parent / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(figure, target)
            print(f"Installed {display_path(str(target))}", flush=True)
        else:
            print(f"{display_path(str(figure))} does not exist; {name} is not written",
                  flush=True)
    published.mkdir(parents=True, exist_ok=True)
    (published / PUBLISH_RECORD).write_bytes(record_bytes)
    if "fom" == kind:
        # the receipt of the screen: the digests of its inputs and sources at
        # publication; check-receipt compares them with today's files
        (published / FOM_RECEIPT).write_bytes(receipt_bytes)
    state = "unchanged"
    if old != new:
        state = "CHANGED"
    print(f"Published {len(files)} records of {run.name} into "
          f"{display_path(str(published))} ({state})",
          flush=True)


# The receipt of a published FoM screen, next to its records.
FOM_RECEIPT = "receipt.json"


def publish_run(run, accept_failed=()):
    """Copy the published files of a finished test run into tests/ (developer step).

    The run's reference-store entries go into the committed store, and the
    new or changed files of RUN/tests/ into tests/. publish_run.sh also
    copies the run's working yamls into tests/baseline_yamls/. Review the
    result with git diff before committing.

    Before any copy, publication_guard.check_run_complete refuses a run that
    stopped early or holds a failed step that accept_failed does not name.
    require_current_record and the file-conflict check of changed_paths run
    after it, whatever accept_failed names.

    Arguments:
      run           = the run folder (chains/data_vector_tests/<run>).
      accept_failed = completed failures to publish anyway (--accept-failed):
                      step names, or comma lists of them.

    Returns:
      0 when the records were published.

    Raises:
      ValueError when run has no tests/ folder or when a check fails; nothing
      is copied then.
    """
    import filecmp
    import shutil

    from shared_test_units import reference_store
    from shared_test_units.nonlimber_checks import require_current_record

    run = Path(run).resolve()
    source = run / "tests"
    if not source.is_dir():
        raise ValueError(f"{run} has no tests/ folder; it is not a run folder of "
                         "run_end_to_end.sh")
    # interrupted steps, missing stages and unnamed failures stop here
    from shared_test_units import publication_guard
    publication_guard.check_run_complete(project=PROJECT, run=run,
                                         accept_failed=accept_failed)
    require_current_record(project=PROJECT, run=run)
    from shared_test_units.publication_guard import changed_paths

    changed = changed_paths(project=PROJECT, run=run)
    # Step 1: the reference store
    store = Path(reference_store.STORE_SUBFOLDER)
    copied = 0
    written = reference_store.publish_store(
        run_store=source / store,
        committed=TESTS / store,
    )
    for name in written:
        print(f"published {display_path(str(Path(name).relative_to(ROOT)))}",
              flush=True)
        copied += 1
    # Step 2: the records
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if store in relative.parents:
            continue
        # Machine-specific paired timings belong to the run, including
        # runs that put them next to the accuracy records.
        if relative.match("data_vector/w0wa_accuracy/*/timing.json"):
            continue
        # caches and file-manager metadata are never published
        if ("__pycache__" in relative.parts or ".pyc" == path.suffix
                or ".DS_Store" == path.name):
            continue
        target = TESTS / relative
        if str(Path("tests") / relative) not in changed:
            continue
        if target.is_file() and filecmp.cmp(path, target, shallow=False):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        print(f"published {display_path(str(target.relative_to(ROOT)))}",
              flush=True)
        copied += 1
    project_path = display_path(str(PROJECT.relative_to(ROOT)))
    print(f"{copied} file(s) published from "
          f"{display_path(str(run.relative_to(ROOT)))}; review with "
          f"git -C {project_path} diff -- tests", flush=True)
    return 0


def fom_receipt_parts(probe):
    """Return the digest of every part the standard FoM screen is computed from.

    No model is built. The parts are store_identity (source files and model
    physics), numerical_settings (the resolved likelihood block and CAMB
    extra_args) and fisher (compare_emulator_camb.standard_fom_inputs).
    Thread counts and timings are not parts.

    Arguments:
      probe = "shear" or "3x2pt".

    Returns:
      dict {part name: SHA-256 digest}.
    """
    from check_fom_convergence import JOINT_LADDER
    from compare_emulator_camb import standard_fom_inputs
    from shared_test_units import reference_store
    from shared_test_units.common import computation_sources_digest

    inputs = standard_fom_inputs(probe=probe, ladder=JOINT_LADDER)
    info = inputs.pop("info")
    like = next(iter(info["likelihood"]))
    numerical = {
        "likelihood": info["likelihood"][like],
        "camb": info["theory"]["camb"]["extra_args"],
    }
    identity = {
        "computation_sources_sha256": computation_sources_digest(
            cocoa_root=ROOT,
            project=PROJECT.name,
        ),
        "physics_sha256": reference_store.physics_digest(info=info, cocoa_root=ROOT),
    }
    return {
        "store_identity": reference_store.canonical_digest(value=identity),
        "numerical_settings": reference_store.canonical_digest(
            value=reference_store.portable(value=numerical, cocoa_root=ROOT)),
        "fisher": reference_store.canonical_digest(
            value=reference_store.portable(value=inputs, cocoa_root=ROOT)),
    }


def check_fom_receipt(probe, published=None):
    """Print whether the published FoM screen was computed from today's parts.

    Arguments:
      probe     = "shear" or "3x2pt".
      published = the published folder, or None for the project's.

    Returns:
      nothing. The printed line is "fom_<probe> receipt: match" or
      "fom_<probe> receipt: repeat: <reason>".
    """
    import json

    if published is None:
        published = Path(u.test_output(PUBLISH_FOLDERS["fom"].format(probe=probe)))
    path = Path(published) / FOM_RECEIPT
    if not path.is_file():
        print(f"fom_{probe} receipt: repeat: "
              f"{display_path(str(path))} does not exist", flush=True)
        return
    saved = json.loads(path.read_text())["parts"]
    today = fom_receipt_parts(probe=probe)
    differing = []
    for name in sorted(set(saved) | set(today)):
        if saved.get(name) != today.get(name):
            differing.append(name)
    if differing:
        print(f"fom_{probe} receipt: repeat: these parts differ from "
              f"{display_path(str(path))}: "
              f"{', '.join(differing)}", flush=True)
    else:
        print(f"fom_{probe} receipt: match", flush=True)


def dry_run(output):
    """Run the cheap paths of summarize, draw and the pins into output.

    Steps (no cosmological model):
      1. summary round trip through write_nmodels_fisher_summary;
      2. the N-models draw into output, with output/pins.json;
      3. the pin read back with read_focused_pins against the table;
      4. the state of every committed pin.

    Raises:
      ValueError when a round trip differs or a pin does not read back.
    """
    import json

    import numpy as np
    from shared_test_units.common import focused_table_digest
    from shared_test_units.suites import write_nmodels_fisher_summary

    output.mkdir(parents=True, exist_ok=False)
    for probe, example in NMODELS_EXAMPLES.items():
        # Step 1: a Fisher archive holding the committed summary (the
        # fixed coordinates get a unit diagonal: the summary drops them).
        relative = u.NMODELS_FOCUSED_FISHER[example][0]
        summary = json.loads((TESTS / relative).read_text())
        names = list(summary["names"]) + list(summary["fixed"])
        size = len(names)
        sampled = len(summary["names"])
        matrix = np.eye(size)
        matrix[:sampled, :sampled] = np.asarray(summary["precision"])
        center = list(summary["center"]) + list(summary["fixed"].values())
        lower = []
        upper = []
        for value in summary["lower"]:
            lower.append(-np.inf if value is None else value)
        for value in summary["upper"]:
            upper.append(np.inf if value is None else value)
        for value in summary["fixed"].values():
            lower.append(value)
            upper.append(value)
        archive = output / "roundtrip" / "fisher" / "fisher.npz"
        archive.parent.mkdir(parents=True)
        np.savez(archive, names=np.array(names), center=np.array(center),
                 lower=np.array(lower), upper=np.array(upper), fisher=matrix)
        again = output / "roundtrip" / f"nmodels_summary_{probe}.json"
        write_nmodels_fisher_summary(u=u, example=example, fisher_path=archive,
                                     output=again)
        rewritten = json.loads(again.read_text())
        for key in ("example", "names", "center", "matrix_kind", "precision",
                    "fixed", "lower", "upper"):
            if rewritten[key] != summary[key]:
                raise ValueError(f"Summary round trip differs in {key}")
        print(f"1. summary round trip of {relative}: identical", flush=True)
        # the contours of the committed summary against the committed ones
        contours = output / f"nmodels_contours_{probe}.json"
        table = TESTS / u.NMODELS_FOCUSED_POINT_TABLES[example][0]
        with np.load(table, allow_pickle=False) as saved:
            if "bounded_covariance" not in saved.files:
                table = None
        write_focused_contours(TESTS / relative, contours, table=table)
        committed = TESTS / u.EXAMPLES[example]["nmodels_focused_fisher"]
        new = json.loads(contours.read_text())["panels"]["omegam"]
        old = json.loads(committed.read_text())["panels"]["omegam"]
        largest = float(np.max(np.abs(np.array(new) - np.array(old))))
        if not 1.e-10 > largest:
            raise ValueError(f"The contours of {relative} differ from {committed} "
                             f"by {largest}; rerun summarize --install.")
        print(f"   contours of the summary against {committed.name}: largest "
              f"difference {largest:.3g}", flush=True)

        # Steps 2 and 3: the draw and its pin, read back from the file.
        draw(["nmodels"], output=output)
        table, committed_pin = u.NMODELS_FOCUSED_POINT_TABLES[example]
        pins = u.read_focused_pins(path=str(output / "pins.json"))
        digest = focused_table_digest(output / table)
        if pins.get(table) != digest:
            raise ValueError(f"The pin of {table} does not read back")
        print(f"2-3. drew {table} and read its pin back: {digest}", flush=True)
        if committed_pin != digest:
            print(f"   note: the committed {table} pin ({committed_pin}) differs "
                  "from this draw; the run redraws the table in its first stage.",
                  flush=True)

    # Step 4: the committed pins (the run's first stage rewrites them).
    pins = u.read_focused_pins()
    print(f"4. committed pins in "
          f"{display_path(str(u.FOCUSED_PINS_FILE))}:", flush=True)
    native = []
    for example in LCDM_EXAMPLES.values():
        for relative in u.NATIVE_FOCUSED[example]:
            # the 3x2pt summary is also the N-models one, listed above
            if relative != u.NMODELS_FOCUSED_FISHER["example2"][0]:
                native.append(relative)
        native.append(u.NATIVE_FOCUSED_TATT[example])
    for relative in (u.NMODELS_FOCUSED_FISHER["example2"][0],
                     u.NMODELS_FOCUSED_POINT_TABLES["example2"][0],
                     "fisher_reference/focused_nuisance_25.npz",
                     "fisher_reference/3x2pt/focused_nuisance_25.npz",
                     *native):
        print(f"   {relative}: {pins.get(relative, 'not pinned yet')}", flush=True)

    # Step 5: the native draws (no model), against the committed pins.
    # They need the TATT summaries (compute --kind nmodels --model tatt).
    missing = []
    for example in LCDM_EXAMPLES.values():
        relative = u.NATIVE_FOCUSED_TATT[example]
        if not Path(u.test_input(relative)).is_file():
            missing.append(relative)
    if missing:
        print(f"5. native draws skipped: no TATT summary {missing}; run compute "
              "--kind nmodels --model tatt --install first", flush=True)
        return
    folder = output / "native"
    draw(["native"], output=folder)
    drawn = u.read_focused_pins(path=str(folder / "pins.json"))
    for example in LCDM_EXAMPLES.values():
        table = u.NATIVE_FOCUSED[example][1]
        state = "differs from"
        if pins.get(table) == drawn[table]:
            state = "equals"
        print(f"5. drew {Path(table).name}: {drawn[table]} {state} the committed "
              f"pin ({pins.get(table, 'not pinned yet')})", flush=True)


def main():
    """Parse the mode and run it; see the module docstring."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("mode", choices=("draw", "compute", "install-complete",
                                         "summarize", "dry-run", "publish",
                                         "check-receipt", "matched-benchmark",
                                         "joint-points"))
    parser.add_argument("--mpi", action="store_true",
                        help="draw: distribute CAMB sigma8 checks across MPI ranks")
    parser.add_argument("--tables", default="e5,nmodels",
                        help="draw: comma list of e5, nmodels, native, w0wa")
    parser.add_argument("--kind", choices=("e5", "nmodels", "w0wa", "fom", "run"))
    parser.add_argument("--probe", choices=("shear", "3x2pt"), default="3x2pt")
    parser.add_argument("--model", choices=("nla", "tatt"), default="nla",
                        help="compute --kind nmodels, summarize: the IA model of "
                             "the Fisher (tatt: the TATT summary of the probe)")
    parser.add_argument("--configuration", type=Path,
                        help="compute: benchmark yaml (default: the probe's saved one)")
    parser.add_argument("--output", type=Path,
                        help="compute: new folder below chains/; draw: folder "
                             "for the e5/nmodels/native tables and pins.json; "
                             "dry-run: new folder; joint-points: folder of "
                             "<probe>/joint_points.json; matched-benchmark: the "
                             "yaml (draw, joint-points, matched-benchmark default: "
                             "chains/fisher_region/<mode>)")
    parser.add_argument("--fisher", type=Path,
                        help="summarize: Fisher archive fisher.npz")
    parser.add_argument("--launcher", default=None,
                        help='compute: MPI launcher, e.g. "mpirun -n 2 --bind-to none"')
    parser.add_argument("--install", action="store_true",
                        help="compute, summarize: copy the new summary into "
                             "tests/fisher_reference/; draw, joint-points, "
                             "matched-benchmark: write the committed files")
    parser.add_argument("--run", type=Path,
                        help="publish: the --output folder of a finished E5 or FoM "
                             "run; --kind run: a run folder of run_end_to_end.sh")
    parser.add_argument("--published", type=Path,
                        help="publish: destination folder instead of the "
                             "project's (dry runs)")
    parser.add_argument("--accept-failed", action="append", default=[],
                        metavar="STEP",
                        help="publish --kind run: a step that finished with a "
                             "failure and is published anyway; repeat the flag "
                             "or give a comma list (a,b)")
    args = parser.parse_args()
    # --kind e5 and --kind fom publish one study folder and take no step names
    if args.accept_failed and (args.mode != "publish" or args.kind != "run"):
        parser.error("--accept-failed requires publish --kind run.")
    if args.mpi and "draw" != args.mode:
        parser.error("--mpi belongs to draw; compute uses --launcher.")

    # draw, joint-points and matched-benchmark write the committed files
    # only with --install (output None below); otherwise into --output, by
    # default CHAINS/<mode>
    if "install-complete" == args.mode:
        if not args.install or args.output is None or args.kind not in ("e5", "nmodels"):
            parser.error("install-complete needs --install, --output and --kind e5 or nmodels.")
        output = complete_failed_install_output(
            args.output, "contours" if "e5" == args.kind else "nmodels",
            os.environ.get("COCOA_TEST_RUN"), chains_root(PROJECT), REFERENCE,
        )
        if "e5" == args.kind:
            install_e5(output, args.probe)
        else:
            if args.probe not in LCDM_EXAMPLES:
                parser.error("No N-models example uses this probe's Fisher summary.")
            summarize(output / "fisher" / "fisher.npz", args.probe, True,
                      model=args.model)
        print("FoM verdict failed; complete run-local reference installed.", flush=True)
        return

    output = None
    if args.mode in ("draw", "joint-points", "matched-benchmark"):
        if args.install and args.output is not None:
            parser.error(f"{args.mode}: --install writes the committed files; "
                         "drop --output.")
        if not args.install:
            output = CHAINS / args.mode
            if "matched-benchmark" == args.mode:
                output = output / args.probe / "benchmark.yaml"
            if args.output is not None:
                output = args.output
            output = output.resolve()
    if "matched-benchmark" == args.mode:
        matched_benchmark(args.probe, output=output)
        return
    if "joint-points" == args.mode:
        write_joint_points(output=output)
        return
    if "draw" == args.mode:
        tables = args.tables.split(",")
        for table in tables:
            if table not in ("e5", "nmodels", "native", "w0wa"):
                parser.error(f"Unknown table {table}; use e5, nmodels, native or w0wa.")
        if output is not None and "w0wa" in tables:
            parser.error("The w0wa banks are redrawn in place: --tables w0wa "
                         "needs --install.")
        comm = None
        if args.mpi:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        draw(tables, output=output, mpi_comm=comm)
        return
    if "dry-run" == args.mode:
        if args.output is None:
            parser.error("dry-run needs --output, a new folder.")
        dry_run(args.output.resolve())
        return
    if "publish" == args.mode and "run" == args.kind:
        if args.run is None or args.published is not None:
            parser.error("publish --kind run needs --run RUN_FOLDER and no --published.")
        raise SystemExit(publish_run(args.run, accept_failed=args.accept_failed))
    if "publish" == args.mode:
        if args.kind not in ("e5", "fom") or args.run is None:
            parser.error("publish needs --kind e5 or fom, --probe and --run.")
        publish(args.kind, args.probe, args.run, published=args.published)
        return
    if "check-receipt" == args.mode:
        if "fom" != args.kind:
            parser.error("check-receipt needs --kind fom and --probe.")
        check_fom_receipt(args.probe, published=args.published)
        return
    if "summarize" == args.mode:
        if args.fisher is None or args.probe not in LCDM_EXAMPLES:
            parser.error("summarize needs --fisher and a probe with a frozen LCDM example.")
        summarize(args.fisher.resolve(), args.probe, args.install, model=args.model)
        return

    # compute: the existing route writes everything into --output
    if args.kind is None or args.output is None:
        parser.error("compute needs --kind and --output.")
    if "fom" == args.kind:
        parser.error("--kind fom belongs to publish; compute takes e5, nmodels or w0wa.")
    output = args.output.resolve()
    chains = chains_root(PROJECT)
    if chains not in output.parents:
        parser.error("compute writes below the project chains/ folder only.")
    # Keep the benchmark name relative to the project even on a scratch disk.
    output = PROJECT / "chains" / output.relative_to(chains)
    if output.exists() and any(output.iterdir()):
        parser.error(f"OUTPUT FOLDER EXISTS: "
                     f"{display_path(str(output))} (delete it to rerun)")
    arguments = ["--probe", args.probe, "--output", str(output)]
    if "w0wa" == args.kind:
        if args.configuration is not None:
            parser.error("The w0wa MCMC Fisher route reads the project MCMC yaml "
                         "only; it has no --configuration option.")
        # The matched benchmark both routes read, written from the MCMC
        # example first: with --install into the committed bank folder,
        # else into a folder next to the output (the routes create the
        # output folder themselves)
        matched = output.parent / (output.name + "_matched")
        bank = output / "bank"
        if args.install:
            matched = REFERENCE / "mcmc_w0wa" / args.probe
            bank = matched
        matched_benchmark(args.probe, output=matched / "benchmark.yaml")
        folder = ["--matched-folder", str(matched)]
        run_existing(["--mcmc-w0wa", *arguments, *folder], args.launcher)
        run_existing(["--mcmc-w0wa", "--probe", args.probe, "--bank-reference",
                      str(output), "--output", str(bank), *folder], None)
        return
    if args.configuration is not None:
        arguments += ["--configuration", str(args.configuration)]
    if "e5" == args.kind:
        status = run_existing([*arguments, "--save-fisher-contours"], args.launcher,
                              failed_output=output, failed_kind="contours")
        if args.install:
            install_e5(output, args.probe)
        if status:
            print("FoM verdict failed; complete run-local E5 reference "
                  + ("installed." if args.install else "saved without installation."),
                  flush=True)
            raise SystemExit(status)
        return
    if "tatt" == args.model:
        if "nmodels" != args.kind or args.configuration is not None:
            parser.error("--model tatt: compute --kind nmodels on the standard benchmark.")
        status = run_existing([*arguments, "--tatt"], args.launcher,
                              failed_output=output, failed_kind="nmodels")
        summarize(output / "fisher" / "fisher.npz", args.probe, args.install, model="tatt")
        if status:
            print("FoM verdict failed; complete run-local TATT summary "
                  + ("installed." if args.install else "saved without installation."),
                  flush=True)
            raise SystemExit(status)
        return
    status = run_existing(arguments, args.launcher,
                          failed_output=output, failed_kind="nmodels")
    summarize(output / "fisher" / "fisher.npz", args.probe, args.install)
    if status:
        print("FoM verdict failed; complete run-local N-models summary "
                  + ("installed." if args.install else "saved without installation."),
                  flush=True)
        raise SystemExit(status)


if "__main__" == __name__:
    main()
