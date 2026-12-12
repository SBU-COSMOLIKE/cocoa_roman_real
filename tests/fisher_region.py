"""Draw the focused test samples from the saved Fisher summaries, or recompute them.

A focused sample is the 25 points near the fiducial at which the accuracy
tests compare a calculation with a more accurate one: 13 points inside
the joint 68% region of a Fisher Gaussian and 12 between its 68% and 95%
regions (shared_test_units.common.draw_focused_rows). The region is
defined by a small committed Fisher summary, never by a large Fisher
archive:
  - E5 (EMUL2 versus CAMB): reference.json (names, center, bounds) and
    bounded_covariance.txt in tests/fisher_reference/ (cosmic shear) and
    tests/fisher_reference/3x2pt/;
  - N-models (example2): tests/fisher_reference/lcdm_forecast/3x2pt.json
    (names, center, conditional precision), pinned in cocoa_test_utils;
  - native integration check, focused half (example1, example2): the
    conditional LCDM summaries tests/fisher_reference/lcdm_forecast/
    shear.json and 3x2pt.json (u.NATIVE_FOCUSED);
  - w0wa MCMC banks: the certified folders tests/fisher_reference/mcmc_w0wa/.

Modes (run from the activated Cocoa/ folder):

  draw       redraw the focused tables from the committed summaries:
                 python projects/roman_real/tests/fisher_region.py draw [--install]
             --tables e5,nmodels,native,w0wa selects tables (default
             e5,nmodels; the w0wa banks already hold 13 + 12 rows).
             native writes lcdm_forecast/focused_native_<probe>.npz, the
             focused points of the native integration check, from the
             pinned LCDM summary of each probe (seed 20137,
             shared_test_units.suites.write_native_focused_table). The E5
             draw builds a CAMB model for the sigma8 window (minutes); the
             others run no model. The e5, nmodels and native tables and
             their pin file pins.json go to chains/fisher_region/draw/
             (--output DIR: into DIR); no committed file changes.
             --install writes the committed tables instead and every new
             digest into the pin file tests/fisher_reference/pins.json,
             which the readers read. The w0wa banks are redrawn in place,
             so --tables w0wa needs --install.

  dry-run    check the cheap paths of summarize and draw without a model,
             into a new folder (seconds):
                 python projects/roman_real/tests/fisher_region.py dry-run \\
                     --output /tmp/fisher_region_check
             1. summary round trip: a Fisher archive made from the
                committed N-models summary is summarized again, and the
                result must equal the committed summary;
             2. the N-models draw from the committed summary into the
                folder, with its pin file;
             3. the pin read back from that file must equal the digest
                of the drawn table; the contours written from the
                committed summary must agree with the committed contours;
             4. the state of every committed pin is printed (the E5 draw
                needs CAMB, so it is not run here);
             5. the native draws into DIR/native, each digest compared
                with its committed pin.

  compute    recompute a Fisher summary with the existing Fisher routes
             (check_fom_convergence.py), for example for a new w(z) model:
                 python projects/roman_real/tests/fisher_region.py compute \\
                     --kind e5 --probe 3x2pt --configuration MY.yaml \\
                     --output projects/roman_real/chains/my_fisher \\
                     --launcher "mpirun -n 2 --bind-to none"
             --kind e5      Fisher plus bounded contours (hours);
             --kind nmodels the forecast Fisher at the example's fiducial,
                            then its summary (hours);
                            --model tatt: the same forecast with TATT
                            and the TATT coefficients free
                            (u.TATT_PRIORS, centered at u.TATT_POINT),
                            for shear or 3x2pt; its summary
                            (u.NATIVE_FOCUSED_TATT) defines the focused
                            points of the TATT variants;
             --kind w0wa    the matched w0wa MCMC Fisher (hours; the
                            project MCMC yaml only, no --configuration);
                            it writes the matched benchmark first
                            (matched-benchmark).
             Results stay in --output. --install copies the summary into
             tests/fisher_reference/ and writes its pin (then run draw);
             without it no committed file changes.

  summarize  write the conditional LCDM summary of an existing Fisher
             archive of a probe (w and w0pwa fixed at the Fisher center),
             and for the N-models probe (3x2pt) its Omega_m-10^9 A_s
             contours (write_focused_contours):
                 python projects/roman_real/tests/fisher_region.py summarize \\
                     --probe shear \\
                     --fisher projects/roman_real/chains/<run>/fisher/fisher.npz [--install]
             --install writes the committed summary (u.NATIVE_FOCUSED), its
             pin and, for 3x2pt, the committed contours (EXAMPLES
             nmodels_focused_fisher). --model tatt summarizes a TATT
             Fisher into u.NATIVE_FOCUSED_TATT (no contours).

  matched-benchmark
             write the matched w0wa benchmark the w0wa Fisher and its bank
             read, from the w0wa MCMC example (seconds, no model):
                 python projects/<project>/tests/fisher_region.py \
                     matched-benchmark --probe 3x2pt [--install]
             It goes to chains/fisher_region/matched-benchmark/<probe>/
             benchmark.yaml (--output PATH: to PATH); --install writes
             tests/fisher_reference/mcmc_w0wa/<probe>/benchmark.yaml.
             compute --kind w0wa --install writes it first (matched_benchmark).

  joint-points
             write joint_points.json, the provenance file of the two point
             tables of an E5 folder, for each E5 folder that has none
             (seconds, no model):
                 python projects/roman_real/tests/fisher_region.py joint-points \\
                     [--install]
             It records the columns and the digest of the committed broad
             table prior_25_joint.txt (whose header must name the sampled
             parameters of the folder's benchmark.yaml) and the digest of
             benchmark.yaml; draw then adds the focused table. The files
             go to chains/fisher_region/joint-points/<probe>/
             joint_points.json (--output DIR: DIR/<probe>/); --install
             writes them into the E5 folders. An existing file is never
             replaced.

  publish    copy the small text records of a finished E5 comparison or
             FoM screen (compare_emulator_camb.py / check_fom_convergence.py
             --output RUN) into the project, where the README links them:
                 python projects/roman_real/tests/fisher_region.py publish \\
                     --kind e5 --probe shear --run RUN
             --kind e5   -> tests/data_vector/figures/e5_<probe>/
             --kind fom  -> tests/fisher_reference/forecast_<probe>/
             (in a run of run_end_to_end.sh: the run's copy, RUN/tests/...)
             --kind run --run RUN  (the developer's step, never run by a
             test run) copies the run's reference-store entries into the
             committed store and every new or changed file of RUN/tests/
             into tests/, printing each file. It refuses the files of
             RUN/tests/ while the run's baseline or benchmark yamls differ
             from the committed ones (records at other settings); those
             yamls change only by reviewed edits.
             Text records only (.txt, .tsv, .yaml, .json), in the folder
             layout of the run; arrays (.npy, .npz) and figures stay in the
             run folder. The published folder is replaced as a whole, so
             no file of an older run remains; it holds published_from.txt
             (the run folder relative to Cocoa/ and the digest of every
             file). --published DIR writes elsewhere (dry runs). The
             contour calibrations (--save-fisher-contours) are not
             published here: they define the E5 Fisher region, which
             compute --kind e5 --install replaces before any draw.
             A FoM publish also writes receipt.json (fom_receipt_parts).

  check-receipt
             no model: print "fom_<probe> receipt: match" when every part
             of the receipt of the published FoM screen equals today's,
             else "fom_<probe> receipt: repeat" with the parts that differ:
                 python projects/roman_real/tests/fisher_region.py \
                     check-receipt --kind fom --probe shear
             run_end_to_end.sh reruns a screen only after "repeat".

Pins: tests/fisher_reference/pins.json maps each pinned file (path
relative to tests/) to its digest: the N-models summary (file SHA-256),
the N-models table and the two E5 focused_nuisance_25.npz (payload
digests: names, values and seed, shared_test_units.common.
focused_table_digest; the receipts inside a table may change while its
points stay the same). cocoa_test_utils.read_focused_pins reads it.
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
import subprocess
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


def run_existing(arguments, launcher):
    """Run check_fom_convergence.py, the existing Fisher route, with arguments.

    Arguments:
      arguments = list of command-line arguments of check_fom_convergence.py.
      launcher = MPI launcher text (for example "mpirun -n 2 --bind-to
                 none"), or None for one process.

    Raises:
      SystemExit with the route's exit status when it fails.
    """
    script = str(TESTS / "check_fom_convergence.py")
    command = [sys.executable, script, *arguments]
    if launcher:
        # the launcher runs the script under mpi4py; the route splits
        # its work across the ranks with --mpi
        command = [*shlex.split(launcher), sys.executable, "-m", "mpi4py",
                   script, *arguments, "--mpi"]
    print("Running: " + " ".join(command), flush=True)
    status = subprocess.run(command, cwd=ROOT, check=False).returncode
    if 0 != status:
        raise SystemExit(status)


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
            print("Next: fisher_region.py draw --tables native.", flush=True)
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
        print("Next: fisher_region.py draw --tables nmodels,native.", flush=True)


# The contour levels of the N-models figure and the number of points of
# each closed contour (the first point repeats as the last).
CONTOUR_LEVELS = (0.95, 0.68)
CONTOUR_POINTS = 257


def write_focused_contours(summary_path, output):
    """Write the Omega_m-10^9 A_s contours of an N-models Fisher summary.

    The contours are the two-dimensional marginal Gaussian levels of the
    summary: C = P^-1 with P the conditional precision of the sampled
    coordinates, its (omegam, As_1e9) block M = L L^T (Cholesky), and the
    level p drawn as center + r L (cos t, sin t), r^2 = the chi2 quantile
    of p with two degrees of freedom, t uniform in [0, 2 pi]. The
    N-models figure draws them (EXAMPLES nmodels_focused_fisher).

    Arguments:
      summary_path = the summary json (write_nmodels_fisher_summary).
      output = the contour json to write.

    Returns:
      nothing; output is written as compact json with a final newline.
    """
    import json

    import numpy as np
    from scipy.stats import chi2

    summary = json.loads(Path(summary_path).read_text())
    names = summary["names"]
    covariance = np.linalg.inv(np.array(summary["precision"]))
    pair = [names.index("omegam"), names.index("As_1e9")]
    cholesky = np.linalg.cholesky(covariance[np.ix_(pair, pair)])
    center = np.array(summary["center"])[pair]
    angle = np.linspace(0.0, 2.0*np.pi, CONTOUR_POINTS)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    levels = []
    for probability in CONTOUR_LEVELS:
        radius = np.sqrt(chi2.ppf(probability, 2))
        points = center + radius*(cholesky @ circle).T
        levels.append([points.tolist()])
    count = len(names)
    record = {
        "names": names,
        "panels": {"omegam": levels},
        "conditional_fisher_sha256": summary["provenance"]["source_sha256"],
        "definition": (
            "Two-dimensional marginal Gaussian levels of the fixed-LCDM "
            f"{count}-parameter Fisher approximation. Joint draws are limited by "
            f"the {count}-dimensional Gaussian 95% ellipsoid and the current prior."
        ),
    }
    Path(output).write_text(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"Wrote {output}", flush=True)


def draw(tables, output=None):
    """Redraw the selected focused tables from the committed summaries.

    Arguments:
      tables = list of "e5", "nmodels", "native", "w0wa".
      output = None writes the committed tables and pins; a folder
               receives the e5 tables (one subfolder per probe), the
               nmodels and native tables and their pin file pins.json
               instead.

    Raises:
      ValueError when a native draw's summary differs from its pin.
    """
    os.chdir(ROOT)
    pins_file = u.FOCUSED_PINS_FILE
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        pins_file = str(output / "pins.json")
    if "e5" in tables:
        from shared_test_units.focused_tables import redraw_e5_focused_tables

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
            )
            # the pin key is the committed path, relative to tests/
            # (fisher_reference/... whether folder is the committed one or
            # the run's copy)
            relative = str(Path("fisher_reference")
                           / (folder / "focused_nuisance_25.npz").relative_to(REFERENCE))
            u.write_focused_pin(relative, digests["focused_nuisance_25.npz"],
                                path=pins_file)
    if "nmodels" in tables:
        from shared_test_units.suites import write_nmodels_focused_table

        for example in NMODELS_EXAMPLES.values():
            write_nmodels_focused_table(u=u, example=example, output_dir=output)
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

    joint_points.json is the provenance file of the point tables of an E5
    folder: their columns, row count and SHA-256 digests. draw
    (shared_test_units.focused_tables.redraw_e5_focused_tables) reads it,
    checks its columns against the new focused table and adds the focused
    part, so a project needs one before its first draw. This function
    writes that first file from the committed broad table and benchmark,
    without a model:
      1. the columns are the header of prior_25_joint.txt, which must be
         the sorted names of the sampled parameters (those with a prior)
         of the folder's benchmark.yaml, the columns draw writes;
      2. the digests of the tables present (prior_25_joint.txt always,
         focused_25_joint.txt when the folder has one) and of
         benchmark.yaml are recorded.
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
            print(f"Kept {path}", flush=True)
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
        print(f"Wrote {path}", flush=True)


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

    The benchmark is the w0wa MCMC example (MATCHED_EXAMPLES) written out
    for the Fisher route (mcmc_w0wa_fisher.configuration):
      1. the top-level options, the theory block and the order of the
         example are kept;
      2. the likelihood block is the class yaml (every option written
         out, in its order, its params block included) updated with the
         example's options;
      3. params are the class yaml's parameter defaults updated with the
         example's params (an example entry replaces its default whole);
      4. the max-over-bins amplitude cut is split per bin
         (split_amplitude_cut);
      5. sampler.evaluate.override is the Evaluate example's override
         with w0pwa and w after omegam, at the values the Evaluate
         example fixes; output names a folder below chains/.

    Arguments:
      probe = "shear" or "3x2pt".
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
    print(f"Wrote {output}", flush=True)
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

    Steps:
      1. check the run folder: it must hold summary.txt (E5) or
         fisher/fom_accuracy.tsv (FoM), the files that exist only after
         the run finished;
      2. list the files with a suffix of PUBLISH_SUFFIXES below run, in
         sorted order, and refuse one above PUBLISH_LARGEST_FILE;
      3. replace the published folder: an existing folder is removed only
         when it holds PUBLISH_RECORD (it was written by publish);
      4. copy the files with their layout and write PUBLISH_RECORD;
         for kind e5, also copy the run's fisher/emulator_fisher.png to
         E5_FIGURES[probe] beside the published folder (a note when the
         run has no figure).

    Arguments:
      kind = "e5" or "fom".
      probe = "shear" or "3x2pt".
      run = the --output folder of the run (Path).
      published = destination folder, or None for the folder of
                  PUBLISH_FOLDERS below tests/.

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
    # Step 2: the files, sorted so the record lists them in a fixed order
    files = []
    for path in sorted(run.rglob("*")):
        if not path.is_file() or path.suffix not in PUBLISH_SUFFIXES:
            continue
        if path.stat().st_size > PUBLISH_LARGEST_FILE:
            raise ValueError(
                f"{path} has {path.stat().st_size} bytes, above "
                f"{PUBLISH_LARGEST_FILE}; publish copies small text records only.")
        files.append(path)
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
    lines = [
        f"kind {kind}",
        f"probe {probe}",
        f"run {cocoa_relative_path(path=run, tests_dir=TESTS)}",
    ]
    new = {}
    for path in files:
        relative = path.relative_to(run)
        target = published / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        new[str(relative)] = path.read_bytes()
        lines.append(f"{u.sha256_of(target)}  {relative}")
    if "e5" == kind:
        # the README figure: compare_emulator_camb.py drew it from the
        # records copied above (points.txt, distances.txt, local/ and
        # fisher/contours.json)
        figure = run / "fisher" / "emulator_fisher.png"
        name = E5_FIGURES[probe]
        if figure.is_file():
            target = published.parent / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(figure, target)
            lines.append(f"{u.sha256_of(target)}  ../{name}")
            print(f"Installed {target}", flush=True)
        else:
            print(f"{figure} does not exist; {name} is not written", flush=True)
    published.mkdir(parents=True, exist_ok=True)
    (published / PUBLISH_RECORD).write_text("\n".join(lines) + "\n")
    if "fom" == kind:
        # the receipt of the screen: run_end_to_end.sh reruns the screen
        # only when a part differs from today's (check-receipt)
        import json

        parts = fom_receipt_parts(probe=probe)
        (published / FOM_RECEIPT).write_text(
            json.dumps({"parts": parts}, indent=2, sort_keys=True) + "\n")
    state = "unchanged"
    if old != new:
        state = "CHANGED"
    print(f"Published {len(files)} records of {run.name} into {published} ({state})",
          flush=True)


# The receipt of a published FoM screen, next to its records.
FOM_RECEIPT = "receipt.json"


# The settings files a run may change in its copy (the selections write
# them); publish --kind run compares them with tests/ and refuses the
# run's records while one differs, and never copies them.
RUN_SETTINGS_FILES = (
    "fisher_reference/benchmark.yaml",
    "fisher_reference/3x2pt/benchmark.yaml",
)


def publish_run(run):
    """Copy the published files of a finished test run into tests/ (developer step).

    A run of run_end_to_end.sh writes only into its folder: RUN/tests/
    holds its copies of the published files (the tests/ layout),
    RUN/tests/data_vector/references/ its own reference store, and
    RUN/yamls/ the working copies of the baseline yamls. This command,
    never run by a test run:
      1. compares the run's settings with the committed ones: every
         working copy in RUN/yamls/ with tests/baseline_yamls/ and the
         run's RUN_SETTINGS_FILES with tests/. When one differs, the
         run's records (the frozen N-models vectors, the scores, the
         receipts and figures) were computed at settings the tests do
         not start from, so no file of RUN/tests/ is copied; the command
         lists the differing yamls and stops. Edit the baseline and
         benchmark yamls to the run's values first (a reviewed edit),
         then publish;
      2. copies the run store's entries into the committed store
         (reference_store.publish_store), in both cases: an entry is
         keyed by its full setting, so it is valid whatever the
         baseline;
      3. when the settings agree, copies every new or changed file below
         RUN/tests/ (the store folder left out) into tests/, printing
         one line per file.
    Review the result with git diff before committing.

    Arguments:
      run = the run folder (chains/mpi_accuracy/<run>).

    Returns:
      0 when the records were published, 1 when they were refused.

    Raises:
      ValueError when run has no tests/ folder.
    """
    import filecmp
    import shutil

    from shared_test_units import reference_store

    run = Path(run).resolve()
    source = run / "tests"
    if not source.is_dir():
        raise ValueError(f"{run} has no tests/ folder; it is not a run folder of "
                         "run_end_to_end.sh")
    # Step 1: the run's settings against the committed ones
    differing = []
    yamls = run / "yamls"
    baseline = TESTS / "baseline_yamls"
    if yamls.is_dir():
        for path in sorted(yamls.rglob("*.yaml")):
            relative = path.relative_to(yamls)
            target = baseline / relative
            if not target.is_file() or not filecmp.cmp(path, target, shallow=False):
                differing.append("baseline_yamls/" + str(relative))
    for relative in RUN_SETTINGS_FILES:
        path = source / relative
        target = TESTS / relative
        if path.is_file() and (not target.is_file()
                               or not filecmp.cmp(path, target, shallow=False)):
            differing.append(relative)
    # Step 2: the reference store
    store = Path(reference_store.STORE_SUBFOLDER)
    copied = 0
    written = reference_store.publish_store(
        run_store=source / store,
        committed=TESTS / store,
    )
    for name in written:
        print(f"published {Path(name).relative_to(ROOT)}", flush=True)
        copied += 1
    if differing:
        for relative in differing:
            print(f"REFUSED: tests/{relative} differs from the run's copy in "
                  f"{run.relative_to(ROOT)}", flush=True)
        print("REFUSED: the run computed its records at settings that differ from "
              "the baseline and benchmark yamls above, so none of RUN/tests/ is "
              "published (the reference-store entries are keyed by their "
              "settings and were published). Edit those yamls to the run's "
              "values in a reviewed commit, then publish again.", flush=True)
        return 1
    # Step 3: the records
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if store in relative.parents:
            continue
        # caches and file-manager metadata are never published
        if ("__pycache__" in relative.parts or ".pyc" == path.suffix
                or ".DS_Store" == path.name):
            continue
        target = TESTS / relative
        if target.is_file() and filecmp.cmp(path, target, shallow=False):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        print(f"published {target.relative_to(ROOT)}", flush=True)
        copied += 1
    print(f"{copied} file(s) published from {run.relative_to(ROOT)}; review with "
          "git diff", flush=True)
    return 0


def fom_receipt_parts(probe):
    """Return the digest of every part the standard FoM screen is computed from.

    No model is built. The parts:
      store_identity     = the source files of the computation (CosmoLike,
                           Cobaya, CAMB, the likelihood, the interface and
                           the survey data: covariance, mask and scale
                           cuts) and the model physics of the resolved
                           benchmark (params with the priors, prior block,
                           theory options);
      numerical_settings = the resolved likelihood block and CAMB
                           extra_args of the benchmark (the ordinary MCMC
                           settings the screen starts from);
      fisher             = the accuracy ladder, the finite-difference
                           steps, the FoM pairs, the center and the
                           amplitude-bias cuts (compare_emulator_camb.
                           standard_fom_inputs).
    Thread counts and timings are not parts: they change no Fisher number
    beyond the run-to-run noise the screen itself measures.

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
      probe = "shear" or "3x2pt".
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
        print(f"fom_{probe} receipt: repeat: {path} does not exist", flush=True)
        return
    saved = json.loads(path.read_text())["parts"]
    today = fom_receipt_parts(probe=probe)
    differing = []
    for name in sorted(set(saved) | set(today)):
        if saved.get(name) != today.get(name):
            differing.append(name)
    if differing:
        print(f"fom_{probe} receipt: repeat: these parts differ from {path}: "
              f"{', '.join(differing)}", flush=True)
    else:
        print(f"fom_{probe} receipt: match", flush=True)


def dry_run(output):
    """Run the cheap paths of summarize, draw and the pins into output.

    Steps (no cosmological model; see the module docstring):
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
        write_focused_contours(TESTS / relative, contours)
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
    print(f"4. committed pins in {u.FOCUSED_PINS_FILE}:", flush=True)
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
    parser.add_argument("mode", choices=("draw", "compute", "summarize", "dry-run",
                                         "publish", "check-receipt", "matched-benchmark",
                                         "joint-points"))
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
    args = parser.parse_args()

    # draw, joint-points and matched-benchmark write the committed files
    # only with --install (output None below); otherwise into --output, by
    # default CHAINS/<mode>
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
        draw(tables, output=output)
        return
    if "dry-run" == args.mode:
        if args.output is None:
            parser.error("dry-run needs --output, a new folder.")
        dry_run(args.output.resolve())
        return
    if "publish" == args.mode and "run" == args.kind:
        if args.run is None or args.published is not None:
            parser.error("publish --kind run needs --run RUN_FOLDER and no --published.")
        raise SystemExit(publish_run(args.run))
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
    if not output.is_relative_to(PROJECT / "chains"):
        parser.error("compute writes below the project chains/ folder only.")
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} is not empty; choose a new output folder.")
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
        run_existing([*arguments, "--save-fisher-contours"], args.launcher)
        if args.install:
            install_e5(output, args.probe)
        return
    if "tatt" == args.model:
        if "nmodels" != args.kind or args.configuration is not None:
            parser.error("--model tatt: compute --kind nmodels on the standard benchmark.")
        run_existing([*arguments, "--tatt"], args.launcher)
        summarize(output / "fisher" / "fisher.npz", args.probe, args.install, model="tatt")
        return
    if args.probe not in NMODELS_EXAMPLES:
        parser.error("No N-models example uses this probe's Fisher summary.")
    run_existing(arguments, args.launcher)
    summarize(output / "fisher" / "fisher.npz", args.probe, args.install)


if "__main__" == __name__:
    main()
