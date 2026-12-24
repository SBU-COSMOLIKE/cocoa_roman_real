"""Shared harness for the roman_real unit tests: the project's data
bound to the shared Cocoa test machinery.

The machinery lives in cosmolike_core/shared_test_units/. This file holds
the project's part: the examples table, the TATT point, the accuracy knobs,
the dataset names, the scale-cut masks and the CFASTPT-vs-FASTPT contract.
It binds them to one shared_test_units.CocoaTestHarness and re-exports its
methods, so the test modules import everything from here.

Everything a test evaluates lives under tests/frozen/, pinned by
tests/manifest_sha256.json (refresh: generate_frozen_reference.py --overwrite).
"""

import os
import sys

# ---- tests/ paths -----------------------------------------------------------

# Everything the tests read or write lives relative to this folder, so
# the suite works no matter which directory pytest is launched from
# (__file__ is this module's own path; dirname strips the file name).
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- the shared machinery ---------------------------------------------------

# The import is path-based (tests/ is three levels below Cocoa/, which
# holds external_modules/code/cosmolike_core) so it works before
# start_cocoa.sh's python-path setup runs.
_CORE_DIR = os.path.abspath(
    os.path.join(
        TESTS_DIR,
        "..",
        "..",
        "..",
        "external_modules",
        "code",
        "cosmolike_core",
    ),
)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
import shared_test_units as _cct
# shared_test_units.suites holds the factories that build whole shared
# test classes bound to this module; the project's test files assign
# their return values to the module-level names pytest collects
from shared_test_units import suites as _cct_suites
# shared_test_units.freeze is the shared machinery behind the
# maintainer tool generate_frozen_reference.py
from shared_test_units import freeze as _cct_freeze
# shared_test_units.baseline_yamls checks the baseline yamls of the
# tests (tests/baseline_yamls/) and compares them with the examples
from shared_test_units import baseline_yamls as _cct_baseline


def test_input(
    relative,  # a path relative to tests/
):
    """Return the run's copy of a published file, else the committed one.

    In a run of run_end_to_end.sh (COCOA_TEST_RUN names its folder) a
    published file the run copied or wrote lives in RUN/tests/<relative>;
    everywhere else the committed tests/<relative> is read
    (shared_test_units.baseline_yamls.test_input).

    Arguments:
      relative = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    return _cct_baseline.test_input(
        tests_dir=TESTS_DIR,
        relative=relative,
    )


def test_output(
    relative,  # a path relative to tests/
):
    """Return where a writer puts a published file: RUN/tests/ in a test run.

    In a run of run_end_to_end.sh (COCOA_TEST_RUN) always
    RUN/tests/<relative>, existing or not, so a run never writes into
    tests/; tests/<relative> otherwise
    (shared_test_units.baseline_yamls.test_output).

    Arguments:
      relative = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    return _cct_baseline.test_output(
        tests_dir=TESTS_DIR,
        relative=relative,
    )


# The frozen state (tests/frozen/, pinned by manifest_sha256.json): in a
# test run its copy in RUN/tests/, where the N-models vectors are written.
# Resolve the run's copy without creating folders when a check only
# reads inputs. The writers create directories when they save files.
_RUN_TESTS = _cct_baseline.run_tests_dir() or TESTS_DIR
FROZEN_DIR = os.path.join(_RUN_TESTS, "frozen")
MANIFEST_FILE = os.path.join(_RUN_TESTS, "manifest_sha256.json")
REFERENCE_FILE = os.path.join(FROZEN_DIR, "reference_chi2.json")

# ---- the project data ------------------------------------------------------

# ---- TATT -------------------------------------------------------------------

# TATT (Tidal Alignment and Tidal Torquing) is an intrinsic-alignment
# model with tidal second-order terms. The frozen configurations use the
# power-law redshift evolution (IA_redshift_evolution 3) with CosmoLike's
# pivot redshift z_piv = 0.62:
#   - A1(z) = A1_1 ((1+z)/1.62)^A1_2, the tidal-alignment amplitude, the
#     only term of NLA;
#   - A2(z) = A2_1 ((1+z)/1.62)^A2_2, the tidal-torquing amplitude;
#   - b_TA = BTA_1, the density weighting of the alignment term, the same
#     at every redshift.
# Under NLA the A2 and b_TA terms are zero, whatever values the point holds.
#
# TATT_POINT is the weak TATT point. The TATT tests write these values
# over the frozen point, where A2_1, A2_2 and BTA_1 are zero; A1 keeps its
# frozen value. A2_1 and BTA_1 are small (0.05), so the tidal second-order
# terms change the prediction only a little: an error in them can stay
# inside the 0.2 chi2 band of the TATT tests.
#
# TATT_POINT is also the anchor of the TATT Fisher work. The TATT chi2
# references, the TATT data vector (TATT_DATASET below) and the TATT
# accuracy checks, whose Fisher summaries are centered on it
# (NATIVE_FOCUSED_TATT below), all start from it. It therefore stays as
# it is, and the strong TATT point below checks the second-order terms.
TATT_POINT = {
    "roman_A2_1": 0.05,
    "roman_BTA_1": 0.05,
    "roman_A2_2": -1.51541,
}

# The strong TATT point is a separate record,
# tests/frozen/strong_tatt_example2.json, with its saved vector in
# frozen/data/strong_tatt_example2.modelvector; the test
# test_strong_tatt_frozen_point of data_vector/test_examples.py reads it.
# Its values are the maximum a posteriori (MAP) point, the sample with the
# largest posterior, of a DES Y6 LCDM cosmic-shear chain of the TATT-4
# model, in which bias_ta = 1 is fixed:
# 12pt_wolensbin2_lin_lcdm_DV0723_R0723.txt, row 18771.
#
# DES writes each amplitude as A_DES ((1+z)/1.3)^alpha, with the pivot
# z = 0.3. The same A(z) at every redshift z needs the same exponent alpha
# and the amplitude A_CL = A_DES (1.62/1.3)^alpha at the CosmoLike pivot.
# The five values, with the DES values they come from:
#   - roman_A1_1  = +0.600526  (a1 = +0.565909)
#   - roman_A1_2  = +0.269801  (alpha1)
#   - roman_A2_1  = -0.937845  (a2 = -0.856641)
#   - roman_A2_2  = +0.411545  (alpha2)
#   - roman_BTA_1 = 1.0        (bias_ta, which has no redshift dependence)
# The test writes all five over the TATT variant of the frozen example2
# point, so A1 changes as well. Here |A2| and b_TA are about 20 times their
# values at TATT_POINT, so the tidal terms weigh far more in the data vector.

# The TATT variants of the point-set tests (native integration, grid
# checks, cost search) evaluate TATT at TATT points: the trials sample
# these coefficients with these priors, the priors the examples write
# (commented) and the E5 benchmarks sample, instead of fixing them at
# TATT_POINT. The focused TATT points come from a TATT Fisher
# (NATIVE_FOCUSED_TATT); the broad points already draw them.
TATT_PRIORS = {
    "roman_A2_1": {"min": -5, "max": 5},
    "roman_A2_2": {"min": -5, "max": 5},
    "roman_BTA_1": {"min": 0, "max": 2},
}

# The TATT variants evaluate against a data vector generated with TATT
# itself at the fiducial point (written by the generator into
# frozen/data/tatt_roman_real.modelvector and named on the data_file line
# of this ".dataset" file). Reason: against the shipped NLA-based
# vector the TATT chi2 sits away from its minimum, where it responds
# linearly (not quadratically) to tiny numerical changes: harmless
# rounding-level shifts would eat much of the 0.2 chi2 band the
# reference tests allow. Both combinations share one data set, so a
# single full-length vector generated from the example2 TATT model
# serves every configuration (the other probes' masks select their
# sections).
TATT_DATASET = "tatt_roman_real.dataset"

# The comparison sweeps can rerun under a different scale-cut mask
# (the --mask option): each entry names a frozen TATT ".dataset" file
# identical to TATT_DATASET except for its mask_file line, following
# the harness naming rule "<tatt_dataset stem>_<name>.dataset".
# "frozen" keeps the example1.mask scale cuts of the frozen contract,
# and "ones" keeps every point (no scale cuts), the strictest
# comparison: the small angular scales the shipped mask removes are
# exactly where the perturbation-theory tables matter most. This
# project ships no other scale-cut masks.
FASTPT_MASK_DATASETS = {
    "frozen": TATT_DATASET,
    "ones": "tatt_roman_real_ones.dataset",
}

# ---- the higher-order point -------------------------------------------------

# The higher-order point is a second separate record,
# tests/frozen/higher_order_example2.json, with its saved vector in
# frozen/data/higher_order_example2.modelvector; the test
# test_higher_order_frozen_point of data_vector/test_examples.py reads it.
# It evaluates the frozen 3x2pt example2 with NLA and sets three terms that
# are zero at every other frozen point, each to one value for all lens bins:
#   - roman_B2_1 to roman_B2_8, the quadratic galaxy bias b2;
#   - roman_BMAG_1 to roman_BMAG_8, the magnification bias b_mag, here in
#     galaxy-shear (gs, galaxy-galaxy lensing) computed without the Limber
#     approximation: the record sets adopt_limber_gs: 0, as the frozen
#     example2 does;
#   - roman_PM1 to roman_PM8, the point masses: amplitudes, in 10^13 Msun/h,
#     of a 1/theta^2 term that only the real-space gamma_t(theta) carries.
# The values differ from survey to survey.

# ---- configurations ---------------------------------------------------------

# The frozen configurations. Fields:
#   "likelihood"        = the Cobaya component name of the likelihood block;
#   "provenance"        = the baseline copy of the evaluate yaml
#                         (tests/baseline_yamls/ or a run's working copies);
#   "nmodels_fisher"    = contours.json drawn on the N-random-models figure;
#   "frozen_module"     = the file under frozen/ with configuration and point;
#   "source_likelihood" = the block the generator renames (2x2pt reuses example2);
#   "fastpt_reference"  = also freeze a TATT reference with Python FAST-PT;
#   "emulator"          = an EMUL2 configuration (advisory, see test_emul2.py);
#                         "exact_example" and "exact_reference" name its
#                         non-emulated counterpart.
# The N-random-models check compares the default settings with the pushed
# settings at 50 prior points (seed 137 + m); generate_frozen_reference.py
# --nmodels stores the pushed vectors in frozen/nmodels_<example>.npz.
NMODELS_EXAMPLES = (("example2", "Roman real space - 3x2pt"),)
# None keeps the check advisory: it reports every delta and draws the
# figure, and fails only on a non-finite delta
NMODELS_LIMIT = None
# The 75-point N-models figure (broad and focused draws) contains the
# broad-only one, so the broad check writes only its score record.
NMODELS_BROAD_FIGURE = False
# The live examples impose Omega_m < 0.475. Above 0.5 the pushed
# settings move the 3x2pt chi2 by up to 10^3 against the fiducial
# covariance (tests/data_vector/README.md, the N-random-models check).
# They also keep w0 + wa >= -3, below which the early phantom regime
# needs a costlier CAMB. The frozen configurations carry these boxes
# as their priors, so the draw needs no box override.
NMODELS_BOX = None
# every odd model holds Omega_m, A_s (the primordial amplitude) and the
# lens biases at the fiducial (the clustering amplitude A_s b_i^2 with
# them), so its delta chi2 shows what the other parameters do to the
# accuracy
NMODELS_HOLD = (
    "omegam",
    "As_1e9",
    "roman_B1_",
)
# every drawn lens bin keeps (A_s/A_s,fid)(b_i/b_i,fid)^2 <= 8, the
# amplitude cut of the examples' prior and of every project
NMODELS_AMPLITUDE_CUT = 8.0
# the intrinsic-alignment plane of the N-models figure: the NLA amplitude
# and redshift slope of the source bins
NMODELS_IA_PAIR = ("roman_A1_1", "roman_A1_2")

# AX99 and its reference generator read the same 50 cosmologies. The input
# table records which prior-compatible rows were retained and both seeds
# for each replacement. The three separate boundary probes are excluded.
# Resolve ordinary and pushed physics from the active Evaluate configuration.
NMODELS_CURRENT_PRIOR = True
# ---- focused-sample pins ----------------------------------------------------

# The focused samples and the Fisher summary that defines them are pinned
# by digests kept in one small committed file, tests/fisher_reference/
# pins.json: {path relative to tests/: SHA-256 digest}. The generators
# write it (tests/fisher_region.py summarize --install and draw,
# generate_frozen_reference.py --write-focused-draws and
# --draw-nmodels-points); the readers below take their pins from it and
# refuse a table whose digest differs. A summary and the broad N-models
# table are pinned by their file bytes; a focused table (.npz) by the
# digest of its payload (names, values, seed;
# shared_test_units.common.focused_table_digest), because its receipts
# may change while the points stay the same.
# In a test run the run's copy of the pin file (test_input): the focused
# redraw of the run writes its pins there.
FOCUSED_PINS_FILE = os.path.join(_RUN_TESTS, "fisher_reference", "pins.json")


def read_focused_pins(
    path=FOCUSED_PINS_FILE,  # pin file; another path in dry runs
):
    """Return the pins of a pin file as {relative path: digest}.

    Arguments:
      path = the pin file (JSON object of strings); a missing file means that
             no table is pinned yet.

    Returns:
      a dict; empty when the file does not exist.

    Raises:
      ValueError when the file is not an object of strings.
    """
    import json

    if not os.path.isfile(path):
        return {}
    with open(path) as handle:
        pins = json.load(handle)
    if not isinstance(pins, dict):
        raise ValueError(f"{path} must hold one JSON object")
    for key, value in pins.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{path}: every pin is a string path and digest")
    return pins


def focused_pin(
    relative,  # table path relative to tests/
    path=FOCUSED_PINS_FILE,  # pin file
):
    """Return the pinned digest of one table, or a text that never matches.

    A table without a pin gets "unpinned:<relative>", which no SHA-256
    digest equals, so every reader refuses it and names the table.
    """
    return read_focused_pins(path=path).get(relative, "unpinned:" + relative)


def write_focused_pin(
    relative,  # table path relative to tests/
    digest,  # its new digest
    path=FOCUSED_PINS_FILE,  # pin file; another path in dry runs
):
    """Set one pin and rewrite the pin file (sorted keys, one per line).

    Side effects:
      Writes the pin file through a temporary file and a rename, so an
      interrupted write never leaves half a file; prints the old and
      new pin.
    """
    import json

    pins = read_focused_pins(path=path)
    old = pins.get(relative, "none")
    pins[relative] = digest
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        handle.write(json.dumps(pins, indent=1, sort_keys=True) + "\n")
    os.replace(temporary, path)
    print(f"Pinned {relative} in {path}: {old} -> {digest}", flush=True)


# The focused table (13 rows inside the joint 68% Fisher region, 12
# between 68% and 95%) is pinned by the digest of its payload (names,
# values, seed; shared_test_units.common.focused_table_digest), not of the
# .npz bytes.
NMODELS_FOCUSED_POINT_TABLES = {
    "example2": (
        "nmodels_focused_example2.npz",
        focused_pin("nmodels_focused_example2.npz"),
    ),
}
# The Fisher summary (names, center, conditional precision) that defines
# the focused region of each N-models example, pinned by its file digest.
# tests/fisher_region.py summarize writes it from a Fisher calculation.
NMODELS_FOCUSED_FISHER = {
    "example2": (
        "fisher_reference/lcdm_forecast/3x2pt.json",
        focused_pin("fisher_reference/lcdm_forecast/3x2pt.json"),
    ),
}
# The 50 broad points, pinned by the SHA-256 of the file bytes in the pin
# file; generate_frozen_reference.py --draw-nmodels-points writes both.
NMODELS_POINT_TABLES = {
    "example2": (
        "nmodels_points_example2.npz",
        focused_pin("nmodels_points_example2.npz"),
    ),
}

# The replacement draws of that table (generate_frozen_reference.py
# --replace-nmodels-rows) use the frozen box: its Omega_m and n_s bounds
# already hold the analysis cuts, so no box is narrowed here.
NMODELS_REPLACEMENT_BOX = {}

# ---- the sigma8 window of the broad samples --------------------------------

# Every broad test sample keeps only points with CAMB sigma8 inside this
# window (the N-models table, the bias-study points, the w0wa banks and
# the E5 draws). sigma8 comes from the CAMB block of the sample's yaml;
# the parameters with this prefix (the survey nuisances) are left out.
SIGMA8_WINDOW = (0.6, 1.0)
SIGMA8_NUISANCE_PREFIX = "roman_"
# The quadratic-bias engine study (data_vector/nonlimber_bias.py) takes
# sigma8 from the CAMB block of this example's yaml.
BIAS_STUDY_SIGMA8_EXAMPLE = "example2"

# The native integration check is a check in LCDM. Its focused half
# evaluates each frozen example at 25 points (13 inside the joint 68%
# region, 12 between 68% and 95%) drawn from the example's conditional
# LCDM Fisher summary (w0 = -1 and wa = 0 fixed). Per example: (summary,
# table), paths relative to tests/, both pinned in the pin file;
# tests/fisher_region.py summarize and draw --tables native write them.
NATIVE_FOCUSED = {
    "example1": (
        "fisher_reference/lcdm_forecast/shear.json",
        "fisher_reference/lcdm_forecast/focused_native_shear.npz",
    ),
    "example2": (
        "fisher_reference/lcdm_forecast/3x2pt.json",
        "fisher_reference/lcdm_forecast/focused_native_3x2pt.npz",
    ),
}
# The TATT Fisher summary of each frozen LCDM example (TATT_PRIORS free,
# centered at TATT_POINT), pinned in the pin file. The table of
# NATIVE_FOCUSED holds a second set of 25 rows drawn from it (tatt_names,
# tatt_values), which the TATT variants read. tests/fisher_region.py
# compute --kind nmodels --model tatt writes the summary.
NATIVE_FOCUSED_TATT = {
    "example1": "fisher_reference/lcdm_forecast/shear_tatt.json",
    "example2": "fisher_reference/lcdm_forecast/3x2pt_tatt.json",
}

def test_yaml(
    relative,  # the example's path relative to the project
):
    """Return the yaml the tests read for one example, relative to the project.

    The baseline copy tests/baseline_yamls/<relative>, or, when the
    environment variable COCOA_TEST_YAMLS names the working copies of a
    test run (chains/data_vector_tests/<run>/yamls/), the working copy there
    (shared_test_units.baseline_yamls.yaml_path). The path is relative to
    the project, so a record that prints it holds no machine folder.

    Arguments:
      relative = the example's path relative to the project.

    Returns:
      the path relative to the project folder (str).
    """
    path = _cct_baseline.yaml_path(
        tests_dir=TESTS_DIR,
        relative=relative,
    )
    return os.path.relpath(path, os.path.dirname(TESTS_DIR))


EXAMPLES = {
    "example1": {
        "frozen_module": "frozen_config_example1.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE1.yaml"),
        "likelihood": "roman_real.cosmic_shear",
        "tatt_dataset": TATT_DATASET,
    },
    "example2": {
        "frozen_module": "frozen_config_example2.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE2.yaml"),
        "nmodels_fisher": "fisher_reference/3x2pt/contours.json",
        "nmodels_focused_fisher": "fisher_reference/3x2pt/lcdm_accuracy_contours.json",
        "nmodels_broad_scores": "data_vector/figures/accuracy_nmodels_example2_seed137.txt",
        "likelihood": "roman_real.combo_3x2pt",
        "tatt_dataset": TATT_DATASET,
    },
    "example2_2x2pt": {
        "frozen_module": "frozen_config_example2_2x2pt.py",
        "provenance": test_yaml("EXAMPLE_EVALUATE2.yaml"),
        "source_likelihood": "roman_real.combo_3x2pt",
        "likelihood": "roman_real.combo_2x2pt",
        "tatt_dataset": TATT_DATASET,
    },
    "emul2_example1": {
        "frozen_module": "frozen_config_emul2_example1.py",
        "provenance": test_yaml("EXAMPLE_EMUL2_EVALUATE1.yaml"),
        "likelihood": "roman_real.cosmic_shear",
        "emulator": True,
        "exact_example": "example1",
        "exact_reference": "example1_nla",
    },
    "emul2_example2": {
        "frozen_module": "frozen_config_emul2_example2.py",
        "provenance": test_yaml("EXAMPLE_EMUL2_EVALUATE2.yaml"),
        "likelihood": "roman_real.combo_3x2pt",
        "emulator": True,
        "exact_example": "example2",
        "exact_reference": "example2_nla",
    },
}

# ---- baseline yamls ---------------------------------------------------------

# The examples the tests start from, as paths relative to the project.
# The user may edit an example; the tests read its baseline copy,
# tests/baseline_yamls/<the same path>, which states every CosmoLike
# option of the likelihood class yaml and the example's pinned CAMB block
# (shared_test_units/baseline_yamls.py). The copies are committed and
# change only by reviewed developer edits; no test run and no user script
# writes them.
BASELINE_YAMLS = (
    "EXAMPLE_EVALUATE1.yaml",
    "EXAMPLE_EVALUATE2.yaml",
    "EXAMPLE_EMUL2_EVALUATE1.yaml",
    "EXAMPLE_EMUL2_EVALUATE2.yaml",
    "mcmc/EXAMPLE_MCMC1.yaml",
    "mcmc/EXAMPLE_MCMC2.yaml",
    "mcmc/EXAMPLE_MCMC3.yaml",
    "mcmc/EXAMPLE_MCMC4.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC1.yaml",
    "mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
)
# The folder of the committed copies (the tests read test_yaml(), which
# a test run points at its working copies).
BASELINE_DIR = os.path.join(TESTS_DIR, "baseline_yamls")

# ---- accuracy knobs ---------------------------------------------------------

# CAMB accuracy held fixed in the two scans of native integration settings.
NATIVE_SCAN_CAMB = {"AccuracyBoost": 1.05, "k_per_logint": 10, "kmax": 10.0}

# Time the ΛCDM MCMC and postprocessing baseline on the same rank.
# The finer stability check needs a time only when it becomes the reference.
PAIRED_COST_DIAGNOSTIC = True

# High-accuracy settings for the accuracy advisory checks
# (test_accuracy.py): the same physics evaluated with the numerical
# knobs pushed far beyond the defaults.
HIGH_ACCURACY_LIKELIHOOD = {
    "adopt_limber_ss": 0,
    "nonlimber_tolerance_ss": 0.0,
    # boost 3 is the highest value that stays healthy in every project
    # scanned (desy1xplanck breaks down above it), so the all-knobs
    # check compares the default against 3; the one-at-a-time scan
    # keeps 5 as a deliberate stress knob
    "accuracyboost": 3.0,       # default 1.0
    "internal_accuracyboost": 2.0, # default 1.0 (denser convolution grid)
    "integration_accuracy": 10,  # ordinary level 0
    "lmax": 200000,             # default 70000-100000
    "kmax_boltzmann": 40.0,     # default 7.5
}

# The one-at-a-time scan of test_accuracy.py: each entry is (label,
# likelihood overrides, camb extra_args overrides), evaluated alone on
# the example2 NLA configuration before the all-knobs checks, so a
# large all-knobs delta can be attributed to the knob causing it. The
# accuracyboost=5 entry is a stress knob: it exceeds what measuring
# the default numerics needs, and it is kept because it exposed an
# interface breakdown (a suspected fixed-size table) in desy1xplanck.
# Investigation order when several knobs move the chi2: raise the
# cosmolike accuracyboost first (cheap), then camb k_per_logint, and
# only then camb AccuracyBoost (expensive at run time): an apparent
# CAMB sensitivity can masquerade as unresolved cosmolike-side
# resolution, so the cheap knobs must be settled before the expensive
# one is blamed. kmax_boltzmann and camb kmax are one physical cutoff
# seen from the two sides, so the scan moves them together.
ACCURACY_KNOBS = [
    (
        "accuracyboost 1->3",
        {"accuracyboost": 3.0},
        {},
    ),
    (
        "accuracyboost 1->5 (stress)",
        {"accuracyboost": 5.0},
        {},
    ),
    (
        "internal_accuracyboost 1->2",
        {"internal_accuracyboost": 2.0},
        {},
    ),
    (
        "integration_accuracy 0->10",
        {"integration_accuracy": 10},
        {},
    ),
    (
        "lmax 100000->200000",
        {"lmax": 200000},
        {},
    ),
    (
        "kmax_boltzmann -> 40 + camb kmax -> 50",
        {"kmax_boltzmann": 40.0},
        {"kmax": 50.0},
    ),
    (
        "camb AccuracyBoost 1.05->2",
        {},
        {"AccuracyBoost": 2.0},
    ),
    (
        "camb k_per_logint 10->50",
        {},
        {"k_per_logint": 50},
    ),
]

# Pass limit on the covariance-weighted difference of the two TATT
# implementations: at each point both blocks print their theory data
# vector, and the tested number is delta^T C^-1 delta with
# delta = dv(FASTPT low) - dv(CFASTPT) and C^-1 the masked inverse
# covariance: the chi2 of the implementation difference, zero when the
# vectors agree. The raw chi2 values are printed only as information:
# across the IA prior they are large, so their difference rides the
# local chi2 slope and measures the distance from the data, not the
# numerics. 0.2 is the chi2 band of the reference tests
# (CHI2_TOLERANCE), reachable because FASTPT_LOW_SETTINGS carries the
# converged two-grid configuration (this project's sweep: max delta
# chi2 0.019438 with it, 2248 across the prior with a single grid).
FASTPT_COMPARISON_TOLERANCE = 0.2

# The python FAST-PT side has numerical settings of its own, read by
# the fastpt theory block from its extra_args block
# (external_modules/code/PyFAST-PT/fastpt.py, symlinked into cobaya
# as theories/fastpt). The block computes on two grids: accuracyboost
# multiplies the density of the output table cosmolike reads with
# linear interpolation (the accuracy driver), and
# internal_accuracyboost the density of the internal grid the FFTLog
# convolutions run on; a cubic spline in log k upsamples the terms
# from one grid onto the other. Both boosts default to 1.0 = the
# converged configuration, so the low settings are the defaults; they
# are written out here so the test keeps evaluating this exact
# configuration even if the defaults later move. High doubles both
# boosts, so the advisory column shows the residual grid response of
# low.
FASTPT_LOW_SETTINGS = {
    "accuracyboost": 1.0,
    "internal_accuracyboost": 1.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

FASTPT_HIGH_SETTINGS = {
    "accuracyboost": 2.0,
    "internal_accuracyboost": 2.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

# ---- project-independent constants ------------------------------------------

# These are identical in every project and live in the core module.
REQUIRED_OMP_THREADS = _cct.REQUIRED_OMP_THREADS
CHI2_TOLERANCE = _cct.CHI2_TOLERANCE
RACE_TOLERANCE = _cct.RACE_TOLERANCE
RACE_PERTURBATIONS = _cct.RACE_PERTURBATIONS
HIGH_ACCURACY_CAMB_EXTRA_ARGS = _cct.HIGH_ACCURACY_CAMB_EXTRA_ARGS
BARYON_METHODS = _cct.BARYON_METHODS
BARYON_POINT_OVERRIDES = _cct.BARYON_POINT_OVERRIDES
RANDOM_MODEL_SEED = _cct.RANDOM_MODEL_SEED
FASTPT_FROZEN_SETTINGS = _cct.FASTPT_FROZEN_SETTINGS

# The 30 CFASTPT-vs-FASTPT comparison points under this project's
# sampled-parameter prefix; the values are identical in every project.
FASTPT_COMPARISON_POINTS = _cct.fastpt_comparison_points("roman")

# The 10 Halofit-vs-EE2 comparison cosmologies (omegam/ns/As draws,
# no project prefix); the values are identical in every project.
NONLINEAR_COMPARISON_POINTS = _cct.NONLINEAR_COMPARISON_POINTS

# ---- the harness -----------------------------------------------------------

# A single instance binds the shared machinery to this project's data;
# the assignments below re-export its methods, and the core's
# functions, under the module-level names the test modules import.
_H = _cct.CocoaTestHarness(
    worker_file=__file__,
    interface_module="cosmolike_roman_real_interface",
    examples=EXAMPLES,
    tatt_point=TATT_POINT,
    accuracy_knobs=ACCURACY_KNOBS,
    high_accuracy_likelihood=HIGH_ACCURACY_LIKELIHOOD,
    fastpt_low_settings=FASTPT_LOW_SETTINGS,
    fastpt_high_settings=FASTPT_HIGH_SETTINGS,
    fastpt_points=FASTPT_COMPARISON_POINTS,
    # the masks the CFASTPT-vs-FASTPT sweeps can run under (the --mask
    # option of the tests), keys of FASTPT_MASK_DATASETS above; every
    # non-"frozen" name selects the harness's dataset-variant rule
    # "<tatt_dataset stem>_<name>.dataset"
    fastpt_masks=tuple(FASTPT_MASK_DATASETS),
)

# ---- module functions re-exported from the core (no project state) ----------
require_cocoa_environment = _cct.require_cocoa_environment
assert_omp_threads = _cct.assert_omp_threads
sha256_of = _cct.sha256_of
make_model = _cct.make_model
evaluate_chi2 = _cct.evaluate_chi2
_evaluate_cached = _cct._evaluate_cached
_load_datavector = _cct._load_datavector
_baryon_method = _cct._baryon_method
_baryon_dataset = _cct._baryon_dataset
build_original_ee2 = _cct.build_original_ee2
report_chi2_test = _cct.report_chi2_test
report_race_test = _cct.report_race_test
report_accuracy = _cct.report_accuracy
report_knob = _cct.report_knob
report_fastpt_comparison = _cct.report_fastpt_comparison
report_fastpt_test = _cct.report_fastpt_test
report_nonlinear_comparison = _cct.report_nonlinear_comparison
report_random_model = _cct.report_random_model
report_random_model_summary = _cct.report_random_model_summary
report_emul2_advisory = _cct.report_emul2_advisory
report_emul2_race = _cct.report_emul2_race

# ---- bound methods of the harness (the machinery, project-bound) ------------
compute_manifest = _H.compute_manifest
verify_frozen = _H.verify_frozen
load_reference = _H.load_reference
_frozen_module = _H._frozen_module
load_frozen_info = _H.load_frozen_info
load_frozen_point = _H.load_frozen_point
build_point = _H.build_point
_single_model_chi2_impl = _H._single_model_chi2_impl
_ten_in_a_row_impl = _H._ten_in_a_row_impl
_baryon_accuracy_delta_impl = _H._baryon_accuracy_delta_impl
_baryon_drift_chi2_impl = _H._baryon_drift_chi2_impl
single_model_chi2 = _H.single_model_chi2
ten_in_a_row_chi2 = _H.ten_in_a_row_chi2
baryon_accuracy_delta = _H.baryon_accuracy_delta
baryon_drift_chi2 = _H.baryon_drift_chi2
draw_uniform_point = _H.draw_uniform_point
nmodels_points = _H.nmodels_points
nmodels_config_hash = _H.nmodels_config_hash
ee2_original_vs_cocoa_dchi2s = _H.ee2_original_vs_cocoa_dchi2s
_ee2_comparison_block = _H._ee2_comparison_block
_worker = _H._worker
# the setting-sequence worker (setting_sequence_suite spawns it)
_sequence_worker = _H._sequence_worker
_run_isolated = _H._run_isolated
_fastpt_comparison_info = _H._fastpt_comparison_info
_fastpt_comparison_block = _H._fastpt_comparison_block
_run_fastpt_comparison_worker = _H._run_fastpt_comparison_worker
cfastpt_vs_fastpt_chi2s = _H.cfastpt_vs_fastpt_chi2s
_nonlinear_comparison_block = _H._nonlinear_comparison_block
halofit_vs_ee2_dchi2s = _H.halofit_vs_ee2_dchi2s

# ---- shared test-class factories (bound by the test files) ------------------
example_suite = _cct_suites.example_suite
accuracy_suite = _cct_suites.accuracy_suite
fastpt_reference_suite = _cct_suites.fastpt_reference_suite
fastpt_sweep_suite = _cct_suites.fastpt_sweep_suite
ee2_suite = _cct_suites.ee2_suite
nonlinear_suite = _cct_suites.nonlinear_suite
photoz_conventions_suite = _cct_suites.photoz_conventions_suite
nonlimber_suite = _cct_suites.nonlimber_suite
lowrank_gg_suite = _cct_suites.lowrank_gg_suite
w_gg_scale_cut_suite = _cct_suites.w_gg_scale_cut_suite
cache_ladder_suite = _cct_suites.cache_ladder_suite
setting_sequence_suite = _cct_suites.setting_sequence_suite
common_sequences = _cct_suites.common_sequences
nonlimber_tolerance_suite = _cct_suites.nonlimber_tolerance_suite
baryon_accuracy_suite = _cct_suites.baryon_accuracy_suite
baryon_drift_suite = _cct_suites.baryon_drift_suite
freeze_main = _cct_freeze.freeze_main
baseline_main = _cct_baseline.baseline_main
settings_lines = _cct_baseline.settings_lines
