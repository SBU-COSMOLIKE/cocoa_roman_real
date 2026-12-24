"""Scan the non-Limber early exit and multipole cap on the N-random-models points.

Below the cap lmax_nonlimber CosmoLike computes galaxy clustering (and
galaxy-galaxy lensing where adopt_limber_gs is 0) with the non-Limber
projection. In real space a bin whose C_l agrees with Limber within
nonlimber_tolerance_gg or _gs at the end of a 16-multipole block takes the
Limber values from there on (the early exit; 0 removes it). A setting is
one cap and one pair of tolerances; the reference is cap 800 with both
exits off. Each setting is scored with
delta chi2 = (d_setting - d_ref)^T C^-1 (d_setting - d_ref).

--bank focused (25 focused N-models points) chooses the MCMC setting;
--bank broad (50 broad points) chooses the postprocessing setting among
the settings at least as strict as the shipped one. The selection walks
the eligible settings cheapest first (selection_order) and takes the
first with delta chi2 < DELTA_CHI2_LIMIT at every point (choose_setting
has the fallback). Times are reported, never used to select.

Outputs: a text record in projects/roman_real/chains/nonlimber_settings_scan/
(nonlimber_settings_scan_focused.txt or nonlimber_settings_scan.txt;
--record PATH writes another file); the reference rows go to the reference
store. Modes without a model:
  --apply-selection PATH  report (or with --write-yamls write) the MCMC
                          setting of a focused record as the default
  --install-record PATH   copy a broad record onto the published one
Rules and results: the non-Limber sections of tests/data_vector/README.md.

Run from the Cocoa/ folder with start_cocoa.sh sourced (without --bank:
focused, then broad):

    python projects/roman_real/tests/data_vector/nonlimber_settings_scan.py \\
        --bank focused
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/roman_real/tests/data_vector/nonlimber_settings_scan.py \\
        --mpi --bank broad
"""

import os

# OpenMP and OpenBLAS read these when the compiled libraries load, so they
# are set before numpy, Cobaya or cosmolike is imported. The likelihood
# reads OMP_NUM_THREADS at import too, so the Cobaya evaluations and the
# timed data-vector calls run with the same OpenMP team. BLAS stays at one
# thread so it never competes with cosmolike's OpenMP threads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# Cobaya's own MPI stays off: with --mpi this script splits the points
# itself, and each process builds its own model.
os.environ["COBAYA_NOMPI"] = "1"

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u

# The reference and boost scans import this wrapper as "scan" and use
# its ordering, number formatting and file hashes alongside the local settings.
from shared_test_units.nonlimber_checks import (
    format_number,
    selection_order,
    sha256_of_file,
)

# ---- the scan ---------------------------------------------------------------

# 0.2 is the chi2 band of the reference tests and of the MCMC accuracy rule:
# a setting is good enough when no point moves by more.
DELTA_CHI2_LIMIT = 0.2

# Each row lists (cap, gg tolerance, gs tolerance). The five exact-cap
# rows separate an early exit from a change in the FKEM–Limber hand-off;
# caps 600 and 800 are the stability row and the reference.
# Independent gg and gs exits isolate clustering and galaxy–galaxy lensing.
# The record's table keeps this order; the selection walks the rows in the
# cheapest-first order of selection_order instead.
SCAN_SETTINGS = (
    (225, 0.0, 0.0),
    (300, 0.0, 0.0),
    (400, 0.0, 0.0),
    (600, 0.0, 0.0),
    (800, 0.0, 0.0),
    (225, 0.001, 0.0),
    (225, 0.0005, 0.0),
    (225, 0.0001, 0.0),
    (225, 0.0, 0.001),
    (225, 0.0, 0.0005),
    (225, 0.0, 0.0001),
    (225, 0.0005, 0.0005),
    (225, 0.0002, 0.0002),
    (225, 0.0001, 0.0001),
    (225, 0.001, 0.0002),
    (225, 0.0005, 0.0001),
)
REFERENCE_CAP = 800
REFERENCE_PAIR = (0.0, 0.0)
# The reference stability: the row at STABILITY_CAP, both exits off, is
# scored against the reference and reported (no limit, no verdict).
STABILITY_CAP = 600

# The physics every configuration this run reads must have (golden rule 13
# of the Cocoa maintenance rules): HMCode2020 nonlinear power and N_eff =
# 3.046 (CAMB's own default is 3.044).
REQUIRED_CAMB_PHYSICS = {
    "halofit_version": "mead2020",
    "nnu": 3.046,
    "standard_neutrino_neff": 3.046,
}

# The likelihood keys the selection compares with the class yaml.
SHIPPED_KEYS = (
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The likelihood settings printed in the record, read back from the
# initialized likelihood (the values the example runs with).
RECORDED_LIKELIHOOD_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "nonlimber_accuracyboost",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "nonlimber_lowrank_gg",
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
    "adopt_limber_ss",
    "nonlimber_tolerance_ss",
)

# A scan without --record writes into this folder of the project's
# chains/, which git does not track; the publishing modes write
# RECORD_FILES.
SCAN_OUTPUT = os.path.join(
    os.path.dirname(TESTS_DIR),
    "chains",
    "nonlimber_settings_scan",
)
# The published record of each test sample, in figures/ beside this
# script.
RECORD_FILES = {
    "focused": os.path.join(
        TESTS_DIR,
        "data_vector",
        "figures",
        "nonlimber_settings_scan_focused.txt",
    ),
    "broad": os.path.join(
        TESTS_DIR,
        "data_vector",
        "figures",
        "nonlimber_settings_scan.txt",
    ),
}
# The record line that names the choice of each test sample.
SELECTION_PREFIXES = {
    "focused": "# selected MCMC setting: ",
    "broad": "# selected postprocessing setting: ",
}
# The likelihood classes whose MCMC default the focused selection sets: the
# classes of the scanned N-models example (combo_3x2pt) and the 2x2pt class,
# which runs the same non-Limber clustering and lensing blocks. The cosmic
# shear class has no non-Limber spectrum, so its values are left as they are.
NONLIMBER_DEFAULTS = (
    "roman_real.combo_3x2pt",
    "roman_real.combo_2x2pt",
)


from shared_test_units.nonlimber_scans import RealSettingsScan


_driver = RealSettingsScan(
    source_file=__file__,
    module_doc=__doc__,
    TESTS_DIR=TESTS_DIR,
    u=u,
    DELTA_CHI2_LIMIT=DELTA_CHI2_LIMIT,
    SCAN_SETTINGS=SCAN_SETTINGS,
    REFERENCE_CAP=REFERENCE_CAP,
    REFERENCE_PAIR=REFERENCE_PAIR,
    STABILITY_CAP=STABILITY_CAP,
    REQUIRED_CAMB_PHYSICS=REQUIRED_CAMB_PHYSICS,
    SHIPPED_KEYS=SHIPPED_KEYS,
    RECORDED_LIKELIHOOD_KEYS=RECORDED_LIKELIHOOD_KEYS,
    SCAN_OUTPUT=SCAN_OUTPUT,
    RECORD_FILES=RECORD_FILES,
    SELECTION_PREFIXES=SELECTION_PREFIXES,
    NONLIMBER_DEFAULTS=NONLIMBER_DEFAULTS,
)
# These method names expose the configured scan to project tests and plots.
install_record = _driver.install_record
recorded_selection = _driver.recorded_selection
parse_selection = _driver.parse_selection
apply_selection = _driver.apply_selection
project_relative = _driver.project_relative
prepare_environment = _driver.prepare_environment
build_model = _driver.build_model
evaluate_point = _driver.evaluate_point
vector_reader = _driver.vector_reader
load_scan_inputs = _driver.load_scan_inputs
check_camb_physics = _driver.check_camb_physics
read_shipped_values = _driver.read_shipped_values
build_settings = _driver.build_settings
reference_entry = _driver.reference_entry
scan_point = _driver.scan_point
group_statistics = _driver.group_statistics
reference_stability = _driver.reference_stability
choose_setting = _driver.choose_setting
write_record = _driver.write_record
scan_local_points = _driver.scan_local_points
summarize_scan = _driver.summarize_scan
main = _driver.main


if __name__ == "__main__":
    sys.exit(main())
