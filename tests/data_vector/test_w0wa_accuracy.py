"""Select the numerical settings of the roman_real w0wa MCMC examples by golden rule 1.

How to read this file
---------------------
Start with ProjectW0waAccuracy for Roman's multipole limits and
reference files. Its candidates method extends the reference in
w0wa_accuracy.py. The timing comparison fixes w and w0pwa
to −1 for the ΛCDM point and retains the other sampled coordinates.
The provenance record lists the code and data behind the measurement.

The w0wa examples are mcmc/EXAMPLE_MCMC3.yaml (cosmic shear) and
EXAMPLE_MCMC4.yaml (3x2pt); the script reads their baseline copies in
tests/baseline_yamls/mcmc/. A fixed candidate ladder (candidates()) runs
from the setting of the LCDM examples up to "high"; "high" and "finer"
are the references.

Each candidate is scored at 25 focused and 25 broad points with
delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), where d and d_ref are the
data vectors of the candidate and of the reference and C is the data
covariance. The focused points lie inside the joint 95% region of the
Fisher forecast (13 inside 68%, 12 between 68% and 95%); the broad points
are drawn from the MCMC prior. Both banks are fixed files (bank()).

Golden rule 1 then picks two settings:
  - MCMC setting: the base (the first candidate below LIMIT at every
    focused point), or a later passing candidate with small cost (from
    this run's paired timings) and large gain (GAIN_LIMIT).
  - Postprocessing setting: the first candidate from the MCMC one on that
    passes every broad point. If none passes, postprocessing() takes the
    candidate with the smallest median broad delta chi2 (the earlier one
    on a tie) and records a warning.
Each run measures the paired costs on its own machine. The upgrade can
therefore differ between runs. The accuracy threshold stays fixed.
Rules and results: the w0waCDM sections of tests/data_vector/README.md.

Stages, from Cocoa/ after `source start_cocoa.sh`:
  --preflight     determinism checks of every candidate (MPI allowed)
  --retime        paired CosmoLike and CAMB times (MPI allowed)
  --run           distances and selection (MPI; needs matching receipts)
  --check-receipts  print "match" or "repeat" per receipt (no model)
A receipt is the JSON record of a passed stage for the current sources
and settings: preflight/runtime_preflight.json and the timing.json of
--retime. --retime needs the preflight receipt; --run needs both.

Other modes: --dry-run, --points, --plot, --validate-production,
--apply-selection [--write-yamls], --replay, --cosmolike-postprocessing
[--reselect]. References come from the reference store when their key
matches (--recompute-references computes them again). Records go to
chains/test_w0wa_accuracy/<probe>/ (--output). Temporary vectors (--work) go under
the current run or, for standalone commands, chains/w0wa_accuracy/.

The test_* functions are pytest unit tests of the selection logic; they
build no model:
  python -m pytest projects/roman_real/tests/data_vector/test_w0wa_accuracy.py

MPI launch (N ranks with T threads each), with one BLAS thread: export
OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1 and
NUMEXPR_NUM_THREADS=1 first (the script stops on any other value). macOS:
  OMP_NUM_THREADS=T mpirun -n N --bind-to none python -m mpi4py \
      projects/roman_real/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi
Linux:
  OMP_NUM_THREADS=T "${CONDA_PREFIX}"/bin/mpirun -n N --oversubscribe \
      --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --map-by numa:pe=T python -m mpi4py \
      projects/roman_real/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi
python -m mpi4py makes an uncaught exception on one rank abort every rank;
without it the other ranks would wait forever at the next collective call
(a call that every rank must reach, see evaluate_all). On Linux,
--map-by numa:pe=T gives each rank T cores of one NUMA domain (cores that
share one memory controller), so its T OpenMP threads run on distinct
cores; _check_worker_places() checks this.
"""
import os
from pathlib import Path
import sys

# The driver owns the MPI communicator. Cobaya runs locally on each rank.
os.environ['COBAYA_NOMPI'] = '1'

# Under `python -m mpi4py` __file__ is the path as typed; resolve it once.
SCRIPT = Path(__file__).resolve()
# PROJECT = projects/roman_real (three folders above this file); TESTS = its
# tests/ folder; COCOA = the Cocoa/ folder, where every worker process runs
# and against which provenance paths are written.
PROJECT = SCRIPT.parents[2]
TESTS = PROJECT / 'tests'
COCOA = PROJECT.parents[1]
# Certified Fisher reference of each probe (subfolder shear/ or 3x2pt/):
# Fisher matrix, bounded covariance, the focused and broad point banks, and
# reference.json with the hashes that bank() checks.
REFERENCE = TESTS / 'fisher_reference' / 'mcmc_w0wa'
# Published records are read-only inputs unless named explicitly.
PUBLISHED = SCRIPT.with_name('w0wa_accuracy')
OUTPUT = PROJECT / 'chains' / 'test_w0wa_accuracy'
# Keep the temporary worker files separate from the records.
WORK = PROJECT / 'chains' / 'w0wa_accuracy'
if os.environ.get('COCOA_TEST_RUN'):
    run = Path(os.environ['COCOA_TEST_RUN']).resolve()
    WORK = run / 'w0wa_accuracy'
    OUTPUT = run / 'tests/data_vector/w0wa_accuracy'
# Probe name -> number n of its w0wa example, mcmc/EXAMPLE_MCMC<n>.yaml
# (read from its baseline copy, test_yaml()).
PROBES = {'shear': 3, '3x2pt': 4}
# Probe name -> number n of its LCDM example, mcmc/EXAMPLE_MCMC<n>.yaml:
# the first candidate's controls and the LCDM timing rows come from it
# (--lcdm-example replaces it).
LCDM_PROBES = {'shear': 1, '3x2pt': 2}
# The plane of the record key 'omega_as_contours' (results.json and
# lcdm_record()); the contours of any other first --pairs plane are saved
# under 'pair_contours' together with its two names.
OMEGA_AS_CONTOURS = ('omegam', 'As_1e9')
# The intrinsic-alignment plane the LCDM-vs-w0wa figure adds to its default
# planes: the NLA amplitude and redshift slope of the source bins.
IA_PAIR = ('roman_A1_1', 'roman_A1_2')
# Axis labels of the record figure for the standard names (in the form of
# a Cobaya params block, read by resolve_pairs); the nuisance names take
# the latex of the project's params yamls (record_labels).
RECORD_LABELS = {
    'omegam': {'latex': r'\Omega_m'},
    'As_1e9': {'latex': r'10^9 A_s'},
}
# MCMC accuracy limit: a setting passes at a point when its delta chi2
# against the reference is below 0.2, small against the chi2 differences
# that move a posterior.
LIMIT = 0.2
# The "high" against "finer" distance at every focused point (the error of
# the reference itself) is reported in reference_stability.txt and
# results.json, with no limit and no verdict.
# Golden rule 1: a stricter candidate must lower the median prediction
# distance (base median minus candidate median) by at least this much,
# over the focused or over the broad rows.
GAIN_LIMIT = 0.1
# Build products and caches change with every compile; the timing record
# hashes only the sources that set the numbers.
BUILD_SUFFIXES = ('.so', '.o', '.a', '.dylib', '.pyc', '.mod')

# Every CosmoLike numerical control of the likelihood; --validate-production
# requires each to equal the committed selection.
NATIVE_NUMERICAL = (
    'accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
    'integration_accuracy_ss', 'integration_accuracy_gs', 'integration_accuracy_gg',
    'nonlimber_accuracyboost', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
    'lmax_nonlimber', 'lmax', 'kmax_boltzmann', 'pk_z_refinement',
    'pk_k_refinement', 'fastpt_refinement', 'lensing_efficiency_refinement',
    'nonlimber_zmax',
    'adopt_limber_ss', 'nonlimber_tolerance_ss',
)
# CosmoLike controls of the first candidate of the ladder. Their values are
# read from the LCDM example (EXAMPLE_MCMC1/2 with the class yaml defaults,
# lcdm_start_controls), so the ladder starts where the LCDM examples run,
# also after a new MCMC default of the class yaml (the native and
# non-Limber selections of run_end_to_end.sh). lmax is set per probe
# (75000 shear, 100000 3x2pt).
LCDM_START_KEYS = (
    'accuracyboost',
    'internal_accuracyboost',
    'integration_accuracy',
    'integration_accuracy_ss',
    'integration_accuracy_gs',
    'integration_accuracy_gg',
    'nonlimber_accuracyboost',
    'nonlimber_tolerance_gg',
    'nonlimber_tolerance_gs',
    'lmax_nonlimber',
    'kmax_boltzmann',
    'pk_z_refinement',
    'pk_k_refinement',
    'fastpt_refinement',
    'lensing_efficiency_refinement',
    'nonlimber_zmax',
    'adopt_limber_ss', 'nonlimber_tolerance_ss',
)
# CAMB controls of the same LCDM examples (theory.camb.extra_args), the CAMB
# part of the first candidate; also checked by verify_lcdm_start().
LCDM_CAMB = {'AccuracyBoost': 1.05, 'lAccuracyBoost': 1.0, 'k_per_logint': 10, 'kmax': 10}
# The native reference pair of this project's test_accuracy.py, written as
# (integration_accuracy, then the ss, gs and gg multipliers). The CosmoLike
# postprocessing scan (--cosmolike-postprocessing) scores its 108 rows at
# the 25 broad points against NATIVE_REFERENCE. NATIVE_FINER tests that
# reference at each broad point:
#   - a point is stable when the two references differ by delta chi2 < 0.02;
#     the record lists the other points as reference warnings, and a test
#     run also writes them to broad_warnings/w0wa_cosmolike_post_<probe>.json;
#   - a reference distance that is not finite or is negative stops the scan;
#   - the choice is the first eligible row below LIMIT at every stable point;
#   - if none passes, it is the eligible row with the smallest median over
#     the stable points (the earlier row of the walk on a tie);
#   - if no point is stable, it is the first eligible row of the walk.
# The radial grid has m = accuracyboost x nonlimber_accuracyboost rounded
# up to a power of two. At accuracyboost 3 the combined ("all three") rows,
# the reference and the finer reference use nonlimber_accuracyboost 2, 4
# and 8: nested grids with m = 8, 16 and 32. These radial values add no
# row. The MCMC examples run with nonlimber_accuracyboost 1.
NATIVE_REFERENCE = (7, 4.0, 4.0, 4.0)
NATIVE_FINER = (7, 8.0, 8.0, 8.0)
# The non-Limber caps of the shear and 3x2pt rows of the CosmoLike
# postprocessing scan (lmax_nonlimber, the largest multipole of the
# non-Limber projection); the scan references of both probes use at
# least the largest, and so does the finer reference of candidates().
POST_NONLIMBER_CAPS = (400, 600, 800)
# The committed records of the LCDM postprocessing setting (paths relative
# to tests/). A row of the w0wa CosmoLike postprocessing scan is eligible
# only when it is at least as strict, key by key, as that setting
# (lcdm_post_floor), so the w0wa setting also serves LCDM chains.
#   - native integration selection: the integration level and the ss, gs
#     and gg multipliers (the row with selected = 1);
#   - non-Limber settings scan: lmax_nonlimber and the gg and gs early-exit
#     tolerances ("# selected postprocessing setting");
#   - radial-density scan: nonlimber_accuracyboost (the same line),
#     compared through the radial grid m above (lcdm_floor_problems).
# The optional shear controls adopt_limber_ss and nonlimber_tolerance_ss
# are read when a record states them: from columns of the native
# integration selection and, for 3x2pt, from the selected lines of the two
# scans, which then replace the values of the selection. Cosmic shear reads
# only the first record.
LCDM_POST_RECORDS = (
    'data_vector/figures/native_integration_selection.txt',
    'data_vector/figures/nonlimber_settings_scan.txt',
    'data_vector/figures/nonlimber_boost_scan.txt',
)


# Sources of the computation itself, relative to Cocoa: the compiled
# CosmoLike code and interface, the likelihood, Cobaya, CAMB and the data.
# A race condition or a cost lives here; the test scripts and their comments
# change neither, so editing them keeps the preflight and the timings valid.
COMPUTATION_ROOTS = ('projects/roman_real/likelihood/',
                     'projects/roman_real/interface/',
                     'external_modules/code/cosmolike_core/cosmolike/',
                     'external_modules/code/cosmolike_core/cfastpt/',
                     'external_modules/code/cosmolike_core/theory/',
                     'cobaya/cobaya/',
                     'external_modules/code/CAMB/',
                     'external_modules/data/roman_real/')

# The 3PCF sources inside the CosmoLike folder, left out of the identity.
THREE_POINT_ROOT = 'external_modules/code/cosmolike_core/cosmolike/3pcf/'

# Name of the preflight method, written into every receipt entry. In this
# method only CosmoLike changes its thread count (CAMB always keeps the
# allocated team); an entry with another name came from another check,
# and receipt_problem asks to repeat --preflight.
PREFLIGHT_METHOD = 'cosmolike_threads_v1'

# The references of --run, as (label, points): the stability reference
# "high" and the scoring reference "finer" at the focused points, and
# "finer" at the broad points (it scores the broad rows and the
# postprocessing walk). The label names the store entry and the file of a
# new evaluation (<label>.npz in the output folder).
REFERENCE_JOBS = (
    ('high', 'focused'),
    ('finer', 'focused'),
    ('broad_finer', 'broad'),
)

sys.path.insert(0, str(COCOA / 'external_modules/code/cosmolike_core'))
from shared_test_units.w0wa_scoring import W0waAccuracyDriver


class ProjectW0waAccuracy(W0waAccuracyDriver):
    """Bind the shared sampling and postprocessing checks to this survey.

    The right side of each assignment below names a module constant.
    The class exposes it on each instance so the shared driver can read
    the project's settings without importing the project itself.
    """

    BROAD_SEED_REPLACEMENTS = True
    DATA_NAME = 'roman_real'
    CMB_FREE_BUILD = True
    CLUSTER_FREE_BUILD = True  # interface/MakefileCosmolike omits cluster kernels
    LMAX_BY_PROBE = {'shear': 75000, '3x2pt': 100000}
    EXTRA_READBACK_KEYS = ()
    IA_MODEL = 0
    IA_NAME = 'NLA'
    BUILD_SUFFIXES = BUILD_SUFFIXES
    COCOA = COCOA
    COMPUTATION_ROOTS = COMPUTATION_ROOTS
    GAIN_LIMIT = GAIN_LIMIT
    IA_PAIR = IA_PAIR
    LCDM_CAMB = LCDM_CAMB
    LCDM_POST_RECORDS = LCDM_POST_RECORDS
    LCDM_PROBES = LCDM_PROBES
    LCDM_START_KEYS = LCDM_START_KEYS
    LIMIT = LIMIT
    NATIVE_FINER = NATIVE_FINER
    NATIVE_NUMERICAL = NATIVE_NUMERICAL
    NATIVE_REFERENCE = NATIVE_REFERENCE
    OMEGA_AS_CONTOURS = OMEGA_AS_CONTOURS
    OUTPUT = OUTPUT
    PUBLISHED = PUBLISHED
    POST_NONLIMBER_CAPS = POST_NONLIMBER_CAPS
    PREFLIGHT_METHOD = PREFLIGHT_METHOD
    PROBES = PROBES
    PROJECT = PROJECT
    RECORD_LABELS = RECORD_LABELS
    REFERENCE = REFERENCE
    REFERENCE_JOBS = REFERENCE_JOBS
    SCRIPT = SCRIPT
    TESTS = TESTS
    THREE_POINT_ROOT = THREE_POINT_ROOT
    WORK = WORK

    def candidates(self, info, like, probe, lcdm_path=None):
        """Cover the full Roman postprocessing scan in the scoring reference.

        The finer setting scores the ladder and Table 1
        (score_w0wa_table1_post.py), and it sets the references of the
        CosmoLike postprocessing scan (cosmolike_post_settings). For both
        probes it reaches the largest cap of POST_NONLIMBER_CAPS (800) and
        at least nonlimber_accuracyboost 4, the radial grid m = 16 at its
        accuracyboost 3. The ladder rungs stay as the shared candidates()
        builds them.
        """
        ladder, finer = super().candidates(info, like, probe, lcdm_path)
        # Table 1 scores the selected row against this same reference.
        # Keep all candidate caps intact, including the cap-400 trial.
        controls = finer["likelihood"]
        controls["lmax_nonlimber"] = max(
            controls["lmax_nonlimber"], max(self.POST_NONLIMBER_CAPS)
        )
        # The scan reference takes this radial boost; its finer one doubles it.
        controls["nonlimber_accuracyboost"] = max(
            controls.get("nonlimber_accuracyboost", 1.0), 4.0)
        return ladder, finer


# The project supplies the survey inputs once. Other scripts import this
# instance and call accuracy_driver.configuration(probe), for example.
# Python supplies the instance as self, so a call uses this survey's settings.
accuracy_driver = ProjectW0waAccuracy()


# pytest collects functions with a test_ prefix. These short functions
# pass its fixtures to the same driver as the numerical command.
def test_yaml(relative):
    """Locate a baseline example or the working copy selected by this run."""
    return accuracy_driver.test_yaml(relative)


def test_input(relative):
    """Resolve a saved input relative to this survey’s test directory."""
    return accuracy_driver.test_input(relative)


def test_evaluate_worker_environment(tmp_path):
    """Check that worker requests preserve the rank environment and warm-up."""
    return accuracy_driver.test_evaluate_worker_environment(tmp_path)


def test_preflight_receipt_threads(tmp_path):
    """Reject a receipt that did not verify both native thread counts."""
    return accuracy_driver.test_preflight_receipt_threads(tmp_path)


def test_paired_owners():
    """Keep a baseline and its candidate costs on the same MPI rank."""
    return accuracy_driver.test_paired_owners()


def test_local_paired_times(tmp_path):
    """Check the saved timings against the points and settings of this run."""
    return accuracy_driver.test_local_paired_times(tmp_path)


def test_ladder_postprocessing_fallback():
    """When no candidate passes, take the smallest median (earlier on a tie)."""
    return accuracy_driver.test_ladder_postprocessing_fallback()


def test_cosmolike_post_choice():
    """Check candidate order and the minimum quadrature settings."""
    return accuracy_driver.test_cosmolike_post_choice()


def test_cosmolike_post_reselect(tmp_path):
    """Verify that rescoring refuses a record for a different scan."""
    return accuracy_driver.test_cosmolike_post_reselect(tmp_path)


def test_lcdm_post_record_values(tmp_path):
    """Read exactly one selected row from each fixed-dark-energy record."""
    return accuracy_driver.test_lcdm_post_record_values(tmp_path)


def test_lcdm_floor_problems():
    """Catch settings below the fixed-dark-energy accuracy requirements."""
    return accuracy_driver.test_lcdm_floor_problems()


def test_cosmolike_post_choice_combined():
    """Check the choice when several numerical controls change together."""
    return accuracy_driver.test_cosmolike_post_choice_combined()


def test_cosmolike_post_choice_nonlimber():
    """Check the choice when the galaxy projection cap changes."""
    return accuracy_driver.test_cosmolike_post_choice_nonlimber()


def test_cosmolike_post_settings_nonlimber_caps():
    """Check which multipole caps enter the postprocessing comparison."""
    return accuracy_driver.test_cosmolike_post_settings_nonlimber_caps()


def test_table1_reference_covers_postprocessing_caps():
    """Every eligible Roman row must fit inside Table 1's reference."""
    for probe in ("shear", "3x2pt"):
        info, like = accuracy_driver.configuration(probe)
        ladder, finer = accuracy_driver.candidates(info, like, probe)
        high = dict(ladder)["high"]["likelihood"]
        target = finer["likelihood"]
        # Both probes retain the cap-400 trial and compare against a
        # finer reference that covers every postprocessing cap.
        assert high["lmax_nonlimber"] == 400
        assert target["lmax_nonlimber"] == max(POST_NONLIMBER_CAPS)
        scan = accuracy_driver.cosmolike_post_settings(info, like, probe, finer)
        assert scan["nonlimber_combined"]
        for _, row in scan["nonlimber_combined"]:
            assert row["likelihood"]["lmax_nonlimber"] <= target["lmax_nonlimber"]
        assert 0 == target["nonlimber_tolerance_gg"]
        assert 0 == target["nonlimber_tolerance_gs"]
        assert 0 == target["adopt_limber_ss"]
        assert 0.0 == target["nonlimber_tolerance_ss"]


# The two path readers also start with test_. They take a filename,
# not a pytest fixture, so exclude only those names from collection.
test_yaml.__test__ = False
test_input.__test__ = False

if __name__ == '__main__':
    accuracy_driver.main()
