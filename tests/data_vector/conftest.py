"""Load the compiled library before pytest collects the data-vector checks.

OpenBLAS built with OpenMP caps its thread teams at the limit in force
when it is first loaded. pytest runs pytest_configure below once, before
it imports any test module of this folder, so loading the project's
compiled interface there with one BLAS thread keeps every later
linear-algebra call single-threaded: BLAS threads then cannot compete
with CosmoLike's own OpenMP loops.
"""

from pathlib import Path
import sys

# parents[1] is the tests/ folder, which holds cocoa_test_utils.py, this
# project's binding to the shared test harness of cosmolike_core.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u


def pytest_configure():
    """Limit BLAS to one thread and set the requested native OpenMP team.

    The shared helper (shared_test_units.freeze.configure_nmodels_threads)
    sets OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and VECLIB_MAXIMUM_THREADS
    to 1, imports the compiled interface with OMP_NUM_THREADS=1, then
    restores the requested count (COCOA_TEST_OMP_THREADS, default 4) and
    hands it to the library with set_omp_threads. allow_missing=True
    returns early when the library is not built, so tests that do not
    need it can still be collected.

    Returns:
      nothing; the process environment and the native thread count change.
    """
    u._cct_freeze.configure_nmodels_threads(u=u, allow_missing=True)
