"""Scan nonlimber_accuracyboost on the N-random-models points.

nonlimber_accuracyboost sets the density of the radial chi grid of the
non-Limber spectra: NL_Nchi = 511 m + 1 nodes, with m = accuracyboost x
nonlimber_accuracyboost rounded up to a power of two (cosmolike
set_nl_nchi). This project passes its own ladder to BoostScan below: the
candidates 1, 2, 4 and 8, the reference 16 and the finer reference 32. At
the example's accuracyboost 1, m equals the boost. The six settings differ
only in that key, at the example's MCMC settings, and are scored with
delta chi2 = (d - d_ref)^T C^-1 (d - d_ref). Times are reported, never
used to select.

--bank focused (25 focused N-models points) chooses the MCMC setting with
a strict test. The finer reference must stay below delta chi2 0.2 from the
reference at every point, or the scan stops. The setting is the first
candidate with delta chi2 < 0.2 at every point; if none passes, the scan
selects nothing.

--bank broad (50 broad points) chooses the postprocessing setting. The
eligible candidates are those at least as large as the MCMC setting of the
focused record (the example's own value when that record is absent).
  - A point is stable when the finer reference lies below delta chi2 0.02
    from the reference. The record lists the other points; a test run also
    writes them to its broad_warnings/nonlimber_boost_broad.json.
  - The setting is the first eligible candidate with delta chi2 < 0.2 at
    every stable point.
  - If none passes, it is the eligible candidate with the smallest median
    delta chi2 over the stable points (the earlier one on a tie).
  - If no point is stable, it is the first eligible candidate.
The cutoff 0.02 lies just below 0.2/9 (BROAD_STABILITY_LIMIT in
shared_test_units/common.py): with a grid error proportional to 1/m, the
squared shift of m = 8 against m = 32 is nine times that of m = 16 against
m = 32. In both banks, a finer-reference distance that is not finite or is
negative stops the scan.

Outputs: the records in --output-dir and the references 16 and 32 in the
reference store (--recompute-references computes them again).
--apply-selection RECORD --yamls DIR writes the MCMC setting into the
working copies of a test run. Rules and results: the radial grid density
section of tests/data_vector/README.md.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/roman_real/tests/data_vector/nonlimber_boost_scan.py \\
        --bank focused --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/roman_real/tests/data_vector/nonlimber_boost_scan.py \\
        --mpi --bank broad
"""


import os

# Set thread controls before the project harness imports compiled libraries.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nonlimber_settings_scan as scan

# Other survey scripts import these helpers from this file. Keeping the
# names here lets those scripts use the same settings as this command.
from shared_test_units.nonlimber_scans import (
    FINER_BANKS,
    BOOST_RECORDED_KEYS as RECORDED_KEYS,
    BOOST_RECORD_NAMES as RECORD_NAMES,
    MCMC_PREFIX,
    BoostScan,
)


# The radial ladder of this project. The shared default stops at the
# candidate 4, with the reference 8 and the finer reference 16.
_driver = BoostScan(
    scan=scan,
    project_name="roman_real",
    source_file=__file__,
    module_doc=__doc__,
    candidates=(1.0, 2.0, 4.0, 8.0),
    reference=16.0,
    finer=32.0,
)
# The same ladder under the module names of the shared defaults.
CANDIDATES = _driver.candidates
REFERENCE = _driver.reference
FINER = _driver.finer
# These method names expose the configured scan to project tests and plots.
vector_at = _driver.vector_at
check_leftover_state = _driver.check_leftover_state
scan_point = _driver.scan_point
select_boost = _driver.select_boost
apply_selection = _driver.apply_selection
mcmc_lower_bound = _driver.mcmc_lower_bound
reference_key = _driver.reference_key
write_record = _driver.write_record
summarize = _driver.summarize
dry_run = _driver.dry_run
main = _driver.main


if __name__ == "__main__":
    sys.exit(main())
