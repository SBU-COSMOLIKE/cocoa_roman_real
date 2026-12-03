"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) measures how tightly the forecast constrains the
dark-energy parameters w0 and wa once the nuisance parameters are
marginalized: FoM = 1/sqrt(det C), where C is the 2x2 (w0, wa) block of
the inverse Fisher matrix. Numerical noise in a derivative of the data
vector looks like extra information and can tighten a forecast
artificially. This test selects derivative settings by estimating how
the marginalized FoMs change between successive refinements.

At ordinary accuracy the test builds one full Fisher matrix with
five-point stencils for the numerical derivatives and analytic
shear-calibration derivatives where available. The relative step for a
nonzero fiducial is 2.5%, subject to prior bounds. Fourth differences
of the same five predictions estimate the
noise of each derivative. Only the derivatives that dominate that noise
are recomputed at three higher accuracy settings; the FoM change between
successive settings is estimated from the default Fisher matrix plus the
measured noise. The test passes when the estimated change from Highest
to Highest+1 is below 1%. CAMB computes every prediction; the
candidate emulator is never evaluated.

A finite miss means at least one target's estimated FoM changed by 1% or
more between the last two settings. The estimate includes the measured
higher-accuracy columns. The remaining columns have unknown contributions.
The run directory holds fisher/fom_accuracy.tsv, the effective settings
and the measured and omitted columns.
The default benchmark is cosmic shear; --probe 3x2pt selects the full
3x2pt benchmark.

This file only calls compare_emulator_camb.main(fisher=True), which runs
the shared Fisher routine of cosmolike_core/shared_test_units/. Run from
activated Cocoa with two MPI ranks:
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_real/tests/check_fom_convergence.py --mpi

Without --ladder the settings are Default, Higher, Highest and
Highest+1. Both benchmarks keep the local radial boost at 4 and raise
the global integration and CAMB controls. An explicit --ladder
radial_then_joint first
isolates the radial refinement before raising the other controls.
Every run reports three FoM targets from the same Fisher matrix: (w0,
wa); (10^9 A_s, Omega_m) with w0 and wa marginalized; and (10^9 A_s,
Omega_m) with w0 = -1 and wa = 0 fixed, which needs a fiducial at
w0 = -1, wa = 0. The run passes only when every target passes.
"""

from compare_emulator_camb import main

# CosmoLike multiplies the global and radial boosts, then rounds up to
# the next power of two. The four stages have 4, 8, 16 and 16 times the
# base number of radial intervals. The optional radial-only measurement
# uses the same eightfold grid as the first joint refinement.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "nonlimber_accuracyboost": 4,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "nonlimber_accuracyboost": 4,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "nonlimber_accuracyboost": 4,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {
    "joint": JOINT_LADDER,
    "radial_then_joint": [
        ({"nonlimber_accuracyboost": 8}, {}),
    ] + JOINT_LADDER,
}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
