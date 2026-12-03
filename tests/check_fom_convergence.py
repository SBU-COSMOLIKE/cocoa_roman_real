"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) measures how tightly the forecast constrains the
dark-energy parameters w0 and wa once the nuisance parameters are
marginalized: FoM = 1/sqrt(det C), where C is the 2x2 (w0, wa) block of
the inverse Fisher matrix. Numerical noise in a derivative of the data
vector looks like extra information and can tighten a forecast
artificially. This test asks whether the default accuracy settings are
converged for the FoM.

The test computes every derivative once at the default settings, with
five-point stencils and a fixed 2.5% relative step for nonzero fiducial
values. Fourth differences of the same five predictions estimate the
noise of each derivative. Only the derivatives that dominate that noise
are recomputed at three higher accuracy settings; the FoM change between
successive settings is estimated from the default Fisher matrix plus the
measured noise. The test passes when the estimated change from Highest
to Highest+1 is below 1%. CAMB computes every prediction; the
candidate emulator is never evaluated.

A failure means the default settings carry enough numerical noise to move
the forecast by more than 1%. The run directory holds fisher/fom_accuracy.tsv,
the effective settings and the measured and omitted columns: start there.
The default benchmark is cosmic shear; --probe 3x2pt selects the full
3x2pt benchmark.

This file only calls compare_emulator_camb.main(fisher=True), which runs
the shared Fisher routine of cosmolike_core/shared_test_units/. Run from
activated Cocoa with two MPI ranks:
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_real/tests/check_fom_convergence.py --mpi

Without --ladder the settings are Default, Higher, Highest and
Highest+1, and the check compares Highest with Highest+1. --ladder
joint (cosmic shear) or radial_then_joint (probes with galaxy
clustering) runs a joint accuracy ladder instead (LADDERS below).
Every run reports three FoM targets from the same Fisher matrix: (w0,
wa); (10^9 A_s, Omega_m) with w0 and wa marginalized; and (10^9 A_s,
Omega_m) with w0 = -1 and wa = 0 fixed, which needs a fiducial at
w0 = -1, wa = 0. The run passes only when every target passes.
"""

from compare_emulator_camb import main

# Joint accuracy ladders for --ladder, the same as those of DES Y6
# (projects/des_y6/tests/check_fom_convergence.py). Each rung is a pair
# of control dictionaries, CosmoLike then CAMB, applied to the ordinary
# settings of the YAML; the last two rungs decide the pass. "joint"
# raises every control together (cosmic shear); "radial_then_joint"
# first raises only the non-Limber radial grid (rungs 1-2), then climbs
# "joint" (rungs 3-5), for probes with galaxy clustering.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 1,
            "nonlimber_accuracyboost": 16,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 2,
            "nonlimber_accuracyboost": 32,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 3,
            "nonlimber_accuracyboost": 64,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {
    "joint": JOINT_LADDER,
    "radial_then_joint": [
        ({"nonlimber_accuracyboost": 16}, {}),
        ({"nonlimber_accuracyboost": 32}, {}),
    ] + JOINT_LADDER,
}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
