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
are recomputed at two higher accuracy settings; the FoM change between
successive settings is estimated from the default Fisher matrix plus the
measured noise. The test passes when the estimated change from the higher
to the highest setting is below 1%. CAMB computes every prediction; the
candidate emulator is never evaluated.

A failure means the default settings carry enough numerical noise to move
the forecast by more than 1%. The run directory holds fisher/fom_accuracy.tsv,
the effective settings and the measured and omitted columns: start there.
The default benchmark is cosmic shear; --probe 3x2pt selects the full
3x2pt benchmark.

This file only calls compare_emulator_camb.main(fisher=True), which runs
the shared Fisher routine of cosmolike_core/cocoa_testing.py. Run from
activated Cocoa with two MPI ranks:
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_real/tests/check_fom_convergence.py --mpi
"""

from compare_emulator_camb import main


if __name__ == "__main__":
    main(fisher=True)
