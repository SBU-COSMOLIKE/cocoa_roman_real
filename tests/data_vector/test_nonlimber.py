"""Angular projection, non-Limber clustering and lensing checks."""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# The galaxy clustering (gg) spectrum C_l^gg enters the data vector
# through w(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gg chooses how it is computed:
#
#   adopt_limber_gg = 0: below l = 225 the FKEM projection, computed by
#       cosmolike's C_cl_tomo with the split of Fang, Krause, Eifler &
#       MacCrann (arXiv:1911.11947): an FFTLog integral of the linear
#       power spectrum plus, in Limber, what linear theory misses. In
#       Fourier space each band center takes the Limber value plus the
#       non-Limber correction interpolated between integer multipoles.
#   adopt_limber_gg = 1: the Limber approximation at every multipole.
#
# This project's default is adopt_limber_gg: 0 (non-Limber). The
# lens galaxy redshift distributions are narrow, so the Limber
# approximation fails at low l for the clustering auto spectra; this
# test measures by how much.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process: the default, the other setting, the default again, and
# computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 a Limber model would
# score against a data set generated with non-Limber clustering. It
# prints the total and the contribution of each lens bin (the bin's own
# block of delta, cross-covariance with other bins ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the clustering cache notices the change (a stale cache gives
#      zero);
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal between the two
#      evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default evaluation reproduces the frozen reference chi2
#      (checked last, so a stale snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    measured=8.664060548,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The galaxy-galaxy lensing (ggl) spectrum C_l^gs enters the data vector
# through gamma_t(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gs chooses how it is computed:
#
#   adopt_limber_gs = 0 (the default): below l = 225 the FKEM
#       projection, computed by cosmolike's C_gs_tomo with the split of
#       Fang, Krause, Eifler & MacCrann (arXiv:1911.11947): an FFTLog
#       integral of the linear power spectrum plus, in Limber, what
#       linear theory misses. In Fourier space each band center takes
#       the Limber value plus the non-Limber correction interpolated
#       between integer multipoles.
#   adopt_limber_gs = 1: the Limber approximation at every multipole.
#
# The Limber approximation fails at low l for the lens-source pairs
# whose kernels overlap in redshift (lens bin = source bin, or the
# source bin in front of the lens bin, where the signal is the intrinsic
# alignment of the sources times the lens density); this project defaults
# to the FKEM projection. This test measures how much the predicted
# galaxy-galaxy lensing changes when Limber is used at every multipole.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process: non-Limber, Limber, non-Limber again, and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 the Limber model
# would score against a data set generated with non-Limber ggl. It prints
# the total and the contribution of each lens-source pair (the pair's own
# block of delta, cross-covariance with other pairs ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the ggl cache notices the change (a stale cache gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default (non-Limber) evaluation reproduces the frozen
#      reference chi2 (checked last, so a stale snapshot cannot hide
#      checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    measured=0.4581598049,
    default=0,
)


# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# The likelihood yaml key nonlimber_lowrank_gg picks the engine behind
# the non-Limber galaxy clustering C_l^gg (active when
# adopt_limber_gg: 0):
#
#   nonlimber_lowrank_gg: 0 - FKEM (Fang, Krause, Eifler & MacCrann,
#       arXiv:1911.11947): an FFTLog integral of the separable linear
#       spectrum plus, in Limber, what linear theory misses. The
#       default of every project.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog, so the density-density term needs no Limber hand-off
#       at any multipole. Built for thin spectroscopic lens bins; on
#       this project's wide bins it is a consistency check.
#
# The two engines differ in their treatment of nonlinear density power
# and the SVD rank truncation. The test checks their prediction distance
# at the frozen fiducial and reports the time of each evaluation.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process (FKEM, SVD, FKEM again) and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(FKEM) - dv(SVD),
#
# with C^-1 the masked inverse covariance. It also reports each
# engine's steady-state evaluation time (informational).
#
# Assertions (the shared factory's five checks):
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C
#      code and the clustering cache notices the change;
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal;
#   3. switching back to FKEM reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 10%: a change in either non-Limber
#      engine, the kernels, or the covariance shows up here;
#   5. the FKEM default reproduces the frozen reference chi2 (checked
#      last, so a stale snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# At the frozen fiducial, ordinary FKEM uses cap 225 and rank-5 SVD uses
# cap 200. nonlimber_lowrank_reference.json identifies the vectors and
# precision for this comparison and a control with both engines capped at 200.
DCHI2_MEASURED = 0.000688289910247364

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (core defaults 0.002 for gg and 0.01 for gs; 0 = no early
# exit). This project's likelihood keys nonlimber_tolerance_gg and
# nonlimber_tolerance_gs are 0: production runs to cap 225 with the
# early exit disabled. Tests 2-4 and 8 enable the core defaults. The
# shared factory (cosmolike_core/shared_test_units/projection_suites.py,
# nonlimber_tolerance_suite) documents the checks. On example2:
#
#     This project's 3x2pt data vector is in real space: w(theta)
#     (and gamma_t where adopt_limber_gs = 0) runs the non-Limber
#     path with the early exit, so tests 3 and 4 measure what the
#     tolerance does here.
#
# The whitened fourth difference of five evaluations is measured with
# cosmolike_notebook_utils.fisher.get_stencil_noise, using h = 0.025 for
# w0, wa and roman_B1_8. This statistic includes smooth fourth-order
# curvature as well as possible numerical noise.
#
# The FKEM/SVD comparison sets both the clustering and galaxy-shear caps
# to the same requested value, 150 or 200, for each engine. Otherwise a
# changed galaxy-shear cap can contaminate the clustering-engine comparison.
# The production state is restored after the measurements. At h = 0.025,
# the w0 fourth-difference statistic reaches 0.00305 at cap 225. Halving
# h gives 0.00110 at caps 150, 200 and 225, and quartering it gives
# 0.00112 at cap 225. The 0.0035 absolute bound covers the combined
# curvature and numerical contribution at the tested h; the separate
# 10% cap-to-cap guard still checks for a hand-off jump.
# Passing these diagnostics does not by itself establish Fisher convergence
# with respect to endpoint, sampling density or step size.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

# The fiducial core-default versus zero-tolerance change uses the same
# 0.1 covariance-distance guard as the other real-space projects.
# The module docstring explains what this diagnostic does and does not test.
TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="example2",
    bias_parameter="roman_B1_8",
    expected_defaults=(0.0, 0.0),
    expected_lmax_nonlimber=225,
    change_bound=0.1,
    noise_bound=0.0035,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.1,
)


# Unit test: the UV-fraction scale cut of w(theta) (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each galaxy clustering
# spectrum C_l into the part sourced by modes below a cut k_max/D(z)
# (the IR part) and the rest (the UV part), projects both with the
# bin-averaged Legendre kernel of w(theta), and keeps an angular bin
# while the UV fraction |w_UV|/(|w_UV| + |w_IR|) stays below alpha =
# 0.05. k_max is quoted at z = 0 in h/Mpc, and D is the linear growth
# factor with D(0) = 1. Scanning from the largest angle down, the kept
# bins of a lens bin are a suffix in theta; its smallest angle is
# theta_min(k_max).
#
# The checks (the shared factory w_gg_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 3x2pt
# fiducial, run on each clustering projection the cut can follow: Limber
# at every multipole, the FKEM non-Limber split and the low-rank (SVD)
# non-Limber engine:
#   1. window off, the scale-cut driver against w_gg_tomo: bit for bit
#      on the Limber path, within a stated tolerance on the non-Limber
#      engines (the driver has no early exit there);
#   2. w_IR + w_UV = w;
#   3. on the Limber path, w_IR agrees with a reference summed from the
#      exact Limber C_l at every integer multipole;
#   4. at k_max = 20 h/Mpc the UV fraction is below alpha in every bin;
#   5. theta_min does not increase with k_max, and the kept bins form
#      nested suffixes in theta;
# and the next ordinary evaluation after the cut gives the data vector
# of before bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_nonlimber.py::TestWggScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestWggScaleCut = u.w_gg_scale_cut_suite(
    u,
    name="TestWggScaleCut",
    example="example2",
)


if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        import cosmolike_roman_real_interface as ci
        from shared_test_units.nonlimber_bias import BiasStudy, plot_windows

        # The eight quadratic biases join the 33 sampled coordinates of the
        # joint CPL example. Derivatives use the measured higher settings.
        study = BiasStudy(
            likelihood="roman_real.combo_3x2pt",
            survey_name="Roman real",
            linear_names=tuple(f"roman_B1_{i}" for i in range(1, 9)),
            bias_names=tuple(f"roman_B2_{i}" for i in range(1, 9)),
            dimension=41,
            sampled_cpl=True,
            amplitude=2.1,
            cap=225,
            radial=4,
            fisher_integration=1,
            sizes_getter="compute_data_vector_3x2pt_real_sizes",
            fisher_camb={
                "AccuracyBoost": 2.,
                "k_per_logint": 50,
                "kmax": 10,
                "lens_potential_accuracy": 1.,
            },
        )
        study.main(u=u, ci=ci, argv=sys.argv[1:], windows_stage=study.windows_stage,
                   plot_windows=plot_windows)
    else:
        unittest.main(verbosity=2)
