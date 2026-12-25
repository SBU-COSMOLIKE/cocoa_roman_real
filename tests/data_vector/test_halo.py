"""Unit test: the halo model (cosmolike halo.c) through its Python bindings.

halo.c computes the halo mass function and bias (Tinker et al. 2010),
concentrations (Bhattacharya et al. 2013), NFW profiles, the HOD integrals
and the spectra p_gm and p_gg; cosmolike/halo_model/halo_wrapper.cpp exposes each under
its halo.c name. Units are halo.c code units (k in (c/H0)^-1, spectra in
(c/H0)^3, masses in M_sun/h). On the frozen cosmic-shear fiducial with the
pinned HOD parameters:
  1. TestFrozenReferences: every probe reproduces frozen/halo_reference.json;
  2. TestPhysicsInvariants: published fits, normalizations, limits, bounds;
  3. TestCacheConsistency: a change is seen and undoing it is bitwise exact;
  4. TestDeterminism: the same bits on repeated calls and 1, 4, 8 threads.
Probes in HEAD_DEFECTS (empty) would abort the process and are xfail. Five
slow tests run only with COCOA_HALO_SLOW=1: the variance integral
(test_sigma2_matches_python_integral), the two-halo limits of the spectrum
tables (test_p_gm_two_halo_limit, test_p_gg_two_halo_limit) and the frozen
spectrum checks test_matches_frozen[p_gm] and [p_gg] (slow through
SLOW_PROBES).

To run (from the Cocoa/ folder, start_cocoa.sh sourced):

    python -m pytest ./projects/roman_real/tests/data_vector/test_halo.py
    COCOA_HALO_SLOW=1 python -m pytest ./projects/roman_real/tests/data_vector/test_halo.py

The frozen values come from
generate_frozen_reference.py --halo; until that file exists the frozen tests
skip.
"""

import functools
import json
import math
import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

import numpy as np
import pytest

# The harness stays in the parent tests/ folder. Add it explicitly so
# direct execution and worker processes resolve this project's stored inputs.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u

# =============================================================================
# CONFIGURATION
# =============================================================================

# The configuration the halo quantities are evaluated on: the frozen
# cosmic-shear example (its likelihood also reads the lens n(z), which
# the HOD integrals need). test_scale_cut_diagnostics.py builds the
# same configuration in-process, so the two modules can share one
# pytest process: cosmolike aborts when a configuration of different
# data-vector dimensions initializes after another (cocoa_test_utils).
EXAMPLE = "example1"
TATT = True

# The ground truth written by generate_frozen_reference.py --halo.
HALO_REFERENCE_FILE = os.path.join(u.FROZEN_DIR, "halo_reference.json")

# The variance integral and the spectrum tables are slow (see the module
# docstring).
# skipif evaluates its condition once, at import.
RUN_SLOW = "1" == os.environ.get("COCOA_HALO_SLOW", "0")
slow = pytest.mark.skipif(
    not RUN_SLOW,
    reason="slow halo-model spectrum table; set COCOA_HALO_SLOW=1 to run",
)

# Constants of halo.c and structs.c the independent recomputations
# below need (mirrored: the C code has no binding for them).
DELTA_C = 1.686         # halo_shared.h delta_c: linear collapse threshold
TINKER_DELTA = 200.0    # halo_shared.h Delta: halo overdensity / mean density
HALO_M_MIN = 1.0e4      # structs.c limits.halo_m[RANGE_MIN] in M_sun/h
HALO_M_MAX = 1.0e17     # structs.c limits.halo_m_max in M_sun/h
COVERH0 = 2997.92458    # structs.c cosmology.coverH0 = c/H0 in Mpc/h
RHO_CRIT = 7.4775e+21   # structs.c cosmology.rho_crit (c/H0 units)
SIGMA2_N_M = 1024       # structs.c Ntable.N_M: the sigma2 ln M table nodes

# ---- the HOD parameters the tests pin ---------------------------------------

# HOD of each lens bin, {lg M_min, sigma_lgM, lg M_1, lg M_0, alpha,
# f_c}: the Coupon et al. (2012, 1107.0616, Table B.1) fits for all
# galaxies with M_g - 5 log h < -21.8 that halo.c set_HOD hard-codes,
# one row per redshift slice (0.2-0.4, ..., 1.0-1.2), copied here so
# no test depends on set_HOD or on struct defaults. Lens bins 0-4 get
# rows 0-4; every later bin repeats row 4. Every lens bin must be
# set: halo.c aborts on a bin whose lg M_min is outside
# [10, 16], and its ngal/bgal tables cover all bins at once.
HOD_COUPON_2012 = (
    (
        13.17,
        0.39,
        14.53,
        11.09,
        1.27,
        1.00,
    ),
    (
        13.18,
        0.30,
        14.47,
        10.93,
        1.36,
        1.00,
    ),
    (
        12.96,
        0.38,
        14.10,
        12.47,
        1.28,
        1.00,
    ),
    (
        12.80,
        0.33,
        13.94,
        12.15,
        1.52,
        1.00,
    ),
    (
        12.62,
        0.30,
        13.79,
        8.67,
        1.50,
        1.00,
    ),
)

# Galaxy concentration factor f_g of every bin (galaxy profile
# concentration = f_g x halo concentration); 1 = the galaxies trace the
# dark matter. set_HOD does not set it.
GALAXY_CONCENTRATION_FACTOR = 1.0

# ---- probe grids ------------------------------------------------------------
# np.logspace(p, q, n) = n points from 10^p to 10^q, uniform in log

NU_GRID = np.logspace(
    -1.0,
    np.log10(5.0),
    16,
)  # peak heights nu
TINKER_A = (
    0.2,
    0.5,
    0.9,
)      # 0.2 < 0.25 exercises fnu's z <= 3 freeze
# Scale factors of the Eq. 7 normalization check (0.2 < 0.25 again).
TINKER_NORM_A = (
    0.2,
    0.25,
    0.4,
    0.7,
    0.99,
)
HB1NU_A = 0.5                   # the Delta = 200 bias fit does not evolve
CONC_M = np.logspace(
    8.0,
    16.0,
    9,
)             # M_sun/h
CONC_A = (
    1.0,
    0.7,
    0.4,
)                 # scale factor a
DLOGNU_M = np.logspace(
    7.0,
    16.0,
    40,
)          # M_sun/h
# Scale factors of the frozen bias_norm probe. halo.c bias_norm stops
# the run for a below a_min_pk (grid comment below). bias_norm_probe_a
# therefore raises the first value, 0.05, to a_min_pk when a_min_pk is
# larger: 0.0625 = 1/(1 + 15) with the frozen pk_zmax_camb: 15. The
# other 39 values stay as listed.
BIAS_NORM_A = np.linspace(
    0.05,
    0.9995,
    40,
)
# The bias_norm table grid (halo.c bias_norm): Ntable.N_a nodes,
# uniform in a over [limits.a_min, 0.9999999], both ends included.
# compute_n_a (redshift_spline_interface.cpp) sets N_a from the 256
# baseline nodes:
#   - accuracyboost above 1 multiplies the 255 intervals by the boost
#     rounded up to a power of two, at most 16;
#   - accuracyboost at or below 1 keeps ceil(256 accuracyboost) nodes;
#   - lensing_efficiency_refinement multiplies the intervals once more.
# The cb variance, and so the table, covers only a >= a_min_pk =
# max(limits.a_min, 1/(1 + z_max)), with z_max the last redshift of the
# installed linear power table (build_halo_state reads it). When
# a_min_pk lies between two nodes, halo.c computes the row of the node
# just below a_min_pk at a_min_pk itself. The first cell then runs from
# a_min_pk to the next node and is shorter than the others.
BIAS_NORM_A_MIN = 1.0/41.0     # structs.c limits.a_min (z = 40)
BIAS_NORM_A_END = 0.9999999    # halo.c bias_norm last node
BIAS_NORM_N_A_BASE = 256       # structs.c Ntable.N_a
# Nodes test_bias_norm_is_tinker_integral reads, as fractions of the
# node range (node index round(f (N_a - 1))); bias_norm_nodes drops
# the nodes below a_min_pk.
BIAS_NORM_NODE_FRAC = (
    0.0,
    0.1,
    0.25,
    0.5,
    0.75,
    0.9,
    1.0,
)
U_NFW_C = (3.0, 8.0)
U_NFW_M = (1.0e11, 1.0e14)                     # M_sun/h
U_NFW_K = np.logspace(
    0.0,
    5.0,
    6,
)             # 3.3e-4 to 33 h/Mpc
U_NFW_A = 0.7                   # unused by the NFW form (halo.c signature)
# u_nfw_c against the closed form evaluated with scipy's Si and Ci
# (nfw_u_reference): concentrations across the halo range and x = k r_s
# from the k -> 0 plateau through the ringing, on both sides of the
# switch at (1 + c) x = 50 from the f, G table to their asymptotic series.
U_NFW_REF_C = (
    0.1,
    0.5,
    2.0,
    5.0,
    12.0,
    40.0,
)
U_NFW_REF_X = (
    1.0e-6,
    1.0e-2,
    0.3,
    1.0,
    3.0,
    20.0,
    60.0,
    1.0e3,
)
U_NFW_REF_M = 1.0e13           # M_sun/h (u depends on m only through r_s)
HOD_TEST_BINS = (0, 1)          # lens bins probed (mean z 0.32 and 0.55)
HOD_A_FACTORS = np.linspace(
    0.98,
    1.02,
    8,
)     # times 1/(1 + <z>_bin)
PK_K = np.logspace(
    -1.0,
    6.0,
    20,
)              # 3.3e-5 to 330 h/Mpc
PK_A = (
    0.1,
    0.2,
    0.3,
    0.45,
    0.6,
    0.75,
    0.9,
    0.99,
)

# ---- known defects of halo.c ------------------------------------------------

# Probes the build cannot evaluate. They are never called
# (xfail(run=False)) and never frozen; a fix that unblocks one
# deletes its entry here and regenerates the frozen file (--halo).
HEAD_DEFECTS = {}

# Probes whose table build is slow (module docstring).
SLOW_PROBES = ("p_gm", "p_gg")

# ---- tolerances -------------------------------------------------------------

# Frozen references: the implementation is unchanged since the freeze,
# so only libm/compiler rounding (~1e-15 relative) may differ.
FROZEN_RTOL = 1.0e-12
# A change of implementation enters its measured, justified bound per
# probe here, together with the change.
FROZEN_RTOL_BY_PROBE = {}

# Closed-form fits re-evaluated in numpy: pow/exp differ by a few ulp.
TINKER_RTOL = 1.0e-12
# fnu carries alpha(z) from halo.c's table: exact at 140 nodes, cubic-
# upsampled to 4096 nodes in a, read linearly; measured in numpy to
# 4.9e-8 at most, set by the linear read.
FNU_RTOL = 2.0e-7
CONC_RTOL = 1.0e-12

# u_nfw_c at k -> 0: u = 1 - k^2 <r^2>/6 + ..., <r^2> < r_Delta^2 <=
# (2.5 Mpc/h)^2 for m <= 1e15 M_sun/h; at U_NFW_K0 (3.3e-4 h/Mpc) the
# deviation is below 2e-7.
U_NFW_K0 = 1.0          # (c/H0)^-1
U_NFW_K0_ATOL = 1.0e-6
# |u| <= 1 is exact for a positive density; allow the rounding of the
# Si/Ci differences at small k r.
U_NFW_BOUND_ATOL = 1.0e-12

# A correct d ln nu/d ln M matches a central difference of the same
# sigma2 table (step DLOGNU_FD_STEP) to well under 1%; a lost factor
# (e.g. the 1/2 of ln sigma) would be >= 50%.
DLOGNU_RTOL = 1.0e-2
# ln M step of the reference central difference: two sigma2 table cells
# (0.025 in ln M) on either side.
DLOGNU_FD_STEP = 0.05
# Masses whose +-DLOGNU_FD_STEP stencil stays inside the sigma2 table
# [HALO_M_MIN, HALO_M_MAX] for both halo.c and the reference here.
DLOGNU_TEST_M = np.logspace(
    8.0,
    15.0,
    15,
)

# sigma2 vs an independent numpy integral of the same p_lin (dense
# trapezoid in ln x; 2e6 and 4e6 nodes agree). The masses sit on the
# table's own ln M nodes, so the table read is exact and only the
# FFTLog calculation of the table is tested.
SIGMA2_REF_RTOL = 2.0e-5
SIGMA2_REF_NODES = (
    0,
    128,
    256,
    384,
    512,
    640,
    768,
    896,
    1023,
)
SIGMA2_REF_NX = 2_000_001

# bias_norm at its own table nodes vs the numpy integral. numpy's
# leggauss rules are exact to rounding and converged here (1000 vs
# 2000 nodes agree to 1e-11). halo.c integrates with GSL's tabulated
# 128-node rule at
# hdi = 0, converged to 3e-15, but its f(nu) carries alpha(z) from the
# alpha table (FNU_RTOL) while the numpy side computes alpha exactly;
# a wrong fit or bound would be >= 1e-3.
BIAS_NORM_GL_NODES = 2000
BIAS_NORM_QUAD_RTOL = FNU_RTOL
# bias_norm table vs the numpy integral between nodes: linear
# interpolation over da ~ 4e-3 of a smooth function, error
# ~ da^2/8 |f''/f| ~ 1e-5. The shorter first cell, from a_min_pk to
# the next node, is checked against the same bound.
BIAS_NORM_INTERP_RTOL = 1.0e-4
# Off-node test points, below the pinned last table cell.
BIAS_NORM_INTERP_A = np.linspace(
    0.3,
    0.98,
    12,
)
# Queries past the table's last node (0.9999999): constant extrapolation
# returns the endpoint value itself.
BIAS_NORM_PINNED_A = (0.99999995, 0.999999999)
# int b f dnu = 1 over all nu (Tinker et al. 2010 Eq. 7, which sets
# alpha). Even at the 1e4 M_sun/h lower boundary, the small-nu tail
# remains outside the tabulated range. Its integrand is positive,
# so the finite-range bias integral stays below one.
BIAS_NORM_TODAY_A = 0.99
BIAS_NORM_TODAY_RANGE = (0.6, 1.0)

# ngal in (h/Mpc)^3: halos above ~1e13 M_sun/h at z < 1 have abundances
# 1e-6 to 1e-3 (h/Mpc)^3; the bracket catches only unit or
# normalization errors (coverH0^3 ~ 3e10).
NGAL_BRACKET_H3 = (1.0e-7, 1.0e-2)
# Linear bias of red galaxies in >~1e13 M_sun/h halos at z < 1.
BGAL_RANGE = (1.0, 5.0)
# ngal and bgal tables against hod_reference (composite Gauss-Legendre
# in ln M, HOD_REF_PANEL wide panels of HOD_REF_NODES nodes). Measured:
# the tables' linear read in a leaves up to 1.4e-5 against the direct
# integral, the 128-node rule 5e-7.
HOD_TABLE_RTOL = 5.0e-5
HOD_REF_PANEL = 0.25
HOD_REF_NODES = 16

# Large-scale limits: at the linear P(k) peak (k = 0.01-0.02 h/Mpc) the
# 1-halo term (~<M>/rho_m, a few 1e2 (Mpc/h)^3) is a few percent of the
# 2-halo term (~1e4 (Mpc/h)^3).
P_2H_K_HMPC = (0.01, 0.02)
P_2H_A = (
    0.5,
    0.8,
    0.99,
)
P_2H_RTOL = 0.1
# Measured against mpmath at 3000 random (c, k, m), c in
# [0.05, 100]: error <= 6.1e-7 relative, largest at c < 0.1 where
# m(c) ~ c^2/2 amplifies the table's error; below |u| = 1e-3 the error
# stays under 2e-11 absolute.
U_NFW_REF_RTOL = 2.0e-6
U_NFW_REF_ATOL = 1.0e-10

# Cache checks: an omegam step of 0.02 moves sigma(M) at the percent
# level; a relative change below the floor means the table was not rebuilt.
OMEGAM_STEP = 0.02
HOD_LGMMIN_STEP = 0.1
CACHE_CHANGE_FLOOR = 1.0e-6

# Thread counts of the determinism check (the default is 4).
DETERMINISM_THREADS = (1, int(os.environ.get("OMP_NUM_THREADS", "8")))

# =============================================================================
# PUBLISHED FITS, RECOMPUTED IN NUMPY
# =============================================================================
def tinker_bias(nu):
    """Tinker et al. 2010 halo bias, Eq. 6 with the Table 2 coefficients.

    b(nu) = 1 - A nu^a/(nu^a + delta_c^a) + B nu^b + C nu^c, with
    y = log10(Delta):
      A = 1 + 0.24 y exp(-(4/y)^4),  a = 0.44 y - 0.88
      B = 0.183,                     b = 1.5
      C = 0.019 + 0.107 y + 0.19 exp(-(4/y)^4),  c = 2.4

    Arguments:
      nu = peak height(s), float or numpy array.

    Returns:
      b(nu), same shape as nu.
    """
    y = np.log10(TINKER_DELTA)
    big_a = 1.0 + 0.24*y*np.exp(-(4.0/y)**4)
    small_a = 0.44*y - 0.88
    big_c = 0.019 + 0.107*y + 0.19*np.exp(-(4.0/y)**4)
    return (1.0 - big_a*nu**small_a/(nu**small_a + DELTA_C**small_a)
            + 0.183*nu**1.5 + big_c*nu**2.4)


def nfw_u_reference(
    c,  # NFW halo concentration
    x,  # wavenumber times the halo scale radius
):
    """The truncated-NFW transform (astro-ph/0206508 Eq. 81) with
    scipy's sine and cosine integrals, independent of the f, G table
    halo.c reads:

      u = {sin x [Si(xu) - Si(x)] - sin(c x)/xu
           + cos x [Ci(xu) - Ci(x)]} / m(c),
      xu = (1 + c) x,  m(c) = ln(1 + c) - c/(1 + c).

    Arguments:
      c = concentration.
      x = k r_s.

    Returns:
      u(c, x).
    """
    from scipy.special import sici
    xu = (1.0 + c)*x
    si_u, ci_u = sici(xu)
    si_x, ci_x = sici(x)
    num = (np.sin(x)*(si_u - si_x) - np.sin(c*x)/xu
           + np.cos(x)*(ci_u - ci_x))
    return num/(np.log1p(c) - c/(1.0 + c))


def tinker_shape(
    nu,  # halo peak height, scalar or array
    a,  # scale factor
):
    """Tinker et al. 2010 multiplicity function f(nu) with alpha = 1.

    [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2), with the
    Delta = 200 parameters of Table 4 (beta0 = 0.589, gamma0 = 0.864,
    phi0 = -0.729, eta0 = -0.243) evolving as beta0 (1+z)^0.20,
    phi0 (1+z)^-0.08, eta0 (1+z)^0.27, gamma0 (1+z)^-0.01; the evolution
    is frozen at z = 3, the edge of the fitted range (discussion after
    Eq. 12).

    Arguments:
      nu = peak height(s), float or numpy array.
      a  = scale factor.

    Returns:
      the alpha = 1 shape, same shape as nu.
    """
    onepz = 1.0/max(a, 0.25)   # 1 + z, capped at z = 3
    beta = 0.589*onepz**0.20
    phi = -0.729*onepz**-0.08
    eta = -0.243*onepz**0.27
    gamma = 0.864*onepz**-0.01
    return ((1.0 + (beta*nu)**(-2.0*phi))*nu**(2.0*eta)
            * np.exp(-gamma*nu*nu/2.0))


@functools.lru_cache(maxsize=None)
def tinker_alpha(a):
    """alpha(z) of Tinker et al. 2010: the normalization for which matter
    is unbiased with respect to itself, int_0^inf b(nu) f(nu) dnu = 1
    (Eq. 7), at every z (frozen at z = 3 with the shape).

    The functools.lru_cache decorator stores each result by its argument,
    so a repeated call with the same a returns the stored value instead
    of integrating again.

    Trapezoid in s = ln nu (dnu = nu ds) over [-120, 4] with step 0.02:
    the integrand decays at both ends, so the rule converges fast
    (1e-12; the Table 4 value alpha = 0.368 at z = 0 comes out 0.36841).

    Arguments:
      a = scale factor.

    Returns:
      alpha at a.
    """
    ds = 0.02
    s = np.arange(
        -120.0,
        4.0 + 0.5*ds,
        ds,
    )
    nu = np.exp(s)
    g = tinker_bias(nu)*tinker_shape(nu, a)*nu
    return 1.0/(ds*(g.sum() - 0.5*(g[0] + g[-1])))


def bias_norm_integral(
    ci,  # compiled Roman CosmoLike interface
    a,  # scale factor
):
    """bias_norm(a) = int b(nu) f(nu) dnu between nu(M_min) and nu(M_max),
    recomputed in numpy from the published fits and sigma_cb(M,a)
    (BIAS_NORM_GL_NODES Gauss-Legendre nodes in nu). sigma falls with M,
    so M_min gives the small nu and M_max the large one.

    Arguments:
      ci = the cosmolike interface module (sigma2, growfac).
      a  = scale factor.

    Returns:
      the integral at a.
    """
    x, w = np.polynomial.legendre.leggauss(BIAS_NORM_GL_NODES)
    nu_lo = DELTA_C/np.sqrt(ci.sigma2(
        M=HALO_M_MIN,
        a=a,
        field=1,
    ))
    nu_hi = DELTA_C/np.sqrt(ci.sigma2(
        M=HALO_M_MAX,
        a=a,
        field=1,
    ))
    # map the Legendre nodes from [-1, 1] onto [nu_lo, nu_hi]
    half = 0.5*(nu_hi - nu_lo)
    nu = half*x + 0.5*(nu_hi + nu_lo)
    return half*np.sum(w*tinker_bias(nu)*tinker_multiplicity(nu, a))


def hod_reference(
    ci,  # compiled Roman CosmoLike interface
    ni,  # lens-bin index
    a,  # scale factor
    omega_cb,  # present-day cold dark matter and baryon density fraction
):
    """ngal and bgal of lens bin ni at a, integrated in numpy: composite
    Gauss-Legendre in ln M (panels HOD_REF_PANEL wide, HOD_REF_NODES
    nodes each) over [ln 10^(lg M_min - 2), ln M_max], with the
    compiled sigma2, dlognudlogm, fnu and hb1nu and the HOD of
    HOD_COUPON_2012 written out:

      ngal = int dlnM (rho_cb/M) nu f(nu) dlnnu/dlnM [f_c N_c + N_s]
      bgal = int dlnM (...) b(nu) / ngal

    N_c = [1 + erf((lg M - lg M_min)/sigma_lgM)]/2, N_s = N_c
    ((M - M_0)/M_1)^alpha above M_0 (1e-15 at or below, as halo.c).

    Arguments:
      ci       = the cosmolike interface module.
      ni       = lens bin.
      a        = scale factor.
      omega_cb = Omega_cb = Omega_m - Omega_nu of the fixture point (the HOD counts halos
                 of the cold dark matter + baryon density rho_cb = RHO_CRIT Omega_cb).

    Returns:
      (ngal in (c/H0)^-3, bgal).
    """
    from scipy.special import erf
    (
        lgmmin,
        sig,
        lgm1,
        lgm0,
        alpha,
        fc,
    ) = hod_of_bin(ni)
    lo, hi = np.log(10.0)*(lgmmin - 2.0), np.log(HALO_M_MAX)
    edges = np.linspace(
        lo,
        hi,
        int(np.ceil((hi - lo)/HOD_REF_PANEL)) + 1,
    )
    t, w = np.polynomial.legendre.leggauss(HOD_REF_NODES)
    half = 0.5*np.diff(edges)
    lnm = (half[:, None]*t[None, :] + (edges[:-1] + half)[:, None]).ravel()
    wq = (half[:, None]*w[None, :]).ravel()
    m = np.exp(lnm)
    rhom = RHO_CRIT*omega_cb
    nu = np.array([DELTA_C/np.sqrt(ci.sigma2(
        M=float(x),
        a=a,
        field=1,
    )) for x in m])
    fn = np.array([ci.fnu(nu=float(v), a=a) for v in nu])
    bn = np.array([ci.hb1nu(nu=float(v), a=a) for v in nu])
    dl = np.array([ci.dlognudlogm(M=float(x), a=a) for x in m])
    nc = 0.5*(1.0 + erf((np.log10(m) - lgmmin)/sig))
    m0 = 10.0**lgm0
    ns = np.where(
        m > m0,
        nc*np.clip(
            (m - m0)/10.0**lgm1,
            0.0,
            None,
        )**alpha,
        1.0e-15,
    )
    ns = np.where(
        0 < ns,
        ns,
        1.0e-15,
    )
    tq = wq*(rhom/m)*nu*fn*dl*(fc*nc + ns)
    return np.sum(tq), np.sum(tq*bn)/np.sum(tq)


def bias_norm_grid(halo):
    """Mirror compute_n_a and halo.c's supported bias_norm grid rows.

    The node count follows compute_n_a for the configuration's
    accuracyboost and lensing_efficiency_refinement (grid comment at
    BIAS_NORM_A_MIN). The nodes and the search for the first node at or
    above a_min_pk repeat the arithmetic of halo.c bias_norm.

    Arguments:
      halo = the dictionary from build_halo_state.

    Returns:
      (agrid, first_row, has_partial_row): agrid = the N_a table nodes
      in a, a numpy array; first_row = the index of the first node at
      or above a_min_pk; has_partial_row = True when a_min_pk lies
      strictly between two nodes, so the first cell runs from a_min_pk
      to agrid[first_row].

    Raises:
      AssertionError when accuracyboost is not finite and positive, when
      lensing_efficiency_refinement is below 1, when N_a < 4, or when
      first_row >= N_a - 1, which halo.c also refuses.
    """
    boost = float(halo["like"]["accuracyboost"])
    refinement = int(halo["like"].get("lensing_efficiency_refinement", 1))
    assert np.isfinite(boost) and boost > 0.0 and refinement >= 1
    if boost > 1.0:
        multiplier = min(2**math.ceil(math.log2(boost)), 16)
        n_a = (BIAS_NORM_N_A_BASE - 1)*multiplier*refinement + 1
    else:
        n_a = (math.ceil(BIAS_NORM_N_A_BASE*boost) - 1)*refinement + 1
    assert n_a >= 4
    da = (BIAS_NORM_A_END - BIAS_NORM_A_MIN)/(n_a - 1.0)
    agrid = BIAS_NORM_A_MIN + np.arange(n_a)*da
    a_min_pk = halo["a_min_pk"]
    first_row = int(np.searchsorted(agrid, a_min_pk))
    assert first_row < n_a - 1
    has_partial_row = first_row > 0 and agrid[first_row] != a_min_pk
    return agrid, first_row, has_partial_row


def bias_norm_nodes(halo):
    """Supported exact table nodes, including the partial first row."""
    agrid, first_row, _ = bias_norm_grid(halo)
    a_min_pk = halo["a_min_pk"]
    n_a = len(agrid)
    regular = (float(agrid[int(round(f*(n_a - 1)))])
               for f in BIAS_NORM_NODE_FRAC)
    return sorted({a_min_pk, float(agrid[first_row]),
                   *(a for a in regular if a >= a_min_pk)})


def bias_norm_probe_a(halo):
    """Move only the unsupported frozen probe coordinate when necessary.

    halo.c bias_norm stops the run for a below a_min_pk. The first value
    of BIAS_NORM_A, 0.05, is raised to a_min_pk when a_min_pk is larger.
    The other 39 values are copied unchanged, bit for bit.

    Arguments:
      halo = the dictionary from build_halo_state.

    Returns:
      a copy of BIAS_NORM_A with the first value moved, a numpy array of
      40 scale factors.

    Raises:
      AssertionError when a_min_pk is at or above BIAS_NORM_A[1].
    """
    a0 = max(float(BIAS_NORM_A[0]), halo["a_min_pk"])
    assert a0 < float(BIAS_NORM_A[1])
    probe = BIAS_NORM_A.copy()
    probe[0] = a0
    return probe


def tinker_multiplicity(
    nu,  # halo peak height, scalar or array
    a,  # scale factor
):
    """Tinker et al. 2010 multiplicity function f(nu), Eqs. 7-12:
    alpha(z) (Eq. 7) times the alpha = 1 shape.

    Arguments:
      nu = peak height(s), float or numpy array.
      a  = scale factor.

    Returns:
      f(nu), same shape as nu.
    """
    return tinker_alpha(float(a))*tinker_shape(nu, a)


# =============================================================================
# STATE: THE MODEL, THE PINNED PARAMETERS, THE PROBES
# =============================================================================
def hod_of_bin(ni):
    """The pinned HOD of lens bin ni (HOD_COUPON_2012; bins past the
    table repeat its last row)."""
    return HOD_COUPON_2012[min(ni, len(HOD_COUPON_2012) - 1)]


def apply_halo_parameters(state):
    """Write the pinned HOD of every lens bin.

    Arguments:
      state = the dictionary from build_halo_state.

    Returns:
      nothing; the setters draw new cache keys when a value changed.
    """
    ci = state["ci"]
    for ni in range(state["nbin"]):
        ci.set_nuisance_hod(
            ni=ni,
            hod=np.array(hod_of_bin(ni), dtype=float),
            gc=GALAXY_CONCENTRATION_FACTOR,
        )


def lens_bin_mean_scale_factor(
    state,  # halo setup containing the frozen lens redshift distribution
    ni,  # lens-bin index
):
    """1/(1 + <z>) of lens bin ni, from the frozen lens n(z) file.

    Arguments:
      state = the dictionary from build_halo_state.
      ni    = lens bin.

    Returns:
      the scale factor at the bin's mean redshift, a float.
    """
    from getdist import IniFile

    like = state["like"]
    # the dataset descriptor names the n(z) file; relativeFileName
    # resolves it against the descriptor's own folder (frozen/data)
    ini = IniFile(os.path.normpath(os.path.join(like["path"],
                                                like["data_file"])))
    table = np.loadtxt(ini.relativeFileName("nz_lens_file"))
    # column 0 = z on a uniform grid, column 1 + ni = bin ni; on a
    # uniform grid the mean is a plain weighted sum
    z, nz = table[:, 0], table[:, 1 + ni]
    return float(1.0/(1.0 + np.sum(z*nz)/np.sum(nz)))


def probe_inputs(state):
    """The input grid of every probe, as json-ready lists.

    Arguments:
      state = the dictionary from build_halo_state (the HOD probes need the lens n(z);
              the bias_norm probe needs a_min_pk).

    Returns:
      {probe name: {argument name: list of values}}; for the per-bin
      probes, "a" holds one list per entry of "ni".
    """
    def floats(values):
        """Return values as a list of plain python floats (json-ready)."""
        return [float(v) for v in values]

    a_bins = [floats(HOD_A_FACTORS*lens_bin_mean_scale_factor(state, ni))
              for ni in HOD_TEST_BINS]
    hod = {"ni": list(HOD_TEST_BINS), "a": a_bins}
    spectra = {"k": floats(PK_K), "a": floats(PK_A)}
    spectra_bins = {
        "ni": list(HOD_TEST_BINS),
        "k": floats(PK_K),
        "a": a_bins,
    }
    return {
        "hb1nu": {"nu": floats(NU_GRID), "a": [HB1NU_A]},
        "fnu": {"nu": floats(NU_GRID), "a": floats(TINKER_A)},
        "conc": {"m": floats(CONC_M), "a": floats(CONC_A)},
        "dlognudlogm": {"M": floats(DLOGNU_M)},
        "bias_norm": {"a": floats(bias_norm_probe_a(state))},
        "u_nfw_c": {
            "c": floats(U_NFW_C),
            "m": floats(U_NFW_M),
            "k": floats(U_NFW_K),
            "a": [U_NFW_A],
        },
        "ngal": hod,
        "bgal": hod,
        "p_gm": spectra_bins,
        "p_gg": spectra_bins,
    }


def _per_bin(
    function,  # compiled observable evaluated on the probe inputs
    x,  # lens bins and the scale factors for each bin
):
    """Evaluate each lens bin over its own scale factors, in bin order."""
    values = []
    for ni, scale_factors in zip(x["ni"], x["a"]):
        for a in scale_factors:
            values.append(function(ni=ni, a=a))
    return values


def _spectrum(
    function,  # compiled observable evaluated on the probe inputs
    x,  # wavenumbers and scale factors of the spectrum probe
):
    """Return the array overload function(k array, a), each a in turn,
    as one flat list (a outer, k inner)."""
    k = np.asarray(x["k"], dtype=float)
    # np.ravel flattens the (nk, 1) column carma returns
    values = []
    for a in x["a"]:
        values.extend(np.ravel(function(k=k, a=a)))
    return values


def _spectrum_per_bin(
    function,  # compiled observable evaluated on the probe inputs
    x,  # lens bins, wavenumbers and scale factors
    auto,  # use the same lens bin for both indices
):
    """The per-bin array overload, bin outer, then a, then k; auto =
    True passes nj = ni (p_gg)."""
    k = np.asarray(x["k"], dtype=float)
    out = []
    for ni, a_list in zip(x["ni"], x["a"]):
        for a in a_list:
            if auto:
                spectrum = function(k=k, a=a, ni=ni, nj=ni)
            else:
                spectrum = function(k=k, a=a, ni=ni)
            out.extend(np.ravel(spectrum))
    return out


# The order of these loops is the order of the saved flat probe values.
def _hb1nu(ci, x):
    """Evaluate halo bias at each scale factor, then each peak height."""
    values = []
    for a in x["a"]:
        for nu in x["nu"]:
            values.append(ci.hb1nu(nu=nu, a=a))
    return values


def _fnu(ci, x):
    """Evaluate the multiplicity at each scale factor and peak height."""
    values = []
    for a in x["a"]:
        for nu in x["nu"]:
            values.append(ci.fnu(nu=nu, a=a))
    return values


def _conc(ci, x):
    """Evaluate concentration with scale factor outside the mass loop."""
    values = []
    for a in x["a"]:
        for mass in x["m"]:
            values.append(ci.conc(m=mass, a=a))
    return values


def _dlognudlogm(ci, x):
    """Evaluate the peak-height slope at each halo mass."""
    values = []
    for mass in x["M"]:
        values.append(ci.dlognudlogm(M=mass))
    return values


def _bias_norm(ci, x):
    """Evaluate bias normalization at each scale factor."""
    values = []
    for a in x["a"]:
        values.append(ci.bias_norm(a=a))
    return values


def _u_nfw_c(ci, x):
    """Evaluate the NFW transform in a, concentration, mass, k order."""
    values = []
    for a in x["a"]:
        for concentration in x["c"]:
            for mass in x["m"]:
                for k in x["k"]:
                    values.append(ci.u_nfw_c(
                        c=concentration,
                        k=k,
                        m=mass,
                        a=a,
                    ))
    return values


def _ngal(ci, x):
    """Evaluate galaxy counts for each bin and its scale factors."""
    return _per_bin(ci.ngal, x)


def _bgal(ci, x):
    """Evaluate galaxy bias for each bin and its scale factors."""
    return _per_bin(ci.bgal, x)


def _p_gm(ci, x):
    """Evaluate galaxy-matter spectra with the array k overload."""
    return _spectrum_per_bin(ci.p_gm, x, auto=False)


def _p_gg(ci, x):
    """Evaluate galaxy auto spectra with the array k overload."""
    return _spectrum_per_bin(ci.p_gg, x, auto=True)


EVALUATORS = {
    "hb1nu": _hb1nu,
    "fnu": _fnu,
    "conc": _conc,
    "dlognudlogm": _dlognudlogm,
    "bias_norm": _bias_norm,
    "u_nfw_c": _u_nfw_c,
    "ngal": _ngal,
    "bgal": _bgal,
    "p_gm": _p_gm,
    "p_gg": _p_gg,
}
PROBE_NAMES = tuple(EVALUATORS)

# The probes the cache and determinism checks re-evaluate: cheap, and
# not blocked by HEAD_DEFECTS.
FAST_PROBES = tuple(
    name for name in PROBE_NAMES
                    if name not in SLOW_PROBES and name not in HEAD_DEFECTS
)

# The fast probes a change of omegam must move (hb1nu and fnu are
# closed forms in nu: no cosmology enters).
COSMOLOGY_PROBES = (
    "conc",
    "dlognudlogm",
    "bias_norm",
    "u_nfw_c",
    "ngal",
    "bgal",
)


def evaluate_probe(
    ci,  # compiled Roman CosmoLike interface
    name,  # probe key in EVALUATORS
    x,  # coordinate inputs for this probe
):
    """Evaluate one probe on its inputs.

    Arguments:
      ci   = the compiled interface module.
      name = a key of EVALUATORS.
      x    = the probe's inputs (probe_inputs, or a frozen entry's).

    Returns:
      the values as a list of plain floats (json-ready).
    """
    return [float(v) for v in EVALUATORS[name](ci, x)]


def evaluate_fast(state):
    """Return {probe name: numpy array of values} for FAST_PROBES."""
    return {name: np.array(evaluate_probe(
        state["ci"],
        name,
        state["inputs"][name],
    ))
            for name in FAST_PROBES}


def rebuild_tables(state):
    """Draw a new Ntable.random at unchanged table sizes.

    init_accuracy_boost with the frozen configuration's own settings
    recomputes the same sizes and draws a new key, so every
    Ntable-keyed table rebuilds on its next call. The per-probe radial
    multipliers (integration_accuracy_ss, _gs, _gg) are passed too: the
    call resets every argument it does not receive to 1.0, and a frozen
    configuration without such a key used 1.0 already (like.get supplies
    that default).

    Arguments:
      state = the dictionary from build_halo_state.

    Returns:
      nothing.
    """
    like = state["like"]
    state["ci"].init_accuracy_boost(
        accuracy_boost=float(like["accuracyboost"]),
        integration_accuracy=int(like["integration_accuracy"]),
        integration_accuracy_ss=like.get("integration_accuracy_ss", 1.0),
        integration_accuracy_gs=like.get("integration_accuracy_gs", 1.0),
        integration_accuracy_gg=like.get("integration_accuracy_gg", 1.0),
    )


def build_halo_state():
    """Build the configuration the halo quantities are evaluated on.

    Builds the frozen EXAMPLE model, evaluates its fiducial point
    (which hands cosmolike the cosmology: P(k, z), growth, distances)
    and pins the HOD parameters. Shared by the fixture below
    and generate_frozen_reference.py --halo, so the tests and the
    frozen values always describe the same state.

    The likelihood installs its linear power table on the redshifts
    z_interp_2D, so z_interp_2D[-1] is the last redshift of that table.
    halo.c bias_norm reads the same value from the installed table and
    accepts only a >= a_min_pk (grid comment at BIAS_NORM_A_MIN).

    Returns:
      a dictionary: ci = the compiled interface module, model = the
      cobaya Model, point = the frozen fiducial point, like = the
      likelihood block of the frozen configuration, nbin = the number
      of lens bins, z_max_pk = the last redshift of the linear power
      table, a_min_pk = max(limits.a_min, 1/(1 + z_max_pk)), the
      smallest scale factor bias_norm accepts, inputs =
      probe_inputs(state).

    Raises:
      AssertionError when z_max_pk is not finite and positive.
    """
    info = u.load_frozen_info(EXAMPLE, tatt=TATT)
    model = u.make_model(info)
    point = u.build_point(
        model,
        EXAMPLE,
        tatt=TATT,
    )
    u.evaluate_chi2(model, point)
    import cosmolike_roman_real_interface as ci

    name = u.EXAMPLES[EXAMPLE]["likelihood"]
    z_max_pk = float(model.likelihood[name].z_interp_2D[-1])
    assert np.isfinite(z_max_pk) and z_max_pk > 0.0
    state = {
        "ci": ci,
        "model": model,
        "point": point,
        "like": info["likelihood"][name],
        "nbin": int(model.likelihood[name].lens_ntomo),
        "z_max_pk": z_max_pk,
        "a_min_pk": max(BIAS_NORM_A_MIN, 1.0/(1.0 + z_max_pk)),
    }
    apply_halo_parameters(state)
    state["inputs"] = probe_inputs(state)
    return state


def freeze_probes(state):
    """Evaluate every probe outside HEAD_DEFECTS.

    Arguments:
      state = the dictionary from build_halo_state.

    Returns:
      {probe name: {"inputs": ..., "values": [...]}} for every probe
      not in HEAD_DEFECTS (slow ones included).
    """
    frozen = {}
    for name in PROBE_NAMES:
        if name in HEAD_DEFECTS:
            continue
        x = state["inputs"][name]
        frozen[name] = {"inputs": x,
                        "values": evaluate_probe(
                            state["ci"],
                            name,
                            x,
                        )}
    return frozen


def frozen_meta():
    """Return the settings the frozen values depend on (stored in _meta)."""
    return {
        "example": EXAMPLE,
        "tatt": TATT,
        "hod_coupon_2012": [list(row) for row in HOD_COUPON_2012],
        "galaxy_concentration_factor": GALAXY_CONCENTRATION_FACTOR,
        "head_defects": dict(HEAD_DEFECTS),
    }


def _max_relative_change(
    new,  # perturbed probe values
    old,  # reference probe values in the denominator
):
    """Return max |new - old|/|old| over the entries where old != 0."""
    nonzero = 0 != old
    return float(np.max(np.abs(new[nonzero] - old[nonzero])
                        / np.abs(old[nonzero])))


# =============================================================================
# FIXTURES
# =============================================================================
@pytest.fixture(scope="module")
def halo():
    """The halo state, built once for the whole module."""
    u.require_cocoa_environment()
    u.verify_frozen()
    return build_halo_state()


@pytest.fixture(scope="module")
def frozen_reference():
    """The frozen values; skips the frozen tests while the file is absent."""
    if not os.path.isfile(HALO_REFERENCE_FILE):
        pytest.skip(
            "frozen/halo_reference.json does not exist yet: run "
            "generate_frozen_reference.py --halo",
        )
    with open(HALO_REFERENCE_FILE) as f:
        reference = json.load(f)
    # a json round trip turns the tuples into lists, as in the file
    expected = json.loads(json.dumps(frozen_meta()))
    stored = {key: reference["_meta"].get(key) for key in expected}
    if stored != expected:
        pytest.fail(
            "frozen/halo_reference.json was generated with other "
            "settings (configuration, HOD or defect list); "
            "regenerate it with generate_frozen_reference.py "
            "--halo",
        )
    return reference


def _frozen_params():
    """One pytest parameter per probe, carrying its defect/slow marks."""
    params = []
    for name in PROBE_NAMES:
        marks = []
        if name in HEAD_DEFECTS:
            marks.append(pytest.mark.xfail(run=False,
                                           reason=HEAD_DEFECTS[name]))
        if name in SLOW_PROBES:
            marks.append(slow)
        params.append(pytest.param(
            name,
            marks=marks,
            id=name,
        ))
    return params


# =============================================================================
# 1. FROZEN REFERENCES
# =============================================================================
class TestFrozenReferences:
    """Every probe reproduces its frozen values, point by point.

    The frozen file holds the values of the implementation at the
    freeze (GSL fixed-order Gauss-Legendre integrals, linear tables) on
    the probe grids. While the implementation is unchanged they must
    agree to rounding (FROZEN_RTOL). A rewrite of a family of probes
    replaces their tolerance by the measured accuracy of the new code
    (FROZEN_RTOL_BY_PROBE), so the frozen values stay the fixed
    yardstick. The inputs are read from the frozen file itself, so
    later edits of the grids above cannot desynchronize a comparison.
    """

    @pytest.mark.parametrize("name", _frozen_params())
    def test_matches_frozen(
        self,
        frozen_reference,  # saved probe inputs, outputs and tolerances
        halo,  # initialized halo model and interface state
        name,  # probe key in the saved reference
    ):
        """One probe reproduces its frozen values within its tolerance.

        pytest.mark.parametrize runs this method once per entry of
        _frozen_params(), passing the probe name as name; halo and
        frozen_reference are the module fixtures above.
        """
        entry = frozen_reference["probes"].get(name)
        if entry is None:
            pytest.skip(
                f"{name} is not in frozen/halo_reference.json "
                "(regenerate with --halo)",
            )
        values = evaluate_probe(
            halo["ci"],
            name,
            entry["inputs"],
        )
        rtol = FROZEN_RTOL_BY_PROBE.get(name, FROZEN_RTOL)
        # equal_nan: a frozen NaN must stay NaN (and nothing else may
        # become one); atol = 0 makes the check purely relative
        np.testing.assert_allclose(
            values,
            entry["values"],
            rtol=rtol,
            atol=0.0,
            equal_nan=True,
            err_msg=f"{name} moved away from its frozen values",
        )


# =============================================================================
# 2. PHYSICS INVARIANTS
# =============================================================================
class TestPhysicsInvariants:
    """Properties the physics demands of any correct implementation.

    Each test states a fact that follows from the definitions (a
    published fitting formula, the mass normalization of a profile, the
    large-scale limit of the halo model, a bound) and checks halo.c
    against it with a tolerance justified next to its constant. None of
    them refers to how halo.c integrates or tabulates, so they stay
    unchanged through every rewrite.
    """

    # ---- profiles ----------------------------------------------------------
    def test_u_nfw_c_mass_normalization(self, halo):
        """u(k -> 0 | m) = 1: on scales much larger than the halo, its
        profile is a point holding the halo mass."""
        ci = halo["ci"]
        for c in U_NFW_C:
            for m in (
                1.0e8,
                1.0e11,
                1.0e13,
                1.0e15,
            ):
                u0 = ci.u_nfw_c(
                    c=c,
                    k=U_NFW_K0,
                    m=m,
                    a=U_NFW_A,
                )
                assert abs(u0 - 1.0) < U_NFW_K0_ATOL, (
                    f"u_nfw_c(c={c}, k={U_NFW_K0}, m={m:.1e}) = {u0!r}")

    def test_u_nfw_c_bounded_by_one(self, halo):
        """|u(k|m)| <= u(0|m) = 1: the Fourier transform of a positive
        density never exceeds its k = 0 value, the total mass."""
        ci = halo["ci"]
        for c in U_NFW_C:
            for m in U_NFW_M:
                for k in np.logspace(
                    0.0,
                    6.5,
                    27,
                ):
                    value = ci.u_nfw_c(
                        c=c,
                        k=float(k),
                        m=m,
                        a=U_NFW_A,
                    )
                    assert abs(value) <= 1.0 + U_NFW_BOUND_ATOL, (
                        f"|u_nfw_c(c={c}, k={k:.2e}, m={m:.1e})| = "
                        f"{abs(value)!r} > 1")

    def test_u_nfw_c_matches_sici(self, halo):
        """u_nfw_c against nfw_u_reference, the closed form with scipy's
        Si and Ci: checks the f, G table, the asymptotic series and the
        switch between them."""
        ci = halo["ci"]
        omegam = float(halo["point"]["omegam"])
        r_delta = (0.75*U_NFW_REF_M/(np.pi*TINKER_DELTA*RHO_CRIT*omegam)
                   )**(1.0/3.0)
        for c in U_NFW_REF_C:
            for x in U_NFW_REF_X:
                np.testing.assert_allclose(
                    ci.u_nfw_c(
                        c=c,
                        k=x*c/r_delta,
                        m=U_NFW_REF_M,
                        a=U_NFW_A,
                    ),
                    nfw_u_reference(c, x),
                    rtol=U_NFW_REF_RTOL,
                    atol=U_NFW_REF_ATOL,
                    err_msg=f"u_nfw_c(c={c}, x={x})",
                )

    def test_fnu_matches_tinker2010(self, halo):
        """f(nu) is the published Tinker et al. 2010 multiplicity
        function (recomputed in numpy from the paper's equations)."""
        ci = halo["ci"]
        for a in TINKER_A:
            for nu in NU_GRID:
                np.testing.assert_allclose(
                    ci.fnu(nu=float(nu), a=a),
                    tinker_multiplicity(nu, a),
                    rtol=FNU_RTOL,
                    atol=0.0,
                    err_msg=f"fnu(nu={nu:.3f}, a={a})",
                )

    def test_fnu_leaves_matter_unbiased(self, halo):
        """Eq. 7 of Tinker et al. 2010: int_0^inf b(nu) f(nu) dnu = 1 at
        every z, from the production hb1nu and fnu (trapezoid in ln nu,
        the same rule as tinker_alpha above)."""
        ci = halo["ci"]
        ds = 0.02
        nus = np.exp(np.arange(
            -120.0,
            4.0 + 0.5*ds,
            ds,
        ))
        for a in TINKER_NORM_A:
            g = np.array(
                [ci.hb1nu(nu=float(nu), a=a)*ci.fnu(nu=float(nu), a=a)
                          for nu in nus],
            )*nus
            total = ds*(g.sum() - 0.5*(g[0] + g[-1]))
            np.testing.assert_allclose(
                total,
                1.0,
                rtol=FNU_RTOL,
                atol=0.0,
                err_msg=f"int b f dnu at a = {a}",
            )

    def test_hb1nu_matches_tinker2010(self, halo):
        """b(nu) is the published Tinker et al. 2010 halo bias
        (recomputed in numpy from the paper's equations)."""
        ci = halo["ci"]
        for nu in NU_GRID:
            np.testing.assert_allclose(
                ci.hb1nu(nu=float(nu), a=HB1NU_A),
                tinker_bias(nu),
                rtol=TINKER_RTOL,
                atol=0.0,
                err_msg=f"hb1nu(nu={nu:.3f})",
            )

    def test_conc_matches_bhattacharya2013(self, halo):
        """c(m) = 9.0 nu^-0.29 D^1.15 (Bhattacharya et al. 2013, Table
        2, Delta = 200 mean), with nu from the same sigma2 table."""
        ci = halo["ci"]
        for d in CONC_A:
            for m in CONC_M:
                variance = ci.sigma2(
                    M=float(m),
                    a=d,
                    field=1,
                )
                growth_cb = np.sqrt(variance/ci.sigma2(
                    M=float(m),
                    a=1.0,
                    field=1,
                ))
                nu = DELTA_C/np.sqrt(variance)
                np.testing.assert_allclose(
                    ci.conc(m=float(m), a=d),
                    9.0*nu**-0.29*growth_cb**1.15,
                    rtol=CONC_RTOL,
                    atol=0.0,
                    err_msg=f"conc(m={m:.1e}, a={d})",
                )

    def test_conc_decreases_with_mass(self, halo):
        """Massive halos form late and are less concentrated: c(m)
        falls monotonically with m at fixed a."""
        ci = halo["ci"]
        for d in CONC_A:
            values = np.array([ci.conc(m=float(m), a=d)
                               for m in CONC_M])
            assert np.all(0 > np.diff(values)), f"a={d}: {values}"

    def test_dlognudlogm_matches_finite_difference(self, halo):
        """d ln nu/d ln M = -(1/2) d ln sigma2/d ln M: compared with a
        central difference of the same sigma2 table (nu = delta_c/sigma,
        so delta_c drops out)."""
        ci = halo["ci"]
        h = DLOGNU_FD_STEP
        for a in (
            1.0,
            0.7,
            0.4,
        ):
            for m in DLOGNU_TEST_M:
                m = float(m)
                upper = ci.sigma2(
                    M=m*np.exp(h),
                    a=a,
                    field=1,
                )
                lower = ci.sigma2(
                    M=m*np.exp(-h),
                    a=a,
                    field=1,
                )
                slope = -0.5*(np.log(upper)-np.log(lower))/(2.0*h)
                np.testing.assert_allclose(
                    ci.dlognudlogm(M=m, a=a),
                    slope,
                    rtol=DLOGNU_RTOL,
                    atol=0.0,
                    err_msg=f"dlognudlogm(M={m:.2e}, a={a})",
                )

    @slow
    def test_sigma2_matches_python_integral(self, halo):
        """sigma2(M) = 1/(2 pi^2 R^3) int P_lin(x/R, a = 1) 9 j1(x)^2 dx,
        R = (3M/(4 pi rho_crit Omega_m))^(1/3): recomputed in numpy from
        the same p_lin over a converged oscillatory integration range."""
        from scipy.special import spherical_jn
        ci = halo["ci"]
        omegam = float(halo["point"]["omegam"])
        x_end = 513.5*np.pi - 1.0/(513.5*np.pi)  # last lobe edge
        # x = k R: a smaller halo radius raises the physical k at a fixed
        # x. Start at 1e-6 so the 1e4 M_sun/h lower mass boundary still
        # includes the large-scale power. Starting at 1e-4 omits 1e-4 of
        # its variance; extending 1e-6 to 1e-8 changes that integral by
        # only 3e-11.
        s = np.linspace(
            np.log(1.0e-6),
            np.log(x_end),
            SIGMA2_REF_NX,
        )
        x = np.exp(s)
        w = 9.0*spherical_jn(1, x)**2*x*(s[1] - s[0])  # dx = x ds
        w[0] *= 0.5
        w[-1] *= 0.5
        dlnm = np.log(HALO_M_MAX/HALO_M_MIN)/(SIGMA2_N_M - 1)
        for j in SIGMA2_REF_NODES:
            m = HALO_M_MIN*np.exp(j*dlnm)
            r = (0.75*m/(np.pi*RHO_CRIT*omegam))**(1.0/3.0)
            p = np.array([ci.p_lin(k=float(k), a=1.0) for k in x/r])
            expected = np.dot(w, p)/(2.0*np.pi**2*r**3)
            np.testing.assert_allclose(
                ci.sigma2(M=float(m)),
                expected,
                rtol=SIGMA2_REF_RTOL,
                atol=0.0,
                err_msg=f"sigma2(M={m:.2e})",
            )

    # ---- bias normalization ------------------------------------------------
    def test_bias_norm_endpoint_continuity(self, halo):
        """The last table node (a = 0.9999999) holds the real integral
        like every other node (no sentinel value), and queries past it
        return that endpoint by constant extrapolation."""
        ci = halo["ci"]
        end = ci.bias_norm(a=BIAS_NORM_A_END)
        np.testing.assert_allclose(
            end,
            bias_norm_integral(ci, BIAS_NORM_A_END),
            rtol=BIAS_NORM_QUAD_RTOL,
            atol=0.0,
            err_msg="bias_norm table end vs the numpy integral",
        )
        for a in BIAS_NORM_PINNED_A:
            assert ci.bias_norm(a=a) == end, f"bias_norm({a!r})"

    def test_bias_norm_is_tinker_integral(self, halo):
        """At its own nodes the bias_norm table returns the stored
        integral, which must equal the defining integral recomputed in
        numpy (bias_norm_integral): this checks the quadrature.

        The points (bias_norm_nodes) are a_min_pk, where halo.c stores
        the first filled row, the first node at or above a_min_pk, and the
        BIAS_NORM_NODE_FRAC nodes at or above a_min_pk.
        """
        ci = halo["ci"]
        for a in bias_norm_nodes(halo):
            np.testing.assert_allclose(
                ci.bias_norm(a=a),
                bias_norm_integral(ci, a),
                rtol=BIAS_NORM_QUAD_RTOL,
                atol=0.0,
                err_msg=f"bias_norm at the node a={a}",
            )

    def test_bias_norm_near_one_today(self, halo):
        """Near a = 1 the tabulated mass range carries most of the
        Tinker normalization int b f dnu = 1 (the missing part is the
        unresolved low-mass tail)."""
        value = halo["ci"].bias_norm(a=BIAS_NORM_TODAY_A)
        low, high = BIAS_NORM_TODAY_RANGE
        assert low < value < high, (
            f"bias_norm({BIAS_NORM_TODAY_A}) = {value}")

    def test_bias_norm_table_matches_direct_integral(self, halo):
        """Between its nodes the bias_norm table reproduces the numpy
        integral to within linear-interpolation error: this checks the
        interpolation.

        When a_min_pk lies between two nodes (bias_norm_grid), the test
        also reads the midpoint of the shorter first cell. The value must
        lie on the straight line through the values at a_min_pk and at
        the next node (relative tolerance 1e-12). It must also match the
        numpy integral within BIAS_NORM_INTERP_RTOL.
        """
        ci = halo["ci"]
        for a in BIAS_NORM_INTERP_A:
            a = float(a)
            np.testing.assert_allclose(
                ci.bias_norm(a=a),
                bias_norm_integral(ci, a),
                rtol=BIAS_NORM_INTERP_RTOL,
                atol=0.0,
                err_msg=f"bias_norm table vs the numpy integral at a={a}",
            )
        agrid, first_row, has_partial_row = bias_norm_grid(halo)
        if has_partial_row:
            left, right = halo["a_min_pk"], float(agrid[first_row])
            middle = 0.5*(left + right)
            fraction = (middle-left)/(right-left)
            linear = ci.bias_norm(a=left) + fraction*(
                ci.bias_norm(a=right)-ci.bias_norm(a=left))
            np.testing.assert_allclose(
                ci.bias_norm(a=middle), linear,
                rtol=1.0e-12, atol=0.0,
                err_msg="bias_norm partial-cell linear interpolation",
            )
            np.testing.assert_allclose(
                ci.bias_norm(a=middle), bias_norm_integral(ci, middle),
                rtol=BIAS_NORM_INTERP_RTOL, atol=0.0,
                err_msg="bias_norm partial-cell midpoint vs numpy integral",
            )

    # ---- HOD integrals -----------------------------------------------------
    def test_ngal_physical(self, halo):
        """The HOD number density is positive and of the abundance of the
        halos the HOD populates (a unit or normalization slip moves it by
        many decades)."""
        ci = halo["ci"]
        x = halo["inputs"]["ngal"]
        low, high = NGAL_BRACKET_H3
        for ni, a_list in zip(x["ni"], x["a"]):
            for a in a_list:
                # code units (c/H0)^-3 -> (h/Mpc)^3
                n = ci.ngal(ni=ni, a=a)/COVERH0**3
                assert low < n < high, f"ngal(ni={ni}, a={a:.3f}) = {n}"

    def test_bgal_is_a_mean_bias(self, halo):
        """bgal is the number-weighted mean bias of the HOD galaxies: an
        order-unity number, above 1 for red galaxies in group-mass
        halos."""
        ci = halo["ci"]
        x = halo["inputs"]["bgal"]
        low, high = BGAL_RANGE
        for ni, a_list in zip(x["ni"], x["a"]):
            for a in a_list:
                b = ci.bgal(ni=ni, a=a)
                assert low < b < high, f"bgal(ni={ni}, a={a:.3f}) = {b}"

    def test_hod_tables_match_python_integral(self, halo):
        """The ngal and bgal tables against hod_reference, the same
        integrals done in numpy on a composite Gauss-Legendre rule."""
        ci = halo["ci"]
        x = halo["inputs"]["ngal"]
        omegam = float(halo["point"]["omegam"])
        hubble = float(halo["point"]["H0"])/100.0
        omega_cb = omegam - float(halo["model"].provider.get_param("omnuh2"))/hubble**2
        for ni, a_list in zip(x["ni"], x["a"]):
            for a in a_list:
                ref_n, ref_b = hod_reference(
                    ci,
                    ni,
                    a,
                    omega_cb,
                )
                np.testing.assert_allclose(
                    [ci.ngal(ni=ni, a=a), ci.bgal(ni=ni, a=a)],
                    [ref_n, ref_b],
                    rtol=HOD_TABLE_RTOL,
                    atol=0.0,
                    err_msg=f"ngal, bgal vs numpy (ni={ni}, a={a:.4f})",
                )

    def test_set_HOD_loads_coupon_values(self, halo):
        """set_HOD(ni) loads the Coupon et al. 2012 HOD that
        HOD_COUPON_2012 copies: ngal after set_HOD equals ngal after
        setting the copied values explicitly, bit for bit, in every
        lens bin set_HOD covers (0-4)."""
        ci = halo["ci"]
        a = 0.6
        for ni in range(min(int(halo["nbin"]), len(HOD_COUPON_2012))):
            try:
                ci.set_HOD(ni=ni)
                via_set_hod = ci.ngal(ni=ni, a=a)
            finally:
                apply_halo_parameters(halo)
            assert via_set_hod == ci.ngal(ni=ni, a=a), (
                f"lens bin {ni}")

    # ---- spectra: large-scale (2-halo) limits ------------------------------
    @slow
    def test_p_gm_two_halo_limit(self, halo):
        """On large scales P_gm -> bgal P: galaxies trace matter with
        their mean bias."""
        ci = halo["ci"]
        for ni in HOD_TEST_BINS:
            a = lens_bin_mean_scale_factor(halo, ni)
            for k_h in P_2H_K_HMPC:
                k = k_h*COVERH0
                expected = ci.bgal(ni=ni, a=a)*ci.Pdelta(k=k, a=a)
                ratio = ci.p_gm(
                    k=k,
                    a=a,
                    ni=ni,
                )/expected
                assert abs(ratio - 1.0) < P_2H_RTOL, (
                    f"p_gm/(bgal P)(ni={ni}, k={k_h} h/Mpc) = {ratio}")

    @slow
    def test_p_gg_two_halo_limit(self, halo):
        """On large scales P_gg -> bgal^2 P."""
        ci = halo["ci"]
        for ni in HOD_TEST_BINS:
            a = lens_bin_mean_scale_factor(halo, ni)
            for k_h in P_2H_K_HMPC:
                k = k_h*COVERH0
                expected = ci.bgal(ni=ni, a=a)**2*ci.Pdelta(k=k, a=a)
                ratio = ci.p_gg(
                    k=k,
                    a=a,
                    ni=ni,
                    nj=ni,
                )/expected
                assert abs(ratio - 1.0) < P_2H_RTOL, (
                    f"p_gg/(bgal^2 P)(ni={ni}, k={k_h} h/Mpc) = {ratio}")



# =============================================================================
# 3. CACHE CONSISTENCY
# =============================================================================
class TestCacheConsistency:
    """Table rebuilds: a change is seen, and undoing it restores the bits.

    halo.c keeps its tables in C statics keyed on the global cache keys
    (cosmology.random, Ntable.random, nuisance.random_galaxy_bias).
    Each test changes one input, checks that the
    halo quantities move (an out-of-date table would not), changes it back and
    checks that every value returns bit for bit (a rebuild that reads
    leftover state would not). The contract belongs to the caching
    design, not to the integration method, so it survives every
    rewrite. Every test restores the pinned state in a finally block,
    so a failure cannot leak into the tests after it.
    """

    def test_cosmology_round_trip(self, halo):
        """omegam -> omegam + OMEGAM_STEP -> back, through the likelihood
        (so the whole cosmology pipeline, CAMB included, runs again)."""
        before = evaluate_fast(halo)
        moved_point = dict(halo["point"])
        moved_point["omegam"] = halo["point"]["omegam"] + OMEGAM_STEP
        try:
            u.evaluate_chi2(halo["model"], moved_point)
            moved = evaluate_fast(halo)
        finally:
            u.evaluate_chi2(halo["model"], halo["point"])
        after = evaluate_fast(halo)
        for name in COSMOLOGY_PROBES:
            change = _max_relative_change(moved[name], before[name])
            assert change > CACHE_CHANGE_FLOOR, (
                f"{name} did not change with omegam. Check the table rebuild.")
        for name in FAST_PROBES:
            assert np.array_equal(
                after[name],
                before[name],
                equal_nan=True,
            ), (
                f"{name} differs after returning to the fiducial cosmology")

    def test_ntable_rebuild_round_trip(self, halo):
        """A new Ntable.random at unchanged sizes rebuilds every table;
        the rebuilt tables must equal the old ones bit for bit."""
        before = evaluate_fast(halo)
        rebuild_tables(halo)
        after = evaluate_fast(halo)
        for name in FAST_PROBES:
            assert np.array_equal(
                after[name],
                before[name],
                equal_nan=True,
            ), (
                f"{name} changed after a same-size table rebuild")

    def test_hod_round_trip(self, halo):
        """lg M_min of one bin -> + HOD_LGMMIN_STEP -> back, through the
        HOD setter: the ngal/bgal tables rebuild on
        nuisance.random_galaxy_bias."""
        ci = halo["ci"]
        names = ("ngal", "bgal")
        before = evaluate_fast(halo)
        ni = HOD_TEST_BINS[0]
        moved_hod = np.array(hod_of_bin(ni), dtype=float)
        moved_hod[0] += HOD_LGMMIN_STEP
        try:
            ci.set_nuisance_hod(
                ni=ni,
                hod=moved_hod,
                gc=GALAXY_CONCENTRATION_FACTOR,
            )
            moved = evaluate_fast(halo)
        finally:
            apply_halo_parameters(halo)
        after = evaluate_fast(halo)
        for name in names:
            change = _max_relative_change(moved[name], before[name])
            assert change > CACHE_CHANGE_FLOOR, f"{name} ignored the HOD"
        for name in FAST_PROBES:
            assert np.array_equal(
                after[name],
                before[name],
                equal_nan=True,
            ), (
                f"{name} differs after restoring the HOD")



# =============================================================================
# 4. DETERMINISM
# =============================================================================
class TestDeterminism:
    """The same inputs give the same bits.

    halo.c fills its tables in OpenMP loops. Every table entry is an
    independent computation (no sums across threads), so the result
    must not depend on how many threads run the loop or on how often a
    function is called. This is a property of the parallel design, not
    of the integration method, so it survives every rewrite. The thread
    counts are switched in-process (set_omp_threads plus a table
    rebuild) rather than in subprocesses: the cosmology inputs from
    CAMB then stay bit-identical, and only cosmolike's own threading
    varies. The slow spectra are left out (a spectrum table on one
    thread takes minutes).
    """

    def test_repeated_calls(self, halo):
        """Two evaluations of every fast probe, back to back."""
        first = evaluate_fast(halo)
        second = evaluate_fast(halo)
        for name in FAST_PROBES:
            assert np.array_equal(
                first[name],
                second[name],
                equal_nan=True,
            ), f"{name} not repeatable"

    def test_thread_count(self, halo):
        """Serial and selected parallel refills equal the original table."""
        ci = halo["ci"]
        reference = evaluate_fast(halo)
        default_threads = int(os.environ["OMP_NUM_THREADS"])
        try:
            for threads in DETERMINISM_THREADS:
                ci.set_omp_threads(threads)
                rebuild_tables(halo)
                values = evaluate_fast(halo)
                for name in FAST_PROBES:
                    assert np.array_equal(
                        values[name],
                        reference[name],
                        equal_nan=True,
                    ), (
                        f"{name} differs with {threads} threads")
        finally:
            ci.set_omp_threads(default_threads)
            rebuild_tables(halo)
