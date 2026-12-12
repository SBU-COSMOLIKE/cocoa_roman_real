"""Approximate linear sigma8 from the Eisenstein & Hu (1998) transfer function.

The test-point figures shade where sigma8 leaves the window 0.6 <= sigma8 <= 1
that the broad draws of the E5 tables apply (CAMB_sigma8_window in
tests/fisher_reference/joint_points.json). Running CAMB on a grid in every
panel would take hours, so the figures use this approximation instead.

Definitions:
  - sigma8 is the root-mean-square linear density contrast at z = 0 inside
    a sphere of radius R = 8 Mpc/h.
  - A_s is the amplitude of the primordial curvature power at the pivot
    k_p = 0.05 1/Mpc, and n_s its spectral index.
  - T(k) is the transfer function: how much the matter perturbations grow
    at wavenumber k compared with very large scales. Here it is the
    no-wiggle fit of Eisenstein & Hu (1998), astro-ph/9709112, Section
    4.2, which has the baryon suppression but not the acoustic
    oscillations (they change sigma8 by much less than 1%).
  - D(a) is the linear growth factor, normalized so that D = a deep in
    matter domination. It comes from the growth equation of a flat
    w0waCDM background (Lambda-CDM at w0 = -1, wa = 0).

The variance is the integral over ln k of the dimensionless power

    Delta^2(k) = (4/25) A_s (k/k_p)^(n_s - 1) (k/H_0)^4 T(k)^2 D(1)^2 / Omega_m^2,

weighted by the square of the Fourier transform of the sphere.

Approximations:
  - The examples fix one massive neutrino of 0.06 eV. Here the neutrinos
    count as cold matter inside Omega_m: their small-scale suppression is
    left out.
  - The growth equation has no radiation.
  - SIGMA8_CAMB_RATIO (below) can absorb both in one constant factor,
    the ratio CAMB / Eisenstein-Hu at the fiducial cosmology.

The transfer function is the one of the emulmps package (emulators/emultrf,
numerical_linear.eisenstein_hu_transfer), which needs only numpy.
"""

import os
import sys

import numpy as np

# Cocoa/ is four folders above the folder of this file
# (projects/<project>/tests/data_vector).
_COCOA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_EMULMPS_NUMERICAL = os.path.join(_COCOA, "external_modules", "code", "emulators",
                                  "emultrf", "emulmps", "emulmps_emul", "numerical")
if _EMULMPS_NUMERICAL not in sys.path:
    sys.path.insert(0, _EMULMPS_NUMERICAL)
from numerical_linear import eisenstein_hu_transfer

# The speed of light divided by 100 km/s/Mpc, in Mpc/h: k/H_0 = k * C_HUBBLE.
C_HUBBLE = 2997.92458

# The pivot scale of A_s in 1/Mpc.
K_PIVOT = 0.05

# The window of the E5 broad draws.
SIGMA8_WINDOW = (0.6, 1.0)

# The check against CAMB. At the fiducial cosmology of the examples
# (Omega_m = 0.3, 10^9 A_s = 2.1, n_s = 0.96605, H_0 = 67.32,
# Omega_b = 0.0495, w0 = -1, wa = 0, one massive neutrino of 0.06 eV):
#   - CAMB 1.6.7 gives sigma8 = 0.7795 (0.7942 with massless neutrinos);
#   - this module gives 0.8028, so CAMB / Eisenstein-Hu - 1 = -2.9%.
# The neutrinos make about 1.8% of the difference. The difference stays
# between -2.4% and -3.0% at six other points (Omega_m 0.22 to 0.4,
# w0 -1.3 to -0.6, wa -0.8 to 0). The draws cut on CAMB's sigma8, so the
# shading uses the fiducial ratio CAMB / Eisenstein-Hu = 0.7795 / 0.8028
# = 0.971; with it every checked point agrees with CAMB within 0.6%.
SIGMA8_CAMB_RATIO = 0.971


def growth_today(omegam, w0, wa, steps=600, a_start=1.0e-3):
    """Return the linear growth factor D(a = 1), with D = a in matter domination.

    The growth equation in the variable x = ln a, with ' = d/dx:

        D'' + (2 + dln H/dx) D' - (3/2) Omega_m(a) D = 0,

    for a flat background with matter and w0waCDM dark energy, where
    H^2/H_0^2 = Omega_m a^-3 + (1 - Omega_m) a^(-3(1 + w0 + wa)) exp(-3 wa (1 - a)).

    The start a_start = 10^-3 is deep in matter domination for every
    w0, wa of the figures, so D = D' = a there. Classical fourth-order
    Runge-Kutta on a uniform grid in ln a, every cosmology at once.

    Arguments:
      omegam, w0, wa = arrays of one shape (or scalars).
      steps = number of Runge-Kutta steps.

    Returns:
      D(1), an array of the broadcast shape.
    """
    omegam, w0, wa = np.broadcast_arrays(np.asarray(omegam, dtype=float),
                                         np.asarray(w0, dtype=float),
                                         np.asarray(wa, dtype=float))

    def rates(x, growth, slope):
        """Return dD/dx and dD'/dx at x = ln a."""
        a = np.exp(x)
        matter = omegam * a ** -3
        dark = (1.0 - omegam) * a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))
        hubble2 = matter + dark
        # dln H/dx = (1/2) dln H^2/dx; d(dark)/dx = dark * (-3(1 + w0 + wa) + 3 wa a)
        dlnh = 0.5 * (-3.0 * matter + dark * (-3.0 * (1.0 + w0 + wa) + 3.0 * wa * a)) / hubble2
        return slope, -(2.0 + dlnh) * slope + 1.5 * (matter / hubble2) * growth

    # Step 1: the start in matter domination.
    x = np.log(a_start)
    h = -x / steps
    growth = np.full(omegam.shape, a_start)
    slope = np.full(omegam.shape, a_start)

    # Step 2: the Runge-Kutta steps up to a = 1.
    for _ in range(steps):
        k1 = rates(x, growth, slope)
        k2 = rates(x + 0.5 * h, growth + 0.5 * h * k1[0], slope + 0.5 * h * k1[1])
        k3 = rates(x + 0.5 * h, growth + 0.5 * h * k2[0], slope + 0.5 * h * k2[1])
        k4 = rates(x + h, growth + h * k3[0], slope + h * k3[1])
        growth = growth + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        slope = slope + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        x = x + h
    return growth


def sigma8(as_1e9, ns, H0, omegab, omegam, w0=-1.0, wa=0.0, calibrated=True):
    """Return the approximate linear sigma8 at z = 0.

    Arguments (arrays of one shape, or scalars):
      as_1e9 = 10^9 A_s; ns = n_s; H0 in km/s/Mpc; omegab = Omega_b;
      omegam = Omega_m (cold matter plus neutrinos); w0, wa = the CPL
      dark-energy parameters.
      calibrated = True multiplies by SIGMA8_CAMB_RATIO.

    Returns:
      sigma8, an array of the broadcast shape.
    """
    as_1e9, ns, H0, omegab, omegam, w0, wa = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (as_1e9, ns, H0, omegab, omegam, w0, wa)))
    shape = as_1e9.shape
    h = (H0 / 100.0).reshape(-1, 1)

    # Step 1: a uniform grid in ln k [h/Mpc]; the sphere's window has
    # fallen by many orders of magnitude at its upper end.
    lnk = np.linspace(np.log(1.0e-4), np.log(1.0e2), 800)
    k = np.exp(lnk)[None, :]

    # Step 2: the dimensionless linear power at z = 0, D(1) from the growth equation.
    om = omegam.reshape(-1, 1)
    transfer = eisenstein_hu_transfer(k, om, omegab.reshape(-1, 1), h)
    growth = growth_today(omegam, w0, wa).reshape(-1, 1)
    power = (4.0 / 25.0) * 1.0e-9 * as_1e9.reshape(-1, 1) \
        * (k * h / K_PIVOT) ** (ns.reshape(-1, 1) - 1.0) \
        * (k * C_HUBBLE) ** 4 * transfer ** 2 * growth ** 2 / om ** 2

    # Step 3: the top-hat window of radius 8 Mpc/h and the ln k integral
    # (trapezoid rule on the uniform grid).
    kr = 8.0 * k
    window = 3.0 * (np.sin(kr) - kr * np.cos(kr)) / kr ** 3
    integrand = power * window ** 2
    variance = (lnk[1] - lnk[0]) * (integrand.sum(axis=1)
                                    - 0.5 * (integrand[:, 0] + integrand[:, -1]))
    result = np.sqrt(variance).reshape(shape)
    return result * SIGMA8_CAMB_RATIO if calibrated else result
