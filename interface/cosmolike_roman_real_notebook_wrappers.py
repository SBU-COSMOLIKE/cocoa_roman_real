"""Notebook wrappers for the roman_real Cosmolike interface.

The EXAMPLE_EVALUATE notebooks all drive the same compiled interface
(cosmolike_roman_real_interface, imported as ci) through the same steps:
run CAMB once (cnu.get_camb_cosmology; cnu is the shared package
cosmolike_notebook_utils), push the resulting power spectra and
distances into the interface with set_cosmology, set the nuisance
parameters, and read off a spectrum, a correlation function, or the
masked chi2. This module holds those steps once, so every notebook of
this project imports the same wrappers instead of redefining them:

    import cosmolike_roman_real_notebook_wrappers as nw
    nw.configure(lmax=75000)          # this notebook's yaml values
    nw.init_cosmolike(CLprobe="xi", with_data=True)
    nw.get_chi2(omegam=0.31)

Three layers of state matter here:

- The compiled interface is a C library with global state: every
  init_* and set_* call above replaces part of it, and the spectrum
  functions read whatever was set last. Each wrapper therefore
  resets everything it depends on (tables, accuracy, cosmology,
  nuisances) on every call, so no call depends on which wrapper ran
  before it.
- The project fiducial point lives in this module as plain
  constants (roman_B1_1, ...), shared by every notebook; a notebook
  overrides any of them per call (nw.C_ss_tomo_limber(ell=ell,
  omegam=x)) or imports the names for its own sweeps.
- The few values that differ between notebooks because each mirrors
  its own yaml (the lmax of the internal C_ell tables, the angular
  binning, the nonlinear emulator choice) live in _CONFIG and are
  set once per notebook with configure().

Every wrapper accepts the same accuracy arguments and combines them the
same way (_set_state): CLAccuracyBoost is multiplied by AccuracyBoost,
the integration accuracy grows by |3 (CLAccuracyBoost - 1)|, and the
C_ell table reaches lmax + 20000 (CLAccuracyBoost - 1).

Arguments shared by the spectrum wrappers (C_ss_tomo_limber ... get_chi2
and the response functions):

  omegam, omegab, H0, ns, As_1e9, w, w0pwa = the cosmology (H0 in km/s/Mpc,
          As_1e9 = 10^9 A_s, w0pwa = w0 + wa); defaults: the fiducial
          constants below. mnu is always the module constant.
  A1, A2, BTA, shear_photoz_bias, M = source nuisance vectors, one entry
          per source bin (IA amplitudes, photo-z shifts, shear
          calibration); None = the fiducial vector.
  lens_photoz_bias, galaxy_bias_b1, galaxy_bias_b2, galaxy_bias_bmag,
  galaxy_bias_b3nl, galaxy_bias_bk = lens nuisance vectors, one entry per
          lens bin (the B1, B2, B_MAG, B3nl and BK of _set_state); None =
          the fiducial vector.
  PM    = point-mass amplitudes, one per lens bin; None = PM_FID.
  baryon_sims = name of a hydro simulation whose baryonic suppression
          multiplies the matter power, or None for none.
  allsims = HDF5 file of the hydro simulations, or None for the file
          init_cosmolike read from the dataset.
  AccuracyBoost, kmax (1/Mpc), k_per_logint, CAMBAccuracyBoost,
  CLAccuracyBoost, CLIntegrationAccuracy = accuracy settings (_set_state).
  non_linear_emul = 1 (EuclidEmulator2) or 2 (CAMB halofit); None = the
          configure()d value.
  ntheta, theta_min_arcmin, theta_max_arcmin = the angular binning of the
          real-space wrappers; None = the configure()d values.
"""

import os
import sys
from contextlib import contextmanager

import numpy as np
from getdist import IniFile

# The shared notebook utilities live in cosmolike_core, so that folder goes
# first in Python's module search list (sys.path). ROOTDIR, the cocoa/Cocoa
# folder, is set by start_cocoa.sh: a KeyError here means Cocoa was not
# started. The compiled interface is on the path already (each project's
# interface/ directory is part of the Cocoa PYTHONPATH).
sys.path.insert(0, os.environ["ROOTDIR"] + "/external_modules/code/cosmolike_core")
import cosmolike_notebook_utils as cnu
from cosmolike_notebook_utils.fisher import nonlimber_derivative_mode
import cosmolike_roman_real_interface as ci


# ----------------------------------------------------------------------
# Project fiducial point (the evaluate override of the example yamls)
# ----------------------------------------------------------------------
As_1e9 = 2.1
ns = 0.96605
H0 = 67.32
omegab = 0.04
omegam = 0.3
mnu = 0.06
w = -1.0
w0pwa = -1.0
roman_A1_1 = 0.6      # NLA amplitude
roman_A1_2 = -1.5     # NLA redshift power-law index
roman_DZ_S1 = 0.0
roman_DZ_S2 = 0.0
roman_DZ_S3 = 0.0
roman_DZ_S4 = 0.0
roman_DZ_S5 = 0.0
roman_DZ_S6 = 0.0
roman_DZ_S7 = 0.0
roman_DZ_S8 = 0.0
roman_M1 = 0.0
roman_M2 = 0.0
roman_M3 = 0.0
roman_M4 = 0.0
roman_M5 = 0.0
roman_M6 = 0.0
roman_M7 = 0.0
roman_M8 = 0.0
roman_DZ_L1 = 0.0
roman_DZ_L2 = 0.0
roman_DZ_L3 = 0.0
roman_DZ_L4 = 0.0
roman_DZ_L5 = 0.0
roman_DZ_L6 = 0.0
roman_DZ_L7 = 0.0
roman_DZ_L8 = 0.0
roman_B1_1 = 1.18
roman_B1_2 = 1.40
roman_B1_3 = 1.55
roman_B1_4 = 1.71
roman_B1_5 = 1.90
roman_B1_6 = 2.15
roman_B1_7 = 2.52
roman_B1_8 = 2.44
roman_PM1 = 0.0
roman_PM2 = 0.0
roman_PM3 = 0.0
roman_PM4 = 0.0
roman_PM5 = 0.0
roman_PM6 = 0.0
roman_PM7 = 0.0
roman_PM8 = 0.0

# default nuisance vectors built from the constants above; wrappers
# take None and fall back to these, so a call overrides one vector
# without retyping the rest
A1_FID = [roman_A1_1, roman_A1_2, 0, 0, 0, 0, 0, 0]
A2_FID = [0, 0, 0, 0, 0, 0, 0, 0]
BTA_FID = [0, 0, 0, 0, 0, 0, 0, 0]
SHEAR_PHOTOZ_FID = [roman_DZ_S1, roman_DZ_S2, roman_DZ_S3, roman_DZ_S4,
                    roman_DZ_S5, roman_DZ_S6, roman_DZ_S7, roman_DZ_S8]
M_FID = [roman_M1, roman_M2, roman_M3, roman_M4,
         roman_M5, roman_M6, roman_M7, roman_M8]
LENS_PHOTOZ_FID = [roman_DZ_L1, roman_DZ_L2, roman_DZ_L3, roman_DZ_L4,
                   roman_DZ_L5, roman_DZ_L6, roman_DZ_L7, roman_DZ_L8]
B1_FID = [roman_B1_1, roman_B1_2, roman_B1_3, roman_B1_4,
          roman_B1_5, roman_B1_6, roman_B1_7, roman_B1_8]
ZEROS8 = [0, 0, 0, 0, 0, 0, 0, 0]
PM_FID = [roman_PM1, roman_PM2, roman_PM3, roman_PM4,
          roman_PM5, roman_PM6, roman_PM7, roman_PM8]

# ----------------------------------------------------------------------
# Per-notebook configuration
# ----------------------------------------------------------------------
# The notebooks share these values, except lmax: EXAMPLE_EVALUATE1
# (cosmic shear) uses 75000, EXAMPLE_EVALUATE2/3 (3x2pt) use 100000.
# Two choices are more accurate than likelihood/combo_3x2pt.yaml. They
# stay until a check in tests/data_vector supports a change:
#   - nonlimber_accuracyboost is 4.0 here and 1.0 in the yaml;
#   - both early exits are off here (0.0); the yaml uses 0.001 (gg) and
#     0.0002 (gs).
_CONFIG = {
    # Galaxy projection choices (nonlimber_accuracyboost: see above).
    "nonlimber_accuracyboost": 4.0,
    "adopt_limber_gs": 0,
    "adopt_limber_ss": 1,
    "adopt_limber_gg": 0,
    "include_HOD_GX": 0,
    "include_halo_IA": 0,
    "nonlimber_lowrank_gg": 0,
    "nonlimber_lowrank_rank": 5,
    "nonlimber_lowrank_lmax": 200,
    # Base early-exit tolerances; Fisher reads temporarily use zero.
    "nonlimber_tolerance_gg": 0.0,
    "nonlimber_tolerance_gs": 0.0,
    "nonlimber_tolerance_ss": 0.0002,
    # FKEM multipole cap, separate from the low-rank engine cap.
    "lmax_nonlimber": 225,
    # Upper redshift, independent of sampling; matches this project YAML.
    "nonlimber_zmax": 4.5,
    "lmax": 100000,             # base of the internal C_ell tables
    "ntheta": 15,               # angular bins of the real-space vector
    "theta_min_arcmin": 2.5,
    "theta_max_arcmin": 250.0,
    "non_linear_emul": 2,       # 1 = EuclidEmulator2, 2 = halofit
    "path": "../../external_modules/data/roman_real",
    "data_file": "example1.dataset",
    "ggl_exclude": [[6, 0], [7, 0], [7, 1]],
    "IA_model": 0,
    "IA_redshift_evolution": 3,
    "IA_code": 0,               # 0 = C FASTPT (NLA always uses 0)
    "bias_model": [0, 0, 0, 1, 0, 0],
    # n(z) conventions, mirroring the likelihood yaml keys: interpolation
    # 0 = cubic spline, 1 = linear, 2+ = Steffen (monotone); z column
    # 0 = Z_LOW (left bin edges), 1 = Z_MID (sample points)
    "photoz_histogram_akima": 0,
    "photoz_histogram_akima_factor": 3,  # 3, 5 or 7; independent of accuracy
    "photoz_interpolation_type": 0,
    "photoz_zmid_convention": 0,
    # C-FAST-PT internal (convolution) grid / output grid; 1.0 = equal
    "internal_accuracyboost": 1.0,

}

# filled by init_cosmolike: the HDF5 file with every hydro simulation
# used by init_baryons_contamination
allsims = None
_DATA_BINNING = None

# A Fisher scope supplies the numerical controls measured by the project's
# convergence check. Ordinary predictions keep their own argument defaults.
_FISHER_ACCURACY = None


@contextmanager
def fisher_accuracy(settings):
    """Apply separate CAMB and native controls to notebook derivatives.

    The notebook writes the measured controls explicitly in its Fisher
    cell. Calls inside this scope use AccuracyBoost=1: the settings already
    include the desired CAMB and native refinements.

    Arguments:
      settings = dictionary with native_global_boost, integration, radial,
                 native_lmax, CAMB_AccuracyBoost, CAMB_transfer_kmax,
                 CAMB_k_per_logint and CAMB_lens_potential_accuracy, as recorded
                 by the project's FoM convergence check.

    Returns:
      A context manager that yields no value.

    Side effects:
      Sets the native controls and disables both non-Limber early exits.
      Restores the enclosing Fisher scope or the ordinary settings on exit,
      including when a derivative raises an exception.
    """
    global _FISHER_ACCURACY
    previous = _FISHER_ACCURACY
    _FISHER_ACCURACY = dict(settings)
    try:
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=settings["radial"])
        ci.init_ntable_lmax(lmax=settings["native_lmax"])
        cnu.set_notebook_accuracy(
            ci,
            accuracy_boost=settings["native_global_boost"],
            integration_accuracy=settings["integration"],
            internal_accuracyboost=_CONFIG["internal_accuracyboost"],
        )
        with nonlimber_derivative_mode(
            interface=ci,
            production_gg=0.0 if previous else _CONFIG["nonlimber_tolerance_gg"],
            production_gs=0.0 if previous else _CONFIG["nonlimber_tolerance_gs"],
            production_ss=0.0 if previous else _CONFIG["nonlimber_tolerance_ss"],
        ):
            yield
    finally:
        _FISHER_ACCURACY = previous
        if previous is None:
            ci.init_nonlimber_accuracy_boost(
                nonlimber_boost=float(_CONFIG["nonlimber_accuracyboost"]),
            )
            ci.init_ntable_lmax(lmax=int(_CONFIG["lmax"]))
            cnu.set_notebook_accuracy(
                ci,
                accuracy_boost=1.0,
                integration_accuracy=0,
                internal_accuracyboost=_CONFIG["internal_accuracyboost"],
            )
        else:
            ci.init_nonlimber_accuracy_boost(nonlimber_boost=previous["radial"])
            ci.init_ntable_lmax(lmax=previous["native_lmax"])
            cnu.set_notebook_accuracy(
                ci,
                accuracy_boost=previous["native_global_boost"],
                integration_accuracy=previous["integration"],
                internal_accuracyboost=_CONFIG["internal_accuracyboost"],
            )


def configure(**overrides):
    """Sets this notebook's yaml-mirroring values, once per notebook.

    Every keyword must already exist in _CONFIG; an unknown name is
    almost always a typo, so it raises instead of being stored
    silently. Options read by init_cosmolike (the dataset, the
    intrinsic-alignment model and the Limber choices, for example) take
    effect at the next init_cosmolike call.

    The endpoint can also change after initialization. Updating the compiled
    setting here makes the next prediction rebuild the affected projections,
    including helpers that prepare CAMB directly instead of using _set_state.
    It must be finite and at least 4.0; invalid values leave _CONFIG intact.

    Arguments:
      overrides = keyword form of any _CONFIG entry, e.g. configure(lmax=70000).

    Returns:
      nothing; later wrapper calls read the stored values.

    Raises:
      KeyError naming the unknown keyword and the valid names.
      ValueError for a nonfinite endpoint or one below 4.0.
    """
    if "nonlimber_zmax" in overrides:
        endpoint = float(overrides["nonlimber_zmax"])
        if not np.isfinite(endpoint) or 4.0 > endpoint:
            raise ValueError(f"nonlimber_zmax = {endpoint}; choose a finite value >= 4.0")

    if overrides.get("photoz_histogram_akima", 0) not in (0, 1):
        raise ValueError("photoz_histogram_akima must be 0 or 1")

    for name, value in overrides.items():
        if name not in _CONFIG:
            raise KeyError(
                f"configure() got unknown option '{name}'; valid options: "
                + ", ".join(sorted(_CONFIG)),
            )
        _CONFIG[name] = value
    if "nonlimber_zmax" in overrides:
        ci.init_nonlimber_zmax(zmax=endpoint)


def init_cosmolike(
    CLprobe=None,     # probe set ("xi", "3x2pt", ...); None skips init_probes
    with_data=False,  # True also loads covariance, mask and data vector
    lmax=None,        # base lmax of the C_ell tables; None = _CONFIG
):
    """Set up the compiled interface once per notebook session.

    Reads the project's .dataset file (the small text file listing
    the n(z), covariance, mask, and data-vector files), then runs
    the interface init sequence every notebook shares: the excluded
    ggl pairs, the angular binning, the n(z) tables, and the IA
    model. The chi2 machinery (probes, covariance, mask, data
    vector) only loads when asked, because the plotting-only
    notebooks never need it.

    Arguments:
      CLprobe   = "xi", "3x2pt", ... to select the probe set and (except for
                  "xi") the galaxy-bias model, or None to skip init_probes for a
                  plotting-only session.
      with_data = True also loads covariance, mask, and data vector, which
                  get_chi2 and compute_probes need.
      lmax      = base lmax of the internal C_ell tables, or None for the
                  configure()d value.

    Returns:
      the parsed IniFile, for notebooks that read extra entries.

    Side effects:
      replaces the compiled interface's global state and sets this
      module's allsims to the hydro-simulation file of the dataset.
    """
    global allsims, _DATA_BINNING
    if lmax is None:
        lmax = _CONFIG["lmax"]
    ini = IniFile(os.path.normpath(os.path.join(_CONFIG["path"], _CONFIG["data_file"])))
    _DATA_BINNING = (
        int(ini.int("n_theta")),
        ini.float("theta_min_arcmin"),
        ini.float("theta_max_arcmin"),
    )
    allsims = ini.relativeFileName('all_sims_hdf5_file')
    ci.initial_setup()
    ci.init_nonlimber_zmax(zmax=float(_CONFIG["nonlimber_zmax"]))
    ci.init_nonlimber_tolerance(
        gg_tol=float(_CONFIG["nonlimber_tolerance_gg"]),
        gs_tol=float(_CONFIG["nonlimber_tolerance_gs"]),
    )
    ci.init_nonlimber_tolerance_ss(ss_tol=float(_CONFIG["nonlimber_tolerance_ss"]))
    ci.init_lmax_nonlimber(lmax=int(_CONFIG["lmax_nonlimber"]))
    ci.init_nonlimber_accuracy_boost(
        nonlimber_boost=float(_CONFIG["nonlimber_accuracyboost"]),
    )
    ci.init_lowrank_nonlimber_gg(
        flag=int(_CONFIG["nonlimber_lowrank_gg"]),
        nrank=int(_CONFIG["nonlimber_lowrank_rank"]),
        lmax=int(_CONFIG["nonlimber_lowrank_lmax"]),
    )
    ci.init_adopt_limber_gs(adopt_limber_gs=int(_CONFIG["adopt_limber_gs"]))
    ci.init_adopt_limber_ss(adopt_limber_ss=int(_CONFIG["adopt_limber_ss"]))
    ci.init_adopt_limber_gg(adopt_limber_gg=int(_CONFIG["adopt_limber_gg"]))
    ci.init_include_HOD_GX(include_HOD_GX=int(_CONFIG["include_HOD_GX"]))
    ci.init_include_halo_IA(include_halo_IA=int(_CONFIG["include_halo_IA"]))
    # flatten() turns the [[lens, source], ...] pair list into the
    # flat [l0, s0, l1, s1, ...] array the C layer expects
    ci.init_ggl_exclude(np.array(_CONFIG["ggl_exclude"], dtype=np.intc).flatten())
    if CLprobe is not None:
        ci.init_probes(possible_probes=CLprobe)
    ci.init_binning(
        int(ini.int("n_theta")),
        ini.float("theta_min_arcmin"),
        ini.float("theta_max_arcmin"),
    )
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_IA(
        ia_model=int(_CONFIG["IA_model"]),
        ia_redshift_evolution=int(_CONFIG["IA_redshift_evolution"]),
        ia_code=int(_CONFIG["IA_code"]),
    )
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=ini.relativeFileName('nz_lens_file'),
        lens_ntomo=int(ini.int("lens_ntomo")),
        source_multihisto_file=ini.relativeFileName('nz_source_file'),
        source_ntomo=int(ini.int("source_ntomo")),
    )
    if with_data:
        ci.init_data_real(
            ini.relativeFileName('cov_file'),
            ini.relativeFileName('mask_file'),
            ini.relativeFileName('data_file'),
        )
    if CLprobe is not None and "xi" != CLprobe:
        ci.init_bias(bias_model=_CONFIG["bias_model"])
    ci.init_ntable_lmax(lmax=int(lmax))
    ci.init_photoz_conventions(
        int(_CONFIG["photoz_interpolation_type"]),
        int(_CONFIG["photoz_zmid_convention"]),
    )
    # init_fpt_internal_boost comes first, as in the likelihood: this is
    # the first init_accuracy_boost after initial_setup, which stores
    # the C-FAST-PT internal grid fraction (internal_accuracyboost) it
    # finds as the base every later call multiplies by the boost; called
    # the other way round, the base would be the C default 0.5 that
    # initial_setup restores
    ci.init_fpt_internal_boost(float(_CONFIG["internal_accuracyboost"]))
    ci.init_accuracy_boost(1.0, int(1))
    return ini


def _set_state(
    omegam,                  # total matter density today, Omega_m
    omegab,                  # baryon density today, Omega_b
    H0,                      # Hubble constant today [km/s/Mpc]
    ns,                      # primordial spectral index, n_s
    As_1e9,                  # 10^9 A_s, primordial amplitude
    w,                       # dark-energy equation of state today, w0
    w0pwa,                   # w0 + wa (equal to w when wa = 0)
    AccuracyBoost,           # overall accuracy multiplier (CAMB and CosmoLike)
    kmax,                    # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint,            # CAMB wavenumbers per log interval
    CAMBAccuracyBoost,       # CAMB accuracy multiplier
    CLAccuracyBoost,         # CosmoLike table-density multiplier
    CLIntegrationAccuracy,   # CosmoLike integration-accuracy level
    non_linear_emul,         # nonlinear P(k): 1 = EE2, 2 = halofit
    binning=None,            # (ntheta, theta_min, theta_max) or None for dataset bins
    M=None,                  # shear calibration m per source bin; None skips
    shear_photoz_bias=None,  # source photo-z shifts per bin; None skips
    A1=None,                 # IA amplitude slots; None skips the IA setter
    A2=None,                 # TATT tidal-torquing slots
    BTA=None,                # TATT density-weighting slots b_TA
    lens_photoz_bias=None,   # lens photo-z shifts per bin; None skips
    B1=None,                 # linear bias b1 per lens bin; None skips the bias group
    B2=None,                 # second-order bias b2, one per lens bin
    B_MAG=None,              # magnification bias, one per lens bin
    B3nl=None,               # third-order nonlocal bias, one per lens bin
    BK=None,                 # k^2 (derivative) bias, one per lens bin
    PM=None,                 # point-mass amplitudes per lens bin; None skips
    baryon_sims=None,        # hydro simulation for P(k); None resets baryons
    allsims_file=None,       # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Runs CAMB and pushes one complete state into the interface.

    This is the body every wrapper shares. The compiled interface
    keeps global state, so the sequence rebuilds everything a
    spectrum call reads: the accuracy folds and lookup tables, the
    binning when a real-space probe asked for it, the cosmology
    (power spectra, growth, distances from one CAMB run), and each
    nuisance group whose vectors were passed. A group passed as None
    is skipped, which leaves that part of the state at whatever the
    interface holds (a cosmic-shear wrapper never touches galaxy
    bias).

    Arguments:
      omegam, omegab, H0, ns, As_1e9, w, w0pwa, AccuracyBoost, kmax,
      k_per_logint, CAMBAccuracyBoost, CLAccuracyBoost, non_linear_emul
               = the cosmology and accuracy arguments, forwarded to
                 cnu.get_camb_cosmology together with the module
                 constant mnu (kmax in 1/Mpc, before the CAMB boost;
                 see its docstring for the grids).
      CLIntegrationAccuracy = cosmolike's integration accuracy before
                 the boost rule below.
      binning  = (ntheta, theta_min_arcmin, theta_max_arcmin) to
                 re-run init_binning (the real-space wrappers), or
                 None for the loaded dataset's binning.
      M, shear_photoz_bias, A1, A2, BTA = shear nuisance vectors
                 (M and the photo-z shifts gate the shear setters;
                 A1 gates the IA setter).
      lens_photoz_bias, B1, B2, B_MAG, B3nl, BK = clustering
                 nuisance vectors; passing them also selects the
                 configured galaxy-bias model.
      PM       = point-mass amplitudes, one per lens bin, or None.
      baryon_sims = a hydro simulation name to contaminate the
                 matter power with, or None to reset that state.
      allsims_file = HDF5 file for baryon_sims, or None for the one
                 init_cosmolike recorded.

    Returns:
      nothing; the interface state is the result.
    """
    explicit = _FISHER_ACCURACY is not None
    if explicit and 1.0 != AccuracyBoost:
        raise ValueError("Use AccuracyBoost=1 inside fisher_accuracy.")
    ci.init_nonlimber_zmax(zmax=float(_CONFIG["nonlimber_zmax"]))
    lens_accuracy = 1.0
    if explicit:
        CLAccuracyBoost = _FISHER_ACCURACY["native_global_boost"]
        CLIntegrationAccuracy = _FISHER_ACCURACY["integration"]
        CAMBAccuracyBoost = _FISHER_ACCURACY["CAMB_AccuracyBoost"]
        kmax = _FISHER_ACCURACY["CAMB_transfer_kmax"]
        k_per_logint = _FISHER_ACCURACY["CAMB_k_per_logint"]
        lens_accuracy = _FISHER_ACCURACY["CAMB_lens_potential_accuracy"]
    (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    ) = cnu.get_camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        AccuracyBoost=AccuracyBoost,
        kmax=kmax,
        k_per_logint=k_per_logint,
        CAMBAccuracyBoost=CAMBAccuracyBoost,
        CLAccuracyBoost=CLAccuracyBoost,
        non_linear_emul=non_linear_emul,
        camb_grid_reference_boost=1.05,
        lens_potential_accuracy=lens_accuracy,
        explicit_accuracy=explicit,
    )
    # the accuracy rule shared by every wrapper: the overall boost
    # multiplies the cosmolike boost, and the integration accuracy and
    # the C_ell table length grow with it
    if explicit:
        lmax = _FISHER_ACCURACY["native_lmax"]
    else:
        CLAccuracyBoost = CLAccuracyBoost * AccuracyBoost
        CLIntegrationAccuracy = max(0, CLIntegrationAccuracy + abs(3*(CLAccuracyBoost - 1.0)))
        lmax = int(_CONFIG["lmax"] + 20000*(CLAccuracyBoost - 1))
    ci.init_ntable_lmax(lmax=lmax)
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_photoz_conventions(
        int(_CONFIG["photoz_interpolation_type"]),
        int(_CONFIG["photoz_zmid_convention"]),
    )
    cnu.set_notebook_accuracy(
        ci,
        accuracy_boost=CLAccuracyBoost,
        integration_accuracy=int(CLIntegrationAccuracy),
        internal_accuracyboost=_CONFIG["internal_accuracyboost"],
    )
    if binning is None:
        binning = _DATA_BINNING
    if binning is not None:
        ci.init_binning(
            ntheta_bins=int(binning[0]),
            theta_min_arcmin=binning[1],
            theta_max_arcmin=binning[2],
        )
    if B1 is not None:
        ci.init_bias(bias_model=_CONFIG["bias_model"])
    # the growth table has its own z grid (z_growth, the dense 1D grid
    # cut at the last z_2D node), handed over as z_G, as the likelihood
    # does
    ci.set_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        log10k_2D=log10k_interp_2D,
        z_2D=z_interp_2D,
        lnP_linear=lnPL,
        lnP_nonlinear=lnPNL,
        G=G_growth,
        z_G=z_growth,
        z_1D=z_interp_1D,
        chi=chi,
        omegan2=omegan2,
        lnP_linear_cb=lnPL_cb,
    )
    if M is not None:
        ci.set_nuisance_shear_calib(M=M)
    if shear_photoz_bias is not None:
        ci.set_nuisance_shear_photoz(bias=shear_photoz_bias)
    if lens_photoz_bias is not None:
        ci.set_nuisance_clustering_photoz(bias=lens_photoz_bias)
    if B1 is not None:
        ci.set_nuisance_bias(
            B1=B1,
            B2=B2,
            B_MAG=B_MAG,
            B3nl=B3nl,
            BK=BK,
        )
    if A1 is not None:
        ci.set_nuisance_ia(
            A1=A1,
            A2=A2,
            B_TA=BTA,
        )
    if PM is not None:
        ci.set_point_mass(PMV=PM)
    if baryon_sims is None:
        ci.reset_bary_struct()
    else:
        if allsims_file is None:
            allsims_file = allsims
        ci.init_baryons_contamination(sim=baryon_sims, allsims=allsims_file)


def _shear_defaults(
    M,                  # shear calibration m per source bin, or None
    shear_photoz_bias,  # source photo-z shifts per bin, or None
    A1,                 # IA amplitude slots, or None
    A2,                 # TATT tidal-torquing slots, or None
    BTA,                # TATT density-weighting slots b_TA, or None
):
    """Replaces None shear vectors with the fiducial ones.

    Returns:
      (M, shear_photoz_bias, A1, A2, BTA), in the argument order.
    """
    if M is None:
        M = M_FID
    if shear_photoz_bias is None:
        shear_photoz_bias = SHEAR_PHOTOZ_FID
    if A1 is None:
        A1 = A1_FID
    if A2 is None:
        A2 = A2_FID
    if BTA is None:
        BTA = BTA_FID
    return M, shear_photoz_bias, A1, A2, BTA


def _clustering_defaults(
    lens_photoz_bias,  # lens photo-z shifts per bin, or None
    B1,                # linear galaxy bias b1 per lens bin, or None
    B2,                # second-order bias b2 per lens bin, or None
    B_MAG,             # magnification bias per lens bin, or None
    B3nl,              # third-order nonlocal bias per lens bin, or None
    BK,                # k^2 (derivative) bias per lens bin, or None
):
    """Replaces None clustering vectors with the fiducial ones.

    B2, B_MAG, B3nl and BK default to zeros (ZEROS8).

    Returns:
      (lens_photoz_bias, B1, B2, B_MAG, B3nl, BK), in the argument order.
    """
    if lens_photoz_bias is None:
        lens_photoz_bias = LENS_PHOTOZ_FID
    if B1 is None:
        B1 = B1_FID
    if B2 is None:
        B2 = ZEROS8
    if B_MAG is None:
        B_MAG = ZEROS8
    if B3nl is None:
        B3nl = ZEROS8
    if BK is None:
        BK = ZEROS8
    return lens_photoz_bias, B1, B2, B_MAG, B3nl, BK


def C_ss_tomo_limber(
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Cosmic-shear angular power spectra (EE, BB) at multipoles ell.

    Rebuilds the full interface state (see _set_state) and evaluates
    ci.C_ss_tomo_limber. The nuisance vectors default to the module
    fiducials when passed as None.

    Arguments:
      ell = 1D array of multipoles; the rest as listed in the module
      docstring, with the shear group only (this wrapper never touches
      clustering).

    Returns:
      (EE, BB): two 3D arrays (n_ell, n_bin, n_bin), the E- and B-mode
      spectra; only the pairs (i, j) with i <= j are filled.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.C_ss_tomo_limber(l=ell)


def xi(
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Real-space shear correlations xi_plus/minus on a theta grid.

    Same state build as C_ss_tomo_limber plus a re-binning, so the
    binning can change between calls without restarting the kernel;
    the binning arguments default to the configure()d values.

    Arguments:
      as listed in the module docstring (shear group only).

    Returns:
      (theta, xi_plus, xi_minus): theta in arcmin, xi 3D arrays
      (n_theta, n_bin, n_bin).
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    (xip, xim) = ci.xi_pm_tomo()
    return (ci.get_binning_real_space(), xip, xim)


def C_gs_tomo_limber(
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Galaxy-galaxy lensing spectra C_gs at multipoles ell.

    Builds both the shear and the clustering state (the source and
    the lens samples both enter galaxy-galaxy lensing) and evaluates
    ci.C_gs_tomo_limber. Pairs dropped at init time via ggl_exclude
    come back as identically zero.

    Arguments:
      ell = 1D array of multipoles; the rest as listed in the module
      docstring.

    Returns:
      3D array (n_ell, n_lens, n_source).
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.C_gs_tomo_limber(l=ell)


def C_gg_tomo(
    ell,                      # 1D array of multipoles
    limber,                   # 1 = Limber, any other value = non-Limber
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Galaxy-clustering spectra C_gg at multipoles ell.

    Clustering state only. limber = 1 evaluates the Limber
    approximation, anything else the non-Limber computation, so the
    two can be compared on the same state.

    Arguments:
      ell = 1D array of multipoles; limber = 1 or another value (see
      above); the rest as listed in the module docstring.

    Returns:
      3D array (n_ell, n_lens, n_lens).
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    if 1 == limber:
        return ci.C_gg_tomo_limber(l=ell)
    else:
        return ci.C_gg_tomo(l=ell)


def gamma_t(
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    PM=None,                  # point-mass amplitudes, one per lens bin; None = PM_FID
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Real-space tangential shear gamma_t on a theta grid.

    Full 3x2pt nuisance state (shear, clustering, point masses) plus
    a re-binning, then ci.w_gammat_tomo.

    Arguments:
      as listed in the module docstring.

    Returns:
      (theta, gammat): theta in arcmin, gammat a 3D array
      (n_theta, n_lens, n_source).
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    if PM is None:
        PM = PM_FID
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        PM=PM,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return (ci.get_binning_real_space(), ci.w_gammat_tomo())


def w_theta(
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Real-space clustering w(theta) on a theta grid.

    Clustering state plus a re-binning, then ci.w_gg_tomo.

    Arguments:
      as listed in the module docstring (clustering group only).

    Returns:
      (theta, wtheta): theta in arcmin, wtheta a 3D array
      (n_theta, n_lens, n_lens); the panels read the diagonal.
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return (ci.get_binning_real_space(), ci.w_gg_tomo())


def get_chi2(
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    lens_photoz_bias=None,    # lens photo-z shifts, one per bin; None = fiducial
    galaxy_bias_b1=None,      # linear galaxy bias b1, one per lens bin; None = B1_FID
    galaxy_bias_b2=None,      # second-order bias b2, one per lens bin; None = zeros
    galaxy_bias_bmag=None,    # magnification bias, one per lens bin; None = zeros
    galaxy_bias_b3nl=None,    # third-order nonlocal bias, one per lens bin; None = zeros
    galaxy_bias_bk=None,      # k^2 (derivative) bias, one per lens bin; None = zeros
    PM=None,                  # point-mass amplitudes, one per lens bin; None = PM_FID
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                 # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Return the chi2 of the masked theory vector against the loaded data.

    Requires init_cosmolike(CLprobe=..., with_data=True) first: the
    probe selection fixes which blocks enter the masked vector, and
    with_data loads the covariance, mask, and data vector this chi2
    compares against. The full 3x2pt nuisance state is set every
    call; blocks outside the selected probes simply never read
    theirs (a "xi" run ignores the clustering state).

    Arguments:
      as listed in the module docstring.

    Returns:
      float chi2.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    if PM is None:
        PM = PM_FID
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    (
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    ) = _clustering_defaults(
        lens_photoz_bias,
        galaxy_bias_b1,
        galaxy_bias_b2,
        galaxy_bias_bmag,
        galaxy_bias_b3nl,
        galaxy_bias_bk,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        lens_photoz_bias=lens_photoz_bias,
        B1=galaxy_bias_b1,
        B2=galaxy_bias_b2,
        B_MAG=galaxy_bias_bmag,
        B3nl=galaxy_bias_b3nl,
        BK=galaxy_bias_bk,
        PM=PM,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    datavector = np.array(ci.compute_data_vector_masked())
    return ci.compute_chi2(datavector)


# ----------------------------------------------------------------------
# Response functions (cosmic shear)
# ----------------------------------------------------------------------
# They locate the wavenumbers k (h/Mpc) a statistic X comes from:
# dlnX/dlnk = (dX/dlnk)/X is the log-response of X to the matter power
# at k, and the cumulative response RF(k_max) is the integral of
# |dlnX/dlnk| over ln k below ln k_max divided by the full integral,
# the fraction of the response from scales k < k_max (the scale-cut
# statistic of arXiv:2011.06469, eq. 17).
def dlnC_dlss_tomo_limber(
    k,                        # 1D array of wavenumbers [h/Mpc]
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Return the response d ln C_ss / d ln k at wavenumbers k, multipoles ell.

    Shear state as in C_ss_tomo_limber, then the interface's
    response evaluation.

    Arguments:
      k = 1D array of wavenumbers in h/Mpc; ell = 1D array of
      multipoles; the rest as listed in the module docstring.

    Returns:
      array as ci.dlnC_ss_dlnk_tomo_limber returns it.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.dlnC_ss_dlnk_tomo_limber(k=k, l=ell)


def dlnxi_dlnk_pm_tomo_limber(
    k,                        # 1D array of wavenumbers [h/Mpc]
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Return the response d ln xi_pm / d ln k at wavenumbers k.

    Shear state plus a re-binning, as in xi.

    Arguments:
      k = 1D array of wavenumbers in h/Mpc; the rest as listed in the
      module docstring.

    Returns:
      (theta, dlnxip_dlnk, dlnxim_dlnk).
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    (dlnxip_dlnk, dlnxim_dlnk) = ci.dlnxi_dlnk_pm_tomo_limber(k=k)
    return (ci.get_binning_real_space(), dlnxip_dlnk, dlnxim_dlnk)


def rf_C_ss_tomo_limber(
    k,                        # 1D array of cutoffs k_max [h/Mpc]
    ell,                      # 1D array of multipoles
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Return the cumulative response RF(k_max) of C_ss.

    Shear state as in C_ss_tomo_limber, then ci.rf_C_ss_tomo_limber.

    Arguments:
      k = 1D array of k_max values in h/Mpc; ell = 1D array of
      multipoles; the rest as listed in the module docstring.

    Returns:
      array as ci.rf_C_ss_tomo_limber returns it.
    """
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    return ci.rf_C_ss_tomo_limber(k=k, l=ell)


def rf_xi_tomo_limber(
    k,                        # 1D array of cutoffs k_max [h/Mpc]
    ntheta=None,              # number of log-spaced angular bins; None = _CONFIG
    theta_min_arcmin=None,    # smallest angular bin edge [arcmin]; None = _CONFIG
    theta_max_arcmin=None,    # largest angular bin edge [arcmin]; None = _CONFIG
    omegam=omegam,            # total matter density today, Omega_m
    omegab=omegab,            # baryon density today, Omega_b
    H0=H0,                    # Hubble constant today [km/s/Mpc]
    ns=ns,                    # primordial spectral index, n_s
    As_1e9=As_1e9,            # 10^9 A_s, primordial amplitude
    w=w,                      # dark-energy equation of state today, w0
    w0pwa=w0pwa,              # w0 + wa (equal to w when wa = 0)
    A1=None,                  # IA amplitude slots (amplitude, z exponent); None = A1_FID
    A2=None,                  # TATT tidal-torquing slots; None = A2_FID
    BTA=None,                 # TATT density-weighting slots b_TA; None = BTA_FID
    shear_photoz_bias=None,   # source photo-z shifts, one per bin; None = fiducial
    M=None,                   # shear calibration m, one per source bin; None = fiducial
    baryon_sims=None,         # hydro simulation that contaminates P(k), or None
    AccuracyBoost=1.0,        # overall accuracy multiplier (CAMB and CosmoLike)
    kmax=10.0,                # largest wavenumber of the CAMB P(k) table [1/Mpc]
    k_per_logint=10,          # CAMB wavenumbers per log interval
    CAMBAccuracyBoost=1.05,    # CAMB accuracy multiplier
    CLAccuracyBoost=1.0,      # CosmoLike table-density multiplier
    CLIntegrationAccuracy=0,  # CosmoLike integration-accuracy level
    non_linear_emul=None,     # nonlinear P(k): 1 = EE2, 2 = halofit; None = _CONFIG
    allsims=None,             # HDF5 file of baryon_sims; None = init_cosmolike's file
):
    """Return the cumulative response RF(k_max) of xi_pm.

    Shear state plus a re-binning, then ci.rf_xi_tomo_limber.

    Arguments:
      k = 1D array of k_max values in h/Mpc; the rest as listed in the
      module docstring.

    Returns:
      (theta, rf_xip, rf_xim).
    """
    if ntheta is None:
        ntheta = _CONFIG["ntheta"]
    if theta_min_arcmin is None:
        theta_min_arcmin = _CONFIG["theta_min_arcmin"]
    if theta_max_arcmin is None:
        theta_max_arcmin = _CONFIG["theta_max_arcmin"]
    if non_linear_emul is None:
        non_linear_emul = _CONFIG["non_linear_emul"]
    (
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    ) = _shear_defaults(
        M,
        shear_photoz_bias,
        A1,
        A2,
        BTA,
    )
    _set_state(
        omegam,
        omegab,
        H0,
        ns,
        As_1e9,
        w,
        w0pwa,
        AccuracyBoost,
        kmax,
        k_per_logint,
        CAMBAccuracyBoost,
        CLAccuracyBoost,
        CLIntegrationAccuracy,
        non_linear_emul,
        binning=(ntheta, theta_min_arcmin, theta_max_arcmin),
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2,
        BTA=BTA,
        baryon_sims=baryon_sims,
        allsims_file=allsims,
    )
    (rf_xip, rf_xim) = ci.rf_xi_tomo_limber(k=k)
    return (ci.get_binning_real_space(), rf_xip, rf_xim)


# ----------------------------------------------------------------------
# Fisher forecasting (cosmic shear)
# ----------------------------------------------------------------------
# One flat parameter vector drives the Fisher machinery: the sampled
# cosmology, the two NLA numbers, the eight source photo-z shifts,
# and the eight shear calibrations, in this order. The names, LaTeX
# labels, and priors below index into the same vector.
FISHER_PARAM_FID = np.array(
    [As_1e9, ns, H0, omegab, omegam, roman_A1_1, roman_A1_2,
     roman_DZ_S1, roman_DZ_S2, roman_DZ_S3, roman_DZ_S4,
     roman_DZ_S5, roman_DZ_S6, roman_DZ_S7, roman_DZ_S8,
     roman_M1, roman_M2, roman_M3, roman_M4,
     roman_M5, roman_M6, roman_M7, roman_M8], dtype="float64")

FISHER_PARAM_NAMES = [
    "As_1e9", "ns", "H0", "omegab", "omegam", "roman_A1_1", "roman_A1_2",
    "zshift_1", "zshift_2", "zshift_3", "zshift_4", "zshift_5",
    "zshift_6", "zshift_7", "zshift_8",
    "M_1", "M_2", "M_3", "M_4", "M_5", "M_6", "M_7", "M_8",
]

FISHER_PARAM_LABELS = [
    r"10^{9} A_s", r"n_s", r"H_0", r"\Omega_b", r"\Omega_m",
    r"A_\mathrm{1IA,roman}^1", r"A_\mathrm{1IA,roman}^2",
    r"\Delta z_\mathrm{s,roman}^1", r"\Delta z_\mathrm{s,roman}^2",
    r"\Delta z_\mathrm{s,roman}^3", r"\Delta z_\mathrm{s,roman}^4",
    r"\Delta z_\mathrm{s,roman}^5", r"\Delta z_\mathrm{s,roman}^6",
    r"\Delta z_\mathrm{s,roman}^7", r"\Delta z_\mathrm{s,roman}^8",
    r"m_\mathrm{roman}^1", r"m_\mathrm{roman}^2", r"m_\mathrm{roman}^3",
    r"m_\mathrm{roman}^4", r"m_\mathrm{roman}^5", r"m_\mathrm{roman}^6",
    r"m_\mathrm{roman}^7", r"m_\mathrm{roman}^8",
]

# Flat priors {index: (min, max)} on the parameters without Gaussian
# priors (As_1e9, ns, H0, omegab, omegam and the two NLA numbers); they
# truncate the getdist sample clouds, so the contours stay inside them.
FISHER_FLAT_PRIORS = {
    0: (1.0000000000000002, 3.5),
    1: (0.89, 1.04),
    2: (55.0, 84.99999999999999),
    3: (0.03, 0.07),
    4: (0.20000000000000004, 0.47499999999999987),
    5: (-5.0, 5.0),
    6: (-5.0, 5.0),
}

# Gaussian priors {index: (mean, sigma)}: sigma = 0.005 on the eight shear
# calibrations M (indices 15..22) and 0.002 on the eight source photo-z
# shifts (indices 7..14)
FISHER_GAUSSIAN_PRIORS = {
    15: (0.0, 0.005), 16: (0.0, 0.005), 17: (0.0, 0.005),
    18: (0.0, 0.005), 19: (0.0, 0.005), 20: (0.0, 0.005),
    21: (0.0, 0.005), 22: (0.0, 0.005),
    7: (0.0, 0.002), 8: (0.0, 0.002), 9: (0.0, 0.002),
    10: (0.0, 0.002), 11: (0.0, 0.002), 12: (0.0, 0.002),
    13: (0.0, 0.002), 14: (0.0, 0.002),
}

# Random-number generator of the getdist sample clouds of the Fisher
# contours. Seed 0 makes a fresh kernel reproduce the same figures; being
# module-level, it makes repeated plot calls draw successive parts of one
# stream instead of identical sample noise.
_FISHER_RNG = np.random.default_rng(0)


def fisher_fiducial_point():
    """Return a fresh copy of the Fisher fiducial vector.

    A copy lets a notebook shift entries for a forecast without editing
    the module's fiducial in place.

    Returns:
      1D float64 array in the FISHER_PARAM_NAMES layout.
    """
    return FISHER_PARAM_FID.copy()


def get_dv(
    param=None,         # 1D parameter vector in a get_dv layout; None = fiducial
    AccuracyBoost=1.0,  # accuracy multiplier, applied once (see docstring)
):
    """Return the masked cosmic-shear data vector at a flat parameter vector.

    The Fisher derivatives evaluate this at shifted copies of the
    fiducial vector; the layout is the one FISHER_PARAM_NAMES
    documents. w0wa is pinned to the cosmological constant here: the
    forecast of this notebook family does not open the dark-energy
    parameters. The shear calibrations M read entries 15..22 (the
    photo-z shifts end at 14, and the M priors index 15..22).

    Arguments:
      param         = 1D float array in the FISHER_PARAM_NAMES layout, or None
                      for the fiducial vector.
      AccuracyBoost = one overall accuracy multiplier, applied once. CosmoLike's
                      table boost becomes AccuracyBoost (the CosmoLike-only
                      CLAccuracyBoost stays 1.0), and the same factor refines
                      the redshift and k grids of the CAMB power spectra handed
                      to CosmoLike. CAMB's boost becomes 1.05*(1 +
                      (AccuracyBoost - 1)/3), and get_camb_cosmology raises
                      CAMB's kmax and k_per_logint with it. The native
                      integration level becomes int(abs(3*(AccuracyBoost - 1))),
                      so AccuracyBoost = 1 keeps level 0, and the largest
                      multipole of the C_ell tables (summed into the real-space
                      correlation functions) becomes _CONFIG["lmax"] +
                      20000*(AccuracyBoost - 1).

    Returns:
      1D float64 array: the masked data vector.
    """
    if param is None:
        param = FISHER_PARAM_FID
    A1 = [param[5], param[6], 0, 0, 0, 0, 0, 0]
    shear_photoz_bias = [param[7], param[8], param[9], param[10],
                         param[11], param[12], param[13], param[14]]
    M = [param[15], param[16], param[17], param[18],
         param[19], param[20], param[21], param[22]]
    _set_state(
        param[4],
        param[3],
        param[2],
        param[1],
        param[0],
        -1.0,
        -1.0,
        AccuracyBoost,
        10.0,
        10,
        1.05,
        1.0,
        0,
        _CONFIG["non_linear_emul"],
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2_FID,
        BTA=BTA_FID,
    )
    # A stencil must not change its stopping multipole between points.
    # Restore configured bases, not the accuracy-scaled getter values.
    with nonlimber_derivative_mode(
        interface=ci,
        production_gg=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_gg"],
        production_gs=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_gs"],
        production_ss=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_ss"],
    ):
        return np.array(ci.compute_data_vector_masked(), dtype=np.float64)


def get_ddv(
    index=0,            # position of the varied parameter in the CV layout
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    CV=None,            # fiducial parameter vector; None = FISHER_PARAM_FID
    AccuracyBoost=1.0,  # forwarded to get_dv
):
    """Return the derivative of get_dv along one parameter (cnu.get_ddv).

    Five-point finite-difference stencil with relative step h around CV.

    Arguments:
      index         = position of the parameter in the FISHER_PARAM_NAMES
                      layout.
      h             = relative step (0.02 = two percent).
      CV            = fiducial parameter vector, or None for FISHER_PARAM_FID.
      AccuracyBoost = forwarded to every get_dv evaluation.

    Within fisher_accuracy, zero-centered photo-z shifts and shear
    calibrations use an absolute step of one tenth of their prior width.
    Other coordinates use h times their fiducial, or h when it is zero.

    Returns:
      1D array, d(masked data vector)/d(parameter).
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    if (_FISHER_ACCURACY is not None and index in FISHER_GAUSSIAN_PRIORS
            and np.isclose(CV[index], 0.0, atol=1e-12)):
        # Zero-centered calibration and photo-z parameters use one tenth
        # of their prior width, matching the convergence-test stencil.
        h = 0.1 * FISHER_GAUSSIAN_PRIORS[index][1]
    return cnu.get_ddv(
        get_dv,
        index=index,
        h=h,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
    )


def get_Fisher(
    CV=None,            # fiducial parameter vector; None = FISHER_PARAM_FID
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    AccuracyBoost=3.1,  # forwarded to every data-vector evaluation
    ddv=None,           # derivative function; None = get_ddv
    priors=None,        # {index: (mean, sigma)}; None = defaults
    invcov=None,        # inverse covariance; None = the loaded one
):
    """Return the Fisher matrix from the 5-point-stencil derivatives.

    Thin binding of cnu.get_Fisher to this project's data vector,
    priors, and masked inverse covariance (fetched from the
    interface when not passed, so init_cosmolike with data must
    have run).

    Arguments:
      CV            = fiducial parameter vector, or None for FISHER_PARAM_FID.
      h             = relative derivative step (see get_ddv).
      AccuracyBoost = forwarded to every data-vector evaluation.
      ddv           = derivative function, or None for get_ddv.
      priors        = {index: (mean, sigma)}, or None for
                      FISHER_GAUSSIAN_PRIORS.
      invcov        = inverse covariance of the masked data vector, or None for
                      ci.get_inv_cov_masked().

    Returns:
      the Fisher matrix, an (n_params, n_params) array.
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    if ddv is None:
        ddv = get_ddv
    if priors is None:
        priors = FISHER_GAUSSIAN_PRIORS
    if invcov is None:
        invcov = ci.get_inv_cov_masked()
    return cnu.get_Fisher(
        ddv,
        CV=CV,
        h=h,
        AccuracyBoost=AccuracyBoost,
        priors=priors,
        invcov=invcov,
    )


def get_ddv_dkit(
    index=0,                        # position of the varied parameter in the CV layout
    CV=None,                        # fiducial parameter vector; None = FISHER_PARAM_FID
    AccuracyBoost=1.0,              # forwarded to get_dv
    min_samples=7,                  # derivkit: minimum number of fitted points
    fallback_mode="poly_at_floor",  # derivkit: strategy when the fit is rejected
):
    """Return the derivative of get_dv via derivkit (cnu.get_ddv_dkit).

    derivkit fits a straight line through samples near the fiducial
    point. Its steps can be too small for a parameter whose fiducial is
    zero; see cnu.get_ddv_dkit before using such a derivative.

    Arguments:
      index, CV, AccuracyBoost = as in get_ddv.
      min_samples, fallback_mode = forwarded to derivkit (see cnu.get_ddv_dkit).

    Returns:
      1D array, d(masked data vector)/d(parameter).
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    return cnu.get_ddv_dkit(
        get_dv,
        index=index,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
        min_samples=min_samples,
        fallback_mode=fallback_mode,
    )


def get_Fisher2(
    CV=None,                        # fiducial parameter vector; None = FISHER_PARAM_FID
    AccuracyBoost=3.0,              # forwarded to every data-vector evaluation
    priors=None,                    # {index: (mean, sigma)}; None = defaults
    invcov=None,                    # inverse covariance; None = the loaded one
    min_samples=7,                  # derivkit: minimum fitted points (get_ddv_dkit)
    fallback_mode="poly_at_floor",  # derivkit: rejected-fit strategy (get_ddv_dkit)
):
    """Return the Fisher matrix from the derivkit derivatives (cnu.get_Fisher2).

    Arguments:
      CV, AccuracyBoost, priors, invcov = as in get_Fisher.
      min_samples, fallback_mode = as in get_ddv_dkit.

    Returns:
      the Fisher matrix, an (n_params, n_params) array.
    """
    if CV is None:
        CV = FISHER_PARAM_FID
    if priors is None:
        priors = FISHER_GAUSSIAN_PRIORS
    if invcov is None:
        invcov = ci.get_inv_cov_masked()
    return cnu.get_Fisher2(
        get_dv,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
        priors=priors,
        invcov=invcov,
        min_samples=min_samples,
        fallback_mode=fallback_mode,
    )


def plot_Fisher(
    F,                 # Fisher matrix, or a list of them
    mu,                # fiducial vector (the Gaussian mean), full length
    F2=None,           # second Fisher matrix (or list), drawn after F; or None
    root=None,         # getdist chain root to overlay, or None
    select=None,       # parameter indices to show; None = all
    labels=None,       # LaTeX labels; None = FISHER_PARAM_LABELS
    names=None,        # getdist names; None = FISHER_PARAM_NAMES
    filled=True,       # True fills the 2D contours
    flat_priors=None,  # {position in select: (min, max)}; None = defaults
    chain_names=None,  # legend labels, one per drawn set, or None
):
    """Draw the Fisher contour triangle via getdist (cnu.plot_Fisher).

    labels, names and flat_priors default to this module's
    FISHER_PARAM_LABELS, FISHER_PARAM_NAMES and FISHER_FLAT_PRIORS; the
    sample clouds come from _FISHER_RNG. The other arguments are those of
    cnu.plot_Fisher.

    Returns:
      the getdist subplot plotter holding the figure.
    """
    if labels is None:
        labels = FISHER_PARAM_LABELS
    if names is None:
        names = FISHER_PARAM_NAMES
    if flat_priors is None:
        flat_priors = FISHER_FLAT_PRIORS
    return cnu.plot_Fisher(
        F,
        mu,
        F2=F2,
        root=root,
        select=select,
        labels=labels,
        names=names,
        filled=filled,
        flat_priors=flat_priors,
        chain_names=chain_names,
        rng=_FISHER_RNG,
    )


# ----------------------------------------------------------------------
# Fisher forecasting with free dark energy (w0, wa)
# ----------------------------------------------------------------------
# The FoM-noise estimate of the notebooks (cnu.get_stencil_noise,
# cnu.get_fom_noise_weights, cnu.predict_fom_noise) is quoted for the
# dark-energy figure of merit FoM(w0, wa), so its Fisher matrices need
# w0 and wa among the parameters. The layouts below open them; the
# cosmological-constant layout above (FISHER_PARAM_NAMES) stays as it is
# for the Fisher sections that pin w0 = -1, wa = 0.
#
# Two layouts, both with the cosmology first and w0, wa at indices 5
# and 6, so the pair of the figure of merit has the same indices in
# both:
#   - FISHER_W0WA_*: cosmic shear (EXAMPLE_EVALUATE1), 25 parameters:
#     the 7 cosmological ones, the two NLA numbers, the 8 source photo-z
#     shifts and the 8 shear calibrations;
#   - FISHER_3X2PT_*: 3x2pt (EXAMPLE_EVALUATE2), 33 parameters: the 25
#     above and the 8 linear lens biases b_1. The lens photo-z shifts are
#     the source ones (EXAMPLE_EVALUATE2.yaml sets
#     roman_DZ_L<i> = roman_DZ_S<i>, lens = source), so one shift moves
#     both n(z) of bin i.
# The fiducial wa = 0 sits at |p0| <= 1e-12, so cnu.get_ddv and
# cnu.get_stencil_noise step it by the absolute amount h; every other
# parameter with a nonzero fiducial takes the relative step h p0. The
# neutrino mass stays at the module constant mnu = 0.06 eV, matching
# the fixed value in EXAMPLE_EVALUATE2.yaml and the Fisher benchmark.
FISHER_W0WA_PARAM_FID = np.array(
    [As_1e9, ns, H0, omegab, omegam, w, w0pwa - w,
     roman_A1_1, roman_A1_2,
     roman_DZ_S1, roman_DZ_S2, roman_DZ_S3, roman_DZ_S4,
     roman_DZ_S5, roman_DZ_S6, roman_DZ_S7, roman_DZ_S8,
     roman_M1, roman_M2, roman_M3, roman_M4,
     roman_M5, roman_M6, roman_M7, roman_M8], dtype="float64")

FISHER_W0WA_PARAM_NAMES = [
    "As_1e9", "ns", "H0", "omegab", "omegam", "w0", "wa",
    "roman_A1_1", "roman_A1_2",
    "zshift_1", "zshift_2", "zshift_3", "zshift_4", "zshift_5",
    "zshift_6", "zshift_7", "zshift_8",
    "M_1", "M_2", "M_3", "M_4", "M_5", "M_6", "M_7", "M_8",
]

FISHER_W0WA_PARAM_LABELS = [
    r"10^{9} A_s", r"n_s", r"H_0", r"\Omega_b", r"\Omega_m",
    r"w_0", r"w_a",
    r"A_\mathrm{1IA,roman}^1", r"A_\mathrm{1IA,roman}^2",
    r"\Delta z_\mathrm{s,roman}^1", r"\Delta z_\mathrm{s,roman}^2",
    r"\Delta z_\mathrm{s,roman}^3", r"\Delta z_\mathrm{s,roman}^4",
    r"\Delta z_\mathrm{s,roman}^5", r"\Delta z_\mathrm{s,roman}^6",
    r"\Delta z_\mathrm{s,roman}^7", r"\Delta z_\mathrm{s,roman}^8",
    r"m_\mathrm{roman}^1", r"m_\mathrm{roman}^2", r"m_\mathrm{roman}^3",
    r"m_\mathrm{roman}^4", r"m_\mathrm{roman}^5", r"m_\mathrm{roman}^6",
    r"m_\mathrm{roman}^7", r"m_\mathrm{roman}^8",
]

# Gaussian priors {index: (mean, sigma)} of EXAMPLE_EVALUATE1.yaml and
# EXAMPLE_EVALUATE2.yaml: sigma = 0.002 on the eight source photo-z
# shifts (indices 9..16) and 0.005 on the eight shear calibrations
# (indices 17..24). Both layouts hold these entries at these indices.
FISHER_W0WA_GAUSSIAN_PRIORS = {
    9: (0.0, 0.002), 10: (0.0, 0.002), 11: (0.0, 0.002),
    12: (0.0, 0.002), 13: (0.0, 0.002), 14: (0.0, 0.002),
    15: (0.0, 0.002), 16: (0.0, 0.002),
    17: (0.0, 0.005), 18: (0.0, 0.005), 19: (0.0, 0.005),
    20: (0.0, 0.005), 21: (0.0, 0.005), 22: (0.0, 0.005),
    23: (0.0, 0.005), 24: (0.0, 0.005),
}

# Flat priors of the yamls on the first six parameters (As_1e9, ns, H0,
# omegab, omegam and w0), as {index: (min, max)}. They only truncate the
# getdist sample clouds of plot_Fisher. With select = [0, ..., 6] the
# positions in select equal these indices, as cnu.plot_Fisher requires.
# wa gets no box: the yamls bound w0 + wa, not wa.
FISHER_W0WA_FLAT_PRIORS = {
    0: (1.0000000000000002, 3.5),
    1: (0.89, 1.04),
    2: (55.0, 84.99999999999999),
    3: (0.03, 0.07),
    4: (0.20000000000000004, 0.47499999999999987),
    5: (-1.9999999999999998, -0.01),
}

# The 3x2pt layout: the 25 entries above followed by the eight linear
# biases b_1 of the lens bins (indices 25..32), whose yaml priors are
# flat (0.4 to 4), so they add no Gaussian prior.
FISHER_3X2PT_PARAM_FID = np.concatenate(
    (FISHER_W0WA_PARAM_FID, np.array(B1_FID, dtype="float64")))

FISHER_3X2PT_PARAM_NAMES = FISHER_W0WA_PARAM_NAMES + [
    "b1_1", "b1_2", "b1_3", "b1_4", "b1_5", "b1_6", "b1_7", "b1_8",
]

FISHER_3X2PT_PARAM_LABELS = FISHER_W0WA_PARAM_LABELS + [
    r"b_\mathrm{1,roman}^1", r"b_\mathrm{1,roman}^2",
    r"b_\mathrm{1,roman}^3", r"b_\mathrm{1,roman}^4",
    r"b_\mathrm{1,roman}^5", r"b_\mathrm{1,roman}^6",
    r"b_\mathrm{1,roman}^7", r"b_\mathrm{1,roman}^8",
]


def get_dv_w0wa(
    param=None,         # 1D vector, FISHER_W0WA_PARAM_NAMES layout; None = fiducial
    AccuracyBoost=1.0,  # accuracy multiplier, applied once (as get_dv)
):
    """Return the masked cosmic-shear data vector with w0 and wa free.

    The same evaluation as get_dv, in the FISHER_W0WA_PARAM_NAMES
    layout: w0 = param[5] and wa = param[6] reach CAMB (PPF dark
    energy) as w = w0 and w0pwa = w0 + wa.

    Arguments:
      param         = 1D float array in the FISHER_W0WA_PARAM_NAMES layout, or
                      None for FISHER_W0WA_PARAM_FID.
      AccuracyBoost = one overall accuracy multiplier, applied once. CosmoLike's
                      table boost becomes AccuracyBoost (the CosmoLike-only
                      CLAccuracyBoost stays 1.0), and the same factor refines
                      the redshift and k grids of the CAMB power spectra handed
                      to CosmoLike. CAMB's boost becomes 1.05*(1 +
                      (AccuracyBoost - 1)/3), and get_camb_cosmology raises
                      CAMB's kmax and k_per_logint with it. The native
                      integration level becomes int(abs(3*(AccuracyBoost - 1))),
                      so AccuracyBoost = 1 keeps level 0, and the largest
                      multipole of the C_ell tables (summed into the real-space
                      correlation functions) becomes _CONFIG["lmax"] +
                      20000*(AccuracyBoost - 1).

    Returns:
      1D float64 array: the masked data vector (masked entries 0).
    """
    if param is None:
        param = FISHER_W0WA_PARAM_FID
    w0 = param[5]
    wa = param[6]
    A1 = [param[7], param[8], 0, 0, 0, 0, 0, 0]
    shear_photoz_bias = [param[9], param[10], param[11], param[12],
                         param[13], param[14], param[15], param[16]]
    M = [param[17], param[18], param[19], param[20],
         param[21], param[22], param[23], param[24]]
    # positional arguments of _set_state: omegam, omegab, H0, ns, As_1e9
    # (param[4] down to param[0]), w = w0, w0pwa = w0 + wa,
    # AccuracyBoost, kmax = 10 [1/Mpc], k_per_logint = 10,
    # CAMBAccuracyBoost = 1.05, CLAccuracyBoost = 1,
    # CLIntegrationAccuracy = 0 and the configured non_linear_emul,
    # the values get_dv passes
    _set_state(
        param[4],
        param[3],
        param[2],
        param[1],
        param[0],
        w0,
        w0 + wa,
        AccuracyBoost,
        10.0,
        10,
        1.05,
        1.0,
        0,
        _CONFIG["non_linear_emul"],
        M=M,
        shear_photoz_bias=shear_photoz_bias,
        A1=A1,
        A2=A2_FID,
        BTA=BTA_FID,
    )
    # A stencil must not change its stopping multipole between points.
    # Restore configured bases, not the accuracy-scaled getter values.
    with nonlimber_derivative_mode(
        interface=ci,
        production_gg=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_gg"],
        production_gs=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_gs"],
        production_ss=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_ss"],
    ):
        return np.array(ci.compute_data_vector_masked(), dtype=np.float64)


def get_ddv_w0wa(
    index=0,            # position in the FISHER_W0WA_PARAM_NAMES layout
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    CV=None,            # fiducial vector; None = FISHER_W0WA_PARAM_FID
    AccuracyBoost=1.0,  # forwarded to get_dv_w0wa
):
    """Return the derivative of get_dv_w0wa along one parameter (cnu.get_ddv).

    Arguments:
      index         = position of the parameter in the FISHER_W0WA_PARAM_NAMES
                      layout.
      h             = relative step (0.02 = two percent); the absolute step for
                      wa, whose fiducial is 0.
      CV            = fiducial vector, or None for FISHER_W0WA_PARAM_FID.
      AccuracyBoost = forwarded to every get_dv_w0wa evaluation.

    Within fisher_accuracy, zero-centered photo-z shifts and shear
    calibrations use an absolute step of one tenth of their prior width.
    Other coordinates use h times their fiducial, or h when it is zero.

    Returns:
      1D array, d(masked data vector)/d(parameter).
    """
    if CV is None:
        CV = FISHER_W0WA_PARAM_FID
    if (_FISHER_ACCURACY is not None and index in FISHER_W0WA_GAUSSIAN_PRIORS
            and np.isclose(CV[index], 0.0, atol=1e-12)):
        # Zero-centered calibration and photo-z parameters use one tenth
        # of their prior width, matching the convergence-test stencil.
        h = 0.1 * FISHER_W0WA_GAUSSIAN_PRIORS[index][1]
    return cnu.get_ddv(
        get_dv_w0wa,
        index=index,
        h=h,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
    )


def get_dv_3x2pt(
    param=None,         # 1D vector, FISHER_3X2PT_PARAM_NAMES layout; None = fiducial
    AccuracyBoost=1.0,  # accuracy multiplier, applied once (as get_dv)
):
    """Return the masked 3x2pt data vector with w0 and wa free.

    The FISHER_3X2PT_PARAM_NAMES layout: the cosmic-shear entries of
    get_dv_w0wa, then the linear lens biases b_1 (param[25:33]). Each
    photo-z shift moves the source and the lens n(z) of its bin
    (lens = source, as in EXAMPLE_EVALUATE2.yaml). The other lens
    nuisances keep the values get_chi2 uses: b_2, b_mag, b_3nl and b_k
    at 0 and the point-mass amplitudes at PM_FID. The probes in the
    vector are the ones init_cosmolike selected (CLprobe="3x2pt",
    with_data=True for the mask).

    Arguments:
      param         = 1D float array in the FISHER_3X2PT_PARAM_NAMES layout, or
                      None for FISHER_3X2PT_PARAM_FID.
      AccuracyBoost = the same once-applied accuracy multiplier as in
                      get_dv_w0wa, with the same derived CAMB boost, integration
                      level and C_ell multipole cap.

    Returns:
      1D float64 array: the masked data vector (masked entries 0).
    """
    if param is None:
        param = FISHER_3X2PT_PARAM_FID
    w0 = param[5]
    wa = param[6]
    A1 = [param[7], param[8], 0, 0, 0, 0, 0, 0]
    photoz_bias = [param[9], param[10], param[11], param[12],
                   param[13], param[14], param[15], param[16]]
    M = [param[17], param[18], param[19], param[20],
         param[21], param[22], param[23], param[24]]
    B1 = [param[25], param[26], param[27], param[28],
          param[29], param[30], param[31], param[32]]
    # the same positional arguments as get_dv_w0wa; the lens photo-z
    # shifts are the source ones (lens = source)
    _set_state(
        param[4],
        param[3],
        param[2],
        param[1],
        param[0],
        w0,
        w0 + wa,
        AccuracyBoost,
        10.0,
        10,
        1.05,
        1.0,
        0,
        _CONFIG["non_linear_emul"],
        M=M,
        shear_photoz_bias=photoz_bias,
        A1=A1,
        A2=A2_FID,
        BTA=BTA_FID,
        lens_photoz_bias=photoz_bias,
        B1=B1,
        B2=ZEROS8,
        B_MAG=ZEROS8,
        B3nl=ZEROS8,
        BK=ZEROS8,
        PM=PM_FID,
    )
    # A stencil must not change its stopping multipole between points.
    # Restore configured bases, not the accuracy-scaled getter values.
    with nonlimber_derivative_mode(
        interface=ci,
        production_gg=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_gg"],
        production_gs=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_gs"],
        production_ss=0.0 if _FISHER_ACCURACY is not None
            else _CONFIG["nonlimber_tolerance_ss"],
    ):
        return np.array(ci.compute_data_vector_masked(), dtype=np.float64)


def get_ddv_3x2pt(
    index=0,            # position in the FISHER_3X2PT_PARAM_NAMES layout
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    CV=None,            # fiducial vector; None = FISHER_3X2PT_PARAM_FID
    AccuracyBoost=1.0,  # forwarded to get_dv_3x2pt
):
    """Return the derivative of get_dv_3x2pt along one parameter (cnu.get_ddv).

    Arguments:
      index            = position of the parameter in the
                         FISHER_3X2PT_PARAM_NAMES layout.
      h, AccuracyBoost = as in get_ddv_w0wa.
      CV               = fiducial vector, or None for FISHER_3X2PT_PARAM_FID.

    Within fisher_accuracy, zero-centered photo-z shifts and shear
    calibrations use an absolute step of one tenth of their prior width.
    Other coordinates use h times their fiducial, or h when it is zero.

    Returns:
      1D array, d(masked data vector)/d(parameter).
    """
    if CV is None:
        CV = FISHER_3X2PT_PARAM_FID
    if (_FISHER_ACCURACY is not None and index in FISHER_W0WA_GAUSSIAN_PRIORS
            and np.isclose(CV[index], 0.0, atol=1e-12)):
        # Zero-centered calibration and photo-z parameters use one tenth
        # of their prior width, matching the convergence-test stencil.
        h = 0.1 * FISHER_W0WA_GAUSSIAN_PRIORS[index][1]
    return cnu.get_ddv(
        get_dv_3x2pt,
        index=index,
        h=h,
        CV=CV,
        AccuracyBoost=AccuracyBoost,
    )


def get_Fisher_w0wa(
    CV=None,            # fiducial vector; None = FISHER_W0WA_PARAM_FID
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    AccuracyBoost=1.0,  # forwarded to every data-vector evaluation
    invcov=None,        # inverse covariance; None = the loaded one
):
    """Return the cosmic-shear Fisher matrix with w0, wa free (cnu.get_Fisher).

    Five-point-stencil derivatives of get_dv_w0wa plus the Gaussian
    priors FISHER_W0WA_GAUSSIAN_PRIORS.

    Arguments:
      CV            = fiducial vector, or None for FISHER_W0WA_PARAM_FID.
      h             = relative derivative step (absolute for wa).
      AccuracyBoost = forwarded to every data-vector evaluation.
      invcov        = inverse covariance of the masked data vector, or None for
                      ci.get_inv_cov_masked() (init_cosmolike with data must
                      have run).

    Returns:
      the Fisher matrix, a (25, 25) array in the
      FISHER_W0WA_PARAM_NAMES layout.
    """
    if CV is None:
        CV = FISHER_W0WA_PARAM_FID
    if invcov is None:
        invcov = ci.get_inv_cov_masked()
    return cnu.get_Fisher(
        get_ddv_w0wa,
        CV=CV,
        h=h,
        AccuracyBoost=AccuracyBoost,
        priors=FISHER_W0WA_GAUSSIAN_PRIORS,
        invcov=invcov,
    )


def get_Fisher_3x2pt(
    CV=None,            # fiducial vector; None = FISHER_3X2PT_PARAM_FID
    h=0.02,             # relative derivative step (absolute when the fiducial is 0)
    AccuracyBoost=1.0,  # forwarded to every data-vector evaluation
    invcov=None,        # inverse covariance; None = the loaded one
):
    """Return the 3x2pt Fisher matrix with w0, wa free (cnu.get_Fisher).

    Five-point-stencil derivatives of get_dv_3x2pt plus the Gaussian
    priors FISHER_W0WA_GAUSSIAN_PRIORS (the biases have flat priors).

    Arguments:
      CV = fiducial vector, or None for FISHER_3X2PT_PARAM_FID.
      h, AccuracyBoost, invcov = as in get_Fisher_w0wa (init_cosmolike with
          CLprobe="3x2pt" and data must have run).

    Returns:
      the Fisher matrix, a (33, 33) array in the
      FISHER_3X2PT_PARAM_NAMES layout.
    """
    if CV is None:
        CV = FISHER_3X2PT_PARAM_FID
    if invcov is None:
        invcov = ci.get_inv_cov_masked()
    return cnu.get_Fisher(
        get_ddv_3x2pt,
        CV=CV,
        h=h,
        AccuracyBoost=AccuracyBoost,
        priors=FISHER_W0WA_GAUSSIAN_PRIORS,
        invcov=invcov,
    )


# ----------------------------------------------------------------------
# Baryonic feedback via the bfmt theory block
# ----------------------------------------------------------------------
def get_baryon_suppression(
    theory_options,  # bfmt options dict, e.g. {"baryon_model": 2}
    point,           # {name: value} of the feedback parameters
    z_grid,          # redshifts of the evaluation grid
    log10k_grid,     # log10 of the wavenumbers, k in [1/Mpc]
):
    """Return the suppression S(k, z) of the bfmt theory block on a given grid.

    Builds a minimal Cobaya model (CAMB, bfmt and Cobaya's "one"
    likelihood, a constant that needs no data), requests the
    baryon_suppression product at the
    given grid (k in 1/Mpc, as the Cosmolike likelihoods send it;
    the block converts to h/Mpc internally), evaluates it at this
    module's fiducial cosmology, and returns {z: S array over k}.

    Arguments:
      theory_options      = bfmt options dict, e.g. {"baryon_model": 2}.
      point               = {parameter name: value} for the method's feedback
                            parameters, fixed in the model.
      z_grid, log10k_grid = the evaluation grid.

    Returns:
      {z: 1D S array over k}, one entry per z_grid value.
    """
    from cobaya.model import get_model
    info = {
        "likelihood": {"one": None},
        "theory": {
            # no "path" for camb: the session already imported it,
            # and cobaya accepts the loaded module as is
            "camb": {"extra_args": {"halofit_version": "mead2020",
                                    "num_massive_neutrinos": 1,
                                    "nnu": 3.046,
                                    "standard_neutrino_neff": 3.046,
                                    "dark_energy_model": "ppf"}},
            "bfmt": dict(
                {"python_path": os.environ["ROOTDIR"]
                 + "/external_modules/code/baryon_suppression"},
                **theory_options,
            ),
        },
        # tau only completes CAMB's input (it does not change P(k));
        # omch2 excludes the massive-neutrino density
        # Omega_nu h^2 = mnu (3.046/3)^0.75/94.0708, so that omegam
        # counts cold dark matter, baryons and neutrinos.
        "params": dict(
            {
 "As": {"value": As_1e9*1e-9},
 "ns": ns, "H0": H0, "mnu": mnu, "tau": 0.0543,
 "w": w,
 "ombh2": omegab*(H0/100)**2,
 "omch2": (omegam-omegab)*(H0/100)**2
          - (mnu*(3.046/3)**0.75)/94.0708,
 "omegam": {"derived": True, "latex": r"\Omega_m"},
},
            **point,
        ),
        "debug": 50,
    }
    model = get_model(info)
    model.add_requirements(
        {"baryon_suppression": {
"z": z_grid, "k": np.power(10.0, log10k_grid)}},
    )
    model.logposterior({})
    return model.provider.get_baryon_suppression()


def compute_probes(
    sup=None,  # baryon suppression on the CAMB grid, or None
    ell=None,  # multipoles of the harmonic spectra; None = default
):
    """Compute shear and ggl spectra, their real-space versions and chi2.

    Returns C_ss, C_gs, xi_+/-, gamma_t and the masked data vector, with
    optional baryonic suppression folded into the nonlinear power.

    Requires init_cosmolike(CLprobe="3x2pt", with_data=True). sup =
    None computes the dark-matter-only prediction; otherwise sup is
    the {z: S array} dictionary from get_baryon_suppression, applied
    exactly as the Cosmolike likelihoods apply it:
    lnPNL[i :: len(z_grid)] += ln S(z_i).

    Arguments:
      sup = suppression dictionary on the CAMB interpolation grid, or None.
      ell = multipoles of the returned harmonic spectra, or None for
            np.arange(25, 3000, 15).

    Returns:
      dict with ell, C_ss, C_gs, theta, xip, xim, gammat, dv, chi2,
      and the z/log10k interpolation grids for feeding
      get_baryon_suppression; log10k_grid is log10 of k in 1/Mpc, the
      unit that function takes.
    """
    if ell is None:
        ell = np.arange(
            25.,
            3000.,
            15.,
        )
    (
        log10k_interp_2D,
        z_interp_2D,
        lnPL,
        lnPNL,
        G_growth,
        z_growth,
        z_interp_1D,
        chi,
        omegan2,
        lnPL_cb,
    ) = cnu.get_camb_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        ns=ns,
        As_1e9=As_1e9,
        w=w,
        w0pwa=w0pwa,
        mnu=mnu,
        kmax=10.0,
        k_per_logint=10,
        CAMBAccuracyBoost=1.05,
        non_linear_emul=_CONFIG["non_linear_emul"],
        camb_grid_reference_boost=1.05,
    )
    lnPNL = np.array(lnPNL, copy=True)
    if sup is not None:
        for i, z_val in enumerate(z_interp_2D):
            # every k row of redshift z_i sits at stride len(z) in
            # the flattened table, the layout set_cosmology expects
            lnPNL[i :: len(z_interp_2D)] += np.log(sup[z_val])
    ci.init_ntable_lmax(int(_CONFIG["lmax"]))
    ci.init_photoz_histogram_akima(
        enabled=int(_CONFIG["photoz_histogram_akima"]),
        preparation_factor=int(_CONFIG["photoz_histogram_akima_factor"]),
    )
    ci.init_photoz_conventions(
        int(_CONFIG["photoz_interpolation_type"]),
        int(_CONFIG["photoz_zmid_convention"]),
    )
    cnu.set_notebook_accuracy(
        ci,
        accuracy_boost=1.0,
        integration_accuracy=0,
        internal_accuracyboost=_CONFIG["internal_accuracyboost"],
    )
    if _DATA_BINNING is not None:
        ci.init_binning(
            ntheta_bins=_DATA_BINNING[0],
            theta_min_arcmin=_DATA_BINNING[1],
            theta_max_arcmin=_DATA_BINNING[2],
        )
    ci.set_cosmology(
        omegam=omegam,
        omegab=omegab,
        H0=H0,
        log10k_2D=log10k_interp_2D,
        z_2D=z_interp_2D,
        lnP_linear=lnPL,
        lnP_nonlinear=lnPNL,
        G=G_growth,
        z_G=z_growth,
        z_1D=z_interp_1D,
        chi=chi,
        omegan2=omegan2,
        lnP_linear_cb=lnPL_cb,
    )
    ci.set_nuisance_shear_calib(M=M_FID)
    ci.set_nuisance_shear_photoz(bias=SHEAR_PHOTOZ_FID)
    ci.set_nuisance_clustering_photoz(bias=LENS_PHOTOZ_FID)
    ci.set_nuisance_ia(
        A1=A1_FID,
        A2=A2_FID,
        B_TA=BTA_FID,
    )
    ci.set_nuisance_bias(
        B1=B1_FID,
        B2=ZEROS8,
        B_MAG=ZEROS8,
        B3nl=ZEROS8,
        BK=ZEROS8,
    )
    ci.set_point_mass(PMV=PM_FID)
    ci.reset_bary_struct()
    (C_ss, tmp) = ci.C_ss_tomo_limber(l=ell)
    C_gs = ci.C_gs_tomo_limber(l=ell)
    (xip, xim) = ci.xi_pm_tomo()
    gt = ci.w_gammat_tomo()
    theta = ci.get_binning_real_space()
    dv = np.array(ci.compute_data_vector_masked())
    chi2 = ci.compute_chi2(dv)
    return {"ell": ell, "C_ss": C_ss, "C_gs": C_gs,
            "theta": theta, "xip": xip, "xim": xim, "gammat": gt,
            "dv": dv, "chi2": chi2,
            "z_grid": z_interp_2D,
            # get_baryon_suppression takes k in 1/Mpc, but the CAMB helper
            # returns this grid in h/Mpc: convert here, at the one place
            # that links the two, so S(k) is evaluated at the physical k.
            "log10k_grid": log10k_interp_2D + np.log10(H0/100.0)}
