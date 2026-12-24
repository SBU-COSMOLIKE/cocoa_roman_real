"""Cobaya likelihood base class for the Roman real-space two-point functions.

The five likelihoods of this folder (cosmic_shear, combo_xi_ggl, combo_xi_gg,
combo_2x2pt, combo_3x2pt) inherit from _cosmolike_prototype_base and differ
only in the probe set they name. The data vector concatenates, for pairs of
tomographic (redshift) bins and for angular bins theta:

  xi_+(theta), xi_-(theta)  cosmic shear: correlations of galaxy shapes
                            between two source bins;
  gamma_t(theta)            galaxy-galaxy lensing: tangential shear of a
                            source bin around the galaxies of a lens bin;
  w(theta)                  angular clustering of the galaxies of a lens bin.

The three together are the "3x2pt" analysis. The likelihood is Gaussian,
ln L = -chi^2/2 with chi^2 = (t - d)^T C^-1 (t - d), where t is the theory
vector, d the data vector and C the covariance, all restricted to the
entries the mask keeps.

How the pieces fit:

- Cobaya, the sampler framework, calls initialize() once, get_requirements()
  to learn what its theory blocks must compute (CAMB or emulator products),
  and logp(**params) at every sampled point.
- cosmolike, a C library, computes the theory vector. Python reaches it
  through the compiled module cosmolike_roman_real_interface (imported as
  ci; source in interface/interface.cpp). cosmolike keeps its state in C
  global variables: the ci.init_* calls of initialize() fix the survey,
  binning, accuracy and model choices for the whole run, and the ci.set_*
  calls of every evaluation hand over the cosmology and the nuisance
  parameters.
- The yaml key use_emulator selects the theory path:
    0 (or False)  CAMB supplies P(k, z), the growth factor and distances;
                  cosmolike computes every two-point function.
    1             neural-network emulators return the two-point functions
                  without shear calibration and point-mass term; cosmolike
                  adds both and applies the mask
                  (internal_get_datavector_emulator).
    2 (hybrid)    emulators replace CAMB for the distances and the matter
                  power spectra; cosmolike computes the projections as for 0.

Units at the boundary with cosmolike: k in h/Mpc (CAMB works in 1/Mpc),
P(k) in (Mpc/h)^3, comoving distances chi in Mpc/h.
"""
# A __future__ import must come before every other statement (only the module
# docstring and comments may precede it). Under Python 3 these three behaviors
# are already the default, so the line changes nothing.
from __future__ import absolute_import, division, print_function
import os
import numpy as np
import scipy
from scipy.interpolate import interp1d
import sys
import time
import functools

# Cobaya's base class for likelihoods configured by a .dataset file and its
# error type (LoggedError, an exception that also writes its message to the
# log); GetDist's IniFile reads the "key = value" lines of the .dataset file.
from cobaya.likelihoods.base_classes import DataSetLikelihood
from cobaya.log import LoggedError
from getdist import IniFile

# EuclidEmulator2: the nonlinear boost P_nl/P_lin used when non_linear_emul = 1
import euclidemu2 as ee2
import math

from contextlib import contextmanager
@contextmanager
def timer(label):
  """Print the wall-clock time spent inside a `with timer(label):` block.

  @contextmanager turns this generator (a function containing yield) into a
  context manager: the code before `yield` runs when the with-block starts
  and the code after it when the block ends. No code in the project calls
  it; it is a tool for manual timing.

  Arguments:
    label = text printed before the elapsed time

  Side effects: prints "<label>: <seconds>s".
  """
  t0 = time.perf_counter()
  yield
  print(f"{label}: {time.perf_counter() - t0:.4f}s")

# The compiled cosmolike module: scripts/start_roman_real.sh puts interface/,
# where the .so lives, on PYTHONPATH.
import cosmolike_roman_real_interface as ci

# OpenMP threads for cosmolike's parallel loops: the user's OMP_NUM_THREADS,
# read once when this module is imported (1 when the variable is unset).
COSMOLIKE_OMP_THREADS = int(os.environ.get("OMP_NUM_THREADS", 1))

def with_omp_threads(fn):
    """Restore the CosmoLike OpenMP team before a likelihood call.

    The wrapper normally uses the count set when the module loaded.
    The thread check can override it on one likelihood instance without
    reducing the team used by CAMB. The returned function passes the
    arguments and result through unchanged.
    """
    @functools.wraps(fn)
    def wrapper(
        self,  # likelihood instance with an optional CosmoLike thread count
        *args,  # positional arguments passed to the decorated method
        **kwargs,  # keyword arguments passed to the decorated method
    ):
        """Reset cosmolike's OpenMP thread count, then call fn unchanged."""
        count = getattr(self, "_cosmolike_omp_threads", COSMOLIKE_OMP_THREADS)
        ci.set_omp_threads(n=count)
        return fn(self, *args, **kwargs)
    return wrapper

# Prefix of every nuisance-parameter name in params_source.yaml and
# params_lens.yaml: roman_M1, roman_DZ_S1, roman_B1_1, roman_PM1, ...
survey = "roman"

# id() of the likelihood object whose initialize ran ci.initial_setup last.
# The compiled module holds one set of native state, so only that object
# may compute or score a data vector; an older instance is refused.
ACTIVE_LIKELIHOOD_ID = None


class _cosmolike_prototype_base(DataSetLikelihood):
  """Gaussian likelihood of the Roman real-space data vector, via cosmolike.

  A name that starts with _ marks the class as internal: input yamls name
  its children (roman_real.cosmic_shear, roman_real.combo_3x2pt, ...), which
  only pass their probe set to initialize.

  Before calling initialize, Cobaya copies every option of the likelihood
  block, merged over the defaults in <likelihood>.yaml, into an attribute of
  the same name (self.accuracyboost, self.use_emulator, ...). Main options:

    data_file, path        the .dataset file and its folder
    accuracyboost          density of the z and k grids and of cosmolike's
                           internal tables
    use_emulator           0/False = CAMB, 1 = data-vector emulators,
                           2 = hybrid (emulated distances and P(k))
    non_linear_emul        1 = EuclidEmulator2 boost below z = 10,
                           2 = the nonlinear P(k) of the theory code
    IA_model               intrinsic alignments: 0 = NLA (nonlinear
                           alignment), 1 = TATT (tidal alignment and tidal
                           torquing)
    IA_code                one-loop spectra from 0 = cosmolike's C FAST-PT,
                           1 = the Python FAST-PT theory block (FAST-PT is
                           an FFT-based perturbation-theory code)
    external_nz_modeling   re-send n(z) at every sample (set_*_related)
    baryon options         external_baryon_suppression, add_baryons_on_dv,
                           use_baryon_pca, create_baryon_pca (initialize)
    print_datavector       write every theory vector to
                           print_datavector_file
  """

  # Keep P_cb available to direct halo and notebook calls by default.
  # Only a sampler that uses the optical prediction alone may omit it.
  skip_unused_cb_power: bool

  def initialize(self, probe):
    """Read the .dataset file, build the sampling grids and set up cosmolike.

    Steps:
      1. read the .dataset file (named by the yaml key data_file): the data
         vector, covariance, mask and n(z) file names, the number of
         tomographic bins and the theta binning;
      2. build the z and k grids on which P(k, z), growth and distances are
         handed to cosmolike (their sizes grow with accuracyboost);
      3. fix cosmolike's configuration through the ci.init_* calls and load
         the data vector, mask and covariance;
      4. set up the optional baryon modeling.

    Arguments:
      probe = "xi", "xi_ggl", "xi_gg", "2x2pt" or "3x2pt": the two-point
              functions of the data vector (xi = xi_+ and xi_-, ggl = gamma_t,
              gg = w(theta), 2x2pt = gamma_t and w, 3x2pt = all)

    Raises:
      LoggedError when skip_unused_cb_power is not a boolean.
      LoggedError when pk_z_refinement or pk_k_refinement is not a
      positive integer (set_pk_grids).
      LoggedError when the upper redshift of the power table
      (pk_zmax_camb or pk_zmax_emulator) is not a number in (0, 50]
      (set_pk_grids).
      LoggedError when that upper redshift is below nonlimber_zmax or
      below the end of the source or lens n(z)
      (_validate_pk_redshift_support).
      LoggedError when fastpt_refinement or lensing_efficiency_refinement
      is not an integer from 1 to 16.

    Side effects: sets cosmolike's global configuration; reads the data,
    covariance, mask, n(z) and optional baryon files.
    """
    ini = IniFile(os.path.normpath(os.path.join(self.path, self.data_file)))
    self.probe = probe

    # Both providers need the same list of matter fields. Keep this
    # decision fixed for the lifetime of the model so that evaluation
    # never asks the provider for an interpolator it did not prepare.
    if not isinstance(self.skip_unused_cb_power, bool):
      raise LoggedError(
          self.log,
          "skip_unused_cb_power must be a boolean. Got %r. Use true or "
          "false without quotes in the likelihood settings.",
          self.skip_unused_cb_power,
      )
    self._load_cb_power = (
        not self.skip_unused_cb_power
        or 0 != self.include_HOD_GX
        or 0 != self.include_halo_IA
    )

    self.data_vector_file = ini.relativeFileName('data_file')
    self.cov_file = ini.relativeFileName('cov_file')
    self.mask_file = ini.relativeFileName('mask_file')
    self.source_file = ini.relativeFileName('nz_source_file')
    # A source-only dataset may omit lens_ntomo and
    # nz_lens_file: the bin count then reads 0, no lens file is opened, and
    # the mask, data vector and covariance hold zero-length gs and gg
    # blocks.
    self.lens_ntomo = ini.int("lens_ntomo", 0)
    self.lens_file = (ini.relativeFileName('nz_lens_file')
                      if self.lens_ntomo > 0 else "")
    self.source_ntomo = ini.int("source_ntomo")
    self.ntheta = ini.int("n_theta")
    self.theta_min_arcmin = ini.float("theta_min_arcmin")
    self.theta_max_arcmin = ini.float("theta_max_arcmin")

    # ------------------------------------------------------------------------   
    # Distance and growth need a uniform grid through the galaxy kernels.
    # Scale the interval count with redshift to preserve the low-z spacing.
    # The other two blocks cover the high-z tail and recombination.
    tmp=int(1000 + 250*self.accuracyboost)
    intervals_per_three = max(100, int(0.80 * tmp))
    dense_intervals = int(np.ceil(5.0 * intervals_per_three / 3.0))
    self.z_interp_1D = np.concatenate(
        (
            np.linspace(
                0.0,
                5.0,
                dense_intervals,
                endpoint=False,
            ),
            np.linspace(
                5.0,
                50.1,
                max(100,int(0.40*tmp)),
                endpoint=False,
            ),
            np.linspace(
                1070,
                1100,
                max(50,int(0.10*tmp)),
            ),
        ),
        axis=0,
    )
    self.len_z_interp_1D = len(self.z_interp_1D)

    # the z and k nodes of the P(k, z) tables (set_pk_grids)
    self.set_pk_grids()
    # ------------------------------------------------------------------------

    # cosmolike configuration, fixed for the whole run. initial_setup resets
    # cosmolike's C globals to their defaults; then come the probe set, the
    # angular binning (n_theta bins between theta_min and theta_max, in
    # arcmin) and the lens-source pairs left out of galaxy-galaxy lensing
    # (ggl_exclude: [lens, source] pairs counted from 0, flattened to
    # lens0, source0, lens1, source1, ... as cosmolike expects).
    # This object takes the native state before initial_setup runs: if the
    # setup fails halfway, an older instance is already refused.
    global ACTIVE_LIKELIHOOD_ID
    ACTIVE_LIKELIHOOD_ID = id(self)
    ci.initial_setup()
    ci.init_probes(possible_probes=self.probe)
    ci.init_binning(
        int(self.ntheta),
        self.theta_min_arcmin,
        self.theta_max_arcmin,
    )

    ci.init_ggl_exclude(np.array(self.ggl_exclude, dtype=np.intc).flatten())

    if self.debug:
      ci.set_log_level_debug()
    else:
      ci.set_log_level_info()

    # n(z) conventions: how the n(z) table is interpolated (0 = cubic
    # spline, 1 = linear, 2+ = Steffen, a monotone spline) and what its z
    # column holds (0 = left bin edges, 1 = sample points)
    # Select the reconstruction before loading either histogram.
    histogram_akima = getattr(
        self,
        "photoz_histogram_akima",
        0,
    )
    if histogram_akima not in (0, 1):
      raise LoggedError(self.log, "photoz_histogram_akima must be 0 or 1")
    # The first factor defines the n(z) model, independently of accuracy.
    preparation_factor = getattr(
        self,
        "photoz_histogram_akima_factor",
        3,
    )
    if preparation_factor not in (
        3,
        5,
        7,
    ):
      raise LoggedError(self.log, "photoz_histogram_akima_factor must be 3, 5 or 7")
    ci.init_photoz_histogram_akima(
        enabled=int(histogram_akima),
        preparation_factor=int(preparation_factor),
    )

    ci.init_photoz_conventions(
        interpolation_type=int(getattr(
            self,
            "photoz_interpolation_type",
            0,
        )),
        zmid_convention=int(getattr(
            self,
            "photoz_zmid_convention",
            0,
        )),
    )

    # cosmolike's C FAST-PT: density of its internal convolution grid
    # relative to its output grid
    ci.init_fpt_internal_boost(
        internal_boost=float(getattr(
            self,
            "internal_accuracyboost",
            1.0,
        )),
    )

    # Two integer refinements of cosmolike grids, on top of accuracyboost
    # (each multiplies the intervals the boost sets; 1 = the boost alone):
    #   fastpt_refinement = the C FAST-PT output k grid (TATT, one-loop bias);
    #   lensing_efficiency_refinement = the scale-factor grid of the
    #   lensing-efficiency tables (and of the halo-model a tables).
    # The C setters stop the run on a value outside 1-16; a non-integer
    # yaml value is refused here first, with the key named.
    refinement = {}
    for key in ("fastpt_refinement", "lensing_efficiency_refinement"):
      value = getattr(
          self,
          key,
          1,
      )
      if not (float(value) == int(value) and 1 <= int(value) <= 16):
        raise LoggedError(
            self.log,
            "%s = %s: must be an integer from 1 to 16",
            key,
            value,
        )
      refinement[key] = int(value)
    ci.init_fastpt_refinement(refinement=refinement["fastpt_refinement"])
    ci.init_lensing_efficiency_refinement(
        refinement=refinement["lensing_efficiency_refinement"],
    )

    # the non-Limber FFTLog chi grid, refined on top of the accuracy boost
    # (narrow lens bins need it: see init_nonlimber_accuracy_boost)
    ci.init_nonlimber_accuracy_boost(
        nonlimber_boost=float(getattr(
            self,
            "nonlimber_accuracyboost",
            1.0,
        )),
    )
    # The radial endpoint is independent of the node count. A missing
    # option uses the core default, z = 4; the setter rejects smaller
    # or non-finite values and invalidates projections after a change.
    ci.init_nonlimber_zmax(
        zmax=float(getattr(
            self,
            "nonlimber_zmax",
            4.0,
        )))

    # Limber approximation for galaxy-galaxy lensing (gs) and galaxy
    # clustering (gg): 0 = exact (non-Limber) projection below l = 150,
    # 1 = Limber at every multipole
    ci.init_adopt_limber_gs(
        adopt_limber_gs=int(getattr(
            self,
            "adopt_limber_gs",
            0,
        )))

    ci.init_adopt_limber_ss(
        adopt_limber_ss=int(getattr(self, "adopt_limber_ss", 1)))

    ci.init_adopt_limber_gg(
        adopt_limber_gg=int(getattr(
            self,
            "adopt_limber_gg",
            0,
        )))
    # Early-exit tolerances of the non-Limber real-space C_l: a lens bin
    # (w(theta), gg) or a lens-source pair (gamma_t, gs) switches to Limber
    # once its C_l agrees with Limber within the tolerance; 0 = no early
    # exit (Fisher derivatives: the switch multipole moves with the
    # parameters). Above accuracyboost 1 the C_l use the tolerance
    # divided by 1 + 2 (accuracyboost - 1). The Fourier data vectors
    # never take the exit.
    ci.init_nonlimber_tolerance(
        gg_tol=float(getattr(
            self,
            "nonlimber_tolerance_gg",
            0.002,
        )),
        gs_tol=float(getattr(
            self,
            "nonlimber_tolerance_gs",
            0.01,
        )),
    )
    ci.init_nonlimber_tolerance_ss(
        ss_tol=float(getattr(self, "nonlimber_tolerance_ss", 0.0002)))

    # 0 = perturbative galaxy bias, 1 = halo-model galaxy power from an HOD
    # (halo occupation distribution: mean galaxy count in a halo of mass M);
    # always set, so a model never inherits the previous model's value
    ci.init_include_HOD_GX(
        include_HOD_GX=int(getattr(
            self,
            "include_HOD_GX",
            0,
        )))
    # 0 = the init_IA model, 1 = halo-model IA (Fortuna et al. 2021)
    ci.init_include_halo_IA(
        include_halo_IA=int(getattr(
            self,
            "include_halo_IA",
            0,
        )))
    # Low-rank non-Limber galaxy clustering: 0 = the FKEM split
    # (bit-identical default), 1 = the density-density term carries the
    # full one-loop P_g through a per-bin SVD of sqrt(P_g), with its
    # own ell cap. Set at every initialize: the three values are
    # cosmolike C globals shared by the whole process, so a likelihood
    # that leaves them unset would inherit the previous likelihood's
    # choice.
    ci.init_lowrank_nonlimber_gg(
        flag=int(getattr(
            self,
            "nonlimber_lowrank_gg",
            0,
        )),
        nrank=int(getattr(
            self,
            "nonlimber_lowrank_rank",
            5,
        )),
        lmax=int(getattr(
            self,
            "nonlimber_lowrank_lmax",
            150,
        )),
    )

    # use_emulator = 1: the emulators return the two-point functions, and
    # cosmolike computes only the point-mass term. It needs the n(z), the
    # data, mask and covariance (for chi2) and a low accuracy setting.
    if 1 == self.use_emulator:
      ci.init_redshift_distributions_from_files(
          lens_multihisto_file=self.lens_file,
          lens_ntomo=int(self.lens_ntomo),
          source_multihisto_file=self.source_file,
          source_ntomo=int(self.source_ntomo),
      )
      ci.init_data_real(
          self.cov_file,
          self.mask_file,
          self.data_vector_file,
      )
      # Only the point-mass (PM) term is computed on this route, and these
      # low settings are taken as enough for it: table boost 0.35 and
      # integration level -1 (integrals use its absolute value). The
      # per-probe multipliers follow the same yaml keys as the branch below.
      ci.init_accuracy_boost(
          accuracy_boost=0.35,
          integration_accuracy=-1,
          integration_accuracy_ss=getattr(
              self,
              "integration_accuracy_ss",
              1.0,
          ),
          integration_accuracy_gs=getattr(
              self,
              "integration_accuracy_gs",
              1.0,
          ),
          integration_accuracy_gg=getattr(
              self,
              "integration_accuracy_gg",
              1.0,
          ),
      )
    else:
      # lmax: the largest multipole of the C_l tables that the Legendre sums
      # turn into real-space correlation functions; is_linear=False selects
      # the nonlinear matter power spectrum.
      ci.init_ntable_lmax(lmax=int(self.lmax))
      # The yaml accuracy keys: accuracyboost scales the lookup-table
      # sizes, integration_accuracy selects the base node count of every
      # integral, and integration_accuracy_ss, _gs and _gg multiply the
      # radial nodes of cosmic shear, galaxy-galaxy lensing and galaxy
      # clustering only. getattr returns 1.0 (no change) when a likelihood
      # yaml has no such key.
      ci.init_accuracy_boost(
          accuracy_boost=self.accuracyboost,
          integration_accuracy=int(self.integration_accuracy),
          integration_accuracy_ss=getattr(
              self,
              "integration_accuracy_ss",
              1.0,
          ),
          integration_accuracy_gs=getattr(
              self,
              "integration_accuracy_gs",
              1.0,
          ),
          integration_accuracy_gg=getattr(
              self,
              "integration_accuracy_gg",
              1.0,
          ),
      )
      ci.init_cosmo_runmode(is_linear=False)
      # the FKEM non-Limber cap (Ntable.LMAX_NOLIMBER): C_gg and C_gs
      # are non-Limber below it and Limber above; set at every
      # initialize so no previous likelihood's cap survives
      ci.init_lmax_nonlimber(lmax=int(getattr(
          self,
          "lmax_nonlimber",
          150,
      )))

      # external_nz_modeling: Python keeps the n(z) tables (self.lens_nz,
      # self.source_nz) and re-sends them at every sample (set_*_related),
      # so cosmolike is told only the number of bins here.
      if self.external_nz_modeling: 
        (self.lens_nz, self.source_nz) = ci.read_redshift_distributions(
            lens_multihisto_file = self.lens_file,
            lens_ntomo = int(self.lens_ntomo),
            source_multihisto_file = self.source_file,
            source_ntomo = int(self.source_ntomo),
        )
        # With lens_ntomo = 0, self.lens_nz is an empty (0, 0) array and
        # no lens sample is declared.
        if self.lens_ntomo > 0:
          ci.init_lens_sample_size(int(self.lens_ntomo))
        ci.init_source_sample_size(int(self.source_ntomo))
        ci.init_ntomo_powerspectra() # must be called after set_source/lens_size  
      else:
        ci.init_redshift_distributions_from_files(
            lens_multihisto_file = self.lens_file,
            lens_ntomo = int(self.lens_ntomo),
            source_multihisto_file = self.source_file,
            source_ntomo = int(self.source_ntomo),
        )
      
      ci.init_data_real(
          self.cov_file,
          self.mask_file,
          self.data_vector_file,
      )

      if (0 == int(self.IA_model)) and (1 == int(self.IA_code)):
        # NLA needs no one-loop IA spectra: use cosmolike's C FAST-PT
        # (IA_code = 0), so get_requirements, which Cobaya calls after
        # initialize, does not request the Python FAST-PT theory block.
        self.IA_code = 0
      ci.init_IA(
          ia_model = int(self.IA_model),
          ia_redshift_evolution = int(self.IA_redshift_evolution),
          ia_code = int(self.IA_code),
      )

      if "xi" != self.probe:
        # bias_model: one redshift-evolution code per bias parameter, in the
        # order (b1, b2, bs2, b3, bmag, bK); 0 = one amplitude per bin
        ci.init_bias(bias_model=self.bias_model)

      # non_linear_emul = 1: EuclidEmulator2 supplies the nonlinear boost
      # (set_cosmo_related); the emulator object is built once and reused.
      if 1 == self.non_linear_emul:
        self.emulator = ee2.PyEuclidEmulator()

      # Baryonic feedback options. Precedence: create_baryon_pca, then
      # external_baryon_suppression, then add_baryons_on_dv; the flags below
      # switch off what a higher option excludes.
      #   create_baryon_pca: compute principal components (PCs) of the
      #     baryonic data-vector changes of the simulations listed in
      #     baryon_pca_select_sims and save them (internal_get_datavector);
      #   external_baryon_suppression: a theory block supplies the
      #     suppression S(k, z) = P_baryons/P_dark-matter-only
      #     (set_cosmo_related);
      #   add_baryons_on_dv: cosmolike multiplies P(k) by the suppression of
      #     the simulation which_bsims_add_on_dv (a contaminated theory);
      #   use_baryon_pca: add sum_i Q_i PC_i to the theory vector, with the
      #     sampled amplitudes roman_BARYON_Q1..Q4 (off under the first two).
      if self.external_baryon_suppression:
          self.use_baryon_pca = False
          self.add_baryons_on_dv = False

      if self.create_baryon_pca:
        self.external_baryon_suppression = False
        self.use_baryon_pca = False
        self.allsims = ini.relativeFileName('all_sims_hdf5_file')
      else:
        if self.add_baryons_on_dv:
          self.external_baryon_suppression = False
          sim = self.which_bsims_add_on_dv
          self.allsims = ini.relativeFileName('all_sims_hdf5_file')
          ci.init_baryons_contamination(sim = sim, allsims=self.allsims)

    # The PC file has one row per data-vector entry and one column per
    # component; npcs = 4 matches the four sampled amplitudes
    # roman_BARYON_Q1..Q4 of params_source.yaml.
    if self.use_baryon_pca:
      baryon_pca_file = ini.relativeFileName('baryon_pca_file')
      self.npcs = 4
      ci.set_baryon_pcs(eigenvectors = np.loadtxt(baryon_pca_file))
      self.log.info('use_baryon_pca = True')
      self.log.info('baryon_pca_file = %s loaded', baryon_pca_file)
    else:
      self.log.info('use_baryon_pca = False')
    self._validate_pk_redshift_support()

  def _validate_pk_redshift_support(self):
    """Check the loaded unshifted sample support against the power table.

    initialize calls it after it loads the n(z) files. The table ends at
    z_t = z_interp_2D[-1]. The check reads the n(z) files without photo-z
    shifts; cosmolike checks the shifted n(z) each time it fills a data
    vector. The data-vector emulator (use_emulator = 1) takes no power
    input, so the check returns at once.

    Raises:
      LoggedError when z_t is below nonlimber_zmax (default 4.0), or below
      the end of the source or lens n(z): the last z of the file, plus one
      row spacing when photoz_zmid_convention = 0 (left bin edges).
    """
    if self.use_emulator == 1:
      return
    z_t = float(self.z_interp_2D[-1])
    nonlimber_zmax = float(getattr(self, "nonlimber_zmax", 4.0))
    if z_t < nonlimber_zmax:
      raise LoggedError(self.log, "power-table zmax %s is below nonlimber_zmax %s", z_t, nonlimber_zmax)
    for name, path in (("source", self.source_file), ("lens", self.lens_file)):
      if not path:
        continue
      z = np.loadtxt(path, usecols=(0,), ndmin=1)
      edge = float(z[-1])
      if int(getattr(self, "photoz_zmid_convention", 0)) == 0 and z.size > 1:
        edge += float((z[-1] - z[0]) / (z.size - 1))
      if z_t < edge:
        raise LoggedError(self.log, "power-table zmax %s is below %s n(z) support %s", z_t, name, edge)


  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------

  def set_pk_grids(self):
    """Build the z and k nodes of the P(k, z) tables sent to cosmolike.

    initialize calls it once. A test may change pk_z_refinement or
    pk_k_refinement afterwards and call it again: the next
    set_cosmo_related then fills the tables on the new nodes from the
    same CAMB results, because the redshifts requested from CAMB
    (z_interp_2D_camb) do not depend on either key. The baryon
    suppression block (external_baryon_suppression) keeps the nodes of
    get_requirements, so a test changes the grids only without it.

    Raises:
      LoggedError when pk_z_refinement or pk_k_refinement is not a
      positive integer.
      LoggedError when the upper redshift (pk_zmax_camb with CAMB,
      pk_zmax_emulator with the hybrid emulator) is a boolean or not a
      number in (0, 50].

    Side effects: sets z_interp_2D, z_interp_2D_camb, log10k_interp_2D
    and their lengths len_z_interp_2D and len_log10k_interp_2D.
    """
    # pk_z_refinement and pk_k_refinement: integer multipliers of the z and
    # k nodes (comments below); a likelihood yaml without the key uses 1.
    # getattr(self, name, default) returns the yaml option when the
    # likelihood's yaml defines it and default otherwise.
    refinement = {}
    for key in ("pk_z_refinement", "pk_k_refinement"):
      value = getattr(
          self,
          key,
          1,
      )
      if not (float(value) == int(value) and 1 <= int(value)):
        raise LoggedError(
            self.log,
            "%s = %s: must be a positive integer",
            key,
            value,
        )
      refinement[key] = int(value)


    # CosmoLike interpolates ln P linearly in z. Keep dz = 1/(35 m)
    # through the galaxy kernels up to z = 5. The second block, the
    # tail, runs from z = 5 to z_t, the upper redshift of the table:
    #   - CAMB (use_emulator = 0): z_t = pk_zmax_camb, 15 by default;
    #   - hybrid emulator (use_emulator = 2): z_t = pk_zmax_emulator,
    #     8 by default;
    #   - data-vector emulator (use_emulator = 1): no power input; the
    #     grid to z = 8 is built but not used.
    # The tail has n_tail intervals, the fewest no wider than
    # (49.99 - 5)/34, about 1.32 in z: 8 intervals to z = 15, 3 to z = 8.
    #
    # Each doubling of m retains every old node. The dyadic boost
    # (capped at 16) and pk_z_refinement multiply the interval counts
    # in both blocks, giving 175 m + n_tail m + 1 nodes: 184 to z = 15
    # and 179 to z = 8 at m = 1. A table that ends at or below z = 5 is
    # one block of ceil(35 z_t) m intervals (at least 4 m). CAMB or the
    # hybrid emulator gets the m = 1 nodes (z_interp_2D_camb) at every m.
    m = int(min(2**np.ceil(np.log2(max(1.0, self.accuracyboost))), 16))
    m = m*refinement["pk_z_refinement"]
    emulator_mode = getattr(self, "use_emulator", 0)
    if emulator_mode == 2:
      raw_zmax = getattr(self, "pk_zmax_emulator", 8)
    elif emulator_mode == 1:
      # A data-vector emulator needs no matter-power table.
      raw_zmax = 8
    else:
      raw_zmax = getattr(self, "pk_zmax_camb", 15)
    try:
      z_t = float(raw_zmax)
    except (TypeError, ValueError, OverflowError):
      raise LoggedError(self.log, "power-table upper redshift %s is not a finite number", raw_zmax)
    if isinstance(raw_zmax, (bool, np.bool_)) or not np.isfinite(z_t) or not 0.0 < z_t <= 50.0:
      raise LoggedError(self.log, "power-table upper redshift %s must be finite and in (0, 50]", raw_zmax)
    if z_t < 5.0:
      n_dense = max(4, int(np.ceil(35.0 * z_t - 1e-12)))
      self.z_interp_2D = np.linspace(0.0, z_t, n_dense * m + 1)
      self.z_interp_2D_camb = np.linspace(0.0, z_t, n_dense + 1)
    elif z_t == 5.0:
      self.z_interp_2D = np.linspace(0.0, 5.0, 175 * m + 1)
      self.z_interp_2D_camb = np.linspace(0.0, 5.0, 176)
    else:
      n_tail = max(1, int(np.ceil((z_t - 5.0) / ((49.99 - 5.0) / 34.0) - 1e-12)))
      self.z_interp_2D = np.concatenate((
          np.linspace(0.0, 5.0, 175 * m, endpoint=False),
          np.linspace(5.0, z_t, n_tail * m + 1),
      ))
      self.z_interp_2D_camb = np.concatenate((
          np.linspace(0.0, 5.0, 175, endpoint=False),
          np.linspace(5.0, z_t, n_tail + 1),
      ))
    self.len_z_interp_2D = len(self.z_interp_2D)

    # log10 of k in 1/Mpc (CAMB's unit), from 10^-4.99 to 100/Mpc, with
    # 1250 + 250 boost nodes (1500 at boost 1); set_cosmo_related converts
    # k to h/Mpc for cosmolike.
    # pk_k_refinement = r multiplies the number of intervals, n - 1 -> r(n - 1),
    # with the endpoints fixed: the grid stays uniform in log10 k, its nodes
    # contain those of r = 1, and r = 1 is the grid above, bit for bit. CAMB
    # is unchanged: the denser nodes resample Cobaya's P(k, z) interpolator.
    nk = int(1250+250*self.accuracyboost)
    self.log10k_interp_2D = np.linspace(
        -4.99,
        2.0,
        (nk - 1)*refinement["pk_k_refinement"] + 1,
    )
    self.len_log10k_interp_2D = len(self.log10k_interp_2D)

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------

  def initialize_with_provider(self, provider):
    """Require flat geometry before CosmoLike evaluates the likelihood.

    Arguments:
      provider = Cobaya provider with the model parameters and theories.

    Returns:
      None. The base class stores the provider.

    Raises:
      ValueError when a curvature input can vary or a fixed value
      in the parameters or theory settings differs from zero.
    """
    super().initialize_with_provider(provider)
    parameters = provider.model.parameterization
    inputs = parameters.input_params()
    fixed = parameters.constant_params()
    for key in ("omk", "Omega_k", "omegak"):
      if key in inputs and fixed.get(key) != 0.0:
        raise ValueError(f"CosmoLike requires a flat cosmology. Fix {key} to zero.")
      for theory in provider.model.theory.values():
        options = getattr(theory, "extra_args", None) or {}
        if options.get(key, 0.0) != 0.0:
          raise ValueError(f"CosmoLike requires a flat cosmology. Set {key} to zero.")

  def get_requirements(self):
    """Return the products Cobaya's theory blocks must compute for logp.

    Each key names a quantity a theory block provides (a parameter such as
    H0, a CAMB product such as Pk_interpolator, an emulator output such as
    cosmic_shear); its value holds the options of the request (None = no
    options).

      use_emulator = 1   the data-vector emulators of the probe set, plus H0
                         and chi(z) for the sets that contain gamma_t
      use_emulator = 2   the emulated distances, P(k) and linear P_cb, mnu for
                         get_neutrino_inputs, the Python FAST-PT tables when
                         IA_code = 1 and the EuclidEmulator2 inputs when
                         non_linear_emul = 1
      otherwise (CAMB)   P(k, z) of the total matter and of cold dark matter
                         + baryons on z_interp_2D_camb, chi(z), omnuh2, the
                         optional FAST-PT and EuclidEmulator2 inputs as
                         above, and S(k, z) when external_baryon_suppression
                         is set

    Pk_interpolator asks for both the nonlinear and the linear spectrum
    ("nonlinear": (True, False)) up to k_max = kmax_boltzmann * accuracyboost
    in 1/Mpc; distances come in Mpc.

    By default CAMB and the emulators also prepare the cold matter and
    baryon spectrum P_cb. Setting skip_unused_cb_power to true omits it
    unless halo occupation or halo alignments require it.

    Returns:
      dict mapping requirement names to option dicts or None
    """
    power_pairs = [("delta_tot", "delta_tot")]
    if self._load_cb_power:
      power_pairs.append(("delta_nonu", "delta_nonu"))

    if 1 == self.use_emulator:
      if "xi" == self.probe:
        return {
          'cosmic_shear': None
        }
      elif "3x2pt" == self.probe:
        return {
            "H0": None,
            'cosmic_shear': None,
            'ggl': None,
            'wtheta': None,
            'comoving_radial_distance': {
            "z": self.z_interp_1D 
          }, # in Mpc
        }
      elif "xi_gg" == self.probe:
        return {
          'cosmic_shear': None,
          'wtheta': None
        }
      elif "xi_ggl" == self.probe:
        return {
            "H0": None,
            'cosmic_shear': None,
            'ggl': None,
            'comoving_radial_distance': {
            "z": self.z_interp_1D
          }, # in Mpc
        }
      elif "2x2pt" == self.probe:
        return {
            "H0": None,
            'ggl': None,
            'wtheta': None,
            'comoving_radial_distance': {
            "z": self.z_interp_1D 
          }, # in Mpc
        }
    elif 2 == self.use_emulator:
      _requirements_ = {
          "As": None,
          "H0": None,
          "omegam": None,
          "omegab": None,
          "Pk_interpolator": {
              "z": self.z_interp_2D_camb,
              "k_max": self.kmax_boltzmann * self.accuracyboost,
              "nonlinear": (True,False),
              "vars_pairs": power_pairs,
          },
          "comoving_radial_distance": {
          "z": self.z_interp_1D
        }, # in Mpc
      }
      # Also need Python FAST-PT if IA_code == 1
      if (1 == self.IA_code):
        _requirements_["IA_PS"] = None
        _requirements_["bias_PS"] = None
      # EuclidEmulator2 (non_linear_emul = 1) takes omegab, mnu, w and wa
      if 1 == self.non_linear_emul:
        _requirements_["ns"] = None
        _requirements_["omegab"] = None
        _requirements_["mnu"] = None
        _requirements_["w"] = None
        _requirements_["wa"] = None
      # mnu gives Omega_nu h^2 on this path (get_neutrino_inputs)
      _requirements_["mnu"] = None
      if self.external_baryon_suppression:
        _requirements_["baryon_suppression"] = {
            "z": self.z_interp_2D,
            "k": np.power(10.0, self.log10k_interp_2D),
        }
      return _requirements_
    else:
      _requirements_ = {
          "As": None,
          "H0": None,
          "omegam": None,
          "omegab": None,
          "Pk_interpolator": {
              "z": self.z_interp_2D_camb,
              "k_max": self.kmax_boltzmann * self.accuracyboost,
              "nonlinear": (True,False),
              "vars_pairs": power_pairs,
          },
          "comoving_radial_distance": {
          "z": self.z_interp_1D
        }, # in Mpc
          "Cl": { # DONT REMOVE THIS - SOME WEIRD BEHAVIOR IN CAMB WITHOUT WANTS_CL
          'tt': 0
        },
      }
      # The baryon-suppression theory block evaluates S(k, z) on the
      # likelihood's own grid: z_interp_2D and k = 10^log10k_interp_2D in
      # 1/Mpc (the theory block converts to h/Mpc if its model needs it).
      if self.external_baryon_suppression:
          _requirements_["baryon_suppression"] = {
              "z": self.z_interp_2D,
              "k": np.power(
                  10.0, self.log10k_interp_2D
              ),
          }
      # Also need Python FAST-PT if IA_code == 1
      if (1 == self.IA_code):
        _requirements_["IA_PS"] = None
        _requirements_["bias_PS"] = None
      # EuclidEmulator2 (non_linear_emul = 1) takes omegab, mnu, w and wa
      if 1 == self.non_linear_emul:
        _requirements_["ns"] = None
        _requirements_["omegab"] = None
        _requirements_["mnu"] = None
        _requirements_["w"] = None
        _requirements_["wa"] = None
      # The background needs the massive neutrino density even when
      # the likelihood omits the separate cold matter spectrum.
      _requirements_["omnuh2"] = None
      return _requirements_

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  @with_omp_threads
  def set_cosmo_related(self):
    """Hand the cosmology of the current sample to cosmolike.

    Reads from the theory blocks (CAMB or the hybrid emulators) the linear
    and nonlinear matter power spectra, the growth factor and the comoving
    distance, converts them to cosmolike's units and calls ci.set_cosmology;
    with IA_code = 1 it also installs the Python FAST-PT tables. With
    use_emulator = 1 it sends only chi(z), which the point-mass term needs.

    Hot path, run once per evaluation. Units: k from 1/Mpc to h/Mpc
    (log10 k - log10 h), P from Mpc^3 to (Mpc/h)^3 (ln P + ln h^3), chi
    from Mpc to Mpc/h. Shape flow of the power spectra:

      PKL.logP(z_interp_2D, k)  [n_z2D, n_k]
        -> flatten(order='F')   [n_z2D * n_k], z index fastest, the layout
                                of set_cosmology's lnP_linear

      legend: n_z2D = len(z_interp_2D), n_k = len(log10k_interp_2D)

    Raises:
      an exception when non_linear_emul is neither 1 nor 2.

    Side effects: replaces cosmolike's cosmology tables (and, with
    IA_code = 1, its FAST-PT tables).
    """
    h = self.provider.get_param("H0")/100.0
    if not (1 == self.use_emulator):
      # delta_tot: total matter, massive neutrinos included. Cobaya's
      # interpolator extrapolates ln P beyond the k range CAMB computed; the
      # limits 1e-6 and 250 boost (1/Mpc) enclose log10k_interp_2D.
      PKL  = self.provider.get_Pk_interpolator(
          ("delta_tot", "delta_tot"),
          nonlinear=False,
          extrap_kmin=1e-6,
          extrap_kmax=2.5e2*self.accuracyboost,
      )
      
      
      lnPL = PKL.logP(self.z_interp_2D,
                      np.power(10.0,self.log10k_interp_2D)).flatten(order='F')+np.log(
                          h**3,
                      )

      if 1 == self.non_linear_emul:
        params = {
            'Omm'  : self.provider.get_param("omegam"),
            'As'   : self.provider.get_param("As"),
            'Omb'  : self.provider.get_param("omegab"),
            'ns'   : self.provider.get_param("ns"),
            'h'    : h,
            'mnu'  : self.provider.get_param("mnu"),
            'w'    : self.provider.get_param("w"),
            'wa'   : self.provider.get_param("wa"),
        }
        # EuclidEmulator2 covers z < 10 and 8.73e-3 <= k <= 9.4 h/Mpc (the k
        # list 10^-2.0589 ... 10^0.973 below). ln(boost) is interpolated
        # linearly in log10 k onto the cosmolike k grid (h/Mpc), extrapolated
        # above 9.4 h/Mpc and set to 0 (boost 1) below 8.73e-3 h/Mpc, where
        # P(k) is linear.
        kbt, tmp_bt = ee2.get_boost2(
            params,
            self.z_interp_2D[10.0 > self.z_interp_2D],
            self.emulator,
            10**np.linspace(
                -2.0589,
                0.973,
                self.len_log10k_interp_2D,
            ),
        )
        bt = np.array(tmp_bt, dtype='float64')
        tmp = interp1d(
            np.log10(kbt),
            np.log(bt),
            axis=1,
            kind='linear',
            fill_value='extrapolate',
            assume_sorted=True,
        )(self.log10k_interp_2D-np.log10(h)) #h/Mpc
        tmp[:,8.73e-3 > 10**(self.log10k_interp_2D-np.log10(h))] = 0.0
        lnbt = np.zeros((self.len_z_interp_2D, self.len_log10k_interp_2D))
        lnbt[10.0 > self.z_interp_2D, :] = tmp
        # The nonlinear P(k) of the theory code covers every redshift; at
        # z < 10 it is replaced below by P_lin times the EuclidEmulator2
        # boost.
        lnPNL = self.provider.get_Pk_interpolator(
            ("delta_tot", "delta_tot"),
            nonlinear=True,
            extrap_kmin=1e-6,
            extrap_kmax =2.5e2*self.accuracyboost,
        ).logP(
            self.z_interp_2D,
            np.power(10.0,self.log10k_interp_2D),
        ).flatten(order='F')+np.log(h**3)
        # (z_interp_2D < 10)[:, None] has shape [n_z2D, 1]: np.where
        # broadcasts it along k and picks, row by row, the EE2 or the theory
        # spectrum; ravel(order='F') restores the z-fastest flat layout.
        lnPNL = np.where(
            (10 > self.z_interp_2D)[:,None],
            lnPL.reshape(
                self.len_z_interp_2D,
                self.len_log10k_interp_2D,
                order='F',
            )+lnbt,
            lnPNL.reshape(
                self.len_z_interp_2D,
                self.len_log10k_interp_2D,
                order='F',
            ),
        ).ravel(
            order='F',
        )
      elif 2 == self.non_linear_emul:
        lnPNL = self.provider.get_Pk_interpolator(
            ("delta_tot", "delta_tot"),
            nonlinear=True,
            extrap_kmin=1e-6,
            extrap_kmax=2.5e2*self.accuracyboost,
        ).logP(
            self.z_interp_2D,
            np.power(10.0,self.log10k_interp_2D),
        ).flatten(order='F')+np.log(h**3)
      else:
        raise LoggedError(
            self.log,
            "non_linear_emul = %d is an invalid option",
            self.non_linear_emul,
        )

      # G(z) = D(z)(1 + z) = D/a: the linear growth factor D relative to its
      # matter-era behavior D ~ a, measured as sqrt(P(z, k)/P(0, k)) (1 + z)
      # at the single wavenumber k = growth_k.
      #
      # G is sampled on the dense 1D z grid, clipped to the P(k)
      # interpolator range: cosmolike reads G linearly in z, and on the
      # coarse 2D grid (dz ~ 0.03) the linear read misses D by up to 9e-5
      # and the growth rate f = 1 - (1+z) dlnG/dz (the slope of the table)
      # by 1%; on the 1D grid (dz = 0.003) by 1e-6 and 0.2%. PKL is a cubic
      # spline in z through CAMB's transfer redshifts, so this asks CAMB
      # for no extra redshifts (about 0.1 ms per evaluation). The table is
      # divided by G at the last z_2D node, the upper redshift of the power
      # table (15 with CAMB, 8 with the hybrid emulator by default;
      # set_pk_grids); z_growth ends at or just below it. Cosmolike's
      # growfac divides by G(0), so D(z=0) = 1.
      z_growth = self.z_interp_1D[self.z_interp_1D <= self.z_interp_2D[-1]]
      # G is sampled at growth_k (default 0.05/Mpc), a sub-horizon scale.
      # At k = 5e-4/Mpc (about 2 H0/c) CAMB's dark-energy perturbations
      # change the growth by 0.5-0.9% at w != -1 (z = 0.5 to 2), while every
      # reader of G (IA amplitudes, one-loop D^4, sigma(M, z), the growth
      # rate f) describes sub-horizon modes; with 0.06 eV neutrinos the
      # growth varies by 0.03% above 0.05/Mpc (cosmolike_core skill,
      # references/growth_factor_measurements.md)
      growth_k = float(getattr(
          self,
          "growth_k",
          0.05,
      ))
      G_growth = np.sqrt(PKL.P(z_growth,growth_k)/PKL.P(0,growth_k))*(1+z_growth)
      z_norm = self.z_interp_2D[-1]
      G_growth /= np.sqrt(PKL.P(z_norm,growth_k)/PKL.P(0,growth_k))*(1+z_norm)

      # With external_baryon_suppression, a theory block computes the
      # suppression S(k, z) (with its own calibration masking) at each
      # requested z. Add ln S to the nonlinear spectrum only after
      # checking that every requested row can be evaluated.
      if self.external_baryon_suppression:
        suppression = self.provider.get_result("baryon_suppression")
        try:
          factors = np.array([suppression[z] for z in self.z_interp_2D], dtype=float)
        except (
            KeyError,
            TypeError,
            ValueError,
        ) as error:
          self.log.warning(
              "Cannot read baryon suppression on the requested grid: %s",
              error,
          )
          raise ValueError("Missing or inconsistent baryon suppression rows") from error
        expected_shape = (self.len_z_interp_2D, self.len_log10k_interp_2D)
        valid_factors = np.isfinite(factors) & (0 < factors)
        if factors.shape != expected_shape or not np.all(valid_factors):
          self.log.warning(
              "Baryon suppression must be finite and positive at all %s grid nodes; got %s",
              expected_shape,
              factors.shape,
          )
          raise ValueError("Invalid baryon suppression on the requested grid")
        # Apply each (z, k) factor at the corresponding Fortran-order node.
        lnPNL += np.log(factors).ravel(order="F")

      # the massive neutrinos: Omega_nu h^2 and, for the cold dark matter
      # + baryon halo field, the linear P_cb (get_neutrino_inputs)
      (omegan2, lnPL_cb) = self.get_neutrino_inputs(lnPL=lnPL, h=h)

      ci.set_cosmology(
          omegam=self.provider.get_param("omegam"),
          omegab=self.provider.get_param("omegab"),
          omegan2=omegan2,
          H0=self.provider.get_param("H0"),
          log10k_2D=self.log10k_interp_2D-np.log10(h), #h/Mpc
          z_2D=self.z_interp_2D,
          lnP_linear=lnPL,
          lnP_linear_cb=lnPL_cb,
          lnP_nonlinear=lnPNL,
          G=G_growth,
          z_G=z_growth,
          z_1D=self.z_interp_1D,
          chi=(
              self.provider.get_comoving_radial_distance(self.z_interp_1D)*h
          ),  # convert to Mpc/h
      )
      
      # IA_code = 1: the one-loop IA and galaxy-bias spectra come from the
      # Python FAST-PT theory block instead of cosmolike's C FAST-PT. Each
      # table is an [n_rows, N] array on one k grid; row -2 holds k in
      # h/Mpc, so FPTIA[-2, 0] and FPTIA[-2, -1] are its ends. set_IA_PS and
      # set_bias_PS copy the tables in, flattened row after row (order='C').
      if 1 == int(self.IA_code):
        FPTIA, FPTIA_kcut  = self.provider.get_IA_PS()
        FPTbias, sigma4    = self.provider.get_bias_PS()
        FPT_kmin, FPT_kmax = FPTIA[-2,0], FPTIA[-2,-1]
        
        ci.set_IA_PS(
            PS=FPTIA.flatten(order='C'),
            kmin=FPT_kmin,
            kmax=FPT_kmax,
            cutoff=FPTIA_kcut,
            N=len(FPTIA[0]),
        )
        
        ci.set_bias_PS(
            PS=FPTbias.flatten(order='C'),
            kmin=FPT_kmin,
            kmax=FPT_kmax,
            cutoff=FPTIA_kcut,
            sigma4=sigma4,
            N=len(FPTIA[0]),
        )
    else:
      ci.set_distances(
          z=self.z_interp_1D,
          chi=self.provider.get_comoving_radial_distance(self.z_interp_1D)*h,
      )
  
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  def get_neutrino_inputs(
      self,
      lnPL,  # ln of linear total matter power in (Mpc/h)^3, redshift fastest
      h,  # dimensionless Hubble constant H0/100
  ):
    """Return the massive-neutrino inputs of ci.set_cosmology.

    omegan2 is Omega_nu h^2 of massive neutrinos today, part of omegam.
    Halo variances use the cold dark matter + baryon spectrum P_cb at
    each redshift. Their mass-radius relation and mass-function density
    use rho_crit (Omega_m - Omega_nu). Total matter remains available
    for lensing and for the separate total-matter variance.

    lnPL_cb is ln P_cb on the same (k,z) grid and in the same units as
    lnPL. By default direct calls to halo functions can read this
    spectrum after any prediction. With skip_unused_cb_power enabled,
    an optical model without HOD or halo alignments clears that table.
    The massive-neutrino density still enters the background.

    When requested, P_cb comes from the provider's linear power for
    the pair ("delta_nonu", "delta_nonu").
      CAMB (use_emulator = 0): omegan2 is CAMB's omnuh2 and P_cb CAMB's
        own cold spectrum.
      emulators (use_emulator = 2): omegan2 = mnu (3.046/3)^0.75/94.0708
        [mnu in eV], the neutrino density the EXAMPLE_EMUL2 yaml files
        subtract from omegam h^2 when they derive omegach2. emulmps
        supplies P_cb as P_lin times the Eisenstein-Hu cold/total ratio
        (yaml option cold_power: eisenstein_hu).

    Arguments:
      lnPL = ln P_lin [(Mpc/h)^3], flattened as set_cosmology's lnP_linear
             (Fortran order: k index slow, z index fast)
      h    = H0/100

    Returns:
      The dimensionless density omegan2 and a float64 array with
      the shape of lnPL, or an empty array when P_cb is omitted.
    """
    if 2 == self.use_emulator:
      mnu = self.provider.get_param("mnu")
      omegan2 = mnu*(3.046/3.0)**0.75/94.0708
    else:
      omegan2 = self.provider.get_param("omnuh2")

    if not self._load_cb_power:
      # Empty input also removes a P_cb table left by an earlier model.
      return (omegan2, np.empty(0, dtype=np.float64))

    # Use the same extrapolation, grid and units as the total spectrum.
    PKL_cb = self.provider.get_Pk_interpolator(
        ("delta_nonu", "delta_nonu"),
        nonlinear=False,
        extrap_kmin=1e-6,
        extrap_kmax=2.5e2*self.accuracyboost,
    )
    k_grid = np.power(10.0, self.log10k_interp_2D)
    lnPL_cb = PKL_cb.logP(self.z_interp_2D, k_grid).flatten(order='F')
    lnPL_cb = lnPL_cb + np.log(h**3)
    return (omegan2, lnPL_cb)

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  @with_omp_threads
  def set_source_related(self, **params):
    """Hand the source-galaxy nuisance parameters of one sample to cosmolike.

    For each source bin i = 1..source_ntomo: the multiplicative shear bias
    roman_M<i> (shear calibration), the photo-z shift roman_DZ_S<i> and the
    intrinsic-alignment amplitudes roman_A1_<i> (tidal alignment, the NLA
    amplitude), roman_A2_<i> (tidal torquing) and roman_BTA_<i> (density
    weighting of the tidal-alignment term); A2 and BTA enter TATT only. A
    name missing from params counts as 0. With use_emulator = 1, photo-z shifts
    also reach the point-mass term; intrinsic alignment remains an emulator input.

    Arguments:
      params = the sample's parameter values by name; **params collects every
               keyword argument Cobaya passes (roman_M1=..., ...) into this
               dictionary

    Side effects: sets cosmolike's source nuisance parameters; with
    external_nz_modeling, re-sends the source n(z).
    """
    ntomo = self.source_ntomo
    # Each list below holds one value per bin: the inner comprehension builds
    # the names roman_M1 ... roman_M<ntomo>, and the outer one reads each
    # value from params (the second argument of get is the value used when
    # the name is absent).
    ci.set_nuisance_shear_calib(
        M=[params.get(p,0) for p in [survey+"_M"+str(i+1) for i in range(ntomo)]],
    )
    if not (1 == self.use_emulator):
      if self.external_nz_modeling: 
        # The source n(z) is re-sent at every sample so that a user function
        # can modify it with sampled parameters (for example, adding an
        # outlier population). The change acts on a copy, so self.source_nz
        # keeps the fiducial n(z); a user function goes between the copy and
        # set_source_sample:
        #   source_nz_local = f(source_nz_local, nuisance parameters)
       
        source_nz_local = self.source_nz.copy()

        ci.set_source_sample(source_nz_local)

      ci.set_nuisance_ia(
          A1=[params.get(p,0) for p in [survey+"_A1_"+str(i+1) for i in range(ntomo)]],
          A2=[params.get(p,0) for p in [survey+"_A2_"+str(i+1) for i in range(ntomo)]],
          B_TA=[params.get(p,0) for p in [survey+"_BTA_"+str(i+1) for i in range(ntomo)]],
      )
    # The point-mass term reads shifted source n(z) in every mode, including
    # when an emulator supplies the data vector. A user function that models
    # these shifts in its source n(z) would omit this call.
    ci.set_nuisance_shear_photoz(
        bias=[
            params.get(p,0)
            for p in [survey+"_DZ_S"+str(i+1) for i in range(ntomo)]
        ],
    )

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  @with_omp_threads
  def set_lens_related(self, **params):
    """Hand the lens-galaxy nuisance parameters of one sample to cosmolike.

    For each lens bin i = 1..lens_ntomo: the point-mass amplitude
    roman_PM<i> (the mass enclosed below the smallest gamma_t scales, which
    gamma_t still feels at larger radii; in 10^13 Msun/h), the galaxy-bias
    parameters roman_B1_<i> (linear; 1 when absent), roman_B2_<i>
    (quadratic), roman_BMAG_<i> (magnification), roman_B3NL_<i>
    (third-order nonlocal) and roman_BK_<i> (nonlocal), and the photo-z
    shift roman_DZ_L<i>. Other missing names count as 0. With
    use_emulator = 1 only the point mass is set.

    Arguments:
      params = the sample's parameter values by name (as in
               set_source_related)

    Side effects: sets cosmolike's lens nuisance parameters; with
    external_nz_modeling, re-sends the lens n(z).
    """
    ntomo = self.lens_ntomo
    ci.set_point_mass(
        PMV = [params.get(p, 0) for p in [survey+"_PM"+str(i+1) for i in range(ntomo)]],
    )
    if not (1 == self.use_emulator):
      ci.set_nuisance_bias(
          B1=[params.get(p,1) for p in [survey+"_B1_"+str(i+1) for i in range(ntomo)]],
          B2=[params.get(p,0) for p in [survey+"_B2_"+str(i+1) for i in range(ntomo)]],
          B_MAG=[
              params.get(p,0)
              for p in [survey+"_BMAG_"+str(i+1) for i in range(ntomo)]
          ],
          B3nl=[
              params.get(p,0)
              for p in [survey+"_B3NL_"+str(i+1) for i in range(ntomo)]
          ],
          BK=[params.get(p,0) for p in [survey+"_BK_"+str(i+1) for i in range(ntomo)]],
      )
      if self.external_nz_modeling: 
        # The lens n(z) is re-sent at every sample so that a user function
        # can modify it with sampled parameters (for example, adding an
        # outlier population). The change acts on a copy, so self.lens_nz
        # keeps the fiducial n(z); a user function goes between the copy and
        # set_lens_sample:
        #   lens_nz_local = f(lens_nz_local, nuisance parameters)
       
        lens_nz_local = self.lens_nz.copy()

        ci.set_lens_sample(lens_nz_local)

        # The photo-z shifts still apply on top of the re-sent n(z); a user
        # function that models them itself would drop this call.
        ci.set_nuisance_clustering_photoz(
            bias=[
                params.get(p,0)
                for p in [survey+"_DZ_L"+str(i+1) for i in range(ntomo)]
            ],
        )
      else:
        ci.set_nuisance_clustering_photoz(
            bias=[
                params.get(p,0)
                for p in [survey+"_DZ_L"+str(i+1) for i in range(ntomo)]
            ],
        )

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  def compute_logp(self, datavector):
    """Return ln L = -chi^2/2 of a theory data vector.

    ci.compute_chi2 compares the vector with the data on the unmasked
    entries, using the inverse of the masked covariance that init_data_real
    loaded.

    Arguments:
      datavector = full-length theory vector (masked entries included),
                   float64 numpy array

    Returns:
      float, the log-likelihood up to an additive constant

    Raises:
      LoggedError when another likelihood instance ran initialize after
      this one (the compiled module holds one set of native state).
    """
    # A shared test may call this through the class with self = None; the
    # ownership check applies only to a real instance.
    if self is not None and ACTIVE_LIKELIHOOD_ID != id(self):
      raise LoggedError(
          self.log,
          "CosmoLike state belongs to another likelihood instance",
      )
    # CARMA borrows the array during scoring. Keep its storage alive
    # and supply an owned, aligned vector even for strided or read-only input.
    theory = np.require(
        datavector,
        dtype=np.float64,
        requirements=["C", "A", "W", "O"],
    )
    return -0.5 * ci.compute_chi2(datavector=theory)

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  def logp(self, **params):
    """Return the log-likelihood of one sample; Cobaya calls this method.

    Arguments:
      params = the sample's parameter values by name

    Returns:
      float, ln L = -chi^2/2
    """
    return self.compute_logp(self.get_datavector(**params))

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  @with_omp_threads
  def get_datavector(self, **params):        
    """Return the full-length theory data vector of one sample.

    Dispatches to internal_get_datavector_emulator (use_emulator = 1) or to
    internal_get_datavector (CAMB and hybrid paths).

    Arguments:
      params = the sample's parameter values by name

    Returns:
      float64 numpy array in the layout [xi_+ and xi_- | gamma_t | w], one
      entry per data point, masked entries set to 0

    Raises:
      LoggedError when another likelihood instance ran initialize after
      this one (the compiled module holds one set of native state).
    """
    # A shared test may call this through the class with self = None; the
    # ownership check applies only to a real instance.
    if self is not None and ACTIVE_LIKELIHOOD_ID != id(self):
      raise LoggedError(
          self.log,
          "CosmoLike state belongs to another likelihood instance",
      )
    if 1 == self.use_emulator:
      dv = self.internal_get_datavector_emulator(**params)
    else:
      dv = self.internal_get_datavector(**params)
    return np.array(dv,dtype='float64')

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------

  def internal_get_datavector_emulator(self, **params):
    """Assemble the theory vector from the data-vector emulators.

    The emulator theory blocks return each two-point block without shear
    calibration or point-mass term. This method places them in the 3x2pt
    layout (the blocks of absent probes stay 0); then cosmolike multiplies
    by the (1 + m) shear-calibration factors, adds the point-mass term to
    gamma_t when some roman_PM<i> is nonzero, and zeroes the masked
    entries. With use_baryon_pca it also adds the baryon PCs.

      sizes = [n_xi, n_gammat, n_w]   (n_xi counts xi_+ and xi_-)
      dv    = [xi | gamma_t | w]      length n_xi + n_gammat + n_w

    Arguments:
      params = the sample's parameter values by name

    Returns:
      float64 numpy array, the full-length theory vector

    Raises:
      ValueError when an emulator block has the wrong length or the probe
      name is unknown.

    Side effects: with print_datavector, writes (index, value) rows to
    print_datavector_file.
    """
    # ---------------------------------------------------------------
    # The shear calibration m and the point-mass amplitudes are not emulator
    # inputs: cosmolike applies them below. The point-mass term needs the
    # lens parameters and the cosmology, so set_lens_related and
    # set_cosmo_related run only when the probe set contains gamma_t and some
    # PM is nonzero (all(v == 0 for v in PM) is True when every PM is 0).
    PM = [
        params.get(p,0)
        for p in [survey+"_PM"+str(i+1) for i in range(self.lens_ntomo)]
    ]
    if self.probe not in ("xi", "xi_gg") and not all(0 == v for v in PM):
      self.set_lens_related(**params)
      self.set_cosmo_related()
    self.set_source_related(**params)
    # ---------------------------------------------------------------

    sizes = ci.compute_data_vector_3x2pt_real_sizes()
    total_size = int(np.sum(sizes))
    dv = np.zeros(total_size, dtype='float64') 
    
    if "xi" == self.probe:
      tmp = self.provider.get_cosmic_shear()
      if (len(tmp) != sizes[0]):
        raise ValueError(f'Incompatible Sizes (Emulator Cosmic Shear)')
      dv[0:sizes[0]] = tmp[0:sizes[0]]
    elif "xi_ggl" == self.probe:
      tmp1 = self.provider.get_cosmic_shear()
      tmp2 = self.provider.get_ggl()
      if (len(tmp1) != sizes[0] or 
          len(tmp2) != sizes[1]):
        raise ValueError(f'Incompatible Sizes (Emulator xi_ggl)')
      istart = 0
      iend = sizes[0]
      dv[istart:iend] = tmp1[0:sizes[0]]
      
      istart = sizes[0]
      iend = sizes[0]+sizes[1]
      dv[istart:iend] = tmp2[0:sizes[1]]
    elif "3x2pt" == self.probe:
      tmp1 = self.provider.get_cosmic_shear()
      tmp2 = self.provider.get_ggl()
      tmp3 = self.provider.get_wtheta()
      if (len(tmp1) != sizes[0] or 
          len(tmp2) != sizes[1] or
          len(tmp3) != sizes[2]):
        raise ValueError(f'Incompatible Sizes (Emulator 3x2pt)')
      istart = 0
      iend = sizes[0]
      dv[istart:iend] = tmp1[0:sizes[0]]
      
      istart = sizes[0]
      iend = sizes[0]+sizes[1]
      dv[istart:iend] = tmp2[0:sizes[1]]
      
      istart = sizes[0]+sizes[1]
      iend = sizes[0]+sizes[1]+sizes[2]
      dv[istart:iend] = tmp3[0:sizes[2]]
    elif "xi_gg" == self.probe:
      tmp1 = self.provider.get_cosmic_shear()
      tmp3 = self.provider.get_wtheta()
      if (len(tmp1) != sizes[0] or 
          len(tmp3) != sizes[2]):
        raise ValueError(f'Incompatible Sizes (Emulator 3x2pt)')
      istart = 0
      iend = sizes[0]
      dv[istart:iend] = tmp1[0:sizes[0]]
      
      istart = sizes[0]+sizes[1]
      iend = sizes[0]+sizes[1]+sizes[2]
      dv[istart:iend] = tmp3[0:sizes[2]]
    elif "2x2pt" == self.probe:
      tmp2 = self.provider.get_ggl()
      tmp3 = self.provider.get_wtheta()
      if (len(tmp2) != sizes[1] or
          len(tmp3) != sizes[2]):
        raise ValueError(f'Incompatible Sizes (Emulator 3x2pt)')
      istart = sizes[0]
      iend = sizes[0]+sizes[1]
      dv[istart:iend] = tmp2[0:sizes[1]]
      
      istart = sizes[0]+sizes[1]
      iend = sizes[0]+sizes[1]+sizes[2]
      dv[istart:iend] = tmp3[0:sizes[2]]
    else:
      raise ValueError(f'Unknown probe')

    if not self.use_baryon_pca: 
      if not all(0 == v for v in PM):
        dv = ci.compute_add_fpm_3x2pt_real_any_order(datavector=dv,
                                                     force_exclude_pm=0)
      else:
        dv = ci.compute_add_fpm_3x2pt_real_any_order(datavector=dv,
                                                     force_exclude_pm=1)
    else:
      Q = [
          params.get(p,0)
          for p in [survey+"_BARYON_Q"+str(i+1) for i in range(self.npcs)]
      ]
      if not all(0 == v for v in PM):
        dv = ci.compute_add_fpm_3x2pt_real_any_order_with_pcs(
            datavector=dv,
            Q=Q,
            force_exclude_pm=0,
        )
      else:
        dv = ci.compute_add_fpm_3x2pt_real_any_order_with_pcs(
            datavector=dv,
            Q=Q,
            force_exclude_pm=1,
        )
    dv = np.array(dv, dtype='float64')
    
    # print_datavector: two columns, the entry index and the value; fmt is
    # the tuple ('%d', '%1.8e'), one format per column.
    if self.print_datavector:
      size = len(dv)
      out = np.zeros(shape=(size, 2))
      out[:,0] = np.arange(0, size)
      out[:,1] = dv
      fmt = '%d', '%1.8e'
      np.savetxt(
          self.print_datavector_file,
          out,
          fmt = fmt,
      )
    return dv

  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------

  def internal_get_datavector(self, **params):
    """Compute the theory vector with cosmolike (CAMB and hybrid paths).

    Hands the cosmology and the nuisance parameters of the sample to
    cosmolike (the lens parameters only when the probe set has galaxies),
    then computes the full-length vector with masked entries set to 0. With
    create_baryon_pca it first computes the baryon principal components and
    saves them to filename_baryon_pca; with use_baryon_pca it adds
    sum_i Q_i PC_i, where Q_i = roman_BARYON_Q<i>.

    Arguments:
      params = the sample's parameter values by name

    Returns:
      the theory vector as a list of floats (get_datavector converts it to
      a numpy array)

    Side effects: writes filename_baryon_pca (create_baryon_pca) and
    print_datavector_file (print_datavector).
    """
    self.set_cosmo_related()
    
    if "xi" != self.probe:
      self.set_lens_related(**params)
    self.set_source_related(**params)
    
    if self.create_baryon_pca:
      pcs = ci.compute_baryon_pcas(
          scenarios=self.baryon_pca_select_sims,
          allsims=self.allsims,
      )
      np.savetxt(self.filename_baryon_pca, pcs)
      datavector = ci.compute_data_vector_masked()
    elif self.use_baryon_pca: 
      Q = [
          params.get(p,0)
          for p in [survey+"_BARYON_Q"+str(i+1) for i in range(self.npcs)]
      ]
      datavector = ci.compute_data_vector_masked_with_baryon_pcs(Q=Q)
    else: 
      datavector = ci.compute_data_vector_masked()

    # print_datavector: same two-column file as in
    # internal_get_datavector_emulator
    if self.print_datavector:
      size = len(datavector)
      out = np.zeros(shape=(size, 2))
      out[:,0] = np.arange(0, size)
      out[:,1] = datavector
      fmt = '%d', '%1.8e'
      np.savetxt(
          self.print_datavector_file,
          out,
          fmt = fmt,
      )
    return datavector
