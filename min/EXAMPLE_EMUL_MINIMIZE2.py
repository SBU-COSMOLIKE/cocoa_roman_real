"""Find the best fit of Roman real-space cosmic shear with annealed emcee.

The likelihood is roman_real.cosmic_shear evaluated by the neural-network
emulator of the whole cosmic-shear data vector (use_emulator: 1, NLA
intrinsic alignments; cosmolike only applies the shear calibration).
Model: w0waCDM (w and w0pwa = w0 + wa sampled).
Nonlinear power of the emulator's training set: Halofit (Takahashi).
The project's CAMB and EMUL2 examples and synthetic data use mead2020,
so chains are not comparable to them at accuracy-test precision.

The search minimizes chi2 = -2 ln(posterior), priors included, with emcee
walkers at decreasing temperatures (min_chi2): a reimplementation of
Procoli (Karwal et al., arXiv:2401.14225). The best point, the chi2 of
each likelihood and of the prior, and the minimized chi2 are saved as one
row of <root>chains/<outroot>.txt.

Run from cocoa/Cocoa with MPI (rank 0 drives the search, the other ranks
evaluate walkers), for example (one command, wrapped here):

    mpirun -n 12 --oversubscribe python ./projects/roman_real/min/EXAMPLE_EMUL_MINIMIZE2.py
        --root ./projects/roman_real/ --outroot EXAMPLE_EMUL_MIN2 --nstw 450

Options: --nstw (emcee steps per walker per temperature), --root (folder
whose chains/ subfolder receives the output; pass it, the default names
another project), --outroot (output file name).
"""
import warnings
import os
# The filters below silence warnings that would repeat at every
# evaluation of a long run: scikit-learn's InconsistentVersionWarning
# (a stored model made with another scikit-learn version), sacc's column
# deprecation notice, numpy's invalid-value and overflow RuntimeWarnings,
# and the UserWarnings matched by their message text.
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
warnings.filterwarnings(
    "ignore",
    message=".*column is deprecated.*",
    module=r"sacc\.sacc"
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*invalid value encountered.*"
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*overflow encountered*"
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Hartlap correction*"
)
import functools, iminuit, copy, argparse, random, time 
import emcee, itertools
import numpy as np
from cobaya.yaml import yaml_load
from cobaya.model import get_model
from getdist import IniFile
from schwimmbad import MPIPool
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(prog='EXAMPLE_MINIMIZE1')
parser.add_argument("--nstw",
                    dest="nstw",
                    help="Number of likelihood evaluations (steps) per temperature per walker",
                    type=int,
                    nargs='?',
                    const=1,
                    default=200)
parser.add_argument("--root",
                    dest="root",
                    help="Name of the Output File",
                    nargs='?',
                    const=1,
                    default="./projects/lsst_y1/")
parser.add_argument("--outroot",
                    dest="outroot",
                    help="Name of the Output File",
                    nargs='?',
                    const=1,
                    default="example_min1")
# parse_known_args returns the options this parser defines and leaves
# any other command-line argument in unknown instead of stopping with an
# error (MPI launchers and mpi4py.futures may pass their own).
args, unknown = parser.parse_known_args()
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# The cobaya configuration as yaml text (a raw string, so the LaTeX
# backslashes of the labels stay as written): the roman_real
# cosmic-shear likelihood evaluated by the data-vector emulator
# (use_emulator: 1), the priors of every sampled parameter, and the
# emulator theory block (ord: its input parameters, in order;
# fast_params: the shear calibrations, which cosmolike applies to the
# emulated vector).
yaml_string=r"""
likelihood:
  roman_real.cosmic_shear:
    # path: the folder with this project's data (the .dataset file and the files it names)
    path: ./external_modules/data/roman_real
    # data_file: the .dataset file naming the data vector, covariance, n(z) files and mask
    # (example1.dataset assumes the lens sample equals the source sample)
    data_file: example1.dataset

    # numerical accuracy
    # accuracyboost: the global CosmoLike accuracy knob. It multiplies the density of
    # CosmoLike's internal tables (redshift, wavenumber and multipole grids, and the
    # radial grid of the non-Limber C_ell) and the k_max asked of CAMB
    # (kmax_boltzmann x accuracyboost); above 1 it also tightens the non-Limber
    # early-exit tolerances. Larger = more accurate, slower. The quadrature node counts
    # are set separately (integration_accuracy)
    accuracyboost: 1.0
    # the options below are used only when use_emulator: 0 or 2
    # internal_accuracyboost: resolution of CFAST-PT, the C code that computes the
    # one-loop power spectra (TATT intrinsic alignments, nonlinear galaxy bias): it
    # multiplies the FFTLog k grid of its convolutions. accuracyboost sets the density
    # of the output table CosmoLike interpolates and multiplies this grid too.
    # Larger = finer convolutions, slower
    internal_accuracyboost: 1.0
    # nonlimber_accuracyboost: density of the radial (comoving-distance) grid on which
    # the exact (non-Limber) C_ell sample the galaxy kernels before the FFTLog
    # transform, on top of accuracyboost (which multiplies it too). Thin lens bins, or
    # an n(z) that ends between grid points, need a finer grid. It does not change the
    # Limber C_ell or the P(k, z) tables
    # 4 in this project: the highest source bin's n(z) ends at z = 3.99, between radial
    # nodes at boost 1, where that bin's non-Limber correction to gamma_t is off by up
    # to 60% (tests/data_vector/README.md);
    # used only when adopt_limber_gg: 0 or adopt_limber_gs: 0
    nonlimber_accuracyboost: 4.0
    # nonlimber_zmax: upper redshift of that radial grid (core default and minimum 4.0).
    # Every lens and source kernel must end below it: a grid that stops inside a kernel
    # truncates its non-Limber C_ell
    # 4.5 in this project clears the n(z) end at z = 3.99, which a grid ending at 4.0
    # truncates (tests/data_vector/README.md);
    # used only when adopt_limber_gg: 0 or adopt_limber_gs: 0
    nonlimber_zmax: 4.5
    # pk_z_refinement: how finely CosmoLike samples P(k, z) in redshift. CAMB (or the
    # emulator) returns P(k, z) at a few redshifts (140 for CAMB), joined by a smooth
    # cubic spline. Once per cosmology, CosmoLike evaluates that spline on its own,
    # denser z grid; inside every integral it then interpolates linearly between those
    # grid points (fast, with an error that shrinks as the grid gets denser).
    # accuracyboost sets the grid density and pk_z_refinement multiplies it by an
    # integer; the CAMB or emulator run itself does not change. Fourier-space C_ell feel
    # the linear-interpolation error most: roman_fourier uses 2, real-space projects 1
    pk_z_refinement: 1
    # nonlimber_tolerance_gg: when galaxy clustering switches from the exact (non-Limber)
    # C_ell to the Limber approximation. The exact C_ell is costly, and at high ell it
    # approaches the cheap Limber one. For each lens bin, CosmoLike stops the exact
    # calculation at the first ell where the two differ by less than this fraction
    # (0.002 = 0.2%) and uses Limber above it. Smaller = more exact multipoles, slower;
    # accuracyboost above 1 tightens it (accuracyboost 2 gives a third). 0 = never switch,
    # the Fisher setting: a switch point that moves with the parameters would put a jump
    # in the derivatives
    # No early exit in this project: across the example priors the exit errs by up to
    # delta chi2 = 16, almost all in gamma_t (tests/data_vector/README.md);
    # used only when adopt_limber_gg: 0
    nonlimber_tolerance_gg: 0.0
    # nonlimber_tolerance_gs: the same switch for galaxy-galaxy lensing (0.01 = 1%)
    # No early exit in this project (see nonlimber_tolerance_gg);
    # used only when adopt_limber_gs: 0
    nonlimber_tolerance_gs: 0.0
    # lmax_nonlimber: the multipole where galaxy clustering and galaxy-galaxy lensing
    # switch from the exact (non-Limber, FKEM) C_ell to the Limber approximation (core
    # default 150): exact below it, Limber above, where Limber is accurate.
    # Larger = more exact multipoles, slower
    # This project caps at 200: across the example priors cap 150 errs by up to
    # delta chi2 = 48, almost all in gamma_t (tests/data_vector/README.md);
    # used only when adopt_limber_gg: 0 or adopt_limber_gs: 0
    lmax_nonlimber: 200
    # integration_accuracy: how many quadrature nodes the line-of-sight integrals use.
    # Each C_ell is an integral over comoving distance, computed as a weighted sum of the
    # integrand at fixed Gauss-Legendre nodes. This integer is a level on a ladder of
    # base node counts; every probe uses the same level, on its own ladder (cosmic
    # shear: 0 -> 96, 1 -> 128, 2 -> 256, 3 -> 512, ...; galaxy-galaxy lensing: 0 -> 64,
    # then the same). More nodes = more accurate, slower. accuracyboost, the global
    # knob for CosmoLike's tables, does not change these node counts
    integration_accuracy: 0

    # per-probe integration multipliers (used on every route)
    # A probe's node count is its ladder count times its own multiplier, rounded up:
    #   nodes = base(integration_accuracy) x integration_accuracy_<probe>
    # integration_accuracy refines every probe at once; a multiplier refines one probe
    # alone (integration_accuracy_gs: 2.0 at level 0 gives galaxy-galaxy lensing 128
    # nodes and leaves the other probes unchanged). 1.0 = the ladder count
    # integration_accuracy_ss: the multiplier for cosmic shear
    integration_accuracy_ss: 1.0
    # integration_accuracy_gs: the same multiplier for galaxy-galaxy lensing
    integration_accuracy_gs: 1.0
    # integration_accuracy_gg: the same multiplier for galaxy clustering
    integration_accuracy_gg: 1.0

    # Limber and non-Limber choices
    # the options below are used only when use_emulator: 0 or 2
    # adopt_limber_gs: galaxy-galaxy lensing: 1 = Limber at every multipole,
    # 0 = non-Limber below lmax_nonlimber
    adopt_limber_gs: 0
    # adopt_limber_gg: galaxy clustering: 0 = non-Limber below lmax_nonlimber,
    # 1 = Limber at every multipole
    adopt_limber_gg: 0
    # nonlimber_lowrank_gg: method of the non-Limber galaxy clustering: 0 = FKEM (default),
    # 1 = low-rank. FKEM computes the exact (non-Limber) C_ell with the linear P(k) only
    # and adds the nonlinear part in the Limber approximation. For a thin lens bin that
    # Limber part stays inaccurate up to high ell. The low-rank method keeps the full
    # nonlinear galaxy power in the exact calculation: an SVD writes sqrt(P_g(k, z)) as
    # a short sum of terms, each a function of k times a function of z, and FFTLog
    # projects each term. It matters only for thin bins (width dz << 0.2); for broader
    # bins FKEM is accurate and cheaper; used only when adopt_limber_gg: 0
    nonlimber_lowrank_gg: 0
    # nonlimber_lowrank_rank: number of SVD terms kept per lens bin (1-16; more = more
    # exact, slower); used only when nonlimber_lowrank_gg: 1
    nonlimber_lowrank_rank: 5
    # nonlimber_lowrank_lmax: ell below which the low-rank method computes the exact C_ell
    # (Limber above it); used only when nonlimber_lowrank_gg: 1
    nonlimber_lowrank_lmax: 150

    # table limits
    # the options below are used only when use_emulator: 0 or 2
    # lmax: highest multipole of CosmoLike's C_l tables. The real-space correlation
    # functions are Legendre sums of the C_l up to this multipole; the smallest angles
    # need the largest lmax
    lmax: 70000
    # kmax_boltzmann: largest wavenumber [1/Mpc] of the P(k, z) asked of CAMB (or the
    # emulator), times accuracyboost; CosmoLike extrapolates P(k) above it. It raises
    # the camb block's kmax when larger
    kmax_boltzmann: 7.5
    # growth_k: wavenumber [1/Mpc] at which the growth factor is read, as
    # D(z)/D(0) = sqrt(P_lin(z, k)/P_lin(0, k)). With massive neutrinos and dark-energy
    # perturbations the growth depends slightly on k; 0.05/Mpc is a sub-horizon scale,
    # the one the users of D(z) (IA amplitudes, one-loop terms, halo model) describe
    growth_k: 0.05

    # theory route and run options
    # use_emulator: theory route: 0 = Boltzmann code, 1 = data-vector emulators,
    # 2 = hybrid (emulated background and P(k), CosmoLike projections)
    use_emulator: 1
    # debug: CosmoLike log level debug instead of info
    debug: False
    # the options below are used only when use_emulator: 0 or 2
    # non_linear_emul: nonlinear P(k) on the Boltzmann route: 1 = EuclidEmulator2,
    # 2 = halofit (the camb block's halofit_version)
    non_linear_emul: 2
    # external_nz_modeling: who holds the redshift distributions n(z). 0 = CosmoLike reads
    # the n(z) files once and keeps them fixed for the whole run. 1 = Python keeps them
    # and resends them to CosmoLike at every evaluation, so they can change with nuisance
    # parameters. This is what PCA (principal-component) n(z) models need: each bin's n(z)
    # is the mean shape plus a few modes, n_i(z) = nbar_i(z) + sum_j u_j U_ij(z), whose
    # amplitudes u_j are sampled with the cosmology, so the full n(z) shape varies, not
    # only its mean (de Souza et al. 2026, arXiv:2602.09230, for Roman). Costs a little time
    # per evaluation; leave 0 when the n(z) is fixed or moves only by shifts
    external_nz_modeling: 0

    # intrinsic alignments
    # the options below are used only when use_emulator: 0 or 2
    # IA_redshift_evolution: 0 = no IA (amplitudes zero), 1 = the luminosity-function NLA
    # amplitude (IA_NLA_LF), 2 = one amplitude per source bin, 3 = a power law in (1+z)
    IA_redshift_evolution: 3
    # IA_model: 0 = NLA, 1 = TATT
    IA_model: 0
    # IA_code: 0 = CFAST-PT (default), 1 = FAST-PT (accuracy tests only);
    # used only when IA_model: 1
    IA_code: 0

    # baryonic feedback
    # use_baryon_pca: marginalize baryonic feedback over the amplitudes of principal
    # components added to the data vector (read from the .dataset's baryon_pca_file);
    # used only when create_baryon_pca: False and external_baryon_suppression: False
    use_baryon_pca: False
    # the options below are used only when use_emulator: 0 or 2
    # add_baryons_on_dv: contaminate the matter power with the hydro simulation named
    # by which_bsims_add_on_dv;
    # used only when create_baryon_pca: False and external_baryon_suppression: False
    add_baryons_on_dv: False
    # which_bsims_add_on_dv: the hydro-simulation scenario add_baryons_on_dv applies;
    # used only when add_baryons_on_dv: True
    which_bsims_add_on_dv: "antilles-2"
    # create_baryon_pca: this run computes the baryon PCs from baryon_pca_select_sims
    # and writes them to filename_baryon_pca
    create_baryon_pca: False
    # baryon_pca_select_sims: the simulation scenarios the PCs are built from;
    # used only when create_baryon_pca: True
    baryon_pca_select_sims: "antilles-2-99/antilles-101-378/antilles-380-400"
    # filename_baryon_pca: where create_baryon_pca writes the PCs;
    # used only when create_baryon_pca: True
    filename_baryon_pca: "./projects/roman_real/chains/pca.txt"
    # external_baryon_suppression: the bfmt theory block supplies the suppression S(k, z)
    # of the nonlinear power (excludes use_baryon_pca and add_baryons_on_dv);
    # used only when create_baryon_pca: False
    external_baryon_suppression: False

    # diagnostics
    # print_datavector: write the theory data vector to print_datavector_file at
    # every evaluation
    print_datavector: False
    # print_datavector_file: where the data vector is written;
    # used only when print_datavector: True
    print_datavector_file: "./projects/roman_real/chains/theory.modelvector"

params:
  As_1e9:
    prior:
      min: 0.5
      max: 5
    ref:
      dist: norm
      loc: 2.1
      scale: 0.65
    proposal: 0.4
    latex: 10^9 A_\mathrm{s}
    renames: A
  ns:
    prior:
      min: 0.87
      max: 1.07
    ref:
      dist: norm
      loc: 0.96605
      scale: 0.01
    proposal: 0.01
    latex: n_\mathrm{s}
  H0:
    prior:
      min: 55
      max: 91
    ref:
      dist: norm
      loc: 67.32
      scale: 5
    proposal: 3
    latex: H_0
  omegab:
    prior:
      min: 0.03
      max: 0.07
    ref:
      dist: norm
      loc: 0.0495
      scale: 0.004
    proposal: 0.004
    latex: \Omega_\mathrm{b}
  omegam:
    prior:
      min: 0.2
      max: 0.5
    ref:
      dist: norm
      loc: 0.316
      scale: 0.02
    proposal: 0.02
    latex: \Omega_\mathrm{m}
  w0pwa:
    prior:
      # w0 + wa > -3: below it the early phantom regime needs a costlier CAMB
      min: -3
      max: -0.01
    ref:
      dist: norm
      loc: -0.99
      scale: 0.05
    proposal: 0.05
    latex: w_{0,\mathrm{DE}}+w_{a,\mathrm{DE}}
  w:
    prior:
      min: -3
      max: -0.01
    ref:
      dist: norm
      loc: -0.99
      scale: 0.05
    proposal: 0.05
    latex: w_{0,\mathrm{DE}}
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # Nuisance parameters below (it overwrites the default settings)
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  roman_DZ_S1:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^1
  roman_DZ_S2:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^2
  roman_DZ_S3:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^3
  roman_DZ_S4:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^4
  roman_DZ_S5:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^5
  roman_DZ_S6:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^6
  roman_DZ_S7:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^7
  roman_DZ_S8:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,roman}^8
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  # Intrinsic alignment
  roman_A1_1:
    prior:
      min: -5
      max:  5
    ref:
      dist: norm
      loc: 0.7
      scale: 0.5
    proposal: 0.5
    latex: A_\mathrm{1-IA,roman}^1
  roman_A1_2:
    prior:
      min: -5
      max:  5
    ref:
      dist: norm
      loc: -1.7
      scale: 0.5
    proposal: 0.5
  roman_A2_1:
    value: 0.0
    latex: A_\mathrm{2-IA,Roman}^1
  roman_A2_2:
    value: 0.0
    latex: A_\mathrm{2-IA,Roman}^2
  roman_BTA_1:
    value: 0.0
    latex: A_\mathrm{BTA-IA,Roman}^1
  # ------------------------------------------------------------------------
  # ------------------------------------------------------------------------
  roman_M1:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^1
  roman_M2:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^2
  roman_M3:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^3
  roman_M4:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^4
  roman_M5:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^5
  roman_M6:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^6
  roman_M7:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^7
  roman_M8:
    prior:
      dist: norm
      loc: 0.0
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{roman}^8

theory:
  # emul_cosmic_shear: neural emulator of the cosmic-shear data vector (use_emulator: 1)
  emul_cosmic_shear:
    path: ./cobaya/cobaya/theories/
    stop_at_error: True
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: 'cuda'
      file:  ['./projects/roman_real/emulators/nla_cosmic_shear/w0wa_takahashi_cs_cnn.pt']
      extra: ['./projects/roman_real/emulators/nla_cosmic_shear/w0wa_takahashi_cs_cnn.h5']
      ord: [['As_1e9','ns','H0','omegab', 'omegam', 'w', 'w0pwa',
             'roman_DZ_S1','roman_DZ_S2','roman_DZ_S3','roman_DZ_S4',
             'roman_DZ_S5','roman_DZ_S6','roman_DZ_S7','roman_DZ_S8',
             'roman_A1_1','roman_A1_2']]
      fast_params: [['roman_M1','roman_M2','roman_M3','roman_M4',
                     'roman_M5','roman_M6','roman_M7','roman_M8']]
      extrapar: [{'MLA': 'CNN',
                  'INT_DIM_RES': 256,
                  'CNN_DIM': 576,
                  'KERNEL_DIM': 21,
                  'OUTPUT_DIM': 1080}]
"""
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# The cobaya Model evaluates the priors and the likelihood at a point;
# no cobaya sampler is involved.
model = get_model(yaml_load(yaml_string))
def chi2(p):
    """Return -2 ln(posterior) at a parameter point, priors included.

    Arguments:
      p = the sampled-parameter values in the order of
          model.parameterization.sampled_params(), as a sequence or
          as a dict (its values are taken in order)

    Returns:
      float, -2 (ln prior + ln likelihood); 1e20 where either is
      infinite or NaN, so the samplers treat the point as excluded.
      cached=False makes cobaya recompute the likelihood every time.

    Raises:
      ValueError when a parameter value is infinite or NaN.
    """
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    if np.any(np.isinf(p)) or  np.any(np.isnan(p)):
      raise ValueError(f"At least one parameter value was infinite (CoCoa) param = {p}")
    point = dict(zip(model.parameterization.sampled_params(), p))
    res1 = model.logprior(point,make_finite=False)
    if np.isinf(res1) or  np.any(np.isnan(res1)):
      return 1e20
    res2 = model.loglike(point,
                         make_finite=False,
                         cached=False,
                         return_derived=False)
    if np.isinf(res2) or  np.any(np.isnan(res2)):
      return 1e20
    return -2.0*(res1+res2)
def chi2v2(p):
    """Return the chi2 of each likelihood and of the prior at a point.

    Arguments:
      p = the sampled-parameter values, as in chi2

    Returns:
      numpy array [-2 ln L_1, ..., -2 ln L_n, -2 ln prior], one entry
      per likelihood of the model, then the prior.
    """
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    point = dict(zip(model.parameterization.sampled_params(), p))
    logposterior = model.logposterior(point, as_dict=True)
    chi2likes=-2*np.array(list(logposterior["loglikes"].values()))
    chi2prior=-2*np.atleast_1d(model.logprior(point,make_finite=False))
    return np.concatenate((chi2likes, chi2prior))
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
def min_chi2(x0, 
             cov, 
             fixed=-1, 
             nstw=200,
             nwalkers=5,
             pool=None):
    """Find the minimum of chi2 with an annealed emcee search.

    emcee is an ensemble sampler: nwalkers points (walkers) move together,
    and each proposal is built from the positions of other walkers. The
    search samples exp(-chi2/(2T)) at the decreasing temperatures
    T = 1, 0.25, 0.1, 0.005, 0.001, so the colder stages gather the
    walkers near the minimum (see the stage loop below).

    Arguments:
      x0       = starting point, the sampled-parameter values
      cov      = covariance [ndim, ndim] of the starting clouds
      fixed    = index of a parameter held at x0[fixed], or -1 for none
      nstw     = emcee steps per walker per temperature
      nwalkers = number of walkers
      pool     = an MPI pool that evaluates the walkers, or None

    Returns:
      [best point (the held parameter left out), its chi2 at T = 1]
    """
    def mychi2(params, *args):
        """Return chi2/T at params, with the fixed parameter put back.

        *args collects the extra positional arguments into the tuple
        args = (z, fixed, T): the held value, its index (> -1 when a
        parameter is held) and the temperature.
        """
        z, fixed, T = args
        params = np.array(params, dtype='float64')
        if fixed > -1:
            params = np.insert(params, fixed, z)
        return chi2(p=params)/T

    # Profile mode: parameter `fixed` is held at z = x0[fixed], so the
    # walkers move in the other ndim - 1 dimensions: its entry leaves x0,
    # and its row and column leave cov.
    if fixed > -1:
        z      = x0[fixed]
        x0     = np.delete(x0, (fixed))
        args = (z, fixed, 1.0)
        
        cov = np.delete(cov, (fixed), axis=0)
        cov = np.delete(cov, (fixed), axis=1)
    else:
        # no held parameter: the index -2 (any value <= -1) disables
        # the re-insertion in mychi2
        args = (0.0, -2.0, 1.0)
    
    def logprob(params, *args):
        """Return the log probability -chi2/(2T) that emcee samples;
        -inf marks an excluded point (chi2 = 1e20, inf or NaN)."""
        res = mychi2(params, *args)
        if (res > 1.e19 or np.isinf(res) or  np.isnan(res)):
          return -np.inf
        else:
          return -0.5*res
    
    class GaussianStep:
       """Gaussian draws around a point, covariance stepsize * cov.

       An instance is called like a function (that is what __call__
       defines): GaussianStep(stepsize=s)(x) is one draw centered on x.
       """
       def __init__(self, stepsize=0.2):
           """Store the draw covariance stepsize * cov."""
           self.cov = stepsize*cov
       def __call__(self, x):
           """Return one draw centered on x, an array of shape [1, ndim]."""
           return np.random.multivariate_normal(x, self.cov, size=1)   
    
    ndim        = int(x0.shape[0])
    nwalkers    = int(nwalkers)
    nstw        = int(nstw)
    # the annealing ladder; the starting clouds have covariance (T/3) cov
    temperature = np.array([1.0, 0.25, 0.1, 0.005, 0.001], dtype='float64')
    stepsz      = temperature/3.0

    partial_samples = []
    partial = []
    # Stage i: nwalkers walkers start from a Gaussian cloud around the best
    # point so far (covariance stepsz[i] * cov = (T_i/3) cov), run nstw
    # emcee steps each on exp(-chi2/(2 T_i)), and the stage's best sample
    # seeds the next stage. The moves mix differential evolution (80%)
    # and its snooker variant (20%), both built from other walkers.
    for i in range(len(temperature)):
        x = [] # Initial point
        for j in range(nwalkers):
            x.append(GaussianStep(stepsize=stepsz[i])(x0)[0,:])  
        sampler = emcee.EnsembleSampler(nwalkers, 
                                        ndim, 
                                        logprob, 
                                        args=(args[0], args[1], temperature[i]),
                                        moves=[(emcee.moves.DEMove(), 0.8),
                                               (emcee.moves.DESnookerMove(), 0.2)],
                                        pool=pool)    
        sampler.run_mcmc(np.array(x, dtype='float64'), 
                         nstw, 
                         skip_initial_state_check=True)
        samples = sampler.get_chain(flat=True, discard=0)
        # the stage's sample with the highest log probability; get_chain
        # and get_log_prob list the samples in the same order
        j = np.argmin(-1.0*np.array(sampler.get_log_prob(flat=True)))
        partial_samples.append(samples[j])
        partial.append(mychi2(samples[j], *args))
        x0 = copy.deepcopy(samples[j])
        sampler.reset()    
        j = np.argmin(np.array(partial))
        print(f"Partial ({i+1}/{len(temperature)}): "
              f"params = {partial_samples[j]}, and chi2 = {partial[j]}")
    # the best point over every stage
    j = np.argmin(np.array(partial))
    result = [partial_samples[j], partial[j]]
    return result
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
def prf(x0, nstw, cov, fixed=-1, nwalkers=5, pool=None):
    """Run min_chi2 from x0 (converted to a float64 array).

    The name refers to the profile step; with fixed = -1 it is a plain
    minimization. The arguments and the result are those of min_chi2.
    """
    res =  min_chi2(x0=np.array(x0, dtype='float64'), 
                    fixed=fixed,
                    cov=cov, 
                    nstw=nstw, 
                    nwalkers=nwalkers,
                    pool=pool)
    return res
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# The block below runs only when the file is executed as a script.
# MPIPool (schwimmbad) makes MPI rank 0 the master, which runs the
# code below; every other rank waits in pool.wait() and evaluates the
# walkers the master sends until the master closes the pool.
if __name__ == '__main__':
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)
        # ndim sampled parameters; nwalkers = max(3 ndim, number of MPI
        # processes), so every rank has a walker to evaluate
        dim      = model.prior.d()     
        nwalkers = max(3*dim,pool.comm.Get_size())
        nstw = args.nstw
        # starting point: drawn from the ref distributions of the yaml
        # until its posterior is finite (at most 1000 tries)
        (x0, results) = model.get_valid_point(max_tries=1000, 
                                             ignore_fixed_ref=False,
                                             logposterior_as_dict=True)
        # 1st: covariance of the starting clouds, from the prior (external
        # priors ignored) --------------------------------------------------
        cov = model.prior.covmat(ignore_external=True) # cov from prior
        
        # 2nd: the annealed search (Procoli, arXiv:2401.14225) --------------
        res = np.array(list(prf(np.array(x0, dtype='float64'), 
                               fixed=-1, 
                               nstw=nstw,
                               nwalkers=nwalkers,
                               pool=pool,
                               cov=cov)), dtype="object")
        xf = np.array([res[0]],dtype='float64')
        
        # 3rd: append chi2v2 (each likelihood, the prior) and the minimum's
        # chi2 ---------------------------------------------------------------
        xf = np.column_stack((xf, 
                              np.array([chi2v2(d) for d in xf], dtype='float64'),
                              res[1]))
        
        # 4th: save the row, with a header naming every column -------------
        names = list(model.parameterization.sampled_params().keys()) # Cobaya Call
        names = names+list(model.info()['likelihood'].keys())+["prior"]+["chi2"]
        os.makedirs(os.path.dirname(f"{args.root}chains/"),exist_ok=True)
        np.savetxt(f"{args.root}chains/{args.outroot}.txt", 
                   xf,
                   fmt="%.7e",
                   header=f"nswt (evals/Temp/walker)={nstw}\n"+' '.join(names),
                   comments="# ")