"""Compare full EMUL2 and CAMB predictions at fixed Roman real-space cosmologies.

At each saved point the two routes predict the same shear or 3x2pt
correlation functions with the same nuisance parameters. On the retained
survey rows, their difference is weighted by the inverse covariance:

    Δχ² = (d_EMUL2 − d_CAMB)ᵀ C⁻¹ (d_EMUL2 − d_CAMB).

The scientific target is Δχ² < 0.2. The command-line reporting threshold
--limit defaults to 1.

The saved benchmark. The standard run reads tests/fisher_reference/
(cosmic shear) or tests/fisher_reference/3x2pt/ (--probe 3x2pt). Its
benchmark.yaml fixes the likelihood, mask, covariance and ordinary numerical
settings. The tables prior_25_joint.txt and focused_25_joint.txt hold 25
broad-prior and 25 focused draws of the cosmology and nuisance parameters.
The focused draws retain the correlations of the saved bounded Fisher forecast.
The cosmologies satisfy 0.2 < Omega_m < 0.475 and 0.89 <= ns <= 1.04.
The physical baryon density obeys Omega_b h^2 < 0.035 (h = H0/100).
Both routes fix the neutrino mass sum at 0.06 eV and use plain mead2020.
Both routes evaluate exactly the same parameter rows. A run with other
--configuration, --models, --seed or --points values draws or reads its
own points from that configuration's priors, restricted to the same
region.

What a failure means. Without --advisory the exit code counts the points
with Δχ² >= limit together with the incomplete calculations. With --advisory
(the E5 pytest wrapper in data_vector/test_emul2.py) only an incomplete
calculation fails: a CAMB prediction that could not be computed, a
focused table that cannot be read, or no finite distance at all. Results,
failed points included, go to a new directory below chains/. Read its
summary.txt first, then distances.txt and points.txt to find the
cosmologies with a large prediction distance.

Run from activated Cocoa (one project at a time):
    python projects/roman_real/tests/compare_emulator_camb.py
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_real/tests/compare_emulator_camb.py --mpi

MPI assigns independent parameter points or Fisher columns to each rank;
OpenMP accelerates each rank's model evaluations. Keep BLAS at one thread.

Use EMULATOR_CODE_DIR and EMULATOR_DATA_DIR to select candidate checkouts.
COCOA_TEST_INTERFACE_DIR optionally selects an independently built native
interface.

The saved Fisher forecast supplies the focused sample and the 68% and
95% contours. check_fom_convergence.py calls main(fisher=True) for the
separate CAMB-only derivative check.
"""

import argparse
import os
from pathlib import Path
import sys

# Set thread ownership before NumPy, TensorFlow or the native library loads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

project = Path(__file__).resolve().parents[1]
root = project.parents[1]
core = root / "external_modules/code/cosmolike_core"
interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
sys.path.insert(0, str(core))
sys.path.insert(0, str(interface))
sys.path.insert(0, str(root / "cobaya"))

import cosmolike_roman_real_interface as ci
from shared_test_units import (
    run_matter_emulator_prior_check,
    plot_matter_emulator_fisher,
)


def fisher_calibration_columns(
    model,  # initialized Cobaya model at the fiducial point
    likelihood,  # Roman likelihood supplying the tomographic shear-bin layout
    center,  # sampled parameter values at the fiducial point
    steps,  # requested parameters mapped to their absolute stencil steps
    mpi_comm=None,  # MPI communicator accepted by the driver, unused here
):
    """Return exact shear-calibration derivatives for the Fisher test.

    The multiplicative shear calibration m_i of source bin i scales every
    cosmic-shear pair (i, j) by (1 + m_i)(1 + m_j). The derivative with
    respect to m_i is therefore the prepared vector divided by (1 + m_i)
    on the rows of every pair that contains bin i (twice for the auto pair
    i = j). It needs no new prediction and carries no finite-difference
    noise, so the roman_M<i> columns add nothing to the FoM noise estimate.

    The shared Fisher driver calls this at the fiducial state. Reading the
    native vector reuses that state and makes no CAMB call. Source-bin and
    angular-bin counts come from the initialized project likelihood. The
    shortcut holds only for the cosmic-shear likelihood (probe "xi")
    without baryon principal components (PCs): other probes and the
    additive PC templates are not scaled by (1 + m_i), so they keep
    numerical derivatives.

    Arguments:
      model      = the initialized Cobaya model.
      likelihood = its project likelihood (source_ntomo source bins,
                   ntheta angular bins per pair).
      center     = the sampled parameter values of the fiducial point.
      steps      = {name: absolute step} of the differentiated parameters;
                   only calibration names present here get a column.
      mpi_comm   = not used; the shared driver does not pass it.

    Returns:
      {name: (column, column)}. The shared driver expects the derivative at
      step h and at h/2; the exact column is the same at both. An empty
      dictionary when the shortcut does not apply.
    """
    if ("xi" != likelihood.probe or likelihood.use_baryon_pca
            or likelihood.create_baryon_pca):
        return {}
    from cosmolike_notebook_utils.fisher import shear_calibration_derivatives

    # Canonical ordering matters: to_input(dict) changes Cobaya's ordering.
    # check_sampled returns the sampled values in Cobaya's own order, and
    # to_input maps them to every input parameter by name.
    inputs = model.parameterization.to_input(
        sampled_params_values=model.parameterization.check_sampled(center),
    )
    names = ["roman_M" + str(i + 1) for i in range(likelihood.source_ntomo)]
    columns = shear_calibration_derivatives(
        vector=ci.compute_data_vector_masked(),
        calibration=[inputs[name] for name in names],
        nangular=likelihood.ntheta,
        real_space=True,
    )
    # Exact algebra has the same result at h and h/2; all other columns
    # still use the shared numerical derivative and convergence check.
    return {name: (columns[:, i], columns[:, i])
            for i, name in enumerate(names) if name in steps}


# E5 compares only points whose CAMB sigma8 lies in this window, the
# fiducial region the samplers reach: random and focused points outside
# it are drawn again; rows of a --points table outside it are not scored.
SIGMA8_WINDOW = (0.6, 1.0)


def main(
    *,
    fisher=False,  # True runs the CAMB Fisher convergence check
    ladders=None,  # named accuracy ladders available to the Fisher check
):
    """Parse the command line and run one emulator or FoM comparison.

    One parser serves two tests. With fisher=False (this file run directly,
    or test_emul2.py E5) it compares the candidate emulator with CAMB. With
    fisher=True (check_fom_convergence.py) it skips the emulator and runs
    the CAMB-only FoM convergence test. Options that belong to only one of
    the two tests are added only in that mode; set_defaults gives the other
    mode's attributes a value so the code below can read them in both.

    The standard benchmark applies when --configuration is the saved
    benchmark.yaml, --models is 25, --seed is 137 and no --points table is
    given. The emulator comparison then reads the saved prior_25_joint.txt and
    focused_25_joint.txt instead of drawing points, so every candidate is scored
    on the same cosmology and nuisance parameter rows.

    Arguments:
      fisher = True for the FoM convergence test, False (default) for the
               emulator comparison.

    Returns:
      nothing; the process exits with status 0 when every requested
      comparison passed and 1 otherwise. --plot-only redraws a saved
      comparison and exits with status 0.
    """
    description = (
        "Screen the CAMB Fisher FoM with one fixed stencil spacing."
        if fisher else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--configuration", default=None)
    parser.add_argument(
        "--probe",
        choices=("shear", "3x2pt"),
        default="shear",
        help="Probe selection for the saved benchmark",
    )
    parser.add_argument(
        "--models",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=137,
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--points",
        type=Path,
        help="Named-column parameter table instead of random draws",
    )
    parser.set_defaults(
        no_fisher=False,
        fisher_reference=None,
        plot_only=None,
        validate_fisher_steps=False,
        save_fisher_contours=False,
    )
    if fisher:
        parser.add_argument(
            "--validate-fisher-steps",
            action="store_true",
            help="Explicitly audit full h/h2 and higher-accuracy grids",
        )
        parser.add_argument(
            "--save-fisher-contours",
            action="store_true",
            help="Also integrate bounded contours for future plots",
        )
    else:
        parser.add_argument(
            "--no-fisher",
            action="store_true",
            help="Omit the saved Fisher contour",
        )
        parser.add_argument(
            "--fisher-reference",
            type=Path,
            help="Use a different saved Fisher reference directory",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="New result directory below project chains/",
    )
    if not fisher:
        parser.add_argument(
            "--plot-only",
            type=Path,
            help="Redraw a completed comparison directory",
        )
    parser.add_argument(
        "--fisher-sample-power",
        type=int,
        default=18,
        help="log2 bounded-Fisher proposals per repetition",
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="Report error sizes; fail only incomplete calculations",
    )
    parser.add_argument(
        "--local-points",
        type=Path,
        default=None,
        help="Named-column table replacing the generated local comparison points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute points and Fisher columns across MPI ranks",
    )
    parser.set_defaults(ladder=None, lcdm=False)
    if fisher and ladders:
        parser.add_argument(
            "--ladder",
            choices=ladders,
            help="Run this accuracy ladder of check_fom_convergence.py",
        )
    args = parser.parse_args()
    if args.ladder and args.validate_fisher_steps:
        parser.error("--ladder belongs to the cheap screen, not --validate-fisher-steps.")
    benchmark = project / "tests/fisher_reference"
    if "3x2pt" == args.probe:
        benchmark /= "3x2pt"
    benchmark_yaml = benchmark / "benchmark.yaml"
    if args.configuration is None:
        args.configuration = str(benchmark_yaml)
    # True when the run uses the saved benchmark yaml; only then is the
    # saved Fisher reference the default source of the plotted contours.
    standard_configuration = (project / args.configuration).resolve() == benchmark_yaml
    # Each rank owns its Cobaya model and native state. The shared test
    # distributes different jobs and lets rank zero write combined results.
    # Cobaya's own MPI remains disabled; this driver owns the work split.
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("Use --mpi with mpirun to distribute work without duplicate writes.")
    if 1 > args.models or 0 >= args.limit:
        parser.error("models and limit must be positive")
    points_file = args.points.resolve() if args.points is not None else None
    title = "Roman - Cosmic shear" if "shear" == args.probe else "Roman - 3x2pt"
    if not fisher and (mpi_comm is None or 0 == mpi_comm.Get_rank()):
        import matplotlib

        matplotlib.rcParams['mathtext.fontset'] = 'stix'
        matplotlib.rcParams['font.family'] = 'STIXGeneral'
        matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
        matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
        matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
        matplotlib.rcParams['xtick.bottom'] = True
        matplotlib.rcParams['xtick.top'] = False
        matplotlib.rcParams['ytick.right'] = False
        matplotlib.rcParams['axes.edgecolor'] = 'black'
        matplotlib.rcParams['axes.linewidth'] = '1.0'
        matplotlib.rcParams['axes.labelsize'] = 'medium'
        matplotlib.rcParams['axes.grid'] = True
        matplotlib.rcParams['grid.linewidth'] = '0.0'
        matplotlib.rcParams['grid.alpha'] = '0.18'
        matplotlib.rcParams['grid.color'] = 'lightgray'
        matplotlib.rcParams['legend.labelspacing'] = 0.77
        matplotlib.rcParams['savefig.bbox'] = 'tight'
        matplotlib.rcParams['savefig.format'] = 'pdf'
        matplotlib.rcParams['axes.labelsize'] = 24
        matplotlib.rcParams['xtick.labelsize'] = 22
        matplotlib.rcParams['ytick.labelsize'] = 19
        matplotlib.rcParams['legend.fontsize'] = 22
        matplotlib.rcParams['figure.titlesize'] = 26
    if args.plot_only is not None:
        if mpi_comm is not None and 0 != mpi_comm.Get_rank():
            sys.exit(0)
        output = args.plot_only.resolve()
        saved = output / "source.yaml"
        if saved.is_file():
            from cobaya.yaml import yaml_load_file

            titles = {
                "roman_real.cosmic_shear": "Roman - Cosmic shear",
                "roman_real.combo_3x2pt": "Roman - 3x2pt",
            }
            survey = next(iter(yaml_load_file(str(saved))["likelihood"]))
            title = titles.get(survey, "Roman")
        local = output / "local"
        plot_matter_emulator_fisher(
            output=output / "fisher",
            points_file=output / "points.txt",
            distances_file=output / "distances.txt",
            project_name=title,
            local_points_file=local / "points.txt" if local.is_dir() else None,
            local_distances_file=local / "distances.txt" if local.is_dir() else None,
        )
        sys.exit(0)
    output_dir = args.output.resolve() if args.output is not None else None
    local_points = args.local_points.resolve() if args.local_points is not None else None
    # Use both complete point tables for the ordinary prediction comparison.
    fixed_benchmark = (standard_configuration and 25 == args.models
                and 137 == args.seed and points_file is None)
    fisher_reference = args.fisher_reference
    if fisher_reference is not None:
        fisher_reference = fisher_reference.resolve()
    if fixed_benchmark and not fisher:
        points_file = benchmark / "prior_25_joint.txt"
        if local_points is None:
            local_points = benchmark / "focused_25_joint.txt"
        for required_table in (points_file, local_points):
            if not required_table.is_file():
                parser.error(f"Required benchmark table is missing: {required_table}")
    if standard_configuration and fisher_reference is None:
        fisher_reference = benchmark
    # The 3x2pt benchmark yaml declares one joint prior per lens bin i,
    # amplitude_cut_roman_B1_i, that keeps (A_s/A_s,fid) (b_i/b_i,fid)^2 <= 8.
    # A_s is the primordial amplitude (sampled as As_1e9 = 1e9 A_s, with
    # fiducial 2.1) and b_i the linear galaxy bias of lens bin i, whose
    # fiducial values are listed in scales. The shared Fisher code accepts
    # an external prior only when it is declared here with the same numbers,
    # as (amplitude name, bias name, A_s fiducial, b_i fiducial, limit).
    amplitude_bias_cuts = {}
    if standard_configuration and "3x2pt" == args.probe:
        scales = (
            1.18,
            1.4,
            1.55,
            1.71,
            1.9,
            2.15,
            2.52,
            2.44,
        )
        for index, scale in enumerate(scales, start=1):
            bias = f"roman_B1_{index}"
            amplitude_bias_cuts[f"amplitude_cut_{bias}"] = (
                "As_1e9",
                bias,
                2.1,
                scale,
                8.0,
            )
    # Galaxy clustering and galaxy-galaxy lensing use the non-Limber radial
    # grid. Refine that grid in the same three selected-column measurements
    # that calibrate the contours and estimate the forecast FoMs.
    accuracy_likelihood = None
    accuracy_camb = None
    confirmation_settings = None
    top_settings = None
    if (fisher and ladders and standard_configuration and "3x2pt" == args.probe
            and not args.ladder and not args.validate_fisher_steps):
        (
            higher,
            confirmation_settings,
            top_settings,
        ) = ladders["joint"]
        accuracy_likelihood, accuracy_camb = higher
    os.chdir(root)
    failed = run_matter_emulator_prior_check(
        sigma8_window=SIGMA8_WINDOW,
        amplitude_bias_cuts=amplitude_bias_cuts,
        project=project,
        project_name=title,
        mpi_comm=mpi_comm,
        configuration=args.configuration,
        get_precision=ci.get_inv_cov_masked,
        n_models=args.models,
        seed=args.seed,
        limit=args.limit,
        fisher=fisher,
        fisher_accuracy_likelihood=accuracy_likelihood,
        fisher_accuracy_camb=accuracy_camb,
        fisher_confirmation_settings=confirmation_settings,
        fisher_top_settings=top_settings,
        fisher_accuracy_ladder=ladders[args.ladder] if args.ladder else None,
        validate_fisher_steps=args.validate_fisher_steps,
        save_fisher_contours=args.save_fisher_contours,
        fisher_reference=None if args.no_fisher else fisher_reference,
        focused_models=25 if fixed_benchmark or local_points is not None else 0,
        output_dir=output_dir,
        fisher_sample_power=args.fisher_sample_power,
        points_file=points_file,
        advisory=args.advisory,
        local_points_file=local_points,
        derivative_provider=fisher_calibration_columns,
    )
    sys.exit(1 if failed else 0)

if "__main__" == __name__:
    main()
