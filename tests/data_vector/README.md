# Data-vector and likelihood tests

# Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#run_tests)
3. [Numerical accuracy in ΛCDM](#numerical_accuracy)
4. [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
5. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
6. [FoM convergence](#fom-convergence)
7. [Frozen regression and likelihood checks](#frozen_regression)
8. [The sector-ladder cache check](#cache_ladder)
9. [The per-observable multiplier check](#native_multiplier_test)
10. [Setting sequences](#setting_sequences)
11. [The photo-z convention checks](#photoz_conventions)
12. [Baryonic feedback checks](#baryon_checks)
13. [Frozen emulator checks](#advisory_checks)
14. [Scale-cut diagnostics](#scale_cut_diagnostics)
15. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
16. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
17. [The EE2 modification tests](#ee2_tests)

### Common questions

18. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: What does each file do?](#test_files)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
19. [Appendices about the stored inputs](#appendix_inputs)
    1. [FAQ: Which CAMB settings do the checks use?](#camb_baseline)
    2. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    3. [FAQ: Where does the N-random-models check read its settings?](#nmodels_settings)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project,
and look for a few types of bugs. The same test code runs in several
CosmoLike projects. The shared test units README of Cosmolike Core,
section "Running a project's data-vector tests", sorts the tests into
four categories (numerical accuracy, emulators, general checks and
sensitivity to physics choices) and names the pages that explain the
shared checks once. This guide gives the Roman real-space survey facts,
settings, results and figures, and the commands that differ.

The accuracy checks score candidate settings at the fiducial point of
each example, at *focused points* drawn from a Fisher forecast, which
select the MCMC settings, and at *broad points* drawn from the priors,
which select the postprocessing (*post*) settings. The shared section
"Test points and the selection rule" defines the points and the rule.

**The Roman real-space points.** The Roman real-space likelihoods
compute cosmic shear, galaxy–galaxy lensing and galaxy clustering as
angular correlation functions, with eight source bins and eight lens
bins. Every focused and broad point satisfies three bounds:

- $`\Omega_b h^2 < 0.035`$;
- $`0.6 \le \sigma_8 \le 1`$;
- $`\big(10^9 A_s/2.1\big) \,\max_{i=1,\dots,8}\big(b_1^{(i)}/b_{1,\rm fid}^{(i)}\big)^2 \le 8`$.

Here $`A_s`$ is the amplitude of the primordial scalar power spectrum
(fiducial $`10^9 A_s = 2.1`$), $`\sigma_8`$ the present-day amplitude
of the matter fluctuations on $`8\,h^{-1}\,\mathrm{Mpc}`$,
$`b_1^{(i)}`$ the linear galaxy bias of lens bin $`i`$ and
$`b_{1,\rm fid}^{(i)}`$ its fiducial value. The held draws keep
$`\Omega_m`$, $`A_s`$ and $`b_1^{(1)}, \dots, b_1^{(8)}`$ at the
fiducial; they vary $`H_0`$, $`\Omega_b`$, $`n_s`$, the NLA parameters
$`A_1^1`$ and $`A_1^2`$ and the parameters with Gaussian priors. The
TATT variants of the point-set tests draw their own points; the focused
ones come from a TATT Fisher matrix.

One saved point table of this project predates the $`\sigma_8`$ window
and the draws of the Gaussian-prior parameters: the broad
N-random-models table (`tests/nmodels_points_example2.npz`). Its
Gaussian-prior parameters sit at the fiducial, and its $`\sigma_8`$ is
not cut. The records in this guide that use the N-random-models points
read this table.

Most halo-model checks of this project run only with
`COCOA_HALO_SLOW=1`; the section [Halo-model checks](#halo_checks)
lists their files.

The appendix section [FAQ: What do the survey terms mean?](#terms)
defines the Roman real-space bins, probes and likelihoods.

## Test input and output <a name="test_io"></a>

Every output of the tests goes below the project's `chains/` folder,
`projects/roman_real/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/native_integration/`; commands keep the full path, because they
run from `Cocoa/`. The tests read the baseline copies of the examples in
`tests/baseline_yamls/`, and a test run writes only into its own run
folder, `chains/data_vector_tests/<run>/` (the shared test units README
of Cosmolike Core, section "Running a project's data-vector tests").

The checks use the CAMB settings of the baseline copies (the MCMC
settings) unless a section says otherwise; the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists them.

To check that their own w0wa MCMC examples use the selected settings,
users pass each example to `test_w0wa_accuracy.py --validate-production`
with `--yaml`.

**Step :one:**: Check one w0wa MCMC example against the selected settings.

```bash
python projects/roman_real/tests/data_vector/test_w0wa_accuracy.py --probe shear \
  --validate-production --yaml projects/roman_real/mcmc/EXAMPLE_MCMC3.yaml
```

Each run compares the example's numerical settings with the committed
selection and lists the settings that differ. Without `--yaml`, the
command checks the baseline copy instead.

## Regression against a frozen snapshot <a name="test_snapshots"></a>

The regression checks compare results with a saved snapshot of the
project, kept in `tests/frozen/`. The shared test units README of
Cosmolike Core, section "Frozen regression and likelihood checks",
gives the drift each check allows. In Roman real space they are:

- the $`\chi^2`$ checks of `test_examples.py` and `test_emul2.py`, at
  the snapshot's fixed points;
- the N-random-models check, which compares its predictions with the
  reference vectors stored in the snapshot.

The basic regression checks of `test_examples.py` use three
configurations of the snapshot, each one fixed parameter point with the
likelihood and settings of a baseline example:

1. cosmic shear (`EXAMPLE_EVALUATE1.yaml`)
2. 3×2pt (`EXAMPLE_EVALUATE2.yaml`)
3. 2×2pt (the same 3×2pt example, evaluated with the 2×2pt likelihood).

Each configuration runs the frozen-reference check and the
race-condition (OpenMP threading) check, with NLA and with TATT. The
TATT variants use a weak TATT point: its tidal amplitudes $`A_2`$ and
$`b_{\rm TA}`$ are 0.05, so they check the tidal second-order terms only
weakly. The TATT cases of the accuracy checks start from that point
too, so it stays unchanged.

The 3×2pt configuration also checks two additional points of the
snapshot, each in a process of its own:

- the strong TATT point ([record](../frozen/strong_tatt_example2.json)),
  the maximum a posteriori point of a DES Y6 cosmic-shear TATT chain,
  converted to the CosmoLike pivot redshift $`z = 0.62`$;
- the higher-order point ([record](../frozen/higher_order_example2.json)),
  with NLA, a nonzero quadratic bias $`b_2`$, magnification bias in the
  non-Limber galaxy–galaxy lensing, and point masses.

Each of the two checks passes when its $`\chi^2`$ stays within 0.2 of
the saved value and the [prediction distance](#accuracy_rule) of the
full data vector from its saved copy is below 0.2. The comments of
`tests/cocoa_test_utils.py` give the values of both points and the
pivot conversion. The appendix section
[FAQ: What does this project's snapshot hold?](#frozen_copy) lists the
files.

## How accurate is accurate enough <a name="accuracy_rule"></a>

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested data vector minus the reference
prediction, on the data vector rows that the scale-cut mask keeps.
$`C`$ is the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point: the MCMC settings at the
fiducial and the focused points, the post settings at the broad points.

A numerical error grows at parameter values far from the fiducial,
where the signal is larger while the covariance stays at its fiducial
value, and where more of the signal comes from small scales. The shared
test units README of Cosmolike Core, section "Reading a prediction
comparison", gives the origin of the limit, the DES Y3 model-validation
rules, and these reasons in full. In Roman real space, Figure 8 (the
section [Results](#nmodels_results)) shows where the broad points with
the largest $`\Delta\chi^2`$ lie.

## Summary of recommended settings <a name="recommended_settings"></a>

Table 1 lists the settings that change between the MCMC and the
post runs, with one post column for ΛCDM chains and
one for w0waCDM chains, and the setting of the Fisher derivatives, which
the [FoM convergence check](#fom-convergence) selects (Table 25). The
baseline copies (`tests/baseline_yamls/`) state the full settings of each
run. The Cosmolike Core README, FAQ "Which accuracy settings are
available?", explains what each key of Table 1 refines, the CAMB keys
included.

<!-- results: recommended_settings -->
**Table 1.** Recommended MCMC, post and Fisher settings, and the time
of one evaluation relative to the MCMC settings (last three rows). n/a:
the key does not apply, because cosmic shear has no galaxy clustering
and no galaxy–galaxy lensing. A dash: no record times that ratio.
`none`: the broad scan of that grid key selects no postprocessing value.

| Key | Shear, MCMC | Shear, ΛCDM post. | Shear, w0waCDM post. | Shear, Fisher | 3×2pt, MCMC | 3×2pt, ΛCDM post. | 3×2pt, w0waCDM post. | 3×2pt, Fisher |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accuracyboost` | 1 | 3 | 3 | 2 | 1 | 3 | 3 | 2 |
| `internal_accuracyboost` | 1 | 2 | 2 | 1 | 1 | 2 | 2 | 1 |
| `integration_accuracy` | 0 | 6 | 6 | 1 | 0 | 6 | 6 | 1 |
| `integration_accuracy_ss` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `integration_accuracy_gs` | n/a | n/a | n/a | n/a | 1 | 1 | 1 | 1 |
| `integration_accuracy_gg` | n/a | n/a | n/a | n/a | 1 | 1 | 1 | 1 |
| `lmax` | 75000 | 200000 | 200000 | 75000 | 100000 | 200000 | 200000 | 100000 |
| `lmax_nonlimber` | n/a | n/a | n/a | n/a | 225 | 600 | 800 | 225 |
| `nonlimber_accuracyboost` | n/a | n/a | n/a | n/a | 1 | 1 | 1 | 4 |
| `nonlimber_tolerance_gg` | n/a | n/a | n/a | n/a | 0.001 | 0 | 0 | 0 |
| `nonlimber_tolerance_gs` | n/a | n/a | n/a | n/a | 0.0002 | 0 | 0 | 0 |
| `pk_z_refinement` | 1 | none | 1 | 1 | 1 | none | 1 | 1 |
| `pk_k_refinement` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `lensing_efficiency_refinement` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `fastpt_refinement` | 1 | 2 | 1 | 1 | 1 | 2 | 1 | 1 |
| `kmax_boltzmann` | 7.5 | 40 | 40 | 7.5 | 7.5 | 40 | 40 | 7.5 |
| CAMB `AccuracyBoost` | 1.05 | 2 | 2 | 2 | 1.05 | 2 | 2 | 2 |
| CAMB `k_per_logint` | 10 | 50 | 50 | 50 | 10 | 50 | 50 | 50 |
| CAMB `kmax` | 10 | 50 | 50 | 10 | 10 | 50 | 50 | 10 |
| CosmoLike time (× MCMC) | 1 | – | 22 | – | 1 | 33 | 54 | – |
| CAMB time (× MCMC) | 1 | – | 13 | – | 1 | – | – | – |
| CosmoLike + CAMB time (× MCMC) | 1 | – | 13 | – | 1 | 13 | – | – |

**Notes on Table 1.**

- The Fisher columns keep the MCMC value of every key the FoM ladder
  does not select. No record times them.
- The cosmic-shear w0waCDM time ratios: each of the 25 broad w0wa
  points is timed once, in the evaluations that give its Δχ², on the
  same MPI rank for the MCMC and the post settings. The CosmoLike ratio
  is the ratio of the mean times; the CAMB and total ratios are the
  medians of the per-point ratios. The record names the machine and the
  rank layout.
- The 3×2pt time ratios come from the cost search (Table 19) for the
  ΛCDM column and from the native integration check in w0waCDM for the
  w0waCDM column; the paragraphs below explain both.
- The w0wa selection measures paired times anew in each run, so its
  affordable upgrade may differ between machines.
- Every column keeps the physics of the baseline copies: HMCode2020 for
  the nonlinear matter power and $`N_{\rm eff}=3.046`$. The tests concern
  numerical accuracy only and do not decide which physical prescription
  is better; the section [HMCode2020 and EuclidEmulator2](#halofit_ee2)
  reports how much such a choice changes the likelihood.

The repository's yamls ship the four grid keys at 1; the section
[Grid checks in ΛCDM](#grid_checks) measures them. A grid key whose
broad scan selects no postprocessing value (no candidate passes at
every broad point; the section [Redshift nodes of P(k, z)](#grid_pk_z)
explains the case) reads `none` in the ΛCDM post columns and keeps its
shipped value. `fastpt_refinement` enters only the TATT likelihoods;
the w0waCDM checks run NLA, so their columns keep the MCMC value.

**The ΛCDM post columns.** Each key comes from the ΛCDM check that
chooses it:

- the integration level from the native integration check (Table 2);
- the non-Limber cap and early exits from the non-Limber transition
  test (Table 6);
- the grid keys from the grid checks (Tables 13 to 16);
- the other keys from the cost search at one 3×2pt point (Table 19).

When the integration change
alone does not bring $`\Delta\chi^2`$ below 0.2 at that point, the
column also takes the raised `accuracyboost`, `internal_accuracyboost`,
`lmax`, `kmax_boltzmann` and three CAMB keys of the search's row with
all of them raised.

The search runs on 3×2pt with NLA, and the cosmic-shear column takes
the same values. The 3×2pt times come from the same search, which times
only 3×2pt, so the cosmic-shear time cells hold a dash. That search keeps the MCMC non-Limber settings, so the
times leave out the cost of the post non-Limber setting. An estimate
across that search and the
[postprocessing scan record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)
puts the CosmoLike ratio near 49 and the total near 14 with the cap of
600 and both early exits off. Each change
passes in its own check; the column as a whole is not scored as one
setting.

**The w0waCDM post columns.** The CosmoLike keys come from
the native integration check in w0waCDM (Table 20); the CAMB keys and
`kmax_boltzmann` from the postprocessing candidate of the limited
N-random-models check in w0waCDM (a column of Table 21).

For cosmic shear the column is scored as one setting against the
finer reference of the w0wa scan ([score_w0wa_table1_post.py](score_w0wa_table1_post.py)).
Its score record (linked below) gives the largest $`\Delta\chi^2`$ at
the 25 broad and the 25 focused points, and the same evaluations give
the three shear time ratios.

For 3×2pt the scoring script stops when the column's non-Limber cap
lies above that of the finer reference,
which ends at cap 400; the non-Limber reference itself is the subject
of the section
[The non-Limber to Limber transition](#nonlimber_projection).
Without that score, the 3×2pt w0waCDM CosmoLike ratio comes from the
native integration check in w0waCDM at fixed CAMB, and its CAMB and
total ratios have no record.
[Cosmic shear column score and times](w0wa_accuracy/shear/table1_postprocessing.txt) ·
[Cosmic shear scan record](w0wa_accuracy/shear/cosmolike_postprocessing.txt) ·
[3×2pt scan record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)

# Running the tests <a name="run_tests"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the end-to-end tests", with `COCOA_PROJECT=roman_real`:
[run_end_to_end.sh](run_end_to_end.sh) runs every check of this guide
in a fixed order and writes all its results into one run folder. The
appendix section [FAQ: What does each file do?](#test_files) says what
each file of this folder does. On a cluster, the appendix section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy) submits
the run as one Slurm job.

**The order of the scripts.** The shared test units README of Cosmolike
Core, FAQ "What does the end-to-end run do?", describes the stages. In
Roman real space they run these scripts:

- **Stage 0, checks**: the check of the baseline yamls
  (`check_frozen_inputs.py`), the shared unit tests and the w0wa
  replays of `test_w0wa_accuracy.py`.
- **Stage 1, samples** (the section
  [Cosmologies and nuisance parameters](#native_integration_points)):
  `fisher_region.py`, the replay check of the focused draws
  (`check_frozen_inputs.py`) and the check of the reference store
  in `test_accuracy.py`.
- **Stage 2, selections**, in this order:
  1. the non-Limber MCMC setting (`nonlimber_settings_scan.py`);
  2. the native integration (`test_accuracy.py`);
  3. the non-Limber postprocessing setting (`nonlimber_settings_scan.py` again);
  4. Limber at every multipole (`nonlimber_limber_scan.py`);
  5. the radial grid density (`nonlimber_boost_scan.py`);
  6. the galaxy-bias engines (`test_nonlimber.py`);
  7. the grid checks (`accuracy_grid_scan.py`);
  8. the joint refinement of `lmax_nonlimber` and the integration level
     (`nonlimber_joint_refinement.py`).
- **Stage 3, fiducial checks**: pytest of this folder,
  `generate_photoz_convention_figure.py`,
  `test_scale_cut_diagnostics.py` and `test_matter_power.py`.
- **Stage 4**: the [N-random-models check](#nmodels_check)
  (`test_accuracy.py`).
- **Stage 5**: the [postprocessing cost diagnostic](#accuracy_cost)
  (`test_accuracy.py`, `cost_diagnostic_table.py`).
- **Stage 6**: [ΛCDM against w0waCDM](#numerical_accuracy_w0wa), the
  CosmoLike postprocessing and the w0waCDM columns of Table 1
  (`test_w0wa_accuracy.py`, `score_w0wa_broad_baseline.py`,
  `score_w0wa_table1_post.py`).
- **Stage 7**: the [hybrid-emulator test](#hybrid-emulator-accuracy-test)
  (`compare_emulator_camb.py`).
- **Stage 8**: the [FoM convergence](#fom-convergence) screens, only with
  `--with-fisher` (`check_fom_convergence.py`).
- **Stage 9**: the figures (the `plot_*.py` scripts).

**Failures in Stage 2.** A failed MCMC selection on the focused points
(items 1, 2, 5 and 7) stops the run, because the later steps read the
setting it selects. The scans on the broad points, Limber at every
multipole, the galaxy-bias engines and the joint refinement are tests:
the run records a failure in `summary.txt` and goes on.

**Failures in Stages 1 and 4.** Two more failures are test failures.
`summary.txt` lists each of them, the later steps still run, and the run
ends with status 1.

- **A Fisher summary of Stage 1 with a failed FoM verdict.** A Fisher
  summary (`fisher_region.py compute`) fails its FoM verdict when its
  last two accuracy settings differ by 1% or more in a figure of merit
  (FoM). When the output folder of the summary still holds every file,
  the run installs the summary into its copy of `tests/` and uses it in
  the later steps of Stage 1. Any other failure of a Fisher summary
  stops the run.
- **The N-random-models check of Stage 4.** The later stages still run.

## Running only the pytest checks <a name="run_pytest"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running only the pytest checks", with
`COCOA_PROJECT=roman_real`. The scans of stages 2, 5 and 6 are scripts,
not pytest tests, so pytest selects no setting. The halo-model files run
most of their checks only with `COCOA_HALO_SLOW=1` (the section
[Halo-model checks](#halo_checks)).

# Numerical accuracy in ΛCDM <a name="numerical_accuracy"></a>

The checks of this group measure the numerical accuracy of the
project's settings: each compares a prediction at candidate settings
with a much more accurate reference and scores the difference. The
shared test units README of Cosmolike Core, section "The survey
accuracy checks", explains their method; this group gives the Roman
real-space settings and results.

**How the checks build on one another**

1. Test line-of-sight integration settings (section [Native integration accuracy in ΛCDM](#native_integration_accuracy)).
2. Test non-Limber settings (section [The non-Limber checks in ΛCDM](#nonlimber_checks)).
3. Test the lookup-table grids one at a time (section [Grid checks in ΛCDM](#grid_checks)).
4. Test several non-line-of-sight-integration related settings together (section [Limited N-random-models check in ΛCDM](#nmodels_check)).

The section [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
repeats the first and the last of these checks with $`w_0`$ and $`w_a`$
free.

## Native integration accuracy in ΛCDM <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight that CosmoLike computes as a weighted sum at a finite number
of fixed Gauss–Legendre nodes in comoving distance. This section tests
only these integrations.

The key `integration_accuracy` sets the global integration level, and
one key per observable multiplies its node count: `integration_accuracy_ss`
(cosmic shear), `integration_accuracy_gs` (galaxy–galaxy lensing) and
`integration_accuracy_gg` (galaxy clustering). Larger values add
Gauss–Legendre nodes: the integrals become more accurate and slower.
The shared test units README of Cosmolike Core, section "Native
integration accuracy", explains the node counts.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. They use the MCMC settings of the baseline copies.

<!-- results: native_integration -->
**Table 2.** Integration settings of the native integration check and
their largest $`\Delta\chi^2`$ against the reference. The last column
gives the distance of the reference from the finer reference (higher
settings): a small value shows that the reference has converged. An
empty cell: the column's setting is the reference, so the distance is
not defined. A dash: not in a record.

|  | MCMC | Post | Reference | Finer reference |
| --- | --- | --- | --- | --- |
| `integration_accuracy` | 0 | 6 | 7 | 7 |
| `integration_accuracy_ss` | 1 | 1 | 4 | 8 |
| `integration_accuracy_gs` | 1 | 1 | 4 | 8 |
| `integration_accuracy_gg` | 1 | 1 | 4 | 8 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 2.6×10⁻⁴ | – |  | 5.1×10⁻¹³ |
| Cosmic shear, TATT | 2.5×10⁻⁴ | – |  | 8.8×10⁻¹² |
| 3×2pt, NLA | 1.3×10⁻³ | – |  | 1.8×10⁻¹¹ |
| 3×2pt, TATT | 8.2×10⁻⁴ | – |  | 3.6×10⁻⁹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 40.28 | 0.014 |  | 2.1×10⁻⁴ |
| Cosmic shear, TATT | 91.63 | 0.021 |  | 0.010 |
| 2×2pt, NLA | 0.12 | 6.0×10⁻⁵ |  | 1.4×10⁻¹⁰ |
| 2×2pt, TATT | 0.16 | 6.0×10⁻⁵ |  | 7.8×10⁻¹⁰ |
| 3×2pt, NLA | 110 | 0.037 |  | 5.7×10⁻⁴ |
| 3×2pt, TATT | 151 | 0.047 |  | 0.014 |

The scan stops at the first candidate that passes at the focused points,
so the post setting has no focused-point value. The broad-point scan
requires the reference to agree with the finer reference at every
point; its record gives that distance.

### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The focused and broad draws vary the cosmology and the nuisance
parameters together, and every candidate integration setting is
evaluated at the same points.

<img src="figures/test_points.png" width="900" alt="Roman real space: focused and broad test points over the Fisher 68% and 95% regions, cosmic shear below and 3x2pt above the diagonal">

**Figure 1.** Focused and broad points of the native integration check
in ΛCDM, in the cosmological parameters and the NLA alignment
parameters $`A_1^1`$ and $`A_1^2`$. Cosmic shear is shown in the lower triangle,
and 3×2pt in the upper triangle. Gray: the 68% and 95% regions of each
probe's Fisher forecast. Both likelihoods use the same broad points,
so both triangles show them. Shaded: what
the prior excludes inside the axis ranges.

The focused points of each probe are saved in `tests/fisher_reference/lcdm_forecast/`:

- cosmic shear: [focused_native_shear.npz](../fisher_reference/lcdm_forecast/focused_native_shear.npz);
- 3×2pt: [focused_native_3x2pt.npz](../fisher_reference/lcdm_forecast/focused_native_3x2pt.npz).

The TATT focused points of each probe are separate draws from that
probe's TATT Fisher forecast, stored in the same files. The records give
the Δχ² at each focused point:

- cosmic shear: [NLA](figures/focused_shear_nla.txt) ·
  [TATT](figures/focused_shear_tatt.txt) ·
  [focused selection](figures/focused_native_selection_shear.txt);
- 3×2pt: [NLA](figures/focused_3x2pt_nla.txt) ·
  [TATT](figures/focused_3x2pt_tatt.txt) ·
  [focused selection](figures/focused_native_selection_3x2pt.txt).

The broad points are saved in
[tests/fisher_reference/3x2pt/prior_25_joint.txt](../fisher_reference/3x2pt/prior_25_joint.txt)
(Figure 1). Every likelihood (cosmic shear, 2×2pt and 3×2pt, with NLA
and with TATT) is evaluated at these points, in ΛCDM
($`w_0 = -1`$, $`w_a = 0`$). The records give the Δχ² at each broad point:

- the [selection record](figures/native_integration_selection.txt);
- cosmic shear: [NLA](figures/native_integration_shear_nla.txt) ·
  [TATT](figures/native_integration_shear_tatt.txt);
- 2×2pt: [NLA](figures/native_integration_2x2pt_nla.txt) ·
  [TATT](figures/native_integration_2x2pt_tatt.txt);
- 3×2pt: [NLA](figures/native_integration_3x2pt_nla.txt) ·
  [TATT](figures/native_integration_3x2pt_tatt.txt).

The focused points come from the Fisher region cut to the priors (the
shared test units README of Cosmolike Core, FAQ "How do the priors
shape the focused points?").

### Finding the MCMC and Post integration settings <a name="native_setting_scan"></a>

The scan walks the candidates in the order of the shared section
"Native integration accuracy" and selects with its rule. The MCMC
setting is the first candidate with $`\Delta\chi^2 < 0.2`$ at every
focused point; the post setting is the first candidate, at least as
strict as the MCMC one key by key, with $`\Delta\chi^2 < 0.2`$ at every
broad point of every likelihood.

The Roman real-space examples set the magnification coefficients to
zero, so every lens bin integrates over one panel. At level 0 with unit
multipliers, one multipole then reads the power spectrum at 96
cosmic-shear nodes once, at 64 galaxy–galaxy lensing nodes in each of
the eight lens bins (512 reads) and at 128 clustering nodes in each lens
bin (1024 reads). The shared FAQ "Why do galaxy nodes cost more than
shear nodes?" explains the count.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman real space: 20 native settings, worst broad-point errors, and runtime relative to level 7 with local multipliers of 2">

**Figure 2.** The native settings: largest error at the broad
points (upper panel) and change of the mean
CosmoLike time relative to level 7 with local multipliers of 2 (lower
panel). The candidates are drawn in the order the selection goes
through them, from the fewest Gauss–Legendre nodes to the most. The
gray band marks the setting selected for postprocessing. A marker above the 0.2 line means that
at least one broad point fails, not that every point fails.
[Selection record](figures/native_integration_selection.txt)

The section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost) tests the selected
settings together with the other numerical settings at one point of the
N-random-models check, the broad 3×2pt point with the largest MCMC
distance. The MCMC settings pass at every focused point, so a failure at
this far-out point does not require raising them.

### Running the native integration check <a name="native_integration_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the native integration check", with
`COCOA_PROJECT=roman_real`; its Step :five: redraws Figure 2 from a
saved selection table. The reference settings need far more memory than
the MCMC settings: check the memory before a long run (the appendix
section [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)).

## The non-Limber checks in ΛCDM <a name="nonlimber_checks"></a>

At low multipoles CosmoLike replaces the Limber approximation of
cosmic shear, galaxy–galaxy lensing and galaxy clustering by a
non-Limber calculation, FKEM, which projects the linear part of the
power spectrum exactly and adds the rest in Limber. Two criteria decide where each
spectrum switches from FKEM to Limber: `lmax_nonlimber`, written
$`\ell_{\max,\rm NL}`$ in equations and also called the non-Limber
cap, and the early exits. The shared test units README of Cosmolike
Core, section "The non-Limber checks", gives the equations and the
method of each test.

Five tests check whether the non-Limber calculation is needed, where it
switches to Limber, and the calculation itself:

1. [**Limber at every multipole**](#nonlimber_fiducial): measures the
   change of the fit at the focused and broad points when Limber
   replaces the non-Limber calculation at every multipole, for one
   observable at a time: galaxy–galaxy lensing, clustering and cosmic
   shear.
2. [**The non-Limber to Limber transition**](#nonlimber_projection):
   chooses `lmax_nonlimber` and the early exits for MCMC and for postprocessing
   on the N-random-models points.
3. [**Low-rank clustering**](#nonlimber_lowrank):
   compares FKEM with the low-rank SVD engine in clustering, at the
   3×2pt fiducial and at points with free quadratic bias, where the two
   engines treat the
   non-separable part of the galaxy power spectrum differently.
4. [**The radial endpoint**](#nonlimber_endpoint):
   moves the maximum redshift of the non-Limber radial grid and checks
   that only its range changes.
5. [**Radial grid density**](#nonlimber_density):
   varies the density of the non-Limber radial grid,
   `nonlimber_accuracyboost`, on the N-random-models points and chooses
   it for MCMC and for postprocessing.

### Recommended non-Limber settings <a name="nonlimber_recommended"></a>

Table 3 lists the selected non-Limber settings. Each check keeps the
settings it does not vary at their MCMC values, except the
quadratic-bias study and the endpoint test, which run with their own
non-Limber settings; the study also computes the Fisher matrix of its
point draw at a raised `accuracyboost` and `integration_accuracy`.

The shared test units README of Cosmolike Core lists the settings of
both checks in the sections "Low-rank clustering" and "The radial
endpoint", and names a few values by role, such as "study cap";
Table 4 gives this project's value of each.
The tables write `lmax_nonlimber` as $`\ell_{\max}`$.

<!-- results: nonlimber_recommended -->
**Table 3.** Recommended non-Limber settings for MCMC and for
postprocessing, and the subsection that tests each. A larger
`lmax_nonlimber` or `nonlimber_accuracyboost` and a smaller early-exit
tolerance are more accurate; a tolerance of `0` turns the early exit off.

| Setting | What it controls | MCMC | Post | Tested in |
| --- | --- | ---: | ---: | --- |
| `adopt_limber_gs` | galaxy–galaxy lensing: Limber everywhere (1) or FKEM until the switch (0) | `0` | `0` | [Limber at every multipole](#nonlimber_fiducial) |
| `adopt_limber_gg` | clustering: Limber everywhere (1) or FKEM until the switch (0) | `0` | `0` | [Limber at every multipole](#nonlimber_fiducial) |
| `lmax_nonlimber` | first Limber multipole; the non-Limber calculation covers those below | `225` | `600` | [Transition](#nonlimber_projection) |
| `nonlimber_tolerance_gg` | early exit of clustering | `0.001` | `0` | [Transition](#nonlimber_projection) |
| `nonlimber_tolerance_gs` | early exit of galaxy–galaxy lensing | `0.0002` | `0` | [Transition](#nonlimber_projection) |
| `nonlimber_lowrank_gg` | clustering engine: FKEM (0) or low-rank SVD (1) | `0` | `0` | [Low-rank clustering](#nonlimber_lowrank) |
| `nonlimber_accuracyboost` | radial grid density | `1` | `1` | [Radial grid density](#nonlimber_density) |
| `nonlimber_zmax` | radial grid end (redshift) | `4.5` | `4.5` | behavior only, not the accuracy of 4.5: [Radial endpoint](#nonlimber_endpoint) |

<!-- results: nonlimber_check_values -->
**Table 4.** This project's values of the settings that the shared
tables of the quadratic-bias study name by role, one row per value.

| Setting | Value |
| --- | :---: |
| study cap | `225` |
| example's cap | `225` |
| stability cap of the settings scan | `600` |
| reference cap of the settings scan | `800` |
| example's value of `nonlimber_accuracyboost` | `1` |
| `integration_accuracy` of the Fisher stage | `1` |
| CAMB `AccuracyBoost` of the Fisher stage | `2` |
| CAMB `k_per_logint` of the Fisher stage | `50` |
| CAMB `kmax` of the Fisher stage | `10` |
| CAMB `lens_potential_accuracy` of the Fisher stage | `1` |

### Limber at every multipole <a name="nonlimber_fiducial"></a>

This check decides whether MCMC and postprocessing need the non-Limber
calculation. Each optical observable has a Limber switch: `1` uses
Limber at every multipole, and `0` keeps the non-Limber calculation.

- galaxy–galaxy lensing: `adopt_limber_gs`;
- galaxy clustering: `adopt_limber_gg`;
- cosmic shear: `adopt_limber_ss`.

The likelihood yamls with cosmic shear ship `adopt_limber_ss: 0`, so
cosmic shear uses FKEM below `lmax_nonlimber`. The data-vector emulator
examples (`use_emulator: 1`) set `adopt_limber_ss: 1`, because their
trained networks use Limber cosmic shear.

The check tests the switches of the blocks that the likelihood
computes. It uses the 3×2pt example at the focused, broad and held
points of the section
[Cosmologies and nuisance parameters](#nonlimber_tolerance_points), so
it tests all three switches. At each point the reference is the MCMC
prediction with every tested switch at `0`. When cosmic shear is
tested, the reference also changes two settings, which serve only the
comparison:

- `nonlimber_tolerance_ss` is 0, so cosmic shear has no early exit;
- `lmax_nonlimber` is 400, or the example's value when that is higher.

The check then sets one switch at a time to `1` and scores the change
as $`\Delta\chi^2`$ (section
[How accurate is accurate enough](#accuracy_rule)). A single point at
or above 0.2 keeps the non-Limber calculation on for that observable.
The focused points give the MCMC decision; the broad and held points
give the postprocessing decision.

When cosmic shear is tested, the check also scores every combination
of the switches against the reference, so the cross terms between the
blocks enter. In a combination where cosmic shear keeps FKEM, its early
exit uses the example's `nonlimber_tolerance_ss`. Two combinations must
have $`\Delta\chi^2 < 0.2`$ at every point, or the run stops before it
writes the record: every switch at `0`, and the selected switches.

Table 5 lists only the switches that its two records score: the
[MCMC record](figures/nonlimber_limber_scan_focused.txt) and the
[postprocessing record](figures/nonlimber_limber_scan.txt). The shared
test units README of Cosmolike Core, section "Limber at every
multipole", gives the decision rule and the method.

<!-- results: limber_every_multipole -->
**Table 5.** Limber at every multipole for one observable, against the
non-Limber calculation at the MCMC settings. Each row gives the points,
the largest Δχ², the number of points that fail and the decision.

| Observable | Points | Max $`\Delta\chi^2`$ | Points with $`\Delta\chi^2 \geq 0.2`$ | Non-Limber calculation needed |
| --- | --- | ---: | ---: | --- |
| Galaxy–galaxy lensing | 25 focused | 0.50 | 25 | MCMC: yes |
| Galaxy–galaxy lensing | 50 broad and held | 347 | 49 | Post: yes |
| Galaxy clustering | 25 focused | 9.09 | 25 | MCMC: yes |
| Galaxy clustering | 50 broad and held | 56.57 | 50 | Post: yes |

The pytest classes `TestNonLimberGG` and `TestNonLimberGGL` stay as
regression checks at the fiducial point. They pin the Δχ² of each
observable there and check that only its block of the data vector
changes. The section
[Running the non-Limber checks](#nonlimber_running) gives their
commands.
[Focused record](figures/nonlimber_limber_scan_focused.txt) ·
[Broad record](figures/nonlimber_limber_scan.txt)

#### Running the check <a name="nonlimber_limber_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the Limber check", with `COCOA_PROJECT=roman_real`.

### The non-Limber to Limber transition <a name="nonlimber_projection"></a><a name="nonlimber_tolerance"></a>

The settings scan chooses `lmax_nonlimber` and the early-exit
tolerances `nonlimber_tolerance_gg` (clustering) and
`nonlimber_tolerance_gs` (galaxy–galaxy lensing) for MCMC and for
postprocessing. It scores each combination against the reference cap
of Table 4 with every scanned early exit off, and compares the stability cap of
Table 4 with the reference to check convergence.

The scan adds the cosmic-shear tolerance `nonlimber_tolerance_ss` when
the scored data vector keeps FKEM shear, that is, when all three of
these hold:

- the data vector is in real space;
- the likelihood runs with `adopt_limber_ss: 0`;
- the mask keeps at least one cosmic-shear data point.

The scanned 3×2pt example meets all three: its real-space data vector
keeps cosmic-shear points, and it ships `adopt_limber_ss: 0`. Then
every setting also has a shear tolerance, and the reference turns the
shear early exit off as well. The scan adds
settings that set the three tolerances together, and settings that
vary only the shear tolerance, with the gg and gs exits off.

The joint refinement attributes the error of the MCMC setting to
`lmax_nonlimber` and to the integration level. The shared test units
README of Cosmolike Core, section "The non-Limber to Limber
transition", explains both criteria and both checks.

#### Cosmologies and nuisance parameters <a name="nonlimber_tolerance_points"></a>

Both checks use the focused, broad and held 3×2pt points of the section
[Limited N-random-models check in ΛCDM](#nmodels_check). The joint
refinement adds boundary points near the prior edge
$`\Omega_m = 0.475`$, where the non-Limber projection is hardest
(Figure 3).
[Boundary points](figures/nonlimber_cap_reference.json)

<img src="figures/nonlimber_tolerance_points.png" width="750" alt="Roman real space: the N-random-models points and the three boundary points of the non-Limber tolerance checks">

**Figure 3.** The points of the settings scan and the joint
refinement over the ΛCDM 3×2pt Fisher regions: the N-random-models
points of Figure 7 and the boundary points (stars). [Generator](plot_nonlimber_points.py)

#### Finding the MCMC and postprocessing non-Limber settings <a name="nonlimber_tolerance_results"></a>

The settings scan walks its candidates in the fixed order of the shared
section and selects with its rule; the post setting must pass at the
held points as well as at the broad points.

<!-- results: nonlimber_settings_scan -->
**Table 6.** The settings scan of `lmax_nonlimber` and the early exits.
Each row gives a setting, the points it is scored at and its largest
Δχ² against the reference (`lmax_nonlimber: 800`, every early exit
off). A setting is $`\ell_{\max}`$, the value of `lmax_nonlimber`, and the
early-exit tolerances gg (clustering), gs (galaxy–galaxy lensing) and
ss (cosmic shear). Cosmic shear uses FKEM in this project, so the scan
sets the ss tolerance too. In parentheses: the number of points at or
above 0.2. The stability rows give the distance of `lmax_nonlimber: 600`
from the reference.
[Focused selection](figures/nonlimber_settings_scan_focused.txt) ·
[Broad comparison](figures/nonlimber_settings_scan.txt)

| Setting | Points | Max $`\Delta\chi^2`$ |
| --- | --- | ---: |
| MCMC: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 25 focused | 0.016 |
| MCMC: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 50 broad and held | 3.25 (10) |
| Post: $`\ell_{\max}=600`$, gg 0, gs 0 | 50 broad and held | 0.066 (0) |
| $`\ell_{\max}=600`$, both exits off (stability) | 25 focused | 3.1×10⁻⁴ |
| $`\ell_{\max}=600`$, both exits off (stability) | 50 broad and held | 0.066 |

**How to read Table 6.** The MCMC row must stay below 0.2 at every
focused point. The post setting is the first setting in the scan order
that is at least as strict as the MCMC one, has the shear early exit
off and stays below 0.2 at every broad and held point. The broad record
names it, and Table 3 lists both settings.

The reference is one of the settings that the scan may choose. If the
post row is the reference setting, its Δχ² is zero by construction,
because the row compares the reference with itself. The row then shows
that no cheaper setting passed, not that the reference is accurate.

The stability rows test the reference. They must stay far below 0.2
for the reference to count as converged in `lmax_nonlimber`. At a point
where they do not, the scan has not shown that the reference is
accurate, and the post setting is provisional there. A large distance
also does not tell which of the two caps is closer to the converged
prediction.

**Known limitation.** A separate study tests whether cap 800 has
converged at six sensitive broad points
([nonlimber_reference_convergence.py](nonlimber_reference_convergence.py)).
It scans caps 800, 1200 and 1600 with radial boosts 4, 8 and 16, and it
compares cap 800 with boost 4 against cap 1600 with boost 16. The
largest Δχ² lies above the 0.2 limit, so cap 800 with boost 4 has not
converged at these points. The settings scan of Table 6 uses radial
boost 1.

The [scan record](figures/nonlimber_reference_convergence.txt) gives
that distance and identifies the point table by its digest. That table
differs from the current broad bank. Treat the postprocessing setting
in Table 3 as provisional.

#### The joint refinement <a name="nonlimber_joint"></a>

The joint refinement measures whether `lmax_nonlimber` or the integration level
dominates the error of the MCMC setting. Its reference is integration
level 7 at $`\ell_{\max,\rm NL}=400`$ with both early exits off.

<!-- results: joint_refinement -->
**Table 7.** The joint refinement. Each row compares a setting with the
reference, or two settings with each other, and gives the largest Δχ²
at the broad and held points (with its row of the record) and at the
boundary points. $`\ell_{\max}`$ in the rows is `lmax_nonlimber`.
[Producer](nonlimber_joint_refinement.py) ·
[Record](figures/nonlimber_cap_reference.txt) ·
[Scores](figures/nonlimber_cap_reference.json)

| Comparison | 50 broad and held | 3 boundary |
| --- | ---: | ---: |
| The MCMC setting against the reference | 29.77 (row 47) | 0.14 |
| $`\ell_{\max}`$ only: $`\ell_{\max}=225`$ with the MCMC early exits against the reference, both at level 7 | 2.68 (row 47) | 0.14 |
| Level only: level 0 against level 7, both at $`\ell_{\max}=225`$ with the MCMC early exits | 25.64 (row 47) | 2.4×10⁻³ |
| Level only: level 0 against level 7, both at $`\ell_{\max}=400`$ with exits off | 25.68 (row 47) | 2.4×10⁻³ |

<!-- results: joint_refinement_boundary -->
**Table 8.** The most sensitive of the boundary points: Δχ² of
$`\ell_{\max,\rm NL}=225`$ with the MCMC early exits against settings with higher
$`\ell_{\max,\rm NL}`$ and both early exits off, all at the MCMC integration level 0.
$`\ell_{\max}`$ in the rows is `lmax_nonlimber`.
[Record](figures/nonlimber_cap_reference.txt)

| Compared with | Δχ² of $`\ell_{\max}=225`$ |
| --- | ---: |
| $`\ell_{\max}=400`$ | 0.14 |
| $`\ell_{\max}=500`$ | 0.15 |
| $`\ell_{\max}=600`$ | 0.16 |
| $`\ell_{\max}=600`$, `nonlimber_accuracyboost` 8 | 0.17 |

**How to read Tables 7 and 8.** The first row of Table 7 is the whole
error of the MCMC setting. The row that changes only `lmax_nonlimber`
($`\ell_{\max}`$ only) and the two level-only rows split it: the larger
of them names the control that carries the error. A change of the
integration level changes every block of the data vector, cosmic shear
included, so the level-only rows also contain the cosmic-shear part of
the native integration error (Table 2).

This project computes cosmic shear with FKEM (`adopt_limber_ss: 0`), so a
change of `lmax_nonlimber` can change cosmic shear below the cap. It does
not have to: when the shear early exit ends the exact part below both
caps, cosmic shear stays the same. The joint refinement scores the
cosmic-shear block, with its cross terms, together with the other blocks. With Limber shear (`adopt_limber_ss: 1`)
the cap must leave cosmic shear exactly unchanged, and the check stops if
it does not.

Table 8 shows, at the boundary point most sensitive to
`lmax_nonlimber`, the MCMC $`\ell_{\max,\rm NL}`$ with its early exits
against every higher $`\ell_{\max,\rm NL}`$, all at the MCMC level. The
[record](figures/nonlimber_cap_reference.txt) states the radial boost
(`nonlimber_accuracyboost`) of its rows; the last row of Table 8 raises
it. The record does not score the post setting.

### Low-rank clustering <a name="nonlimber_lowrank"></a>

FKEM projects only the linear part of the galaxy power spectrum
exactly. The low-rank engine factorizes the full spectrum of each lens
bin with a truncated singular-value decomposition (SVD) and projects
every term exactly. The two engines therefore differ in the nonlinear
part and in the terms of a second-order bias $`b_2`$, which FKEM
computes only in Limber. The shared test units README of Cosmolike
Core, section "Low-rank clustering", explains both engines.

#### At the fiducial <a name="nonlimber_lowrank_fiducial"></a>

The test computes the 3×2pt NLA fiducial with FKEM at the MCMC
`lmax_nonlimber` of Table 3 and with rank-5 SVD at its own cap, the
`nonlimber_lowrank_lmax` of the likelihood yaml. The distance
between the two engines must stay below 0.2, and it must agree within
10% with the value stored for this project.

#### The quadratic-bias study <a name="nonlimber_bias_study"></a>

The study frees $`b_2`$ independently in the eight lens bins, with
$`-3<b_2<3`$, and keeps the linear-bias priors and amplitude cuts. At
integration level 0, it compares FKEM with SVD ranks 5 (the rank of the
likelihood yamls) and 16 (the largest they accept). All three use the
study cap of Table 4 with both early exits off; Table 9 adds the caps
of the settings scan.

##### Cosmologies and nuisance parameters <a name="nonlimber_points"></a>

The study has its own broad and focused points in all sampled ΛCDM
cosmology and nuisance parameters, the second-order biases $`b_2`$
included (Figure 4). Its focused points come from its own Fisher
matrix, around a fiducial $`b_2`$ that follows from the linear bias of
each bin through the fit of the shared section; the derivatives use
the settings of the study's Fisher stage (the shared section, with this
project's values in Table 4).
[Points](figures/nonlimber_bias225/bias_points.npz) ·
[Fisher](figures/nonlimber_bias225/fisher.npz)

<img src="figures/nonlimber_bias_points.png" width="750" alt="Roman real space: the 25 broad and 25 focused points of the quadratic-bias study over its Fisher regions">

**Figure 4.** The broad and focused points of the quadratic-bias study
over the 68% and 95% regions of its Fisher matrix, in
the cosmological parameters, the NLA alignment parameters and the
second-order biases of lens bins 1 and 8. The axes stop at the study's
prior. [Generator](plot_nonlimber_points.py)

##### Results <a name="nonlimber_lowrank_results"></a>

![Clustering-engine distances for eight independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

**Figure 5.** Distances between the FKEM and rank-16 SVD clustering
engines, with a free quadratic bias in each lens bin, at the broad and
focused points. The contours apply the priors and marginalize the other
parameters.

The study is repeated at the stability and reference caps of the
settings scan (Table 4; the section
[The non-Limber to Limber transition](#nonlimber_projection)); the
shared section "Low-rank clustering" gives its pass rule.

<!-- results: bias_engines -->
**Table 9.** The engines at each $`\ell_{\max,\rm NL}`$ value, at the focused and broad
points with free $`b_2`$ (written $`\ell_{\max}`$ in the rows). The columns give
the largest Δχ² of three comparisons:

- FKEM against rank-16 SVD (broad: with the number of points at or above 0.2);
- rank 5 against rank 16;
- FKEM against FKEM at $`\ell_{\max,\rm NL}=225`$, at the broad points.

`bias_comparison_cap<cap>.png` draws Figure 5 for each added
$`\ell_{\max,\rm NL}`$ value.
[Distances](figures/nonlimber_bias225/bias_comparison.json)

| $`\ell_{\max}`$ | FKEM–SVD 16,<br>focused | FKEM–SVD 16,<br>broad | SVD 5–SVD 16,<br>largest | FKEM against<br>$`\ell_{\max}=225`$, broad |
| --- | ---: | ---: | ---: | ---: |
| 225 (MCMC) | 2.5×10⁻⁴ | 6.9×10⁻³ (0) | 6.4×10⁻⁴ | – |
| 600 | 1.7×10⁻³ | 24.91 (1) | 0.024 | 4.65 |
| 800 | 2.2×10⁻³ | 232 (1) | 0.044 | 5.12 |

**How to read Table 9.** The two FKEM–SVD columns compare the engines
at each $`\ell_{\max,\rm NL}`$; the study requires the focused column below 0.2.
The rank-5 column measures the truncation of the SVD engine of the
likelihood yamls. The last column compares FKEM with itself at the
study $`\ell_{\max,\rm NL}`$: it carries the `lmax_nonlimber` tail of Table 6, not
an engine difference, so a broad distance in the engine columns well
above the last column sits in the SVD engine.

Agreement between the engines measures their consistency, not their
absolute accuracy.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz)

The study computes cosmic shear with FKEM. A comparison of two engines at
one cap leaves cosmic shear and galaxy–galaxy lensing exactly unchanged,
so only clustering enters it. A comparison of two caps, as in the last
column, can also change cosmic shear and galaxy–galaxy lensing, and its
distance uses the full survey precision.

### Radial endpoint <a name="nonlimber_endpoint"></a>

Both non-Limber engines integrate over comoving distance on a grid that
ends at a maximum redshift, `nonlimber_zmax`. The project sets the
endpoint of Table 3; the library default, restored by a reset of the
native state, is 4.0, and the $`n(z)`$ of the highest source bin ends at
$`z=3.99`$, close to that default.

The endpoint test checks that the endpoint behaves as a setting of its
own; it does not measure how accurate the project's endpoint is. The
shared test units README of Cosmolike Core, section "The radial
endpoint", gives the settings of its sequence tests, which run FKEM and
rank-5 SVD with NLA and with TATT.

**Table 10.** The checks of the endpoint test
(`test_nonlimber_endpoint.py`). "Bit for bit" means exact equality of
every data-vector entry, with no numerical tolerance. The test's pytest run
reports the result of each check.

| Check | Engines | What it verifies |
| --- | --- | --- |
| Endpoint sequence, NLA | FKEM; SVD rank 5 | In one running process the endpoint moves from 4 to 5, then to 4.5, then back to 4. After each move the prediction must equal, entry by entry, the prediction of a new process started directly at that endpoint. So no table computed for an earlier endpoint is reused by mistake. |
| Endpoint sequence, TATT | FKEM; SVD rank 5 | The same sequence and comparison, with TATT intrinsic alignments. |
| The endpoint changes the prediction | FKEM | The predictions at endpoints 4 and 5 must both be finite and must differ, so the setting reaches the calculation. Moving back to 4 must give the first prediction again, entry by entry. |
| Default and accuracy boosts | – | After a reset of the native state the endpoint is the library default, 4.0. An endpoint set to 5.0 must stay 5.0 when `accuracyboost`, `integration_accuracy` and `nonlimber_accuracyboost` are raised: those settings refine the grid but never move its end. |
| Project yaml | – | When the 3×2pt example does not set the endpoint itself, the value must come from the likelihood yaml: 4.5, this project's choice. |
| Invalid values, compiled code | – | Invalid values (below 4.0, NaN and infinities) are sent to the compiled code, each in a new process. Each process must stop with an error containing `must be finite and >= 4.0`. |
| Invalid values, notebook wrapper | – | The notebook wrapper must refuse the same values with an error before they reach the compiled code, and keep the endpoint it had before. |

### Radial grid density <a name="nonlimber_density"></a>

The key `nonlimber_accuracyboost` sets the density of the non-Limber
radial grid and the FFTLog padding that grows with it. The scan scores
each candidate boost against a larger reference boost, at the
N-random-models points (the section
[The non-Limber to Limber transition](#nonlimber_tolerance_points)),
with the 3×2pt NLA example. A still larger boost, the finer reference,
checks that the reference has converged. The scan turns every early
exit off (gg, gs and ss), so only the radial grid and its padding
change from one boost to the next. The shared test units README of
Cosmolike Core, section "Radial grid density", explains the grid and
the scan.

<!-- results: radial_grid_density -->
**Table 11.** Largest Δχ² against the reference for each
`nonlimber_accuracyboost`, with the number of points at or above 0.2 in
parentheses, and the mean time of one CosmoLike data-vector computation
over the broad and held points (the record names the machine and the
rank layout). The row marked (reference) is the reference boost. The
row marked (finer reference) gives the distance of the finer reference
from the reference.
[Focused record](figures/nonlimber_boost_scan_focused.txt) ·
[Broad record](figures/nonlimber_boost_scan.txt)

| `nonlimber_accuracyboost` | Radial nodes | 25 focused | 50 broad and held | Time [ms] |
| --- | ---: | ---: | ---: | ---: |
| 1 (MCMC and post) | 512 | 1.4×10⁻⁴ (0) | 4.9×10⁻³ (0) | 189 |
| 2 | 1023 | 8.2×10⁻⁵ (0) | 0.017 (0) | 252 |
| 4 | 2045 | 2.7×10⁻⁵ (0) | 2.7×10⁻³ (0) | 383 |
| 8 (reference) | 4089 | – | – | 638 |
| 16 (finer reference) | 8177 | 5.7×10⁻⁵ (0) | 5.5×10⁻⁴ (0) | 1137 |

**How to read Table 11.** The MCMC setting is the smallest boost that
stays below 0.2 at every focused point. The scan chooses the post
setting among the boosts at or above the MCMC one:

1. A broad or held point where the reference and the finer reference
   differ by Δχ² of 0.02 or more is left out of the choice, because the
   reference is not reliable there.
2. The post setting is the smallest boost that stays below 0.2 at every
   point left in.
3. If no boost passes, another rule applies. The shared section "Radial
   grid density" gives it.

The table still counts every broad and held point, the points left out
included, so the post row can show points at or above 0.2. The records
name both settings and the points left out, and Table 3 lists the
settings. The finer-reference row must stay far below 0.2 for the
reference to count as converged.

### Running the non-Limber checks <a name="nonlimber_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the non-Limber checks", with `COCOA_PROJECT=roman_real`.
They run the fiducial projection checks, the engine switch, the
endpoint check, the quadratic-bias study (Figures 4 and 5), the radial
grid density scan (Table 11) and the transition checks (Tables 6 to 8).

## Grid checks in ΛCDM <a name="grid_checks"></a>

CosmoLike fills several lookup tables before it integrates along the
line of sight, and the global `accuracyboost` refines all of them at
once. The grid checks refine one table at a time: if each table passes
on its own, the MCMC and postprocessing settings can keep
`accuracyboost` at its MCMC value.

Each check changes one key, which multiplies the number of intervals of
one grid (Table 12). The checks use the likelihoods, points and
selection rule of the native integration check, with every other setting
at its MCMC value. The shared test units README of Cosmolike Core,
section "Grid checks", describes each grid.

**Table 12.** The grid keys. Candidates are listed in the order the
selection walks them. The FAST-PT settings are pairs
(`fastpt_refinement`, `internal_accuracyboost`).

| Key | Grid | Likelihoods | Candidates, in order | Reference | Finer reference |
| --- | --- | --- | :---: | :---: | :---: |
| `pk_z_refinement` | redshift nodes of P(k, z) | NLA | 1, 2, 4 | 8 | 16 |
| `pk_k_refinement` | wavenumber nodes of P(k, z) | NLA | 1, 2, 4 | 8 | 16 |
| `lensing_efficiency_refinement` | scale-factor grid of the lensing efficiencies | NLA | 1, 2, 4 | 8 | 16 |
| `fastpt_refinement`, `internal_accuracyboost` | FAST-PT output and convolution grids | TATT | (1, 1), (1, 2), (2, 1), (2, 2), (4, 1) | (8, 1) | (16, 1) |

<img src="figures/accuracy_grid_scans.png" width="900" alt="Roman real space: largest delta chi2 of each grid refinement against the reference, one panel per grid">

**Figure 6.** The grid checks: the largest Δχ² of each candidate
against the reference, one panel per grid. Blue circles: cosmic shear;
orange squares: 3×2pt. Solid lines with filled markers: the focused
points; dashed lines with open markers: the broad points. The last
entry of each panel gives the distance of the reference from the finer
reference.
The gray line marks the accuracy limit.

The records of a run are
`chains/accuracy_grid_scan/<effect>_<probe>_<bank>.txt`;
the committed records are
`figures/accuracy_grid_<effect>_<probe>_<bank>.txt`.

### Redshift nodes of P(k, z) <a name="grid_pk_z"></a>

The key `pk_z_refinement` multiplies the number of redshift intervals
of the matter-power tables that CosmoLike interpolates.

<!-- results: pk_z_nodes -->
**Table 13.** Redshift nodes of P(k, z): the selected settings and their
largest Δχ² against the reference. `none` in the postprocessing
column: the broad scan selects no value, because no candidate passes
at every broad point. An
empty cell: the column's setting is the reference, so the distance is
not defined.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `pk_z_refinement`, cosmic shear | 1 | none | 8 | 16 |
| `pk_z_refinement`, 3×2pt | 1 | none | 8 | 16 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 2.4×10⁻⁵ | none |  | 3.0×10⁻⁹ |
| 3×2pt, NLA | 8.8×10⁻³ | none |  | 2.4×10⁻⁶ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 6,311 | none |  | 0.97 |
| 3×2pt, NLA | 16,259 | none |  | 2.51 |

**How to read Table 13.** When no candidate passes at every broad
point, the broad scan selects no postprocessing value and the shipped
value stays at the MCMC value. The finer-reference column then says
whether the reference itself has converged at the broad points: a value
at or above 0.2 means that this check's references do not resolve the
broad tail of the redshift grid.

### Wavenumber nodes of P(k, z) <a name="grid_pk_k"></a>

The key `pk_k_refinement` multiplies the number of wavenumber
intervals of the same tables.

<!-- results: pk_k_nodes -->
**Table 14.** Wavenumber nodes of P(k, z): the selected settings and
their largest Δχ² against the reference. An empty cell: the column's
setting is the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `pk_k_refinement`, cosmic shear | 1 | 1 | 8 | 16 |
| `pk_k_refinement`, 3×2pt | 1 | 1 | 8 | 16 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 1.1×10⁻⁶ | 1.1×10⁻⁶ |  | 1.4×10⁻¹⁰ |
| 3×2pt, NLA | 8.1×10⁻⁴ | 8.1×10⁻⁴ |  | 1.8×10⁻⁹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 0.017 | 0.017 |  | 2.1×10⁻⁶ |
| 3×2pt, NLA | 0.034 | 0.034 |  | 4.7×10⁻⁶ |

### Scale-factor grid of the lensing efficiencies <a name="grid_lensing_efficiency"></a>

The key `lensing_efficiency_refinement` multiplies the number of
intervals of the scale-factor grid of the source-bin lensing
efficiencies. The same grid also sets the scale-factor tables of the
halo model, which only the halo-model tests of this project use.

<!-- results: lensing_efficiency -->
**Table 15.** Scale-factor grid of the lensing efficiencies: the
selected settings and their largest Δχ² against the reference. An
empty cell: the column's setting is the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `lensing_efficiency_refinement`, cosmic shear | 1 | 1 | 8 | 16 |
| `lensing_efficiency_refinement`, 3×2pt | 1 | 1 | 8 | 16 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 3.3×10⁻⁴ | 3.3×10⁻⁴ |  | 1.3×10⁻⁶ |
| 3×2pt, NLA | 1.5×10⁻³ | 1.5×10⁻³ |  | 2.2×10⁻⁶ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 0.030 | 0.030 |  | 8.3×10⁻⁶ |
| 3×2pt, NLA | 0.046 | 0.046 |  | 2.6×10⁻⁵ |

### FAST-PT grids <a name="grid_fastpt"></a>

Only the TATT likelihoods read the FAST-PT tables, so the check runs on
them, with the pairs (`fastpt_refinement`, `internal_accuracyboost`) of
Table 12. A null check confirms that the NLA likelihood of each probe
gives the same data vector, bit for bit, at the first candidate and at
the reference; the record of each run states the result.

<!-- results: fastpt_grids -->
**Table 16.** FAST-PT grids: the selected settings and their largest
Δχ² against the reference. An empty
cell: the column's setting is the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `fastpt_refinement`, cosmic shear | 1 | 2 | 8 | 16 |
| `internal_accuracyboost`, cosmic shear | 1 | 1 | 1 | 1 |
| `fastpt_refinement`, 3×2pt | 1 | 2 | 8 | 16 |
| `internal_accuracyboost`, 3×2pt | 1 | 1 | 1 | 1 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, TATT | 7.5×10⁻⁸ | 9.3×10⁻⁹ |  | 3.8×10⁻⁹ |
| 3×2pt, TATT | 5.6×10⁻⁷ | 2.8×10⁻⁸ |  | 1.6×10⁻⁹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, TATT | 0.73 | 0.042 |  | 3.5×10⁻⁴ |
| 3×2pt, TATT | 1.02 | 0.059 |  | 5.9×10⁻⁴ |

### Running the grid checks <a name="grid_checks_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the grid checks", with `COCOA_PROJECT=roman_real`. Its
last step draws Figure 6.

## Limited N-random-models check in ΛCDM <a name="nmodels_check"></a>

The checks before this one each change one family of settings. This
check raises several numerical settings simultaneously, including the
global `accuracyboost`, and compares the MCMC settings with that
reference (Table 17) at several points. Its MCMC and postprocessing
settings inherit the selections of the narrower checks. The Cosmolike
Core README and the shared test units README of Cosmolike Core, both in
the section "The N-random-models check", explain the check.

The check is limited in two ways:

- the test runs only on 3×2pt with NLA;
- the test's reference keeps the non-Limber keys at their MCMC values,
  but its raised global `accuracyboost` still tightens the non-Limber
  calculation: it divides both early-exit tolerances and makes the
  non-Limber radial grid denser (the values in parentheses of
  Table 17). The section
  [The non-Limber checks in ΛCDM](#nonlimber_checks) studies the
  non-Limber settings one at a time.

**The settings it tests.** Table 17 lists the raised settings of the
reference; they change simultaneously.

<a name="accuracy_raised_settings"></a>

<!-- results: nmodels_settings -->
**Table 17.** The settings of the check: the MCMC values of the baseline
copies, the reference, and the finer reference, which raises only the
integration multipliers to show that the reference has converged. In
parentheses, the value the code uses after the global `accuracyboost`.
The bold rows name the check that selects each group of keys. The
Cosmolike Core README, section "Accuracy checks", explains each setting.

| Setting | MCMC value | Reference | Finer reference |
| --- | --- | --- | --- |
| **[Native integration](#native_integration_accuracy)** |  |  |  |
| `integration_accuracy` (CosmoLike) | 0 | 10 | 10 |
| `integration_accuracy_ss`, `_gs`, `_gg` (CosmoLike) | 1 | 1 | 4 |
| **[Non-Limber checks](#nonlimber_checks)** |  |  |  |
| `lmax_nonlimber` (CosmoLike) | 225 | 225 | 225 |
| `nonlimber_tolerance_gg` (CosmoLike) | 0.001 | 0.001 (0.0002) | 0.001 (0.0002) |
| `nonlimber_tolerance_gs` (CosmoLike) | 0.0002 | 0.0002 (0.00004) | 0.0002 (0.00004) |
| `nonlimber_accuracyboost` (CosmoLike) | 1 | 1 (radial grid ×4) | 1 (radial grid ×4) |
| `nonlimber_zmax` (CosmoLike) | 4.5 | 4.5 | 4.5 |
| **[Grid checks](#grid_checks)** |  |  |  |
| `pk_z_refinement` (CosmoLike) | 1 | 1 | 1 |
| `pk_k_refinement` (CosmoLike) | 1 | 1 | 1 |
| `lensing_efficiency_refinement` (CosmoLike) | 1 | 1 | 1 |
| `fastpt_refinement` (CosmoLike) | 1 | 1 | 1 |
| `internal_accuracyboost` (CosmoLike) | 1 | 2 | 2 |
| **Global settings of this check** |  |  |  |
| `accuracyboost` (CosmoLike) | 1 | 3 | 3 |
| `lmax` (CosmoLike) | 75000 (shear); 100000 (3×2pt) | 200000 | 200000 |
| `kmax_boltzmann` (CosmoLike) | 7.5 | 40 | 40 |
| `AccuracyBoost` (CAMB) | 1.05 | 2 | 2 |
| `k_per_logint` (CAMB) | 10 | 50 | 50 |
| `kmax` (CAMB) | 10 | 50 | 50 |

### Cosmologies and nuisance parameters <a name="nmodels_draw"></a>

This test set of focused, held and broad points is shown in
Figure 7. The tables record each row's seed, and the tables' checksums are verified by the loader.
[50 broad and held inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

<img src="figures/nmodels_points.png" width="700" alt="Roman real space: the 25 focused, 25 broad and 25 held points of the N-random-models check over the LCDM 3x2pt Fisher regions">

**Figure 7.** Points of the N-random-models check over the 68%
and 95% regions of the ΛCDM 3×2pt Fisher matrix of the focused draws,
in the cosmological parameters and the NLA alignment parameters
$`A_1^1`$ and $`A_1^2`$. A broad or held point whose CAMB $`\sigma_8`$
(from its point table) lies outside $`0.6 \le \sigma_8 \le 1`$ is drawn as a
black cross. No $`\sigma_8`$ region is shaded: $`\sigma_8`$ depends on
more parameters than a panel shows.
[Generator](plot_nmodels_points.py)

### Results <a name="nmodels_results"></a>

Records are saved at
[All 75 distances](figures/accuracy_nmodels75_example2_seed137.txt) ·
[50-point record](figures/accuracy_nmodels_example2_seed137.txt) ·
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Reference focused vectors and precision](../frozen/nmodels_focused_example2.npz)

<!-- results: nmodels_distances -->
**Table 18.** Largest Δχ² of the 3×2pt MCMC predictions in each point
set, with the number of points at or above 0.2.
[All 75 distances](figures/accuracy_nmodels75_example2_seed137.txt)

| Points | Largest Δχ² | Points with Δχ² ≥ 0.2 |
| --- | ---: | ---: |
| 25 broad | 3,285 | 6 |
| 25 held | 282 | 6 |
| 25 focused | 0.030 | 0 |

**How to read Table 18.** The MCMC settings must stay below 0.2 at
every focused point; the broad and held rows are reported. Figure 8
shows where the points with the largest distances lie in parameter
space.

![Distances for 50 prior and 25 focused Roman real space 3×2pt predictions](figures/accuracy_nmodels75_example2_seed137.png)

**Figure 8.** $`\Delta\chi^2`$ of the 3×2pt MCMC predictions at the
focused, broad and held points.
The bottom-right panel shows why broad points fail: the clustering
signal grows as $`A_s \big(b_1^{(i)}\big)^2`$ while the covariance stays at its fiducial
value, so a numerical error that is a fixed fraction of the signal gives
a $`\Delta\chi^2`$ that grows with the amplitude.

### Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings <a name="accuracy_cost"></a>

The native integration check already chose the post integration
setting. This search finds which of the other CosmoLike and CAMB
settings must also be raised for postprocessing, and at what cost, at
one point: the broad point with the largest MCMC distance in the
N-random-models record.

The search starts from the MCMC settings with the post integration
setting of the native integration check (the gray band of Figure 2, read
from its [selection record](figures/native_integration_selection.txt))
and raises each other setting to its value in Table 17, one at a time
(`accuracyboost` also at 1.5 and 2), then all together. The shared test
units README of Cosmolike Core, section "The N-random-models check",
explains the search and its timings.

<!-- results: cost_search -->
**Table 19.** The configurations of the search and their Δχ² against
the two references of the search: the reference of Table 17 with
integration multipliers 4 instead of 1 (×4), and a finer one with
multipliers 8 (×8). The two time columns have different denominators
(the record names the machine and the rank layout):

- Full time: the wall time of one evaluation (CAMB + CosmoLike), as a
  percentage of the full time of the ×4 reference;
- CosmoLike time: the CosmoLike time of one evaluation, as a percentage
  of the CosmoLike time of the ×4 reference.

[Generator](cost_diagnostic_table.py).

| Configuration | Δχ² vs ×4 reference | Δχ² vs ×8 finer reference | Full time | CosmoLike time |
| --- | ---: | ---: | ---: | ---: |
| MCMC settings | 3,290 | 3,291 | 3% | 0% |
| post integration setting (PIS) | 3,891 | 3,892 | 6% | 4% |
| PIS + `accuracyboost=1.5` | 175 | 176 | 7% | 6% |
| PIS + `accuracyboost=2` | 149 | 149 | 8% | 7% |
| PIS + `accuracyboost=3` | 13.68 | 13.64 | 10% | 10% |
| PIS + `internal_accuracyboost=2` | 3,891 | 3,892 | 6% | 4% |
| PIS + `lmax=200000` | 3,899 | 3,901 | 6% | 4% |
| PIS + `kmax_boltzmann=40` | 4,216 | 4,218 | 7% | 5% |
| PIS + `AccuracyBoost=2` | 3,984 | 3,986 | 9% | 4% |
| PIS + `k_per_logint=50` | 3,896 | 3,898 | 8% | 5% |
| PIS + `kmax=50` | 4,234 | 4,236 | 7% | 4% |
| PIS + the other settings of the search raised | 3.9×10⁻⁴ | 1.1×10⁻³ | 38% | 11% |
| reference (all raised, level 10, ×4) | 0 | 1.7×10⁻⁴ | 100% | 100% |

**Results.**

Records are saved at
[Record](figures/accuracy_diagnostic/diagnostic.json) ·
[Theory vectors and precision](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz)

**How to read Table 19.** The rows give the post integration setting
alone, each other setting raised alone on top of it, and all of them
raised together. A row with $`\Delta\chi^2 < 0.2`$ removes the error at
this point, and its full-time column gives the price. The two time
columns are percentages of different reference times, so they cannot
be subtracted from each other.

Table 1 takes the other ΛCDM post settings from the first of these two
rows that stays below 0.2 against both references: the post integration
setting alone, then all settings raised together. Figure 9 draws the
rows of Table 19.

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman real space 3x2pt cost search: prediction distances and relative costs of the configurations">

**Figure 9.** Prediction distances of the configurations of the
search at the point of the rule, against the reference and the finer
reference, with their full and CosmoLike times, each relative to the
same time of the reference.

### Running the N-random-models check <a name="nmodels_running"></a>

Before changing a setting of this check or regenerating its
references, read the appendix section
[FAQ: Where does the N-random-models check read its settings?](#nmodels_settings).
Run the commands of the shared test units README of Cosmolike Core,
section "Running the N-random-models check", with
`COCOA_PROJECT=roman_real`. They draw Figure 8 into the folder of
`COCOA_ACCURACY_NMODELS_FIGURES` and run the postprocessing search
(Table 19). The steps below redraw Figure 8 from its saved
measurements.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The redraw
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Create the output folder.

```bash
mkdir -p projects/roman_real/chains/plot_nmodels
```

**Step :three:**: Redraw Figure 8 without running CAMB or CosmoLike.

```bash
python projects/roman_real/tests/data_vector/plot_nmodels_accuracy.py \
  --example example2 \
  --output projects/roman_real/chains/plot_nmodels/accuracy_nmodels75_example2.png
```

It reads the [75 scores](figures/accuracy_nmodels75_example2_seed137.txt),
the two point tables, the fiducial and the ΛCDM contours.

# Numerical accuracy in w0waCDM <a name="numerical_accuracy_w0wa"></a>

The checks of this group repeat two checks of the section
[Numerical accuracy in ΛCDM](#numerical_accuracy) with $`w_0`$ and
$`w_a`$ free, for the w0wa MCMC examples `mcmc/EXAMPLE_MCMC3.yaml`
(cosmic shear) and `mcmc/EXAMPLE_MCMC4.yaml` (3×2pt). The w0wa Fisher
region extends farther in $`\Omega_m`$ than the ΛCDM region, so
settings that are accurate in ΛCDM need not be accurate in w0waCDM.

1. Find the CosmoLike post settings (section
   [Native integration accuracy in w0waCDM](#cosmolike_postprocessing)).
2. Test the MCMC settings against a reference that raises several
   numerical settings simultaneously, `lmax_nonlimber` and early exits
   included
   (section [Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy)).

The shared test units README of Cosmolike Core, section "The w0waCDM
checks", explains the method of both checks.

## Native integration accuracy in w0waCDM <a name="cosmolike_postprocessing"></a>

The native integration check in w0waCDM repeats the check of the
section [Native integration accuracy in ΛCDM](#native_integration_accuracy)
with $`w_0`$ and $`w_a`$ free, for cosmic shear and 3×2pt with NLA, at
the broad w0wa points. The focused points already pass at the MCMC
settings (Table 22), so only the broad tail needs a post setting. The
scan also raises the other CosmoLike settings: `accuracyboost`,
`internal_accuracyboost`, `lmax` and `lmax_nonlimber`, while CAMB keeps
the MCMC settings of the w0wa example.

The last two rows of Table 20 give the settings of the reference and
of the finer reference. The finer-reference row gives the distance
between the two references, which must stay far below
$`\Delta\chi^2 = 0.2`$ for the reference to count as converged.

<!-- results: native_w0wa -->
**Table 20.** The largest Δχ² at the broad w0wa points, with the number
of points at or above 0.2 in parentheses; in the finer-reference row,
the distance of the reference from the finer reference. An empty cell:
the row is the reference, so the distance is not defined.

An integration setting is written as the four values
(`integration_accuracy`, `integration_accuracy_ss`,
`integration_accuracy_gs`, `integration_accuracy_gg`). Settings a row
does not name stay at their MCMC values, with two exceptions: a row
raising `lmax_nonlimber` turns every active non-Limber early exit off,
and a row raising `accuracyboost` lowers `kmax_boltzmann` so that
`accuracyboost` × `kmax_boltzmann`, the k range asked of CAMB, keeps
its MCMC value.

The scan gives both probes rows that raise `lmax_nonlimber`. These rows
and both references set the clustering, galaxy–galaxy lensing and
cosmic-shear tolerances (`nonlimber_tolerance_gg`, `_gs` and `_ss`) to
0 and compute cosmic shear with FKEM (`adopt_limber_ss: 0`). For cosmic
shear, only `nonlimber_tolerance_ss` applies. The records of Table 20
hold rows that raise `lmax_nonlimber` for 3×2pt only; the header of
each record lists the early exits of those rows and the settings of
its reference.
[Shear record](w0wa_accuracy/shear/cosmolike_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)

| Settings (CAMB at the MCMC settings) | Cosmic shear, NLA | 3×2pt, NLA |
| --- | ---: | ---: |
| MCMC settings, integration (0, 1, 1, 1) | 9,986 (7) | 79,691 (18) |
| Integration only, the grid row with the smallest largest Δχ² (shear (0, 1, 1, 1); 3×2pt (1, 1, 2, 2)) | 9,986 (7) | 63,918 (18) |
| `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000, at integration (0, 1, 1, 1) | 34.82 (4) | 125 (10) |
| Selected: `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and integration (6, 1, 1, 1); for 3×2pt also `lmax_nonlimber` at 800 with both early exits off | 0.035 (0) | 0.11 (0) |
| Reference: integration (7, 4, 4, 4), `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000; for 3×2pt also `lmax_nonlimber` 800 with both early exits off |  |  |
| Finer reference: integration (7, 8, 8, 8), the other settings of the reference | 1.1×10⁻⁴ (0) | 1.5×10⁻³ (0) |

### Cosmologies and nuisance parameters <a name="native_w0wa_points"></a>

The w0waCDM checks use the points of the w0wa examples, drawn inside
the exact priors of `mcmc/EXAMPLE_MCMC4.yaml` (the 3×2pt w0wa MCMC
example), with $`w_0`$ and $`w_a`$ varying with the point (Figure 10):

- **Focused points** of each probe, from that probe's w0wa Fisher
  matrix. Each Fisher matrix was computed with CAMB and HMCode2020
  at the ΛCDM fiducial
  $`(\Omega_m, 10^9A_s, w_0, w_a) = (0.3, 2.1, -1, 0)`$; its derivative
  steps passed the convergence check.
  Cosmic shear: [Fisher reference](../fisher_reference/mcmc_w0wa/shear/reference.json) ·
  [Coordinates](../fisher_reference/mcmc_w0wa/shear/focused_25_joint.txt).
  3×2pt: [Fisher reference](../fisher_reference/mcmc_w0wa/3x2pt/reference.json) ·
  [Coordinates](../fisher_reference/mcmc_w0wa/3x2pt/focused_25_joint.txt)
- **Broad points** of each probe, drawn from the prior.
  [Cosmic shear coordinates](../fisher_reference/mcmc_w0wa/shear/prior_25.txt) ·
  [3×2pt coordinates](../fisher_reference/mcmc_w0wa/3x2pt/prior_25.txt)

The native integration check in w0waCDM scores its candidates at the
broad points; the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy) uses
both sets.

<img src="figures/test_points_w0wa.png" width="900" alt="Roman real space: focused and broad test points of the w0waCDM checks over the w0wa Fisher regions, cosmic shear below and 3x2pt above the diagonal">

**Figure 10.** The focused and broad points of the
w0waCDM checks over the 68% and 95% regions of each probe's w0wa Fisher
forecast: cosmic shear in the lower triangle, 3×2pt in the upper
triangle. Shaded: what the prior excludes inside the axis ranges.
[Generator](plot_test_points.py)

### Finding the postprocessing CosmoLike settings in w0waCDM <a name="native_w0wa_scan"></a>

The scan walks the candidates of the shared section in its fixed order.
A candidate is eligible only when it is at least as strict, key by key,
as both the MCMC setting and the ΛCDM postprocessing setting of
Table 1.

**How to read Table 20.** Each row raises one family of settings, or
several together, and gives the largest broad-point Δχ² with the
number of points at or above 0.2. The selected row is the first
candidate of the scan order that is eligible and stays below
$`\Delta\chi^2 = 0.2`$ at every broad point. Eligible means at least as
strict, key by key, as both the MCMC setting and the ΛCDM
postprocessing setting of Table 1.

The integration-only row and the row that raises `accuracyboost`,
`internal_accuracyboost` and `lmax` alone show which settings carry the
broad tail; the records of Table 20 hold every candidate. The selected
row gives the CosmoLike post settings of Table 1. Table 1 takes its
CAMB settings from the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy).

### Running the native integration check in w0waCDM <a name="cosmolike_postprocessing_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the w0waCDM checks", part "Run the native integration
check in w0waCDM", with `COCOA_PROJECT=roman_real`. They write the
records of Table 20.

## Limited N-random-models check in w0waCDM <a name="lcdm_w0wa_accuracy"></a>

This check compares the MCMC prediction in w0waCDM with a reference
that raises several numerical settings simultaneously (Table 21),
`lmax_nonlimber` and the early exits included. Its ladder starts from
the ΛCDM numerical setting, the settings of the baseline copy of the
ΛCDM example with $`w_0`$ and $`w_a`$ free, and adds one family of
settings per candidate: non-Limber early exits off, a higher
`lmax_nonlimber`, the CAMB accuracy, and all settings raised.

The shared test units README of Cosmolike Core, section "The limited
N-random-models check in w0waCDM", explains the ladder. The check is
limited in two ways:

- it runs only on cosmic shear and 3×2pt with NLA;
- `nonlimber_accuracyboost` stays at its MCMC value, 1; the section
  [Radial grid density](#nonlimber_density) tests that grid alone in
  ΛCDM.

The records below give the distance of the candidate `high` from the
reference `finer` at the focused points, the convergence check of the
shared section.
[Shear high-vs-finer distances](w0wa_accuracy/shear/reference_stability.txt) ·
[3×2pt high-vs-finer distances](w0wa_accuracy/3x2pt/reference_stability.txt)

<!-- results: w0wa_scan_settings -->
**Table 21.** Settings of the w0wa scan: the ΛCDM numerical setting,
the candidates of the ladder in order, and the reference. Where `lmax` has
two values, the first is for cosmic shear and the second for 3×2pt.
The records name the columns `base`, `zero_early_exit`, `cap400`,
`camb2`, `high` and `finer`. Cosmic shear has no non-Limber terms: it
skips the two non-Limber candidates and the 3×2pt-only rows.

| Key | ΛCDM setting | Non-Limber early exits off | Non-Limber $`\ell_{\max}`$ | CAMB accuracy | All raised | Reference |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Integration** |  |  |  |  |  |  |
| `integration_accuracy` | 0 | 0 | 0 | 0 | 10 | 10 |
| `integration_accuracy_ss` | 1 | 1 | 1 | 1 | 1 | 2 |
| **CAMB, k range, `lmax` and boosts** |  |  |  |  |  |  |
| `accuracyboost` | 1 | 1 | 1 | 1 | 3 | 3 |
| `internal_accuracyboost` | 1 | 1 | 1 | 1 | 2 | 2 |
| `kmax_boltzmann` | 7.5 | 7.5 | 7.5 | 7.5 | 40 | 60 |
| `lmax` | 75000 / 100000 | 75000 / 100000 | 75000 / 100000 | 75000 / 100000 | 200000 | 200000 |
| CAMB `AccuracyBoost` | 1.05 | 1.05 | 1.05 | 2 | 2 | 3 |
| CAMB `k_per_logint` | 10 | 10 | 10 | 50 | 50 | 70 |
| CAMB `kmax` | 10 | 10 | 10 | 50 | 50 | 70 |
| **3×2pt only** |  |  |  |  |  |  |
| `integration_accuracy_gs` | 1 | 1 | 1 | 1 | 1 | 2 |
| `integration_accuracy_gg` | 1 | 1 | 1 | 1 | 1 | 2 |
| `lmax_nonlimber` | 225 | 225 | 400 | 400 | 400 | 400 |
| `nonlimber_tolerance_gg` | 0.001 | 0 | 0 | 0 | 0 | 0 |
| `nonlimber_tolerance_gs` | 0.0002 | 0 | 0 | 0 | 0 | 0 |

### Cosmologies and nuisance parameters <a name="lcdm_w0wa_points"></a>

The check uses the 25 focused and 25 broad points of the section
[Cosmologies and nuisance parameters](#native_w0wa_points) of the
native check in w0waCDM.

Figure 11 compares the focused points of the two models. The gray region
shows the visible part of the ranges $`-2<w_0\leq-0.01`$ and
$`-3\leq w_0+w_a<-0.4`$, and every point obeys $`0.2<\Omega_m<0.475`$.
The ΛCDM region is a point at $`(w_0,w_a)=(-1,0)`$ in the right panel.
[Plotted coordinates](figures/lcdm_w0wa_space_focused_points.npz)

![Roman real space ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

**Figure 11.** The 25 ΛCDM and 25 w0wa focused points over each model's
Fisher ellipses.

### Results <a name="lcdm_w0wa_results"></a>

Table 22 names the selected MCMC setting of each probe: the ΛCDM
numerical setting, or a stricter candidate that qualifies as an
affordable upgrade under the rule of the shared section. The records
give the cost and median of every candidate; the timings cover
CosmoLike and CAMB, not the whole Cobaya step.

<!-- results: w0wa_selected -->
**Table 22.** The selected w0wa settings at the 25 focused and 25 broad
points. The broad column gives the largest $`\Delta\chi^2`$ and, in
parentheses, the number of the 25 broad points at or above 0.2.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 8.4×10⁻³ | 9,731 (7) |
| 3×2pt | the ΛCDM numerical setting | 0.034 | 78,265 (17) |

The postprocessing candidate of each probe, chosen among the
candidates of Table 21 with the post rule of the shared section, is the
source of the CAMB keys and `kmax_boltzmann` of the postprocessing
setting in Table 1.

The score records below hold the broad distances of every candidate;
for 3×2pt, the squares of Figure 12 show them in parameter space, with
the planes of Figure 8 (the section [Results](#nmodels_results)).
[Shear scores](w0wa_accuracy/shear/results.json) ·
[Shear ΛCDM-setting broad scores](w0wa_accuracy/shear/base_broad_results.json) ·
[3×2pt scores](w0wa_accuracy/3x2pt/results.json) ·
[3×2pt ΛCDM-setting broad scores](w0wa_accuracy/3x2pt/base_broad_results.json)

Each ΛCDM-setting broad record states the numerical setting it scores.
When that setting differs from the current ΛCDM numerical setting, the
record has no score for the current setting: the scorer,
`score_w0wa_broad_baseline.py`, stops rather than compare a changed
model.

> [!WARNING]
> Figure 12 shows where the broad w0wa rows with the largest distances
> lie in the alignment parameters $`A_1^1`$ and $`A_1^2`$. If the data
> prefer such values, compare the broad column of Table 22 with the 0.2
> limit before trusting a chain at the MCMC settings: a finished chain
> there needs the postprocessing setting. The 3×2pt score record lists
> any broad row that even the postprocessing candidate leaves at or
> above 0.2.

![Roman real space ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

**Figure 12.** Distances of the ΛCDM and w0wa MCMC predictions from the
`finer` reference at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the postprocessing setting.

The planes and the $`\Delta\chi^2`$ color scale follow Figure 8 (the
section [Results](#nmodels_results)).

### Running the limited N-random-models check in w0waCDM <a name="lcdm_w0wa_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the w0waCDM checks", part "Run the limited
N-random-models check in w0waCDM", with `COCOA_PROJECT=roman_real`.
They draw Figures 11 and 12.

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions (Table 24). The comparison is advisory:
Table 24 gives the largest distance at the [focused points](#the_tests)
against the 0.2 limit, and the broad points are report-only.

The driver, [compare_emulator_camb.py](../compare_emulator_camb.py),
compares a pure EMUL2 prediction with a CAMB prediction at the broad
and focused points of each probe, with the same $`H_0`$, HMCode2020
prescription, mask and survey precision. The shared test units README
of Cosmolike Core, section "Testing a hybrid emulator", explains the
comparison.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

The shared test units README of Cosmolike Core, section "Testing a
hybrid emulator", gives the bounds that every comparison applies. The
two saved benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), also
include the EMUL2 support priors of Table 23, so the Fisher matrix, its
bounded samples, the contours and the focused points stay inside the
emulator range.

<!-- results: emul2_caps -->
**Table 23.** The EMUL2 support priors that the hybrid-emulator test
accepts in the `prior` block of a benchmark, and the bound each sets:
the joint baryon-density cap ($`h = H_0/100`$), then the one-parameter
caps, whose bounds the test adds to its box of allowed values. The test
refuses a prior of the same name with another expression.

| Prior | Bound |
| --- | --- |
| `emulator_omegabh2_cap` | $`\Omega_b h^2 < 0.035`$ |
| `emulator_ns_cap` | $`n_s \le 1.0625`$ |
| `emulator_w_cap` | $`w_0 \ge -1.35`$ |
| `emulator_w0pwa_cap` | $`w_0 + w_a \le -0.7`$ |

## Saved comparison figures <a name="emulator_figures"></a>

Both benchmarks use the MCMC settings of the examples (the section
[Summary of recommended settings](#recommended_settings)
and the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline)), with the
early-exit tolerances of the 3×2pt example. Every pair of predictions
at matched coordinates was finite and inside the support cuts. Each row
of Table 24 contains 25 draws: broad from the whole prior, focused from
the bounded Fisher sample near the fiducial. The scripts, figures and
run folders call this test E5.

<!-- results: emul2_distances -->
**Table 24.** Distance between the EMUL2 and CAMB predictions at the
same MCMC settings.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.28 | 1,773 | 10 | 17 |
| Shear, focused | 0.029 | 0.15 | 25 | 25 |
| 3×2pt, broad | 8.57 | 5,028 | 0 | 5 |
| 3×2pt, focused | 0.30 | 0.85 | 6 | 25 |

[Shear summary and distances](figures/e5_shear/summary.txt) ·
[3×2pt summary and distances](figures/e5_3x2pt/summary.txt) ·
[Shear focused summary](figures/e5_shear/local/summary.txt) ·
[3×2pt focused summary](figures/e5_3x2pt/local/summary.txt)

![Roman real-space cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Figure 13.** Distances between the EMUL2 and CAMB cosmic-shear
predictions at 25 broad and 25 focused points. The Fisher contours
marginalize the nuisance parameters.

![Roman real-space 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

**Figure 14.** Distances between the EMUL2 and CAMB full 3×2pt
predictions at 25 broad and 25 focused points. The Fisher contours
marginalize the nuisance parameters.

<!-- end hybrid-emulator figure -->

## Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The shared section "Testing a hybrid emulator" describes the saved
benchmarks, `benchmark.yaml` for [cosmic shear](../fisher_reference/)
and [full 3×2pt](../fisher_reference/3x2pt/), and the physics guard
that checks their CAMB blocks. The pytest version of the comparison
lives in `test_emul2.py`.

The [shear](../fisher_reference/calibration_provenance.json) and
[3×2pt](../fisher_reference/3x2pt/calibration_provenance.json) records
identify the source YAML by its checksum and check its effective prior
bounds against the installed benchmark.

The 3×2pt benchmark also varies all eight lens-bin biases. The [shear
record](../fisher_reference/joint_points.json) and [3×2pt
record](../fisher_reference/3x2pt/joint_points.json) identify where
each point came from.

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=roman_real`. The same section redraws a saved comparison
(Figures 13 and 14).

### Regenerating the saved Fisher calibration <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark: the point tables `prior_25_joint.txt` and
`focused_25_joint.txt` and the record `reference.json`, in a folder
below `chains/`. It leaves `tests/fisher_reference/` unchanged, and the
end-to-end run does not run it. The shared test units README of
Cosmolike Core, section "Running the hybrid-emulator comparison", part
"Regenerate a saved Fisher calibration", gives the commands, with
`COCOA_PROJECT=roman_real`.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number. A derivative
amplifies the numerical noise of the predictions it subtracts, so the
Fisher settings are selected separately from the MCMC settings. The
shared test units README of Cosmolike Core, section "Checking a Fisher
figure of merit", explains the FoM targets, the noise model, the
selection rule and why every derivative turns the non-Limber early
exits off.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 26. The ladder of Table 26
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 25 compares the bold row
with the examples.

<!-- results: fisher_controls -->
**Table 25.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts. The rows after the early-exit row list the settings that
every row of the FoM ladder (Table 26) keeps at the MCMC value. Mpc⁻¹:
the unit of a wavenumber.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` | 3×2pt 1; shear 4 | 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0, 0 | off (0, 0) |
| CosmoLike `lmax_nonlimber` | 225 | 225 |
| CosmoLike `integration_accuracy_ss` | 1 | 1 |
| CosmoLike `integration_accuracy_gs` | 1 | 1 |
| CosmoLike `integration_accuracy_gg` | 1 | 1 |
| CosmoLike `lmax` | 3×2pt 100000; shear 75000 | 3×2pt 100000; shear 75000 |
| CosmoLike `kmax_boltzmann` (Mpc⁻¹) | 7.5 | 7.5 |
| CAMB `kmax` (Mpc⁻¹) | 10 | 10 |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together and turns the
non-Limber early exits off for every derivative (Table 25; the section
[The non-Limber to Limber transition](#nonlimber_projection)). The
first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB with every early exit off, and every
row keeps the settings that Table 25 lists after the early-exit row.

Table 26 gives the largest wavenumber of the matter power of each row;
the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists the
CAMB settings of the baseline copies.
[FoM driver](../check_fom_convergence.py)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

<!-- results: fom_ladder -->
**Table 26.** The FoM ladder. The bold row is the Fisher setting, the
`# selected Fisher setting` line of each probe's record. The CAMB
column gives `AccuracyBoost` / `k_per_logint`. The matter-power column
gives the largest wavenumber of the matter power: the larger of
`accuracyboost` × `kmax_boltzmann` and the CAMB `kmax`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three targets.
[Cosmic shear record](../fisher_reference/forecast_shear/fisher/fom_accuracy.tsv) ·
[3×2pt record](../fisher_reference/forecast_3x2pt/fisher/fom_accuracy.tsv)

| CosmoLike `accuracyboost` | Integration level | CAMB | Matter power up to (Mpc⁻¹) | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | 10 | – | – |
| **2** | **1** | **2/50** | **15** | **0.015%** | **0.044%** |
| 3 | 2 | 3/75 | 22.5 | 0.015% | 7.7×10⁻³% |
| 4 | 3 | 4/100 | 30 | 2.9×10⁻³% | 4.2×10⁻⁴% |

Every refined row keeps the radial boost of the Fisher column of
Table 25 and recomputes only some derivative columns (the shared
section "Checking a Fisher figure of merit"). The records list the
columns each probe refines (`Measured`) and those it keeps from the
baseline (`Omitted`):
[cosmic shear](../fisher_reference/forecast_shear/fisher/refined_accuracy/selected_noise_definition.txt) ·
[3×2pt](../fisher_reference/forecast_3x2pt/fisher/refined_accuracy/selected_noise_definition.txt).
The shear check computes the shear-calibration columns analytically.

At the selected settings, a comparison evaluated the notebook and
likelihood predictions on the five-point stencils of the matter
density and of the source-bin-5 photo-z shift; the record below
gives the full-covariance distance between the centered prediction
changes of the two implementations. Both notebook wrappers restored
the MCMC level-0 predictions bit for bit.
[Forecast settings and per-target results](../fisher_reference/forecast_accuracy.json)

## Non-Limber early exits inside a derivative stencil <a name="fom_stencil"></a>

The non-Limber early exit (the section
[The non-Limber to Limber transition](#nonlimber_projection)) can move
by one block of multipoles between two nearby parameter values, and a
Fisher derivative then picks up a step that is not physics. The test
uses the [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml)
and evaluates a five-point stencil in $`w_0`$, $`w_a`$ and the linear
bias $`b_1^{(8)}`$ of the highest lens bin, `roman_B1_8` (the shared
section, "The stencil check"). The test passes when:

- the noise estimate, the covariance-weighted norm of the fourth
  difference divided by $`\sqrt{70}`$, stays below 0.0035 with both
  exits off;
- rank-five SVD stays within 10% of FKEM at the same
  $`\ell_{\max,\rm NL}`$.

<!-- results: stencil_exits -->
**Table 27.** Stencil check: fourth-difference norm divided by
$`\sqrt{70}`$, level 0, both exits off (bound 0.0035). $`\ell_{\max}`$ in
the rows is `lmax_nonlimber`; $`b_8`$ is the linear bias of lens bin 8
(`roman_B1_8`).
[Record](figures/nonlimber_stencil_level0.json)

| Engine, $`\ell_{\max}`$ | $`w_0`$ | $`w_a`$ | $`b_8`$ |
| --- | ---: | ---: | ---: |
| FKEM, 225 | 3.2×10⁻³ | 1.2×10⁻³ | 1.4×10⁻¹² |
| FKEM, 200 | 3.1×10⁻³ | 1.2×10⁻³ | 1.4×10⁻¹² |
| SVD rank 5, 200 | 3.1×10⁻³ | 1.2×10⁻³ | 1.4×10⁻¹² |
| FKEM, 150 | 3.1×10⁻³ | 1.2×10⁻³ | 1.4×10⁻¹² |
| SVD rank 5, 150 | 3.1×10⁻³ | 1.2×10⁻³ | 1.3×10⁻¹² |

The test also evaluates the $`w_0`$ statistic with the core default
tolerances (0.002 for clustering, 0.01 for lensing), where the
early-exit steps can enter the derivative, and the change of the
fiducial prediction from zero tolerances to those defaults (bound
$`\Delta\chi^2 = 0.1`$). It prints both; no record file keeps them.

## Running the FoM checks <a name="fom_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the FoM checks", with `COCOA_PROJECT=roman_real`. They
reproduce the records of Table 26 and run the stencil check of
Table 27.

# Frozen regression and likelihood checks <a name="frozen_regression"></a>

These checks catch unintended changes to the predictions. The frozen
regression tests evaluate the cosmic-shear, 2×2pt and 3×2pt
configurations at fixed parameters and compare each χ² with the value
stored in `tests/frozen/` (the section
[Regression against a frozen snapshot](#test_snapshots)). The
likelihood check computes the 3×2pt χ² again with NumPy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

In Roman real space, `test_notebook_interface.py` also evaluates the
frozen cosmic-shear point through the public notebook wrappers, the
route the notebooks use, and requires its χ² to stay within 0.2 of the
frozen Cobaya value.

## Halo-model checks <a name="halo_checks"></a>

These checks cover the CosmoLike halo model:

- the halo mass function and halo bias;
- the concentrations and NFW profiles;
- the HOD galaxy power, selected by the likelihood key `include_HOD_GX: 1`;
- the halo-model intrinsic alignment of Fortuna et al. (2021), selected
  by `include_halo_IA: 1`.

Both keys default to 0, so the frozen regression tests never run this
code. Every file of Table 28 except `test_halo.py` runs only with
`COCOA_HALO_SLOW=1`. The slow checks build several models and evaluate
the 3×2pt data vector dozens of times. In `test_halo.py`, the same
variable adds five slow checks:

- the variance integral $`\sigma^2(M)`$, against an independent NumPy
  integral;
- the two large-scale (two-halo) limits, of the galaxy–matter and of
  the galaxy–galaxy spectrum;
- the two frozen-reference checks of those spectra.

Pytest skips the frozen checks of `test_halo.py` when
`frozen/halo_reference.json` is missing.

The halo-model alignment checks run with Limber galaxy–galaxy lensing
and Limber cosmic shear (`adopt_limber_gs: 1` and
`adopt_limber_ss: 1`), because the FKEM calculation of both stops with
an error when `include_halo_IA` is 1.

**Table 28.** The halo-model test files.

| File | What it checks |
|---|---|
| `test_halo.py` | Frozen halo quantities (relative tolerance 10⁻¹²), published mass-function, bias and concentration fits, NFW normalization, two-halo limits and cache round trips |
| `test_halo_cache_consistency.py` | HOD parameter updates converge to the same vector in either order |
| `test_hod_cell.py` | Clustering and galaxy–shear magnification terms obey their quadratic and linear bias laws, the common pure-magnification limit, and the low-multipole linear-bias limit |
| `test_halo_ia_cache_consistency.py` | Halo-model alignment updates and restoration of the disabled model agree bit for bit |
| `test_halo_ia_race.py` | Rebuilding the halo-model alignment tables gives identical results across ten evaluations |
| `test_halo_ia_accuracy.py` | Table boosts 1-2 and integration levels 1-3 stay within Δχ² 0.02 of boost 3, level 3; disabling the halo-model alignment restores the original vector |

The repeatability checks of the halo model (`test_halo.py`) and of the
halo-model alignments (`test_halo_ia_race.py`) also compare a process
with one OpenMP thread and a process with the configured thread count.

## Running the frozen regression and likelihood checks <a name="frozen_regression_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen regression and likelihood checks", with
`COCOA_PROJECT=roman_real`. The steps below run the notebook-route
check and the halo-model checks of this project.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
repeatability checks need at least two threads.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Evaluate the frozen cosmic-shear point through the
notebook wrappers.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_notebook_interface.py
```

**Step :three:**: Run the checks of `test_halo.py` that need no
`COCOA_HALO_SLOW=1`.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_halo.py
```

**Step :four:**: (optional) Run every halo-model check, the slow ones
included.

```bash
COCOA_HALO_SLOW=1 python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_halo*.py \
  projects/roman_real/tests/data_vector/test_hod_cell.py
```

# The sector-ladder cache check <a name="cache_ladder"></a>

Between evaluations, CosmoLike reuses the internal tables whose input
parameters did not change, and a reuse bug returns a prediction that
belongs to an earlier parameter point. This check walks a ladder of
parameter changes, sector by sector, and requires every step to change
the prediction and the reversed ladder to reach the same final vector
bit for bit. The Cosmolike Core README explains the check in its
section "The sector-ladder cache check".

**Table 29.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

## Running the sector-ladder cache check <a name="cache_ladder_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The sector-ladder cache check", with `COCOA_PROJECT=roman_real`.

# The per-observable multiplier check <a name="native_multiplier_test"></a>

Each observable has its own multiplier, `integration_accuracy_ss`,
`integration_accuracy_gs` or `integration_accuracy_gg`, which scales
its number of integration nodes on top of the global level. This test
checks that each key reaches the integral of its own observable and no
other, at the frozen 3×2pt point, and that the code notices a change.

In Roman real space, galaxy–galaxy lensing and galaxy clustering use the
non-Limber FKEM method, so the test also checks that their multipliers
reach the Limber integrals FKEM uses as inputs. The shared test units
README of Cosmolike Core, section "The per-observable multiplier
check", lists every assertion.

## Running the per-observable multiplier check <a name="native_multiplier_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The per-observable multiplier check", with
`COCOA_PROJECT=roman_real`.

# Setting sequences <a name="setting_sequences"></a>

Interactive work, a notebook for example, changes settings on an
already initialized likelihood instead of restarting Python, and a
missed internal reset would then leave part of the prediction at the
old setting. This check requires bit-for-bit agreement with a clean
start for every supported change, and a clear refusal for every change
the loaded data layout cannot survive. The Cosmolike Core README
explains the shared mechanism in its section "Setting sequences".

The sequences start from the cosmic-shear example (eight source bins)
and the 3×2pt example (eight lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the 2×2pt model and check
that a second model in the same process starts from its own settings.
One sequence replaces the excluded lens–source pairs (`ggl_exclude`)
with the number of pairs fixed and checks the pair recount.

## Running the setting sequences <a name="setting_sequences_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Setting sequences", with `COCOA_PROJECT=roman_real`. For
example, the exclusion-swap sequence reports:

```text
    change 1: ggl_exclude {'pairs': [[0, 7], [1, 7]]}
    change 1: recount {}
    ...
    step 1: 960 entries, in-process == fresh
    PASS step 1: exact equality, no numerical tolerance
    step 2: 960 entries, in-process == fresh
    PASS step 2: exact equality, no numerical tolerance
```

# The photo-z convention checks <a name="photoz_conventions"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors. This check changes one reading convention of the
tabulated redshift distributions $`n(z)`$ at a time, at the frozen
cosmic-shear fiducial, and measures how much each alternative moves the
prediction; Table 30 lists the conventions. The shared test units
README of Cosmolike Core, section "The photo-z convention checks",
explains the conventions and the check.

**Table 30.** Redshift-distribution conventions: the default and the
tested alternatives.

| Setting | Roman real-space default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

Table 31 gives the distance of each alternative from the default.

<!-- results: photoz_conventions -->
**Table 31.** Fit χ² of the default convention and distance of each
alternative from it, at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | χ² = 3.1×10⁻³, the [frozen reference](../frozen/reference_chi2.json) |
| linear | Δχ² = 1.6×10⁻⁴ |
| Steffen | Δχ² = 1.2×10⁻⁶ |
| Z_MID | Δχ² = 0.87 |

[Saved measured values](figures/photoz_conventions_example1.json)

![The Z_LOW vs Z_MID reading of the n(z) z column](figures/photoz_zmid_dxi.png)

**Figure 15.** Change of the cosmic-shear prediction when the code
reads the z column of the n(z) files as sample points (`Z_MID`) instead
of left bin edges (`Z_LOW`).

![Linear and Steffen n(z) interpolation vs cubic spline](figures/photoz_interp_dxi.png)

**Figure 16.** Change of the cosmic-shear prediction with linear and
Steffen interpolation of n(z), against the cubic spline.

## Redshift-table state <a name="nz_cache_roundtrip"></a>

The round-trip check of the redshift tables runs on synthetic
histograms, without CAMB (the shared section "The photo-z convention
checks").

## Running the photo-z convention checks <a name="photoz_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with `COCOA_PROJECT=roman_real`.
Its Step :three: draws Figures 15 and 16.

# Baryonic feedback checks <a name="baryon_checks"></a>

Baryonic feedback is the change of the small-scale matter power by gas
processes in halos, which the likelihood represents with optional
feedback models. These checks measure the numerical error of the MCMC
settings with each feedback model turned on, and they confirm that each
feedback prediction still equals its frozen value. The Cosmolike Core
README explains the shared mechanism in its section "Baryonic feedback:
accuracy and drift".

## Running the baryonic feedback checks <a name="baryon_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Baryonic feedback checks", with `COCOA_PROJECT=roman_real`.

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value
in the [reference scores](../frozen/reference_chi2.json). The
repeatability checks evaluate the same point on its own and again after
nine other evaluations, and compare the two scores. The distance
between the EMUL2 and CAMB predictions belongs to the section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

## Running the frozen emulator checks <a name="advisory_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen emulator checks", with `COCOA_PROJECT=roman_real`. The
same section says how to read a frozen-score result and a
repeatability result. The check of the EMUL2 providers of the examples
runs in Step :two: of its section "Running the hybrid-emulator
comparison".

# Scale-cut diagnostics <a name="scale_cut_diagnostics"></a>

These diagnostics compute which wavenumbers of the matter power each
observable responds to, the information that choosing a scale cut
needs; they remove no survey bins. The shared test units README of
Cosmolike Core, section "Scale-cut diagnostics", defines the responses
and the clustering cut.

**Which matter-power scales contribute to shear?** Figure 17 shows the
response of the shear spectra $`C_\ell`$ and correlation functions
$`\xi_\pm(\theta)`$ to the matter power at each wavenumber, at the
frozen TATT cosmic-shear fiducial.

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 17.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses, each divided by its largest absolute
value over the plotted range; bottom: cumulative fraction of the
absolute response, from low to high wavenumber.

For source bins 1 and 2 at 161 arcmin, the lower panels give the share
of the absolute $`\xi_+`$ and $`\xi_-`$ responses that modes up to
$`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ carry.
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The shared section "Scale-cut diagnostics" defines the UV-fraction cut
of clustering, which the test runs with Limber, FKEM and low-rank SVD
(the section [The non-Limber checks in ΛCDM](#nonlimber_checks)
defines them).

**Which modes contribute to clustering at a nonzero quadratic bias?**
Figure 18 shows the UV fraction of FKEM and rank-16 SVD at the fiducial
of the section [The quadratic-bias study](#nonlimber_bias_study), with
`lmax_nonlimber` and `nonlimber_lowrank_lmax` both at the study cap of
Table 4 and both early exits off (the section
[The non-Limber to Limber transition](#nonlimber_projection)).

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber caps](figures/nonlimber_bias225/clustering_windows.png)

**Figure 18.** High-wavenumber (UV) fraction of the clustering power and
of the angular correlation in the fifth lens bin, for FKEM and rank-16
SVD with `lmax_nonlimber` and `nonlimber_lowrank_lmax` both at the
study cap.

The angular fraction can cross 5% several times, because the projected
UV term changes sign; one crossing therefore does not define a global
cutoff.
[Arrays for all eight lens bins](figures/nonlimber_bias225/clustering_windows.npz)

## Running the scale-cut diagnostics <a name="scale_cut_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", with `COCOA_PROJECT=roman_real`. Its
Steps :three: and :four: draw Figure 17, and its Steps :six: and
:seven: recompute and redraw Figure 18.

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. The shared test
units README of Cosmolike Core, section "HMCode2020 and
EuclidEmulator2", describes tests NL1 (cosmic shear) and NL2 (3×2pt)
and the three predictions they compare; Table 32 gives the Roman
real-space distances.

<!-- results: hmcode2020_vs_ee2 -->
**Table 32.** Distance of each HMCode2020 prediction from EE2: median
and range over the ten cosmologies, with the frozen survey mask.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 65.36 (1.45–108) | 348 (72.76–456) |
| 3×2pt | 267 (14.07–858) | 766 (192–1,466) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 19.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at ten cosmologies.
[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

## Running the HMCode2020 and EuclidEmulator2 comparison <a name="halofit_ee2_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "HMCode2020 and EuclidEmulator2", with `COCOA_PROJECT=roman_real`.
Its Step :three: redraws Figure 19.

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT, the code that computes the
one-loop perturbation-theory tables of TATT and of nonlinear galaxy
bias; FASTPT is the Python implementation. The shared test units README
of Cosmolike Core, section "The CFASTPT vs FASTPT comparison",
describes the sweep on cosmic shear, 3×2pt and 2×2pt and the saved
comparison of the FAST-PT grids. In Roman real space, the 3×2pt sweep
fixes the one-loop bias amplitudes `roman_B2_*` at zero. The notebook
[COMPARE_CFASTPT_FASTPT.ipynb](../COMPARE_CFASTPT_FASTPT.ipynb) plots the
unprojected spectra of both codes from the same linear power.

`--mask` accepts these Roman real-space scale-cut masks:

- `frozen` (default): the `example1.mask` scale cuts of the frozen
  snapshot, which keep 1,950 of the 2,115 data points;
- `ones`: keeps every point.

The 3×2pt covariance without a mask is not positive definite, so
`ones` cannot give a $`\Delta\chi^2`$ there. Cosmic shear
keeps all 1,080 entries under the supplied mask.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

Each entry of Table 33 is the largest prediction distance from CFASTPT
over the 30 TATT points of the saved comparison (the shared section
"The CFASTPT vs FASTPT comparison"), with the default and the refined
FAST-PT grids.

<!-- results: fastpt_grid_accuracy -->
**Table 33.** Largest distance from CFASTPT over 30 TATT points, at the
MCMC CAMB and CosmoLike settings, with the default and the refined
FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.020 | 0.017 |
| 3×2pt | 0.029 | 0.026 |
| 2×2pt | 3.2×10⁻⁴ | 2.4×10⁻⁴ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

**Figure 20.** CFASTPT against the default and the refined FAST-PT grids
at 30 TATT points, at the MCMC and at the raised numerical settings.
Values recorded as zero are drawn at $`5\times10^{-7}`$.

Table 33 lists the largest distance at the MCMC settings; Figure 20
shows both the MCMC and the raised numerical settings.

## Running the CFASTPT vs FASTPT comparison <a name="cfastpt_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The CFASTPT vs FASTPT comparison", with
`COCOA_PROJECT=roman_real`. Its Step :four: redraws Figure 20.

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The shared test units
README of Cosmolike Core, section "The EE2 modification tests", says
what the build changes and when the tests pass; Figure 21 shows the
shear prediction distance at every cosmology.

Cocoa returned identical boost arrays at 1, 4 and 5 OpenMP threads. On
the record's grid of 111 redshifts by 1,500 wavenumbers, the boost
differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference. The likelihood's grid has 179 redshifts below z = 10.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 21.** Ten shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.
Color: the shear prediction distance Δχ², computed after the projection
with the survey covariance.

## Running the EE2 modification tests <a name="ee2_tests_running"></a>

The EE2 class of this project, `TestEE2Race`, holds only the
repeated-evaluation check; the comparison with the unmodified EE2 code
runs as a script. The steps below run both, as in the shared test units
README of Cosmolike Core, section "The EE2 modification tests".

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
matched comparison of Step :three: times EE2 at its own thread counts.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the repeated-evaluation check.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py::TestEE2Race::test_x19_ee2_race_ten_in_a_row
```

The check evaluates the fiducial on its own and again after nine other
evaluations. The two fit χ² values must agree within $`10^{-4}`$.

**Step :three:**: Compute the ten shear prediction distances to the
unmodified EE2 code in a new folder.

```bash
python projects/roman_real/tests/data_vector/test_matter_power.py \
  --ee2-benchmark projects/roman_real/chains/ee2_benchmark
```

**Step :four:**: Redraw Figure 21 without evaluating cosmologies, from
the saved vectors and record of Step :three:.

```bash
python projects/roman_real/tests/data_vector/test_matter_power.py --redraw-ee2 projects/roman_real/chains/ee2_benchmark
```

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

## :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins, eight
  source bins (whose shapes are measured) and eight lens bins (whose
  positions are counted).
- **Probes**: the two-point correlation functions of the data vector.
  $`\xi_\pm(\theta)`$ (cosmic shear) correlate the shapes of source
  galaxies in two source bins; $`\gamma_t(\theta)`$ (galaxy–galaxy
  lensing) is the tangential shear of source galaxies around lens
  galaxies; $`w(\theta)`$ (galaxy clustering) correlates the positions of
  lens galaxies.
- **Cosmic shear, 2×2pt, 3×2pt**: the likelihoods. Cosmic shear uses
  $`\xi_\pm`$; 2×2pt uses $`\gamma_t`$ and $`w(\theta)`$; 3×2pt uses all three.

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2 and EMUL2; $`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
w0waCDM and CPL; and the FoM.

## :interrobang: FAQ: What does each file do? <a name="test_files"></a>

The shared test units README of Cosmolike Core, FAQ "What does each
file of a data-vector folder do?", lists the files that every project
keeps in `tests/data_vector/`. Table 34 lists the files this folder
adds, except the halo-model test files of Table 28.

**Table 34.** The files of `tests/data_vector/` that the shared list
does not hold.

| File | What it does |
| --- | --- |
| [test_notebook_interface.py](test_notebook_interface.py) | Evaluate the frozen cosmic-shear point through the public notebook wrappers and compare its $`\chi^2`$ with the frozen Cobaya reference. |
| [test_stage2_selected_controls.py](test_stage2_selected_controls.py) | Check that selected non-Limber and grid settings in the yaml copies reach the focused and broad point sets and the 2×2pt likelihood, each read in a fresh worker process. |
| [plot_test_points.py](plot_test_points.py) | Draw Figures 1 and 10 from the saved point tables. |
| [plot_nmodels_points.py](plot_nmodels_points.py) | Draw Figure 7 from the saved N-random-models point tables. |
| [generate_native_integration_figure.py](generate_native_integration_figure.py) | Redraw Figure 2 from the saved native-integration selection table. |
| [test_fastpt.py](test_fastpt.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [nonlimber_reference_convergence.py](nonlimber_reference_convergence.py) | Check the convergence of the non-Limber reference in the cap and the radial grid. |
| [plot_nonlimber_points.py](plot_nonlimber_points.py) | Draw Figures 3 and 4 from the saved point tables. |
| [test_logp_buffers.py](test_logp_buffers.py) | Check that strided and read-only input arrays give the same masked likelihood, on a small synthetic measurement. |
| [print_fastpt_kernels.py](print_fastpt_kernels.py) | Print matched C and Python FAST-PT spectra at this survey's fiducial point. |
| [apply_selected_settings.py](apply_selected_settings.py) | Write the settings in which a run's working yamls differ from `tests/baseline_yamls/` into a report, or write a reviewed report into the project's yamls. |
| [publish_run.sh](publish_run.sh) | Copy the records, figures and working yamls of a finished end-to-end run into `tests/`; source it by hand after the run. It refuses a run that stopped early, and a run with a failed step unless `--accept-failed STEP` names that step. |

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is this project's Slurm example for
one node of the University of Arizona (UofA) cluster: 18 MPI ranks × 5
OpenMP threads, nine ranks per socket. It pins the example UofA
partition, QoS and account. Follow the shared test units README of
Cosmolike Core, FAQ "How do I run the data-vector tests on a cluster?",
with `COCOA_PROJECT=roman_real`: it checks the memory first and
overrides those three settings for another site.

On a laptop, even one rank may not fit the finest settings of the
tests: run those steps on a cluster. The shared FAQs "How do I move a
run to a laptop?" and "How do I resume a run or repeat a step?" cover
the rest of a cluster run. The run
changes no yaml: its `recommended_settings.tsv` lists the settings the
run selected, and users copy them into their own yamls, or ask an AI
assistant to do the transfer.

On a resume, the run of this project repeats two kinds of work by itself:

- **A Fisher summary that did not finish.** `fisher_region.py` refuses
  an existing output folder. Stage 1 therefore moves the folder that the
  unfinished step left, for example `fisher_nmodels/`, to
  `incomplete/fisher_summary_nmodels_YYYYMMDDTHHMMSS/` of the run
  folder, then computes the summary again. The moved folder stays for
  inspection; users do not need to delete it.
- **A finished step whose input did not finish.** The input runs again
  and writes new records, so the step that reads them runs again too. In
  Stage 2 these are the steps that copy the records of the native
  integration, non-Limber, Limber, bias and grid scans into the run's
  copy of `tests/`, and the grid figure; in Stage 3, the HMCode2020
  against EE2 figure after the pytest step.

A resume does not repeat a Fisher summary that wrote every file but
failed its FoM verdict (part "Failures in Stages 1 and 4" of the section
[Running the tests](#run_tests)):

- Every file means `fisher/fisher.npz`, `fisher/fom_accuracy.tsv` and
  `wall_time.txt`, none of them empty, and for a hybrid-emulator (E5)
  summary also the three files of `reference/`. `fom_accuracy.tsv`
  marks the failed target.
- The folder stays where it is. The resume does not move it to
  `incomplete/` and does not compute it again.
- `summary.txt` lists the step as failed, so the run still ends with
  status 1.

A Fisher summary computed by hand, outside a run, installs nothing when
its FoM verdict fails. `fisher_region.py compute` then exits with a
nonzero status before it writes into `tests/fisher_reference/`, so it
cannot replace the committed E5 or N-models summaries.

# Appendices about the stored inputs <a name="appendix_inputs"></a>

The shared test units README of Cosmolike Core, FAQ "What are the
stored references and receipts?", explains the reference store
`tests/data_vector/references/`, when a stored reference is reused and
how to force a recompute.

## :interrobang: FAQ: Which CAMB settings do the checks use? <a name="camb_baseline"></a>

The MCMC settings are the CAMB settings of the baseline copies of the
examples (`tests/baseline_yamls/EXAMPLE_EVALUATE1.yaml` for cosmic
shear, `tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml` for 3×2pt, both ΛCDM),
equal to the examples' pinned set and listed in Table 35.

The refined side of the accuracy and N-random-models checks raises
them to the CAMB values of Table 17 (the section
[Limited N-random-models check in ΛCDM](#nmodels_check)).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 35.** CAMB settings of the baseline copies of the examples (the MCMC settings).

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

The covariance forecast has its own numerical controls.

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a><a name="refreeze"></a>

The shared test units README of Cosmolike Core, FAQ "What does a
frozen reference contain?", lists the files of a snapshot. The Roman
real-space snapshot holds those files and `halo_reference.json`, the
frozen halo-model quantities of `test_halo.py`; its TATT variants
evaluate against `frozen/data/tatt_roman_real.dataset`. It also holds the
records of the two additional 3×2pt points, `strong_tatt_example2.json`
and `higher_order_example2.json`, with their saved vectors
`data/strong_tatt_example2.modelvector` and
`data/higher_order_example2.modelvector`. The Cosmolike
Core README, section "Frozen references and the race check", describes
how the snapshot is protected.

## :interrobang: FAQ: Where does the N-random-models check read its settings? <a name="nmodels_settings"></a>

The check compares two predictions at each of its 75 points, and each
reads its settings from a different place.

- **The MCMC prediction** reads the baseline copy of the Evaluate YAML,
  [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml).
  In a run of `run_end_to_end.sh`, it reads the run's working copy
  instead.
- **The refined prediction** uses the raised settings of Table 17. The
  CosmoLike values are set in
  [the project test settings](../cocoa_test_utils.py); the CAMB values
  by the shared high-accuracy CAMB settings. Keep both equal to Table 17,
  which quotes them.

Only a reviewed developer commit changes the baseline copy; the section
[Summary of recommended settings](#recommended_settings) lists its
settings.

What to check in the output:

- The run prints the settings each prediction resolved. The CAMB
  transfer limits are a quick check: the effective limit is the larger
  of `accuracyboost` × `kmax_boltzmann` and the CAMB `kmax`, with the
  MCMC or the refined values of Table 17.
- The test checks the resolved MCMC and refined configurations, the
  input coordinates, the recorded checksums of the saved files and the
  masked precision. If one of them does not match, the test stops:
  inspect the changed input.
