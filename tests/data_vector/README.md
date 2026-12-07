# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests compare against a saved snapshot of the project, the folder
`frozen/`. In this guide, "frozen" means "stored in that snapshot". The
snapshot and its checksum list `manifest_sha256.json` are in the parent
`tests/` directory. "Native" means the CosmoLike C library, as opposed
to CAMB and the Python wrappers.

The tests check three things:

- the Roman real-space likelihood (cosmic shear, galaxy–galaxy lensing
  and galaxy clustering as angular correlation functions) reads its
  inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the data vector.

In this guide, "joint 3×2pt" combines cosmic shear, galaxy–galaxy
lensing and galaxy clustering in one data vector. Joint draws vary the
sampled cosmology and nuisance parameters together and keep their
correlations.

Separate comparisons test the hybrid emulator pipeline against CAMB.
In this pipeline, called EMUL2, neural-network emulators replace CAMB
and CosmoLike still computes the projections.

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

The frozen-reference checks also catch race conditions. A race
condition is a bug in which several evaluations in a row corrupt a
later result. The cause is leftover internal state or OpenMP threads
that write to the same memory. The halo-model repeatability checks also
compare new processes with one, four and eight OpenMP threads.

Some checks are advisory: they report their distances and have no pass
limit. The advisory checks are the accuracy checks of
`test_accuracy.py` and the E5 hybrid-emulator comparison. Every other
check asserts its stated condition.

The CosmoLike core describes how each shared check works, in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks).
This guide records what Roman real space runs and what it measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [Running the tests on a cluster](#hpc_mpi_accuracy)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Emulator provider checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [Complete-model cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    12. [The non-Limber checks](#nonlimber_checks)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step 1:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

The standard checks use four threads. Some repeatability checks start
separate workers with one, four and eight threads, so allocate eight
cores to run all the tests.

**Step 3:** Run the data-vector tests.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector
```

The standalone commands below use the same setup. The pytest options
do the following:

- `-s`: show the diagnostics that a check prints;
- `-v`: print the name and status of each test.

Some checks run in a child process. The parent test checks the exit
status and the assertions. An error message from the C library alone
proves nothing.

The command below runs only the unittest classes. The pytest command
above also runs the standalone and parameterized tests.

```bash
python -m unittest discover -s projects/roman_real/tests/data_vector -v
```


### Running the tests on a cluster <a name="hpc_mpi_accuracy"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Submit one job:

```bash
sbatch projects/roman_real/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example for the UofA cluster.
It requests one exclusive 96-core node and runs these stages:

- the ordinary data-vector tests with four OpenMP threads, without the
  duplicate native integration class;
- the native integration scan with 12 MPI ranks × 8 threads;
- the timed cost grid with 12 ranks × 4 threads;
- the refinement with 2 ranks × 4 threads.

Every rank uses one BLAS thread. The 12-rank cost grid uses 48 of the
allocated cores. This placement is conservative until the core binding
on UofA is checked. The refinement uses the native selection saved by
the same job.

Results go to new folders under
`projects/roman_real/chains/mpi_accuracy/$SLURM_JOB_ID/`. The files
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
mark completed stages. The SLURM log name contains the job ID.

> [!NOTE]
> A project lock file (an advisory lock) stops a second submission of
> this script while one runs. Ordinary pytest can write to the default
> project files, so do not run pytest by hand while this job runs.

The script redraws the native integration figure from
`$run_dir/native` and passes
`$run_dir/native/native_integration_selection.txt` to the refinement
stage. To redraw the figures after the job, replace `JOB_ID` in the
commands below with the ID that `sbatch` prints.

**Step 1:** Redraw the native integration figure.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py --redraw-native projects/roman_real/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_real/chains/mpi_accuracy/JOB_ID/cost_refined
```

The script names no account or partition. If your cluster requires
them, pass them as `sbatch` options. The job requests four hours of
scheduler time. The goal is under one hour on a 96-core node. No run
has measured this runtime.

The job also runs the standard FoM screens and the bounded Fisher
contour calibrations for cosmic shear and 3×2pt. The FoM (figure of
merit) measures how tightly a forecast constrains a pair of parameters.
A bounded Fisher sample is a set of Gaussian draws from the Fisher
forecast, kept inside the prior bounds.

The FoM screens and the contour calibrations write to separate new
folders, because the standard FoM and the contour benchmark can use
different fiducials. Cosmic shear uses seven MPI ranks and 3×2pt uses
five, with four OpenMP threads per rank. These placements are examples
for UofA, not measured scaling results. At the end, the job redraws the
refined cost figure from its saved record.

> [!NOTE]
> The script does not run every standalone diagnostic in this guide.
> Run the E5 emulator comparison and the N-random-models regeneration
> separately, with the commands under [E5](#emulator_running) and
> [N-random-models plots](#nmodels_figure).

## The tests <a name="the_tests"></a>

Each standard configuration has four tests: the frozen-reference drift
check and the race check, each with NLA and with TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
NLA (nonlinear alignment) and TATT (tidal alignment and tidal torquing)
are the two intrinsic-alignment models. The TATT variants set these
parameters:

    IA_model: 1
    roman_A2_1: 0.05
    roman_BTA_1: 0.05
    roman_A2_2: -1.51541

The frozen data and reference values are the inputs of the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

Each test file groups related calculations. The configurations and test numbers are:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman real | cosmic shear | 1-4 |
| `test_examples.py` | Roman real | 3×2pt | 5-8 |
| `test_examples.py` | Roman real | 2×2pt (`roman_real.combo_2x2pt`) | 11-14 |
| `test_notebook_interface.py` | Roman real | direct cosmic-shear notebook interface | 15 |
| `test_matter_power.py` | Roman real | CFASTPT and FASTPT for shear, 3×2pt and 2×2pt | 16–18 |
| `test_matter_power.py` | Roman real | nonlinear-power repeatability | 19 |
| `test_halo_ia_race.py` | Roman real | 3×2pt with halo-model intrinsic alignment and Limber galaxy–galaxy lensing | 20–21 |

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
| [test_notebook_interface.py](test_notebook_interface.py) | Run CAMB and the native interface directly at the frozen cosmic-shear point, as the notebook does. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings and score each difference with $`\Delta\chi^2`$; check the accepted range of `integration_accuracy`. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and repeat the EE2 fiducial after other points (race check). |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_scale_cut_diagnostics.py](test_scale_cut_diagnostics.py) | Compute the response of the shear spectra to each matter-power scale and check its cumulative fraction. |
| [test_nonlimber.py](test_nonlimber.py) | Split each clustering spectrum at a wavenumber cut and check the retained angular bins. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E5 emulator comparison. |

The checks fall into three groups:

- input and state-update checks catch implementation errors;
- numerical convergence checks test whether a calculation meets the
  $`\Delta\chi^2 < 0.2`$ target;
- comparisons between different physical models, such as HMCode2020
  against EuclidEmulator2, report the differences and do not require
  agreement within the numerical tolerance.

The halo-model files are listed in [their own table](#halo_checks).

Test 15 calls CAMB and the native interface directly at the frozen
cosmic-shear point, as the notebook does. Tests 20–21 turn on the
halo-model intrinsic alignments (`COCOA_HALO_SLOW=1`). They check ten
evaluations in one process and compare new processes with one, four and
eight threads.

Run the twelve frozen regression tests for cosmic shear, 2×2pt and 3×2pt:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit χ² and the fit χ² of this run at the same parameters,
  with an allowed drift $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit χ² of the fiducial evaluated on its own and after nine other
  points, with an allowed drift $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations. To evaluate the point through CAMB and the
notebook interface instead, run:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_notebook_interface.py
```

<a name="halo_checks"></a>

<details><summary>Roman halo-model, galaxy-occupation and intrinsic-alignment checks</summary>

These checks cover the CosmoLike halo model:

- the halo mass function and halo bias;
- the concentrations and NFW profiles;
- the HOD galaxy power, selected by the likelihood key `include_HOD_GX: 1`;
- the halo-model intrinsic alignment of Fortuna et al. (2021), selected
  by `include_halo_IA: 1`.

Both keys default to 0, so the reference tests above never run this
code.

| file | what it checks |
|---|---|
| `test_halo.py` | Frozen halo quantities (relative tolerance 10⁻¹²), published mass-function, bias and concentration fits, NFW normalization, two-halo limits and cache round trips |
| `test_halo_cache_consistency.py` | HOD parameter updates converge to the same vector in either order |
| `test_hod_cell.py` | Clustering and galaxy–shear magnification terms obey their quadratic and linear bias laws, the common pure-magnification limit, and the low-multipole linear-bias limit |
| `test_halo_ia_cache_consistency.py` | Halo-model alignment updates and restoration of the disabled model agree bit for bit |
| `test_halo_ia_race.py` | Rebuilding the halo-model alignment tables gives identical results across ten evaluations |
| `test_halo_ia_accuracy.py` | Table boosts 1–2 and integration levels 1–3 stay within Δχ² 0.02 of boost 3, level 3; disabling the halo-model alignment restores the original vector |

The repeatability cases of the halo model and of the halo-model
alignments also compare separate processes with one, four and eight
OpenMP threads.

Every file except `test_halo.py` runs only with `COCOA_HALO_SLOW=1`.
In `test_halo.py`, that variable adds the slow checks of the spectrum
tables. The slow checks build several models and evaluate the 3×2pt
data vector dozens of times. Pytest skips the frozen checks of
`test_halo.py` when `frozen/halo_reference.json` is missing.

**Step 1:** Choose a halo-model check from the activated Cocoa directory.

**Fast checks**

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_halo.py
```

**Include slow checks**

```bash
COCOA_HALO_SLOW=1 python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_halo*.py \
  projects/roman_real/tests/data_vector/test_hod_cell.py
```

</details>

### CAMB settings of the checks <a name="camb_baseline"></a>

These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3×2pt), listed in the table as the MCMC settings:

- the frozen configurations;
- the fiducial accuracy checks;
- the N-random-models check, which repeats the accuracy comparison at
  many saved random points of cosmology and nuisance parameters;
- the hybrid-emulator benchmark;
- the default row of the FoM convergence check.

The refined side of the accuracy and N-random-models checks raises
them to `AccuracyBoost: 2`, `k_per_logint: 50` and `kmax: 50` (Mpc⁻¹).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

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

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt)
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

Test 16 runs the sweep on cosmic shear, test 17 on the 3×2pt likelihood
and test 18 on the 2×2pt likelihood. In test 17, the frozen
configuration fixes the one-loop bias amplitudes (`roman_B2_*`) at zero.
The sweep therefore scores only the intrinsic-alignment tables, on the larger
data vector. In test 18, the sweep scores the TATT tables through
galaxy–galaxy lensing alone.

`--mask` accepts these roman_real scale-cut masks:

- `frozen` (default): the `example1.mask` scale cuts of the frozen
  snapshot, which keep 1,950 of the 2,115 data points;
- `ones`: keeps every point.

CFASTPT is the reference calculation. The comparison projects both
implementations through the same likelihood and varies the
intrinsic-alignment parameters at fixed cosmologies. Read the distances
of each mask and configuration separately. The 3×2pt covariance without
a mask has a negative eigenvalue, so `ones` cannot give a
covariance-weighted distance there. Cosmic shear keeps all 1080
entries under the supplied mask.
[Probe choices and comparison selectors](test_matter_power.py)

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
table entry is the largest prediction distance from CFASTPT over those
points, with the frozen mask. The refined calculation doubles both
FAST-PT grid boosts (the factors that multiply the sizes of the FAST-PT
FFT grids), from 1 to 2.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.019 | 0.017 |
| 3×2pt | 0.028 | 0.026 |
| 2×2pt | 3.2×10⁻⁴ | 2.3×10⁻⁴ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

Every recorded distance is below the 0.2 accuracy threshold. Raising
the CAMB and CosmoLike settings and refining the FAST-PT grid both
reduce the largest cosmic-shear and 3×2pt distances. Values printed
as zero are shown at $`5\times10^{-7}`$ in the figure.

**Step 1:** Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep"
```

**Step 2:** Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep" --high=1
```

**Step 3:** Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/roman_real/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/roman_real/tests/data_vector/figures/fastpt_grid_comparison.png
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** Test NL1 predicts cosmic shear and test NL2 predicts the
full 3×2pt data vector, at the same ten cosmologies. At each point,
three calculations of the nonlinear matter power use the same linear
CAMB power, intrinsic alignments, redshift distributions and scale
cuts.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the survey
precision (the inverse covariance) for the selected mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

These are differences between physical models. The checks require
finite, nonnegative distances. They also check that turning feedback on
changes the predicted data vector. The median and range in the table
run over the ten cosmologies, with the frozen survey mask.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 65 (1.4–110) | 3.5×10² (73–460) |
| 3×2pt | 2.7×10² (14–860) | 7.7×10² (1.9×10²–1.5×10³) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

**Step 1:** From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `projects/roman_real/chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/roman_real/tests/data_vector/test_matter_power.py \
  --redraw projects/roman_real/tests/data_vector/figures
```

### The EE2 modification tests <a name="ee2_tests"></a>

<a name="ee2_race"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa
loads the emulator and its trained coefficients once and reuses them
for every cosmology. The Cocoa C++ implementation interpolates the
redshift, wavenumber and principal-component entries in parallel, and
the threads share no interpolation state that they modify. Cocoa uses
bilinear interpolation where the original code uses bicubic
interpolation, so the test measures the agreement in the final shear
prediction.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py::TestEE2Race::test_x19_ee2_race_ten_in_a_row
```

The check evaluates the fiducial on its own and again after nine other
evaluations. The two fit χ² values must agree to eight decimal places.
The matched comparison below computes the ten shear prediction distances
to the original EE2 build (maximum $`\Delta\chi^2 = 7.2\times10^{-5}`$,
target 0.2).

The timing covers only the boost that the likelihood receives, on the
same grid of 111 redshifts by 1,500 wavenumbers. CAMB and the survey
projection are outside the timer. Each implementation runs one warm-up
evaluation and then ten different cosmologies, with one BLAS thread.
The table gives the change in mean boost time relative to the original
serial implementation; negative values mean faster execution.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −85% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays at all these thread counts. On
this grid, the largest difference from the original boost was 0.64%. In
the figure, the color gives the shear prediction distance Δχ², computed
after the projection with the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Repeat the matched comparison and timing** in a new directory:

```bash
python projects/roman_real/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/roman_real_ee2
```

**Redraw without evaluating cosmologies** from that run's saved vectors
and timing record:

```bash
python projects/roman_real/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/roman_real_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Emulator provider checks (`test_emul2.py`) <a name="advisory_checks"></a>

The test checks the EMUL2 providers (the Cobaya theory blocks that
supply each quantity) of the two Evaluate and two MCMC examples. Each
model must give finite predictions, get every quantity it needs from the
intended emulator, and keep the requested number of OpenMP threads.
This project has no E1–E4 frozen emulator-score tests. E5 measures the
full EMUL2–CAMB prediction distance on the two
[joint point samples](#emulator_benchmarks).

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_emul2.py -k test_emul2_runtime_providers
```

For example, the 3×2pt Evaluate run with two threads printed:

```text
sigma8_z(0)=0.8283, native OpenMP after build and both evaluations=[2, 2, 2]
```

The lines before these list the providers: `emulmps` (matter power),
`emulbaosn` (distances) and `emulrdrag` (sound horizon). The last two
thread counts must equal the configured count. A missing provider, a
nonfinite prediction or a wrong thread count fails the check.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, a notebook can compute the response of a shear
spectrum $`C_\ell`$ or correlation function $`\xi_\pm(\theta)`$ to the
matter power at each wavenumber. The response is per logarithmic
wavenumber and normalized. The cumulative response is the fraction of
the *absolute* response below a chosen wavenumber. These diagnostics
describe the sensitivity of a measurement. Running them removes no
survey bins.

**Run the four shear checks.**

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_scale_cut_diagnostics.py
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space, and compare single calculations with the
  matching entries of a batch calculation.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

The EE and $`\xi_+`$ arrays must stay between $`-10^{-6}`$ and 1.01.
The margins allow for integration error near the endpoints. For the
nonempty EE entries, the result at the largest cutoff must be at least
the result at the smallest cutoff, within $`10^{-6}`$. The Fourier grid
includes $`\ell=3`$ and 10 to test the integration branch at low
multipoles.

**Plot the shear responses.** Evaluate the frozen shear model and save
the PNG, with an array file next to it:

```bash
python projects/roman_real/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/roman_shear_responses.png
```

To redraw from those arrays without evaluating a model:

```bash
python projects/roman_real/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/roman_shear_responses.png
```

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

The default grid has 497 logarithmically spaced wavenumbers plus the
three test nodes.

The top panels show where each signed response peaks. Each curve is
divided by its largest absolute value over the plotted range. The lower
panels show the cumulative fraction of the absolute response, from low
to high wavenumber. For source bins 1 and 2 at 161 arcmin, modes up to
$`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give 95% of the absolute $`\xi_+`$
response and 35% of the $`\xi_-`$ response.
[Saved curves](figures/scale_cut_responses.npz)

**Clustering scale cuts.** The UV-fraction cut splits the power
spectrum of each lens bin at $`k_{\rm max}/D(z)`$ into a low-wavenumber
part (IR) and a high-wavenumber part (UV). Here $`D(z)`$ is the linear
growth factor normalized at zero redshift. The cut projects both parts
into angular bins and keeps angular bins, from large angles down, until
the UV fraction reaches 5%.

The test runs the cut with three projection methods:

- Limber: the Limber approximation, which uses the power at a single
  wavenumber for each multipole and distance;
- FKEM: an exact (non-Limber) projection of the linear power below a
  multipole cap, with the nonlinear correction added in Limber;
- low-rank SVD: an approximate non-Limber projection for clustering,
  built from a singular-value decomposition (SVD) truncated at a chosen
  rank.

[The non-Limber checks](#nonlimber_checks) give the details. Run the
three projections together:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

The output lists the residual $`w_{\rm IR}+w_{\rm UV}-w`$, the maximum
UV fraction and the smallest kept angle of each lens bin. With the cut
off, the code must recover the unfiltered $`w(\theta)`$: exactly for
Limber, and within the test tolerances for the non-Limber engines. A
tighter cut must keep a subset of the angular bins of a looser cut.
Restoring the original settings must recover the initial data vector
bit for bit.


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

<a name="native_integration"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused draws of cosmology and nuisance parameters.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks),
   which change the CAMB and native grids one control at a time and then
   all together.
3. [Test the accepted settings at 75 saved points](#nmodels_check), which
   measures the combined error away from the fiducial.

Focused draws are random points inside the region allowed by the Fisher
forecast; broad draws cover the whole prior.

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The focused points set the accuracy needed for MCMC.
The points in the tails of the prior guide the settings for
postprocessing, which reweights a finished chain with another
likelihood setting.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. The configurations keep the frozen survey and
intrinsic-alignment inputs. They use the MCMC CAMB settings
(`AccuracyBoost`/`k_per_logint`/`kmax` = 1.05/10/10, HMCode2020 and
$`N_{\rm eff}=3.046`$). They read the FKEM cap and the early-exit
tolerances from each likelihood class.

`integration_accuracy` sets the global integration level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral. Level 0 uses these node counts:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of a
single observable:

| Observable | Key | MCMC setting | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 1 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 1 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 1 |

The reference uses level 7, where each of the three integrals reaches
its maximum of 8192 nodes. Multipliers of 1 therefore do not mean fewer
nodes there. This table describes the focused MCMC check. The broad-tail
comparison below uses level 7 with local multipliers (4, 4, 4) and
(8, 8, 8).

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The MCMC settings must give $`\Delta\chi^2<0.2`$ at every focused
point. For each probe, the points are complete rows of the bounded NLA
Fisher draws, which keeps the correlations among the sampled cosmology
and nuisance parameters.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

The check compares the MCMC integration level 0 with level 7 on the
*same* complete rows. The shear and 3×2pt NLA comparisons vary 25 and
33 parameters. TATT reuses the same two sets of draws and fixes
`roman_A2_1=0.05`, `roman_A2_2=-1.51541` and `roman_BTA_1=0.05`. So 50
distinct focused draws give 100 evaluations over the probes and
alignment models. The TATT results test this choice of the extra
coefficients.

| Focused probe | Largest Δχ², NLA | Largest Δχ², TATT |
| --- | ---: | ---: |
| Cosmic shear | [2.5×10⁻⁴](figures/focused_shear_nla.txt) | [2.5×10⁻⁴](figures/focused_shear_tatt.txt) |
| 3×2pt | [4.6×10⁻⁴](figures/focused_3x2pt_nla.txt) | [4.6×10⁻⁴](figures/focused_3x2pt_tatt.txt) |

All 100 of 100 focused evaluations meet the MCMC target of 0.2. Each
linked table gives the row in the Fisher sample and the measured
distance.

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check takes ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check). Here $`A_s`$ is the
primordial amplitude, $`b_i`$ the linear bias of lens bin $`i`$, and
"fid" marks the fiducial value.

- Five points maximize $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$
  over the eight lens bins.
- Five points maximize the redshift slope of the alignment amplitude,
  `roman_A1_2`.

The check evaluates each point for cosmic shear, 2×2pt and 3×2pt, with
NLA and with TATT. A warm-up evaluation at the fiducial fills the caches before
the ten measurements. Cosmic shear keeps its own fixed ΛCDM background.
The two configurations with galaxies use CPL dark energy.

Seventeen candidates and two level-7 references give 1,140 measured
predictions over the 60 combinations of point, probe and alignment
model. The scan uses cap 225, the Roman radial boost 4 and both
non-Limber early exits off.

The main reference has local multipliers (4, 4, 4), or 32,768 nodes per
integral. The finer check uses (8, 8, 8), or 65,536 nodes per integral.
At seed 154, raising the level-7 grid from (2, 2, 2) to (4, 4, 4)
changes the prediction by $`\Delta\chi^2=0.219946`$ for joint NLA and
0.222311 for joint TATT. The change from (4, 4, 4) to (8, 8, 8) is
0.020332 and 0.020551 there, and below 0.2 for every likelihood and
point.
[Per-seed reference checks](figures/native_reference_stability.json)

#### Refinement for postprocessing <a name="native_integration_results"></a>

In the upper panel, each marker is the **largest error among the ten
tested broad-prior points** for one likelihood. The error is relative to
level 7 with local multipliers (4, 4, 4). A marker above the dashed
$`\Delta\chi^2=0.2`$ line means that at least one tested point fails.

The gray band marks the **native integration settings selected for
postprocessing**, level 6 with (1, 1, 1). These settings pass all ten
tested points in each of the six likelihoods, with CAMB and the other
likelihood settings fixed. They pass against both references. Among the
three passing candidates, the 5% timing tie rule chooses them.

The tested points do not cover the full prior. The
[complete-model cost check](#accuracy_checks) tests these settings
together at another broad point.

The largest $`\Delta\chi^2`$ of the selected setting is 0.105754
against the main reference and 0.094829 against the finer one. Its
summed measured CosmoLike time is **86.3% lower** than that of the
level-7 (4, 4, 4) reference. The MCMC setting is level 0 with unit
local multipliers. Its largest joint error at these stress points is
1,065. The focused checks above test the MCMC settings separately.
[Candidate results](figures/native_integration_selection.txt) ·
[Joint TATT values by seed](figures/native_integration_3x2pt_tatt.txt)

<img src="figures/native_integration_candidates.png" width="900" alt="Roman real: 17 native settings, largest errors across ten broad-prior points and relative native time versus level 7 with local multipliers (4, 4, 4); highlighted level 6 with unit local multipliers">

The lower panel shows the change, in percent, of the mean CosmoLike
evaluation time relative to the level-7 (4, 4, 4) reference of the same
likelihood. Zero means equal time; negative values mean faster
evaluation.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The broad-prior timing comparison uses eight
OpenMP threads and one BLAS thread.

**Step 1:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Check the MCMC settings at the focused points of the four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step 3:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `projects/roman_real/chains/native_integration`.

**Step 4:** Redraw the broad-prior figure from a saved selection table.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py --redraw-native projects/roman_real/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
[native check](#native_integration_accuracy). They read the frozen
configuration, report differences and do not change the project
settings.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC
settings and $`m_1`$ the prediction after a change of numerical
settings. Each check reports the prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$, with the same masked survey precision
and the same nuisance parameters in both evaluations. There are two
kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT.

The combined checks use the values of the next table.
[Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

<a name="accuracy_raised_settings"></a>

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `lmax` (cosmolike) | 200000 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

At the frozen fiducials, the combined distances were:

- cosmic shear: Δχ² = 0.0047 (NLA) and 0.0047 (TATT);
- 2×2pt: Δχ² = 0.016 (NLA) and 0.016 (TATT);
- 3×2pt: Δχ² = 0.019 (NLA) and 0.019 (TATT).

The largest change from a single setting is Δχ² = 0.015, when the native
table boost goes from 1 to 5.

The `accuracyboost` setting refines the nested redshift grid of
CosmoLike. `internal_accuracyboost: 1` uses the output grid for the
convolution.

Use the activated `Cocoa/` directory and the thread settings of
[Running the tests](#run_tests).

**Step 1:** Print the single-setting and combined fiducial
comparisons. The combined checks report finite distances even when they
exceed 0.2.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory \
  -k "not nmodels"
```

**Step 2:** Check the native range test of the integration level.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

Both endpoints of the allowed interval [−126, 126] must succeed. At
±127, the child process must exit with a nonzero status and print
`must be in [-126, 126]`.

#### Complete-model cost diagnostic <a name="accuracy_cost"></a>

**Diagnose a discrepancy at a physical point.** The fiducial scan
measures how far one change moves the baseline prediction. The next
comparison scores each single-setting candidate against the same
*refined* reference, at a selected point in the prior tail.

**Step 1:** Set four OpenMP threads again after the eight-thread
timing test. Keep one BLAS thread and the
[platform settings](#run_tests).

```bash
export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4
```

**Step 2:** Check the coordinates and effective settings without
evaluating models.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose --seed 195 --dry-run
```

**Step 3:** Measure the grid of settings against the high-controls
vector with local multipliers ×1. Time ten different points after a
warm-up. The high controls are the values of the
[raised settings table](#accuracy_raised_settings). Use a new
directory.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --seed 195 --output /tmp/roman_real_accuracy_base
```

**Step 4:** Score the saved vectors again against the high-controls
reference with local multipliers ×4. Check that reference independently
against ×8. Measure the setting selected by the native scan with the
other controls at MCMC and at raised values. This reproduces the published
record without rerunning the first grid of settings.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --seed 195 --refine-from /tmp/roman_real_accuracy_base \
  --native-selection projects/roman_real/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/roman_real_accuracy_refined
```

**Step 5:** Redraw the published figure from its saved scores and timings.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/roman_real/tests/data_vector/figures/accuracy_diagnostic
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman real seed 195: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 32 measured configurations">

The level-10 local ×4 reference has 32,768 nodes per native integral.
It differs from the local ×8 result by $`\Delta\chi^2=0.000301`$. This
reference for the broad tail is separate from the
[75-point accuracy baseline](#nmodels_check).

At this point, the **MCMC baseline** gives $`\Delta\chi^2=32685`$. The
native setting L6(1, 1, 1), level six with unit local multipliers,
gives 31921 with the other settings at MCMC values. Raising
only `accuracyboost` to 3 still gives 10.15. The **native L6(1, 1, 1)
setting with the other controls raised** passes both references, with
Δχ² = 0.09276 and 0.08250. Its measured full and CosmoLike times are
40.4% and 84.8% lower than those of the local ×4 reference. The
high-controls local ×1 case also passes, with 0.01088 and 0.01480.

In the figure, red crosses fail the 0.2 limit against at least one of
the two references, and blue circles pass. The gray reference has zero
distance by definition. Each timing is a mean over ten different
cosmology and nuisance points after a warm-up, with four OpenMP threads
and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz).

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

The diagnostic needs a configured Roman real-space Gaussian likelihood
with a CAMB model. It needs a YAML file that gives the value of every
sampled parameter at the target point. It also needs ten more rows with
different cosmologies and nuisance values inside the priors of that
model. For a runnable CPL example (dark energy with an equation of
state linear in the scale factor), take the first saved broad draw:

```bash
python - <<'PYPOINT'
from pathlib import Path
import numpy as np
import yaml

bank = Path("projects/roman_real/tests/fisher_reference/3x2pt")
row = np.genfromtxt(bank / "prior_25_joint.txt", names=True)[0]
point = {key: float(row[key]) for key in row.dtype.names}
Path("/tmp/roman_real_cpl_point.yaml").write_text(yaml.safe_dump(point))
PYPOINT
```

Copy the header line and the first ten focused rows, which set the timing points:

```bash
head -n 11 projects/roman_real/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > /tmp/roman_real_cpl_timing.txt
```

Print the resolved configuration, priors, coordinates and candidate settings without evaluating models:

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_real/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_real_cpl_point.yaml --timing-points /tmp/roman_real_cpl_timing.txt --dry-run
```

Replace `--dry-run` with `--output /tmp/roman_real_cpl_accuracy` to
run the measurements. To check the finer broad-tail reference, reuse
the same input files with the saved base record:

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_real/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_real_cpl_point.yaml --timing-points /tmp/roman_real_cpl_timing.txt \
  --refine-from /tmp/roman_real_cpl_accuracy \
  --native-selection projects/roman_real/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/roman_real_cpl_accuracy_refined
```

The command checks the saved input hashes and tests the native
setting selected for this survey again at the supplied point. For
another dark-energy model in the code, supply its own YAML and both
sets of coordinates. Check that its refined reference has
converged. The frozen survey scores and the emulator training range
apply only to the physics and parameters they were made for.

</details>

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
The N-random-models check compares the MCMC prediction with a refined
prediction at many saved random points in parameter space, not only at
the fiducial.

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides, and set
   its CAMB settings to the accepted values: the
   [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline). A deliberate change of these
   settings also requires
   [refreshing the affected fiducial snapshot](#refreeze).
2. The 75-point check reads that **live** Evaluate YAML together with
   the class defaults. Its refined prediction uses the
   [raised settings table](#accuracy_raised_settings), set by
   `HIGH_ACCURACY_LIKELIHOOD` in [the project test settings](../cocoa_test_utils.py)
   and by the shared high-accuracy CAMB settings. Keep these settings
   equal to the table.
3. Run the command below. Check the printed MCMC settings for CosmoLike,
   the CAMB boost and the requested and effective transfer limits
   (10/10 Mpc⁻¹). The reference generator prints the refined settings
   (50/120 Mpc⁻¹). The focused test checks the resolved baseline and
   refined configurations, the input coordinates, the archive hashes
   and the masked precision. If one of them does not match, inspect the
   changed input before regenerating references.

The combined comparison measures the total numerical error at many
points. It cannot tell which setting caused a discrepancy.

The input files contain 50 broad-prior and 25 focused points. All 33
sampled cosmological and nuisance parameters vary in both files,
including the evolving dark energy. These points are separate from the
25 broad and 25 focused draws per probe of the emulator comparison.
[50 prior inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare predictions at the MCMC settings with the saved vectors.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k nmodels
```

To update the references on purpose, use the same environment and
record the accepted settings. The commands below evaluate the saved
input points. They do not draw new points or change the saved input
files. If you replace the broad reference or the saved scores, the
focused input file must also record the hashes of the new files.

**Refresh the saved vectors**

**Step 1:** Recompute and save the refined predictions.

```bash
python projects/roman_real/tests/generate_frozen_reference.py --nmodels example2
```

If you replace the broad archive, regenerate its MCMC scores before
recording the new hashes in the focused input file.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory::test_ax99_nmodels
```

**Step 2:** Refresh the refined predictions for the 25 focused inputs.

```bash
python projects/roman_real/tests/generate_frozen_reference.py --nmodels-focused example2
```

#### How the points are drawn <a name="nmodels_draw"></a>

This separate 50-row broad-prior test keeps known failures, so that
changes to the numerical code can be compared. The points were
first drawn with seeds 137–186, with cosmological and nuisance
parameters varied together. The table keeps the 33 rows inside
$`0.89\leq n_s\leq 1.04`$ and $`\Omega_m<0.475`$, and redraws the
other 17 rows in their positions with seeds 187–203.

Each seed draws
from the full prior until all joint cuts pass. The priors require
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$. Here $`A_s`$ is the
primordial amplitude, $`b_i`$ the linear galaxy bias of lens bin $`i`$,
and "fid" marks the fiducial values in the evaluation YAML.

The independently stored [broad-prior input table](../nmodels_points_example2.npz)
records the coordinates, both seeds of each row, and the Git revision
and SHA-256 checksum of the source archive. Regenerating
`tests/frozen/nmodels_example2.npz` computes the refined predictions
and the masked precision for those rows. Each test run evaluates the
MCMC predictions at the same coordinates.

The focused sample draws cosmology and nuisance parameters together
from the local CPL Fisher covariance at the evaluation fiducial. It
keeps the first 25 proposals that lie inside the 33-dimensional 95%
ellipsoid and the analysis priors, including all eight lens-bin
amplitude cuts. With seed 137, 25 of the first 37 proposals passed.
[Focused coordinates, precision and proposal indices](../nmodels_focused_example2.npz)

#### The N-random-models figure <a name="nmodels_figure"></a>

In the figure, circles mark broad draws and triangles mark focused
(joint Fisher) draws. The amplitude axis shows the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the eight lens bins. The
dashed line marks $`\Delta\chi^2=0.2`$, and the color scale stops at 1.

The upper-middle panel overlays the 68% and 95% marginalized contours
in $`\Omega_m`$ and $`10^9 A_s`$. A point selected inside the
33-dimensional region can lie outside a two-dimensional 95% contour.
The upper-right panel shows the same contours with tighter axis
ranges.
[Marginalized CPL contours](../fisher_reference/3x2pt/cpl_accuracy_contours.json)

![Distances for 50 broad and 25 focused Roman real-space 3×2pt predictions](figures/accuracy_nmodels75_example2_seed137.png)

**Redraw without evaluations.** The command uses the 75 saved scores,
the saved coordinates and the CPL contours:

```bash
python projects/roman_real/tests/generate_frozen_reference.py \
  --plot-nmodels example2 --output /tmp/roman_nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

At the MCMC integration level 0, **25/25 focused predictions pass**
$`\Delta\chi^2<0.2`$, with median $`1.9\times10^{-2}`$ and maximum
$`2.1\times10^{-2}`$. The separately saved broad file contains 50
points; 32 of them pass, and their median is 0.10. Seeds 154, 195 and
160 give the largest distances: $`3.6\times10^5`$, $`3.3\times10^4`$
and $`2.1\times10^4`$. Seeds 154 and 195 also lie outside the 95%
marginal ellipse in $`w_0`$ and $`w_a`$.
[Context for the extreme points](figures/accuracy_nmodels_fisher_context.json)

Each distance compares the MCMC and refined CAMB and native settings
on the same 1,950 survey bins that the mask keeps. The
[focused native test](#native_integration_points) isolates the
integration error at fixed CAMB.
[All 75 distances](figures/accuracy_nmodels75_example2_seed137.txt) ·
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the $`\Delta\chi^2`$ between the MCMC
and refined settings with each feedback model turned on. The drift
tests (BD) compare the prediction of each feedback model with its frozen
value.

**Step 1:** Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step 2:** Check the frozen feedback predictions.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift"
```

An accuracy report measures the change under refinement. A drift
failure means that a feedback model gives a prediction different from
its frozen value.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
the test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process.

| Setting | Roman real space default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of the n(z) files as left bin
edges. It therefore places each tabulated value at the center of its bin. The
sample-point alternative places each value at the listed redshift, half
a bin width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 3.04\times10^{-3}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 1.57\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 1.2\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 0.864`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Both interpolation changes are far below the statistical precision of
the survey. The half-bin shift of the z-column reading is the only
convention change that matters at this precision.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Step 2 (optional):** Regenerate both figures in a new output
directory, which keeps the published images intact.

```bash
python projects/roman_real/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/roman_photoz
```

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default cubic spline with left bin edges, the sample-point
(`Z_MID`) reading, linear interpolation and Steffen interpolation. Each
panel compares one pair of source bins with the default prediction.

The command writes
`/tmp/roman_photoz/photoz_zmid_dxi.png` and
`/tmp/roman_photoz/photoz_interp_dxi.png`. Without `--output-dir`, it
overwrites the two PNGs next to the script in `tests/data_vector/`.
The command does not save the prediction vectors. Each figure run
therefore evaluates the models again.

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

Run the synthetic histogram checks without CAMB:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name gives the reading convention, reconstruction or
interpolation under test. Changing a choice must update both the
sampled curves and their bin means. Restoring it must recover the
original values bit for bit. Each pass line names the restored
convention or interpolation.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
the test keeps the cosmology, nuisance parameters and CAMB spectra
fixed. It changes one projection and measures $`\Delta\chi^2`$ on the
data rows that the mask keeps, with the full covariance. Only the
selected probe may change, and restoring the default must recover the
original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance. It is accurate at high multipoles $`\ell`$ and for broad
redshift kernels.

For either switch, `1` uses Limber at every multipole. `0` uses the
non-Limber calculation below the multipole cap `lmax_nonlimber`. There,
CosmoLike projects the linear power with spherical Bessel functions. It
adds the remaining nonlinear correction in Limber. This is the FKEM
method.

| Observable | Setting | Roman real space default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `4` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.5` |

Both switches are `0` in this project, because the Limber errors
measured below are above the $`\Delta\chi^2 < 0.2`$ target. At the
frozen 3×2pt fiducial, replacing FKEM with Limber at every multipole,
for one probe at a time, gives these prediction distances:

- Galaxy–galaxy lensing: $`\Delta\chi^2=0.458`$, which the test
  requires within 5%.
- Galaxy clustering: $`\Delta\chi^2=8.66`$, which the test requires
  within 5%.

The tests print the distance of each redshift bin or bin pair. These
numbers omit the cross terms between bins.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

**Low-rank clustering.** The low-rank SVD engine computes the
non-Limber clustering projection from a singular-value decomposition
truncated at a chosen rank. The test switches the frozen 3×2pt NLA
point from FKEM (cap 225) to rank-5 SVD (clustering cap 200), then
back to FKEM:

```bash
python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The low-rank SVD engine computes the non-Limber clustering projection
from a singular-value decomposition truncated at a chosen rank. At the
same fiducial, switching clustering from FKEM with cap 225 to rank-5
SVD with cap 200 gives a prediction distance of
$`\Delta\chi^2=6.9\times10^{-4}`$. Both runs use a galaxy–galaxy
lensing cap of 225, radial factor 4, zero early-exit tolerances and the
CAMB settings 1.05/10/10.

Only 101 clustering entries change, and switching back to FKEM restores
every entry bit for bit. As a control, setting the shared cap to 200
gives $`\Delta\chi^2=1.3\times10^{-4}`$ with the same CAMB settings.
The test checks the cap-225 result within 10%.
[Settings and measurements](nonlimber_lowrank_reference.json) ·
[Prediction vectors](nonlimber_lowrank_vectors.npz) ·
[Mask and precision](nonlimber_cap_reference.npz)

The [cap study](#nonlimber_tolerance) finds points of the prior with
larger differences from predictions at higher caps.

**Does the clustering-engine difference persist with quadratic galaxy bias?**
This study frees the quadratic bias $`b_2`$ independently in the eight
lens bins, with $`-3<b_2<3`$, and keeps the linear-bias priors and
amplitude cuts. At integration level 0, it compares FKEM with SVD ranks
5 and 16, all with cap 225, radial boost 4 and both early exits off.

All 41 sampled CPL cosmology and nuisance parameters vary together,
with the NLA alignment model, at 25 broad draws and at 25 draws inside
a joint 95% Fisher ellipsoid. The Fisher matrix approximates the local
curvature of the likelihood around a fiducial with nonzero bias in
every bin. Its derivatives use native boost 2 and integration level 1.
Only clustering changes, and the distance uses the full survey
precision.

![Clustering-engine distances for eight independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

In the figure, circles mark broad draws and diamonds mark focused
draws. The color gives the FKEM–rank-16 $`\Delta\chi^2`$. Solid and
dashed curves show the 68% and 95% regions, with the priors applied and
the other parameters marginalized.

Both FKEM–SVD comparisons gave $`\Delta\chi^2<0.2`$ at all 25 focused
points (maximum $`2.2\times10^{-4}`$) and at all 25 broad points
(maximum 0.087). The largest rank-5–rank-16 distance was 0.0023. The
SVD decomposition of the power sets negative auto-power values to a
floor. In a logged evaluation, at most 6.9% of the unweighted grid
cells were set to the floor. Agreement between the engines measures
their consistency, not their absolute accuracy.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias225/bias_comparison.json) ·
[Settings and floor counts](figures/nonlimber_bias225/manifest.json)

<details><summary>Reproduce the engine comparison</summary>

Use the [activated Cocoa directory](#run_tests).

**Step 1:** Check the model and the priors, with output to a new directory.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output /tmp/roman_real_bias225
```

**Step 2:** Check the eight quadratic-bias derivatives.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output /tmp/roman_real_bias225
```

**Step 3:** Build the local Fisher matrix.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output /tmp/roman_real_bias225
```

**Step 4:** Draw the broad and focused points.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study points --output /tmp/roman_real_bias225
```

**Step 5:** Draw the bounded, marginalized Fisher contours for the plot.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output /tmp/roman_real_bias225
```

**Step 6:** Compare the engines on those same rows.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output /tmp/roman_real_bias225
```

**Step 7:** Redraw the point comparison from the saved scores without model evaluations.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output projects/roman_real/tests/data_vector/figures/nonlimber_bias225
```

</details>

**Which scales contribute at the fiducial with nonzero quadratic bias?**
The FKEM and rank-16 SVD projections use the same non-Limber cap 225
and radial boost 4. For each of 513 cuts from 0.015 to
$`4\,h\,\mathrm{Mpc}^{-1}`$, they split the clustering power at
$`k_{\rm cut}/D(z)`$ into a low-wavenumber part (IR) and a
high-wavenumber part (UV). They project both parts into the angular
correlation. The panels show the fifth of eight lens bins. The absolute
UV fraction is $`|\mathrm{UV}|/(|\mathrm{IR}|+|\mathrm{UV}|)`$,
defined separately for $`C_\ell`$ and $`w(\theta)`$.

![Roman real FKEM and rank-16 SVD clustering power and angular-correlation UV fractions at matched cap 225](figures/nonlimber_bias225/clustering_windows.png)

Over the three curves shown for each observable, the largest FKEM–SVD
difference of the fraction is 0.10 percentage point for $`w(\theta)`$
and 0.067 percentage point for $`C_\ell`$. The positions where the
fractions cross 5% differ by at most 0.015% in $`k_{\rm cut}`$, with
interpolation between neighboring grid nodes. At the sampled cut
$`0.199\,h\,\mathrm{Mpc}^{-1}`$, FKEM gives 1.12%, 7.40% and 0.468%
at the plotted angles 5.5, 34.7 and 87.0 arcmin.

The angular fractions can cross 5% several times, because the projected
UV term changes sign. One crossing therefore does not define a global cutoff.
[`TestWggScaleCut`](#scale_cut_diagnostics) checks the same 5% rule and
requires that a tighter cut keep a subset of the angular bins of a
looser cut. This split at one fixed fiducial does not establish
accuracy over the full prior.
[Arrays for all eight lens bins](figures/nonlimber_bias225/clustering_windows.npz)

From the activated Cocoa directory, recompute the windows in a new
output directory, then redraw them from the saved arrays without
evaluating models. The first command sets four OpenMP threads by
default and one BLAS thread:

**Step 1:** Recompute the windows.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --cap 225 --output /tmp/roman_real_windows225
```

**Step 2:** Redraw from the saved arrays.

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --cap 225 --output /tmp/roman_real_windows225
```

<a name="nonlimber_grid"></a>

**The Roman radial grid**

The non-Limber engines integrate on a radial grid uniform in
$`\ln\chi`$ that ends at the redshift `nonlimber_zmax` (4.5 in Roman).
The code multiplies the native global boost by
`nonlimber_accuracyboost`. When the product is above one, the code
rounds it up to a power of two and multiplies the 511 base grid
intervals by that factor. The default boosts of 1 and 4 therefore give
2,045 nodes.

The $`n(z)`$ of the highest source bin ends at $`z = 3.99`$, at 10% of
its peak, right at the default grid end of the core. This has two
numerical effects for the pairs with that bin:

- the FKEM wavenumber sum starts at $`k = (\ell + 1)/\chi(z_{\rm max})`$,
  so a grid that ends at $`z = 4`$ cuts off the low-$`k`$ part of the
  transform of the bin;
- the end of the $`n(z)`$ falls between radial nodes, which are
  $`\Delta z = 0.067`$ apart there at boost 1 and 0.017 at boost 4. The
  grid therefore sees a kernel different from the one in the Limber
  integral.

The endpoint check measures which entries change when the grid
extends further. Cosmic shear must stay the same. The
[cap and radial study](#nonlimber_tolerance) compares seeds 154 and 194
at a fixed endpoint to isolate the radial sampling.

**Radial endpoint.** The endpoint check isolates changes of the radial grid:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration). Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. After a step that changes every sector
at once, a return to the final point must reproduce the stored vector
and $`\chi^2`$.

Each shear-calibration step must rescale the prediction by the factor
$`(1+m_i)(1+m_j)`$, with a relative error of at most $`10^{-12}`$.
Here $`m_i`$ and $`m_j`$ are the multiplicative shear calibrations of
source bins $`i`$ and $`j`$. Setting the parameters to the values they
already have must keep the vector the same bit for bit.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the cache checks.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

To run only the NLA case, use this alternative:

```bash
python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### Setting sequences <a name="setting_sequences"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences):
the test changes settings in an initialized likelihood, as a notebook
does between evaluations. It compares the prediction bit for bit with
a new process that saw only the final settings. Some changes would
break the loaded data layout. For those, the test checks that the
native code refuses the change with a message that names the required
reinitialization.

The sequences start from the cosmic-shear example (eight source bins)
and the 3×2pt example (eight lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the 2×2pt model and check
that a second model in the same process starts from its own settings.
One sequence replaces two excluded lens–source pairs and keeps the
number of pairs fixed.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Each `change` line gives the operation and its arguments. For a
supported change, the line with the number of entries and
`in-process == fresh` compares the vector with that of a separate
process at the same setting. A rejected change passes only when the
child process exits with an error and prints the required message. The
summary prints that message.


For example, replacing two excluded lens–source pairs with the number
of pairs fixed gave:

```text
step 1: 960 entries, in-process == fresh
step 2: 960 entries, in-process == fresh
```

To list the exact pytest node IDs that can be selected, without evaluating a model:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/roman_real/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` turns off the default verbose options of the
project for this listing. To run one test, copy a printed
`file::class::method` after `pytest -s -v`, with the project path shown
above.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The code computes the non-Limber $`C_\ell`$ of $`w(\theta)`$, and of
$`\gamma_t`$ when `adopt_limber_gs: 0`, in blocks of 16 multipoles. At
the end of each block, a lens bin (clustering) or lens-source pair
(lensing) whose $`C_\ell`$ agrees with the Limber $`C_\ell`$ within a
tolerance switches to the Limber values. This is the early exit.

The switch multipole is an integer that moves with the parameters. A
finite-difference derivative whose stencil (the five parameter values
of the derivative) contains a switch sees a step in the model. A
Fisher matrix reads that step as information. The likelihood keys
`nonlimber_tolerance_gg` and `nonlimber_tolerance_gs` set the
tolerances, and `0` turns the exit off. With `accuracyboost` $`> 1`$,
the code divides a nonzero tolerance by
$`1 + 2\,(\mathrm{boost} - 1)`$. The Fourier data vectors
(`C_gg_tomo_ells`, `C_gs_tomo_ells`) never use the exit.

MCMC sampling and Fisher derivatives use cap 225 with both exits off.
The cap sets the multipole at which lensing and clustering projections
switch to Limber. The MCMC decision uses the saved 25 joint
Fisher-focused points, with both exits held off. Each cap is compared
with cap 1000 at the same cosmology, nuisance values, CAMB setting, and
masked survey precision.

- radial boost 4, grid end at redshift 4.5, global boost 1 and
  integration level 0;
- CAMB with HMCode2020, accuracy boost 1.05, 10 transfer samples per
  log interval, a transfer limit of 10 Mpc⁻¹ and effective neutrino
  number 3.046.

| Cap | Both exit tolerances | Largest focused Δχ² versus cap 1000 | Points above 0.2 | Mean data-vector time (ms) |
| ---: | ---: | ---: | ---: | ---: |
| **225 (MCMC)** | **0** | **0.00568** | **0 of 25** | **379** |
| 400 | 0 | 0.00127 | 0 of 25 | 625 |
| 600 | 0 | 0.000618 | 0 of 25 | 928 |
| 1000 | 0 | 0 (reference) | 0 of 25 | 1434 |

![Roman real non-Limber cap accuracy and data-vector cost on all 25 MCMC-focused points](figures/nonlimber_settings_scan_focused.png)

Each small marker is one saved point. The dark diamonds give the largest
distance and mean time at each cap; the shaded cap 225 is the MCMC setting.
The cap-1000 distance is zero by definition of the reference.

Cap 225 passes all 25 focused points with a factor of 35 margin below
the 0.2 target. Raising it to 400 costs about 65% more per data-vector
calculation in this matched scan. The cap-600 and cap-1000 vectors
differ by at most 0.000618 on the same bank. The shipped cap 225 is
therefore retained for MCMC; the zero tolerances also avoid moving
early-exit switches in Fisher derivatives.
[Focused scan and settings](figures/nonlimber_settings_scan_focused.txt) ·
[All 25 paired distances and timings](figures/nonlimber_settings_scan_focused.pointwise.tsv)

Redraw the figure from that saved table without rerunning the model:

```bash
python projects/roman_real/tests/data_vector/plot_nonlimber_focused_scan.py
```

**Step 1:** Repeat the focused cap scan with an output path in an
existing directory. Use the thread settings of
[Running the tests](#run_tests).

```bash
python projects/roman_real/tests/data_vector/nonlimber_settings_scan.py \
  --bank focused --output /tmp/roman_real_focused_cap.txt
```

The older 50-point broad-prior scan compares caps 225 and 400. It is a
postprocessing stress test, not a criterion for the MCMC cap. Its
historical record was made before the class YAML moved from cap 200 to
225; the header records that as-run setting while the table scores
cap 225. At these broad points the results are:

| Cap | Both exit tolerances | Largest broad Δχ² versus cap 400 | Points above 0.2 |
| ---: | ---: | ---: | ---: |
| 225 | 0.0001 | 42 | 15 of 50 |
| 225 | 0 | 42 | 15 of 50 |
| 400 | 0.0001 | 0.34 | 1 of 50 |
| 400 | 0 | 0 (reference) | 0 of 50 |

At seed 154, galaxy–galaxy lensing contributes Δχ² = 42 to the change
from cap 225 to 400, against 0.011 from clustering and −0.10 from their
covariance cross term. At seed 194, turning both exits on at cap 400
gives a total of 0.34, of which 0.32 comes from lensing. The
cosmic-shear entries agree exactly in both comparisons.

**The postprocessing cap has not converged at these broad points.** At seed 154, raising
the cap from 500 to 600 with the exits off gives Δχ² = 1.8 at both
radial boosts 4 and 8. At integration level 7 and radial boost 4, the
prediction distance between cap 225 and cap 600 is 53 for seed 154 and
4.2 for seed 194. Both points satisfy the analysis prior.
[Historical 50-model broad scan](nonlimber_settings_scan.txt) ·
[Cap, radial and integration measurements](nonlimber_cap_reference.json)

**Step 2:** Repeat the broad stress scan in a fresh output file.

```bash
python projects/roman_real/tests/data_vector/nonlimber_settings_scan.py \
  --bank broad --output /tmp/roman_broad_cap_comparison.txt
```

The broad run reports its finite-reference candidate without changing
the MCMC setting. Cap 400 with zero exits has zero distance to itself
by construction; the cap-500 to cap-600 difference above shows why
that zero is not a convergence result for broad-prior postprocessing.

<a name="nonlimber_tolerance_tests"></a>

**The measured stencil statistic**

At the frozen 3×2pt NLA fiducial, the test checks that the tolerance
setters reject invalid inputs and restore predictions bit for bit.
Turning an early exit on can change galaxy–galaxy lensing or
clustering. The five-point stencil test measures the
covariance-weighted fourth difference along $`w_0`$, $`w_a`$ and
`roman_B1_8`. It compares exit choices, and FKEM with SVD at matched
caps of 150 and 200. The steps are 2.5% of the fiducial value, or
0.025 when the fiducial value is zero.

At this fiducial and cap 225, turning on the early-exit tolerances
of the core changes the vector by $`\Delta\chi^2=0.041691`$. Test 3
requires this change to stay below 0.1, as in the other real-space
projects. The MCMC setting keeps both exits off. The separate 50-point
cap study above tests more settings and records where the cap has not
converged.

With both exits off, the $`w_0`$ fourth-difference statistic at step
$`h=0.025`$ is 0.00300, 0.00302 and 0.00305 at caps 150, 200 and 225.
Halving the step gives 0.001095, 0.001099 and 0.001102. At
$`h=0.00625`$ and cap 225, the statistic is 0.001120. The change with the step
shows that the statistic at $`h=0.025`$ contains smooth fourth-order
curvature as well as a smaller numerical part.

The project bounds this combined statistic by 0.0035 at the tested
step and keeps the separate 10% check of the change between caps. The
cap study above compares predictions at the same physical point. The
FoM screen separately carries selected estimates of the derivative
noise through the Fisher matrix.
[Measured stencil values and test verdicts](nonlimber_lowrank_reference.json) ·
[FoM convergence](#fom-convergence)

To run this test alone:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at 25 broad and 25 focused
points per probe. Each point sets the cosmology and the nuisance
parameters together. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. EMUL2 computes its own
distances, matter power, sound horizon and $`\sigma_8`$. Differences
come from the emulated physics, the wavenumber range and the
extrapolation beyond it.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits below and the emulator support cuts (the parameter
range in which the emulators were trained).

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also include the support caps of the EMUL2 examples.
The test adds them to the same box of allowed values:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The bounded Fisher samples and the focused points stay inside these
limits. The other sampled parameters keep the project priors. The
supplied tables keep each named row exactly, and a coordinate outside
the analysis box stops the run with an error. The distance record flags
the emulator support and the CAMB $`\sigma_8`$ window $`[0.6,1.0]`$
separately. The comparison never replaces a supplied row to improve a
score. The run reuses saved predictions when the point, the inputs and
the settings match exactly.

### Saved comparison figures <a name="emulator_figures"></a>

In the figures, open symbols show the 25 broad draws and filled
symbols show the 25 focused draws. The curves enclose 68% and 95% of
the bounded Gaussian forecast, projected onto each pair of axes. A
separate scoring of the saved predictions uses the full precision on
the survey rows that the mask keeps. All 100 EMUL2–CAMB pairs are finite
and inside the emulator support.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.28 | 1.8×10³ | 10 | 17 |
| Shear, focused | 0.051 | 0.29 | 24 | 25 |
| 3×2pt, broad | 8.6 | 5.0×10³ | 0 | 5 |
| 3×2pt, focused | 0.50 | 1.6 | 1 | 22 |

Each count is out of 25. In the focused forecast region, one shear
row and 24 joint rows exceed the 0.2 target. These are full
differences between EMUL2 and CAMB at the same MCMC settings. The
[native test](#native_integration) changes only the projection
integral and passes at all 100 focused evaluations.
[Scores and input hashes](figures/emulator_precision.json)

**Cosmic shear**

![Roman cosmic-shear EMUL2 versus CAMB at joint cosmology and nuisance draws](figures/emulator_precision.png)

<a name="emulator_3x2pt"></a>

**Full 3×2pt**

The 3×2pt benchmark also varies all eight lens-bin biases. Its
focused sample keeps the correlations of each bias with the other
forecast parameters. Use `--probe 3x2pt` to reproduce this comparison.

![Roman 3×2pt EMUL2 versus CAMB at joint cosmology and nuisance draws](figures/emulator_precision_3x2pt.png)

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5 reads the saved `benchmark.yaml` in [fisher_reference/](../fisher_reference/).
The benchmark fixes the likelihood, the data selection, the sampled
parameters, the fiducial and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, E5, the
[FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block is different. E5 also refuses a saved reference, or a
focused table taken from one, if its recorded physics is different or
missing. The error message names the file, each difference and the
regeneration command.

The [shear reference](../fisher_reference/reference.json) records the
HMCode2020 calibration. Each probe has its own saved reference and
tables. Check their physics and point counts before you use them for E5.

At the 25 broad and 25 focused points, E5 saves both vectors, the
covariance-weighted error and the support flags. Missing CAMB
predictions or an empty comparison fail the test. The project test uses
`--advisory` to report the points above the threshold. The standalone
command can require every point to pass.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_emul2.py -k e5
```

### Running the comparison <a name="emulator_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated. By
default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

Use the four OpenMP threads and single BLAS thread from
[Running the tests](#run_tests). Choose one of these commands:

- Pytest

      python -m pytest -s -v projects/roman_real/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/roman_real/tests/compare_emulator_camb.py --advisory \
        --output projects/roman_real/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/roman_real/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/compare_emulator_camb.py --mpi --advisory

- `--probe 3x2pt`: run the full 3×2pt comparison. In the serial
  command, also change the output directory from `emulator_check/shear`
  to `emulator_check/3x2pt`.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 1`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.

The plot shows the saved 68% and 95% bounded Fisher contours, with the
nuisance parameters marginalized. The saved reference records the
Fisher matrix, priors, fiducial and data selection.

- `--fisher-reference`: select another saved reference directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

Redraw the serial run above from its saved points, distances and contours:

```bash
python projects/roman_real/tests/compare_emulator_camb.py --plot-only projects/roman_real/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It computes the full baseline, checks the
selected refined derivatives and draws bounded Fisher samples for the
contours. The broad file, `prior_25_joint.txt`, holds complete prior
draws inside the emulator support with CAMB
$`\sigma_8\in[0.6,1.0]`$. The focused file, `focused_25_joint.txt`,
holds complete rows of the bounded Fisher sample. Every standard E5
comparison reads these tables without changing them. The installed
`joint_points.json` identifies the broad seeds, the source rows of the
focused points, the parameter names and the hashes.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher. On Linux, use the `mpirun` options of that section.

**Step 1:** Compute a candidate reference for one probe.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/roman_real/chains/fisher_reference_candidate/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --save-fisher-contours \
        --output projects/roman_real/chains/fisher_reference_candidate/3x2pt

The run writes the candidate to `reference/` inside the output folder.
It does not change `tests/fisher_reference/`.

**Step 2:** Before installing the candidate contours, check the
physics, fiducial, data mask and priors of the benchmark. Keep the
separately saved joint comparison points and their provenance records
as they are.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the row in bold of the
[ladder below](#fom_ladder_results). The ladder is a sequence of
increasingly accurate settings, one per table row, starting from the
MCMC settings. The bold row gives:

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` | 4 | 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | off (0, 0) | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike and CAMB settings together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50). It also turns the non-Limber early exit off
for every derivative: a switch multipole that moves with the parameters
puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off and keeps the non-Limber cap at 225. All local
multipliers stay at 1. The native multipole tables extend to 75,000 for
cosmic shear and 100,000 for 3×2pt. CAMB requests a maximum transfer
wavenumber of 10 Mpc⁻¹ in every row; the effective limits are 10, 15,
22.5 and 30 Mpc⁻¹, in table order.
[FoM driver](../check_fom_convergence.py) ·
[Non-Limber checks](#nonlimber_tolerance)

### FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs separately, with a 1%
tolerance: $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy
free, and $`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The
ΛCDM case removes the dark-energy rows and columns before inverting the
Fisher matrix.

The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **1** | **2/50** | **1.4×10⁻²%** | **4.3×10⁻²%** |
| 3 | 2 | 3/75 | 1.4×10⁻²% | 7.7×10⁻³% |
| 4 | 3 | 4/100 | 2.9×10⁻³% | 4.1×10⁻⁴% |

Both probes select **native boost 2, integration level 1** for
forecasts. The next two rows change every estimated FoM by less than
1%. Both probes keep the radial factor at 4, the cap at 225 and both
early exits off. The effective CAMB transfer limits, in row order, are
10, 15, 22.5 and 30 Mpc⁻¹.

A column here is the derivative of the data vector with respect to one
parameter. The refinements cover 11 of 17 numerical shear columns and
15 of 33 numerical 3×2pt columns. Shear also has eight exact
shear-calibration derivatives in the full baseline. The estimates do
not include smooth changes of the derivatives or the noise in the
columns that the check did not refine. A separate check tests the
prediction accuracy over the prior. [FoM settings and measured columns](../fisher_reference/forecast_accuracy.json)
· [Prior-wide prediction distances](#nmodels_check)

A check compared the shear and joint notebook predictions with
Cobaya. It used all five stencil points of the matter density and of the
redshift shift of source bin 5. Over both probes, the largest Δχ²
between the centered prediction changes was 7.0 × 10⁻⁷. Restoring the
MCMC settings reproduced the original vectors bit for bit. This check
covers those two derivatives.
[Notebook validation record](../fisher_reference/forecast_accuracy.json)

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$. Here $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports three targets from the same Fisher matrix:

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings, with a five-point stencil. To estimate the numerical noise, it
takes the fourth difference of the five predictions of each derivative.
By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. All steps
fit inside the priors.

The sampled dark-energy coordinates are $`w_0`$ and $`w_0+w_a`$. The
change of variables from $`(w_0,w_a)`$ has unit determinant, so it
keeps the ellipse area.

### Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the baseline calculation gives $`F_0=D^{\mathrm{T}}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair. Taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair.

Noise therefore matters most in the derivatives with large weights
$`R_j^2\sigma_j^2`$. The test refines only those selected
derivatives at each higher setting.

The estimate assumes that the derivative errors have zero mean and are
uncorrelated. At each setting $`q`$, it adds the noise estimates of the
selected columns, weighted by the inverse covariance, to the diagonal
of the full baseline Fisher matrix:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. The numerator uses the noise estimates at the refined
settings; the denominator uses the same columns at the baseline
settings. Only the baseline needs all derivatives. A small change of
the ratio shows convergence within this noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

### Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost stays fixed. The three targets use the same full
baseline Fisher matrix. The cosmic-shear calculation can use exact
columns for the multiplicative shear calibration. The joint calculation
also varies the galaxy biases and uses its own Fisher matrix.

With the standard benchmarks, omit `--ladder` to reproduce the
[measured settings](#fom_ladder_results), and choose `--probe shear` or
`--probe 3x2pt`. The global boost also refines the radial grid, so
doubling the local radial multiplier raises its resolution further. The
screen selects the first refined row after which every change between
neighboring rows stays below 1% for all three targets.

### Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step 1:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_real/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_real/chains/fom_ladder/shear

**Step 3:** Reproduce the 3×2pt forecast with the same short global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_real/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_real/chains/fom_ladder/3x2pt

Each run writes its derivative settings, selected columns and
estimates to `fisher/fom_accuracy.tsv` and to the settings files next
to it.

## Appendix <a name="appendix"></a>



## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a complete resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for [50 prior and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml` | Copies of the two CAMB example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_roman_real.dataset`,
a synthetic data vector generated when the snapshot was made
([why](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The `_meta` block of
`frozen/reference_chi2.json` records when the references were
generated.

From the [activated Cocoa directory](#run_tests):

**Step 1:** Rebuild the snapshot.

    python ./projects/roman_real/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant (six
values) and rewrites the manifest, including the halo-model reference.
It does not write the baryonic-feedback vectors of
`test_matter_power.py`. It keeps the stored vectors of the
[N-random-models check](#nmodels_check). Regenerate the [two reference
archives](#nmodels_running) when their refined settings or input coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step 2:** Write the baryonic-feedback vectors.

    python ./projects/roman_real/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.
> [!NOTE]
> `--halo` rewrites only `frozen/halo_reference.json` and the manifest.
