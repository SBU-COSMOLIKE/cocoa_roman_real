# Data-vector and likelihood tests

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory.

These tests check that the Roman real-space likelihood (cosmic shear, galaxy–galaxy lensing and
galaxy clustering as angular correlation functions) reads its inputs
correctly, that parameter and setting changes update the predictions,
and that the numerical settings are accurate enough for the data
vector. Separate comparisons test the hybrid emulated pipelines (EMUL2)
against CAMB; no Roman real-space example combines EMUL2 with Planck, so
this project has no CMB-spectrum comparison.

Numerical accuracy is measured by the prediction difference:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction on the retained data rows, and $`C`$ is the measurement
covariance. A numerical setting passes when $`\Delta\chi^2 < 0.2`$ at
every tested point.

The frozen-reference checks also catch a race condition: a bug where
evaluating several points in a row corrupts a later result through
leftover internal state or colliding OpenMP threads. The halo-model
repeatability checks also compare fresh processes at one, four and eight
OpenMP threads. The accuracy checks of `test_accuracy.py` and the E5
hybrid-emulator comparison are advisory: they report their distances
without a pass limit. Every other check asserts its stated condition.

The mechanism of every shared check family is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what Roman real space runs and what it
measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [HPC core suite and MPI accuracy campaign](#hpc_mpi_accuracy)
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
    1. [Reading the FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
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

Use four threads for the standard checks. The repeatability checks that
compare one, four and eight threads start separate workers with those
counts. Allocate eight cores when running the complete sector.

**Step 3:** Run the data-vector tests.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector
```

The standalone commands below use this same setup. Pytest's `-s` displays
the diagnostics printed by a check and `-v` identifies each test and its
status. For a subprocess check, the parent verifies the expected exit
status and assertions; a native error message by itself proves nothing.

To run only the unittest classes, use discovery below. Use pytest above to
include standalone and parameterized tests.

```bash
python -m unittest discover -s projects/roman_real/tests/data_vector -v
```


### HPC core suite and MPI accuracy campaign <a name="hpc_mpi_accuracy"></a>

From the `Cocoa/` directory after `source start_cocoa.sh`, submit one job:

```bash
sbatch projects/roman_real/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example adjusted to UofA and requests an exclusive 96-core node.
It runs the ordinary data-vector pytest suite at four OpenMP threads,
excluding the duplicate native integration class. It then runs the native
scan at 12 MPI ranks × 8 threads, the timed cost grid at 12 ranks × 4
threads, and refinement at 2 ranks × 4 threads. Every rank uses one BLAS
thread. The 12-rank cost grid uses 48 of the allocated cores; this is a
conservative placement pending a UofA binding check. The same job's saved
native selection is used in the refined comparison. Results go to fresh
`projects/roman_real/chains/mpi_accuracy/$SLURM_JOB_ID/` leaves. The
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
files mark completed stages; the SLURM log name also contains the job ID.
An advisory project lock prevents concurrent submissions of this script;
ordinary pytest may write project-default files. Do not overlap a manual
pytest run with this job.

The script redraws the native figure from `$run_dir/native` and gives
refinement `$run_dir/native/native_integration_selection.txt`. To
redraw after the job, replace `JOB_ID` with the ID printed by `sbatch`.

**Step 1:** Redraw the native integration figure:

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py --redraw-native projects/roman_real/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure:

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_real/chains/mpi_accuracy/JOB_ID/cost_refined
```

Pass your site's account or partition with `sbatch` options if required;
no personal allocation is hardcoded. Under one hour on a 96-core node is
an unmeasured target, and the job requests four hours of scheduler time.

The job also runs standard FoM screens and bounded Fisher contour
calibrations for shear and 3×2pt. These use separate fresh outputs because
the standard FoM and contour benchmark can have different fiducials.
Shear uses seven MPI ranks, 3×2pt uses five, and each rank uses four
OpenMP threads; these placements are UofA examples, not measured scaling
results. The job redraws the refined cost figure from its saved record.

The E5 emulator comparison and standalone N-model regeneration remain
separate; use the commands under [E5](#emulator_running) and
[N-model plots](#nmodels_figure). This script does not execute every
standalone diagnostic in this guide.

## The tests <a name="the_tests"></a>

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    roman_A2_1: 0.05
    roman_BTA_1: 0.05
    roman_A2_2: -1.51541

The frozen data and reference values feed the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

The test modules group related calculations. This project's
configurations and test numbers:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman real | cosmic shear | 1-4 |
| `test_examples.py` | Roman real | 3x2pt | 5-8 |
| `test_examples.py` | Roman real | 2x2pt (`roman_real.combo_2x2pt`) | 11-14 |
| `test_notebook_interface.py` | Roman real | direct cosmic-shear notebook interface | 15 |
| `test_matter_power.py` | Roman real | CFASTPT and FASTPT for shear, 3×2pt and 2×2pt | 16–18 |
| `test_matter_power.py` | Roman real | nonlinear-power repeatability | 19 |
| `test_halo_ia_race.py` | Roman real | 3×2pt with halo-model IA and Limber galaxy–galaxy lensing | 20–21 |

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3x2pt and 2x2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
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

Input and state-update checks catch implementation errors. Numerical
convergence checks establish whether a calculation meets the
$`\Delta\chi^2 < 0.2`$ target. Comparisons between different physical
models (HMCode2020 against EuclidEmulator2, for example) report their
differences; they do not require those models to agree within the
numerical tolerance.

The halo-model files are listed in [their own table](#halo_checks).

Test 15 runs CAMB and the native interface directly at the frozen
cosmic-shear point, as the notebook does. Tests 20–21 enable halo-model
intrinsic alignments (`COCOA_HALO_SLOW=1`). They check ten evaluations in
one process and compare fresh processes using one, four and eight threads.

Run the twelve frozen regressions for cosmic shear, 2×2pt and 3×2pt:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_examples.py
```

Read the frozen and current fit χ² at the same parameters (allowed drift
0.2), then the fresh and tenth evaluation of that point (allowed drift
$10^{-4}$). A failure in the latter suggests dependence on evaluation
order. For a separate CAMB-to-notebook-interface evaluation, run:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_notebook_interface.py
```

<a name="halo_checks"></a>

<details><summary>Roman halo-model, galaxy-occupation and intrinsic-alignment checks</summary>

These checks cover cosmolike's halo model: the halo mass function and
bias, concentrations and NFW profiles, the HOD galaxy power that the
likelihood key `include_HOD_GX: 1` selects, and the halo-model
intrinsic alignment of Fortuna et al. (2021) that `include_halo_IA: 1`
selects. Both keys default to 0, so the reference tests above never
reach this code.

| file | what it checks |
|---|---|
| `test_halo.py` | Frozen halo quantities (relative tolerance 10⁻¹²), published mass-function, bias and concentration fits, NFW normalization, two-halo limits and cache round trips |
| `test_halo_cache_consistency.py` | HOD parameter updates converge to the same vector in either order |
| `test_hod_cell.py` | Clustering and galaxy–shear magnification terms obey their quadratic and linear bias laws, the common pure-magnification limit, and the low-multipole linear-bias limit |
| `test_halo_ia_cache_consistency.py` | Halo-IA updates and restoration of the disabled model agree bit for bit |
| `test_halo_ia_race.py` | Rebuilding the halo-IA tables gives identical results across ten evaluations |
| `test_halo_ia_accuracy.py` | Table boosts 1–2 and integration levels 1–3 stay within Δχ² 0.02 of boost 3, level 3; disabling halo IA restores the original vector |

The halo and halo-IA repeatability cases also compare independent
processes using one, four and eight OpenMP threads.

Every file except `test_halo.py` runs only with `COCOA_HALO_SLOW=1`;
in `test_halo.py` that variable adds the slow spectrum-table checks.
The slow checks build several models and evaluate the 3x2pt data
vector dozens of times. The frozen checks of `test_halo.py` skip while
`frozen/halo_reference.json` is missing.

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

The frozen configurations, the fiducial accuracy checks, the N-random-models
check, the hybrid-emulator benchmark and the default tier of the FoM
convergence check all use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3x2pt). The high-accuracy side of the accuracy and N-random-models
checks raises them to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax`
50 Mpc⁻¹. The pushed likelihood requests power to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹, which sets the
effective CAMB transfer cutoff.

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

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt).
Here, test 16 runs it on cosmic shear, test 17 on the 3x2pt likelihood
and test 18 on the 2x2pt likelihood. In test 17 the frozen
configuration fixes the one-loop bias amplitudes (`roman_B2_*`) at
zero, so the sweep scores the intrinsic-alignment tables alone on the
wider data vector; in test 18 the TATT tables are scored through
galaxy-galaxy lensing alone.

The roman_real scale-cut masks `--mask` accepts: `frozen` (the
default) keeps the frozen contract's `example1.mask` scale cuts
(1,950 of the 2,115 data points); `ones` keeps every point.

CFASTPT is the reference calculation. The comparison projects both
implementations through the same likelihood, varying intrinsic-alignment
parameters at the fixed comparison cosmologies. Read the reported
distances for each mask and configuration separately. The all-ones
3×2pt covariance has a negative eigenvalue, so that selection cannot give
a covariance-weighted distance. Cosmic shear retains all 1080 entries
under the supplied mask.
[Probe choices and comparison selectors](test_matter_power.py)

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The recorded FFT comparison holds the projection settings fixed and
varies the TATT parameters at 30 common points. Each entry is the largest prediction
distance from CFASTPT over those points, with the frozen mask. The refined
calculation doubles both FAST-PT grid boosts, from 1 to 2.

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

**Mechanism.** NL1 predicts cosmic shear and NL2 predicts the full 3×2pt
data vector at ten common cosmologies. At each point, the same linear
CAMB power, intrinsic alignments, redshift distributions and scale cuts
enter three calculations of the nonlinear matter power.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The squared distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the
survey precision for the selected mask. The feedback comparison includes
both the change of gravity-only prescription and the response to feedback.
These are physical model differences. The checks require finite,
nonnegative distances and verify that activating feedback changes the
predicted data vector. The median and range below cover the ten
cosmologies with the frozen survey mask.

| Probe | Gravity-only HMCode2020, median (range) | HMCode2020 with feedback, median (range) |
| --- | ---: | ---: |
| Cosmic shear | 65 (1.4–1.1×10²) | 3.5×10² (73–4.6×10²) |
| 3×2pt | 2.7×10² (14–8.6×10²) | 7.7×10² (1.9×10²–1.5×10³) |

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
retain $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The `--mask=ones` option repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/roman_real/tests/data_vector/test_matter_power.py \
  --redraw projects/roman_real/tests/data_vector/figures
```

### The EE2 modification tests <a name="ee2_tests"></a>

<a name="ee2_race"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa reuses
the emulator and its trained coefficients across cosmologies. Its C++
implementation interpolates independent redshift, wavenumber and principal
component entries in parallel, with no shared mutable interpolation
accelerator. Bilinear interpolation replaces bicubic interpolation, so
agreement in the final shear prediction must be measured.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py::TestEE2Race::test_x19_ee2_race_ten_in_a_row
```

The check returns to the fiducial after nine other evaluations; fresh
and repeated fit χ² must agree to eight decimal places. The matched
comparison below evaluates the ten shear prediction distances to the
original EE2 build (maximum $`7.2\times10^{-5}`$, target 0.2).

Time just the boost returned to the likelihood on the same 111-redshift
by 1,500-wavenumber grid. Each implementation gets one warm-up followed
by ten changing cosmologies with one BLAS thread. The table gives the
change in mean boost time relative to the original serial implementation.
Negative values mean faster execution. CAMB and the survey projection
are outside this timer.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −85% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays across these thread counts.
The largest difference from the original boost was 0.64% on this grid.
The color below gives the separate shear prediction distance after
projection and application of the survey covariance.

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

Roman checks the actual EMUL2 providers in its two Evaluate and two MCMC
examples. Each model must produce finite predictions, satisfy its theory
requirements using the intended emulator providers and preserve the
requested number of OpenMP threads. Roman has no E1–E4 frozen
emulator-score regressions. E5 measures the full EMUL2–CAMB prediction
distance on the two [joint point samples](#emulator_benchmarks).

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_emul2.py -k test_emul2_runtime_providers
```

For example, the 3×2pt Evaluate run printed the following terminal fields
at two threads:

```text
sigma8_z(0)=0.8283, native OpenMP after build and both evaluations=[2, 2, 2]
```

Read the preceding provider mapping for `emulmps` (matter power),
`emulbaosn` (distances) and `emulrdrag` (sound horizon). The final two
thread counts must equal your configured count. A missing provider,
nonfinite prediction or wrong count fails this wiring check.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, the notebook can query the normalized response
per logarithmic wavenumber of a shear spectrum $C_\ell$ or correlation
$\xi_\pm(\theta)$. Its cumulative response is the fraction of the
*absolute* response up to a chosen wavenumber. These diagnostics describe
a measurement's sensitivity; running them does not remove any survey bins.

**Run the four shear checks.**

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_scale_cut_diagnostics.py
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite Fourier and
  real-space responses and compare individual queries with the matching
  entries from a batch calculation.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses. The EE
  and $\xi_+$ arrays must stay between $-10^{-6}$ and 1.01, allowing
  integration error near the endpoints. For the populated EE entries the
  largest cutoff must give at least the smallest-cutoff result, to
  $10^{-6}$. The Fourier grid includes $\ell=3$ and 10 to exercise the
  low-multipole integration branch.

**Plot the shear responses.** Evaluate the frozen shear model and save the
PNG and its adjacent array file:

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

The default uses 497 log-spaced wavenumbers plus the three test nodes.
The top panels show where each signed response peaks; each curve is
divided by its largest absolute value over the displayed range. The
lower panels show the accumulated fraction of the full absolute response
from low to high wavenumber. For source bins 1 and 2 at 161 arcmin, modes
up to $k=0.2\,h\,\mathrm{Mpc}^{-1}$ contribute 95% of the absolute
$\xi_+$ response and 35% of the $\xi_-$ response. [Saved curves](figures/scale_cut_responses.npz)

**Clustering scale cuts.** The UV-fraction cut splits each lens-bin
spectrum at $`k_{\rm max}/D(z)`$, with $D(z)$ the linear growth normalized
at zero redshift, and projects both parts into angular
bins. It keeps large-angle bins until the high-wavenumber fraction reaches
5%. Run the Limber, FKEM and low-rank SVD projections together:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

Read the residual for $w_{\rm IR}+w_{\rm UV}-w$, the maximum UV fraction
and each lens bin's minimum retained angle. With the cut disabled, the
driver must recover the unfiltered $w(\theta)$, exactly for Limber and
within the test tolerances for the non-Limber engines. Tighter cuts
must produce nested angular bins; the prediction after restoring the original settings
must recover the initial data vector bit for bit.


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

<a name="native_integration"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC line-of-sight integration settings on the focused
   cosmology and nuisance draws.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks).
   Measure how changes to CAMB and native grids affect the prediction,
   first one control at a time and then with all refinements combined.
3. [Validate the accepted complete baseline on 75 saved points](#nmodels_check)
   to measure the combined error away from the fiducial.

At each point increase only the number of integration nodes, holding
CAMB, input power, physical parameters and survey precision fixed.
The focused points set the accuracy needed for MCMC; the tails guide postprocessing.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2x2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3x2pt, each with NLA and with TATT
intrinsic alignments. The configurations retain the stored survey and IA
inputs, use the MCMC CAMB settings (1.05/10/10, HMCode2020 and
$N_{\rm eff}=3.046$), and read the current FKEM cap and exits from each class.

`integration_accuracy` is the global integration-accuracy level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance; raising the level increases the number of
nodes of every radial integral. Level 0 still uses a nonzero number of
nodes:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of one
observable only:

| Observable | Key | Shipped | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 1 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 1 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 1 |

The reference uses level 7, where each of the three rules reaches its
cap of 8192 nodes, so its multipliers of 1 do not mean fewer nodes.
This table describes the focused MCMC check. The broad-tail comparison below
uses level 7 with local multipliers (4, 4, 4) and (8, 8, 8).

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The MCMC settings must give $`\Delta\chi^2<0.2`$ at every focused point.
For each probe, use complete rows from the bounded NLA Fisher draws.
This preserves correlations among the sampled cosmology and nuisance parameters.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

Compare MCMC integration level 0 to level 7 on the *same* full-coordinate
rows. The shear and 3×2pt NLA comparisons vary 25 and 33 parameters
respectively. TATT reuses the same two sets of draws, fixing
`roman_A2_1=0.05`, `roman_A2_2=-1.51541` and `roman_BTA_1=0.05`.
Thus 50 distinct focused draws give 100 probe and alignment evaluations.
The TATT results test this choice of the additional coefficients.

| Focused probe | Largest Δχ², NLA | Largest Δχ², TATT |
| --- | ---: | ---: |
| Cosmic shear | [2.5×10⁻⁴](figures/focused_shear_nla.txt) | [2.5×10⁻⁴](figures/focused_shear_tatt.txt) |
| 3×2pt | [4.6×10⁻⁴](figures/focused_3x2pt_nla.txt) | [4.6×10⁻⁴](figures/focused_3x2pt_tatt.txt) |

100 of 100 focused evaluations meet the MCMC target of 0.2.
Each linked table gives the original Fisher row and measured score.

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check selects ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check). Five maximize
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ across the eight lens bins.
The five remaining draws maximize the alignment redshift slope `roman_A1_2`.
Each row is evaluated for shear, 2×2pt and 3×2pt with NLA and TATT.
A warm-up at the fiducial fills the caches before the ten measurements. Cosmic shear keeps its own fixed ΛCDM background; the two galaxy-probe configurations use CPL.

Seventeen candidates and two level-7 references give 1,140 measured predictions
across the 60 probe/model states. The scan uses cap 225, the Roman radial boost
of 4, and both non-Limber exits off. The nominal reference has local
multipliers (4, 4, 4), or 32,768 nodes per rule; the independent finer check
uses (8, 8, 8), or 65,536 nodes per rule. The level-7 (2, 2, 2) grid moves
by $`\Delta\chi^2=0.219946`$ for joint NLA and 0.222311 for joint TATT at
seed 154 when raised to (4, 4, 4). The (4, 4, 4) to (8, 8, 8) changes are
0.020332 and 0.020551 there, and below 0.2 for every family and point.
[Per-seed reference checks](figures/native_reference_stability.json)

#### Refinement for postprocessing <a name="native_integration_results"></a>

Each upper-panel marker is the **largest error among the ten tested broad-prior
points** for one family, relative to level 7 with local multipliers (4, 4, 4).
A marker above the dashed $`\Delta\chi^2=0.2`$ line means at least one tested
point fails. The gray band marks the **native integration controls selected
for postprocessing**, level 6 with (1, 1, 1). With CAMB and other likelihood
controls fixed, they pass all ten tested points in each of the six families
against both reference grids; the 5% timing-tie rule chooses them among three
passing candidates. This tested sample does not cover every point in the full
prior. The [complete-model cost check](#accuracy_checks) tests these controls
together at a separate broad point.

The selected setting's largest $`\Delta\chi^2`$ is 0.105754 against the
nominal reference and 0.094829 against the finer one. Its summed measured
CosmoLike time is **86.3% lower** than the level-7 (4, 4, 4) reference.
The MCMC baseline remains level 0 with unit local multipliers; its largest
joint error on this stress sample is 1,065. The focused Fisher checks above
assess MCMC settings separately.
[Candidate results](figures/native_integration_selection.txt) ·
[Joint TATT values by seed](figures/native_integration_3x2pt_tatt.txt)

<img src="figures/native_integration_candidates.png" width="900" alt="Roman real: 17 native settings, largest errors across ten broad-prior points and relative native time versus level 7 with local multipliers (4, 4, 4); highlighted level 6 with unit local multipliers">

The lower panel shows each family's percentage change in measured mean
CosmoLike time relative to its level-7 (4, 4, 4) reference. Zero means equal
time; negative values are faster.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa loaded
(`source start_cocoa.sh`). The broad-prior timing comparison requires
eight OpenMP threads and one BLAS thread.

**Step 1:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Check the MCMC settings on the four focused probe and IA combinations.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step 3:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

The check writes the six per-likelihood tables, `native_integration_selection.txt`
and `native_integration_candidates.png` in `projects/roman_real/chains/native_integration`.

**Step 4:** Redraw the broad-prior figure from a saved selection table.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py --redraw-native projects/roman_real/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

Use the MCMC integration settings selected in the [native
check](#native_integration_accuracy). The fiducial tests read the frozen
configuration. They report differences and leave the project settings
unchanged.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC settings and
$`m_1`$ the prediction after changing numerical settings. The single-setting scan uses 3×2pt with NLA. The combined checks
raise all settings together for cosmic shear, 2×2pt and 3×2pt, each
with NLA and TATT. Each check reports the dimensionless prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$ using the same masked survey precision
and the same nuisance parameters in both evaluations. The single-setting scan
reuses that baseline prediction. The all-settings comparison uses the
following values. [Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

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

At the frozen fiducials the NLA and TATT distances respectively are
0.0047 and 0.0047 for shear, 0.016 and 0.016 for 2×2pt, and 0.019 and
0.019 for 3×2pt. The largest single-control displacement is 0.015
when the native table boost changes from 1 to 5.

The `accuracyboost` control refines CosmoLike's nested redshift grid.
`internal_accuracyboost: 1` uses the output grid for the convolution.

Use the activated `Cocoa/` directory and setup in
[Running the tests](#run_tests).

**Step 1:** Print the one-control and combined fiducial comparisons.
The combined checks report finite distances even when they exceed 0.2.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory \
  -k "not nmodels"
```

**Step 2:** Verify the native range check for the integration level.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

Both endpoints of the allowed interval [−126, 126] must succeed. At ±127
a pass requires a nonzero child exit and the message `must be in [-126, 126]`.

#### Complete-model cost diagnostic <a name="accuracy_cost"></a>

**Diagnose a discrepancy at a physical point.** The fiducial scan measures
how far one change moves a baseline prediction. The following comparison
scores each single-control candidate against the same *refined* reference
at a selected prior-tail point.

**Step 1:** Restore four OpenMP threads after the eight-thread timing
test. Keep one BLAS thread and the [platform settings](#run_tests).

```bash
export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4
```

**Step 2:** Check the coordinates and effective controls without model
evaluations.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose --seed 195 --dry-run
```

**Step 3:** Measure the control grid against the high-controls, local ×1
vector and time ten changing points after warm-up. Use a fresh directory.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --seed 195 --output /tmp/roman_real_accuracy_base
```

**Step 4:** Rescore those saved vectors against a high-controls local ×4
reference, check local ×8 independently, and measure the native-selected
setting with ordinary and raised other controls. This reproduces the
published numerical record without rerunning the original control grid.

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

The level-10 local ×4 reference has 32,768 nodes per native rule and changes
by $`\Delta\chi^2=0.000301`$ against local ×8. This broad-tail reference is
separate from the [75-point accuracy baseline](#nmodels_check). The **MCMC
baseline** gives $`\Delta\chi^2=32685`$ at this point. Native L6(1, 1, 1)
with ordinary other controls gives 31921; raising `accuracyboost` alone to 3
still gives 10.15. The **native L6(1, 1, 1) setting with raised other
controls** passes both references at 0.09276 and 0.08250. Its measured full
and CosmoLike times are 40.4% and 84.8% lower than their respective local ×4
reference times. The high-controls local ×1 case also passes, at 0.01088 and
0.01480. Red crosses fail the dual-reference 0.2 rule, blue circles pass,
and the gray reference has zero distance by definition. Each timing mean uses
ten changing cosmology and nuisance points after warm-up at four OpenMP
threads and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz).

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

Use a configured Roman real-space Gaussian likelihood and CAMB model with a YAML
mapping of every sampled parameter at the target. Supply ten additional
rows with distinct cosmologies and nuisance values under that model's
priors. For a runnable CPL example, take the first saved broad draw:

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

Keep the column names and the first ten focused timing rows:

```bash
head -n 11 projects/roman_real/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > /tmp/roman_real_cpl_timing.txt
```

Check the resolved configuration, priors, complete coordinates and candidates:

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_real/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_real_cpl_point.yaml --timing-points /tmp/roman_real_cpl_timing.txt --dry-run
```

Replace `--dry-run` with `--output /tmp/roman_real_cpl_accuracy` to make the
measurements. To check its finer broad-tail reference, reuse the exact input
files with the saved base record:

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_real/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/roman_real_cpl_point.yaml --timing-points /tmp/roman_real_cpl_timing.txt \
  --refine-from /tmp/roman_real_cpl_accuracy \
  --native-selection projects/roman_real/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/roman_real_cpl_accuracy_refined
```

The command verifies the saved input hashes and rechecks the survey's native
choice at this supplied point. For another implemented dark-energy model,
supply its own YAML and both sets of coordinates, and verify convergence of
its refined reference. Stored survey scores and emulator training support
apply only to the physics and parameters for which they were established.

</details>

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
**Carry the fiducial settings into the 75-point check.** The fiducial checks read the
[frozen 3×2pt configuration](../frozen/frozen_config_example2.py) for
example 2. Their output reports distances; it never writes the next
test's settings.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides and set its
   CAMB controls to the accepted values. Use the [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline). A deliberate baseline change also requires the affected
   [fiducial snapshot to be refreshed](#refreeze).
2. The 75-point check resolves that **live** Evaluate YAML with the class
   defaults. Its refined prediction uses the [raised settings table](#accuracy_raised_settings),
   implemented by `HIGH_ACCURACY_LIKELIHOOD` in [the project test settings](../cocoa_test_utils.py)
   and the shared high-accuracy CAMB settings. Keep these aligned with the table.
3. Run the command below. Check its printed MCMC settings for CosmoLike,
   CAMB boost and requested/effective transfer limits (10/10 Mpc⁻¹). The
   reference generator prints the refined controls (50/120 Mpc⁻¹). The
   focused test checks the resolved baseline and refined configurations,
   input coordinates, archive hashes and masked precision. A mismatch
   requires inspecting the changed input before regenerating references.

The combined comparison measures total numerical error at many points;
it cannot identify which control caused a discrepancy.

The input banks contain 50 broad-prior and 25 focused points. All 33
sampled cosmological and nuisance coordinates vary in both banks,
including evolving dark energy. These points are separate from the
25 broad and 25 focused draws per probe used for the emulator comparison.
[50 prior inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare predictions at the MCMC settings with the saved vectors.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k nmodels
```

For a deliberate reference update, use the same environment and
record the accepted settings. The commands below evaluate the separately
saved input rows; they do not redraw or update the input banks. If the
broad reference or saved scores are replaced, the focused input bank
must also identify those new source hashes.

**Refresh the saved vectors**

**Step 1:** Recompute and save the pushed predictions.

```bash
python projects/roman_real/tests/generate_frozen_reference.py --nmodels example2
```

If the broad archive changed, regenerate its MCMC scores before binding the
focused inputs to the new hashes.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory::test_ax99_nmodels
```

**Step 2:** Refresh the refined predictions for the 25 focused inputs.

```bash
python projects/roman_real/tests/generate_frozen_reference.py --nmodels-focused example2
```

#### How the points are drawn <a name="nmodels_draw"></a>

This separate 50-row broad-prior regression retains known failures for
comparison across changes to the numerical implementation. The original
draws used seeds 137–186 and varied cosmological and
nuisance parameters together. The current table keeps the 33 rows
inside $`0.89\leq n_s\leq 1.04`$ and $`\Omega_m<0.475`$. Seeds 187–203
replace the other 17 rows in their original slots. Each seed draws from
the full prior until all joint cuts pass. The priors enforce
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$. Here $`A_s`$ is the
primordial amplitude, $`b_i`$ the linear galaxy bias of lens bin $`i`$,
and "fid" marks the fiducial values in the evaluation YAML.

The independently stored [broad-prior input table](../nmodels_points_example2.npz)
records the coordinates, original and replacement seeds, and the source
archive's Git revision and SHA-256. Regenerating
`tests/frozen/nmodels_example2.npz` computes the pushed predictions
and masked precision for those exact rows. Each test run evaluates the
MCMC predictions at the same coordinates.

For the focused sample, draw cosmology and nuisance parameters jointly
from the local CPL Fisher covariance at the evaluation fiducial. Keep
the first 25 proposals inside the 33-dimensional 95% ellipsoid and
the analysis priors, including all eight lens-bin amplitude cuts.
Seed 137 accepted 25 of the first 37 proposals.
[Focused coordinates, precision and proposal indices](../nmodels_focused_example2.npz)

#### The N-random-models figure <a name="nmodels_figure"></a>

Circles denote broad draws and triangles denote joint Fisher draws. The amplitude axis shows
the largest $A_s b_i^2/(A_s b_i^2)_{\rm fid}$ among the eight lens bins.
The dashed line marks $\Delta\chi^2=0.2$; colors saturate at 1. The upper-middle panel overlays the 68% and 95% marginalized contours
in $\Omega_m$ and $10^9 A_s$. Selection in 33 dimensions allows a point
outside a two-dimensional 95% contour. The upper-right panel shows the
same contours on tighter axes.
[Marginalized CPL contours](../fisher_reference/3x2pt/cpl_accuracy_contours.json)

![Distances for 50 broad and 25 focused Roman real-space 3×2pt predictions](figures/accuracy_nmodels75_example2_seed137.png)

**Redraw without evaluations.** Use the 75 saved scores, the original
coordinates and the CPL contours:

```bash
python projects/roman_real/tests/generate_frozen_reference.py \
  --plot-nmodels example2 --output /tmp/roman_nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

At MCMC integration level 0, **25/25 focused predictions pass**
$\Delta\chi^2<0.2$. The median is $1.9\times10^{-2}$ and the maximum is
$2.1\times10^{-2}$. The separately saved broad bank contains 50 points. Of these
broad draws, 32 pass; their median is 0.10. Seeds 154, 195 and 160 give
the largest distances, $3.6\times10^5$, $3.3\times10^4$ and
$2.1\times10^4$. Seeds 154 and 195 also lie outside the 95% marginal
ellipse in $w_0$ and $w_a$.
[Context for the extreme points](figures/accuracy_nmodels_fisher_context.json)

Each distance compares MCMC and refined CAMB and native settings on the
same 1,950 retained survey bins. The [focused native test](#native_integration_points)
isolates integration at fixed CAMB.
[All 75 distances](figures/accuracy_nmodels75_example2_seed137.txt) ·
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the default-versus-pushed
$\Delta\chi^2$ with each feedback method on; the drift tests (BD) pin
each method's frozen prediction.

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

An accuracy report measures the change under refinement. A drift failure
compares the same feedback method with its own stored prediction.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
change one convention for reading the source and lens redshift
distributions and compare the prediction with the default using
$`\Delta\chi^2`$. The cosmology and nuisance parameters stay fixed.
Restoring the default must recover the original vector bit for bit in
the same process.

| Setting | Roman real space default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

The default reads the z column of the n(z) files as left bin edges, so
each tabulated value sits at the center of its bin. The sample-point
alternative places the value at the recorded redshift, half a bin
width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 3.04\times10^{-3}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 1.57\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 1.2\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 0.864`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Either interpolant change is far below the survey's statistical
precision; the half-bin z-column reading is the one convention that
matters at this precision.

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

This builds four NLA cosmic-shear models at the same frozen fiducial:
the default cubic spline with lower bin edges, the midpoint reading,
linear interpolation and Steffen interpolation. Each panel compares
one source-bin pair with the default prediction. The command writes
`/tmp/roman_photoz/photoz_zmid_dxi.png` and
`/tmp/roman_photoz/photoz_interp_dxi.png`. Without `--output-dir`, it
regenerates the two PNGs beside the script in `tests/data_vector/`.
The prediction vectors are temporary; generating the figures evaluates
the models again.

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

Run the synthetic histogram checks without CAMB:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name identifies the reader convention, reconstruction or
interpolant under study. Changing a choice must update both the sampled
curves and their bin means; restoring it must recover their original
values bit for bit. The pass lines identify the restored convention or
interpolant.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
keep the cosmology, nuisance parameters and CAMB spectra fixed. Change
one projection and measure $`\Delta\chi^2`$ on the retained data rows
using the full covariance. Only the selected probe may change, and
restoring the default must recover the original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance; it is accurate at high multipoles $`\ell`$ and for broad
redshift kernels. For either switch, `1` uses Limber at every
multipole, and `0` uses the non-Limber calculation below the cap
`lmax_nonlimber`: there CosmoLike projects the linear power with
spherical Bessel functions and adds the remaining nonlinear correction
in Limber (the FKEM method).

| Observable | Setting | Roman real space default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `4` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.5` |

Both switches are `0` in this project: the measured Limber errors below
exceed the $`\Delta\chi^2 < 0.2`$ target. At the frozen 3×2pt fiducial,
replacing FKEM with Limber at every multipole gives the following
prediction distances, with one probe changed at a time.

- Galaxy–galaxy lensing gives $`\Delta\chi^2=0.458`$; the test requires
  this value within 5%.
- Galaxy clustering gives $`\Delta\chi^2=8.66`$; the test requires this
  value within 5%.

The tests print the distance of each redshift bin or bin pair; these
omit the cross terms between bins.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

**Low-rank clustering.** At the frozen 3×2pt NLA point, switch from
FKEM (cap 225) to rank-5 SVD (clustering cap 200), then back to FKEM:

```bash
python -m pytest -s -v \
  projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

At the same fiducial, switching clustering from FKEM with cap 225 to
rank-5 SVD with cap 200 gives a prediction distance of
$`\Delta\chi^2=6.9\times10^{-4}`$. Both use a galaxy–shear cap of 225,
radial factor 4, zero early-exit tolerances and CAMB 1.05/10/10.
Only 101 clustering entries change. Switching back to FKEM restores every
entry bit for bit. As a control, setting the shared cap to 200 gives
$`\Delta\chi^2=1.3\times10^{-4}`$ with the same CAMB settings.
The regression tests the configured cap-225 result to 10%.
[Settings and measurements](nonlimber_lowrank_reference.json) ·
[Prediction vectors](nonlimber_lowrank_vectors.npz) ·
[Mask and precision](nonlimber_cap_reference.npz)

The [cap study](#nonlimber_tolerance) identifies prior points with larger
differences from high-cap predictions.

**Does the clustering-engine difference persist with quadratic galaxy bias?**
Free $b_2$ independently in eight lens bins with $-3<b_2<3$, retaining the
existing linear-bias priors and amplitude cuts. At integration level 0,
compare FKEM with SVD ranks 5 and 16 at matching caps of 225, radial boost
4 and both exits off.

All 41 sampled CPL cosmology and nuisance parameters vary together in the
NLA alignment model. Compare
25 broad draws with 25 inside a joint 95% Fisher ellipsoid. This
approximates local curvature about a fiducial with nonzero bias in every
bin. Its derivatives use native boost 2 and integration level 1. Only
clustering changes; the distance uses the full survey precision.

![Clustering-engine distances for eight independent quadratic biases](figures/nonlimber_bias225/bias_comparison.png)

Circles mark broad draws and diamonds mark focused draws. Color gives
FKEM–rank-16 $\Delta\chi^2$. Solid and dashed curves show the 68% and 95%
regions after applying the priors and marginalizing over the other
parameters. Both FKEM–SVD comparisons gave $\Delta\chi^2<0.2$ at all 25
focused points (maximum $2.2\times10^{-4}$) and all 25 broad points
(maximum 0.087). The largest rank-5–rank-16 distance was 0.0023.
The SVD power decomposition floors negative auto-power values; at most
6.9% of the unweighted grid cells were floored in a logged evaluation.
Agreement measures consistency between projections; it cannot establish
absolute accuracy.
[Point coordinates](figures/nonlimber_bias225/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias225/bias_comparison.json) ·
[Settings and floor counts](figures/nonlimber_bias225/manifest.json)

<details><summary>Reproduce the engine comparison</summary>

Use the [activated Cocoa directory](#run_tests).

**Step 1:** Validate the model and priors in a fresh directory.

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

**Which scales contribute at the nonzero quadratic-bias fiducial?**
The Roman real FKEM and rank-16 SVD projections use the same non-Limber
cap 225 and radial boost 4. For each of 513 cuts from 0.015 to
$`4\,h\,\mathrm{Mpc}^{-1}`$, they split clustering power at
$`k_{\rm cut}/D(z)`$ and project both parts into angular correlation.
The panels show the fifth of eight lens bins. The absolute UV fraction is
$`|\mathrm{UV}|/(|\mathrm{IR}|+|\mathrm{UV}|)`$; it is defined separately
for $`C_\ell`$ and $`w(\theta)`$.

![Roman real FKEM and rank-16 SVD clustering power and angular-correlation UV fractions at matched cap 225](figures/nonlimber_bias225/clustering_windows.png)

Across the three curves shown for each observable, the largest FKEM–SVD
fraction difference is 0.10 percentage point for $`w(\theta)`$ and
0.067 percentage point for $`C_\ell`$. Their corresponding 5% crossing
positions differ by at most 0.015% in $`k_{\rm cut}`$ after interpolation
between adjacent grid nodes. At the sampled cut
$`0.199\,h\,\mathrm{Mpc}^{-1}`$, FKEM gives 1.12%, 7.40% and 0.468%
at the plotted 5.5, 34.7 and 87.0 arcmin centers. The angular fractions
can cross 5% repeatedly because the projected UV term changes sign;
one crossing does not define a global cutoff. The
[`TestWggScaleCut`](#scale_cut_diagnostics) checks this same 5% fraction rule
and enforces nested retained angular bins. This fixed-fiducial split does
not establish accuracy across the full prior.
[Arrays for all eight lens bins](figures/nonlimber_bias225/clustering_windows.npz)

Recompute the windows from the activated Cocoa directory in a fresh output
directory, then redraw from the saved arrays without model evaluations.
The numerical command uses `configure_nmodels_threads` to set four OpenMP
threads by default and one BLAS thread:

**Step 1:** Recompute the windows:

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --cap 225 --output /tmp/roman_real_windows225
```

**Step 2:** Redraw from the saved arrays:

```bash
python projects/roman_real/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --cap 225 --output /tmp/roman_real_windows225
```

<a name="nonlimber_grid"></a>

**The Roman radial grid**

The non-Limber engines integrate on a radial grid uniform in $\ln\chi$
whose end is the redshift `nonlimber_zmax` (4.5 in Roman). The code
multiplies the native global boost by `nonlimber_accuracyboost`.
For products above one, it rounds up to a power of two and multiplies
the 511 base grid intervals by that factor. The default boosts of 1
and 4 therefore give 2,045 nodes. The highest source
bin's $n(z)$ ends at $z = 3.99$, at 10% of its peak, right at the core
default grid end. Two numerical effects follow for that bin's pairs:

- the FKEM wavenumber sum starts at $k = (\ell + 1)/\chi(z_{\rm max})$,
  so a grid that ends at $z = 4$ truncates the low-$k$ part of the
  bin's transform;
- the $n(z)$ end falls between radial nodes ($\Delta z = 0.067$ apart
  there at boost 1, 0.017 at boost 4), so the grid sees a kernel that
  differs from the one the Limber quadrature integrates.

The endpoint check measures which entries change as the grid extends.
Cosmic shear must stay unchanged. The [cap and radial study](#nonlimber_tolerance)
compares seeds 154 and 194 at fixed endpoint to isolate the radial sampling.

**Radial endpoint.** The endpoint check isolates radial-grid changes:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector") and rebuilds a table only when its group changes. The test
walks a ladder of sectors in one process: three steps each of
cosmology, intrinsic alignment, source photo-z shifts, lens photo-z
shifts and shear calibration. Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. Returning to the final point after a
step that moves every sector at once must reproduce the stored vector
and $`\chi^2`$. Each shear-calibration step must rescale the
prediction by the analytic factor $`(1+m_i)(1+m_j)`$ to a relative
error of $`10^{-12}`$, where $`m_i`$ and $`m_j`$ are the multiplicative
shear calibrations of source bins $`i`$ and $`j`$. An identical update
must preserve the vector bit for bit.

| 3x2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes, so its steps
exercise the FAST-PT tables that NLA never uses.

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
change settings in an initialized likelihood, as a notebook does
between evaluations, and compare the prediction bit for bit with a
fresh process that saw only the final settings. When a change would
invalidate the loaded data layout, the test instead checks the native
refusal that names the required reinitialization.

The sequences start from the cosmic-shear example (eight source bins)
and the 3x2pt example (eight lens bins), in NLA and TATT. They change
the redshift bin counts, intrinsic alignment, galaxy bias, the linear
or nonlinear power selection and the `antilles-2` baryonic-feedback
scenario. They also rebuild the 2x2pt model and check that a second
model begins from its own settings in the same process. A Roman
sequence replaces two excluded lens–source pairs while keeping the pair
count fixed.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Read each `change` line for the operation and its arguments. For a
supported update, the number of entries and `in-process == fresh` compare
the current vector with an independent process at that setting. A
rejected change passes only when the child exits with an error and the
test finds the required diagnostic. The summary prints that message.


For example, replacing two excluded lens–source pairs while keeping the
pair count fixed gave:

```text
step 1: 960 entries, in-process == fresh
step 2: 960 entries, in-process == fresh
```

To list the exact selectable node IDs without evaluating a model:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/roman_real/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` clears this project's verbose default for discovery.
Copy a printed `file::class::method` after `pytest -s -v`, using the
project path shown above.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The non-Limber $C_\ell$ of $w(\theta)$ (and of $\gamma_t$ where
`adopt_limber_gs: 0`) are computed in blocks of 16 multipoles, and a
lens bin (clustering) or lens-source pair (lensing) whose $C_\ell$
agrees with the Limber $C_\ell$ within a tolerance at the end of a
block takes the Limber values from there: the early exit. The switch
multipole is an integer that moves with the parameters, so a
finite-difference derivative whose stencil straddles a switch sees a
step in the model, which a Fisher matrix reads as information. The
likelihood keys `nonlimber_tolerance_gg` and `nonlimber_tolerance_gs`
set the tolerances, and `0` removes the exit; `accuracyboost` $> 1$
divides a nonzero tolerance in use by $1 + 2\,(\mathrm{boost} - 1)$.
The Fourier data vectors (`C_gg_tomo_ells`, `C_gs_tomo_ells`) never
take the exit.

MCMC sampling and Fisher derivatives use cap 225 with both exits off.
The cap sets the multipole at which the lensing and clustering projections
switch to Limber. On the 50 named Roman 3×2pt prior draws, use the masked
survey precision to compare each prediction with cap 400 and both exits off.
The radial boost is 4, the grid ends at redshift 4.5, the global boost is 1
and integration is at level 0. CAMB uses HMCode2020 with accuracy boost 1.05,
10 transfer samples per log interval, a transfer limit of 10 Mpc⁻¹ and
effective neutrino number 3.046.

| Cap | Both exit tolerances | Largest Δχ² | Points above 0.2 |
| ---: | ---: | ---: | ---: |
| 225 | 0.0001 | 42 | 15 of 50 |
| 225 | 0 | 42 | 15 of 50 |
| 400 | 0.0001 | 0.34 | 1 of 50 |
| 400 | 0 | 0 (reference) | 0 of 50 |

Galaxy–galaxy lensing contributes 42 to seed 154's cap 225 to 400 shift,
compared with 0.011 from clustering and −0.10 from their covariance cross
term. At seed 194, enabling both exits at cap 400 contributes 0.32 from
lensing to a total of 0.34. The corresponding cosmic-shear entries agree
exactly in both comparisons.

**Cap convergence remains unresolved.** At seed 154, raising the cap from
500 to 600 with exits off gives Δχ² of 1.8 at both radial boosts 4 and 8.
At integration level 7 and radial boost 4, the cap 225 to 600 prediction
distance is 53 for seed 154 and 4.2 for seed 194. Both points satisfy the
analysis prior.
[50-model scan](nonlimber_settings_scan.txt) ·
[Cap, radial and integration measurements](nonlimber_cap_reference.json)

**Step 1:** In the activated Cocoa directory, select a fresh output filename
in an existing directory. Use the thread settings in [Running the tests](#run_tests).

```bash
python projects/roman_real/tests/data_vector/nonlimber_settings_scan.py \
  --output /tmp/roman_cap_comparison.txt
```

The script reports a nonzero status if the shipped setting differs from
its timing-ranked selection. Inspect the prediction distances as well
as this status. Cap 400 with zero exits has zero distance to itself by
construction.

<a name="nonlimber_tolerance_tests"></a>

**The measured stencil statistic**

At the frozen 3×2pt NLA fiducial, check that the tolerance setters
reject invalid inputs and restore predictions bit for bit. Enabling an
early exit may change galaxy–shear or clustering. The five-point stencil
test measures the covariance-weighted fourth difference along $w_0$,
$w_a$ and `roman_B1_8`. It compares exit choices and FKEM versus SVD at
matched caps of 150 and 200. Steps are 2.5% of the fiducial magnitude,
or 0.025 at zero.

At this fiducial and cap 225, enabling the core early-exit tolerances
changes the vector by $\Delta\chi^2=0.041691$. Test 3 uses the same
0.1 fiducial guard as the other real-space projects. Production keeps
both exits off; the separate 50-point cap study above tests broader
settings and records its unresolved convergence.

The $w_0$ fourth-difference statistic at step $h=0.025$ is
0.00300, 0.00302 and 0.00305 at caps 150, 200 and 225, with both exits
off. Halving the step gives 0.001095, 0.001099 and 0.001102; at
$h=0.00625$ and cap 225 it is 0.001120. The change with step shows that
the $h=0.025$ statistic includes smooth fourth-order curvature as well
as a smaller numerical contribution. The project bounds this combined
statistic by 0.0035 at the tested step and retains the independent 10%
cap-to-cap hand-off guard. The cap study above compares predictions at
the same physical point; the FoM screen separately propagates selected
derivative-noise estimates through the Fisher matrix.
[Measured stencil values and test verdicts](nonlimber_lowrank_reference.json) ·
[FoM convergence](#fom-convergence)

Run it alone with

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a separate CAMB prediction at 25 broad and 25
focused joint cosmology–nuisance points per probe. Both use the same
$H_0$, HMCode2020 prescription, mask and survey precision. EMUL2 supplies
its own distances, matter power, sound horizon and $\sigma_8$. Differences can arise from the emulated
physics, wavenumber coverage and extrapolation.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also carry the support caps of the EMUL2 examples, and
the test folds them into the same box:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The bounded forecast samples and the focused points respect these
coordinate limits. Other sampled coordinates retain the project priors.
The supplied tables preserve each named row exactly. A coordinate outside
the analysis box triggers an error. The distance record separately flags
emulator support and the CAMB $`\sigma_8`$ window $`[0.6,1.0]`$. The
comparison never replaces a supplied row to improve a score.
The run reuses saved predictions where the point, inputs and settings
match exactly.

### Saved comparison figures <a name="emulator_figures"></a>

Open symbols show the 25 broad joint draws; filled symbols show the
25 focused joint draws. The curves enclose 68% and 95% of the bounded
Gaussian forecast projected onto each pair of axes. Independent scoring
of the saved predictions uses the full precision on the retained survey
rows. All 100 EMUL2–CAMB pairs are finite and inside support.

| Probe and draws | Median Δχ² | Maximum Δχ² | Δχ² < 0.2 | Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.28 | 1.8×10³ | 10 | 17 |
| Shear, focused | 0.051 | 0.29 | 24 | 25 |
| 3×2pt, broad | 8.6 | 5.0×10³ | 0 | 5 |
| 3×2pt, focused | 0.50 | 1.6 | 1 | 22 |

Each count is out of 25. In the focused forecast region, one shear row
and 24 joint rows exceed the 0.2 target. These are full EMUL2–CAMB
differences at identical MCMC settings. The [native
test](#native_integration) changes only the projection quadrature and
passes on all 100 focused evaluations.
[Scores and input hashes](figures/emulator_precision.json)

**Cosmic shear**

![Roman cosmic-shear EMUL2 versus CAMB at joint cosmology and nuisance draws](figures/emulator_precision.png)

<a name="emulator_3x2pt"></a>

**Full 3×2pt**

The optical 3×2pt benchmark also varies all eight lens-bin biases.
Its focused sample includes each bias's correlations with the other
forecast parameters. Use `--probe 3x2pt` to reproduce this comparison.

![Roman 3×2pt EMUL2 versus CAMB at joint cosmology and nuisance draws](figures/emulator_precision_3x2pt.png)

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5 reads the saved `benchmark.yaml` in [fisher_reference/](../fisher_reference/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls.

**Physics guard.** Each benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

The [shear reference](../fisher_reference/reference.json) records the
current HMCode2020 calibration. Each probe has its own stored reference
and tables. Check their physics and point counts before using them for E5.

At the 25 broad and 25 focused joint points, E5 stores both vectors,
the covariance-weighted error and the support flags. Missing CAMB
predictions or an empty comparison fails the test. The project test
uses `--advisory` to report threshold exceedances; the standalone
command can require every point to pass.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_emul2.py -k e5
```

### Running the comparison <a name="emulator_running"></a>

Run from activated Cocoa. The installed emulator weights are the default.
To select another candidate, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`.
The model checkout must contain
`emulmps/w0wa_mead2020/emulator_mead2020.keras` and its `metadata.joblib`.

Use the four OpenMP threads and single BLAS thread from
[Running the tests](#run_tests). Choose one route:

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

For full 3×2pt, add `--probe 3x2pt`. In the serial command also change
the output directory from `emulator_check/shear` to `emulator_check/3x2pt`.
Omit `--advisory` to enforce the standalone threshold of $`\Delta\chi^2 < 1`$.
Use `--limit` to set another threshold. A custom draw uses `--models`
and `--seed`.

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

Redraw the serial run above from its saved points, distances and contours:

```bash
python projects/roman_real/tests/compare_emulator_camb.py --plot-only projects/roman_real/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It measures the full baseline, checks the
selected refined derivatives and draws bounded samples for the contours.
The broad file, `prior_25_joint.txt`, holds full supported prior draws
with CAMB $`\sigma_8\in[0.6,1.0]`$. The focused file,
`focused_25_joint.txt`, holds complete bounded-Fisher rows. Each nominal
E5 comparison reads these immutable tables. The installed
`joint_points.json` identifies the broad seeds, original focused rows,
parameter names and hashes.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher; on Linux, use the `mpirun` options of that section.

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

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step 2:** Check the benchmark physics, fiducial, data mask and priors
before installing candidate contours. Keep the separately saved joint
comparison points and their provenance intact.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the setting in bold in the
[ladder below](#fom_ladder_results):

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` | 4 | 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | off (0, 0) | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50), and it turns the non-Limber early exit off for
every derivative, because a switch multipole that moves with the
parameters puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The full Fisher baseline starts from the MCMC settings for CosmoLike and CAMB.
Every derivative disables both early exits and keeps the non-Limber cap
of 225. All local multipliers stay at 1. The native multipole tables extend to 75,000 for shear and 100,000 for 3×2pt.
CAMB requests a maximum transfer wavenumber of 10 Mpc⁻¹ at every stage.
Its effective limits are 10, 15, 22.5 and 30 Mpc⁻¹ in table order.
[FoM driver](../check_fom_convergence.py) ·
[Non-Limber checks](#nonlimber_tolerance)

### Reading the FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs individually at a 1% tolerance.
The pairs are $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy free, and
$`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The fixed case
removes the dark-energy rows and columns before Fisher inversion.

The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change from the
preceding row across the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear | 3×2pt |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **1** | **2/50** | **1.4×10⁻²%** | **4.3×10⁻²%** |
| 3 | 2 | 3/75 | 1.4×10⁻²% | 7.7×10⁻³% |
| 4 | 3 | 4/100 | 2.9×10⁻³% | 4.1×10⁻⁴% |

Both probes select **native boost 2, integration level 1** for forecasts.
The next two refinements change every estimated FoM by less than 1%.
Both probes keep the radial factor at 4, the cap at 225 and both early
exits off. CAMB's effective transfer limits in row order are 10, 15,
22.5 and 30 Mpc⁻¹.

The refinements cover 11 of 17 numerical shear columns and 15 of 33
numerical 3×2pt columns. Shear also has eight exact calibration
derivatives in the full baseline. The estimates omit smooth derivative
changes and the noise in unmeasured columns. Prior-wide prediction
accuracy is checked separately. [FoM settings and measured columns](../fisher_reference/forecast_accuracy.json)
· [Prior-wide prediction distances](#nmodels_check)

The shear and joint notebook predictions were checked against Cobaya at all five
stencil points for matter density and the source-bin-5 redshift shift.
Across both probes, the largest Δχ² between the centered prediction
changes was 7.0 × 10⁻⁷. Restoring MCMC settings reproduced the
original vectors bit for bit. This check covers those two derivatives.
[Notebook validation record](../fisher_reference/forecast_accuracy.json)

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters after the nuisance parameters are allowed
to vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$, where $`C_{\mathrm{pair}}`$ is the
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
fiducial, so it needs a fiducial at $`w_0=-1`$, $`w_a=0`$: the standard
forecast runs at the Evaluate fiducial and removes the dark-energy rows
and columns before inverting the Fisher matrix. Gaussian prior curvature
enters the Fisher matrix, and prior bounds limit the stencil positions.

**Mechanism.** The test computes every derivative at the default
settings. To estimate numerical noise it takes fourth differences of the
five predictions used for each derivative. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. All steps fit inside the priors.

The sampled dark-energy coordinates are $`w_0`$ and $`w_0+w_a`$.
Their change of variables from $`(w_0,w_a)`$ has unit determinant and
leaves the ellipse area unchanged.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathrm{T}}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair; taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats derivative errors as centered and uncorrelated. At
each setting $`q`$, add the inverse-covariance-weighted noise estimates
from the same selected columns to the diagonal of the full baseline:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. Here the numerator uses the noise estimates at the refined
settings and the denominator uses the same columns at baseline derivative settings.
Only the baseline needs all derivatives. A small ratio change
estimates convergence within this noise model; it does not constrain
smooth shifts or errors in columns left unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

Run the default short global ladder for both probes. The radial boost
stays fixed and all three targets use the same full baseline Fisher
matrix. The shear-only calculation can use exact multiplicative-calibration columns.
The joint calculation also varies the galaxy biases and uses its own Fisher matrix.

With the standard benchmarks, omit `--ladder` to reproduce the
[measured settings](#fom_ladder_results). Use `--probe shear` or
`--probe 3x2pt`. The global boost also refines the radial grid, so
doubling the local radial multiplier further increases its resolution.
The screen selects the first refined setting for which every later
adjacent change stays below 1% for all three targets.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment activated.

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

Each run writes its derivative controls, selected columns and estimates
to `fisher/fom_accuracy.tsv` and the accompanying settings files.

## Appendix <a name="appendix"></a>



## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
Each `frozen_config_*.py` stores a complete resolved Cobaya configuration
and evaluation point. The YAML copies are for inspecting differences
from the live examples.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for [50 prior and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml` | Copies of the two CAMB example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_roman_real.dataset`,
the synthetic vector generated at freeze time
([why](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze. The `_meta` block of
`frozen/reference_chi2.json` records when the current references were
generated.

From the [activated Cocoa directory](#run_tests):

**Step 1:** Rebuild the snapshot.

    python ./projects/roman_real/tests/generate_frozen_reference.py --overwrite

It deletes and rebuilds `frozen/` from the current project, prints one
reference $\chi^2$ per configuration and variant (six values), and
rewrites the manifest, including the halo-model reference. This step does not write the baryonic-feedback
vectors of `test_matter_power.py`, and it keeps the stored vectors of the
[N-random-models check](#nmodels_check). Regenerate the [two reference
archives](#nmodels_running) when their refined settings or input coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step 2:** Write the baryonic-feedback vectors.

    python ./projects/roman_real/tests/generate_frozen_reference.py --baryons

It evaluates each feedback method once, writes its vector and dataset
file under `frozen/data/`, and re-pins the manifest. Review the
printed $\chi^2$ values of both steps before committing: they become
the new references the tests compare against.
> [!NOTE]
> `--halo` rewrites only `frozen/halo_reference.json` and the manifest.
