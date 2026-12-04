# Data-vector and likelihood tests

The Roman checks use the survey mask and covariance to test real-space
cosmic shear, galaxy–galaxy lensing and clustering. Fiducial regression
checks compare against the predictions or fit scores saved in
`tests/frozen/`. Accuracy checks compare model vectors at identical
cosmological and nuisance parameters using $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$.

Cache checks change a setting and compare with a fresh process at that
setting. Repeatability checks exercise identical parameters repeatedly
and across thread counts to expose races in the shared calculation.
[Shared data-vector mechanisms](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)

# Table of contents

1. [Running the tests](#run_tests)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Emulator provider checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Shear refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
    12. [The non-Limber checks](#nonlimber_checks)
    13. [Cache consistency across parameter and setting changes](#cache_ladder)
    14. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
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

**Step :one:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Set four OpenMP threads and one BLAS thread.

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

**Step :three:** Run the data-vector tests.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector
```

Pytest prints each selected test with `-v`; `-s` shows its diagnostic output.
A deliberate input rejection passes only when the expected status and
diagnostic match. Read the named assertion before changing settings or
regenerating a reference.

## The tests <a name="the_tests"></a>

Each configuration compares its fit statistic with the frozen reference and checks that
repeated evaluations agree, for both intrinsic-alignment models (NLA and TATT)
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    roman_A2_1: 0.05
    roman_BTA_1: 0.05
    roman_A2_2: -1.51541

The test modules group related calculations. This project's
configurations and test numbers:

| file | configuration | tests |
|---|---|---|
| `test_examples.py` | cosmic shear | 1-4 |
| `test_examples.py` | 3x2pt | 5-8 |
| `test_examples.py` | 2x2pt (`roman_real.combo_2x2pt`) | 11-14 |
| `test_notebook_interface.py` | direct cosmic-shear notebook interface | 15 |
| `test_matter_power.py` | CFASTPT and FASTPT for shear, 3×2pt and 2×2pt | 16–18 |
| `test_matter_power.py` | nonlinear-power repeatability | 19 |
| `test_halo_ia_race.py` | 3×2pt with halo-model IA and Limber galaxy–galaxy lensing | 20–21 |

Test 15 runs CAMB and the native interface directly at the frozen
cosmic-shear point, as the notebook does. Tests 20–21 enable halo-model
intrinsic alignments (`COCOA_HALO_SLOW=1`). They check ten evaluations in
one process and compare fresh processes using one, four and eight threads.

Run the frozen predictions and repeatability checks:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_examples.py
```

For a separate CAMB-to-notebook-interface evaluation, run:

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

**Step :one:** Choose a halo-model check from the activated Cocoa directory.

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

The cosmic-shear and 3×2pt MCMC baselines both use CAMB
`AccuracyBoost: 1.05`, `k_per_logint: 10` and `kmax: 10` Mpc⁻¹. Both use
HMCode2020 (`mead2020`), one massive neutrino (0.06 eV) and effective neutrino
number 3.046. The full EMUL2 comparison evaluates CAMB at these MCMC
settings. The covariance forecast has its own numerical controls.

The fiducial scan changes one control at a time. The combined fiducial
and 75-point refinements set CAMB `AccuracyBoost: 2`, `k_per_logint: 50` and
`kmax: 50` Mpc⁻¹. A likelihood's matter-power requirement can raise
CAMB's effective upper wavenumber above its configured value.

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

At the MCMC settings the largest Δχ² for the standard and
doubled FASTPT grid boosts were 0.019 and 0.017 for shear, 0.028
and 0.026 for 3×2pt, and 3.2 × 10⁻⁴ and 2.3 × 10⁻⁴ for 2×2pt.

Run the comparison at the default and at the pushed camb/cosmolike
settings from the activated Cocoa directory.

**Step :one:** Evaluate the MCMC settings.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep
```

**Step :two:** Evaluate the pushed settings.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep --high=1
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_halofit_ee2)
At ten common cosmologies, NL1 projects nonlinear matter power into cosmic
shear and NL2 into the full 3×2pt vector. The three prescriptions are
HMCode2020, HMCode2020 with feedback (`logT_AGN = 7.7`), and the
EuclidEmulator2 nonlinear boost. Each HMCode prescription is compared with EE2 using
the same survey mask and precision. Differences between these physical
prescriptions measure sensitivity to the choice of nonlinear model.

Run them on their own:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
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
and repeated fit χ² must agree to eight decimal places. This project
currently measures repeatability only. Its test does not measure the
original-code prediction difference or speedup, so no local timing table
is reported. The [matched comparison](https://github.com/SBU-COSMOLIKE/cocoa_lsst_y1/blob/lowrank_fftlog/tests/data_vector/README.md#ee2_tests)
describes the separate measurement on the LSST Y1 grid.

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

At each point, hold CAMB, the power spectra, the physical parameters and
the survey covariance fixed. Increase only the line-of-sight integration
nodes. Selected prior-tail points test whether postprocessing needs
extra resolution.

The global level selects the base Gauss–Legendre order for each
line-of-sight integral. At level 0, this gives 96 radial nodes per
integration panel for shear, 64 for galaxy–galaxy lensing and 128 for
clustering. At level 7, all three use 8,192 nodes per panel. The local
multiplier scales the chosen order for one observable, rounded up to the
next integer when necessary.

| Applies to | Key | MCMC baseline | Reference |
| --- | --- | ---: | ---: |
| All three projections | `integration_accuracy` | 0 | 7 |
| Cosmic shear | `integration_accuracy_ss` | 1 | 1 |
| Galaxy–galaxy lensing | `integration_accuracy_gs` | 1 | 1 |
| Galaxy clustering | `integration_accuracy_gg` | 1 | 1 |

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

MCMC inference uses a full-covariance limit of Δχ² < 0.2 on 25
focused cosmology and nuisance draws per configuration. A separate set
of 25 broad-prior draws tests how the error grows away from the forecast
region. A bounded Fisher sample approximates that region. It preserves
the parameter correlations of the local forecast.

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

The ten stress-test cosmologies come from the [named 50-row input](../nmodels_points_example2.npz).
Five rows have the largest sampled clustering-amplitude ratios. Five
more have the largest intrinsic-alignment redshift exponents among the
remaining rows. The study applies the corresponding parameters to cosmic
shear, 2×2pt and 3×2pt with NLA and TATT. Cosmic shear keeps its own
fixed ΛCDM background. The two galaxy-probe configurations use CPL.

Nine candidate integration settings and a level-7 reference give 600
predictions across the 60 probe/model states. The scan used cap 225,
the Roman radial boost of 4, and both non-Limber exits off. No candidate
kept all 60 distances below 0.2. At MCMC integration level 0 with unit local
multipliers, the maximum Δχ² was 3.7 × 10² for shear, 0.11 for 2×2pt
and 1.1 × 10³ for 3×2pt. At level 3 the respective maxima were 10,
4.8 × 10⁻⁴ and 34.

#### Shear refinement for postprocessing <a name="native_integration_results"></a>

The largest shear and joint differences occur at
points with large intrinsic-alignment redshift exponents. Raising the
local shear multiplier to 64 still gave Δχ² = 0.31 for the joint vector
at seed 195. Check postprocessing settings at these tail points separately. None of the
tested settings meets the target across this broad sample. The MCMC baseline uses level 0
with unit shear, lensing and clustering multipliers.
[Candidate results](figures/native_integration_selection.txt) ·
[Local shear refinement](native_shear_refinement.json)

![Largest prediction distances for the nine integration settings across six Roman probe and alignment configurations](figures/native_integration_candidates.png)

The lower panel shows the percentage change in mean CosmoLike evaluation time from
each probe and alignment model’s level-7 reference. Zero means equal time and
negative values are faster.

#### Running the native integration check <a name="native_integration_running"></a>

**Step :one:** Run the focused checks using the [four-thread test setup](#run_tests).

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :two:** Set eight OpenMP threads for the separate timing test.
Keep the platform binding and one BLAS thread from [setup](#run_tests).

```bash
export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8
```

**Step :three:** Score all integration candidates at the ten stress points.
With a different thread count the timing test skips.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k TestNativeIntegrationAccuracy
```

The check writes six per-probe tables and `native_integration_selection.txt`
under `projects/roman_real/chains/native_integration/`. Read the maximum
distance for each probe and IA model before interpreting the timing.
No selected row means that each candidate missed the target in at least one
of the 60 comparisons.

**Step :four:** Redraw the broad-prior figure from the selection table in
that folder. The command writes the PNG and PDF beside the table, without
evaluating a model.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py --redraw-native \
  projects/roman_real/chains/native_integration
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
Use the integration settings from the [native check](#native_integration_accuracy)
in the frozen fiducial configuration. Refinements provide comparison
predictions. An accepted change requires an explicit configuration update.

The first scan changes one accuracy control at a time at the 3×2pt NLA fiducial.
The combined checks compare MCMC and refined predictions for cosmic shear, 2×2pt
and 3×2pt with both NLA and TATT intrinsic alignments. At identical
physical parameters they evaluate $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$,
where $`\delta m`$ is the difference between the two masked model vectors.
The numerical target is 0.2. These checks report the distances and require
finite predictions. The combined pushed configuration uses the following
controls.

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

**Step :one:** Print the one-control and combined fiducial comparisons.
The combined checks report finite distances even when they exceed 0.2.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory \
  -k "not nmodels"
```

**Step :two:** Verify the native range check for the integration level.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

Both endpoints of the allowed interval [−126, 126] must succeed. At ±127
a pass requires a nonzero child exit and the message `must be in [-126, 126]`.

**Diagnose a discrepancy at a physical point.** The fiducial scan measures
how far one change moves a baseline prediction. The following comparison
scores each single-control candidate against the same *refined* reference
at a selected prior-tail point.

**Step :one:** Restore four OpenMP threads after the eight-thread timing
test. Keep one BLAS thread and the [platform settings](#run_tests).

```bash
export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4
```

**Step :two:** Check the coordinates and effective controls without model
evaluations.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose --seed 195 --dry-run
```

**Step :three:** Run the comparison in a fresh output directory.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --seed 195 --output /tmp/roman_accuracy_seed195
```

![Accuracy and relative evaluation time at Roman prior draw 195](figures/accuracy_failure_seed195/accuracy_cost.png)

At this broad prior draw the MCMC baseline gives $`\Delta\chi^2=3.3\times10^4`$.
The smallest distance, $`\Delta\chi^2=1.0\times10^1`$ at `accuracyboost: 3`,
still exceeds 0.2. Every individual change therefore shows a red cross.
Use the focused draws to assess MCMC settings. The two timing panels compare
**CAMB + CosmoLike** and **CosmoLike** with their respective refined references
(0%; negative is faster). Each mean uses ten changing cosmology and nuisance
points after warm-up, with four OpenMP threads and one BLAS thread.
[Scores and timings](figures/accuracy_failure_seed195/diagnostic.json) ·
[Prediction vectors](figures/accuracy_failure_seed195/vectors.npz)

**Step :four:** Redraw the panels from the stored scores and timings.

```bash
python projects/roman_real/tests/data_vector/test_accuracy.py diagnose \
  --replot /tmp/roman_accuracy_seed195
```

For a different configured dark-energy model, supply its single-survey
CAMB YAML with `--config`, a YAML mapping of every sampled coordinate with
`--point`, and ten model-specific rows with a column-name header using
`--timing-points`. Run the same command with `--dry-run` before measuring;
the supplied points need to satisfy that model's own priors. A change in
physics also needs its own refined predictions.

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
The [fiducial accuracy checks](#accuracy_checks) read the [frozen
configuration](../frozen/frozen_config_example2.py). Their output does
not write the next test's settings.

1. Put the accepted CosmoLike settings in the [3×2pt likelihood
   class](../../likelihood/combo_3x2pt.yaml). Check the [live Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for overrides and its CAMB controls.
   The MCMC baseline uses level 0, unit local integration multipliers,
   and CAMB 1.05/10/10. Refresh the [affected snapshot](#refreeze) when
   those accepted settings change.
2. The 75-point test builds the live Evaluate model. Its reference uses
   `HIGH_ACCURACY_LIKELIHOOD` in [the test settings](../cocoa_test_utils.py)
   and the shared refined CAMB controls in the [fiducial comparison](#accuracy_checks).
   Check the printed configured/effective transfer limits of 10/10 Mpc⁻¹
   for the baseline and 50/120 Mpc⁻¹ for the reference.
3. Compare at the saved coordinates using the command below. The covariance
   distance tests the combined numerical changes. A failure requires
   a separate one-control scan to identify sensitive settings.

The input banks contain 50 broad-prior and 25 focused points. All 33
sampled cosmological and nuisance coordinates vary in both banks,
including evolving dark energy. These points are separate from the
25 broad and 25 focused draws per probe used for the emulator comparison.
The refined prediction uses native boost 3 and `kmax_boltzmann = 40`,
which requests power to 120 Mpc⁻¹.
[50 prior inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Run from the activated `Cocoa/` directory with the thread settings in
[Running the tests](#run_tests).

**Step :one:** Compare the MCMC predictions with the saved vectors.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints where it wrote the figure and its plotted values.
`COCOA_ACCURACY_NMODELS_FIGURES` can set that directory.

To refresh the pushed reference, use the same environment.

**Refresh the saved vectors**

**Step :one:** Recompute and save the 50 pushed predictions.

```bash
python projects/roman_real/tests/generate_frozen_reference.py --nmodels
```

**Step :two:** Recompute and save the 25 focused reference predictions.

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

Circles show the 50 broad draws; triangles show the 25 focused draws.
The amplitude axis is the largest $`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$
over the eight lens bins. The dashed line marks $\Delta\chi^2=0.2$;
colors saturate at 1. The upper-right panel shows the 68% and 95%
marginal contours in $\Omega_m$ and $10^9 A_s$. The focused draws are
selected in all 33 dimensions; the two-dimensional ellipses show a projection.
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
the accuracy checks compare baseline and refined predictions with each
feedback method active. The Akino SP(k) scan also changes one control at
a time, identifying settings that move the prediction. The drift tests pin
each method's frozen prediction. The BACCOemu point evaluates with
`omegab: 0.049`, inside that emulator's baryon-density training box,
whose floor is above the fiducial `omegab: 0.04`.

**Step :one:** Run the advisory accuracy checks.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step :two:** Run the regression against the saved vectors.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestBaryonDrift
```

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
at the frozen cosmic-shear fiducial the test switches one convention
and restores the default. It checks both the prediction distance and
repeatability. Reading the input redshift column as a bin midpoint
shifts the sample locations and gives Δχ² = 0.86 against the lower-edge
convention. Keeping the lower edges and replacing the cubic spline
gives Δχ² = 1.6 × 10⁻⁴ for linear interpolation and 1.2 × 10⁻⁶ for
Steffen interpolation. Restoring the lower edges and cubic spline
recovers the original prediction bit for bit.

**Check the conventions and restoration.**

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Regenerate both figures.**

```bash
python projects/roman_real/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/roman_photoz
```

The generator evaluates the four NLA shear models and writes the two
PNGs in `/tmp/roman_photoz/`. Without `--output-dir`, they go beside the script. Each panel shows one source-bin pair relative to
the default. Generating the curves requires new predictions.
[Midpoint versus lower edges](photoz_zmid_dxi.png) ·
[Linear and Steffen versus cubic interpolation](photoz_interp_dxi.png)

**Redshift table restoration.** Switch input conventions, histogram
reconstruction and interpolation on synthetic histograms without CAMB:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nz_cache_roundtrip.py
```

The curves and their mean redshifts must update together, and restoring
the original option must recover each value exactly.

### The non-Limber checks <a name="nonlimber_checks"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber)
Galaxy–galaxy lensing and clustering both use the non-Limber projection
below `lmax_nonlimber: 225`. At the frozen fiducial the checks switch
one probe at a time to Limber, measure the masked prediction distance and
verify which entries changed.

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

Run the three projection checks at the frozen 3×2pt fiducial:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber.py \
  -k "TestNonLimberGG or TestNonLimberGGL or TestNonLimberLowrankGG"
```

The projection tests report which bins changed. For the low-rank engine
the 10% tolerance is relative to the saved FKEM–SVD distance. The
endpoint check isolates radial-grid changes:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

### Cache consistency across parameter and setting changes <a name="cache_ladder"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder)
A cache stores intermediate calculations between predictions. Run both
classes to check that an update refreshes the affected results:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py
```

**Parameter changes.** Compare the forward and reversed sequence of
cosmology, intrinsic-alignment, source photo-z and shear calibration
updates for NLA and TATT. Roman uses its sources as the lens sample.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py::TestCacheConsistency
```

Run only the NLA sequence:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

The output names each changed parameter group. Check that the vector
changes as expected, that the shear-calibration step follows its analytic
rescaling, and that returning to a prior state restores both vector and
fit score bit for bit. Independent update orders must agree.

**Setting changes.** Compare in-process reconfiguration with a fresh
native model at the same settings:

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_cache_consistency.py::TestSettingSequences
```

The log names each operation and its arguments. Read the comparison at
each step for exact vector equality. A deliberately unsafe size or
layout change passes only when the child stops with the expected
diagnostic. Roman also swaps the galaxy–shear exclusion list, including
a same-length replacement and a change without an explicit pair recount.

For example, replacing two excluded lens–source pairs while keeping the
pair count fixed gave:

```text
step 1: 960 entries, in-process == fresh
step 2: 960 entries, in-process == fresh
```

List selectable cases without building any models:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/roman_real/tests/data_vector/test_cache_consistency.py
```

Append a printed `::Class::method` to the filename after `pytest -s -v`
to run one case.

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

**Step :one:** In the activated Cocoa directory, select a fresh output filename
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

Nine of the eleven engine and tolerance checks pass. The rank-5 SVD
prediction regression passes. Two checks exceed the empirical absolute
bound of $`2.0\times10^{-3}`$ on the $`w_0`$ stencil. With FKEM and both
early exits off, the measured fourth-difference statistic is
$`3.0\times10^{-3}`$ at both the configured cap of 225 and the comparison
cap of 150, to two significant figures. The bound and the configured cap
stay in force.

This statistic includes the curvature of the prediction over the five
points and numerical variation. The measurement alone cannot separate
their contributions. The cap study instead compares two predictions at
one physical point. The FoM screen propagates selected derivative noise
estimates through the baseline Fisher matrix.
[Measured stencil values and test verdicts](nonlimber_lowrank_reference.json) ·
[FoM convergence](#fom-convergence)

Run it alone with

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** For each probe, evaluate full EMUL2 and CAMB separately
at the same 25 broad and 25 focused cosmology and nuisance points.
Score their predicted vectors with the benchmark mask and covariance.
The [provider checks](#advisory_checks) verify that EMUL2 obtains its
own distances and spectra. The focused draws preserve the correlations
between cosmology, intrinsic alignments and redshift calibration in
that probe's bounded Fisher forecast.
[Comparison driver](../compare_emulator_camb.py) ·
[Shear point provenance](../fisher_reference/joint_points.json) ·
[3×2pt point provenance](../fisher_reference/3x2pt/joint_points.json)

Both routes use `mead2020` with the [analysis priors](#emulator_training_range).
The benchmark has HOD galaxy power and halo intrinsic
alignments disabled. Its prediction therefore does not test the EMUL2
approximation to cold-matter power used by those models.
The two routes retain their own power-spectrum coverage and extrapolation.
The measured distance includes the effects of these choices and of the
background, linear-power and nonlinear-power emulators.

The script uses the shared `shared_test_units/` machinery. It saves
points, vectors, failures and the prediction distance
$\Delta\chi^2=\delta m^T C^{-1}\delta m$ under
a timestamped directory below `chains/matter_emulator_points/`. Here
$`\delta m`$ is the emulator prediction minus the CAMB prediction on the
retained rows and $`C^{-1}`$ the inverse survey covariance, so the
distance is zero when the two predictions agree. The scientific target
is Δχ² below 0.2. Report the broad and focused counts below 0.2,
0.5, 1 and 4 separately. The standalone driver's `--limit` defaults to
1.0. Set `--limit 0.2` to use the scientific target for its exit status.
E5 uses `--advisory` and records threshold exceedances. Missing CAMB
references or a comparison with no finite distances fail the check.

The broad table is generated inside the project prior and EMUL2 support,
with CAMB $`\sigma_8\in[0.6,1.0]`$. Once saved, each row is supplied to
both routes without redrawing.
`--models`, `--seed` and `--limit` change the test size, reproducible seed and
threshold. BLAS stays at one thread. This comparison does not establish
that posterior importance weights have adequate effective sample size;
that must be checked on the chain used for reweighting.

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

Use the same accepted parameters for both prediction routes. Set
`EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR` if the trained HMCode2020
network and its metadata are installed outside the configured paths.
The following commands score all 25 broad and 25 focused rows per probe.
`--advisory` keeps the scores and figures when the target is missed.

**Step :one:** Evaluate cosmic shear in a fresh output folder.

```bash
python projects/roman_real/tests/compare_emulator_camb.py --probe shear --advisory \
  --output /tmp/roman_emulator_shear
```

**Step :two:** Evaluate 3×2pt in a separate folder.

```bash
python projects/roman_real/tests/compare_emulator_camb.py --probe 3x2pt --advisory \
  --output /tmp/roman_emulator_joint
```

Use `--limit 0.2` without `--advisory` for a nonzero exit when the maximum
exceeds the target. Read the focused and broad counts separately.

For MPI, run from the main `Cocoa/` directory with the environment activated.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Run the comparison with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/roman_real/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/compare_emulator_camb.py --mpi --advisory

### Plot a saved comparison <a name="emulator_plot"></a>

Read the completed run's distances and its bounded Fisher contours
without calling CAMB or the emulators. Use the output folder of the
probe you want to redraw.

```bash
python projects/roman_real/tests/compare_emulator_camb.py --plot-only /tmp/roman_emulator_joint
```

Use `/tmp/roman_emulator_shear` for the shear figure.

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

**Step :one:** Compute a candidate reference for one probe.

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

**Step :two:** Check the benchmark physics, fiducial, data mask and priors
before installing candidate contours. Keep the separately saved joint
comparison points and their provenance intact.

## FoM convergence <a name="fom-convergence"></a>

The forecast builds one full Fisher matrix at MCMC integration level 0 and
recalculates selected derivatives at each refinement. Every stage uses
cap 225 and both non-Limber exits off. The angular tables extend to
75,000 for shear and 100,000 for 3×2pt.

### Reading the FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs individually against a 1%
tolerance. The pairs are $`(w_0,w_a)`$ and $`(10^9 A_s,\Omega_m)`$
with dark energy free, and $`(10^9 A_s,\Omega_m)`$ with dark energy fixed
to ΛCDM. The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last
two columns give the largest absolute estimated change from the preceding
row across the three FoMs.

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
$`w_0`$ and $`w_a`$ after the nuisance parameters are marginalized. It is
$`1/\sqrt{\det C_{w_0,w_a}}`$, where $`C_{w_0,w_a}`$ is the 2×2 block of
the forecast parameter covariance, the inverse of the full Fisher matrix.

This CAMB test builds one full local Fisher matrix with the MCMC
accuracy and physical prescription of each benchmark. Gaussian priors add
their inverse variances to the Fisher matrix, and prior bounds limit the
stencil positions. The likelihood samples `w`, which is $`w_0`$, and
`w0pwa`, which is $`w_0+w_a`$. This change of variables has a unit
Jacobian, so it leaves the ellipse area and the FoM unchanged.

**Mechanism.** Each numerical derivative at MCMC accuracy uses a
five-point stencil with predictions at the fiducial value and offsets
$`\pm h`$ and $`\pm 2h`$. To estimate numerical noise the test takes
fourth differences of those five predictions. The step is 2.5% for nonzero
parameter values, shortened at prior boundaries. For a zero-centered
parameter it uses the specified absolute step or one tenth of its
proposal width.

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

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix, and each entry in
$`a_q`$ is a fourth-difference estimate of the noise for one selected
derivative at setting $`q`$, weighted by the inverse data covariance. The FoM
uses the dark-energy block of $`S_q`$. All refinements reevaluate the
same selected derivatives. Their noise estimates use the same selection
at the default and higher settings. The reported estimate evaluates these
small matrices directly, not the first-order formula above: the FoM ratio
of setting $`q`$ to the default is
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$.

Only the default setting needs every derivative; the higher settings
reuse $`F_0`$ and measure the selected $`a_j`$. Both sides of the ratio
use the same selected derivatives, so $`F_0`$ itself need not be
noise-free. This estimates convergence under the diagonal-noise model;
it does not establish the absolute FoM accuracy. Noise in the other
derivatives and smooth shifts of any derivative remain unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

With the standard benchmarks, omit `--ladder` to reproduce the
[measured settings](#fom_ladder_results). Use `--probe shear` or
`--probe 3x2pt`. The global boost also refines the radial grid, so
doubling the local radial multiplier further increases its resolution.
The screen selects the first refined setting for which every later
adjacent change stays below 1% for all three targets.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment activated.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.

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

**Step :two:** Run the check with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_real/tests/check_fom_convergence.py --mpi

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi

The run directory contains `fisher/fom_accuracy.tsv`, the effective
settings and the measured and omitted columns. The TSV reports each
parameter pair separately.

**Step :three:** Repeat the same command with `--probe 3x2pt` and a
separate `--output` directory. The driver writes its estimates to
`fisher/fom_accuracy.tsv` under the output directory.

## Appendix <a name="appendix"></a>



## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
This project's `frozen/` holds:

| `frozen/` entry | holds |
|---|---|
| `frozen_config_*.py` | one module per configuration (cosmic shear, 3x2pt, and 2x2pt): the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the data vectors, covariance, n(z), and masks |
| `reference_chi2.json` | the six reference χ² values: cosmic shear, 3x2pt, and 2x2pt, each with NLA and TATT |
| `halo_reference.json` | the halo-model values `test_halo.py` compares against |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | refined predictions and precision for the [50 broad and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml` | snapshots kept only so a human can diff how the live examples drifted since the freeze |

All TATT variants evaluate against `frozen/data/tatt_roman_real.dataset`,
the synthetic vector generated at freeze time
([why](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze. The `_meta` block of
`frozen/reference_chi2.json` records when the current references were
generated.

We assume users are in the Conda cocoa environment from a previous
`conda activate cocoa` command, that the shell is bash, and that the
current folder is the cocoa main folder `cocoa/Cocoa`.

**Step :one:** activate the private Python environment by sourcing
the script `start_cocoa.sh`

    source start_cocoa.sh

**Step :two:** rebuild the snapshot

    python ./projects/roman_real/tests/generate_frozen_reference.py --overwrite

**Step :three:** add the feedback vectors of the drift tests

    python ./projects/roman_real/tests/generate_frozen_reference.py --baryons

The first command deletes and rebuilds `frozen/` from the current
project, including the halo-model values of `test_halo.py`, prints the
six new reference $\chi^2$ values, and rewrites the manifest. It does not
write the per-method feedback vectors of `test_matter_power.py`; the second
command adds them and rewrites the manifest again. Both preserve the
[N-random-models references](#nmodels_check). Refresh the [two vector
archives](#nmodels_running) when the input points or refined settings change. E5 reads its own
point tables under `tests/fisher_reference/`. Review the printed
$\chi^2$ values against the old references before committing: they define
what every later test run compares against.

> [!NOTE]
> `--halo`: rewrite only `frozen/halo_reference.json` in an existing
> snapshot, and the manifest with it.
