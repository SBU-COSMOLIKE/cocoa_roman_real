# Unit tests for the likelihoods

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory; the paths below are relative to
it.

These tests catch two kinds of silent breakage: a $\chi^2$ that drifted
because code or data changed by accident, and a race condition (a bug
where evaluating several points in a row corrupts a later result
through leftover internal state or colliding OpenMP threads).

Fiducial checks build each model in a worker subprocess. In this project
both examples share one data set, so the isolation is preventive: it
keeps the tests immune to the process abort that different data-set
dimensions trigger inside cosmolike, and every project keeps one
architecture. The commands below stay the same.

The mechanism of every shared check family - the frozen-reference and
race contract, the zero-baseline construction, the sweeps and their
`--high`/`--mask` options, the accuracy settings and their meanings -
is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what roman_real runs and what
it measured.

# Table of contents

1. [Running the tests](#run_tests)
2. [The tests](#the_tests)
    1. [Unnumbered checks](#unnumbered_checks)
    2. [CAMB settings of the checks](#camb_baseline)
    3. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
    4. [The Halofit vs EE2 checks](#halofit_ee2)
    5. [The EE2 race test](#ee2_race)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Accuracy checks](#accuracy_checks)
    8. [N-random-models accuracy check](#nmodels_check)
        1. [Measured N-random-models results](#nmodels_results)
        2. [Running the N-random-models check](#nmodels_running)
    9. [Baryonic feedback checks](#baryon_checks)
    10. [The photo-z convention checks](#photoz_conventions)
    11. [The non-Limber checks](#nonlimber_checks)
    12. [The sector-ladder cache check](#cache_ladder)
    13. [The halo-model checks](#halo_checks)
    14. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
        1. [The tests and the measured stencil noise](#nonlimber_tolerance_tests)
    15. [The non-Limber radial grid](#nonlimber_grid)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Full 3×2pt](#emulator_3x2pt)
    4. [Running E5 and the MPI comparison](#emulator_running)
    5. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [Measured FoM changes along the ladder](#fom_ladder_results)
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

**Step :three:** Run the data-vector tests.

```bash
python -m pytest -s projects/roman_real/tests/data_vector
```

For unittest discovery, use this alternative.

```bash
python -m unittest discover -s projects/roman_real/tests/data_vector -v
```


## The tests <a name="the_tests"></a>

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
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
| `test_notebook_interface.py` | the notebook-style direct interface (EXAMPLE_EVALUATE1.ipynb's call sequence: its own CAMB run, `set_cosmology`, `compute_data_vector_masked`, no cobaya) on the frozen cosmic-shear dataset and point | 15 |
| `test_matter_power.py` | the sweep: shear; 3x2pt (`roman_real.combo_3x2pt`); 2x2pt (`roman_real.combo_2x2pt`) | 16, 17, 18 |
| `test_matter_power.py` | race | 19 |
| `test_halo_ia_race.py` | 3x2pt with Limber ggl; halo-model IA (`include_halo_IA: 1`, Fortuna et al. 2021); only with `COCOA_HALO_SLOW=1` | 20: ten same-model evaluations bitwise; 21: fresh processes at 1, 4, 8 threads bitwise |

Tests 9 and 10 are not used: the numbering follows the shared
convention, where they are the frozen FAST-PT reference checks
this project does not ship.

Test 15 exists because a changed interface binding (init_IA growing
`ia_code`) or a grid rejected by the C layer breaks every notebook
while the yaml pipeline keeps passing.

### Unnumbered checks <a name="unnumbered_checks"></a>

A quick unnumbered check guards the setup rather than a number:
`TestAccuracyBoundaries` in `test_accuracy.py` runs the native initializer
with valid and invalid `integration_accuracy` levels, in a separate
process each, and checks the exit status and the error text: levels in
[-126, 126] run, levels outside stop with the documented error.

Further unnumbered checks run with the same command:

- `test_cache_consistency.py`
  ([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences))
  changes one kind of setting at a time in one process, as a notebook
  does between evaluations, and compares each result bit for bit with a
  fresh process that saw only the final settings. A change the loaded
  data layout cannot follow must stop with an error that names the
  required reinitialization.
- `test_nz_cache_roundtrip.py` switches, on synthetic histograms and
  without evaluating cosmology, how the n(z) tables are read (left bin
  edges or sample points), how they are reconstructed (midpoint curve or
  histogram plus Akima interpolation) and their preparation settings.
  Each switch must take effect at the next query, moving the curves and
  the mean redshifts of the bins together, and restoring the original
  choice must restore every value bit for bit. These checks are shared
  core code, identical in every project.
- `test_nonlimber.py` evaluates the frozen 3x2pt fiducial (NLA)
  with the FKEM non-Limber clustering engine
  (`nonlimber_lowrank_gg: 0`), the low-rank SVD engine (`1`) and FKEM
  again. Only the clustering entries may change, the return to FKEM must
  reproduce the first vector bit for bit, and the Δχ² between the
  engines must match the value measured for this project to 10%.
- `test_nonlimber.py` checks the UV-fraction scale cut of w(θ)
  (arXiv:2603.13031) on the frozen 3x2pt fiducial. The cut splits each
  clustering spectrum into the part sourced by modes below
  $k_{\rm max}/D(z)$ and the rest, and keeps an angular bin while the
  second part stays below 5% of the total. On the Limber, FKEM and
  low-rank projections the test checks that the scale-cut code with the
  cut off reproduces w(θ) (bit for bit with Limber, within a stated
  tolerance otherwise), that the two parts add up to w(θ), that the kept
  angular bins shrink in a nested way as $k_{\rm max}$ decreases, and
  that the next ordinary evaluation gives the earlier data vector bit for
  bit.

### CAMB settings of the checks <a name="camb_baseline"></a>

The frozen configurations, the accuracy checks A0-A6, the two
hybrid-emulator benchmarks and the default tier of the FoM convergence
check use the CAMB settings of the examples (`EXAMPLE_EVALUATE1.yaml`
for cosmic shear, `EXAMPLE_EVALUATE2.yaml` for 3x2pt). The
[N-random-models check](#nmodels_check) reads `EXAMPLE_EVALUATE2.yaml`
with its CAMB settings unchanged (the 3x2pt column).
The high-accuracy side of the accuracy and N-random-models checks raises
both to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax` 50 Mpc⁻¹.

| Setting | Cosmic shear | 3x2pt and 2x2pt |
| --- | ---: | ---: |
| `AccuracyBoost` | 1.05 | 1.1 |
| `k_per_logint` | 15 | 15 |
| `kmax` (Mpc⁻¹) | 7.5 | 10 |

### The CFASTPT vs FASTPT comparison (`test_matter_power.py`, tests 16-18) <a name="cfastpt_fastpt"></a>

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

> [!NOTE]
> Without upsampling (one shared 1,100-point grid, the first row of
> the table below), the difference reaches $\Delta\chi^2 = 2248$
> across the prior.

| output table (points) | internal grid (points) | max Δχ² | Runtime / first row |
|---|---|---|---|
| 1,100 | 1,100 (shared) | 2248 | 1.00 |
| 128,900 | 1,100 | 0.187 | 1.00 |
| 1,024,900 (`accuracyboost: 1`, the default) | 1,100 (the default) | 0.0194 | 1.25 |
| 2,048,900 (`accuracyboost: 2`) | 1,300 (`internal_accuracyboost: 2`) | 0.0171 | 1.50 |

Runtime ratios use the first row of this table as the baseline, with the
same timed scope and machine. They compare sampling costs within this
project; absolute runtimes depend on the machine.

![The 30 comparison points, colored by the per-point difference](cfastpt_vs_fastpt_points.png)

Measured values:

- Test 17 (3x2pt): max $\Delta\chi^2 = 0.027$ at the defaults,
  $0.010$ at the pushed camb/cosmolike settings.
- Test 18 (2x2pt): $0.00031$ and $0.00015$, the mildest of the
  three, with the TATT tables entering through galaxy-galaxy
  lensing alone.
- `--mask=ones` (no scale cuts, all 2,115 points weighted): cosmic
  shear repeats its frozen-mask numbers digit for digit - the
  frozen `example1.mask` keeps all 1,080 cosmic-shear points, so
  the two masks agree on that section - and measures max
  $\Delta\chi^2 = 0.0076$ at the pushed settings; 2x2pt measures
  $0.0012$ at the defaults and $0.00057$ pushed.

> [!Warning]
> The 3x2pt sweep does not run under `--mask=ones`: cosmolike stops
> at `IP::set_inv_cov: masked cov not positive definite`. The shipped covariance is positive definite only under
> the frozen scale cuts - on the full 2,115-point vector its
> smallest eigenvalue is negative - so there is no all-ones 3x2pt
> measurement.

> [!NOTE]
> The fastpt defaults hold this accuracy on their own; raising the
> boosts is a convergence test, not a need. cfastpt (`IA_code: 0`)
> remains the reference implementation.

Run the comparison at the default and at the pushed camb/cosmolike
settings (the full comparison is both invocations):

```bash
python -m pytest projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep
```

```bash
python -m pytest projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestCfastptVsFastptSweep --high=1
```


### The Halofit vs EE2 checks (`test_matter_power.py`, NL1-NL2) <a name="halofit_ee2"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_halofit_ee2):
NL1 evaluates the cosmic-shear data vector and NL2 the 3x2pt one, each
with both nonlinear-power sources at the ten shared cosmologies
(halofit, `non_linear_emul: 2`, is the frozen contract's setting).
Measured with the frozen mask (the figure below):

- NL1 (cosmic shear): per-cosmology $\Delta\chi^2$ between 5.4 and
  253.7 (median 27.7), largest at the high-omegam draws; repeats
  its frozen-mask numbers digit for digit under `--mask=ones` - the
  frozen `example1.mask` keeps all 1,080 cosmic-shear points, so
  the two masks agree on that section.
- NL2 (3x2pt): between 65.1 and 743.3 (median 150.1); does not run
  under `--mask=ones` - cosmolike stops at
  `IP::set_inv_cov: masked cov not positive definite`, the all-ones
  covariance limitation the Warning above records for the 3x2pt
  CFASTPT sweep.
- At these ten cosmologies the two nonlinear-P(k) sources are not
  interchangeable at this project's precision, even under the
  frozen scale cuts.

![The ten cosmologies, colored by the Halofit-vs-EE2 difference](halofit_vs_ee2_points.png)

Run them on their own:

```bash
python -m pytest projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```


### The EE2 race test (`test_matter_power.py`, test 19) <a name="ee2_race"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2):
test 19 is the race check with EE2 sourcing the nonlinear $P(k)$
(`non_linear_emul: 1`). The modification gate that compiles the
pre-modification build at test time runs as test 18 of the lsst_y1
project (its `tests/test_matter_power.py`); the emulator build is
project-independent, so that comparison is not repeated here.
Measured values:

- Test 19: the fresh and 10th-in-a-row fiducial agree to all eight
  printed decimals.
- The modified build against the pre-modification one, at ten
  cosmologies on this project's cosmic shear under its frozen mask:
  max $\Delta\chi^2 = 7.2\times10^{-5}$, max fractional data-vector
  difference $3.9\times10^{-5}$.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

The scale-cut diagnostics of arXiv:2011.06469 — the logarithmic slopes
dlnC_ss/dlnk and dlnxi_pm/dlnk, and the response functions rf_C_ss and
rf_xi — are
notebook-facing functions with no role in the likelihood, so this
test is their only automated coverage. It checks, in one process on
the frozen TATT cosmic-shear fiducial, that every scalar and array
overload returns finite values, that the scalar overloads agree with
the matching array entries (they share the batch engines), and that
the response functions behave as normalized cumulative fractions.

The checked multipoles include $`\ell = 3`$ and 10. At $`\ell \le 20`$ an
exact scalar evaluation would underflow $`k`$ to zero in the
normalization integrand, where the C layer exits and takes a Jupyter
kernel with it; the test requires finite values there.

### Accuracy checks (`test_accuracy.py`, A1-A6) <a name="accuracy_checks"></a>

[Mechanism, setting meanings and cost order](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy):
the scan changes one accuracy parameter at a time on the 3x2pt NLA
configuration (each parameter's $\Delta\chi^2$ prints as a `KNOB`
line, the label the test output uses; the scan also stresses
`accuracyboost: 5` on its own); checks A1-A6 then re-evaluate cosmic
shear, 3x2pt, and 2x2pt, with NLA and TATT, with every setting raised
at once. This project's pushed values:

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

The nested z-grid construction `accuracyboost` refines is commented in
`likelihood/_cosmolike_prototype_base.py`. The likelihood yamls set
`internal_accuracyboost: 1`, which keeps the convolution grid equal to
the output table: the exact single-grid path. Coarser grids also hold:
the lsst_y1 scan of this setting measured
$`\Delta^T C^{-1} \Delta \le 10^{-9}`$ against the single-grid path
down to `internal_accuracyboost: 0.27`.

Use the activated `Cocoa/` directory and setup in
[Running the tests](#run_tests).

**Step :one:** Choose which tests to run.

**Accuracy checks only**

```bash
python -m pytest -s projects/roman_real/tests/data_vector/test_accuracy.py
```

**Other project tests**

```bash
python -m pytest -s projects/roman_real/tests \
  --ignore projects/roman_real/tests/data_vector/test_accuracy.py
```

### N-random-models accuracy check <a name="nmodels_check"></a>

[**Mechanism**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels).
Use Roman real-space 3×2pt as `EXAMPLE_EVALUATE2.yaml` runs it in
its samplers (IA modeling: NLA), with its priors.
Draw 50 points over the sampled cosmological and
nuisance parameters, starting model $`m`$ at seed $`137+m`$ with $`m=0`$
for the first model. A draw that fails a joint prior cut is replaced
using the same seed's random stream. The priors enforce
$`w_0+w_a<-0.4`$ and $`\Omega_b h^2<0.035`$.
The joint `amplitude_cut` also requires
$`\max_i[A_s b_i^2/(A_s b_i^2)_{\rm fid}]\leq 8`$. Here $`A_s`$ is the
primordial amplitude, $`b_i`$ the linear galaxy bias of lens bin $`i`$,
and "fid" marks the fiducial values in the evaluation YAML.

Compare each ordinary prediction (default settings) with the saved
pushed prediction at the same point, computed with all the
[combined refinements](#accuracy_checks) switched on. Δχ² is the
quadratic distance between the two predicted vectors on the retained
rows of the survey mask, weighted by the inverse survey covariance; it
is zero when they agree. The measured Δχ² values are reported against
the advisory target of 0.2.

The ordinary prediction keeps the CAMB settings of the evaluation YAML,
as its samplers run them:

| Ordinary CAMB control | Value |
| --- | ---: |
| `AccuracyBoost` | 1.1 |
| `k_per_logint` | 15 |
| Requested `kmax` (Mpc⁻¹) | 10 |

The effective ordinary cutoff is 10 Mpc⁻¹.
The pushed model takes each numerical CAMB control as the larger of the
example's value and the pushed one, so it never lowers a control. It
requests `kmax: 50` Mpc⁻¹ in CAMB and reaches 120 Mpc⁻¹ because
CosmoLike requests power to `kmax_boltzmann × accuracyboost`.

`tests/frozen/nmodels_example2.npz` stores the accepted points, the
pushed predictions and the masked precision. Each test run evaluates
the ordinary predictions and reads that saved file.

#### Measured N-random-models results <a name="nmodels_results"></a>

> [!NOTE]
> Pending (regeneration): the counts and the figure below were measured
> with the earlier ordinary side (NLA with CAMB `AccuracyBoost: 1.05`,
> `k_per_logint: 10` and `kmax: 10`), not with the example as its samplers
> run it.

Of the 50 predictions, 30 met the target. The median Δχ² was 0.13 and
the largest was 3.4×10⁵ at seed 154.

![Roman real-space NLA 3×2pt prediction distance at 50 prior draws](figures/accuracy_nmodels_example2_seed137.png)

The plot relates Δχ² to the matter density and the clustering-amplitude
ratio above. The dashed line marks Δχ² = 0.2, and the color scale
saturates at Δχ² = 1.
[Plotted values](figures/accuracy_nmodels_example2_seed137.txt)

The upper-right panel shows the same points in Ωm–10⁹Aₛ. The solid and
dashed lines show the saved approximate 68% and 95% Fisher contours,
respectively. [Saved 3×2pt NLA contours](../fisher_reference/3x2pt/contours.json)

#### Running the N-random-models check <a name="nmodels_running"></a>

Run from the activated `Cocoa/` directory with the thread settings in
[Running the tests](#run_tests).

**Compare with the saved vectors**

**Step :one:** Compare the ordinary predictions with the saved vectors.

```bash
python -m pytest -s projects/roman_real/tests/data_vector/test_accuracy.py -k nmodels
```

The run prints where it wrote the figure and its plotted values.
`COCOA_ACCURACY_NMODELS_FIGURES` can set that directory.

To refresh the pushed reference, use the same environment.

**Refresh the saved vectors**

**Step :one:** Recompute and save the 50 pushed predictions.

```bash
python projects/roman_real/tests/generate_frozen_reference.py --nmodels
```

### Baryonic feedback checks (BF0–BF7 and BD1–BD7) <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the default-versus-pushed
$\Delta\chi^2$ with each feedback method on; check BF0 also runs the
one-setting-at-a-time scan with the Akino SP(k) feedback on, so a
large delta names the setting causing it. The drift tests (BD) pin
each method's frozen prediction. The BACCOemu point evaluates with
`omegab: 0.049`, inside that emulator's baryon-density training box,
whose floor sits exactly above the fiducial `omegab: 0.04`. Run them
with

```bash
python -m pytest projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

```bash
python -m pytest projects/roman_real/tests/data_vector/test_matter_power.py \
  -k TestBaryonDrift
```


### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
the frozen cosmic-shear fiducial under the default, each alternative
convention, and the default again. Measured values:

- default: $\chi^2 = 0.033706$ (the frozen reference exactly).
- linear: $\Delta\chi^2 = 1.6\times10^{-4}$; Steffen:
  $\Delta\chi^2 = 1.3\times10^{-6}$. Either interpolant change is far below
  the survey's statistical precision.
- Z_MID: $\Delta\chi^2 = 0.94$ - the half-bin z-column reading
  is the one photo-z convention that matters at this precision.

The figures below are regenerated by
`generate_photoz_convention_figure.py`:

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

### The non-Limber checks (`test_nonlimber.py`) <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
`adopt_limber_gs` and `adopt_limber_gg` are both `0` (non-Limber
below the cap `lmax_nonlimber: 200`) in this project, because the
measured differences below are too large to absorb.

Galaxy-galaxy lensing (the test pins $\Delta\chi^2 = 0.4582$ to 5%):

- $\Delta\chi^2 = 0.46$ for the 3x2pt data vector.
- The pairs with lens bin = source bin carry it:
  (3,3), (4,4), (2,2), (5,5), (1,1), (6,6) with 0.16, 0.16, 0.15,
  0.14, 0.10, 0.09.

The galaxy-galaxy lensing default is the exact projection: the
measured $\Delta\chi^2$ is too large to absorb. The shipped data vector
was generated with the non-Limber default and the stored references
under `frozen/` were made from it.

Galaxy clustering (the test pins $\Delta\chi^2 = 8.664$ to 5%):

- $\Delta\chi^2 = 8.66$ for the 3x2pt data vector, against 0.46 for
  the same comparison in galaxy-galaxy lensing.
- The largest contributions are lens bins 5, 6,
  4, 3 with 2.17, 2.09, 1.74, 1.19 (each bin's block alone).

### The sector-ladder cache check (`test_cache_consistency.py`) <a name="cache_ladder"></a>

The deterministic mixed-update ladder and its bitwise assertions are
described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder).
In this project the ladder takes three cosmology-only steps, then
IA-only, source-photo-z and shear-calibration steps - the lenses are
the source sample, so there is no separate lens-photo-z rung - and
both intrinsic-alignment models run.

### The halo-model checks (`test_halo*.py`, `test_hod_cell.py`) <a name="halo_checks"></a>

These checks cover cosmolike's halo model: the halo mass function and
bias, concentrations and NFW profiles, the HOD galaxy power that the
likelihood key `include_HOD_GX: 1` selects, and the halo-model
intrinsic alignment of Fortuna et al. (2021) that `include_halo_IA: 1`
selects. Both keys default to 0, so the reference tests above never
reach this code.

| file | what it checks |
|---|---|
| `test_halo.py` | halo-model quantities at fixed points against `frozen/halo_reference.json` (relative tolerance 10⁻¹²); published fits and limits (Tinker et al. 2010 mass function and bias, Bhattacharya et al. 2013 concentrations, NFW normalization, two-halo limits); bitwise cache round trips; bitwise repeatability with 1, 4 and 8 OpenMP threads |
| `test_halo_cache_consistency.py` | the sector-ladder cache check, extended to the HOD parameters, on the HOD 3x2pt data vector |
| `test_hod_cell.py` | the HOD galaxy clustering spectrum and galaxy–galaxy lensing spectrum: exactly quadratic and linear in the magnification bias, a pure-magnification term equal to that of the standard calculation, a bitwise return to the standard spectra when `include_HOD_GX` goes back to 0, and the linear-bias limit at the lowest multipole |
| `test_halo_ia_cache_consistency.py` | the sector-ladder cache check on the halo-model intrinsic-alignment parameters, and a bitwise round trip of `include_halo_IA` |
| `test_halo_ia_race.py` | tests 20-21, race condition (OpenMP threading) with the halo-model intrinsic alignment: ten evaluations in a row with its tables refilled, and 1, 4 and 8 OpenMP threads, every result bitwise identical |
| `test_halo_ia_accuracy.py` | numerical convergence of the halo-model intrinsic-alignment contribution: `accuracyboost: 1` and 2 and `integration_accuracy: 1`, 2 and 3 each within Δχ² = 0.02 of a reference at `accuracyboost: 3` and `integration_accuracy: 3`; a data vector bitwise unchanged while `include_halo_IA` is 0 |

Every file except `test_halo.py` runs only with `COCOA_HALO_SLOW=1`;
in `test_halo.py` that variable adds the slow spectrum-table checks.
The slow checks build several models and evaluate the 3x2pt data
vector dozens of times. The frozen checks of `test_halo.py` skip while
`frozen/halo_reference.json` is missing.

Run the fast halo-model checks, then every halo-model check, the slow
ones included:

    python -m pytest ./projects/roman_real/tests/data_vector/test_halo.py
    COCOA_HALO_SLOW=1 python -m pytest ./projects/roman_real/tests/data_vector/test_halo*.py ./projects/roman_real/tests/data_vector/test_hod_cell.py

### The non-Limber early-exit tolerance checks (`test_nonlimber.py`) <a name="nonlimber_tolerance"></a>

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

This project ships both keys at `0.0`: production and Fisher
derivatives run without the early exit. At the core default tolerances
(0.002 for clustering, 0.01 for lensing) the exit moves the data
vector, relative to tolerance 0 at the same accuracy, by $\Delta\chi^2$
up to 16.0 over 30 models drawn across the examples' prior box with
the amplitude cut and up to 0.316 over 5 held models, almost all in
$\gamma_t$; removing it costs 5-7% of cosmolike's time per evaluation.

The production cap is `lmax_nonlimber: 200`, judged on 25 of those
drawn models ($\Omega_m$ in $[0.2, 0.5]$, $w_0 + w_a$ in
$[-3, -0.01]$; seed base 137) and the 5 held ones, which keep
$\Omega_m$, $A_s$ and the lens biases at the fiducial. The examples'
amplitude cut keeps the ratio $(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8$
in every sampled lens bin $i$, with $A_s$ the primordial amplitude and
$b_i$ the bin's linear galaxy bias (`roman_B1_i`): the galaxy power of
a bin scales as $A_s b_i^2$, so a fixed relative numerical error grows
with that ratio against the fiducial covariance.

Cap 150 differs from cap 200 by $\Delta\chi^2$ up to 47.9 over the
drawn models (9 of 25 at or above 0.2, almost all in $\gamma_t$) and
up to 0.377 over the held models (1 of 5). The drawn models above 0.2
sit at the edges of the $[-5, 5]$ NLA priors (the worst at
$10^9 A_s = 4.14$ with the IA amplitude at 5.0 and the redshift power
at 4.09) and are accepted there: the galaxy-shear intrinsic-alignment
(GI) term carries a Limber error 2 to 3 times the clustering one,
because the intrinsic shear follows the tidal field, and it grows with
the IA amplitudes while the covariance stays fiducial. The higher cap
costs 12% of cosmolike's time per evaluation (128 to 143 ms at 4
OpenMP threads).

#### The tests and the measured stencil noise <a name="nonlimber_tolerance_tests"></a>

`test_nonlimber.py` builds the `example2` (3x2pt, NLA) model
once and runs the shared checks of `nonlimber_tolerance_suite`
(`cosmolike_core/shared_test_units/suites.py`): the frozen $\chi^2$, the
documented defaults and a bit-for-bit tolerance round trip (tests 1-2);
the early exit at the core defaults moves only $\gamma_t$ and
$w(\theta)$, and by a bounded $\delta^T C^{-1} \delta$ (test 3); the
stencil noise of the $w_0$, $w_a$ and `roman_B1_8` derivative columns
with and without the early exit (test 4); the FKEM hand-off at the caps
`lmax_nonlimber` = 150 and 200 (test 5: a step at the hand-off would
raise the noise at the lower cap, where the FKEM-Limber difference is
largest); the low-rank (SVD) engine next to FKEM at caps 150 and 200,
with the galaxy-shear cap matched between the engines in each pair
(test 6); that a negative or nonfinite tolerance is refused (test 7);
the accuracy-boost scaling of the tolerances in use (test 8); and that
the production state returns bit for bit (test 9). The noise is
$\sigma$ of `get_stencil_noise`
(`cosmolike_notebook_utils/fisher.py`): the whitened fourth difference
of five evaluations spaced $h = 0.025$ apart, in $\sqrt{\chi^2}$ units,
the jitter one evaluation adds to a derivative column.

Measured with 4 OpenMP threads, $\sigma$ in $\sqrt{\chi^2}$ units:

| stencil noise σ | w₀ | wₐ | `roman_B1_8` |
|---|---|---|---|
| core default tolerances, cap 150 | 6.91e-3 | 2.29e-3 | 2.29e-3 |
| tolerance 0, cap 150 | 1.60e-3 | 1.05e-4 | 5e-12 |
| tolerance 0, cap 200 (production) | 1.65e-3 | 1.06e-4 | - |

Both tolerances act here (`adopt_limber_gs: 0`). The early exit at the
core defaults moves the fiducial vector by $\delta^T C^{-1} \delta$ =
2.58e-2 ($\gamma_t$ 2.09e-2, $w(\theta)$ 1.9e-3; test 3 bound 0.06),
and the largest $|C_\ell^{\rm FKEM}/C_\ell^{\rm Limber} - 1|$ over
the lens bins is 2.2e-3 / 1.2e-3 at $\ell$ = 149 / 199. Test 4 bounds
every tolerance-0 column by 2e-3; test 5 allows cap 150 at most 1.1
times cap 200; test 6 allows the SVD noise at most 1.1 times FKEM with
the galaxy-shear cap matched (the run, 151 tests with 0
failures, is recorded in `tests/refreeze_record_20261119.json`).

Run it alone with

```bash
python -m pytest projects/roman_real/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance -s
```


### The non-Limber radial grid (`test_nonlimber_endpoint.py`) <a name="nonlimber_grid"></a>

The non-Limber engines integrate on a radial grid uniform in $\ln\chi$
whose end is the redshift `nonlimber_zmax` (core default 4.0; this
project sets 4.5) and whose node count scales with
`nonlimber_accuracyboost` (this project sets 4). The highest source
bin's $n(z)$ ends at $z = 3.99$, at 10% of its peak, right at the core
default grid end. Two numerical effects follow for that bin's pairs:

- the FKEM wavenumber sum starts at $k = (\ell + 1)/\chi(z_{\rm max})$,
  so a grid that ends at $z = 4$ truncates the low-$k$ part of the
  bin's transform;
- the $n(z)$ end falls between radial nodes ($\Delta z = 0.067$ apart
  there at boost 1, 0.017 at boost 4), so the grid sees a kernel that
  differs from the one the Limber quadrature integrates.

Measured on an extreme-IA test model (NLA amplitude $-3.87$, redshift
power $+4.84$): at boost 1 and grid end 4.0 the non-Limber correction
to $\gamma_t$ of the highest-bin pair at $\ell = 180$ is off by up to
60% against boost 4 and grid end 4.5, and at boost 4 the whole vector
at grid end 4.5 agrees with grid end 5.0 to $\Delta\chi^2 = 0.008$
(0.093 at boost 1). So the grid end 4.5 with boost 4 is the converged
choice, and a higher grid end buys nothing here.

At the fiducial, moving the grid end from 4.0 to 4.5 changes the 3x2pt
vector by $\Delta\chi^2 = 1.33\times10^{-4}$, only in the non-Limber
$\gamma_t$ and $w(\theta)$ entries ($\xi_\pm$ is bitwise unchanged);
the frozen references were regenerated at 4.5, and
`tests/refreeze_record_20261119.json` records the comparison.
`test_nonlimber_endpoint.py` checks the preset (4.5), the resets,
invalid values, and that the endpoint is independent of the radial
node count.

## Hybrid-emulator accuracy test

**Mechanism.** Compare the candidate emulator's predictions with CAMB at
the same saved cosmologies and nuisance values. Score the prediction
differences using the benchmark mask and covariance.

The command uses emulated distances and spectra for the EMUL2 candidate.
The saved figures and counts below were made with CAMB distances on both
routes, so only the emulated matter power spectra differ in them.

[compare_emulator_camb.py](../compare_emulator_camb.py) compares the candidate
matter-spectrum emulator with fresh CAMB predictions at the saved 50
broad and 25 focused cosmologies. Its saved [benchmark](../fisher_reference/)
supplies the nuisance point, mask and covariance. The comparison imposes
$0.2<\Omega_m<0.475$ and $0.89\le n_s\le1.04$, with $\sum m_\nu=0.06$ eV.
Both routes use plain
`mead2020`. The selected example has HOD galaxy power and halo intrinsic
alignments disabled. Its prediction therefore does not test the EMUL2
approximation to cold-matter power used by those models.
The two routes retain their own power-spectrum coverage and extrapolation,
so the distance includes those differences as well as network error.

**Step :one:**: from activated Cocoa, set `EMULATOR_CODE_DIR` and
`EMULATOR_DATA_DIR` to the candidate code and model checkouts. The model
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras` and
its `metadata.joblib`.

**Step :two:**: set the OpenMP thread count. The driver fixes BLAS to one
thread before importing numerical libraries.

```bash
export OMP_NUM_THREADS=4
```

**Step :three:**: run the comparison.

```bash
python projects/roman_real/tests/compare_emulator_camb.py
```

The script uses the shared `shared_test_units/` machinery. It saves
points, vectors, failures and the prediction distance
$\Delta\chi^2=\delta m^T C^{-1}\delta m$ under
a timestamped directory below `chains/matter_emulator_points/`. Here
$`\delta m`$ is the emulator prediction minus the CAMB prediction on the
retained rows and $`C^{-1}`$ the inverse survey covariance, so the
distance is zero when the two predictions agree. A value below 1 passes
the requested criterion; failures are retained, never replaced by new
draws. The run's `summary.txt` lists the pass counts.

The project prior can extend beyond the emulator training range. The
test box below narrows it with the EMUL2 support caps, and draws outside
the other EMUL2 support cuts or the $`\sigma_8`$ window are drawn again.
`--models`, `--seed` and `--limit` change the test size, reproducible seed and
threshold. BLAS stays at one thread. This comparison does not establish
that posterior importance weights have adequate effective sample size;
that must be checked on the chain used for reweighting.

<!-- hybrid-emulator figure -->
### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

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

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are listed
as not scored; random and focused draws outside them are drawn again.
The run reuses saved predictions where the point, inputs and settings
match exactly.

### Saved comparison figures <a name="emulator_figures"></a>

The saved tables intersect this range with the benchmark priors. CAMB uses
one massive species with $\sum m_\nu=0.06$ eV. Both model routes evaluate
the same 50 broad points (open symbols) and 25 focused points (filled symbols).
The solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions.

CAMB uses `AccuracyBoost: 1.05`, `k_per_logint: 15` and `kmax: 7.5`.

The figures and counts here and in [Full 3×2pt](#emulator_3x2pt) come
from the saved tables, which
E5 refuses until they are regenerated (see the NOTE in
[Running E5 and the MPI comparison](#emulator_running));
their rerun is pending (regeneration).

![Roman real hybrid-emulator error against CAMB](figures/emulator_precision.png)

Each cell counts the points with Δχ² below 0.2, 0.5, 1 and 4, in that
order.

| Case | Broad below threshold (50) | Focused below threshold (25) | Nonfinite broad/focused |
| --- | --- | --- | --- |
| Roman real | 18/25/28/34 | 20/23/24/25 | 0/0 |

<!-- end hybrid-emulator figure -->

### Full 3×2pt <a name="emulator_3x2pt"></a>

The [3×2pt benchmark](../fisher_reference/3x2pt/) uses Evaluate 2's full
optical selection and fixed nuisance values. Its matched Fisher forecast
uses the same retained data vector and marginalizes over the sampled
nuisance parameters. The 50 broad cosmologies are the same as in the
shear comparison. The 25 focused cosmologies come from the 3×2pt Fisher
distribution.

CAMB uses `AccuracyBoost: 1.1`, `k_per_logint: 15`, and `kmax: 10.0`.

![Roman Real - 3×2pt](figures/emulator_precision_3x2pt.png)

Each cell counts the points with Δχ² below 0.2, 0.5, 1 and 4, in that
order.

| Probe | Broad below threshold (50) | Focused below threshold (25) | Nonfinite broad/focused |
| --- | --- | --- | --- |
| 3×2pt | 6/10/15/27 | 1/10/20/24 | 0/0 |

Add `--probe 3x2pt` to the standalone comparison command in
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

### Running E5 and the MPI comparison <a name="emulator_running"></a>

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

> [!NOTE]
> The saved references in `tests/fisher_reference/` record Halofit
> `takahashi` (cosmic shear) or no neutrino settings (3×2pt), and their
> broad tables hold points with $`n_s > 1.0625`$. E5 refuses them, with
> or without `--no-fisher`, until they are regenerated; see
> [Regenerating the saved reference](#fisher_reference_regeneration).

The accuracy test evaluates CAMB and the candidate at the saved
[50 broad and 25 focused points](../fisher_reference/) and stores both
vectors, the covariance-weighted error, and point status. Nuisance inputs are
held at the evaluate fiducial. Missing CAMB predictions or a comparison
with no valid vectors fails E5. E5 runs the driver with `--advisory`, so
large prediction errors are reported, not failed. The standalone command
without `--advisory` also fails every point at or above the threshold.

```bash
python -m pytest projects/roman_real/tests/data_vector/test_emul2.py -k e5
```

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

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.
Use `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR` to select the candidate
network installation.

```bash
python projects/roman_real/tests/compare_emulator_camb.py --plot-only /path/to/run
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables anew:

| Table | How the run draws it |
| --- | --- |
| `prior_50.txt` | 50 uniform draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25.txt` | 25 draws from the bounded samples of the new Fisher matrix, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables; only this
run replaces them.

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

**Step :two:** Review the candidate's tables and contours, then replace
the files of the probe's folder under `tests/fisher_reference/` with them.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Fisher matrices of this
project (figures of merit, MCMC proposal covariances) use the first
joint rung of the `--ladder` runs:

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` (galaxy clustering) | 4 | 16 |
| CAMB `AccuracyBoost` (cosmic shear) | 1.05 | 2 |
| CAMB `AccuracyBoost` (3×2pt) | 1.1 | 2 |
| CAMB `k_per_logint` | 15 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0, 0 (already off) | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 or 1.1 →
2 and `k_per_logint` 15 → 50), and it keeps the non-Limber early exit
off for every derivative (the examples already set it off), because a
switch multipole that moves with the parameters puts steps into the
finite-difference derivatives ([non-Limber early-exit
checks](#nonlimber_tolerance)).

### Measured FoM changes along the ladder <a name="fom_ladder_results"></a>

The `--ladder` runs fill the table below. Each run gives three FoM
targets from one Fisher matrix: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$
with $`w_0,w_a`$ marginalized; and $`(10^9 A_s,\Omega_m)`$ in ΛCDM, with
$`w_0=-1`$, $`w_a=0`$ fixed. The column "MCMC settings as run (early
exit on) → Fisher setting" compares the full Fisher matrix at the MCMC
settings exactly as an MCMC uses them, early exit included, with the
Fisher setting: it is the test of whether the MCMC settings are enough
for Fisher. Every ladder rung, Default included, runs with the early
exit off, so the column "Examples (early exit off) → Fisher setting"
measures only the accuracy controls. The ladder raises CAMB and
CosmoLike together, so the table does not separate CAMB's own share. A
negative entry means the coarser setting overestimates the FoM. The last
step, between the two highest rungs, decides the pass (below 1%).

| Probe | FoM pair | MCMC settings as run (early exit on) → Fisher setting | Examples (early exit off) → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: | ---: |
| shear | $`(w_0,w_a)`$ | | | | |
| shear | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | | |
| shear | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | | |
| 3×2pt | $`(w_0,w_a)`$ | | | | |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | | |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | | |

> [!NOTE]
> Every value cell of this table awaits the rerun of the ladders on the
> HMCode2020 benchmark.

Fisher matrices never use the MCMC example settings as they are: the
early exit is off for every derivative and the accuracy controls, CAMB
included, are raised to the Fisher setting. How much the raised controls
change the FoM of this project, and how much it moves above the Fisher
setting, are pending: the ladders ran on a benchmark with Halofit
(`takahashi`) and are rerun on the HMCode2020 benchmark.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
$`w_0`$ and $`w_a`$ after the nuisance parameters are marginalized. It is
$`1/\sqrt{\det C_{w_0,w_a}}`$, where $`C_{w_0,w_a}`$ is the 2×2 block of
the forecast parameter covariance, the inverse of the full Fisher matrix.

This CAMB test builds one full local Fisher matrix with the ordinary
accuracy and physical prescription of each benchmark. Gaussian priors add
their inverse variances to the Fisher matrix, and prior bounds limit the
stencil positions. The likelihood samples `w`, which is $`w_0`$, and
`w0pwa`, which is $`w_0+w_a`$. This change of variables has a unit
Jacobian, so it leaves the ellipse area and the FoM unchanged.

**Mechanism.** The test computes every derivative at the default
settings with a five-point stencil: predictions at the fiducial value and
at offsets $`\pm h`$ and $`\pm 2h`$. To estimate numerical noise it takes
fourth differences of those five predictions. The step is 2.5% for nonzero
parameter values, shortened at prior boundaries. For a zero-centered
parameter it uses the specified absolute step or one tenth of its
proposal width.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathsf T}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair; taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \operatorname{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix, and each entry in
$`a_q`$ is a fourth-difference estimate of the noise for one selected
derivative at setting $`q`$, weighted by the inverse data covariance. The FoM
uses the dark-energy block of $`S_q`$. All refinements reevaluate the
same selected derivatives. Their noise estimates use the same selection
at the default and higher settings. The reported estimate evaluates these
small matrices directly, not the first-order formula above: the FoM ratio
of setting $`q`$ to the default is
$`\mathrm{FoM}[F_0+\operatorname{diag}(a_q)]/\mathrm{FoM}[F_0+\operatorname{diag}(a_0)]`$.

Only the default setting needs every derivative; the higher settings
reuse $`F_0`$ and measure the selected $`a_j`$. Both sides of the ratio
use the same selected derivatives, so $`F_0`$ itself need not be
noise-free. This estimates convergence under the diagonal-noise model;
it does not establish the absolute FoM accuracy. Noise in the other
derivatives and smooth shifts of any derivative remain unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

Without `--ladder`, the check runs the four settings below and passes
when the estimated FoM change between the last two
(Highest → Highest+1) is below 1%. It keeps the non-Limber radial boost
at its example value, so it cannot find the Fisher setting for probes
with galaxy clustering; it is a quick check only. The Fisher setting
comes from the `--ladder` runs above.

Right after Default, the screen (and every `--ladder` run) computes
"MCMC (as run)": the full Fisher matrix at the example settings with the
yaml's non-Limber early exit, as an MCMC runs them. Its row in
`fom_accuracy.tsv` gives the exact FoM ratio to Default for each target
and has no verdict. The row is the Default calculation, not recomputed,
where the early exit cannot act: cosmic shear alone, Fourier-space
spectra, or a benchmark with both tolerances at 0 (both benchmarks here);
the row says which. The screen reports the three targets of the Result
block and passes only when every target passes.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` | 0 | 1 | 2 | 3 |
| CAMB `AccuracyBoost` (Cosmic shear) | 1.05 | 2 | 3 | 4 |
| CAMB `AccuracyBoost` (3×2pt) | 1.1 | 2 | 3 | 4 |
| CAMB `k_per_logint` | 15 | 50 | 75 | 100 |

The default is cosmic shear. Use `--probe 3x2pt` for 3×2pt.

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
settings, and the measured and omitted columns. When the change from
Highest to Highest+1 exceeds 1%, start with the measured
columns: they carry the largest numerical noise.

**Step :three:** Run the ladders behind the Result block, one per probe,
with fresh `--output` folders. Each run writes its rung table to
`fisher/fom_accuracy.tsv`. The commands below use the macOS launcher; on
Linux, use the `mpirun` options of Step :two:.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe shear --ladder joint \
        --output projects/roman_real/chains/fom_ladder/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_real/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --ladder radial_then_joint \
        --output projects/roman_real/chains/fom_ladder/3x2pt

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
| `nmodels_example2.npz` | the stored points and high-accuracy vectors of the [N-random-models check](#nmodels_check), written by `--nmodels` |
| `emulator_precision/` | broad (`prior_50.txt`) and focused (`focused_25.txt`) cosmology tables; no test reads them (the hybrid-emulator test reads its tables from `fisher_reference/`) |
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

**Step :one:**: activate the private Python environment by sourcing
the script `start_cocoa.sh`

    source start_cocoa.sh

**Step :two:**: rebuild the snapshot

    python ./projects/roman_real/tests/generate_frozen_reference.py --overwrite

**Step :three:**: add the feedback vectors of the drift tests

    python ./projects/roman_real/tests/generate_frozen_reference.py --baryons

The first command deletes and rebuilds `frozen/` from the current
project, including the halo-model values of `test_halo.py`, prints the
six new reference $\chi^2$ values, and rewrites the manifest. It does not
write the per-method feedback vectors of `test_matter_power.py`; the second
command adds them and rewrites the manifest again. It keeps the stored vectors of the
[N-random-models check](#nmodels_check) (`frozen/nmodels_example2.npz`);
regenerate those with `--nmodels` when that check asks for it. No step
writes `frozen/emulator_precision/`, so `--overwrite` removes it. Review the printed
$\chi^2$ values against the old references before committing: they define
what every later test run compares against.

> [!NOTE]
> `--halo`: rewrite only `frozen/halo_reference.json` in an existing
> snapshot, and the manifest with it.
