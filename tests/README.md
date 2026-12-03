# Tests

The Roman checks use the `shared_test_units` package in CosmoLike.
Each project supplies its likelihoods, example configurations, survey mask
and covariance. Choose the sector that exercises the quantity of interest.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

Snapshot regressions read `frozen/`. The combined accuracy check also reads
50 broad and 25 focused 3×2pt input rows. Runtime provider checks build the four production EMUL2 examples.

```mermaid
flowchart TD
  A["tests/README.md: both sectors"] --> B["data_vector/README.md: likelihood checks"]
  A --> C["covariance/README.md: forecast checks"]
  G["generate_frozen_reference.py"] --> F["frozen/ and manifest_sha256.json"]
  F --> B
  K["Covariance build"] --> C
```

The [cache checks](data_vector/README.md#cache_ladder) also replace
Roman's exclusion list of lens–source pairs and verify the pair recount.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)

## Running the tests <a name="running_tests"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

**Step :one:** activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** run the data-vector sector.

```bash
python -m pytest -s -v ./projects/roman_real/tests/data_vector
```

**Step :three:** enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_ROMAN_REAL_COVARIANCE
```

**Step :four:** compile the project.

```bash
source ./projects/roman_real/scripts/compile_roman_real.sh
```

**Step :five:** run the covariance sector.

```bash
python -m pytest -s -v ./projects/roman_real/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The sector
guides document the deliberate reference-update procedure and its limits.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

The launchers check their configuration without sampling. The runtime
check below also builds the Cobaya model and evaluates finite predictions.

**Step :one:** check configuration 1.

```bash
python ./projects/roman_real/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :two:** check configuration 2.

```bash
python ./projects/roman_real/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

**Step :three:** Check the actual providers in both EMUL2 Evaluate and MCMC pairs.

```bash
python -m pytest -s -v projects/roman_real/tests/data_vector/test_emul2.py \
  -k test_emul2_runtime_providers
```

The emulator repository tests CMB temperature and polarization spectra against
CAMB using the cropped Planck likelihood.
[Run the CMB spectrum comparison](https://github.com/SBU-COSMOLIKE/emulators_code/blob/main/test/README.md).

## Slower numerical checks <a name="slower_checks"></a>

- [Native integration](data_vector/README.md#native_integration) compares six
  probe and intrinsic-alignment configurations against a level-7 reference.
- [Non-Limber accuracy](data_vector/README.md#nonlimber_tolerance) tests the cap
  and early exits on the project's 50 prior draws. The production cap of 225
  with both exits off exceeds the prediction-distance target of 0.2 at some
  retained prior draws.
- [Hybrid-emulator accuracy](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares full EMUL2 and CAMB predictions at 25 broad and 25 focused
  joint cosmology and nuisance points per probe. Both routes use the same MCMC settings. Only 24/25 focused shear
  points and 1/25 focused 3×2pt points meet the prediction target.
- [FoM convergence](data_vector/README.md#fom-convergence) measures changes in
  the marginalized cosmological forecast when derivative accuracy is refined.
