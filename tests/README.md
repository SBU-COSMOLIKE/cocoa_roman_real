# Tests

The Roman real-space tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

```mermaid
flowchart TB
  A["tests/README.md: run both sectors"] --> B["data_vector/README.md"]
  A --> C["covariance/README.md"]
  B --> D["frozen/ + manifest_sha256.json: pinned inputs"]
  D --> E["Asserted checks: Δχ² drift, race conditions, caches"]
  D --> F["Advisory reports: accuracy, HMCode2020 vs EE2, emulators"]
  C --> G["Covariance build enabled"]
  G --> H["Covariance checks: algebra, quadrature, production"]
```

Frozen regressions read `frozen/`; numerical scans also use saved
parameter tables and hybrid checks read the production YAMLs. The
[data-vector guide](data_vector/README.md#cache_ladder) shows how to
compare cached and fresh predictions. The covariance sector builds
independent inputs and requires the covariance-enabled project.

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
python -m pytest ./projects/roman_real/tests/data_vector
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
python -m pytest ./projects/roman_real/tests/covariance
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

Two slower numerical checks have their own sections in the data-vector guide:

- [Hybrid-emulator accuracy test](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares EMUL2 and CAMB at 25 broad and 25 focused joint cosmology–nuisance draws per
  probe. The guide gives the measurements, figures and procedure for
  [regenerating the Fisher references](data_vector/README.md#fisher_reference_regeneration).
- [FoM convergence](data_vector/README.md#fom-convergence)
  explains how the quick screen and short global ladder test finite differences
  with both early exits disabled. The standard forecast varies CPL at
  $w_0=-1,w_a=0$. Its full baseline supports three targets, including
  the amplitude–matter constraint with dark energy fixed.
