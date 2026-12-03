# Covariance checks

The Roman forecast adapter constructs Gaussian, super-sample and connected
non-Gaussian covariance contributions for real and Fourier observables.
The shared check requests both layouts, verifies the expected vector lengths
(2115 and 1575), compares calculations at one and eight native threads,
and exercises the saved forecast. Its numerical settings belong to the
covariance calculation. The likelihood model has its own accuracy checks.
[Forecast mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#cov_forecast_check) ·
[Data-vector checks](../data_vector/README.md) ·
[Covariance notebook](../../EXAMPLE_EVALUATE_COVARIANCE.ipynb)

## Running the check

Start in `cocoa/Cocoa/` with the Cocoa Conda environment active and a Bash
shell. The project must be enabled in the installation configuration.
Allocate eight cores for this check.

**Step :one:** Activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Enable the Roman interface and its covariance bindings.

```bash
unset IGNORE_COSMOLIKE_ROMAN_REAL_CODE IGNORE_COSMOLIKE_ROMAN_REAL_COVARIANCE
```

**Step :three:** Build the interface.

```bash
source projects/roman_real/scripts/compile_roman_real.sh
```

**Step :four:** Set the thread environment for your platform.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (Apple silicon)</summary>

```bash
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :five:** Run the adapter check.

```bash
python -m pytest projects/roman_real/tests/covariance
```
