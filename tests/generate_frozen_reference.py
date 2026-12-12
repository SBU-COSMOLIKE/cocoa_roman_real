"""Maintainer tool: (re)create the frozen state the unit tests run on.

Running this redefines what the tests protect, so it refuses to run
without the explicit --overwrite flag. Only run it when a change to
the data vectors, n(z), covariance, examples, or likelihood defaults
is deliberate, and review the printed chi2 values before committing:
they become the new references the tests compare against.

The machinery and its documentation live in
cosmolike_core/shared_test_units/freeze.py (freeze_main lists the modes
and the stage order); this script keeps the project's data:
the generated-vector roster, the per-mask
descriptor variants and the halo.c reference step.

Usage (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python ./projects/roman_real/tests/generate_frozen_reference.py --overwrite

To redraw the combined accuracy figure from saved points and scores:
    python projects/roman_real/tests/generate_frozen_reference.py --plot-nmodels example2 --output /tmp/roman_nmodels75.png

Incremental modes on an existing frozen state (each verifies the
state against the manifest, then re-pins it):
  --tatt-masks rewrites the per-mask descriptors;
  --baryons regenerates the feedback vectors;
  --halo rewrites the halo.c reference;
  --nmodels [example ...] computes the stored high-accuracy
    vectors of the N-random-models check (all of its examples
    when none is listed); with --changed-rows only the rows whose
    point differs from the stored archive.
  --draw-nmodels-points example2 draws the 50 broad points of the
    N-random-models check (tests/nmodels_points_example2.npz) from the
    prior of the baseline copy tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml
    and writes the file digest into
    tests/fisher_reference/pins.json, which NMODELS_POINT_TABLES reads.
    No cosmological model runs; see draw_nmodels_points.
  --write-focused-draws example2 draws the 25 complete coordinate rows
    from the committed Fisher summary (NMODELS_FOCUSED_FISHER; --summary
    PATH for another one): 13 inside the joint 68% Fisher region and 12
    between the joint 68% and 95% regions. It writes the new table
    digest into tests/fisher_reference/pins.json, which
    NMODELS_FOCUSED_POINT_TABLES reads. No cosmological model runs.
    tests/fisher_region.py draw calls the same function.
  --replay-focused-draws example2 reproduces the 25 complete coordinate
    rows from the saved conditional Fisher precision, center and seed.
    It checks the full prior, accepted proposal numbers and the 13
    inner and 12 shell rows without running a cosmological model.
  --nmodels-focused example2 [--mpi] adds the 25 pushed vectors for
    the joint Fisher-region check, preserving the original 50 rows.
  --replace-nmodels-rows example2 replaces the broad N-models rows whose
    CAMB sigma8 lies outside SIGMA8_WINDOW with the next fresh seeds
    inside it and pins the new table; only CAMB runs.
  --draw-nmodels-gaussians example2 [--output PATH] draws the
    Gaussian-prior columns (shear calibrations, photo-z shifts) of the
    broad N-models rows from the priors of the example yaml, with each
    row's seed, and pins the new table; --output PATH writes PATH only.
    No cosmological model runs.

The baseline yamls of the tests (tests/baseline_yamls/, listed in
cocoa_test_utils.BASELINE_YAMLS; shared_test_units/baseline_yamls.py).
These modes never touch frozen/:
  --write-baseline-yamls creates the first copies, once: each
    likelihood block with every option of its class yaml. It refuses to
    run when a copy exists (later changes are reviewed developer edits)
    and refuses a copy that would compute differently from its example.
  --check-baseline-yamls [--report-output FILE] fails on a missing
    copy, a class option a copy leaves out or a CAMB block without the
    pinned keys, then prints the settings in which each example differs
    from its copy (report only).
  --report-baseline-yamls [--report-output FILE] prints that report only.
"""

import os

# The references must be produced under the same OpenMP thread count
# the tests enforce, and before any cobaya/cosmolike import.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import json
import sys
import time

# __file__ is this script's own path; insert(0, ...) puts the tests/
# folder first on the module search path, so the import below finds
# the shim no matter where the script was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u

# The data vectors --overwrite regenerates:
# {descriptor dataset: (generating example, TATT flag)}.
VECTORS = {u.TATT_DATASET: ("example2", True)}

# The --mask reruns of the comparison sweeps read one frozen TATT
# dataset descriptor per scale-cut mask: identical to the base TATT
# descriptor except for its mask_file line (the entries of
# cocoa_test_utils.FASTPT_MASK_DATASETS). variant -> (base, mask).
TATT_MASK_VARIANTS = {
    "tatt_roman_real_ones.dataset": ("tatt_roman_real.dataset", "ones.mask"),
}


def generate_halo_reference(stamp):
    """Write frozen/halo_reference.json, the ground truth of test_halo.py.

    The probe grids, the configuration and the pinned HOD
    parameters all live in test_halo.py, which this function imports,
    so the generator and the tests can never describe different
    states. It builds that state (a model at the frozen fiducial
    point), evaluates every probe outside test_halo.HEAD_DEFECTS, and
    stores inputs and values together; the listed probes would abort
    the process and are left out (the _meta block records the list).
    Runs inside a
    --halo-one worker subprocess: it builds a model (see main's note).

    Arguments:
      stamp = the UTC time string written into the _meta block.

    Returns:
      nothing; frozen/halo_reference.json is written.

    Raises:
      whatever test_halo.build_halo_state raises when the model fails
      to build or evaluate.
    """
    # The halo test defines the probe grid and HOD state. Import it from
    # the data-vector sector; stored reference files remain in tests/frozen/.
    from data_vector import test_halo as th

    t0 = time.time()
    print("freezing the halo.c probes ...", flush=True)
    state = th.build_halo_state()
    probes = th.freeze_probes(state)
    # dict(a, **b) builds one dictionary from a's entries plus b's:
    # the generation record plus the settings the values depend on
    reference = {
        "_meta": dict(
            {
                "generated_utc": stamp,
                "omp_num_threads": os.environ["OMP_NUM_THREADS"],
            },
            **th.frozen_meta(),
        ),
        "probes": probes,
    }
    with open(th.HALO_REFERENCE_FILE, "w") as f:
        # written like the chi2 reference file; json stores the floats
        # in their shortest exact form, so every value round-trips
        # bit for bit
        json.dump(
            reference,
            f,
            indent=2,
            sort_keys=True,
        )
        f.write("\n")
    print(
        f"halo reference: {len(probes)} probes frozen "
        f"({time.time() - t0:.1f}s); left out (current halo.c "
        f"defects): {sorted(th.HEAD_DEFECTS)}",
        flush=True,
    )


def draw_nmodels_points(example):
    """Draw and pin the 50 broad points of the N-random-models check.

    The design is the box-prior stress sample of the shared harness
    (CocoaTestHarness.nmodels_points), drawn from the baseline copy of the
    example yaml (tests/baseline_yamls/) instead of the frozen configuration:
      1. model m (0 <= m < 50) seeds numpy.random.default_rng(137 + m)
         (RANDOM_MODEL_SEED + m);
      2. in sorted name order, every sampled parameter with a uniform
         box prior is drawn uniformly in its box; a Gaussian-prior
         parameter (photo-z shifts, shear calibrations) keeps its
         fiducial value (the evaluate override);
      3. a point outside the external priors (the emulator baryon cap,
         the amplitude cut) or above NMODELS_AMPLITUDE_CUT is replaced
         by the next draw of the same generator;
      4. every odd model resets the NMODELS_HOLD parameters (Omega_m,
         A_s, the lens biases) to the fiducial.
    No row is selected from an older archive: every row is a fresh draw,
    so seeds equal original_seeds and no row is a replacement. The
    source fields name the yaml the prior comes from: source_sha256 is
    the SHA-256 of its bytes and source_revision its git object id (the
    output of git hash-object), so equal yamls give equal files.

    Arguments:
      example = a key of NMODELS_POINT_TABLES (example2).

    Returns:
      0; the table is written and its pin set (printed).
    """
    import hashlib
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from shared_test_units.common import (
        NMODELS_COUNT,
        NMODELS_MAX_DRAWS,
        RANDOM_MODEL_SEED,
        held_parameter,
        largest_amplitude_ratio,
        save_npz_deterministic,
    )
    from shared_test_units.suites import nmodels_current_info

    # Step 0: the live prior and fiducial of the example
    info, fiducial = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    names = sorted(prior.params)
    hold = u.NMODELS_HOLD
    cut = u.NMODELS_AMPLITUDE_CUT

    def draw(rng):
        point = {}
        for name in names:
            box = info["params"][name]["prior"]
            if "min" in box and "max" in box:
                point[name] = float(rng.uniform(box["min"], box["max"]))
            else:
                point[name] = float(fiducial[name])
        return point

    def rejected(point):
        if cut is not None and largest_amplitude_ratio(point, fiducial) > cut:
            return True
        row = np.array([point[name] for name in prior.params], dtype=float)
        return not np.isfinite(prior.logps(x=row)).all()

    # Steps 1-4: one generator per model, redraws from the same generator
    seeds = RANDOM_MODEL_SEED + np.arange(NMODELS_COUNT, dtype=np.int64)
    values = np.empty((NMODELS_COUNT, len(names)))
    held = np.zeros(NMODELS_COUNT, dtype=bool)
    for m in range(NMODELS_COUNT):
        rng = np.random.default_rng(int(seeds[m]))
        point = draw(rng)
        draws = 1
        while rejected(point):
            if draws >= NMODELS_MAX_DRAWS:
                raise RuntimeError(f"model {m}: no draw inside the priors and cuts")
            point = draw(rng)
            draws += 1
        if hold is not None and 1 == m % 2:
            held[m] = True
            for name in names:
                if held_parameter(name, hold):
                    point[name] = float(fiducial[name])
        values[m] = [point[name] for name in names]

    # The source record: the yaml the prior comes from
    source = Path(u.TESTS_DIR).parent / u.EXAMPLES[example]["provenance"]
    data = source.read_bytes()
    revision = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    proposal = (
        f"Fresh draws from the {source.name} prior with "
        f"default_rng({RANDOM_MODEL_SEED} + m), m = 0..{NMODELS_COUNT - 1}: "
        "uniform box-prior parameters, Gaussian nuisance coordinates fixed at "
        f"the fiducial, odd models hold {', '.join(hold)}, external priors and "
        f"amplitude cut {cut}; rejected draws are redrawn from the same "
        "generator. No archive rows are retained."
    )
    table, _ = u.NMODELS_POINT_TABLES[example]
    path = Path(u.TESTS_DIR) / table
    save_npz_deterministic(path, {
        "names": np.array(names),
        "values": values,
        "held": held,
        "seeds": seeds,
        "source_rows": np.arange(NMODELS_COUNT, dtype=np.int64),
        "source_sha256": np.array(hashlib.sha256(data).hexdigest()),
        "source_revision": np.array(revision),
        "original_seeds": seeds.copy(),
        "replacement": np.zeros(NMODELS_COUNT, dtype=bool),
        "proposal": np.array(proposal),
    })
    print(f"Wrote {path}: {NMODELS_COUNT} rows, {len(names)} columns, "
          f"{int(held.sum())} held", flush=True)
    u.write_focused_pin(table, u.sha256_of(str(path)))
    return 0


# the modes of the baseline yamls run before freeze_main, so they
# never reach its --overwrite path
BASELINE_MODES = (
    "--write-baseline-yamls",
    "--check-baseline-yamls",
    "--report-baseline-yamls",
)


if "__main__" == __name__:
    for mode in BASELINE_MODES:
        if mode in sys.argv:
            sys.exit(u.baseline_main(u=u, argv=sys.argv[1:]))
    if "--draw-nmodels-points" in sys.argv:
        position = sys.argv.index("--draw-nmodels-points")
        sys.exit(draw_nmodels_points(sys.argv[position + 1]))
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
            extra_steps=((
                "--halo",
                "--halo-one",
                True,
                generate_halo_reference,
            ),),
        ),
    )
