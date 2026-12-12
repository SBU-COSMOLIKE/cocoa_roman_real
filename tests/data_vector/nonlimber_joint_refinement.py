"""The joint refinement of the non-Limber cap and the integration level.

What it measures. The MCMC setting of the 3x2pt example computes the
non-Limber galaxy clustering and galaxy-galaxy lensing spectra below the
cap lmax_nonlimber = 225, with the early exits of the class yaml, at
integration level 0 (integration_accuracy). The question: when the
setting is refined, does the error come from the cap (with its exits) or
from the integration level? Every row compares two settings at the same
point,

    delta chi2 = (d_a - d_b)^T C^-1 (d_a - d_b),

with d the masked theory data vector and C^-1 the masked inverse
covariance of the example's data set (as in nonlimber_settings_scan.py).

The settings. The candidate is the MCMC setting, read back from the
initialized likelihood (MCMC_KEYS): the integration level, the cap, the
exits gg and gs and nonlimber_accuracyboost of the example yaml, which
in a run of run_end_to_end.sh holds the selections of the earlier steps
(the shipped yaml: level 0, cap 225, exits gg 0.001 and gs 0.0002,
boost 4). The projection must be FKEM (REQUIRED_PROJECTION). The
reference is level 7 at cap 400 with both early exits off. The rows
(Table 8 of the README):
  - joint: the candidate against the reference;
  - cap only: level 7 at cap 225 (MCMC exits) against the reference;
  - level only at the MCMC cap: level 0 against level 7, both at cap 225
    with the MCMC exits;
  - level only at the reference cap: level 0 against level 7, both at
    cap 400 with the exits off.
At level 0 the script also evaluates caps 400, 500 and 600 (exits off)
and caps 400 and 600 with nonlimber_accuracyboost 8 (Table 9 compares
cap 225 with each of them).

The points. The 50 broad N-models points (25 drawn, 25 held; the
nmodels_draw of nonlimber_settings_scan.load_scan_inputs) and the three
boundary points of boundary_points near Omega_m = 0.475 (rows 51-53).
The detail rows of the record are the sample row with the largest joint
delta chi2 and the three boundary rows; the record keeps their vectors
and their delta chi2 split into the galaxy-galaxy lensing (gs) block,
the clustering (gg) block and the cross term.

How one model serves every setting. As in nonlimber_settings_scan.py,
CAMB runs once per point; the compiled setters (init_accuracy_boost,
init_nonlimber_accuracy_boost, init_nonlimber_tolerance, then
init_lmax_nonlimber, which redraws the table nonce) change the setting,
and every vector comes from rebuilt tables. Three checks guard this path
in every process:
  - at the first point, the vector of the likelihood's own
    initialization (read before any setter call) must equal the vector
    of the setter path at the MCMC setting, bit for bit;
  - at the first point, the candidate, the reference and the candidate
    again (A/B/A) must give two identical candidate vectors;
  - after every point, the MCMC setting must give back the vector of the
    point's Cobaya evaluation, bit for bit.

The level-7 vectors (the reference and the cap-only setting) go to the
project's reference store, one entry per setting, so a rerun reuses
them; --recompute-references computes them again. After rows of the
broad table were replaced, --reuse-rows-from OLD_TABLE (the previous
nmodels_points_example2.npz) takes the level-7 vectors of the kept rows
from the entries of the old points (reference_store.reuse_rows) and
computes them only at the new rows.

Output, in --output-dir (default projects/<project>/chains/
nonlimber_joint_refinement/, which git does not track):
nonlimber_cap_reference.json (the record plot_nonlimber_points.py reads),
nonlimber_cap_reference.npz (the detail vectors and the precision) and
nonlimber_cap_reference.txt (the tables as text). The published records
change only with --output-dir projects/<project>/tests/data_vector/figures.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/roman_real/tests/data_vector/nonlimber_joint_refinement.py --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/roman_real/tests/data_vector/nonlimber_joint_refinement.py --mpi

--dry-run checks the configuration and the CAMB physics, runs the
initialization and A/B/A checks, reads the block layout, times one
evaluation of every setting at the first point, prints the plan and the
estimated cost, and writes nothing.
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported (as in the settings
# scan). Cobaya's own MPI stays off: with --mpi this script splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import argparse
from ctypes import CDLL
import hashlib
import json
import sys
import time
import traceback

# the settings scan sits beside this file; the mpi4py launcher does not
# always put the script's folder on the import path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nonlimber_settings_scan as scan

import numpy as np

# The likelihood keys of the MCMC setting, read back from the initialized
# likelihood: the candidate takes its level, cap, exits and radial boost.
MCMC_KEYS = (
    "integration_accuracy",
    "accuracyboost",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_accuracyboost",
    "nonlimber_lowrank_gg",
    "adopt_limber_gg",
    "adopt_limber_gs",
)
# The projection every row compares: FKEM below the cap, no Limber-only
# switch. Another projection is a different study.
REQUIRED_PROJECTION = {
    "nonlimber_lowrank_gg": 0,
    "adopt_limber_gg": 0,
    "adopt_limber_gs": 0,
}
# The integration level of the reference and of the cap-only row.
REFERENCE_LEVEL = 7
# The cap of the reference (both early exits off).
REFERENCE_CAP = 400

# The evaluated settings: (name, level, cap, gg tolerance, gs tolerance,
# nonlimber_accuracyboost; b1 is the shipped MCMC radial boost 4 and b2
# its double, 8). "mcmc" stands for the MCMC level, cap, exits or radial
# boost, filled in from the read-back (b1 names the MCMC boost in the two
# rows at the MCMC cap, 4 in the shipped yaml). The names give the vector
# keys of the npz: row<N>_<name>.
SETTINGS = (
    ("b1_c225", "mcmc", "mcmc", "mcmc", "mcmc", "mcmc"),
    ("b1_c400", "mcmc", 400, 0.0, 0.0, 4.0),
    ("b1_c500", "mcmc", 500, 0.0, 0.0, 4.0),
    ("b1_c600", "mcmc", 600, 0.0, 0.0, 4.0),
    ("b2_c400", "mcmc", 400, 0.0, 0.0, 8.0),
    ("b2_c600", "mcmc", 600, 0.0, 0.0, 8.0),
    ("l7_b1_c225", REFERENCE_LEVEL, "mcmc", "mcmc", "mcmc", "mcmc"),
    ("l7_b1_c400", REFERENCE_LEVEL, REFERENCE_CAP, 0.0, 0.0, 4.0),
)
# The candidate (the MCMC setting) and the reference, by name.
CANDIDATE = "b1_c225"
REFERENCE = "l7_b1_c400"
# The settings kept in the reference store.
STORED = (
    "l7_b1_c225",
    "l7_b1_c400",
)
# The rows of Table 8: (score name, setting a, setting b).
TABLE8 = (
    ("joint", "b1_c225", "l7_b1_c400"),
    ("cap_only_at_level7", "l7_b1_c225", "l7_b1_c400"),
    ("level_only_at_mcmc_cap", "b1_c225", "l7_b1_c225"),
    ("level_only_at_reference_cap", "b1_c400", "l7_b1_c400"),
)
# The pairs of the detail rows (Table 9 and the cap convergence).
DETAIL_PAIRS = (
    ("b1_c225", "b1_c400"),
    ("b1_c225", "b1_c500"),
    ("b1_c225", "b1_c600"),
    ("b1_c400", "b1_c500"),
    ("b1_c500", "b1_c600"),
    ("b1_c400", "b1_c600"),
    ("b1_c225", "b2_c600"),
    ("b1_c400", "b2_c400"),
    ("b1_c600", "b2_c600"),
    ("b2_c400", "b2_c600"),
)

# The three boundary points, rows 51-53 of the record, chosen by a rule
# on the broad points (boundary_points): the three drawn (not held) broad
# points with the largest Omega_m (ties: the earlier row), with Omega_m
# moved to 0.473, 0.474 and the upper edge of the prior; the third also
# moves n_s to 1.0399, just inside the upper edge 1.04. Omega_m and n_s
# do not enter the amplitude cut on A_s b_i^2, so the points stay inside
# every prior.
BOUNDARY_OMEGAM = (0.473, 0.474, 0.47499999999999987)
BOUNDARY_NS = (None, None, 1.0399)


def boundary_points(
    points,  # the broad points, {parameter: value} each
    held,  # per point, True for a held draw
):
    """Return the three boundary points of BOUNDARY_OMEGAM and BOUNDARY_NS.

    Arguments:
      points = the broad points of the N-random-models table, in order.
      held = per point, True for a held draw.

    Returns:
      a list of three {parameter: value} dicts.
    """
    drawn = []
    for index, point in enumerate(points):
        if not held[index]:
            drawn.append((-float(point["omegam"]), index))
    drawn.sort()
    boundary = []
    for slot, (_, index) in enumerate(drawn[:3]):
        point = dict(points[index])
        point["omegam"] = BOUNDARY_OMEGAM[slot]
        if BOUNDARY_NS[slot] is not None:
            point["ns"] = BOUNDARY_NS[slot]
        boundary.append(point)
    return boundary


# The record files, in --output-dir.
RECORD_NAME = "nonlimber_cap_reference"


def resolve_settings(
    mcmc,  # the read-back MCMC values, {MCMC_KEYS key: value}
):
    """Fill the "mcmc" entries of SETTINGS with the read-back values.

    Arguments:
      mcmc = the read-back MCMC values (the keys of MCMC_KEYS).

    Returns:
      {name: {"level", "cap", "gg_tol", "gs_tol", "boost"}} in SETTINGS
      order.
    """
    resolved = {}
    for name, level, cap, gg_tol, gs_tol, boost in SETTINGS:
        if "mcmc" == level:
            level = int(mcmc["integration_accuracy"])
        if "mcmc" == cap:
            cap = int(mcmc["lmax_nonlimber"])
        if "mcmc" == gg_tol:
            gg_tol = float(mcmc["nonlimber_tolerance_gg"])
        if "mcmc" == gs_tol:
            gs_tol = float(mcmc["nonlimber_tolerance_gs"])
        if "mcmc" == boost:
            boost = float(mcmc["nonlimber_accuracyboost"])
        resolved[name] = {
            "level": level,
            "cap": cap,
            "gg_tol": gg_tol,
            "gs_tol": gs_tol,
            "boost": boost,
        }
    return resolved


def apply_setting(
    ci,  # the project's compiled interface
    like,  # the initialized likelihood (its accuracyboost and multipliers)
    setting,  # one value of resolve_settings
):
    """Send one setting to cosmolike; the cap goes last (new table nonce).

    init_accuracy_boost gets the likelihood's accuracyboost and its three
    probe multipliers, with the same defaults the likelihood uses at
    initialization, and the setting's level.

    Arguments:
      ci = the project's compiled interface.
      like = the initialized likelihood.
      setting = {"level", "cap", "gg_tol", "gs_tol", "boost"}.

    Returns:
      nothing; cosmolike's global settings change.
    """
    ci.init_accuracy_boost(
        accuracy_boost=like.accuracyboost,
        integration_accuracy=int(setting["level"]),
        integration_accuracy_ss=getattr(like, "integration_accuracy_ss", 1.0),
        integration_accuracy_gs=getattr(like, "integration_accuracy_gs", 1.0),
        integration_accuracy_gg=getattr(like, "integration_accuracy_gg", 1.0),
    )
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=setting["boost"])
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
    ci.init_lmax_nonlimber(lmax=setting["cap"])


def vector_of(
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    setting,  # one value of resolve_settings
):
    """Apply one setting and return the data vector of the loaded point.

    Arguments:
      ci, like = as in apply_setting.
      read_vector = zero-argument function returning the masked theory
                    vector of the state loaded in cosmolike.
      setting = {"level", "cap", "gg_tol", "gs_tol", "boost"}.

    Returns:
      float64 array (n_data,), masked entries 0.

    Raises:
      AssertionError when the vector has a non-finite entry.
    """
    apply_setting(
        ci=ci,
        like=like,
        setting=setting,
    )
    vector = np.array(read_vector(), dtype="float64")
    if not np.isfinite(vector).all():
        raise AssertionError(f"setting {setting}: non-finite data vector")
    return vector


def check_initialization(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    point,  # {sampled name: value}, the first point of the process
    production,  # the MCMC setting (resolve_settings form)
):
    """Compare the likelihood's own initialization with the setter path.

    The likelihood sends its accuracy settings to cosmolike only when it
    initializes. The point is evaluated before any setter call, so its
    vector comes from that initialization; the MCMC setting sent through
    the setters must then give the same vector bit for bit. Every other
    check of this script compares the setter path with itself.

    Arguments:
      model, ci, like, read_vector = the model and its interface.
      point = the first point of the process.
      production = the MCMC setting.

    Returns:
      the record line of the check.

    Raises:
      AssertionError when the two vectors differ in any bit.
    """
    scan.evaluate_point(
        model=model,
        point=point,
    )
    initialized = np.array(read_vector(), dtype="float64")
    through_setters = vector_of(
        ci=ci,
        like=like,
        read_vector=read_vector,
        setting=production,
    )
    if not np.array_equal(initialized, through_setters):
        largest = float(np.max(np.abs(initialized - through_setters)))
        raise AssertionError(
            "the MCMC setting sent through the setters gives another vector than "
            f"the likelihood's initialization (largest difference {largest:.3e}): "
            "the setter path does not reproduce the likelihood",
        )
    return ("initialization at the first point: the likelihood's own vector and "
            "the setter path at the MCMC setting are identical bit for bit")


def check_leftover_state(
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    settings,  # the resolve_settings dictionary
):
    """Candidate, reference, candidate (A/B/A) at the loaded point.

    Arguments:
      ci, like, read_vector = the interface of the model.
      settings = the resolve_settings dictionary.

    Returns:
      the record line of the check.

    Raises:
      AssertionError when the two candidate vectors differ in any bit, or
      when the reference equals them (the setters changed nothing).
    """
    vectors = []
    for name in (CANDIDATE, REFERENCE, CANDIDATE):
        vector = vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
        vectors.append(vector)
    if np.array_equal(vectors[0], vectors[1]):
        raise AssertionError("the reference gave the candidate vector bit for bit: "
                             "the setters did not reach cosmolike")
    if not np.array_equal(vectors[0], vectors[2]):
        raise AssertionError("A/B/A: the candidate after the reference differs from "
                             "the first candidate vector: a cached table kept the "
                             "reference setting")
    return ("A/B/A at the first point: candidate, reference, candidate; the two "
            "candidate vectors are identical bit for bit")


def applied_physics(
    model,  # the Cobaya model, after one evaluation
    ci,  # the project's compiled interface
    threads,  # the OpenMP threads OMP_NUM_THREADS asks for
):
    """Return the N_eff CAMB applied, after checking cosmolike's threads.

    Arguments:
      model = the Cobaya model, after one evaluation.
      ci = the project's compiled interface.
      threads = the OpenMP thread count of the run.

    Returns:
      N_eff of CAMB's transfer parameters, rounded to 6 decimals.

    Raises:
      AssertionError when cosmolike runs another OpenMP thread count.
    """
    # CDLL opens the library already loaded, so this is the OpenMP team in use
    native = CDLL(ci.__file__).omp_get_max_threads()
    if native != threads:
        raise AssertionError(f"cosmolike runs {native} OpenMP threads, "
                             f"OMP_NUM_THREADS asks {threads}")
    # the first return value (CAMB's results) is not needed
    unused_results, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
    return round(float(transfer.Params.N_eff), 6)


def scan_point(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    point,  # {sampled name: value}
    settings,  # the resolve_settings dictionary
    stored,  # {name: stored vector of this point} for the stored settings
):
    """Evaluate one point with Cobaya once, then every setting without CAMB.

    Arguments:
      model, ci, like, read_vector = the model and its interface.
      point = {sampled name: value}.
      settings = the resolve_settings dictionary.
      stored = {name: float64 (n_data,)} of the settings found in the
               reference store; they are not computed again.

    Returns:
      (vectors, seconds): {name: float64 (n_data,)} and {name: time of
      one data-vector computation [s], NaN when stored}.

    Raises:
      AssertionError when the MCMC setting, applied again after the
      point, does not give back the Cobaya vector bit for bit.
    """
    production = settings[CANDIDATE]
    apply_setting(
        ci=ci,
        like=like,
        setting=production,
    )
    scan.evaluate_point(
        model=model,
        point=point,
    )
    cobaya_vector = np.array(read_vector(), dtype="float64")
    vectors = {}
    seconds = {}
    for name in settings:
        if name in stored:
            vectors[name] = np.array(stored[name], dtype="float64")
            seconds[name] = np.nan
            continue
        start = time.perf_counter()
        vectors[name] = vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
        seconds[name] = time.perf_counter() - start
    returned = vector_of(
        ci=ci,
        like=like,
        read_vector=read_vector,
        setting=production,
    )
    if not np.array_equal(returned, cobaya_vector):
        raise AssertionError(f"the MCMC setting, applied again, gave another vector "
                             f"than the Cobaya evaluation at {point}")
    return vectors, seconds


def reference_key(
    store,  # the reference-store context
    inputs,  # the return value of scan.load_scan_inputs
    points,  # the 53 points, {sampled name: value} each
    setting,  # one value of resolve_settings
    name,  # the setting's name (STORED)
):
    """Return the store key of one level-7 setting at the 53 points.

    The key parts are those of the settings scan's reference: the resolved
    likelihood block (every class default filled) with the setting's
    level, cap, exits and boost, the CAMB extra_args, the points and the
    physics digest.

    Arguments:
      store = the reference-store context.
      inputs = the return value of scan.load_scan_inputs.
      points = the 53 points.
      setting = {"level", "cap", "gg_tol", "gs_tol", "boost"}.
      name = the setting's name.

    Returns:
      the key of reference_store.reference_key.
    """
    from copy import deepcopy
    from cobaya.input import update_info
    from shared_test_units import reference_store

    resolved = update_info(deepcopy(inputs["info"]))
    block = resolved["likelihood"][inputs["likelihood"]]
    block["integration_accuracy"] = setting["level"]
    block["lmax_nonlimber"] = setting["cap"]
    block["nonlimber_tolerance_gg"] = setting["gg_tol"]
    block["nonlimber_tolerance_gs"] = setting["gs_tol"]
    block["nonlimber_accuracyboost"] = setting["boost"]
    physics = reference_store.physics_digest(
        info=resolved,
        cocoa_root=store["cocoa_root"],
    )
    return reference_store.reference_key(
        context=store,
        name=(f"nonlimber_joint_refinement/{inputs['example']}/"
              f"{inputs['likelihood']}/{name}"),
        setting={
            "likelihood": block,
            "camb": resolved["theory"]["camb"]["extra_args"],
        },
        points=points,
        physics_sha256=physics,
    )


def block_masks(
    ci,  # the project's compiled interface
    n_data,  # length of the masked data vector
):
    """Return boolean masks (gs, gg) of the 3x2pt real-space vector.

    The vector holds three blocks, in the sizes that
    compute_data_vector_3x2pt_real_sizes returns: the cosmic-shear block
    (xi_+ then xi_-), gamma_t and w(theta).

    Arguments:
      ci = the project's compiled interface.
      n_data = length of the masked data vector.

    Returns:
      (gs, gg): boolean arrays (n_data,), True on the gamma_t and on the
      w(theta) entries.

    Raises:
      AssertionError when the interface returns another number of blocks
      or sizes that do not add up to n_data.
    """
    sizes = []
    for size in ci.compute_data_vector_3x2pt_real_sizes():
        sizes.append(int(size))
    if 3 != len(sizes) or sum(sizes) != n_data:
        raise AssertionError(f"block sizes {sizes} are not three blocks adding up "
                             f"to the {n_data} entries of the data vector")
    edges = np.cumsum([0] + sizes)
    gs = np.zeros(n_data, dtype=bool)
    gg = np.zeros(n_data, dtype=bool)
    gs[edges[1]:edges[2]] = True
    gg[edges[2]:edges[3]] = True
    return gs, gg


def split_score(
    difference,  # float64 (n_data,), the vector difference
    precision,  # (n_data, n_data) masked inverse covariance
    gs,  # boolean (n_data,), the gamma_t entries
    gg,  # boolean (n_data,), the w(theta) entries
):
    """Return {full, gs, gg, cross}: full = gs + gg + cross (shear unchanged).

    Arguments:
      difference = the difference of two vectors of the same point.
      precision = the masked inverse covariance.
      gs, gg = the block masks of block_masks.

    Returns:
      dict of floats: the whole delta chi2, the two diagonal block terms
      (the blocks of the full precision) and the cross term
      2 d_gs^T P d_gg.
    """
    in_gs = np.where(gs, difference, 0.0)
    in_gg = np.where(gg, difference, 0.0)
    return {
        "full": float(difference @ precision @ difference),
        "gs": float(in_gs @ precision @ in_gs),
        "gg": float(in_gg @ precision @ in_gg),
        "cross": float(2.0 * in_gs @ precision @ in_gg),
    }


def statistics(
    values,  # list of floats, one per point
    rows,  # the point indices (0-based) of the group
):
    """Return {max, row (one-based), median} over the given row indices."""
    column = []
    for index in rows:
        column.append(values[index])
    column = np.array(column)
    top = int(np.argmax(column))
    return {
        "max": float(column[top]),
        "row": int(rows[top]) + 1,
        "median": float(np.median(column)),
    }


def summarize(
    results,  # {point index: (vectors, seconds)} of every point
    inputs,  # the return value of scan.load_scan_inputs
    points,  # the 53 points
    groups,  # "drawn", "held" or "targeted" per point
    settings,  # the resolve_settings dictionary
    precision,  # (n_data, n_data) masked inverse covariance
    ci,  # the project's compiled interface (block_masks)
    store,  # the reference-store context
    keys,  # {name: store key} of STORED
    stored,  # {name: stored entry or None} of STORED
    context,  # dict of the record facts (camb_physics, recorded, ...)
):
    """Score the rows, store the references and write the three records.

    Arguments:
      results = {point index: ({name: vector}, {name: seconds})}.
      inputs = the return value of scan.load_scan_inputs.
      points, groups = the 53 points and their groups.
      settings = the resolve_settings dictionary.
      precision = the masked inverse covariance.
      ci = the project's compiled interface.
      store, keys, stored = the reference store, the keys of STORED and
                            their stored entries (None: computed now).
      context = {"camb_physics", "recorded", "threads", "size", "checks",
                 "output_dir"}.

    Returns:
      nothing; the JSON, npz and text records are written and the text
      record is printed.
    """
    from shared_test_units import reference_store
    from shared_test_units.common import save_npz_deterministic

    n_points = len(points)
    # Step 1: the Table 8 scores at every point.
    scores = {}
    for label, a, b in TABLE8:
        scores[label] = []
        for index in range(n_points):
            difference = results[index][0][a] - results[index][0][b]
            scores[label].append(float(difference @ precision @ difference))
    sample = []
    boundary = []
    for index in range(n_points):
        if "targeted" == groups[index]:
            boundary.append(index)
        else:
            sample.append(index)

    # Step 2: the stored references computed in this run enter the store.
    mask = reference_store.mask_from_precision(precision=precision)
    for name in STORED:
        if stored[name] is None:
            rows = []
            for index in range(n_points):
                rows.append(results[index][0][name])
            reference_store.save(
                context=store,
                key=keys[name],
                vectors=np.vstack(rows),
                precision=precision,
                mask=mask,
            )

    # Step 3: the detail rows: the sample row with the largest joint delta
    # chi2, then the boundary rows; their vectors and split scores.
    joint = []
    for index in sample:
        joint.append(scores["joint"][index])
    largest = sample[int(np.argmax(joint))]
    detail = [largest] + boundary
    gs, gg = block_masks(
        ci=ci,
        n_data=len(precision),
    )
    stacked = []
    for index in detail:
        for name in settings:
            stacked.append(results[index][0][name])
    stacked = np.vstack(stacked)
    # coordinates where any two stored vectors differ; the omitted ones
    # carry identical predictions in every setting at every detail row
    retained = np.flatnonzero(np.any(stacked != stacked[0], axis=0))
    arrays = {
        "full_vector_indices": retained,
        "precision": precision[np.ix_(retained, retained)],
    }
    points_record = []
    for index in detail:
        split = {}
        for a, b in DETAIL_PAIRS:
            difference = results[index][0][a] - results[index][0][b]
            split[f"{a}__{b}"] = split_score(
                difference=difference,
                precision=precision,
                gs=gs,
                gg=gg,
            )
        for name in settings:
            arrays[f"row{index + 1}_{name}"] = results[index][0][name][retained]
        kind = "sample"
        if "targeted" == groups[index]:
            kind = "boundary"
        points_record.append({
            "one_based_row": index + 1,
            "kind": kind,
            "group": groups[index],
            "point": points[index],
            "scores": split,
        })
    output_dir = context["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    npz_path = os.path.join(output_dir, RECORD_NAME + ".npz")
    # fixed member times, so equal arrays give equal bytes and digest
    save_npz_deterministic(
        path=npz_path,
        arrays=arrays,
    )

    # Step 4: the JSON record.
    rows = []
    for index in range(n_points):
        row_scores = {}
        for label, unused_a, unused_b in TABLE8:
            row_scores[label] = scores[label][index]
        rows.append({
            "row": index + 1,
            "group": groups[index],
            "scores": row_scores,
        })
    sample_statistics = {}
    boundary_statistics = {}
    for label, unused_a, unused_b in TABLE8:
        sample_statistics[label] = statistics(
            values=scores[label],
            rows=sample,
        )
        boundary_statistics[label] = statistics(
            values=scores[label],
            rows=boundary,
        )
    precision_digest = hashlib.sha256(
        np.ascontiguousarray(precision).tobytes()).hexdigest()
    record = {
        "description": (
            "Joint refinement of the non-Limber cap and the integration level of "
            "the roman_real 3x2pt MCMC setting. Rows 1-50 are the broad N-models "
            "points (drawn and held); rows 51-53 are boundary points near "
            "Omega_m = 0.475, excluded from the 50-row statistics."),
        "units": (
            "All distances are delta chi2 = d^T C^-1 d with the masked inverse "
            "covariance. Full = gs + gg + cross: the two diagonal terms use the "
            "blocks of the full precision and cross = 2 d_gs^T P d_gg. The shear "
            "block does not change between settings."),
        "producer": "tests/data_vector/nonlimber_joint_refinement.py",
        "settings": {
            "camb": context["camb_physics"],
            "candidate": settings[CANDIDATE],
            "reference": settings[REFERENCE],
            "evaluated": settings,
            "likelihood_read_back": context["recorded"],
            "openmp_threads_per_mpi_rank": context["threads"],
            "mpi_ranks": context["size"],
            "keys": ("b1_cL / b2_cL: nonlimber_accuracyboost 4 / 8 and cap L at the MCMC level "
                     "(225 with the MCMC early exits, higher caps with both exits "
                     "off); l7_: integration level 7."),
        },
        "sources": {
            "point_table": {
                "path": inputs["archive"],
                "sha256": inputs["archive_sha256"],
            },
            "boundary_points": "boundary_points of the producer",
            "configuration": inputs["configuration"],
            "precision_float64_c_order_sha256": precision_digest,
            "precision_shape": list(precision.shape),
            "reference_store": reference_store.usage_lines(context=store),
        },
        "score_vectors": {
            "path": RECORD_NAME + ".npz",
            "sha256": scan.sha256_of_file(npz_path),
            "stored_coordinates": int(len(retained)),
            "usage": ("Use row<N>_<setting> vectors and precision. For two keys a, b, "
                      "d = vectors[a] - vectors[b]; delta chi2 = d @ precision @ d. "
                      "full_vector_indices maps the stored coordinates to the masked "
                      "vector; every omitted coordinate is identical in every setting "
                      "at each detail row."),
        },
        "points": points_record,
        "joint_quadrature_and_cap": {
            "method": " ".join(context["checks"]),
            "sample": sample_statistics,
            "boundary": boundary_statistics,
            "scores": rows,
        },
    }
    json_path = os.path.join(output_dir, RECORD_NAME + ".json")
    with open(json_path, "w") as stream:
        stream.write(json.dumps(record, indent=1) + "\n")

    # Step 5: the text record (Tables 8 and 9).
    camb_text = []
    for key, value in context["camb_physics"].items():
        camb_text.append(f"{key} {value}")
    lines = [
        "# joint refinement of the non-Limber cap and the integration level, "
        "roman_real 3x2pt (real space)",
        "# producer: tests/data_vector/nonlimber_joint_refinement.py",
        f"# candidate (MCMC setting): {settings[CANDIDATE]}",
        f"# reference: {settings[REFERENCE]}",
        f"# points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), 50 "
        "broad points (25 drawn, 25 held) + 3 boundary points (boundary_points)",
        f"# configuration: {inputs['configuration']}; CAMB " + ", ".join(camb_text),
        f"# threads: {context['threads']} OpenMP per process, "
        f"{context['size']} process(es)",
    ]
    for line in context["checks"]:
        lines.append("# " + line)
    for line in reference_store.usage_lines(context=store):
        lines.append("# " + line)
    lines.append("")
    lines.append("| row | 50 broad and held: max (row) / median "
                 "| 3 boundary: max (row) |")
    lines.append("|---|---|---|")
    for label, unused_a, unused_b in TABLE8:
        top = sample_statistics[label]
        edge = boundary_statistics[label]
        lines.append(f"| {label} | {top['max']:.3g} ({top['row']}) / "
                     f"{top['median']:.3g} | {edge['max']:.3g} ({edge['row']}) |")
    lines.append("")
    lines.append("| detail row | pair | full | gs | gg | cross |")
    lines.append("|---|---|---|---|---|---|")
    for entry in points_record:
        for pair, split in entry["scores"].items():
            lines.append(f"| {entry['one_based_row']} | {pair} | {split['full']:.3g} | "
                         f"{split['gs']:.3g} | {split['gg']:.3g} | "
                         f"{split['cross']:.3g} |")
    text_path = os.path.join(output_dir, RECORD_NAME + ".txt")
    with open(text_path, "w") as stream:
        stream.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"records written: {json_path}, {npz_path}, {text_path}", flush=True)


def look_up_references(
    inputs,  # the return value of scan.load_scan_inputs
    points,  # the 53 points
    settings,  # the resolve_settings dictionary
    precision,  # (n_data, n_data) masked inverse covariance
    recompute,  # True: --recompute-references
    old_points=None,  # the 53 points of an older table, or None
):
    """Open the store and look up the STORED settings (rank 0 only).

    Arguments:
      inputs, points, settings = the inputs of the run.
      precision = the masked inverse covariance of the model.
      recompute = True turns every lookup into a miss.

      old_points = with --reuse-rows-from, the 53 points of the old table;
                   a missing entry then takes the stored vectors of the
                   rows both tables share (reference_store.reuse_rows).

    Returns:
      (store, keys, stored, partial): the store context, {name: key},
      {name: entry or None} and {name: {row index: vector}} of the rows
      reused from the old entries (empty without old_points).

    Raises:
      ValueError from reference_store.check_entry when a stored entry
      does not belong to this model's data.
    """
    from shared_test_units import reference_store

    store = reference_store.open_store(
        tests_dir=scan.TESTS_DIR,
        producer=os.path.abspath(__file__),
        recompute=recompute,
    )
    keys = {}
    stored = {}
    partial = {}
    for name in STORED:
        keys[name] = reference_key(
            store=store,
            inputs=inputs,
            points=points,
            setting=settings[name],
            name=name,
        )
        stored[name] = reference_store.lookup(
            context=store,
            key=keys[name],
        )
        print(f"reference store, {name}: {keys[name]['reason']}", flush=True)
        if stored[name] is not None:
            reference_store.check_entry(
                entry=stored[name],
                precision=precision,
                mask=reference_store.mask_from_precision(precision=precision),
                count=len(points),
            )
        elif old_points is not None:
            old_key = reference_key(
                store=store,
                inputs=inputs,
                points=old_points,
                setting=settings[name],
                name=name,
            )
            reused = reference_store.reuse_rows(
                context=store,
                old_key=old_key,
                old_points=old_points,
                new_points=points,
            )
            if reused is not None:
                if (reused["precision_sha256"]
                        != reference_store.precision_digest(precision=precision)
                        or not np.array_equal(
                            reused["mask"],
                            reference_store.mask_from_precision(precision=precision))):
                    raise ValueError(f"{reused['file']} belongs to other data")
                partial[name] = reused["rows"]
            print(f"reference store, {name}: {len(partial.get(name, {}))} rows "
                  f"reused from the old points ({old_key['reason']})", flush=True)
    return store, keys, stored, partial


def dry_run(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n_data, n_data) masked inverse covariance
    point,  # the first point
    settings,  # the resolve_settings dictionary
    n_points,  # number of points of the full run
    threads,  # OpenMP threads per process
):
    """Run the checks and time every setting at the first point; write nothing.

    Arguments:
      model, ci, like, read_vector = the model and its interface.
      precision = the masked inverse covariance (block_masks reads its size).
      point = the first point.
      settings = the resolve_settings dictionary.
      n_points = number of points of the full run.
      threads = the OpenMP thread count of the run.

    Returns:
      nothing; prints the checks, the timings and the estimated cost.
    """
    start = time.perf_counter()
    initialization = check_initialization(
        model=model,
        ci=ci,
        like=like,
        read_vector=read_vector,
        point=point,
        production=settings[CANDIDATE],
    )
    cobaya_seconds = time.perf_counter() - start
    print(initialization, flush=True)
    n_eff = applied_physics(
        model=model,
        ci=ci,
        threads=threads,
    )
    print(f"N_eff applied by CAMB: {n_eff}", flush=True)
    print(check_leftover_state(
        ci=ci,
        like=like,
        read_vector=read_vector,
        settings=settings,
    ), flush=True)
    gs, gg = block_masks(
        ci=ci,
        n_data=len(precision),
    )
    shear = len(precision) - int(gs.sum()) - int(gg.sum())
    print(f"blocks: {len(precision)} entries, cosmic shear {shear}, "
          f"gamma_t {int(gs.sum())}, w(theta) {int(gg.sum())}", flush=True)
    # one untimed pass, so first-time allocations stay out of the times
    for name in settings:
        vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
    timing = {}
    for name in settings:
        start = time.perf_counter()
        vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
        timing[name] = time.perf_counter() - start
    # per point: the Cobaya evaluation, every setting and the restore check
    per_point = cobaya_seconds + sum(timing.values()) + timing[CANDIDATE]
    stored_cost = 0.0
    for name in STORED:
        stored_cost += timing[name]
    print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s")
    for name in settings:
        print(f"  {name}: {timing[name]:.2f} s")
    print(f"estimated cost: {per_point:.1f} s per point, "
          f"{per_point * n_points / 60:.1f} min for {n_points} points in one process "
          f"({(per_point - stored_cost) * n_points / 60:.1f} min when the level-7 "
          "vectors are stored); divide by the number of MPI processes", flush=True)
    print("dry run: nothing written", flush=True)


def main():
    """Run the comparison (or the dry run).

    Returns:
      the exit status, 0 on success.

    Raises:
      RuntimeError when a process failed (MPI: on every process).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir",
                        default=os.path.join(os.path.dirname(scan.TESTS_DIR), "chains",
                                             "nonlimber_joint_refinement"),
                        help="folder of the three records (default "
                             "chains/nonlimber_joint_refinement in the project; "
                             "tests/data_vector/figures writes the published records)")
    parser.add_argument("--recompute-references", action="store_true",
                        help="compute the level-7 vectors again")
    parser.add_argument("--dry-run", action="store_true",
                        help="check and time every setting at the first point; "
                             "write nothing")
    parser.add_argument("--mpi", action="store_true",
                        help="split the points over the MPI processes of mpirun")
    parser.add_argument("--reuse-rows-from", default=None,
                        help="previous broad point table: reuse the stored level-7 "
                             "vectors of the rows it shares with the current one")
    args = parser.parse_args()
    if args.dry_run and args.mpi:
        parser.error("--dry-run runs in one process; drop --mpi")
    communicator = None
    rank = 0
    size = 1
    if args.mpi:
        from mpi4py import MPI

        communicator = MPI.COMM_WORLD
        rank = communicator.Get_rank()
        size = communicator.Get_size()
    threads = int(os.environ["OMP_NUM_THREADS"])

    # Step 1: the configuration, the 50 broad points, the boundary points
    # and the CAMB physics check (golden rule 13).
    scan.prepare_environment()
    inputs = scan.load_scan_inputs(bank="broad")
    camb_physics = scan.check_camb_physics(
        info=inputs["info"],
        configuration=inputs["configuration"],
    )
    # plain floats, so the record and the store keys hold JSON numbers
    points = []
    for point in inputs["points"]:
        values = {}
        for name, value in point.items():
            values[name] = float(value)
        points.append(values)
    groups = []
    for held in inputs["held"]:
        if held:
            groups.append("held")
        else:
            groups.append("drawn")
    names = sorted(points[0])
    for boundary in boundary_points(points=points[:len(inputs['held'])],
                                    held=inputs["held"]):
        if sorted(boundary) != names:
            raise ValueError("a boundary point does not name the sampled parameters "
                             f"of the broad points: "
                             f"{sorted(set(boundary) ^ set(names))}")
        points.append(dict(boundary))
        groups.append("targeted")

    # Step 2: the model, the read-back and the settings.
    with scan.build_model(info=inputs["info"]) as model:
        like = model.likelihood[inputs["likelihood"]]
        recorded = {}
        for key in MCMC_KEYS:
            recorded[key] = getattr(like, key)
        for key, expected in REQUIRED_PROJECTION.items():
            if recorded[key] != expected:
                raise ValueError(f"the example runs {key} = {recorded[key]}; the joint "
                                 f"refinement compares the FKEM projection ({key} = "
                                 f"{expected})")
        settings = resolve_settings(mcmc=recorded)
        (
            ci,
            read_vector,
            precision,
            space,
        ) = scan.vector_reader(model=model)
        if "real" != space:
            raise ValueError("the joint refinement scores the real-space vector")
        # every point inside the prior (hard cuts included) before any
        # evaluation: an outside point stops the run at its turn otherwise
        for index in range(len(points)):
            if not np.isfinite(model.logprior(points[index])):
                raise ValueError(f"point {index + 1} ({groups[index]}) lies outside "
                                 f"the prior of {inputs['configuration']}: "
                                 f"{points[index]}")

        # Step 3: the stored level-7 vectors. Rank 0 looks them up and every
        # process receives them, with any failure, so no process waits
        # forever on a rank-0 error.
        store = None
        keys = {}
        stored = {}
        partial = {}
        for name in STORED:
            stored[name] = None
        old_points = None
        if args.reuse_rows_from is not None:
            from shared_test_units.reference_store import read_point_table

            old_points = read_point_table(args.reuse_rows_from)
            for boundary in boundary_points(info=inputs["info"]):
                old_points.append(boundary)
        failure = None
        if 0 == rank:
            try:
                (
                    store,
                    keys,
                    stored,
                    partial,
                ) = look_up_references(
                    inputs=inputs,
                    points=points,
                    settings=settings,
                    precision=precision,
                    recompute=args.recompute_references,
                    old_points=old_points,
                )
            except Exception as error:
                if communicator is None:
                    raise
                traceback.print_exc()
                failure = f"rank 0: {type(error).__name__}: {error}"
        if communicator is not None:
            stored, partial, failure = communicator.bcast((stored, partial, failure),
                                                          root=0)
        if failure is not None:
            raise RuntimeError(f"the reference lookup failed: {failure}")
        print(f"plan: {len(points)} points (50 broad of {inputs['archive']} + 3 "
              f"boundary), {len(settings)} settings per point, {threads} OpenMP "
              f"threads x {size} process(es)", flush=True)
        for name, setting in settings.items():
            print(f"  {name}: {setting}", flush=True)
        camb_text = []
        for key, value in camb_physics.items():
            camb_text.append(f"{key} {value}")
        print("CAMB: " + ", ".join(camb_text), flush=True)

        if args.dry_run:
            dry_run(
                model=model,
                ci=ci,
                like=like,
                read_vector=read_vector,
                precision=precision,
                point=points[0],
                settings=settings,
                n_points=len(points),
                threads=threads,
            )
            return 0

        # Step 4: this process's points: rank, rank + size, ...
        local = {}
        checks = []
        failure = None
        try:
            for index in range(rank, len(points), size):
                start = time.perf_counter()
                row = {}
                for name in STORED:
                    if stored[name] is not None:
                        row[name] = stored[name]["vectors"][index]
                    elif index in partial.get(name, {}):
                        row[name] = partial[name][index]
                if not local:
                    checks.append(check_initialization(
                        model=model,
                        ci=ci,
                        like=like,
                        read_vector=read_vector,
                        point=points[index],
                        production=settings[CANDIDATE],
                    ))
                    camb_physics["N_eff applied"] = applied_physics(
                        model=model,
                        ci=ci,
                        threads=threads,
                    )
                    checks.append(check_leftover_state(
                        ci=ci,
                        like=like,
                        read_vector=read_vector,
                        settings=settings,
                    ))
                local[index] = scan_point(
                    model=model,
                    ci=ci,
                    like=like,
                    read_vector=read_vector,
                    point=points[index],
                    settings=settings,
                    stored=row,
                )
                print(f"  rank {rank}: point {index + 1}/{len(points)} "
                      f"({time.perf_counter() - start:.1f} s)", flush=True)
        except Exception as error:
            if communicator is None:
                raise
            # every process must reach the gather below, or the others wait
            traceback.print_exc()
            failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores and writes the records (the model stays
        # open: block_masks reads the compiled interface).
        gathered = [(local, failure, checks, camb_physics)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                results = {}
                for part_local, part_failure, part_checks, part_physics in gathered:
                    if part_failure is not None:
                        raise RuntimeError(f"the run failed: {part_failure}")
                    results.update(part_local)
                    if part_checks:
                        checks = part_checks
                        camb_physics = part_physics
                if len(results) != len(points):
                    raise RuntimeError(f"{len(points) - len(results)} points have "
                                       "no result")
                summarize(
                    results=results,
                    inputs=inputs,
                    points=points,
                    groups=groups,
                    settings=settings,
                    precision=precision,
                    ci=ci,
                    store=store,
                    keys=keys,
                    stored=stored,
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "threads": threads,
                        "size": size,
                        "checks": checks,
                        "output_dir": os.path.abspath(args.output_dir),
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
    if 0 > status:
        raise RuntimeError("rank 0 could not write the records (traceback above)")
    return status


if "__main__" == __name__:
    sys.exit(main())
