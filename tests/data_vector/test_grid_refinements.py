"""Check the four grid refinements of the grid checks.

Each refinement is an integer r that multiplies the intervals of one grid
on top of the global accuracyboost:
  - pk_z_refinement: the z nodes of the P(k, z) tables (Python);
  - pk_k_refinement: the k nodes of the same tables (Python);
  - lensing_efficiency_refinement: the scale-factor grid of the
    lensing-efficiency tables, Ntable.N_a (C);
  - fastpt_refinement: the C FAST-PT output k grid (C).
The checks:
  1. at r = 1, accuracyboost 1, 2 and 3 give the node counts of the code
     before the refinements, and at accuracyboost 2 each r multiplies the
     intervals the boost sets (the boost stays a global knob);
  2. invalid values stop with a message that names the key; the C setters
     exit the process, so those calls run in a separate interpreter;
  3. on the frozen 3x2pt TATT configuration, r = 1, then 8, then 1 (A/B/A)
     gives two identical vectors bit for bit and a different one between.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python -m pytest -s -v projects/roman_real/tests/data_vector/test_grid_refinements.py
"""

import os
import subprocess
import sys
from types import SimpleNamespace

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u

import numpy as np
import pytest
from shared_test_units.projection_suites import _interface, _masked_vector_fn

# The node counts of the code before the refinements, at accuracyboost 1,
# 2 and 3: N_a = (256 - 1) m + 1 with m the boost rounded up to a power of
# two; the FAST-PT output grid 1100 + 200 int(boost - 1); the P(k, z) z
# nodes 105 m + 34 m + 1; the k nodes int(1250 + 250 boost).
BOOST_COUNTS = {
    1.0: {"n_a": 256, "fastpt": 1100, "pk_z": 140, "pk_k": 1500},
    2.0: {"n_a": 511, "fastpt": 1300, "pk_z": 279, "pk_k": 1750},
    3.0: {"n_a": 1021, "fastpt": 1500, "pk_z": 557, "pk_k": 2000},
}
# At accuracyboost 2 with r = 2 each grid doubles the intervals of the
# boost-2 grid (for pk_z this is the boost-4 count).
BOOST2_R2_COUNTS = {"n_a": 1021, "fastpt": 2600, "pk_z": 557, "pk_k": 3499}


def _pk_counts(
    boost,  # accuracyboost
    z_refinement,  # pk_z_refinement
    k_refinement,  # pk_k_refinement
):
    """Return (z nodes, k nodes) of set_pk_grids for these settings.

    set_pk_grids reads only these attributes and the logger, so it runs on
    a plain namespace standing in for the likelihood object.
    """
    from cobaya.log import get_logger
    from cobaya.likelihoods.roman_real._cosmolike_prototype_base import (
        _cosmolike_prototype_base,
    )

    like = SimpleNamespace(
        accuracyboost=boost,
        pk_z_refinement=z_refinement,
        pk_k_refinement=k_refinement,
        log=get_logger("test_grid_refinements"),
    )
    _cosmolike_prototype_base.set_pk_grids(like)
    return like.len_z_interp_2D, like.len_log10k_interp_2D


def _set_boost(
    ci,  # the compiled interface
    boost,  # accuracyboost
):
    """Call init_accuracy_boost with level 0 and unit probe multipliers."""
    ci.init_accuracy_boost(
        accuracy_boost=boost,
        integration_accuracy=0,
        integration_accuracy_ss=1.0,
        integration_accuracy_gs=1.0,
        integration_accuracy_gg=1.0,
    )


def _c_counts(
    ci,  # the compiled interface
    boost,  # accuracyboost
    refinement,  # both C refinements
    setter_first,  # True calls the refinement setters before the boost
):
    """Return (N_a, FAST-PT output nodes) of a fresh setup."""
    ci.initial_setup()
    if setter_first:
        ci.init_lensing_efficiency_refinement(refinement=refinement)
        ci.init_fastpt_refinement(refinement=refinement)
    _set_boost(ci=ci, boost=boost)
    if not setter_first:
        ci.init_lensing_efficiency_refinement(refinement=refinement)
        ci.init_fastpt_refinement(refinement=refinement)
    return ci.get_lensing_efficiency_nodes(), ci.get_fastpt_nodes()


def test_boost_still_raises_every_grid():
    """At r = 1 the boost gives the old counts; at boost 2, r multiplies them."""
    u.require_cocoa_environment()
    ci = _interface(u)
    # Step 1: r = 1 at boosts 1, 2 and 3, with the setters before and after
    # the boost call
    for boost, counts in BOOST_COUNTS.items():
        assert (counts["pk_z"], counts["pk_k"]) == _pk_counts(boost, 1, 1), boost
        for setter_first in (True, False):
            assert (counts["n_a"], counts["fastpt"]) == _c_counts(
                ci=ci,
                boost=boost,
                refinement=1,
                setter_first=setter_first,
            ), (boost, setter_first)
    # Step 2: r = 2 on top of boost 2
    assert (BOOST2_R2_COUNTS["pk_z"], BOOST_COUNTS[2.0]["pk_k"]) == _pk_counts(2.0, 2, 1)
    assert (BOOST_COUNTS[2.0]["pk_z"], BOOST2_R2_COUNTS["pk_k"]) == _pk_counts(2.0, 1, 2)
    for setter_first in (True, False):
        assert (BOOST2_R2_COUNTS["n_a"], BOOST2_R2_COUNTS["fastpt"]) == _c_counts(
            ci=ci,
            boost=2.0,
            refinement=2,
            setter_first=setter_first,
        ), setter_first
    # Step 3: a refinement survives repeated boost calls; a new setup resets it
    ci.initial_setup()
    ci.init_lensing_efficiency_refinement(refinement=4)
    _set_boost(ci=ci, boost=1.0)
    _set_boost(ci=ci, boost=2.0)
    assert (511 - 1)*4 + 1 == ci.get_lensing_efficiency_nodes()
    ci.initial_setup()
    assert 256 == ci.get_lensing_efficiency_nodes()
    assert 1100 == ci.get_fastpt_nodes()


@pytest.mark.parametrize("key", ["pk_z_refinement", "pk_k_refinement"])
@pytest.mark.parametrize("value", [0, -1, 1.5])
def test_python_refinement_rejects_invalid(key, value):
    """A P(k, z) refinement that is not a positive integer stops set_pk_grids."""
    from cobaya.log import LoggedError

    settings = {"pk_z_refinement": 1, "pk_k_refinement": 1}
    settings[key] = value
    with pytest.raises(LoggedError):
        _pk_counts(1.0, settings["pk_z_refinement"], settings["pk_k_refinement"])


@pytest.mark.parametrize("setter", ["init_fastpt_refinement",
                                    "init_lensing_efficiency_refinement"])
@pytest.mark.parametrize("value", [0, 17])
def test_c_refinement_rejects_invalid(setter, value):
    """A C refinement outside 1-16 stops the process with a message naming the setter."""
    u.require_cocoa_environment()
    ci = _interface(u)
    # the setter calls exit(1), so it runs in a separate interpreter
    code = (f"import sys; sys.path.insert(0, {os.path.dirname(ci.__file__)!r}); "
            f"import {ci.__name__} as ci; ci.initial_setup(); "
            f"ci.{setter}(refinement={value})")
    worker = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert 0 != worker.returncode
    message = worker.stdout + worker.stderr
    assert setter in message and "must be an integer in [1, 16]" in message
    # a float is not converted to an integer: the binding raises TypeError
    with pytest.raises(TypeError):
        getattr(ci, setter)(refinement=2.0)


def test_refinements_leave_no_state():
    """r = 1, 8, 1 (A/B/A) on frozen 3x2pt TATT: equal ends bit for bit, a changed middle."""
    u.require_cocoa_environment()
    ci = _interface(u)
    read = _masked_vector_fn(u, ci)
    info = u.load_frozen_info(example="example2", tatt=True)
    with u.make_model(info) as model:
        like = model.likelihood[u.EXAMPLES["example2"]["likelihood"]]
        u.evaluate_chi2(model, u.build_point(model=model, example="example2", tatt=True))
        baseline = np.array(read(), dtype="float64")

        def python_key(key):
            # the P(k, z) keys: new nodes, then the tables again from the
            # CAMB results of the evaluation above
            def apply(value):
                setattr(like, key, value)
                like.set_pk_grids()
                like.set_cosmo_related()
            return apply

        setters = {
            "pk_z_refinement": python_key("pk_z_refinement"),
            "pk_k_refinement": python_key("pk_k_refinement"),
            "lensing_efficiency_refinement":
                lambda value: ci.init_lensing_efficiency_refinement(refinement=value),
            "fastpt_refinement": lambda value: ci.init_fastpt_refinement(refinement=value),
        }
        for key, apply in setters.items():
            apply(1)
            first = np.array(read(), dtype="float64")
            apply(8)
            other = np.array(read(), dtype="float64")
            apply(1)
            again = np.array(read(), dtype="float64")
            print(f"  {key}: r = 1, 8, 1: max |change| at 8 "
                  f"{np.max(np.abs(other - first)):.3e}", flush=True)
            assert np.array_equal(first, baseline), key
            assert not np.array_equal(first, other), key
            assert np.array_equal(first, again), key
