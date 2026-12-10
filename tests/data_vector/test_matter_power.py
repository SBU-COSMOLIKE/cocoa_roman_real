"""Matter-power models, baryonic feedback and numerical accuracy."""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
from pathlib import Path
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Baryonic feedback accuracy checks BF0-BF7: default vs high accuracy.
#
# The class these checks live in is built by the shared factory
# baryon_accuracy_suite (cosmolike_core/shared_test_units/suites.py), and
# what each check means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each check evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method and reports the advisory delta
#
#     delta chi2 = (m_default - m_high)^T C^-1 (m_default - m_high),
#
# using the same survey inverse covariance for both predictions, and
# BF0 scans the accuracy knobs one at a time with the Akino SP(k)
# method on. The methods and their fixed parameter points live in
# cocoa_test_utils.BARYON_METHODS and BARYON_POINT_OVERRIDES.
#
# This file adds to test_accuracy.py and does not replace or modify
# it. Two evaluations per check, one of them at high accuracy: expect
# minutes per check. To run only this file (from the Cocoa/ folder,
# cocoa environment active, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonAccuracyAdvisory = u.baryon_accuracy_suite(u)


# Baryonic feedback drift tests and the EMUL2 provider check.
#
# The class these tests live in is built by the shared factory
# baryon_drift_suite (cosmolike_core/shared_test_units/suites.py), and what
# each test means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each test evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method, against that method's frozen data vector (written at freeze
# time by generate_frozen_reference.py --baryons, when the chi2 against
# it was zero by construction), so the assertion
#
#     chi2 <= chi2_tolerance
#
# pins the whole feedback pipeline against drift. The methods and their
# fixed parameter points live in cocoa_test_utils.BARYON_METHODS and
# BARYON_POINT_OVERRIDES.
#
# The EMUL2 check uses an injected theory block to isolate how the likelihood
# applies the factors to nonlinear power and handles an invalid result.
#
# One evaluation per drift test: expect minutes per test. To run only this
# file (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonDrift = u.baryon_drift_suite(u)


def test_emul2_applies_external_baryon_suppression():
    """Check the Roman real space shear sampler with known nonlinear power ratios.

    The test provider supplies unity or a ratio that varies across the
    requested grid. At fixed cosmology the factor at a chosen node must
    scale nonlinear power and leave linear power unchanged. A zero factor
    must raise before CosmoLike's tables are updated.
    """
    import numpy as np
    import pytest
    from cobaya.model import get_model
    from cobaya.theory import Theory
    from cobaya.yaml import yaml_load_file
    import cosmolike_roman_real_interface as ci

    class FixedSuppression(Theory):
        """Supply known power ratios on the grid requested by the likelihood."""

        params = {"feedback_factor": None}

        def must_provide(self, **requirements):
            """Store the redshifts and wavenumbers passed by Cobaya."""
            super().must_provide(**requirements)
            self.grid = requirements["baryon_suppression"]

        def get_can_provide(self):
            """Advertise the product the likelihood reads."""
            return ["baryon_suppression"]

        def calculate(
            self,
            state,  # Cobaya state receiving the baryon-suppression table
            want_derived=True,  # Cobaya derived-output request, unused here
            **params_values_dict,  # sampled feedback_factor used to construct the table
        ):
            """Write the sampled factor's table into the Cobaya state."""
            factor = params_values_dict["feedback_factor"]
            rows = {}
            k = self.grid["k"]
            for z in self.grid["z"]:
                if 1.0 == factor:
                    rows[z] = np.ones_like(k)
                else:
                    rows[z] = factor * (1.0 + 0.005 * z + 0.02 * np.log10(k))
            state["baryon_suppression"] = rows

    project = Path(__file__).resolve().parents[2]
    # the baseline copy (or the --yamls file), never the user's example
    info = yaml_load_file(str(project / u.test_yaml("EXAMPLE_EMUL2_EVALUATE1.yaml")))
    point = info.pop("sampler")["evaluate"]["override"]
    info.pop("output")
    # the zero factor must reach pytest as a ValueError: Cobaya turns an
    # error into a rejected point when stop_at_error is False, as this
    # example ships it
    info["stop_at_error"] = True
    info["likelihood"]["roman_real.cosmic_shear"]["external_baryon_suppression"] = True
    info["theory"]["fixed_suppression"] = {"external": FixedSuppression}
    info["params"]["feedback_factor"] = {"prior": {"min": -0.5, "max": 1.5}}
    point["feedback_factor"] = 1.0

    with get_model(info) as model:
        assert "camb" not in model.theory
        likelihood = model.likelihood["roman_real.cosmic_shear"]
        grid = likelihood.get_requirements()["baryon_suppression"]
        redshift = grid["z"][25]
        k_index = 987
        # Convert the requested node to CosmoLike's (c/H0)^-1 units.
        k = grid["k"][k_index] * 299792.458 / point["H0"]
        a = 1.0 / (1.0 + redshift)
        unity = model.logposterior(point, cached=False)
        assert np.isfinite(unity.logpost)
        linear = ci.p_lin(k=k, a=a)
        nonlinear = ci.Pdelta(k=k, a=a)

        point["feedback_factor"] = 0.8
        suppressed = model.logposterior(point, cached=False)
        assert np.isfinite(suppressed.logpost)
        assert ci.p_lin(k=k, a=a) == linear
        rows = model.provider.get_result("baryon_suppression")
        expected = rows[redshift][k_index] * nonlinear
        scaled_power = ci.Pdelta(k=k, a=a)
        np.testing.assert_allclose(scaled_power, expected)
        assert scaled_power != nonlinear
        assert not np.array_equal(suppressed.loglikes, unity.loglikes)

        point["feedback_factor"] = 0.0
        with pytest.raises(ValueError, match="Invalid baryon suppression"):
            model.logposterior(point, cached=False)
        assert ci.Pdelta(k=k, a=a) == scaled_power

        point["feedback_factor"] = 1.0
        restored = model.logposterior(point, cached=False)
        np.testing.assert_array_equal(restored.loglikes, unity.loglikes)
        assert ci.Pdelta(k=k, a=a) == nonlinear


# Unit test 19: the OpenMP race check with EuclidEmulator2 on.
#
# Cocoa pins a modified EuclidEmulator2 (the EE2_GIT_COMMIT of
# set_installation_options.sh): OpenMP threading, a 1,010-redshift
# capacity, the get_boost2 API with a pre-built emulator, memory-leak
# fixes, and a bilinear interpolation with a border fix (the
# repository's README, external_modules/code/euclidemu2/README.md,
# documents them).
#
# The test is the race check with EE2 on: the fiducial evaluated
# fresh and again as the 10th of 10 cosmologies on one model
# instance, with the nonlinear P(k) from EE2 (non_linear_emul: 1).
# EE2's compute is OpenMP-threaded, so leaked state or a thread race
# inside it shifts the second fiducial value; the two must agree
# within RACE_TOLERANCE (1e-4).
#
# The physics gate on the modifications (the unmodified build compiled
# side by side at test time and scored against the installed one) runs
# as test 18 of the lsst_y1 project (its tests/data_vector/test_matter_power.py);
# the numbers are shared, so it is not repeated here.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestEE2Race

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestEE2Race = u.ee2_suite(
    u,
    name="TestEE2Race",
    race=(
        'test_x19_ee2_race_ten_in_a_row',
        19,
        'example1',
        'example1 (cosmic shear, NLA+EE2)',
    ),
)


# NL1. example1 (cosmic shear): the comparison under the cosmic-shear
#      masked inverse covariance.
# NL2. example2 (3x2pt): the same comparison on the 3x2pt likelihood,
#      so the nonlinear power is also scored inside galaxy clustering
#      and galaxy-galaxy lensing, under the 3x2pt covariance.
#
# There is no pass/fail: the numbers say how much of the statistical
# error budget the Halofit-vs-emulator difference consumes under the
# chosen scale cuts, that is, whether Halofit can be used in a real-data
# analysis with this mask. The checks read the --mask option of the
# comparison sweeps (conftest.py): --mask=frozen (the default) keeps
# the frozen contract's example1.mask scale cuts, --mask=ones keeps
# every data point (no scale cuts).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestHalofitVsEE2
#
#     python -m pytest ./projects/roman_real/tests/data_vector/test_matter_power.py::TestHalofitVsEE2 --mask=ones
#
# On this project NL2 does not run under --mask=ones: cosmolike
# rejects the all-ones covariance as not positive definite (the
# README records the measurement).

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestHalofitVsEE2 = u.nonlinear_suite(
    u,
    name="TestHalofitVsEE2",
    cases=(
        (
            'test_nl1_halofit_vs_ee2_cosmic_shear',
            'NL1',
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_nl2_halofit_vs_ee2_3x2pt',
            'NL2',
            'example2',
            'example2 (3x2pt',
        ),
    ),
)


if "__main__" == __name__:
    if "--ee2-benchmark" in sys.argv[1:] or "--redraw-ee2" in sys.argv[1:]:
        from shared_test_units.ee2_benchmark import main

        main(u, sys.argv[1:])
    elif "--redraw" in sys.argv[1:]:
        import argparse
        from shared_test_units.figures import redraw_nonlinear_comparison

        parser = argparse.ArgumentParser(description="Redraw the nonlinear comparison.")
        parser.add_argument(
            "--redraw",
            type=Path,
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        print(redraw_nonlinear_comparison(directory=parser.parse_args().redraw))
    else:
        unittest.main(verbosity=2)
