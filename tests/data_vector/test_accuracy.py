"""Accuracy advisory checks A1-A6: default vs high-accuracy settings.

Every reference in this suite is computed with the examples' default
numerical settings. These checks answer: how much numerical error do
those defaults carry? Each one re-evaluates a frozen configuration at
its frozen point with the numerical knobs pushed far beyond the
defaults (cosmolike: accuracyboost 3, internal_accuracyboost 2,
integration_accuracy 10, lmax 200000, kmax_boltzmann 40; CAMB:
AccuracyBoost 2.0, k_per_logint 50, kmax 50; the exact values live in
cocoa_test_utils.HIGH_ACCURACY_*) and reports

    delta chi2 = chi2(high accuracy) - chi2(default, frozen)

There is no pass/fail: how much numerical error an analysis tolerates
is a judgment call. The six checks cover the three probes with both
IA models:

  A1. cosmic shear (example1), NLA      A2. cosmic shear, TATT
  A3. 2x2pt (example2_2x2pt), NLA       A4. 2x2pt, TATT
  A5. 3x2pt (example2), NLA             A6. 3x2pt, TATT

A0, the K scan, runs first: each knob of
cocoa_test_utils.ACCURACY_KNOBS alone on example2 (NLA), so a large
delta can be attributed to the knob causing it.

The TATT checks evaluate against their configuration's
TATT-generated data vector (written at freeze time), so the
chi2 sits at a minimum and the delta is a stable, quadratic response
instead of a linear one.

Two more checks live in this file. test_ax99_nmodels (the N-random-models
check) repeats the default-vs-high comparison at 50 points drawn from the
priors of EXAMPLE_EVALUATE2.yaml (3x2pt, NLA). Its high-accuracy vectors
are read from frozen/nmodels_example2.npz, and each delta is the
quadratic distance (d_default - d_high)^T C^-1 (d_default - d_high)
between the two predictions at the same point, C being the masked survey
covariance. It is advisory too: cocoa_test_utils sets no NMODELS_LIMIT.
TestAccuracyBoundaries runs in seconds: it checks that the compiled
library accepts every valid integration_accuracy level and stops with a
clear message outside [-126, 126].

A high-accuracy evaluation takes minutes, not seconds: the whole file
is far slower than the rest of the suite. To run only this file (from
the Cocoa/ folder, cocoa environment active, start_cocoa.sh sourced):

    python -m pytest ./projects/roman_real/tests/data_vector/test_accuracy.py

and to run the rest of the suite without it:

    python -m pytest ./projects/roman_real/tests --ignore \\
        ./projects/roman_real/tests/data_vector/test_accuracy.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)


class TestAccuracyBoundaries(unittest.TestCase):
    """Check the integration_accuracy range before any costly evaluation.

    integration_accuracy is a signed integer level; integrals use its
    absolute value, and -1 is the level the likelihood requests on its
    emulated-data-vector route (use_emulator = 1). The galaxy cross-bin
    rule places min(128 + 64 L, 8192) quadrature nodes per interval at
    level L, so it keeps refining up to L = 126, where it reaches the
    8192-node cap. The native init_accuracy_boost therefore accepts
    -126 <= L <= 126 and stops the process with "must be in [-126, 126]"
    outside that range.

    Each trial imports the actual project binary in a separate process
    (subprocess.run): the native check calls exit(1), which inside
    pytest's own process would end the whole test run.
    """

    def test_integration_levels(self):
        """Accept levels inside [-126, 126] and reject 127 and -127.

        The levels -1, 0, 10, 62, 126 and -126 must exit with status 0;
        127 and -127 must exit with a nonzero status and print the native
        message. A failure on an accepted level means the compiled library
        rejects a valid setting; a failure on 127 or -127 means the range
        check is missing. Look first at init_accuracy_boost in
        cosmolike_core/cosmolike/generic_interface.cpp, then rebuild the
        project interface.
        """
        from pathlib import Path
        import subprocess

        interface = Path(__file__).resolve().parents[2] / "interface"
        code = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import cosmolike_roman_real_interface as ci\n"
            "ci.initial_setup()\n"
            "ci.init_accuracy_boost(accuracy_boost=1.0, "
            "integration_accuracy=int(sys.argv[2]))\n"
        )
        # code is a small Python program run with python -c; sys.argv[1]
        # is the interface folder and sys.argv[2] the level under test.
        # subTest reports each level separately, so one bad level does not
        # hide the others.
        for level in (
            -1,
            0,
            10,
            62,
            126,
            -126,
            127,
            -127,
        ):
            with self.subTest(level=level):
                result = subprocess.run(
                    args=[
                        sys.executable,
                        "-c",
                        code,
                        str(interface),
                        str(level),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if 126 >= abs(level):
                    self.assertEqual(
                        result.returncode,
                        0,
                        result.stderr,
                    )
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "must be in [-126, 126]",
                        result.stdout + result.stderr,
                    )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    unittest.main(verbosity=2)
