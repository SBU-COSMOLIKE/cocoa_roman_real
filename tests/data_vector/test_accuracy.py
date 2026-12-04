"""Check numerical accuracy of the Roman real-space predictions.

A0 varies one numerical setting at a time for the 3×2pt NLA fiducial.
A1–A6 compare ordinary and refined settings for cosmic shear, 2×2pt and
3×2pt with NLA and TATT. Each reports delta.T @ precision @ delta from
the two theory vectors at the same parameters and frozen survey mask.

AX99 compares the ordinary predictions at 50 common draws with their
saved pushed predictions. The native quadrature test holds CAMB fixed
and compares nine native settings with level 7 at ten distinct draws.
This broad-tail diagnostic reports which tested settings meet the target.
The ordinary setting is checked separately on 25 complete Fisher-focused
draws for each shear and joint intrinsic-alignment prescription.
The boundary check tests the accepted native integration levels.

Run from the activated Cocoa directory:

    python -m pytest -s projects/roman_real/tests/data_vector/test_accuracy.py
"""

import os
import sys

if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
if sys.argv[1:2] == ["diagnose"]:
    os.environ["COBAYA_NOMPI"] = "1"
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        diagnostic_mpi = sys.argv[1:2] == ["diagnose"] and "--mpi" in sys.argv
        if not native_mpi and not diagnostic_mpi:
            raise SystemExit("MPI launch requires --native-mpi or diagnose --mpi.")

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import numpy as np
import pytest
import shared_test_units as cct
from shared_test_units import projection_suites
from shared_test_units.suites import nmodels_draw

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


# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}

def _native_points():
    """Choose separate high-clustering-amplitude and high-IA Roman states.

    All fifty Roman draws vary the cosmology and nuisances. Select the five
    largest fiducial-normalized galaxy clustering amplitudes, followed by
    the five largest NLA redshift exponents among the remaining points.
    Stable sorting breaks ties by original row order.
    """
    points, held = nmodels_draw(u=u, example="example2")
    assert 50 == len(points) and not any(held)
    table, _ = u.NMODELS_POINT_TABLES["example2"]
    with np.load(os.path.join(u.TESTS_DIR, table), allow_pickle=False) as saved:
        seeds = saved["seeds"].copy()
    fiducial = u.load_frozen_point("example2")
    amplitudes = [
        cct.largest_amplitude_ratio(point=point, fiducial=fiducial)
        for point in points
    ]
    rows = sorted(range(len(points)), key=amplitudes.__getitem__, reverse=True)[:5]
    remaining = [index for index in range(len(points)) if index not in rows]
    exponents = [point["roman_A1_2"] for point in points]
    remaining.sort(key=exponents.__getitem__, reverse=True)
    rows.extend(remaining[:5])
    selected = []
    for index in rows:
        selected.append((int(seeds[index]), points[index]))
    return selected


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="Roman real space",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    # The local ×2 grid shifts by Δχ² > 0.2 at seed 154 in both joint models.
    # Local ×4 is stable against ×8 on all ten measured points in every family.
    reference_setting=(7, 4.0, 4.0, 4.0),
    finer_setting=(7, 8.0, 8.0, 8.0),
)


def _native_reference(
    example,  # example key selecting the probe's Fisher reference
):
    """Return the directory and checksum of the probe's 25 saved joint draws.

    The checksum keeps every quadrature candidate at the same cosmologies
    and nuisance parameters. The returned directory holds the full draws
    and the bounded Fisher calibration that supplied them.
    """
    directory = os.path.join(u.TESTS_DIR, "fisher_reference")
    if "example2" == example:
        return (
            os.path.join(directory, "3x2pt"),
            "330bb9fbef7bef8ee631dfb95091d52eef5c3fb7fddeb88ca9357511cd2cde80",
        )
    assert "example1" == example
    return (
        directory,
        "905f04dab15576662e2c45f94c43b2c6dd22f359a9d35f60d9f28794bf2486d6",
    )


@pytest.mark.parametrize(
    "family",
    [
        "shear_nla",
        "shear_tatt",
        "3x2pt_nla",
        "3x2pt_tatt",
    ],
)
def test_focused_native_accuracy(
    family,  # survey probe and intrinsic-alignment prescription
):
    """Require ordinary quadrature to agree with level seven on the 25 full draws.

    Each probe uses its own CPL Fisher calibration. NLA and TATT compare the
    same cosmologies and nuisances, with the extra TATT coefficients fixed at
    the project's test values.
    """
    directory, table_hash = _native_reference(NATIVE_FAMILIES[family]["example"])
    projection_suites.check_focused_native_accuracy(
        u=u,
        family=family,
        config=NATIVE_FAMILIES[family],
        directory=directory,
        table_hash=table_hash,
    )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_diagnostic import main

        main(u=u, argv=sys.argv[2:], extended=True)
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse
        from shared_test_units.figures import plot_native_integration

        parser = argparse.ArgumentParser(description="Redraw the native integration comparison.")
        parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
        args = parser.parse_args()
        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=0.2,
        )
    else:
        unittest.main(verbosity=2)
