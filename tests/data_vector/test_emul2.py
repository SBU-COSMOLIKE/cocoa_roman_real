"""E5: hybrid matter-emulator comparison and bounded Fisher accuracy plot.

The EMUL2 examples replace CAMB with trained emulators (neural networks
for the matter power spectrum and the background distances) while
CosmoLike computes the likelihood as usual. E5 runs
tests/compare_emulator_camb.py in a subprocess, once for the cosmic-shear
benchmark (tests/fisher_reference/) and once for the full 3x2pt benchmark
(tests/fisher_reference/3x2pt/). At the 50 broad cosmologies of each
benchmark's prior_50.txt and the 25 focused cosmologies of its
focused_25.txt, the driver predicts the data vector with CAMB (the
reference) and with the candidate emulator. It scores their difference
delta with the inverse survey covariance on the retained rows,
E = delta^T C^-1 delta. The neutrino mass sum is fixed at 0.06 eV and both
routes use the plain mead2020 nonlinear model.

The driver runs with --advisory, so a large E is reported, not failed;
the strict threshold check is the standalone command without --advisory
(tests/data_vector/README.md, Hybrid-emulator accuracy test). E5 fails
when the calculation itself is incomplete: a missing CAMB prediction, a
focused table that cannot be read, or no finite E at all. It also fails
when a saved table does not hold its 50 or 25 rows. A missing emulator
installation (code or network files) skips the test.

Every invocation writes its vectors, distances, status records and figure
to a new directory below chains/hybrid_emulator_tests/; after a failure,
read that directory's summary.txt first. The saved Fisher contours only
decorate the figure. Nothing under tests/frozen/ changes.

Run from activated Cocoa:
    python -m pytest projects/roman_real/tests/data_vector/test_emul2.py
"""

import os
import sys
import unittest


class TestHybridEmulator(unittest.TestCase):
    """Compare the hybrid matter emulator on fixed survey benchmarks.

    The points come from the saved benchmark tables, not from the frozen
    reference state of the other tests in this folder. The test runs when
    the candidate code and networks are installed. Broad-prior
    accuracy exceedances and individual nonfinite candidate predictions are
    advisory. Missing CAMB predictions or a comparison with no valid vectors
    fail the test. Saved Fisher contours do not affect the numerical verdict.
    """

    def test_e5_hybrid_emulator_accuracy(self):
        """Compare the cosmic-shear benchmark."""
        self._compare_hybrid_emulator("shear")

    def test_e5_hybrid_emulator_3x2pt(self):
        """Compare the full 3×2pt benchmark."""
        self._compare_hybrid_emulator("3x2pt")

    def _compare_hybrid_emulator(self, probe):
        """Run the fixed 50 broad and 25 focused points for one probe.

        Arguments:
          probe = "shear" for tests/fisher_reference/ or "3x2pt" for
                  tests/fisher_reference/3x2pt/; passed on as --probe.

        Returns:
          nothing; the test fails when the driver exits with a nonzero
          status, which under --advisory means an incomplete calculation.
        """
        from datetime import datetime, timezone
        from pathlib import Path
        import subprocess

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Hybrid emulator inputs are not installed: " + ", ".join(
                    missing,
                ),
            )

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (stamp + "_" + str(
            os.getpid(),
        ))
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print(
            f"E5 hybrid emulator vector accuracy ({probe}):",
            output,
            flush=True,
        )
        # frozen names the saved benchmark folder (fisher_reference/), not
        # the tests/frozen/ reference state of the other tests.
        frozen = project / "tests/fisher_reference"
        if "3x2pt" == probe:
            frozen /= "3x2pt"
        prior = frozen / "prior_50.txt"
        focused = frozen / "focused_25.txt"
        # The pass counts are quoted out of 50 and 25 points: a table with a
        # missing row would change that denominator even when every CAMB
        # evaluation succeeds. The list keeps the non-empty lines that are
        # not the "#" column header.
        for path, count in ((prior, 50), (focused, 25)):
            rows = [
                s
                for s in path.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        result = subprocess.run(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--probe",
                probe,
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


if "__main__" == __name__:
    unittest.main(verbosity=2)
