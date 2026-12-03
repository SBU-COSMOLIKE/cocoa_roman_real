"""Runtime EMUL2 provider checks and the E5 prediction comparison.

The EMUL2 examples replace CAMB with trained emulators (neural networks
for the matter power spectrum and the background distances) while
CosmoLike computes the likelihood as usual. E5 runs
tests/compare_emulator_camb.py in a subprocess, once for the cosmic-shear
benchmark (tests/fisher_reference/) and once for the full 3x2pt benchmark
(tests/fisher_reference/3x2pt/). At each of 25 broad and 25 focused
cosmology and nuisance parameter rows in prior_25_joint.txt and
focused_25_joint.txt, the driver predicts the data vector with CAMB (the
reference) and with the candidate emulator. It scores their difference
delta with the inverse survey covariance on the retained rows,
Δχ² = delta^T C^-1 delta. The neutrino mass sum is fixed at 0.06 eV and both
routes use the plain mead2020 nonlinear model.

The driver runs with --advisory, so a large Δχ² is reported, not failed;
the strict threshold check is the standalone command without --advisory
(tests/data_vector/README.md, Hybrid-emulator accuracy test). E5 fails
when the calculation itself is incomplete: a missing CAMB prediction, a
focused table that cannot be read, or no finite comparison at all. It also fails
when a saved table does not hold its 25 rows. A missing emulator
installation (code or network files) skips the test.

Every invocation writes its vectors, distances, status records and figure
to a new directory below chains/hybrid_emulator_tests/; after a failure,
read that directory's summary.txt first. The saved Fisher contours only
decorate the figure. Nothing under tests/frozen/ changes.

The four runtime-provider checks follow each published EMUL2 Evaluate or
MCMC configuration through a finite evaluation. They verify its requested
power, distances and drag scale and exercise sigma8 at redshift zero on the
same model.

Run from activated Cocoa:
    python -m pytest projects/roman_real/tests/data_vector/test_emul2.py
"""

import os
import sys
import unittest


import pytest


@pytest.mark.parametrize("probe", ["shear", "3x2pt"])
def test_e5_joint_points(
    probe,  # survey observable selecting the saved prior and point tables
):
    """Check the complete broad and focused draws against their benchmark prior."""
    import json
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from cobaya.yaml import yaml_load_file
    import cocoa_test_utils as u

    directory = Path(u.TESTS_DIR) / "fisher_reference"
    if "3x2pt" == probe:
        directory = directory / probe
    benchmark = yaml_load_file(str(directory / "benchmark.yaml"))
    center = benchmark["sampler"]["evaluate"]["override"]
    prior = Prior(
        parameterization=Parameterization(info_params=benchmark["params"]),
        info_prior=benchmark["prior"],
    )
    assert set(prior.params) == set(center)
    provenance = json.loads((directory / "joint_points.json").read_text())
    assert 25 == len(set(provenance["broad"]["accepted_seeds_in_table_order"]))
    for filename in ("prior_25_joint.txt", "focused_25_joint.txt"):
        path = directory / filename
        assert u.sha256_of(path) == provenance["sha256"][filename]
        with path.open() as stream:
            names = stream.readline().removeprefix("# ").split()
        assert len(names) == len(center) and set(names) == set(center)
        rows = np.loadtxt(path)
        assert (25, len(names)) == rows.shape and np.isfinite(rows).all()
        for index, name in enumerate(names):
            if "focused_25_joint.txt" == filename and name in u.TATT_POINT:
                assert np.all(rows[:, index] == center[name]), name
            else:
                assert 0.0 < np.ptp(rows[:, index]), name
        order = [names.index(name) for name in prior.params]
        for row in rows:
            assert np.isfinite(prior.logps(x=row[order])).all()
        if "focused_25_joint.txt" == filename:
            with np.load(directory / "focused_nuisance_25.npz") as original:
                columns = [names.index(name) for name in original["names"]]
                np.testing.assert_array_equal(rows[:, columns], original["values"])


@pytest.mark.parametrize(
    "filename",
    [
        "EXAMPLE_EMUL2_EVALUATE1.yaml",
        "EXAMPLE_EMUL2_EVALUATE2.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC1.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
    ],
)
def test_emul2_runtime_providers(filename):
    """Check the original Roman model, then its explicit sigma8(z=0) request."""
    from ctypes import CDLL
    from pathlib import Path

    import numpy as np
    import cocoa_test_utils as u
    import cosmolike_roman_real_interface as ci
    from cobaya.yaml import yaml_load_file
    from shared_test_units.emulator import check_emul2_providers

    u.require_cocoa_environment()
    project = Path(__file__).resolve().parents[2]
    info = yaml_load_file(str(project / filename))
    sampler = info.pop("sampler")
    info.pop("output", None)
    get_threads = CDLL(ci.__file__).omp_get_max_threads
    expected_threads = int(os.environ["OMP_NUM_THREADS"])
    with u.make_model(info) as model:
        thread_counts = [get_threads()]
        original = check_emul2_providers(model)
        assert "input" == original["H0"]
        assert "emulrdrag" == original["rdrag"]
        if "evaluate" in sampler:
            point = sampler["evaluate"]["override"]
            posterior = model.logposterior(point, cached=False)
        else:
            point, posterior = model.get_valid_point(
                max_tries=50 * model.prior.d(),
                random_state=np.random.default_rng(42),
            )
        assert np.isfinite(posterior.logpost), filename
        thread_counts.append(get_threads())
        assert original == check_emul2_providers(model)

        # Exercise the additional normalization only after verifying the
        # unmodified model: adding a requirement can change Cobaya's suppliers.
        model.add_requirements({"sigma8_z": {"z": [0.0]}})
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        posterior = model.logposterior(point, cached=False)
        assert np.isfinite(posterior.logpost), filename
        thread_counts.append(get_threads())
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        sigma8 = np.asarray(model.provider.get_sigma8_z([0.0]))
        assert (1,) == sigma8.shape and np.isfinite(sigma8[0]) and 0 < sigma8[0]
        print(
            f"{filename}: {original}, sigma8_z(0)={sigma8[0]:.4f}, "
            f"native OpenMP after build and both evaluations={thread_counts}"
        )
        assert thread_counts[1:] == [expected_threads] * 2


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
        """Run the saved 25 broad and 25 focused joint points for one probe.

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
                "Hybrid emulator inputs are not installed: " + ", ".join(missing),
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
        prior = frozen / "prior_25_joint.txt"
        focused = frozen / "focused_25_joint.txt"
        # The pass counts are quoted out of 25 points per table: a table with a
        # missing row would change that denominator even when every CAMB
        # evaluation succeeds. The list keeps the non-empty lines that are
        # not the "#" column header.
        for path, count in ((prior, 25), (focused, 25)):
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
