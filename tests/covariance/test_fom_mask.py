"""Check Roman real scale cuts against covariance observable identities.

The likelihood's 15-bin mask is ordered by shear plus, shear minus,
galaxy–shear and galaxy clustering. The three excluded galaxy–shear pairs
are absent before angular bins are assigned. This check initializes the
actual MCMC4 likelihood and maps its active rows onto covariance rows.

Run from Cocoa/:

  python -m pytest projects/roman_real/tests/covariance/test_fom_mask.py
"""

from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(PROJECT / "tests"))
sys.path.insert(0, str(PROJECT / "covariance"))
sys.path.insert(0, str(PROJECT / "interface"))
sys.path.insert(0, str(CORE))

from shared_test_units.common import make_model
from shared_test_units.covariance_suites import assembled
import survey_inputs
import roman_real_covariance as survey
from shared_test_units.covariance_fom_and_checks import _derivative_inputs, _layout, _resolve


def test_roman_retained_mask_keeps_observable_identity():
    """Retained likelihood bins preserve their covariance row and angle.

    The native likelihood supplies its own bin pairs and scale-cut mask.
    The covariance adapter independently supplies its measured pair list.
    Their row mapping must agree with the committed mask in both order and
    number before the run can solve a Fisher system.

    Returns:
      Nothing; assertions fail for changed inputs or row identities.
    """
    dataset = PROJECT / "data/example1.dataset"
    entries = {}
    for line in dataset.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            entries[key.strip()] = value.strip()
    assert "example1.mask" == entries["mask_file"]
    assert "example1.nz" == entries["nz_lens_file"] == entries["nz_source_file"]
    assert "15" == entries["n_theta"]
    assert "8" == entries["lens_ntomo"] == entries["source_ntomo"]
    # The real-space layout has 141 rows of 15 angular bins each.
    mask_table = np.loadtxt(PROJECT / "data" / entries["mask_file"])
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(2115))
    assert np.isin(mask_table[:, 1], (0, 1)).all()
    mask = mask_table[:, 1].astype(bool)

    ci, _, settings, options = _resolve(project=PROJECT)
    inputs, center, _ = _derivative_inputs(project=PROJECT)
    name, = inputs["likelihood"]
    assert "roman_real.combo_3x2pt" == name
    assert "example1.dataset" == inputs["likelihood"][name]["data_file"]
    assert 33 == len(center)
    assert [[6, 0], [7, 0], [7, 1]] == settings["excluded_gammat"]

    with make_model(info=inputs) as model:
        layout = _layout(
            ci=ci,
            like=model.likelihood[name],
            space=options["space"],
            settings=settings,
        )

    assert 2115 == layout["size"]
    retained = np.flatnonzero(mask)
    assert 1950 == retained.size
    np.testing.assert_array_equal(layout["native_rows"], retained)
    np.testing.assert_array_equal(layout["covariance_rows"], retained)


def test_assembled_survey_amplitudes(tmp_path):
    assembled.check_assembled_survey_amplitudes(
        survey_inputs.ci, tmp_path,
        lens_stretch=survey_inputs.LENS_STRETCH,
    )


def test_project_fourier_forecast_area_and_signal():
    assembled.check_project_fourier_forecast_area_and_signal(
        survey_inputs.ci, survey,
        expected_area_sr=2415.0*(np.pi/180.0)**2,
    )
