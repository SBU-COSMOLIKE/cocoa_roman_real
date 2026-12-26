"""Resolve Roman real 3x2pt profiles and independent halo refinements.

The MCMC example supplies the fast endpoint. The postprocessing endpoint
combines the committed w0wa high CAMB choice with the committed CosmoLike
postprocessing selection. The combined setting has no scored Table 1
receipt, so the source records and reconstructed setting are pinned.
All five covariances use one radial rule for galaxy and shear pairs.
"""

from hashlib import sha256
from pathlib import Path
import sys

from shared_test_units import covariance_fom_and_checks as common
from shared_test_units.w0wa_scoring import table1_setting


sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from projects.roman_real.tests.data_vector.test_w0wa_accuracy import accuracy_driver as accuracy


# Both source records and their combined setting are pinned because the
# covariance endpoint has no scored Table 1 receipt.
SOURCE_SHA256 = {
    "cosmolike_postprocessing.json": "b96098bd0e6f76c5de13dd7539e613b08169a55ad7a28002e9c96bc0cc47a88d",
    "results.json": "570e798df2890540bcd499b48075fbf87480c646de96da26015954950d5d14f2",
}
POST_SHA256 = "16abc1980f655b826cb57db213c946c4154286844406673d938e0d18757a8c0d"


def profiles():
    """Return five trials after verifying the Roman source and setting pins.

    The covariance retains the input and effective CAMB wavenumber range.
    It runs to the requested cap without likelihood early exits.

    Returns:
      The five requested covariance calculations in reporting order.

    Raises:
      ValueError if a source record, baseline YAML or combined setting changes.
    """
    data_vector = Path(__file__).resolve().parents[1] / "data_vector"
    probe = "3x2pt"
    record_folder = data_vector / "w0wa_accuracy" / probe
    for name, expected_sha in SOURCE_SHA256.items():
        path = record_folder / name
        actual_sha = sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Roman real 3x2pt record {path} has SHA-256 {actual_sha}; "
                f"expected {expected_sha}. Review the covariance endpoint."
            )
    info, like = accuracy.configuration(probe=probe)
    if ("roman_real.combo_3x2pt" != like
            or "example1.dataset" != info["likelihood"][like]["data_file"]):
        raise ValueError(
            f"Roman real covariance needs MCMC4 example1.dataset; got {like} "
            f"and {info['likelihood'][like]['data_file']}. Review the baseline YAML."
        )
    _, _, post, label, actual_post_sha = common.table1_selection(
        accuracy=accuracy,
        table1_setting=table1_setting,
        output_root=data_vector / "w0wa_accuracy",
        probe=probe,
        info=info,
        likelihood=like,
    )
    if ("all three + non-Limber 800 + (6,1,1,1)" != label
            or POST_SHA256 != actual_post_sha):
        raise ValueError(
            f"Roman real postprocessing label {label} has SHA-256 "
            f"{actual_post_sha}; expected {POST_SHA256}. Review both selection records."
        )
    start = common.table1_controls(
        native=info["likelihood"][like],
        camb=info["theory"]["camb"]["extra_args"],
    )
    end = common.table1_controls(
        native=post["likelihood"],
        camb=post["camb"],
    )
    expected = {
        "accuracyboost": (1, 3),
        "lmax": (100000, 200000),
        "lmax_nonlimber": (225, 800),
        "nonlimber_accuracyboost": (1, 1),
        "kmax_boltzmann": (7.5, 40),
        "AccuracyBoost": (1.05, 2),
        "lAccuracyBoost": (1.0, 1.0),
        "k_per_logint": (10, 50),
        "kmax": (10, 50),
    }
    middle_nonlimber = (start["lmax_nonlimber"] + end["lmax_nonlimber"] + 1) // 2
    return common.table1_profiles(
        start=start,
        end=end,
        expected=expected,
        midpoint_nonlimber=middle_nonlimber,
        detailed_error=True,
    )
