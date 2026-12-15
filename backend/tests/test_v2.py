"""Guards on the v2 grader's records.

v2's operating point is fitted on DDR valid and its DDR test figure is read
afterwards. These pin the order: the test record must name, by hash, the exact
card it was scored against, so refitting the card without re-scoring the test
fails here instead of leaving a stale number in the README.

All of these skip until the Kaggle run is downloaded and
scripts/fit_v2_operating_point.py has written the card.
"""

import hashlib
import json

import numpy as np
import pytest

from app.contract import REFERABLE_FROM_GRADE
from app.services import classifier

DDR_TEST = classifier.ROOT / "experiments" / "validation" / "ddr_test_v2.json"

has_card = pytest.mark.skipif(not classifier.V2_CARD.exists(),
                              reason="v2 card not fitted; run scripts/fit_v2_operating_point.py")
has_test = pytest.mark.skipif(not DDR_TEST.exists(),
                              reason="run scripts/evaluate_v2_ddr_test.py")


def card() -> dict:
    return json.loads(classifier.V2_CARD.read_text())


@has_card
def test_cut_points_are_ordered_and_the_referral_cut_clears_the_target():
    c = card()
    cuts = c["grade_thresholds"]
    assert cuts == sorted(cuts) and len(cuts) == 4
    fitted = c["fitted_on"]["metrics"]["referable"]
    assert fitted["sensitivity"] >= c["target_sensitivity"]


@has_card
def test_card_carries_a_real_calibration():
    """Every number shown comes from a run: an exactly-zero error, or a
    temperature of 1.0, would mean nothing was fitted."""
    cal = card()["calibration"]
    assert 0.0 < cal["ece_cross_validated"] < 1.0
    assert cal["temperature"] != 1.0
    assert cal["platt_a"] > 0, "P(referable) must rise with severity"


@has_card
def test_card_was_fitted_on_selection_data_only():
    """Fitted on APTOS + DDR train (out-of-fold) + DDR valid; never a test set.
    Revision 2 came after the first external look and must say so."""
    c = card()
    split = c["fitted_on"]["split"]
    assert split.startswith("Pooled selection set") and "test" not in split.lower()
    assert c["revision"]["post_hoc"] is True


@has_card
def test_card_fits_a_score_range_that_excludes_runaway_outputs():
    lo, hi = card()["score_range"]
    assert lo < 0 < 4 < hi < 10, "the range must hold every grade and reject a 30+ output"
    assert classifier.SCORE_RANGE is None or list(classifier.SCORE_RANGE) == [lo, hi]


@has_card
@has_test
def test_ddr_test_record_was_scored_against_the_current_card():
    recorded = json.loads(DDR_TEST.read_text())
    assert recorded["card_sha256"] == hashlib.sha256(classifier.V2_CARD.read_bytes()).hexdigest()
    assert recorded["grade_thresholds"] == card()["grade_thresholds"]


@has_card
def test_the_product_grades_with_the_card_it_ships():
    """Whether the product runs v2 depends on the weights being present; when
    it does, every constant must be the card's."""
    if not classifier.IS_V2:
        pytest.skip("v2 weights not present; the product runs v1")
    loaded = classifier._loaded()
    assert loaded is not None
    assert np.allclose(loaded[1], card()["grade_thresholds"])
    assert classifier.SIZE == card()["image_size"]
    assert classifier.MODEL_VERSION.endswith("-v2")
    assert REFERABLE_FROM_GRADE == 2
