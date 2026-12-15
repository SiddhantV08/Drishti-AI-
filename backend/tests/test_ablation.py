"""Guards on the ablation record.

The ablation exists to support one PS claim: that the integrated pipeline beats
any single technique used alone. A table like that is worth nothing if its
baseline quietly drifts from the system that ships, or if rows measured on
different footings are printed as though they were comparable.

The record keeps its sections apart: decision-rule and ensemble rows re-decide
the locked DDR test scores, and input rows run the network on each external
set separately. These tests keep them apart.
"""

import json

import numpy as np
import pytest

from app.services import classifier

RECORD = classifier.ROOT / "experiments" / "ablation" / "ablation.json"
DDR_TEST = classifier.ROOT / "experiments" / "validation" / "ddr_test_v2.json"


def record() -> dict:
    return json.loads(RECORD.read_text())


def sections() -> list[tuple[str, dict]]:
    r = record()
    return [("decision_rule", r["decision_rule"])] + [
        (f"input.{name}", sec) for name, sec in r["input"].items()
    ]


def test_record_is_of_the_model_that_ships():
    card = json.loads(classifier.CARD_PATH.read_text())
    assert record()["model"] == card["model"]


def test_decision_rule_baseline_is_the_locked_test_result():
    """Every delta in that table is measured from this row, so it has to be the
    shipped grader's own locked-test result rather than a re-derivation of it."""
    full = record()["decision_rule"]["variants"]["full"]
    locked = json.loads(DDR_TEST.read_text())["metrics"]

    assert full["removes"] is None
    assert abs(full["qwk"] - locked["qwk"]) < 1e-6
    assert full["confusion_matrix"] == locked["confusion_matrix"]


@pytest.mark.parametrize("which", range(3))
def test_each_variant_follows_from_its_own_confusion_matrix(which):
    name, section = sections()[which]
    for variant in section["variants"].values():
        m = np.array(variant["confusion_matrix"])
        assert m.sum() == section["n"], name

        tp = int(m[2:, 2:].sum())
        fn = int(m[2:, :2].sum())
        fp = int(m[:2, 2:].sum())
        tn = int(m[:2, :2].sum())

        assert variant["referable"]["tp"] == tp
        assert abs(variant["referable"]["sensitivity"] - tp / (tp + fn)) < 1e-9
        assert abs(variant["referable"]["specificity"] - tn / (tn + fp)) < 1e-9


def test_every_variant_names_what_it_changes():
    """A row that does not say which technique it drops is not an ablation."""
    for name, section in sections():
        baselines = [v for v in section["variants"].values() if v["removes"] is None]
        assert len(baselines) == 1, f"{name} needs exactly one baseline row"
        for variant in section["variants"].values():
            assert variant["removes"] is None or variant["removes"].strip()


def test_sections_state_their_footing():
    """The comparison that must never be made silently: rows from different
    image sets read against each other."""
    decision = record()["decision_rule"]
    assert decision["n"] == json.loads(DDR_TEST.read_text())["metrics"]["n"]
    assert "locked" in decision["footing"]
    for name, sec in record()["input"].items():
        assert "external" in sec["footing"], name
        assert "held out" in sec["footing"], name


def test_ensemble_rows_cover_every_member():
    """Dropping a member is a claim; each kept member alone and the excluded
    one added back must both be on the record."""
    card = json.loads(classifier.CARD_PATH.read_text())
    variants = record()["decision_rule"]["variants"]
    singles = [k for k in variants if k.startswith("single_member_")]
    added = [k for k in variants if k.startswith("ensemble_with_")]
    assert len(added) == len(card.get("excluded_members", []))
    assert len(singles) >= 2


def test_what_was_not_measured_is_declared():
    """Saying so on the record stops the table implying a comparison that never ran."""
    assert record()["not_attempted"]


def test_quality_gate_effect_is_measured_on_both_sides():
    """The gate's claim is that it removes images the model gets wrong. That is
    only a claim if refused and retained sit side by side."""
    for name, gate in record()["quality_gate"].items():
        assert gate["refused"] + gate["retained"] == record()["input"][name]["n"]
        assert 0.0 <= gate["error_rate_retained"] <= 1.0
        if gate["refused"]:
            assert 0.0 <= gate["error_rate_refused"] <= 1.0
        assert gate["note"]
