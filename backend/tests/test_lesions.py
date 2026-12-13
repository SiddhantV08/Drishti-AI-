"""Lesion detector: the product path reproduces training, and reports honestly.

Skips until `matlab/models/lesions_unet_b3.onnx` and
`experiments/lesions/lesion_card.json` exist (experiments/lesions/).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.contract import LesionType
from app.services import lesions

ROOT = Path(__file__).resolve().parents[2]
pending = pytest.mark.skipif(not lesions.is_available(),
                             reason="lesion model or card not present")


def card() -> dict:
    return json.loads(lesions.CARD_PATH.read_text())


def test_silent_without_a_model(monkeypatch):
    """No detector, no claim: the stub's contract survives the real model."""
    monkeypatch.setattr(lesions, "is_available", lambda: False)
    assert lesions.segment_lesions(Image.new("RGB", (64, 64)), 2) == []


@pending
def test_card_is_complete():
    c = card()
    for kind in lesions.SUPPORTED:
        t = c["thresholds"][kind.value]["threshold"]
        assert 0 < t < 1, kind
    assert LesionType.NEOVASCULARIZATION.value not in c["thresholds"]
    assert set(c["test"]) == {"idrid_test", "ddr_test"}
    assert "detector output" in c["caveat"]


@pending
def test_product_path_reproduces_training():
    """The backend's preprocessing + ONNX must give the maps training gave.

    The reference was computed in PyTorch through the training code's own
    crop and resize. A drift here - a different crop rule, interpolation or
    normalisation - would move every count without failing anything else.
    """
    ref = card()["reference"]
    img = Image.open(ROOT / "local-data" / "demo" / ref["image"])
    probs, _ = lesions.probability_maps(img)
    classes = card()["classes"]
    for c, name in enumerate(classes):
        assert abs(probs[c].mean() - ref["mean_prob"][name]) < 1e-3, name
    for kind in lesions.SUPPORTED:
        c = classes.index(kind.value)
        got = int((probs[c] >= card()["thresholds"][kind.value]["threshold"]).sum())
        want = ref["above_threshold"][kind.value]
        assert abs(got - want) <= max(25, 0.01 * want), (kind, got, want)


@pending
def test_result_shape_and_masks():
    ref = card()["reference"]
    img = Image.open(ROOT / "local-data" / "demo" / ref["image"])
    saved = {}

    def save(mask, name):
        saved[name] = mask
        return f"/assets/{name}.png"

    found = lesions.segment_lesions(img, 4, save=save)
    assert [l.type for l in found] == lesions.SUPPORTED
    for l in found:
        assert 0 <= l.confidence <= 1
        assert (l.count == 0) == (l.mask_url is None) == (l.area_px == 0)
    for mask in saved.values():
        # Full-size and transparent outside the lesions, so it overlays the
        # photograph without any rescaling in the UI.
        assert mask.size == img.size and mask.mode == "RGBA"
        alpha = np.asarray(mask)[..., 3]
        assert 0 < (alpha > 0).mean() < 0.5
