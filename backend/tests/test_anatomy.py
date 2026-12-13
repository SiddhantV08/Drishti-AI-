"""Anatomy maps: vessels reproduce training; the disc is one region; overlays align.

Vessel tests skip until `matlab/models/vessels_unet_b3.onnx` and
`experiments/vessels/vessel_card.json` exist; disc tests until the lesion
model does (the disc is its fifth output).
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.services import anatomy, lesions

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "local-data" / "demo"
vessels_pending = pytest.mark.skipif(not anatomy.vessels_available(),
                                     reason="vessel model or card not present")
disc_pending = pytest.mark.skipif(not lesions.is_available(),
                                  reason="lesion model (optic disc) not present")


def test_nothing_without_models(monkeypatch):
    monkeypatch.setattr(anatomy, "vessels_available", lambda: False)
    monkeypatch.setattr(lesions, "is_available", lambda: False)
    out = anatomy.segment_anatomy(Image.new("RGB", (64, 64)), save=lambda m, n: "x")
    assert out == {"vessel_url": None, "optic_disc_url": None}


@vessels_pending
def test_vessel_product_path_reproduces_training():
    card = json.loads(anatomy.VESSEL_CARD.read_text())
    ref = card["reference"]
    prob, _ = anatomy.vessel_probability(Image.open(DEMO / ref["image"]))
    assert abs(prob.mean() - ref["mean_prob"]) < 1e-3
    got = int((prob >= card["threshold"]).sum())
    assert abs(got - ref["above_threshold"]) <= max(25, 0.01 * ref["above_threshold"])


@vessels_pending
def test_vessel_card_reports_the_locked_test():
    card = json.loads(anatomy.VESSEL_CARD.read_text())
    assert card["test"]["n"] == 200
    assert set(card["test"]["by_group"]) == {"A", "D", "G", "N"}
    assert 0 < card["threshold"] < 1


@disc_pending
@pytest.mark.parametrize("name", ["838c87c63422.png", "4134b290f5f3.png"])
def test_optic_disc_is_one_plausible_region(name):
    img = Image.open(DEMO / name)
    found = anatomy.optic_disc_mask(img)
    assert found is not None, "no disc found on a gradable demo photograph"
    mask, _ = found
    # One eye, one disc; and a disc is a small part of the retina, not most of it.
    import cv2
    n, _ = cv2.connectedComponents(mask.astype(np.uint8))
    assert n == 2
    assert 0.002 < mask.mean() < 0.08


@disc_pending
def test_overlays_are_full_size_and_transparent():
    img = Image.open(DEMO / "838c87c63422.png")
    saved = {}
    anatomy.segment_anatomy(img, save=lambda m, n: saved.setdefault(n, m) and f"/assets/{n}")
    assert saved, "no overlay produced"
    for mask in saved.values():
        assert mask.size == img.size and mask.mode == "RGBA"
        assert 0 < (np.asarray(mask)[..., 3] > 0).mean() < 0.5
