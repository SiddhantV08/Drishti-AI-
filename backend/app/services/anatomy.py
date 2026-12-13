"""Retinal anatomy: blood vessels and the optic disc, for orientation.

Vessels come from a U-Net trained on FIVES (`experiments/vessels/`, threshold
and test figures in `vessel_card.json`). The optic disc is the fifth output of
the lesion network (`services/lesions.py`), trained on IDRiD's disc masks; it
is reduced to its largest connected region, since an eye has one disc.

Neither is a diagnosis. They let the reader orient the lesion evidence - a
haemorrhage beside the disc reads differently from one in the periphery - and
each is returned as a full-size transparent PNG aligned to the photograph.

Like the lesion step, each map is simply absent when its model is missing.
"""

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import lesions
from .classifier import retina_bbox

ROOT = Path(__file__).resolve().parents[3]
VESSEL_MODEL = ROOT / "matlab" / "models" / "vessels_unet_b3.onnx"
VESSEL_CARD = ROOT / "experiments" / "vessels" / "vessel_card.json"
#: The lesion network's optic-disc output, and the point at which it is read
#: as disc: no selection split annotates the disc, so the plain sigmoid
#: decision point is used (experiments/lesions/evaluate_lesions.py).
OPTIC_DISC_CHANNEL = 4
OPTIC_DISC_THRESHOLD = 0.5

VESSEL_RGBA = (0, 199, 190, 170)
DISC_RGBA = (255, 255, 255, 230)

_vessels = None
_vessel_card: dict | None = None


def _load_vessels():
    global _vessels, _vessel_card
    if _vessels is None and VESSEL_MODEL.exists() and VESSEL_CARD.exists():
        import onnxruntime as ort

        _vessel_card = json.loads(VESSEL_CARD.read_text())
        _vessels = ort.InferenceSession(str(VESSEL_MODEL), providers=["CPUExecutionProvider"])
    return _vessels, _vessel_card


def vessels_available() -> bool:
    return _load_vessels()[0] is not None


def vessel_probability(img: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Vessel probability at working size, and the retina crop box.

    Same preprocessing as `experiments/vessels/train_vessels.py`.
    """
    session, card = _load_vessels()
    arr = np.asarray(img.convert("RGB"))
    box = retina_bbox(arr) or (0, arr.shape[0], 0, arr.shape[1])
    top, bottom, left, right = box
    scale = card["work"] / max(bottom - top, right - left)
    h = max(1, round((bottom - top) * scale))
    w = max(1, round((right - left) * scale))
    work = cv2.resize(arr[top:bottom, left:right], (w, h), interpolation=cv2.INTER_AREA)
    mean = np.array(card["normalisation"]["mean"], dtype=np.float32)
    std = np.array(card["normalisation"]["std"], dtype=np.float32)
    x = ((work.astype(np.float32) - mean) / std).transpose(2, 0, 1)
    x = np.pad(x, ((0, 0), (0, (-h) % 32), (0, (-w) % 32)))[None]
    logits = session.run(None, {"fundus": np.ascontiguousarray(x, dtype=np.float32)})[0]
    return 1 / (1 + np.exp(-logits[0, 0, :h, :w])), box


def _overlay(mask: np.ndarray, shape: tuple[int, int], box, rgba, outline: bool = False) -> Image.Image:
    top, bottom, left, right = box
    full = cv2.resize(mask.astype(np.uint8), (right - left, bottom - top),
                      interpolation=cv2.INTER_NEAREST)
    if outline:
        # A filled disc would hide the vessels and lesions on it.
        k = max(3, (right - left) // 300)
        full = full - cv2.erode(full, np.ones((k, k), np.uint8))
    out = np.zeros((*shape, 4), dtype=np.uint8)
    out[top:bottom, left:right][full.astype(bool)] = rgba
    return Image.fromarray(out, "RGBA")


def optic_disc_mask(img: Image.Image) -> tuple[np.ndarray, tuple] | None:
    """The largest connected disc region at working size, or None."""
    if not lesions.is_available():
        return None
    probs, box = lesions.probability_maps(img)
    mask = (probs[OPTIC_DISC_CHANNEL] >= OPTIC_DISC_THRESHOLD).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest, box


def segment_anatomy(img: Image.Image, save: Callable[[Image.Image, str], str]) -> dict:
    """{"vessel_url": ..., "optic_disc_url": ...}, each None when unavailable."""
    out = {"vessel_url": None, "optic_disc_url": None}
    shape = (img.height, img.width)
    if vessels_available():
        prob, box = vessel_probability(img)
        mask = prob >= _vessel_card["threshold"]
        out["vessel_url"] = save(_overlay(mask, shape, box, VESSEL_RGBA), "vessels")
    disc = optic_disc_mask(img)
    if disc is not None:
        mask, box = disc
        out["optic_disc_url"] = save(_overlay(mask, shape, box, DISC_RGBA, outline=True), "optic_disc")
    return out
