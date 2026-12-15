"""Lesion evidence - PS requirement 2.

A U-Net (EfficientNet-B3 encoder) trained on IDRiD and DDR pixel masks, run
through ONNX Runtime. Training and evaluation live in `experiments/lesions/`;
the per-class thresholds and the test-set figures are in
`experiments/lesions/lesion_card.json`, fitted on DDR's validation split only.

What it returns per class is detector output: connected regions of the
thresholded probability map, their total area, and one confidence. These are
not clinically authoritative lesion counts, and the UI says so.

Until the model and its card are present this returns nothing, exactly as the
stub did: a missing detector leaves the claim visibly absent instead of
plausibly wrong.

Neovascularization is deliberately absent: no public pixel-level NV masks
exist, so it is scoped out explicitly rather than faked.
"""

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..contract import Lesion, LesionType
from .classifier import retina_bbox

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "matlab" / "models" / "lesions_unet_b3.onnx"
CARD_PATH = ROOT / "experiments" / "lesions" / "lesion_card.json"

#: Lesion classes with public pixel-level annotations (IDRiD, DDR), in the
#: network's output order. The fifth output, the optic disc, is anatomy, not
#: a lesion, and is not reported here.
SUPPORTED = [LesionType.MICROANEURYSM, LesionType.HEMORRHAGE,
             LesionType.HARD_EXUDATE, LesionType.SOFT_EXUDATE]

#: Overlay colours (RGB) for the per-class mask images.
COLOURS = {
    LesionType.MICROANEURYSM: (255, 59, 48),
    LesionType.HEMORRHAGE: (175, 82, 222),
    LesionType.HARD_EXUDATE: (255, 204, 0),
    LesionType.SOFT_EXUDATE: (52, 199, 89),
}

_session = None
_card: dict | None = None


def _load():
    """The ONNX session and card, or (None, None) when either is missing."""
    global _session, _card
    if _session is None and MODEL_PATH.exists() and CARD_PATH.exists():
        import onnxruntime as ort

        _card = json.loads(CARD_PATH.read_text())
        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session, _card


def is_available() -> bool:
    return _load()[0] is not None


#: The last image's maps. The anatomy service reads the optic-disc channel of
#: the same pass; holding the image itself (not its id) means a later image can
#: never be mistaken for it.
_last: tuple[Image.Image, tuple] | None = None


def probability_maps(img: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Sigmoid maps (5, h, w) at working resolution, and the retina crop box.

    Same preprocessing as training (`experiments/lesions/train_lesions.py`):
    crop to the retina, scale the longer side to the card's working size with
    INTER_AREA, ImageNet normalisation, pad to a multiple of 32.
    """
    global _last
    if _last is not None and _last[0] is img:
        return _last[1]
    _last = (img, _maps(img))
    return _last[1]


def _maps(img: Image.Image) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    session, card = _load()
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
    return 1 / (1 + np.exp(-logits[0, :, :h, :w])), box


def _mask_png(mask: np.ndarray, shape: tuple[int, int], box, colour) -> Image.Image:
    """A full-size transparent PNG with the class painted in, aligned to the
    original photograph so the UI can lay it straight over the image."""
    top, bottom, left, right = box
    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    full = cv2.resize(mask.astype(np.uint8), (right - left, bottom - top),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    region = rgba[top:bottom, left:right]
    region[full] = (*colour, 200)
    return Image.fromarray(rgba, "RGBA")


def segment_lesions(img: Image.Image, grade: int | None,
                    save: Callable[[Image.Image, str], str] | None = None) -> list[Lesion]:
    """Per-class lesion evidence for one eye, read from the image as captured.

    `count` is the number of connected regions above the class threshold;
    `area_px` their total area in the photograph's own pixels. `confidence` is
    the model's confidence in what is reported: the mean probability over the
    detected pixels when something is found, and one minus the highest
    probability anywhere in the retina when nothing is.

    `grade` is unused: the detector reads pixels, and letting the grade steer
    it would make the evidence echo the prediction it is meant to support.
    """
    if not is_available():
        return []
    _, card = _load()
    probs, box = probability_maps(img)
    top, bottom, left, right = box
    # Each working pixel covers this many pixels of the original photograph.
    px_scale = ((bottom - top) * (right - left)) / (probs.shape[1] * probs.shape[2])

    found = []
    for c, kind in enumerate(SUPPORTED):
        prob = probs[c]
        mask = prob >= card["thresholds"][kind.value]["threshold"]
        n, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        count = n - 1
        confidence = float(prob[mask].mean()) if count else float(1 - prob.max())
        url = None
        if count and save is not None:
            url = save(_mask_png(mask, (img.height, img.width), box, COLOURS[kind]),
                       f"lesion_{kind.value}")
        found.append(Lesion(type=kind, count=count, area_px=int(round(mask.sum() * px_scale)),
                            mask_url=url, confidence=min(1.0, max(0.0, confidence))))
    return found
