"""Vessel model: threshold from the selection split, score the locked test, export.

    .venv-train/Scripts/python.exe experiments/vessels/evaluate_vessels.py

1. The threshold is the Dice-maximising one on the 60-image selection split.
2. FIVES test (200) is then scored at native 2048 px against the original
   masks, inside the field of view (the retina mask: the black surround is
   trivially "not vessel" and would inflate accuracy and specificity).
   Dice, sensitivity, specificity, accuracy and pixel ROC AUC, overall and per
   disease group. Counts are pooled over all images.
3. Export to ONNX, check parity, and record a reference map on a demo image
   that the backend test must reproduce.

Writes experiments/vessels/vessel_card.json (committed) and
matlab/models/vessels_unet_b3.onnx (not committed).
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_vessels as T  # noqa: E402

CARD = T.ROOT / "experiments" / "vessels" / "vessel_card.json"
ONNX = T.ROOT / "matlab" / "models" / "vessels_unet_b3.onnx"
REFERENCE_IMAGE = T.ROOT / "local-data" / "demo" / "838c87c63422.png"
BINS = 1000


class Tally:
    """Pooled confusion counts at the threshold plus probability histograms
    for an exact-to-1/BINS ROC AUC, in constant memory."""

    def __init__(self, threshold: float):
        self.t = threshold
        self.tp = self.fp = self.fn = self.tn = 0
        self.pos = np.zeros(BINS, np.int64)
        self.neg = np.zeros(BINS, np.int64)

    def add(self, prob: np.ndarray, truth: np.ndarray) -> None:
        pred = prob >= self.t
        self.tp += int((pred & truth).sum()); self.fp += int((pred & ~truth).sum())
        self.fn += int((~pred & truth).sum()); self.tn += int((~pred & ~truth).sum())
        b = np.minimum((prob * BINS).astype(np.int64), BINS - 1)
        self.pos += np.bincount(b[truth], minlength=BINS)
        self.neg += np.bincount(b[~truth], minlength=BINS)

    def summary(self) -> dict:
        # AUC = P(score_pos > score_neg) + half the ties, from the histograms.
        neg_below = np.cumsum(self.neg) - self.neg
        auc = (self.pos * (neg_below + 0.5 * self.neg)).sum() / max(self.pos.sum() * self.neg.sum(), 1)
        return {
            "dice": 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1),
            "sensitivity": self.tp / max(self.tp + self.fn, 1),
            "specificity": self.tn / max(self.tn + self.fp, 1),
            "accuracy": (self.tp + self.tn) / max(self.tp + self.tn + self.fp + self.fn, 1),
            "roc_auc": float(auc),
        }


def native(model, rec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(probability, truth, field-of-view) at the photograph's own size."""
    path = T.cache_record(rec)
    item = T.load_item(path)
    pred = T.predict_full(model, item["image"])
    top, bottom, left, right = item["bbox"]
    h, w = item["shape"]
    prob = np.zeros((h, w), np.float32)
    prob[top:bottom, left:right] = cv2.resize(pred, (right - left, bottom - top),
                                              interpolation=cv2.INTER_LINEAR)
    arr = np.asarray(Image.open(rec["image"]).convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    fov = gray > gray.mean() * 0.12
    return prob, T.load_mask(rec["mask"], (h, w)).astype(bool), fov


def reference(model, threshold: float) -> dict:
    arr = np.asarray(Image.open(REFERENCE_IMAGE).convert("RGB"))
    top, bottom, left, right = T.retina_bbox(arr)
    scale = T.WORK / max(bottom - top, right - left)
    h, w = max(1, round((bottom - top) * scale)), max(1, round((right - left) * scale))
    work = cv2.resize(arr[top:bottom, left:right], (w, h), interpolation=cv2.INTER_AREA)
    pred = T.predict_full(model, work)
    return {"image": REFERENCE_IMAGE.name, "mean_prob": float(pred.mean()),
            "above_threshold": int((pred >= threshold).sum())}


def export(model, sample: Path) -> dict:
    model = model.float().cpu().eval()
    ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.randn(1, 3, 64 * 15, 64 * 15), str(ONNX),
                      input_names=["fundus"], output_names=["logits"],
                      dynamic_axes={"fundus": {0: "batch", 2: "h", 3: "w"},
                                    "logits": {0: "batch", 2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    img = T.load_item(sample)["image"]
    h, w = img.shape[:2]
    x = ((img.astype(np.float32) - T.MEAN) / T.STD).transpose(2, 0, 1)
    x = np.pad(x, ((0, 0), (0, (-h) % 32), (0, (-w) % 32)))[None].astype(np.float32)
    with torch.no_grad():
        ref = torch.sigmoid(model(torch.from_numpy(x))).numpy()
    got = 1 / (1 + np.exp(-ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
                          .run(["logits"], {"fundus": x})[0]))
    return {"max_abs_prob_diff": float(np.abs(ref - got).max()), "mb": round(ONNX.stat().st_size / 1e6, 1)}


def main() -> None:
    weights = T.OUT / "vessels_best.pt"
    if not weights.exists():
        sys.exit(f"missing {weights} - run train_vessels.py first")
    model = T.build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model = model.to(T.DEVICE).eval()

    select = [T.cache_record(r) for r in T.records("select")]
    select_dice, threshold = T.dice_at_best(model, select)
    print(f"threshold {threshold} (select Dice {select_dice:.4f})", flush=True)
    # Scoring in training mode would use batch statistics and rewrite the
    # BatchNorm running stats from test images.
    assert not model.training

    tests = T.records("test")
    overall = Tally(threshold)
    groups = {g: Tally(threshold) for g in sorted({r["group"] for r in tests})}
    for i, rec in enumerate(tests, 1):
        prob, truth, fov = native(model, rec)
        overall.add(prob[fov], truth[fov])
        groups[rec["group"]].add(prob[fov], truth[fov])
        if i % 25 == 0:
            print(f"  test {i}/{len(tests)}", flush=True)

    ref = reference(model, threshold)
    parity = export(model, select[0])
    meta = json.loads((T.OUT / "run_meta.json").read_text())
    card = {
        "model": f"unet-{T.ENCODER}",
        "onnx": ONNX.name,
        "work": T.WORK,
        "normalisation": {"mean": T.MEAN.tolist(), "std": T.STD.tolist()},
        "threshold": threshold,
        "select": {"n": len(select), "dice": select_dice},
        "test": {"dataset": "FIVES official test", "n": len(tests),
                 "overall": overall.summary(),
                 "by_group": {g: t.summary() for g, t in groups.items()},
                 "group_names": {"A": "AMD", "D": "diabetic retinopathy", "G": "glaucoma",
                                 "N": "normal"}},
        "test_protocol": ("Pixels inside the field of view (retina mask), native 2048 px, "
                          "pooled over all test images. Threshold chosen on the selection "
                          "split only. ROC AUC from 1000-bin histograms."),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "onnx_parity": parity,
        "reference": ref,
        "training": meta,
        "caveat": ("Vessel maps are model output for display and context, not a "
                   "clinical measurement."),
    }
    CARD.write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps(card["test"], indent=2))


if __name__ == "__main__":
    main()
