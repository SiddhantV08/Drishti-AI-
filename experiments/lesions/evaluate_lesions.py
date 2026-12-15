"""Lesion model: fit thresholds on DDR valid, score the locked tests, export.

    .venv-train/Scripts/python.exe experiments/lesions/evaluate_lesions.py

1. Per-class thresholds are chosen on DDR lesion valid (the selection split)
   by maximising pixel F1. They turn probability maps into the components the
   product counts. Nothing about them is read from a test set.
2. Then, and only then, IDRiD test (27) and DDR lesion test (225) are scored.
   Pixel AUPR is computed at each image's native resolution, against the
   original mask files: the probability map is resized back over the retina
   crop it came from, and everything outside the crop scores zero. That is the
   IDRiD challenge's protocol, so the figure is comparable with its table.
3. The network is exported to ONNX for the backend and checked against
   PyTorch on a real image.

Writes experiments/lesions/lesion_card.json (committed) and
matlab/models/lesions_unet_b3.onnx (not committed).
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
import train_lesions as T  # noqa: E402

CARD = T.ROOT / "experiments" / "lesions" / "lesion_card.json"
ONNX = T.ROOT / "matlab" / "models" / "lesions_unet_b3.onnx"
#: A demo image (grade 4, so lesions are present) whose maps the backend test
#: reproduces through the product code - the guard against preprocessing drift.
REFERENCE_IMAGE = T.ROOT / "local-data" / "demo" / "838c87c63422.png"
#: Pixels sampled per image for threshold fitting. Thresholds are a single
#: scalar per class; a few hundred thousand pixels pin them to well under the
#: grid step.
FIT_STRIDE = 4


def fit_thresholds(model, paths) -> dict:
    grid = np.linspace(0.05, 0.95, 91)
    tp = {c: np.zeros_like(grid) for c in range(5)}
    fp = {c: np.zeros_like(grid) for c in range(5)}
    fn = {c: np.zeros_like(grid) for c in range(5)}
    for p in paths:
        item = T.load_item(p)
        pred = T.predict_full(model, item["image"])
        for c in range(5):
            if not item["known"][c]:
                continue
            prob = pred[c, ::FIT_STRIDE, ::FIT_STRIDE].ravel()
            truth = item["masks"][c, ::FIT_STRIDE, ::FIT_STRIDE].ravel().astype(bool)
            above = prob[None, :] >= grid[:, None]
            tp[c] += (above & truth).sum(1)
            fp[c] += (above & ~truth).sum(1)
            fn[c] += (~above & truth).sum(1)
    out = {}
    for c in range(5):
        if not (tp[c] + fn[c]).any():
            continue  # class not annotated on the selection split (optic disc on DDR)
        f1 = 2 * tp[c] / np.maximum(2 * tp[c] + fp[c] + fn[c], 1)
        k = int(np.argmax(f1))
        out[T.CLASSES[c]] = {"threshold": round(float(grid[k]), 3), "valid_pixel_f1": float(f1[k])}
    return out


def native_maps(model, rec: dict, cached: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    """Probability maps and truth masks at the image's own resolution."""
    item = T.load_item(cached)
    pred = T.predict_full(model, item["image"])
    top, bottom, left, right = item["bbox"]
    h, w = item["shape"]
    maps = np.zeros((5, h, w), dtype=np.float32)
    for c in range(5):
        maps[c, top:bottom, left:right] = cv2.resize(pred[c], (right - left, bottom - top),
                                                     interpolation=cv2.INTER_LINEAR)
    truth = [T.load_mask(m, (h, w)) for m in rec["masks"]]
    return maps, truth


#: Score bins for the pooled precision-recall curve. Pixels whose scores fall
#: in one bin are treated as tied - a 1e-4 step in probability.
BINS = 10_000
#: The optic disc has no selection-split annotation (DDR has none), so its
#: mask uses the plain sigmoid decision point instead of a fitted threshold.
OPTIC_DISC_THRESHOLD = 0.5


def ap_from_histograms(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Step-wise average precision from per-bin positive/negative counts,
    thresholds swept from the highest bin down (ties grouped, as sklearn does)."""
    if pos.sum() == 0:
        return None
    tp = np.cumsum(pos[::-1]); fp = np.cumsum(neg[::-1])
    precision = tp / np.maximum(tp + fp, 1)
    return float((precision * pos[::-1]).sum() / pos.sum())


def score_test(model, name: str, records: list[dict], thresholds: dict) -> dict:
    """Pooled pixel AUPR and Dice per class over the split, at native resolution.

    Pooled rather than averaged per image: an image without a given lesion has
    no precision-recall curve of its own, and pooling is how the IDRiD
    challenge ranked entries. Every pixel counts; running histograms keep the
    memory flat however many images there are.
    """
    pos = np.zeros((5, BINS), np.int64); neg = np.zeros((5, BINS), np.int64)
    conf = np.zeros((5, 3), np.int64)  # tp, fp, fn at the class threshold
    images = np.zeros(5, int); with_class = np.zeros(5, int)
    for i, rec in enumerate(records, 1):
        maps, truth = native_maps(model, rec, T.cache_record(rec))
        for c in range(5):
            if not rec["known"][c]:
                continue
            t = truth[c].astype(bool)
            b = np.minimum((maps[c] * BINS).astype(np.int64), BINS - 1)
            pos[c] += np.bincount(b[t], minlength=BINS)
            neg[c] += np.bincount(b[~t], minlength=BINS)
            name_c = T.CLASSES[c]
            thr = thresholds[name_c]["threshold"] if name_c in thresholds else OPTIC_DISC_THRESHOLD
            pred = maps[c] >= thr
            conf[c] += [int((pred & t).sum()), int((pred & ~t).sum()), int((~pred & t).sum())]
            images[c] += 1; with_class[c] += bool(t.any())
        if i % 25 == 0:
            print(f"  {name} {i}/{len(records)}", flush=True)
    scores = {}
    for c in range(5):
        if images[c]:
            tp, fp, fn = conf[c]
            name_c = T.CLASSES[c]
            scores[name_c] = {
                "aupr": ap_from_histograms(pos[c], neg[c]),
                "dice": float(2 * tp / max(2 * tp + fp + fn, 1)) if tp + fn else None,
                "threshold": thresholds[name_c]["threshold"] if name_c in thresholds else OPTIC_DISC_THRESHOLD,
                "images": int(images[c]), "images_with_class": int(with_class[c]),
            }
    return scores


def reference(model, thresholds: dict) -> dict:
    """Training-path maps for REFERENCE_IMAGE: per-class mean probability and
    pixels above threshold. The backend must reproduce these from the image."""
    arr = np.asarray(Image.open(REFERENCE_IMAGE).convert("RGB"))
    top, bottom, left, right = T.retina_bbox(arr)
    h, w = T.work_size(bottom - top, right - left)
    work = cv2.resize(arr[top:bottom, left:right], (w, h), interpolation=cv2.INTER_AREA)
    pred = T.predict_full(model, work)
    out = {"image": REFERENCE_IMAGE.name, "mean_prob": {}, "above_threshold": {}}
    for c, name in enumerate(T.CLASSES):
        out["mean_prob"][name] = float(pred[c].mean())
        if name in thresholds:
            out["above_threshold"][name] = int((pred[c] >= thresholds[name]["threshold"]).sum())
    return out


def export(model, sample: Path) -> dict:
    model = model.float().cpu().eval()
    x = torch.randn(1, 3, 64 * 15, 64 * 22)
    ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, x, str(ONNX), input_names=["fundus"], output_names=["logits"],
                      dynamic_axes={"fundus": {0: "batch", 2: "h", 3: "w"},
                                    "logits": {0: "batch", 2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    item = T.load_item(sample)
    img = item["image"]
    h, w = img.shape[:2]
    arr = ((img.astype(np.float32) - T.MEAN) / T.STD).transpose(2, 0, 1)
    arr = np.pad(arr, ((0, 0), (0, (-h) % 32), (0, (-w) % 32)))[None].astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(arr)).numpy()
    got = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"]).run(
        ["logits"], {"fundus": arr})[0]
    return {"max_abs_logit_diff": float(np.abs(ref - got).max()),
            "mb": round(ONNX.stat().st_size / 1e6, 1)}


def main() -> None:
    weights = T.OUT / "lesions_best.pt"
    if not weights.exists():
        sys.exit(f"missing {weights} - run train_lesions.py first")
    model = T.build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model = model.to(T.DEVICE).eval()

    valid = [T.cache_record(r) for r in T.ddr_records("valid")]
    thresholds = fit_thresholds(model, valid)
    print("thresholds (DDR valid):", json.dumps(thresholds, indent=1))
    # Scoring in training mode would use batch statistics and rewrite the
    # BatchNorm running stats from test images.
    assert not model.training

    tests = {"idrid_test": T.idrid_records("test"), "ddr_test": T.ddr_records("test")}
    results = {name: score_test(model, name, recs, thresholds) for name, recs in tests.items()}

    ref = reference(model, thresholds)
    parity = export(model, valid[0])
    meta = json.loads((T.OUT / "run_meta.json").read_text()) if (T.OUT / "run_meta.json").exists() else {}
    card = {
        "model": f"unet-{T.ENCODER}",
        "onnx": ONNX.name,
        "classes": T.CLASSES,
        "work": T.WORK,
        "normalisation": {"mean": T.MEAN.tolist(), "std": T.STD.tolist()},
        "thresholds": thresholds,
        "test": results,
        "test_protocol": ("Pooled pixel AUPR per class at native resolution against the "
                          "original masks, every pixel, scores binned at 1e-4. Dice at the "
                          "class threshold. Lesion thresholds and the checkpoint were chosen "
                          "on DDR lesion valid only; the optic disc uses 0.5, since no "
                          "selection-split disc annotation exists."),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "onnx_parity": parity,
        "reference": ref,
        "training": meta,
        "caveat": ("Lesion maps and counts are detector output, not clinically "
                   "authoritative findings. Neovascularization is out of scope: no "
                   "public pixel-level NV masks exist."),
    }
    CARD.write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps({k: card[k] for k in ("test", "onnx_parity")}, indent=2))


if __name__ == "__main__":
    main()
