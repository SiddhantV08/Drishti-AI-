"""Lesion and optic-disc segmentation - training.

One U-Net, five sigmoid outputs: microaneurysms, haemorrhages, hard exudates,
soft exudates, optic disc. Runs locally (RTX 4060, 8 GB) from `.venv-train`:

    .venv-train/Scripts/python.exe experiments/lesions/train_lesions.py

Data roles, fixed before training:
    train   IDRiD train (54) + DDR lesion train (383)
    select  DDR lesion valid (149) - checkpoint choice and per-class thresholds
    test    IDRiD test (27) and DDR lesion test (225) - evaluate_lesions.py only

Choices that are not the obvious ones:

1. Working resolution. Microaneurysms have a median area of 235 px on IDRiD's
   4288 px frames - about 17 px across. The grader's 512 px input would leave
   them ~2 px wide. Every image is cropped to the retina and scaled so its
   longer side is WORK px, and the network trains on CROP px tiles from that.

2. Lesion-centred sampling. Microaneurysms are 0.1% of IDRiD's pixels. Random
   tiles would be almost all background, so half the tiles are centred on a
   positive pixel of a randomly chosen class - rare classes included.

3. Unknown is not negative. DDR has no optic-disc masks. Its OD channel is
   excluded from the loss rather than trained as "no disc here", which would
   teach the network to suppress the disc on 383 of 437 images.

4. Masks are downscaled by area and any coverage counts as positive, so a
   microaneurysm smaller than a working pixel still survives the resize.
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
IDRID = ROOT / "local-data" / "idrid" / "A.%20Segmentation" / "A. Segmentation"
DDR = ROOT / "local-data" / "ddr-lesions" / "lesion_segmentation"
CACHE = ROOT / "local-data" / "lesion-cache"
#: Overridable so a second run never overwrites the first.
OUT = Path(os.environ.get("LESION_OUT", ROOT / "local-data" / "lesion-run"))

CLASSES = ["microaneurysm", "hemorrhage", "hard_exudate", "soft_exudate", "optic_disc"]
IDRID_DIRS = ["1. Microaneurysms", "2. Haemorrhages", "3. Hard Exudates", "4. Soft Exudates",
              "5. Optic Disc"]
IDRID_SUFFIX = ["MA", "HE", "EX", "SE", "OD"]
DDR_DIRS = ["MA", "HE", "EX", "SE"]

WORK = 1440
CROP = 512
BATCH = 8
LR = 3e-4
WEIGHT_DECAY = 1e-4
ITERATIONS = int(os.environ.get("LESION_ITERATIONS", 12000))
EVAL_EVERY = int(os.environ.get("LESION_EVAL_EVERY", 1000))
ENCODER = "efficientnet-b3"
SEED = 42
WORKERS = 0 if sys.platform == "win32" else 4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255


# --- Index ------------------------------------------------------------------


def idrid_records(split: str) -> list[dict]:
    folder = {"train": "a. Training Set", "test": "b. Testing Set"}[split]
    out = []
    for img in sorted((IDRID / "1. Original Images" / folder).glob("*.jpg")):
        masks = [IDRID / "2. All Segmentation Groundtruths" / folder / d / f"{img.stem}_{s}.tif"
                 for d, s in zip(IDRID_DIRS, IDRID_SUFFIX)]
        # IDRiD omits the file when an image has none of that lesion: known
        # negative. Every channel, the optic disc included, is annotated.
        out.append({"id": f"idrid-{split}/{img.stem}", "image": img, "masks": masks,
                    "known": [True] * 5})
    return out


def ddr_records(split: str) -> list[dict]:
    label = DDR / split / ("segmentation label" if split == "valid" else "label")
    out = []
    for img in sorted((DDR / split / "image").glob("*.jpg")):
        masks = [label / d / f"{img.stem}.tif" for d in DDR_DIRS] + [None]
        missing = [m for m in masks[:4] if not m.exists()]
        if missing:
            raise FileNotFoundError(f"DDR {split}: no mask {missing[0]}")
        out.append({"id": f"ddr-{split}/{img.stem}", "image": img, "masks": masks,
                    "known": [True] * 4 + [False]})
    return out


# --- Preprocessing ------------------------------------------------------------


def retina_bbox(arr: np.ndarray) -> tuple[int, int, int, int]:
    """Same rule as backend classifier.retina_bbox, so the product crops alike."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(gray > gray.mean() * 0.12)
    if not len(ys):
        return 0, arr.shape[0], 0, arr.shape[1]
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def work_size(h: int, w: int) -> tuple[int, int]:
    scale = WORK / max(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def load_mask(path: Path | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None or not path.exists():
        return np.zeros(shape, dtype=np.uint8)
    m = np.asarray(Image.open(path))
    if m.ndim == 3:
        # Drop an alpha channel before taking the max: IDRiD_81_EX.tif is RGBA
        # with an opaque alpha, which once read as 100% hard exudate.
        m = m[..., :3].max(axis=-1)
    if m.shape != shape:
        raise ValueError(f"{path}: mask {m.shape} against image {shape}")
    return (m > 0).astype(np.uint8)


#: Positive pixels remembered per class for lesion-centred sampling.
POINTS = 4000


def cache_record(rec: dict) -> Path:
    """Crop to the retina, scale to WORK, store once as memory-mappable files.

    image.npy is the RGB working image; bits.npy holds all five masks in one
    byte per pixel (bit c = class c). Uncompressed .npy so training reads
    tiles straight from disk instead of holding ~5 GB of images in RAM.
    """
    path = CACHE / rec["id"].replace("/", "__")
    if (path / "meta.npz").exists():
        return path
    arr = np.asarray(Image.open(rec["image"]).convert("RGB"))
    top, bottom, left, right = retina_bbox(arr)
    h, w = work_size(bottom - top, right - left)
    img = cv2.resize(arr[top:bottom, left:right], (w, h), interpolation=cv2.INTER_AREA)
    bits = np.zeros((h, w), dtype=np.uint8)
    points = []
    rng = np.random.default_rng(SEED)
    for c, m in enumerate(rec["masks"]):
        full = load_mask(m, arr.shape[:2])[top:bottom, left:right].astype(np.float32)
        mask = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA) > 0
        bits |= mask.astype(np.uint8) << c
        ys, xs = np.nonzero(mask)
        keep = rng.choice(len(ys), min(POINTS, len(ys)), replace=False) if len(ys) else []
        points.append(np.stack([ys[keep], xs[keep]], 1).astype(np.int32) if len(ys)
                      else np.zeros((0, 2), np.int32))
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "image.npy", img)
    np.save(path / "bits.npy", bits)
    # meta last: its presence marks the entry complete.
    np.savez(path / "meta.npz", known=np.array(rec["known"]),
             bbox=np.array([top, bottom, left, right]), shape=np.array(arr.shape[:2]),
             **{f"points{c}": pts for c, pts in enumerate(points)})
    return path


def load_item(path: Path) -> dict:
    """A cached image with its masks unpacked - for whole-image evaluation."""
    meta = np.load(path / "meta.npz")
    bits = np.load(path / "bits.npy")
    return {"image": np.load(path / "image.npy"),
            "masks": np.stack([(bits >> c) & 1 for c in range(5)]),
            "known": meta["known"], "bbox": meta["bbox"], "shape": meta["shape"]}


# --- Training data --------------------------------------------------------------


class Tiles(Dataset):
    """Random CROP tiles, half centred on a positive pixel of a random class."""

    def __init__(self, paths: list[Path], length: int):
        self.items = []
        for p in paths:
            meta = np.load(p / "meta.npz")
            self.items.append({
                "image": np.load(p / "image.npy", mmap_mode="r"),
                "bits": np.load(p / "bits.npy", mmap_mode="r"),
                "known": meta["known"],
                "points": [meta[f"points{c}"] for c in range(5)],
            })
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _):
        item = random.choice(self.items)
        known = item["known"]
        h, w = item["bits"].shape

        # Scale augmentation by choosing the source window size: cut a
        # (CROP / scale) window, then resize only that window to CROP.
        region = int(round(CROP / np.random.uniform(0.8, 1.25)))
        cy = cx = None
        if np.random.rand() < 0.5:
            present = [c for c in range(5) if known[c] and len(item["points"][c])]
            if present:
                pts = item["points"][random.choice(present)]
                cy, cx = pts[np.random.randint(len(pts))]
        if cy is None:
            cy, cx = np.random.randint(h), np.random.randint(w)
        jitter = region // 4
        y0 = int(cy) - region // 2 + np.random.randint(-jitter, jitter + 1)
        x0 = int(cx) - region // 2 + np.random.randint(-jitter, jitter + 1)
        y0 = int(np.clip(y0, min(0, h - region), max(0, h - region)))
        x0 = int(np.clip(x0, min(0, w - region), max(0, w - region)))

        # Window may overhang a small image; the overhang is black background.
        img = np.zeros((region, region, 3), np.uint8)
        bits = np.zeros((region, region), np.uint8)
        sy, sx = max(0, y0), max(0, x0)
        ey, ex = min(h, y0 + region), min(w, x0 + region)
        img[sy - y0:ey - y0, sx - x0:ex - x0] = item["image"][sy:ey, sx:ex]
        bits[sy - y0:ey - y0, sx - x0:ex - x0] = item["bits"][sy:ey, sx:ex]
        if region != CROP:
            img = cv2.resize(img, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
            bits = cv2.resize(bits, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        masks = np.stack([(bits >> c) & 1 for c in range(5)])
        img = img.astype(np.float32)

        if np.random.rand() < 0.5:
            img, masks = img[:, ::-1], masks[:, :, ::-1]
        k = np.random.randint(4)
        img, masks = np.rot90(img, k), np.rot90(masks, k, axes=(1, 2))
        img = np.clip((img - 128) * np.random.uniform(0.85, 1.15) + 128 + np.random.uniform(-12, 12), 0, 255)

        x = ((img - MEAN) / STD).transpose(2, 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(masks, dtype=np.float32)),
                torch.from_numpy(known.astype(np.float32)))


def loss_fn(logits, target, known):
    """BCE plus soft Dice, per channel, only where the channel is annotated."""
    k = known[:, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * k).sum() / (k.sum() * logits.shape[2] * logits.shape[3]).clamp(min=1)
    p = torch.sigmoid(logits)
    inter = (p * target * k).sum(dim=(0, 2, 3))
    denom = ((p + target) * k).sum(dim=(0, 2, 3))
    # Dice only where the batch holds positives of that class. On an empty
    # target, soft Dice is minimised by predicting nothing anywhere, so for a
    # rare class (soft exudates: 137 of 437 training images) most batches
    # pushed the channel towards silence - run 1 lost soft exudates mid-run
    # (valid AUPR 0.49 -> 0.02). BCE still covers the negatives.
    present = (target * k).sum(dim=(0, 2, 3)) > 0
    dice = 1 - (2 * inter + 1) / (denom + 1)
    return bce + (dice[present].mean() if present.any() else 0.0)


# --- Evaluation -------------------------------------------------------------------


def build_model(pretrained: bool = True) -> nn.Module:
    return smp.Unet(ENCODER, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=len(CLASSES))


@torch.no_grad()
def predict_full(model: nn.Module, img: np.ndarray) -> np.ndarray:
    """Sigmoid maps for a whole working-resolution image, padded to /32."""
    h, w = img.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    x = ((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
    x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
    with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
        out = model(torch.from_numpy(x)[None].to(DEVICE)).float()
    return torch.sigmoid(out)[0, :, :h, :w].cpu().numpy()


def aupr(prob: np.ndarray, truth: np.ndarray) -> float | None:
    """Area under the precision-recall curve, step-wise (average precision).

    The IDRiD challenge's lesion metric. None when the class is absent from
    every evaluated image: precision-recall is undefined without positives.
    """
    if not truth.any():
        return None
    order = np.argsort(-prob, kind="stable")
    t = truth[order]
    tp = np.cumsum(t)
    precision = tp / np.arange(1, len(t) + 1)
    return float((precision * t).sum() / t.sum())


def evaluate(model: nn.Module, paths: list[Path]) -> dict:
    """Pooled pixel AUPR per class at working resolution (selection only;
    the reported test figures are computed at native resolution)."""
    was_training = model.training
    model.eval()
    probs = {c: [] for c in range(5)}
    truths = {c: [] for c in range(5)}
    for p in paths:
        item = load_item(p)
        pred = predict_full(model, item["image"])
        for c in range(5):
            if item["known"][c]:
                # Every 4th pixel each way: AUPR over ~10^8 pixels would cost
                # minutes per evaluation and move the selection by nothing.
                probs[c].append(pred[c, ::4, ::4].ravel())
                truths[c].append(item["masks"][c, ::4, ::4].ravel().astype(bool))
    # Restore the caller's mode. Forcing train() here once left an evaluation
    # scoring the test set with BatchNorm in training mode, updating its
    # running statistics from test images.
    model.train(was_training)
    return {CLASSES[c]: aupr(np.concatenate(probs[c]), np.concatenate(truths[c]))
            for c in range(5) if probs[c]}


# --- Run --------------------------------------------------------------------------


def main() -> None:
    started = time.time()
    records = {"train": idrid_records("train") + ddr_records("train"), "valid": ddr_records("valid")}
    print({k: len(v) for k, v in records.items()})
    paths = {}
    for split, recs in records.items():
        paths[split] = []
        for i, r in enumerate(recs, 1):
            paths[split].append(cache_record(r))
            if i % 100 == 0:
                print(f"  cached {split} {i}/{len(recs)}", flush=True)
    print(f"cache ready in {time.time() - started:.0f}s")

    OUT.mkdir(parents=True, exist_ok=True)
    model = build_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=ITERATIONS,
                                                pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    loader = DataLoader(Tiles(paths["train"], ITERATIONS * BATCH), batch_size=BATCH,
                        num_workers=WORKERS, drop_last=True)

    best, history, step, tick = -1.0, [], 0, time.time()
    for x, y, known in loader:
        x, y, known = x.to(DEVICE), y.to(DEVICE), known.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y, known)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1

        if step % 100 == 0:
            rate = (time.time() - tick) / 100
            print(f"step {step}/{ITERATIONS}  loss {loss.item():.4f}  {rate:.2f}s/step  "
                  f"eta {rate * (ITERATIONS - step) / 60:.0f}m", flush=True)
            tick = time.time()

        if step % EVAL_EVERY == 0 or step == ITERATIONS:
            scores = evaluate(model, paths["valid"])
            lesion = [v for k, v in scores.items() if k != "optic_disc" and v is not None]
            mean = float(np.mean(lesion))
            history.append({"step": step, "valid_aupr": scores, "mean_lesion_aupr": mean})
            print(f"  valid AUPR {json.dumps({k: round(v, 4) for k, v in scores.items() if v is not None})}"
                  f"  mean {mean:.4f}", flush=True)
            # Selection on DDR valid only; the test sets are never read here.
            if mean > best:
                best = mean
                torch.save(model.state_dict(), OUT / "lesions_best.pt")
            (OUT / "history.json").write_text(json.dumps(history, indent=2))

    meta = {"classes": CLASSES, "encoder": ENCODER, "work": WORK, "crop": CROP, "batch": BATCH,
            "iterations": ITERATIONS, "lr": LR, "best_mean_lesion_aupr_valid": best,
            "counts": {k: len(v) for k, v in records.items()},
            "minutes": round((time.time() - started) / 60, 1),
            "versions": {"torch": torch.__version__, "smp": smp.__version__}}
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
