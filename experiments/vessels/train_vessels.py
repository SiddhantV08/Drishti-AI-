"""Retinal vessel segmentation - training.

    .venv-train/Scripts/python.exe experiments/vessels/train_vessels.py

Data: FIVES (Jin et al., Scientific Data 2022, CC BY 4.0) - 800 photographs at
2048x2048 with expert vessel masks, 200 each of normal, diabetic retinopathy,
glaucoma and AMD eyes. Roles, fixed before training:

    train   540 of FIVES train
    select  60 of FIVES train (15 per disease group, fixed seed) - checkpoint
            choice and the probability threshold
    test    FIVES test (200) - evaluate_vessels.py only

Same approach as the lesion model (experiments/lesions/train_lesions.py): crop
to the retina, scale the longer side to WORK, train on CROP tiles, one byte
per pixel on disk read through memory maps. Vessels cover ~7% of pixels and
run everywhere, so tiles are sampled uniformly - no lesion-centring needed.
Capillaries are 2-4 px wide at 2048 px; WORK keeps them at least ~2 px.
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
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
FIVES = ROOT / "local-data" / "fives" / "FIVES A Fundus Image Dataset for AI-based Vessel Segmentation"
CACHE = ROOT / "local-data" / "vessel-cache"
OUT = ROOT / "local-data" / "vessel-run"

WORK = 1440
CROP = 512
BATCH = 8
LR = 3e-4
WEIGHT_DECAY = 1e-4
ITERATIONS = int(os.environ.get("VESSEL_ITERATIONS", 8000))
EVAL_EVERY = int(os.environ.get("VESSEL_EVAL_EVERY", 1000))
ENCODER = "efficientnet-b3"
SELECT_PER_GROUP = 15
#: FIVES training masks with no vessel pixels at all - a fundus photograph
#: always shows vessels, so these labels are broken. Excluded from training and
#: selection; found by scanning all 800 masks (2026-12-13). The test set is
#: used as published.
BROKEN_MASKS = {"fives-train/447_G", "fives-train/448_G"}
SEED = 42
WORKERS = 0 if sys.platform == "win32" else 4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255


def records(split: str) -> list[dict]:
    """FIVES file pairs. `split` is train / select / test."""
    folder = "test" if split == "test" else "train"
    out = []
    for img in sorted((FIVES / folder / "Original").glob("*.png")):
        mask = FIVES / folder / "Ground truth" / img.name
        if not mask.exists():
            raise FileNotFoundError(mask)
        out.append({"id": f"fives-{folder}/{img.stem}", "image": img, "mask": mask,
                    "group": img.stem.split("_")[1]})
    if split == "test":
        return out
    out = [r for r in out if r["id"] not in BROKEN_MASKS]
    rng = random.Random(SEED)
    select = set()
    for g in sorted({r["group"] for r in out}):
        ids = [r["id"] for r in out if r["group"] == g]
        select.update(rng.sample(ids, SELECT_PER_GROUP))
    return [r for r in out if (r["id"] in select) == (split == "select")]


def retina_bbox(arr: np.ndarray) -> tuple[int, int, int, int]:
    """Same rule as backend classifier.retina_bbox."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(gray > gray.mean() * 0.12)
    if not len(ys):
        return 0, arr.shape[0], 0, arr.shape[1]
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    # Greyscale, not a max over channels: 11 FIVES masks are RGBA with a fully
    # opaque alpha channel, which a channel max reads as "vessel everywhere".
    m = np.asarray(Image.open(path).convert("L"))
    if m.shape != shape:
        raise ValueError(f"{path}: mask {m.shape} against image {shape}")
    return (m > 127).astype(np.uint8)


def cache_record(rec: dict) -> Path:
    path = CACHE / rec["id"].replace("/", "__")
    if (path / "meta.npz").exists():
        return path
    arr = np.asarray(Image.open(rec["image"]).convert("RGB"))
    top, bottom, left, right = retina_bbox(arr)
    scale = WORK / max(bottom - top, right - left)
    h, w = max(1, round((bottom - top) * scale)), max(1, round((right - left) * scale))
    img = cv2.resize(arr[top:bottom, left:right], (w, h), interpolation=cv2.INTER_AREA)
    full = load_mask(rec["mask"], arr.shape[:2])[top:bottom, left:right].astype(np.float32)
    # Area-average then threshold at half: a vessel keeps its width on downscale
    # (unlike "any coverage", which would fatten every capillary).
    mask = (cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "image.npy", img)
    np.save(path / "mask.npy", mask)
    np.savez(path / "meta.npz", bbox=np.array([top, bottom, left, right]),
             shape=np.array(arr.shape[:2]))
    return path


def load_item(path: Path) -> dict:
    meta = np.load(path / "meta.npz")
    return {"image": np.load(path / "image.npy"), "mask": np.load(path / "mask.npy"),
            "bbox": meta["bbox"], "shape": meta["shape"]}


class Tiles(Dataset):
    def __init__(self, paths: list[Path], length: int):
        self.items = [(np.load(p / "image.npy", mmap_mode="r"), np.load(p / "mask.npy", mmap_mode="r"))
                      for p in paths]
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, _):
        image, mask = random.choice(self.items)
        h, w = mask.shape
        region = int(round(CROP / np.random.uniform(0.8, 1.25)))
        y0 = np.random.randint(min(0, h - region), max(0, h - region) + 1)
        x0 = np.random.randint(min(0, w - region), max(0, w - region) + 1)
        img = np.zeros((region, region, 3), np.uint8)
        m = np.zeros((region, region), np.uint8)
        sy, sx, ey, ex = max(0, y0), max(0, x0), min(h, y0 + region), min(w, x0 + region)
        img[sy - y0:ey - y0, sx - x0:ex - x0] = image[sy:ey, sx:ex]
        m[sy - y0:ey - y0, sx - x0:ex - x0] = mask[sy:ey, sx:ex]
        if region != CROP:
            img = cv2.resize(img, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
            m = cv2.resize(m, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        img = img.astype(np.float32)
        if np.random.rand() < 0.5:
            img, m = img[:, ::-1], m[:, ::-1]
        k = np.random.randint(4)
        img, m = np.rot90(img, k), np.rot90(m, k)
        img = np.clip((img - 128) * np.random.uniform(0.85, 1.15) + 128 + np.random.uniform(-12, 12), 0, 255)
        x = ((img - MEAN) / STD).transpose(2, 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None])


def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / ((p + target).sum() + 1)
    return bce + dice


def build_model(pretrained: bool = True):
    return smp.Unet(ENCODER, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1)


@torch.no_grad()
def predict_full(model, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = ((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)
    x = np.pad(x, ((0, 0), (0, (-h) % 32), (0, (-w) % 32)))
    with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
        out = model(torch.from_numpy(x)[None].to(DEVICE)).float()
    return torch.sigmoid(out)[0, 0, :h, :w].cpu().numpy()


def dice_at_best(model, paths) -> tuple[float, float]:
    """(best Dice, its threshold) over the selection split at working size."""
    grid = np.linspace(0.1, 0.9, 81)
    tp = np.zeros_like(grid); fp = np.zeros_like(grid); fn = np.zeros_like(grid)
    was_training = model.training
    model.eval()
    for p in paths:
        item = load_item(p)
        prob = predict_full(model, item["image"])[::2, ::2].ravel()
        truth = item["mask"][::2, ::2].ravel().astype(bool)
        above = prob[None, :] >= grid[:, None]
        tp += (above & truth).sum(1); fp += (above & ~truth).sum(1); fn += (~above & truth).sum(1)
    # Restore the caller's mode. Forcing train() here once left an evaluation
    # scoring the test set with BatchNorm in training mode, updating its
    # running statistics from test images.
    model.train(was_training)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    k = int(np.argmax(dice))
    return float(dice[k]), round(float(grid[k]), 3)


def main() -> None:
    started = time.time()
    recs = {s: records(s) for s in ("train", "select")}
    assert not {r["id"] for r in recs["train"]} & {r["id"] for r in recs["select"]}
    print({k: len(v) for k, v in recs.items()})
    paths = {s: [cache_record(r) for r in v] for s, v in recs.items()}
    print(f"cache ready in {time.time() - started:.0f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    model = build_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=ITERATIONS, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    loader = DataLoader(Tiles(paths["train"], ITERATIONS * BATCH), batch_size=BATCH,
                        num_workers=WORKERS, drop_last=True)

    best, history, step, tick = -1.0, [], 0, time.time()
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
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
            dice, thr = dice_at_best(model, paths["select"])
            history.append({"step": step, "select_dice": dice, "threshold": thr})
            print(f"  select Dice {dice:.4f} at threshold {thr}", flush=True)
            if dice > best:
                best = dice
                torch.save(model.state_dict(), OUT / "vessels_best.pt")
            (OUT / "history.json").write_text(json.dumps(history, indent=2))

    meta = {"encoder": ENCODER, "work": WORK, "crop": CROP, "batch": BATCH, "iterations": ITERATIONS,
            "lr": LR, "best_select_dice": best, "counts": {k: len(v) for k, v in recs.items()},
            "minutes": round((time.time() - started) / 60, 1),
            "versions": {"torch": torch.__version__, "smp": smp.__version__}}
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
