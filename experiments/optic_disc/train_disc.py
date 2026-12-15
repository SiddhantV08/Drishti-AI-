"""Optic disc segmentation - a dedicated whole-retina model.

Why not the lesion network's disc channel: it was trained on 512-px tiles of
IDRiD photographs. A tile shows a bright patch but not where it sits in the
eye, and every IDRiD photo comes from one camera. On Messidor-2 the channel
fired across more than 6% of the frame on 46 of 120 sampled photos, and no
disc was drawn on 17. This model sees the whole retina at once, so "one disc,
at the nerve head, where the vessels converge" is learnable, and it trains
under heavy colour, brightness and blur variation to stand in for cameras it
has never seen.

Data: IDRiD segmentation set (CC BY 4.0), the only disc masks used.
  - 44 training images, 10 selection images (fixed seed), never the test set;
  - IDRiD's 27 official test images are scored once, by evaluate_disc.py.

Runs locally from `.venv-train`:

    python experiments/optic_disc/train_disc.py
"""

import json
import os
import random
import sys
import time
from pathlib import Path

import torch  # first: on Windows, numpy/pandas before torch breaks c10.dll
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "lesions"))
from train_lesions import IDRID, load_mask, retina_bbox  # noqa: E402

OUT = Path(os.environ.get("DISC_OUT", ROOT / "local-data" / "disc-run"))
SIZE = 512
BATCH = 8
STEPS = int(os.environ.get("DISC_STEPS", 3000))
EVAL_EVERY = 250
LR = 3e-4
ENCODER = "efficientnet-b0"
SEED = 42
N_SELECT = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255


def records(split: str) -> list[tuple[Path, Path]]:
    folder = {"train": "a. Training Set", "test": "b. Testing Set"}[split]
    out = []
    for img in sorted((IDRID / "1. Original Images" / folder).glob("*.jpg")):
        mask = IDRID / "2. All Segmentation Groundtruths" / folder / "5. Optic Disc" / f"{img.stem}_OD.tif"
        if not mask.exists():
            sys.exit(f"missing disc mask {mask}")
        out.append((img, mask))
    return out


def prepare(img: np.ndarray, mask: np.ndarray | None = None):
    """Crop to the retina and resize to SIZE x SIZE - the same rule the app uses."""
    top, bottom, left, right = retina_bbox(img)
    x = cv2.resize(img[top:bottom, left:right], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    if mask is None:
        return x, (top, bottom, left, right)
    m = cv2.resize(mask[top:bottom, left:right], (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    return x, m


def load(pairs):
    out = []
    for img_path, mask_path in pairs:
        img = np.asarray(Image.open(img_path).convert("RGB"))
        out.append(prepare(img, load_mask(mask_path, img.shape[:2])))
    return out


def augment(img: np.ndarray, mask: np.ndarray):
    """Geometry, then the colour and sharpness of cameras IDRiD does not cover."""
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    angle = random.uniform(-25, 25)
    scale = random.uniform(0.85, 1.15)
    M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, scale)
    M[:, 2] += np.random.uniform(-0.08, 0.08, 2) * SIZE
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST)

    x = img.astype(np.float32) / 255
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + random.uniform(-20, 20)) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * random.uniform(0.6, 1.4), 0, 1)
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    x = x * np.random.uniform(0.7, 1.3, 3).astype(np.float32)          # per-channel cast
    x = np.clip(x, 0, 1) ** random.uniform(0.6, 1.7)                  # exposure curve
    x = (x - 0.5) * random.uniform(0.7, 1.3) + 0.5 + random.uniform(-0.12, 0.12)
    if random.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 2.5))
    if random.random() < 0.3:
        x = x + np.random.normal(0, random.uniform(0.005, 0.03), x.shape).astype(np.float32)
    return np.clip(x * 255, 0, 255), mask


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


def build_model(pretrained: bool = True):
    return smp.Unet(ENCODER, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1)


def largest_component(prob: np.ndarray, threshold: float) -> np.ndarray:
    """The app draws one disc: the largest connected region above threshold."""
    m = (prob >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    return (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


@torch.no_grad()
def predict(model, img: np.ndarray) -> np.ndarray:
    model.eval()
    return torch.sigmoid(model(to_tensor(img)[None].to(DEVICE)))[0, 0].float().cpu().numpy()


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    started = time.time()

    pairs = records("train")
    order = list(range(len(pairs)))
    random.Random(SEED).shuffle(order)
    select_idx = sorted(order[:N_SELECT])
    train = load([pairs[i] for i in order[N_SELECT:]])
    select = load([pairs[i] for i in select_idx])
    print(f"train {len(train)}, selection {len(select)} ({time.time() - started:.0f}s to load)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    model = build_model().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)

    best, history, tick = -1.0, [], time.time()
    for step in range(1, STEPS + 1):
        model.train()
        batch = [augment(*random.choice(train)) for _ in range(BATCH)]
        x = torch.stack([to_tensor(i) for i, _ in batch]).to(DEVICE)
        y = torch.stack([torch.from_numpy(m.astype(np.float32)) for _, m in batch])[:, None].to(DEVICE)
        logits = model(x)
        p = torch.sigmoid(logits)
        loss = (F.binary_cross_entropy_with_logits(logits, y)
                + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % 100 == 0:
            rate = (time.time() - tick) / 100
            print(f"step {step}/{STEPS}  loss {loss.item():.4f}  eta {rate * (STEPS - step) / 60:.0f}m",
                  flush=True)
            tick = time.time()
        if step % EVAL_EVERY == 0 or step == STEPS:
            scores = [dice(largest_component(predict(model, i), 0.5), m.astype(np.uint8)) for i, m in select]
            mean = float(np.mean(scores))
            history.append({"step": step, "selection_dice": mean, "min": float(min(scores))})
            print(f"  selection Dice {mean:.4f} (worst {min(scores):.4f})", flush=True)
            # Chosen on the 10 selection images only; the test set is never read here.
            if mean > best:
                best = mean
                torch.save(model.state_dict(), OUT / "disc_best.pt")
            (OUT / "history.json").write_text(json.dumps(history, indent=2))

    meta = {"encoder": ENCODER, "size": SIZE, "steps": STEPS, "batch": BATCH, "lr": LR,
            "threshold": 0.5, "selection_ids": [pairs[i][0].stem for i in select_idx],
            "n_train": len(train), "best_selection_dice": best,
            "minutes": round((time.time() - started) / 60, 1),
            "versions": {"torch": torch.__version__, "smp": smp.__version__}}
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
