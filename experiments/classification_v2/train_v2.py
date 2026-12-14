"""DR grader v2 - Kaggle training script.

Run on Kaggle: GPU **T4 x2**, Internet **On**, as a committed version
(Save Version -> Save & Run All). Attach two inputs:
    - APTOS 2019 Blindness Detection           (competition)
    - samriddhibagchi/ddr-dataset-credits-to-authors   (DDR, official splits)

What changed from v1 (experiments/classification/train_aptos.py), and why:

1. More data. APTOS alone (3,662) became APTOS + DDR's official train split
   (6,260 gradable) - 9,922 images from India and 147 Chinese hospitals, so the
   network sees more than one population's cameras.

2. A held-out tuning set. The shipped artifact is an ensemble, and an average
   of five networks has a narrower output spread than any one of them, so cut
   points fitted on single-model out-of-fold scores would sit in the wrong
   place. DDR's official *valid* split is never trained on; the exported
   ensemble scores it here, and the cut points and calibration are fitted on
   those scores afterwards (scripts/fit_v2_operating_point.py).

3. Locked test sets. DDR's official *test* split is scored by the ensemble but
   only read after the operating point is fixed. IDRiD and Messidor-2 are
   never touched here at all - they are graded locally, through the product's
   own ONNX path.

4. EfficientNet-B3 at 512 px instead of B0 at 456, with an EMA of the weights,
   rotation/scale/contrast augmentation, and all five folds exported as one
   ONNX graph that averages them over the image and its mirror.

5. Images are decoded with PIL, exactly as backend/app/main.py decodes an
   upload. cv2 and PIL ship different JPEG decoders, and DDR is JPEG - training
   on one decoder and serving through the other is a silent input shift.

Unchanged, on purpose: Ben Graham preprocessing (identical to
backend/app/services/classifier.preprocess, at the new size), and the ordinal
head - one continuous severity score, cut into grades afterwards.

Outputs in /kaggle/working:
    dr_effnetb3_ordinal_ens4.onnx  the ensemble; input "fundus", output "grade"
    v2_fold{k}.pt                  EMA weights per fold
    oof_v2.csv                     each training image scored by the fold
                                   model that did not see it (diagnostics)
    tune_predictions.csv           ensemble scores on DDR valid (fitting)
    test_predictions.csv           ensemble scores on DDR test (locked)
    member_scores.csv              every member's score on DDR valid and test,
                                   excluded members included (diagnostics)
    run_meta.json                  config, counts, versions, timings

Resuming: if the 12-hour limit cuts a run short, attach that version's output
as an extra input and run again. Any v2_fold{k}.pt found under /kaggle/input is
loaded instead of retrained.
"""

import gc
import glob
import json
import math
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import PIL
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

INPUT = "/kaggle/input"
OUT = "/kaggle/working"
ARCH = "efficientnet_b3"
SIZE = 512
#: Split across the two T4s by DataParallel: 16 per GPU.
BATCH = 32
EPOCHS = 15
WARMUP_EPOCHS = 1
FOLDS = 5
LR = 3e-4
WEIGHT_DECAY = 1e-4
EMA_DECAY = 0.999
SEED = 42
WORKERS = 4
#: Members trained but left out of the shipped ensemble. Fold 2's network
#: diverges on some ordinary photos: on DDR train 007-2309-100 (grade 0) it
#: outputs 4,223 where the other four give 0.5-1.3, growing from block 4
#: onward, and it pushed five DDR train/valid images past 30 in the
#: five-member run. It was also the weakest fold (OOF QWK 0.834). Its
#: out-of-fold rows stay in oof_v2.csv, flagged by fold, and are not used for
#: fitting: no shipped member scored them out of fold.
EXCLUDED_MEMBERS = (2,)
#: Ben Graham's subtraction maps the black surround to ~128; rotation has to
#: fill the corners it exposes with the same grey, or the network learns the
#: rotation angle from the corners.
FILL = (128, 128, 128)

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Measured on Kaggle's T4 x2 with torch 2.11+cu130 (2026-12-13): DataParallel
# with channels_last fails inside cuDNN (CUDNN_STATUS_EXECUTION_FAILED_CUDART),
# with or without benchmark; cudnn.benchmark with DataParallel ran 6x slower.
# Contiguous tensors with benchmark off: 0.44 s per 32-image step, no failure.
torch.backends.cudnn.benchmark = False


# --- Data -------------------------------------------------------------------


def find_one(pattern: str, what: str) -> str:
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        listing = glob.glob(f"{INPUT}/*") + glob.glob(f"{INPUT}/*/*")
        raise FileNotFoundError(f"{what} not found ({pattern}). Inputs: {listing}")
    return hits[0]


def load_records() -> pd.DataFrame:
    """Every image with its source, label and role.

    role: train (CV folds), tune (fit cut points/calibration), test (locked).
    DDR grade 5 means "poor quality" - not a severity, so not graded here.
    """
    # Kaggle has mounted competitions at more than one path; search, as v1 does.
    roots = [os.path.dirname(c) for c in glob.glob(f"{INPUT}/**/train.csv", recursive=True)
             if os.path.isdir(os.path.join(os.path.dirname(c), "train_images"))]
    if not roots:
        find_one(f"{INPUT}/**/train_images", "APTOS train.csv beside train_images/")
    aptos_root = roots[0]
    aptos = pd.read_csv(f"{aptos_root}/train.csv")
    frames = [pd.DataFrame({
        "id": "aptos/" + aptos.id_code,
        "path": aptos_root + "/train_images/" + aptos.id_code + ".png",
        "label": aptos.diagnosis.astype(int),
        "source": "aptos",
        "role": "train",
    })]

    ddr_root = os.path.dirname(find_one(f"{INPUT}/**/DR_grading/train.txt", "DDR"))
    for split, role in (("train", "train"), ("valid", "tune"), ("test", "test")):
        rows = pd.read_csv(f"{ddr_root}/{split}.txt", sep=" ", header=None,
                           names=["file", "label"])
        rows = rows[rows.label <= 4]
        frames.append(pd.DataFrame({
            "id": f"ddr-{split}/" + rows.file,
            "path": f"{ddr_root}/{split}/" + rows.file,
            "label": rows.label.astype(int),
            "source": "ddr",
            "role": role,
        }))

    df = pd.concat(frames, ignore_index=True)
    missing = [p for p in df.path if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed images missing, e.g. {missing[:3]}")
    return df


def preprocess(path: str) -> np.ndarray:
    """Ben Graham preprocessing - must match classifier.preprocess exactly.

    Decoded with PIL because that is how the API decodes an upload.
    """
    arr = np.asarray(Image.open(path).convert("RGB"))

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mask = gray > gray.mean() * 0.12
    if mask.any():
        ys, xs = np.nonzero(mask)
        arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    arr = cv2.resize(arr, (SIZE, SIZE))
    blur = cv2.GaussianBlur(arr, (0, 0), SIZE / 30)
    return cv2.addWeighted(arr, 4, blur, -4, 128)


class Unprocessed(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(preprocess(self.paths[i]))


def scratch_dir(needed: int) -> str:
    """A directory with room for the cache, chosen by measuring, not assuming."""
    for d in ("/kaggle/temp", tempfile.gettempdir()):
        os.makedirs(d, exist_ok=True)
        free = shutil.disk_usage(d).free
        print(f"  {d}: {free / 1e9:.1f} GB free")
        if free > needed * 1.1:
            return d
    raise RuntimeError(f"no scratch directory has {needed / 1e9:.1f} GB free")


def build_cache(paths: list[str]) -> np.ndarray:
    """Preprocess every image once into a memmapped uint8 array (see v1)."""
    needed = len(paths) * SIZE * SIZE * 3
    path = os.path.join(scratch_dir(needed), "cache_v2.npy")
    cache = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8,
                                      shape=(len(paths), SIZE, SIZE, 3))
    started = time.time()
    at = 0
    for batch in DataLoader(Unprocessed(paths), batch_size=32, num_workers=WORKERS):
        cache[at : at + len(batch)] = batch.numpy()
        at += len(batch)
        if at % 1024 < 32:
            print(f"  cached {at}/{len(paths)}  {time.time() - started:.0f}s", flush=True)
    cache.flush()
    assert at == len(paths), f"cached {at} of {len(paths)}"
    print(f"cache built in {time.time() - started:.0f}s -> {path}")
    return np.load(path, mmap_mode="r")


def augment(img: np.ndarray) -> np.ndarray:
    """Label-preserving variation a different camera or capture would produce.

    Fundus images have no canonical orientation, so any rotation and either
    mirror is safe. Mild zoom covers different fields of view; mild contrast
    and brightness cover residual exposure differences after preprocessing.
    """
    if np.random.rand() < 0.5:
        img = img[:, ::-1]
    angle = np.random.uniform(0, 360)
    scale = np.random.uniform(0.9, 1.1)
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, scale)
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (SIZE, SIZE),
                         flags=cv2.INTER_LINEAR, borderValue=FILL)
    contrast = np.random.uniform(0.85, 1.15)
    shift = np.random.uniform(-10, 10)
    img = (img.astype(np.float32) - 128) * contrast + 128 + shift
    return np.clip(img, 0, 255)


class Retinas(Dataset):
    def __init__(self, rows: np.ndarray, labels: np.ndarray, cache: np.ndarray, train: bool):
        self.rows, self.labels, self.cache, self.train = rows, labels, cache, train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        img = self.cache[self.rows[i]]
        img = augment(img) if self.train else img.astype(np.float32)
        x = np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32) / 255.0
        return torch.from_numpy(x), torch.tensor(float(self.labels[i]))


# --- Model ------------------------------------------------------------------


def build_model(pretrained: bool = True) -> nn.Module:
    return timm.create_model(ARCH, pretrained=pretrained, num_classes=1,
                             drop_rate=0.3, drop_path_rate=0.2)


class Ensemble(nn.Module):
    """The shipped model: mean over members, and over each image and its mirror.

    Exported as one graph so the API runs one session and the classifier keeps
    its single-scalar contract. Members stay addressable as members.<k> so
    Grad-CAM can read each one's feature map.
    """

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        both = torch.cat([x, torch.flip(x, dims=[3])], dim=0)
        out = torch.stack([m(both) for m in self.members]).mean(0)
        return out.reshape(2, -1, 1).mean(0)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader) -> np.ndarray:
    """fp32, not autocast: these scores fit the operating point that the fp32
    ONNX graph will be held to, so they should come from the same arithmetic."""
    model.eval()
    return np.concatenate([model(x.to(DEVICE)).float().view(-1).cpu().numpy()
                           for x, _ in loader])


def quick_qwk(raw: np.ndarray, true: np.ndarray) -> float:
    """Progress readout only: evenly spaced cuts, not the fitted ones."""
    return float(cohen_kappa_score(true, np.digitize(raw, [0.5, 1.5, 2.5, 3.5]),
                                   weights="quadratic"))


def loader(rows, labels, cache, train: bool) -> DataLoader:
    return DataLoader(Retinas(rows, labels, cache, train), batch_size=BATCH,
                      shuffle=train, drop_last=train, num_workers=WORKERS,
                      # Not persistent: the first run died in fold 2 with no
                      # Python error ("Kernel died") after two folds' workers,
                      # each mapping the 12.7 GB cache, had been left alive.
                      pin_memory=True, persistent_workers=False)


def memory_line() -> str:
    """Host memory at a glance, so an out-of-memory death shows in the log."""
    try:
        info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
        avail = int(info["MemAvailable"].split()[0]) / 2**20
        total = int(info["MemTotal"].split()[0]) / 2**20
        return f"  ram {total - avail:.1f}/{total:.0f} GB"
    except OSError:
        return ""


def previous_checkpoint(fold: int) -> str | None:
    hits = glob.glob(f"{INPUT}/**/v2_fold{fold}.pt", recursive=True)
    return hits[0] if hits else None


def train_fold(fold: int, tr: np.ndarray, va: np.ndarray, labels: np.ndarray,
               cache: np.ndarray) -> nn.Module:
    """Train one fold and return its EMA model, on DEVICE."""
    resumed = previous_checkpoint(fold)
    if resumed:
        print(f"fold {fold}: loading {resumed} instead of training", flush=True)
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(resumed, map_location="cpu"))
        shutil.copy(resumed, f"{OUT}/v2_fold{fold}.pt")
        return model.to(DEVICE)

    model = build_model().to(DEVICE)
    ema = timm.utils.ModelEmaV2(model, decay=EMA_DECAY)
    parallel = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model

    train_dl = loader(tr, labels[tr], cache, True)
    valid_dl = loader(va, labels[va], cache, False)
    steps = EPOCHS * len(train_dl)
    warmup = WARMUP_EPOCHS * len(train_dl)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(steps - warmup, 1)))))
    loss_fn = nn.SmoothL1Loss()
    scaler = torch.amp.GradScaler("cuda")

    for epoch in range(EPOCHS):
        started = time.time()
        parallel.train()
        total = 0.0
        for x, y in train_dl:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = loss_fn(parallel(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            total += loss.item() * len(x)

        took = time.time() - started
        left = (EPOCHS - epoch - 1) * took / 60
        line = (f"  fold {fold} epoch {epoch + 1}/{EPOCHS}  "
                f"loss {total / (len(train_dl) * BATCH):.4f}  {took:.0f}s  fold eta {left:.0f}m")
        # A learning curve, not a selection signal: nothing here picks an epoch.
        if (epoch + 1) % 3 == 0 or epoch + 1 == EPOCHS:
            line += f"  ema-qwk(even cuts) {quick_qwk(predict(ema.module, valid_dl), labels[va]):.3f}"
        print(line + memory_line(), flush=True)

    torch.save(ema.module.state_dict(), f"{OUT}/v2_fold{fold}.pt")
    member = ema.module
    del train_dl, valid_dl, opt, sched, parallel, model, ema
    gc.collect()
    torch.cuda.empty_cache()
    return member


def export_onnx(ensemble: Ensemble) -> str:
    path = f"{OUT}/dr_effnetb3_ordinal_ens{len(ensemble.members)}.onnx"
    ensemble = ensemble.cpu().eval()
    torch.onnx.export(
        ensemble, torch.randn(1, 3, SIZE, SIZE), path,
        input_names=["fundus"], output_names=["grade"],
        dynamic_axes={"fundus": {0: "batch"}, "grade": {0: "batch"}},
        opset_version=17,
        # TorchScript exporter: the dynamo path needs onnxscript, which
        # Kaggle's image does not ship (see v1's export_onnx).
        dynamo=False,
    )
    print(f"exported {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    return path


def check_onnx(path: str, ensemble: Ensemble, cache: np.ndarray, rows: np.ndarray) -> dict:
    """The exported graph must reproduce the PyTorch ensemble it came from."""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"checked": False, "reason": "onnxruntime not installed on this image"}
    x = np.stack([cache[r].transpose(2, 0, 1) for r in rows]).astype(np.float32) / 255.0
    with torch.no_grad():
        ref = ensemble.cpu().eval()(torch.from_numpy(x)).numpy().ravel()
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
        ["grade"], {"fundus": x})[0].ravel()
    return {"checked": True, "n": len(rows), "max_abs_diff": float(np.abs(ref - got).max())}


# --- Run --------------------------------------------------------------------


def main() -> None:
    run_started = time.time()
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  timm {timm.__version__}"
          f"  cv2 {cv2.__version__}  PIL {PIL.__version__}  gpus {torch.cuda.device_count()}")

    df = load_records()
    print(df.groupby(["role", "source", "label"]).size().unstack("label"))
    cache = build_cache(df.path.tolist())
    labels = df.label.to_numpy()

    train_idx = np.flatnonzero(df.role == "train")
    strata = (df.source + "_" + df.label.astype(str)).to_numpy()[train_idx]
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)

    oof = np.full(len(df), np.nan, dtype=np.float32)
    fold_of = np.full(len(df), -1)
    members = []
    timings = {}
    for fold, (tr, va) in enumerate(folds.split(train_idx, strata)):
        tr, va = train_idx[tr], train_idx[va]
        started = time.time()
        member = train_fold(fold, tr, va, labels, cache)
        oof[va] = predict(Ensemble([member]).to(DEVICE), loader(va, labels[va], cache, False))
        fold_of[va] = fold
        members.append(member)
        timings[f"fold{fold}_minutes"] = round((time.time() - started) / 60, 1)
        pd.DataFrame({"id": df.id[va], "source": df.source[va], "label": labels[va],
                      "fold": fold, "raw": oof[va]}).to_csv(
            f"{OUT}/oof_v2.csv", mode="w" if fold == 0 else "a", header=fold == 0, index=False)
        print(f"fold {fold} done in {timings[f'fold{fold}_minutes']}m; "
              f"oof qwk(even cuts) {quick_qwk(oof[va], labels[va]):.3f}", flush=True)

    # Every member on the held-out splits, so how the shipped ensemble was
    # chosen can be checked against its alternatives.
    held = np.flatnonzero(df.role.isin(["tune", "test"]))
    per_member = pd.DataFrame({"id": df.id[held], "role": df.role[held], "label": labels[held]})
    for k, m in enumerate(members):
        per_member[f"m{k}"] = predict(Ensemble([m]).to(DEVICE), loader(held, labels[held], cache, False))
    per_member.to_csv(f"{OUT}/member_scores.csv", index=False)
    print("member scores above 10 on DDR valid+test:",
          {f"m{k}": int((per_member[f"m{k}"] > 10).sum()) for k in range(len(members))}, flush=True)

    kept = [m for k, m in enumerate(members) if k not in EXCLUDED_MEMBERS]
    ensemble = Ensemble(kept).to(DEVICE)
    for role, name in (("tune", "tune_predictions.csv"), ("test", "test_predictions.csv")):
        idx = np.flatnonzero(df.role == role)
        raw = predict(ensemble, loader(idx, labels[idx], cache, False))
        pd.DataFrame({"id": df.id[idx], "source": df.source[idx], "label": labels[idx],
                      "raw": raw}).to_csv(f"{OUT}/{name}", index=False)
        print(f"wrote {name}: {len(idx)} images", flush=True)

    path = export_onnx(ensemble)
    tune_rows = np.flatnonzero(df.role == "tune")[:8]
    parity = check_onnx(path, ensemble, cache, tune_rows)
    print(f"onnx parity: {parity}")

    meta = {
        "model": f"{ARCH}-ordinal-ens{len(kept)}-hflip",
        "excluded_members": list(EXCLUDED_MEMBERS),
        "image_size": SIZE,
        "preprocessing": "PIL decode, ben-graham circle-crop + gaussian subtraction",
        "config": {"batch": BATCH, "epochs": EPOCHS, "warmup_epochs": WARMUP_EPOCHS,
                   "lr": LR, "weight_decay": WEIGHT_DECAY, "ema_decay": EMA_DECAY,
                   "folds": FOLDS, "seed": SEED, "loss": "smooth_l1"},
        "counts": df.groupby(["role", "source"]).size().rename("n").reset_index()
                    .to_dict(orient="records"),
        "excluded": "DDR grade 5 (poor quality); IDRiD and Messidor-2 entirely",
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "timm": timm.__version__, "cv2": cv2.__version__, "PIL": PIL.__version__},
        "timings": {**timings, "total_minutes": round((time.time() - run_started) / 60, 1)},
        "onnx_parity": parity,
    }
    with open(f"{OUT}/run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
