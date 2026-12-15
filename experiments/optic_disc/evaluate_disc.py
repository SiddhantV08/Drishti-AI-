"""Optic disc model - export, then score it once, through the app's own code.

  1. Export the selected checkpoint to ONNX and write `disc_card.json`.
  2. Check the app's ONNX path reproduces the PyTorch output.
  3. IDRiD's 27 official test images (never read during training or
     selection): Dice and IoU at full resolution, for this model and for the
     lesion network's disc channel it replaces, through the same app code.
     An image where nothing is drawn scores 0.
  4. Messidor-2 (another country and camera, no disc masks): how often a disc
     is drawn at all, on the same 120-photo sample as the earlier finding for
     both models, and on all 1,744 for this one. Drawing a disc is not proof
     it is in the right place; a contact sheet is written for checking by eye.

    python experiments/optic_disc/evaluate_disc.py
"""

import json
import random
import sys
from pathlib import Path

import torch  # first: on Windows, numpy before torch breaks c10.dll
import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "backend"), str(ROOT / "scripts")]
import train_disc as T  # noqa: E402
import app  # noqa: E402, F401  (loads the right onnxruntime first)
from app.services import anatomy  # noqa: E402
import validate_messidor2  # noqa: E402

ONNX = ROOT / "matlab" / "models" / "optic_disc_unet_b0.onnx"
CARD = HERE / "disc_card.json"
SHEET = ROOT / "local-data" / "disc-run" / "messidor2_sheet.png"


def export(model) -> None:
    model.eval().cpu()
    x = torch.zeros(1, 3, T.SIZE, T.SIZE)
    torch.onnx.export(model, x, str(ONNX), input_names=["fundus"], output_names=["logits"],
                      opset_version=17, dynamo=False)


def full_mask(found, shape) -> np.ndarray:
    """The drawn disc at the photograph's own resolution (zeros if none)."""
    out = np.zeros(shape, np.uint8)
    if found is None:
        return out
    mask, (top, bottom, left, right) = found
    out[top:bottom, left:right] = cv2.resize(mask.astype(np.uint8), (right - left, bottom - top),
                                             interpolation=cv2.INTER_NEAREST)
    return out


def score(pairs, use_new: bool) -> dict:
    saved = anatomy._load_disc
    if not use_new:
        anatomy._load_disc = lambda: (None, None)
    try:
        dices, ious, drawn = [], [], 0
        for img_path, mask_path in pairs:
            img = Image.open(img_path).convert("RGB")
            truth = T.load_mask(mask_path, (img.height, img.width)).astype(bool)
            found = anatomy.optic_disc_mask(img)
            drawn += found is not None
            pred = full_mask(found, truth.shape).astype(bool)
            inter, union = (pred & truth).sum(), (pred | truth).sum()
            dices.append(2 * inter / (pred.sum() + truth.sum()))
            ious.append(inter / union)
    finally:
        anatomy._load_disc = saved
    return {"n": len(pairs), "drawn": drawn, "dice_mean": round(float(np.mean(dices)), 4),
            "dice_min": round(float(np.min(dices)), 4), "iou_mean": round(float(np.mean(ious)), 4)}


def drawn_count(rows, use_new: bool) -> int:
    saved = anatomy._load_disc
    if not use_new:
        anatomy._load_disc = lambda: (None, None)
    try:
        return sum(anatomy.optic_disc_mask(Image.open(p).convert("RGB")) is not None for p, _ in rows)
    finally:
        anatomy._load_disc = saved


def contact_sheet(rows) -> None:
    tiles = []
    for p, _ in rows:
        img = Image.open(p).convert("RGB")
        m = full_mask(anatomy.optic_disc_mask(img), (img.height, img.width))
        small = cv2.resize(np.asarray(img), (240, 160))
        edge = cv2.resize(m, (240, 160), interpolation=cv2.INTER_NEAREST)
        cnt, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        small = small.copy()
        cv2.drawContours(small, cnt, -1, (255, 255, 0), 2)
        tiles.append(small)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
    Image.fromarray(sheet).save(SHEET)


def main() -> None:
    run = json.loads((T.OUT / "run_meta.json").read_text())
    model = T.build_model(pretrained=False)
    model.load_state_dict(torch.load(T.OUT / "disc_best.pt", map_location="cpu"))
    export(model)

    card = {
        "model": f"unet-{T.ENCODER}-optic-disc",
        "onnx": ONNX.name,
        "size": T.SIZE,
        "threshold": run["threshold"],
        "normalisation": {"mean": T.MEAN.tolist(), "std": T.STD.tolist()},
        "trained_on": f"IDRiD segmentation training set: {run['n_train']} images "
                      f"(+{len(run['selection_ids'])} for checkpoint selection)",
        "selection": {"ids": run["selection_ids"], "dice": round(run["best_selection_dice"], 4)},
    }
    CARD.write_text(json.dumps(card, indent=2) + "\n")
    anatomy._disc = None  # pick up the new card and model

    # The app's ONNX path against PyTorch, on a demo photograph. Compared on
    # the CPU: the GPU's reduced-precision convolutions alone move the output
    # by ~5e-3 (no mask pixel changes), which would hide a real export error.
    demo = Image.open(ROOT / "local-data" / "demo" / "838c87c63422.png").convert("RGB")
    prob, _ = anatomy.disc_probability(demo)
    x, _ = T.prepare(np.asarray(demo))
    with torch.no_grad():
        ref = torch.sigmoid(model.cpu().eval()(T.to_tensor(x)[None]))[0, 0].numpy()
    gap = float(np.abs(prob - ref).max())
    print(f"ONNX vs PyTorch, max |diff| {gap:.2e}")
    if gap > 1e-3:
        sys.exit("the exported model does not reproduce the trained one")
    card["reference"] = {"image": "838c87c63422.png", "mean_prob": round(float(prob.mean()), 6),
                         "above_threshold": int((prob >= card["threshold"]).sum())}

    test = T.records("test")
    new, old = score(test, True), score(test, False)
    print("IDRiD test, this model:      ", new)
    print("IDRiD test, lesion channel:  ", old)

    rows, _ = validate_messidor2.load()
    random.seed(0)
    sample = random.sample(rows, 120)  # the sample of the earlier finding
    m_new, m_old = drawn_count(sample, True), drawn_count(sample, False)
    m_all = drawn_count(rows, True)
    print(f"Messidor-2 sample of 120: disc drawn {m_new} (lesion channel: {m_old}); "
          f"all {len(rows)}: {m_all}")
    random.seed(1)
    contact_sheet(random.sample(rows, 60))

    card["test"] = {
        "idrid": {**new, "note": "IDRiD official test split, full resolution; none drawn scores 0."},
        "idrid_lesion_channel_baseline": old,
        "messidor2": {
            "sample_120_drawn": m_new, "sample_120_drawn_lesion_channel": m_old,
            "all_drawn": m_all, "all_n": len(rows),
            "note": "No disc masks exist for Messidor-2: this counts how often a disc is "
                    "drawn, not whether it is in the right place.",
        },
    }
    CARD.write_text(json.dumps(card, indent=2) + "\n")
    print(f"wrote {CARD}; contact sheet {SHEET}")


if __name__ == "__main__":
    main()
