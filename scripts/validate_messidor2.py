"""External validation against Messidor-2, graded by a retina specialist panel.

Messidor-2 (1,748 images, French screening centres) was never used to train,
tune or select either model. The reference grades are Google's adjudicated
ones: three retina specialists per image, disagreements resolved by
discussion - a stronger reference than the single-grader labels of most public
sets, and the one published Messidor-2 results are usually quoted against.

Four images the panel adjudicated as ungradable carry no grade and are
excluded; the count is recorded, not silently dropped.

Like validate_idrid.py, inference goes through `classifier.predict_dr`, the
path the product runs, so the figure describes the model that ships. Whichever
model is active (v1, or v2 when its weights and card are present) is what is
measured; the record names it.

    # images: ADCIS download, extracted so that local-data/messidor2/IMAGES/
    # holds the 1,748 files; grades: kaggle google-brain/messidor2-dr-grades
    python scripts/validate_messidor2.py
"""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]

from app.contract import GRADE_LABELS, REFERABLE_FROM_GRADE  # noqa: E402
from app.services import classifier, quality  # noqa: E402
from fit_calibration import ece  # noqa: E402
from validate_idrid import preprocess_signature, save_scores, summarise  # noqa: E402

IMAGES = ROOT / "local-data" / "messidor2" / "IMAGES"
GRADES = ROOT / "local-data" / "messidor2-grades" / "messidor_data.csv"
OUT_DIR = ROOT / "experiments" / "validation"


def load() -> tuple[list[tuple[Path, int]], int]:
    if not GRADES.exists():
        sys.exit(f"missing {GRADES} - kaggle datasets download google-brain/messidor2-dr-grades")
    if not IMAGES.is_dir():
        sys.exit(f"missing {IMAGES}")
    on_disk = {p.name.lower(): p for p in IMAGES.iterdir()}
    rows, ungradable, missing = [], 0, []
    for r in csv.DictReader(GRADES.open()):
        if r["adjudicated_gradable"] != "1":
            ungradable += 1
            continue
        path = on_disk.get(r["image_id"].lower())
        if path is None:
            missing.append(r["image_id"])
            continue
        rows.append((path, int(r["adjudicated_dr_grade"])))
    if missing:
        sys.exit(f"{len(missing)} graded images missing from {IMAGES}, e.g. {missing[:3]}")
    return rows, ungradable


def main() -> None:
    rows, ungradable = load()
    print(f"{len(rows)} graded images ({ungradable} adjudicated ungradable, excluded)")

    raw, truth, pred, gated, out_of_range, ids = [], [], [], 0, 0, []
    started = time.time()
    for i, (path, grade) in enumerate(rows, 1):
        img = Image.open(path).convert("RGB")
        # Observed, not applied: every image is graded, as in published results.
        if quality.assess_quality(img).status.value == "ungradable":
            gated += 1
        out = classifier.predict_dr(img)
        out_of_range += not out["in_range"]
        ids.append(Path(path).name)
        raw.append(out["raw_logit"])
        pred.append(out["grade"])
        truth.append(grade)
        if i % 100 == 0:
            rate = (time.time() - started) / i
            print(f"  {i}/{len(rows)}  {rate:.2f}s/image  eta {rate * (len(rows) - i) / 60:.1f}m")

    raw, truth, pred = np.array(raw), np.array(truth), np.array(pred)
    save_scores("messidor2_v2" if classifier.IS_V2 else "messidor2_v1", ids, truth, raw)
    if len(set(pred.tolist())) == 1:
        sys.exit("every image received the same grade - the network did not load")

    referable = (truth >= REFERABLE_FROM_GRADE).astype(float)
    p = np.array([classifier.referral_probability(r) for r in raw])
    by_grade = {str(g): {"label": GRADE_LABELS[g], "n": int((truth == g).sum()),
                         "missed": int(((truth == g) & (pred < REFERABLE_FROM_GRADE)).sum())}
                for g in range(REFERABLE_FROM_GRADE, 5)}

    record = {
        "dataset": "Messidor-2, Google adjudicated grades (3 retina specialists)",
        "role": "external - never used for training, tuning or selection",
        "source": {"images": "ADCIS (Messidor-2 download)",
                   "grades": "kaggle: google-brain/messidor2-dr-grades (CC0)"},
        "model_version": classifier.MODEL_VERSION,
        "threshold_version": classifier.THRESHOLD_VERSION,
        "card_sha256": hashlib.sha256(classifier.CARD_PATH.read_bytes()).hexdigest(),
        "preprocess_signature": preprocess_signature(),
        "inference": "classifier.predict_dr - the same path the product runs",
        "excluded_ungradable": ungradable,
        "metrics": summarise(truth, pred, raw),
        "missed_referable_by_grade": by_grade,
        "model_out_of_range": {"n": out_of_range, "of": len(rows),
                               "note": "Graded anyway here, as published results are; "
                                       "the product would withhold the grade."},
        "quality_gate": {"would_refuse": gated, "of": len(rows),
                         "note": "Observed, not applied, so the figures stay comparable."},
        "calibration_transfer": {"ece": round(ece(p, referable), 6),
                                 "mean_predicted": round(float(p.mean()), 6),
                                 "actual_prevalence": round(float(referable.mean()), 6)},
        "caveat": ("External validation on a public dataset. Not clinical validation, "
                   "and not a claim of performance in deployment."),
    }
    name = "messidor2_v2.json" if classifier.IS_V2 else "messidor2_v1.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(json.dumps(record, indent=2) + "\n")

    m = record["metrics"]
    print(f"\n--- Messidor-2, {m['n']} images, model {classifier.MODEL_VERSION} ---")
    print(f"QWK          {m['qwk']:.4f}")
    print(f"sensitivity  {m['referable']['sensitivity']:.4f}   specificity {m['referable']['specificity']:.4f}"
          f"   AUC {m['referable']['roc_auc']:.4f}")
    for g, d in by_grade.items():
        print(f"  grade {g} {d['label']:18} missed {d['missed']}/{d['n']}")
    print(f"ECE {record['calibration_transfer']['ece']:.4f}   gate would refuse {gated}/{len(rows)}")
    print(f"wrote {OUT_DIR / name}")


if __name__ == "__main__":
    main()
