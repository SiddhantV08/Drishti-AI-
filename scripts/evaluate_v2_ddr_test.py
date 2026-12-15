"""Score v2 on DDR's official test split - after the operating point is fixed.

DDR test (3,759 gradable images) was scored on Kaggle by the exported ensemble
but deliberately not opened while anything was being fitted. This script
applies the cut points and calibration already written to
`experiments/classification_v2/model_card.json` and changes nothing in it.

The record carries the SHA-256 of the card it was scored against.
`test_v2.py` checks that hash against the card on disk, so if the card is ever
refitted, this record goes stale loudly instead of quietly describing an
operating point that no longer ships.

DDR test shares hospitals and graders with DDR train, so it is a held-out test,
not an external one. IDRiD and Messidor-2 are the external figures.

    python scripts/fit_v2_operating_point.py   # first
    python scripts/evaluate_v2_ddr_test.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]

from app.contract import GRADE_LABELS, REFERABLE_FROM_GRADE  # noqa: E402
from fit_calibration import ece  # noqa: E402
from fit_v2_operating_point import CARD, RUN, load  # noqa: E402
from validate_idrid import summarise  # noqa: E402

TEST = RUN / "test_predictions.csv"
OUT = ROOT / "experiments" / "validation" / "ddr_test_v2.json"


def main() -> None:
    if not CARD.exists():
        sys.exit(f"missing {CARD} - run scripts/fit_v2_operating_point.py first")
    card_bytes = CARD.read_bytes()
    card = json.loads(card_bytes)
    cuts = np.array(card["grade_thresholds"])
    cal = card["calibration"]

    raw, grades, _ = load(TEST)
    pred = np.digitize(raw, cuts)
    referable = (grades >= REFERABLE_FROM_GRADE).astype(float)
    p = 1.0 / (1.0 + np.exp(-(cal["platt_a"] * raw + cal["platt_b"])))

    # One sensitivity figure hides which grades are missed; a missed grade 4
    # and a missed grade 2 are not the same failure.
    by_grade = {}
    for g in range(REFERABLE_FROM_GRADE, 5):
        sel = grades == g
        by_grade[str(g)] = {"label": GRADE_LABELS[g], "n": int(sel.sum()),
                            "missed": int((pred[sel] < REFERABLE_FROM_GRADE).sum())}

    record = {
        "dataset": "DDR official test split, grades 0-4",
        "role": "held-out test (same source as part of the training data; not external)",
        "model": card["model"],
        "card_sha256": hashlib.sha256(card_bytes).hexdigest(),
        "grade_thresholds": card["grade_thresholds"],
        "metrics": summarise(grades, pred, raw),
        "missed_referable_by_grade": by_grade,
        "calibration": {"ece": round(ece(p, referable), 6),
                        "mean_predicted": round(float(p.mean()), 6),
                        "actual_prevalence": round(float(referable.mean()), 6)},
        "inference": "Kaggle, PyTorch fp32, the exported ensemble's own forward pass",
        "caveat": card["caveat"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")

    m = record["metrics"]
    print(f"DDR test, n={m['n']}")
    print(f"QWK          {m['qwk']:.4f}")
    print(f"sensitivity  {m['referable']['sensitivity']:.4f}   specificity {m['referable']['specificity']:.4f}"
          f"   AUC {m['referable']['roc_auc']:.4f}")
    for g, d in by_grade.items():
        print(f"  grade {g} {d['label']:18} missed {d['missed']}/{d['n']}")
    print(f"ECE {record['calibration']['ece']:.4f}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
