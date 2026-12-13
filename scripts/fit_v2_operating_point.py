"""Fit v2's operating point on the ensemble's own scores for DDR valid.

The shipped v2 artifact is five networks averaged over each image and its
mirror. Its outputs are narrower than any single member's, so cut points or a
calibration fitted on single-model out-of-fold scores would sit in the wrong
place. DDR's official valid split was never trained on, and
`tune_predictions.csv` holds the exported ensemble's scores for it - so every
constant written here is fitted on the exact model that ships, on images it
never saw.

Fitted, in order:

1. **Cut points.** Four boundaries maximising quadratic weighted kappa, with the
   grade-2 boundary constrained to clear 90% referable sensitivity - that
   boundary *is* the referral decision (contract.REFERABLE_FROM_GRADE), so the
   grade and the referral flag can never disagree. Same objective as v1's
   `fit_thresholds`, solved by coordinate ascent over the observed scores
   rather than Nelder-Mead from three starts: QWK is piecewise constant in the
   cuts, and an exhaustive one-dimensional search cannot stall on a plateau.
2. **Platt scaling** of the score onto P(referable), with a cross-validated
   ECE - the figure to quote.
3. **A temperature** for the displayed grade distribution (see
   fit_calibration.py for why that is a display quantity, not a posterior).

The DDR *test* scores are not opened here. `evaluate_v2_ddr_test.py` reads
them only after this card exists, and records the card's hash.

    python scripts/fit_v2_operating_point.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]

from app.contract import REFERABLE_FROM_GRADE  # noqa: E402
from fit_calibration import (  # noqa: E402
    cross_validated_ece,
    ece,
    fit_platt,
    fit_temperature,
    grade_logits,
    reliability,
)
from validate_idrid import qwk, roc_auc, summarise  # noqa: E402

RUN = ROOT / "local-data" / "v2-run"
TUNE = RUN / "tune_predictions.csv"
OOF = RUN / "oof_v2.csv"
META = RUN / "run_meta.json"
CARD = ROOT / "experiments" / "classification_v2" / "model_card.json"

#: Screening misses cost more than false alarms. Same target as v1.
TARGET_SENSITIVITY = 0.90
#: Candidate cut positions: midpoints between adjacent distinct scores, thinned
#: to this many quantiles. Finer than any boundary QWK can resolve at n~2,500.
GRID = 600


def load(path: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    if not path.exists():
        sys.exit(f"missing {path} - download the Kaggle run's output into {RUN}")
    rows = list(csv.DictReader(path.open()))
    raw = np.array([float(r["raw"]) for r in rows])
    grades = np.array([int(r["label"]) for r in rows])
    if not np.isfinite(raw).all():
        sys.exit(f"{path.name} has non-finite scores")
    return raw, grades, rows


def sensitivity_at(raw: np.ndarray, grades: np.ndarray, cut: float) -> float:
    referable = grades >= REFERABLE_FROM_GRADE
    return float((raw[referable] >= cut).mean())


def fit_cuts(raw: np.ndarray, grades: np.ndarray) -> np.ndarray:
    """Coordinate ascent on QWK over a fixed candidate grid, constrained so
    cuts[1] keeps referable sensitivity at or above the target."""
    u = np.unique(raw)
    mids = (u[:-1] + u[1:]) / 2
    grid = np.unique(np.quantile(mids, np.linspace(0, 1, GRID)))

    # Sensitivity falls as the grade-2 cut rises, so the constraint is a
    # ceiling on cuts[1].
    feasible = grid[[sensitivity_at(raw, grades, c) >= TARGET_SENSITIVITY for c in grid]]
    if not len(feasible):
        sys.exit("no grade-2 cut reaches the sensitivity target")
    ceiling = feasible.max()

    # validate_idrid.qwk counts its confusion matrix in a Python loop, which is
    # fine once and twenty minutes across this search. Same formula, one
    # bincount; checked against it on the final cuts below.
    weights = np.array([[(i - j) ** 2 for j in range(5)] for i in range(5)]) / 16.0
    true_hist = np.bincount(grades, minlength=5)

    def score(cuts: np.ndarray) -> float:
        pred = np.digitize(raw, cuts)
        observed = np.bincount(grades * 5 + pred, minlength=25).reshape(5, 5)
        expected = np.outer(true_hist, np.bincount(pred, minlength=5)) / len(raw)
        return float(1.0 - (weights * observed).sum() / (weights * expected).sum())

    best_cuts, best = None, -np.inf
    starts = [np.quantile(raw, q) for q in ([0.45, 0.6, 0.85, 0.95], [0.5, 0.65, 0.9, 0.97],
                                            [0.4, 0.55, 0.8, 0.93])]
    for start in starts:
        cuts = np.sort(np.array(start))
        cuts[1] = min(cuts[1], ceiling)
        cuts = np.sort(cuts)
        current = score(cuts)
        for _ in range(50):
            improved = False
            for k in range(4):
                lo = cuts[k - 1] if k else -np.inf
                hi = cuts[k + 1] if k < 3 else np.inf
                if k == 1:
                    hi = min(hi, ceiling + 1e-12)
                for c in grid[(grid > lo) & (grid < hi)]:
                    trial = cuts.copy()
                    trial[k] = c
                    s = score(trial)
                    if s > current + 1e-12:
                        cuts, current, improved = trial, s, True
            if not improved:
                break
        if current > best:
            best_cuts, best = cuts, current

    assert sensitivity_at(raw, grades, best_cuts[1]) >= TARGET_SENSITIVITY
    assert abs(best - qwk(grades, np.digitize(raw, best_cuts))) < 1e-9
    return best_cuts


def main() -> None:
    raw, grades, _ = load(TUNE)
    meta = json.loads(META.read_text()) if META.exists() else {}
    referable = (grades >= REFERABLE_FROM_GRADE).astype(float)
    print(f"tune set: {len(raw)} DDR valid images, referable prevalence {referable.mean():.3f}")

    cuts = fit_cuts(raw, grades)
    pred = np.digitize(raw, cuts)

    a, b = fit_platt(raw, referable)
    p = 1.0 / (1.0 + np.exp(-(a * raw + b)))
    temperature = fit_temperature(grade_logits(raw, cuts), grades)

    # OOF scores come from single members, not the ensemble, so the fitted cuts
    # do not strictly apply to them. Only threshold-free numbers are reported.
    oof = {}
    if OOF.exists():
        o_raw, o_grades, o_rows = load(OOF)
        sources = np.array([r["source"] for r in o_rows])
        for s in sorted(set(sources)):
            sel = sources == s
            oof[s] = {"n": int(sel.sum()),
                      "referable_roc_auc": round(roc_auc(o_raw[sel], (o_grades[sel] >= 2).astype(int)), 6)}

    card = {
        "model": meta.get("model", "efficientnet_b3-ordinal-ens5-hflip"),
        "onnx": "dr_effnetb3_ordinal_ens5.onnx",
        "image_size": meta.get("image_size", 512),
        "preprocessing": meta.get("preprocessing", "PIL decode, ben-graham circle-crop + gaussian subtraction"),
        "trained_on": "APTOS 2019 train (3,662) + DDR train split (grades 0-4), 5-fold, EMA",
        "grade_thresholds": [float(c) for c in cuts],
        "calibration": {
            "platt_a": a,
            "platt_b": b,
            "temperature": temperature,
            "ece_cross_validated": round(cross_validated_ece(raw, referable), 6),
            "ece_in_sample": round(ece(p, referable), 6),
            "reliability": reliability(p, referable),
        },
        "fitted_on": {
            "split": "DDR official valid, grades 0-4",
            "n": int(len(raw)),
            "note": ("Cut points and calibration are fitted on these images, so the "
                     "metrics below are in-sample for the operating point. The "
                     "held-out figures are the DDR test, IDRiD and Messidor-2 records."),
            "metrics": summarise(grades, pred, raw),
        },
        "oof_diagnostics": oof,
        "target_sensitivity": TARGET_SENSITIVITY,
        "run": {k: meta[k] for k in ("config", "counts", "versions", "timings", "onnx_parity") if k in meta},
        "caveat": ("Benchmark performance on public datasets. Not clinical validation, "
                   "and not a claim of performance in deployment."),
    }
    CARD.write_text(json.dumps(card, indent=2) + "\n")

    m = card["fitted_on"]["metrics"]
    print(f"cuts        {np.round(cuts, 4).tolist()}")
    print(f"QWK         {m['qwk']:.4f}   (in-sample for the cuts)")
    print(f"sensitivity {m['referable']['sensitivity']:.4f}   specificity {m['referable']['specificity']:.4f}"
          f"   AUC {m['referable']['roc_auc']:.4f}")
    print(f"Platt a={a:.4f} b={b:.4f}   ECE cv {card['calibration']['ece_cross_validated']:.4f}"
          f"   temperature {temperature:.4f}")
    for s, d in oof.items():
        print(f"OOF {s:6} n={d['n']:5}  referable AUC {d['referable_roc_auc']:.4f}")
    print(f"wrote {CARD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
