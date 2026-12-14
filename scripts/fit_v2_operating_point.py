"""Fit v2's operating point on a pooled, multi-source selection set.

The selection set is every image whose v2 score was made without training on
it, outside the three test sets:

- APTOS 2019 train and DDR train, scored out-of-fold (`oof_v2.csv`): each
  image by the one fold member that did not train on it, with mirror TTA.
- DDR official valid (`tune_predictions.csv`), scored by the shipped
  five-member ensemble, which never trained on it.

**This is revision 2, made after the first external look.** Revision 1 fitted
on DDR valid alone. On IDRiD and Messidor-2 its referral cut over-referred
(Messidor-2 specificity 40.2%), and the cause was found on the selection data,
not the test data: the sources disagree about where a 90%-sensitive cut sits
(APTOS alone allows 1.62, DDR valid alone 0.77), so one source's quirks set
the cut. Pooling the sources is the fix. Because it was chosen after the
external numbers were seen, those numbers are reported as post-hoc, and
revision 1's records are kept in experiments/validation/v2_first_fit/.

Fold 2's member is excluded from the shipped ensemble (it diverges on some
ordinary photos; see EXCLUDED_MEMBERS in train_v2.py), so its out-of-fold
rows are dropped: no shipped member scored those images out of fold, and its
runaway scores - one healthy photo at 2,159 - had flattened revision 2's
first Platt fit to a slope of 1.0.

Single members and the ensemble share a scale here: per-grade medians and
spreads of the out-of-fold DDR train scores match the ensemble's on DDR valid
to within the difference in the two splits' case mix, which is why pooling
them is sound. The check is printed on every run.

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

The test sets - DDR test, IDRiD, Messidor-2 - are not opened here. `evaluate_v2_ddr_test.py` reads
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
from validate_idrid import qwk, summarise  # noqa: E402

RUN = ROOT / "local-data" / "v2-run"
TUNE = RUN / "tune_predictions.csv"
OOF = RUN / "oof_v2.csv"
META = RUN / "run_meta.json"
CARD = ROOT / "experiments" / "classification_v2" / "model_card.json"

#: Screening misses cost more than false alarms. Same target as v1; the owner
#: weighed 95% and kept 90%, since a 95% pooled cut (0.54) refers more healthy
#: patients on every source.
TARGET_SENSITIVITY = 0.90
REVISION = 2
#: Slack around the observed score range, in grades, before an output counts
#: as a model failure (classifier.SCORE_RANGE).
RANGE_MARGIN = 1.0
#: Any selection score beyond this is a runaway output, not a severity; the
#: fit refuses to run on one rather than let it bend the calibration.
SANITY_LIMIT = 10.0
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
    t_raw, t_grades, _ = load(TUNE)
    meta = json.loads(META.read_text()) if META.exists() else {}
    excluded = set(meta.get("excluded_members", []))
    o_raw, o_grades, o_rows = load(OOF)
    keep = np.array([int(r["fold"]) not in excluded for r in o_rows])
    o_raw, o_grades = o_raw[keep], o_grades[keep]
    o_rows = [r for r, k in zip(o_rows, keep) if k]
    print(f"out-of-fold rows of excluded members {sorted(excluded)} dropped: {int((~keep).sum())}")
    o_src = np.array(["APTOS train (out-of-fold)" if r["source"] == "aptos"
                      else "DDR train (out-of-fold)" for r in o_rows])
    raw = np.concatenate([o_raw, t_raw])
    grades = np.concatenate([o_grades, t_grades])
    source = np.concatenate([o_src, np.full(len(t_raw), "DDR valid (ensemble)")])
    if np.abs(raw).max() > SANITY_LIMIT:
        sys.exit(f"selection scores reach {np.abs(raw).max():.1f}: a member is diverging; "
                 "find it before fitting anything")
    referable = (grades >= REFERABLE_FROM_GRADE).astype(float)
    print(f"selection set: {len(raw)} images, referable prevalence {referable.mean():.3f}")
    names = list(dict.fromkeys(source))
    for g in range(5):
        print(f"  grade {g} median score  " + "   ".join(
            f"{n.split(' (')[0]} {np.median(raw[(source == n) & (grades == g)]):+.2f}" for n in names))

    cuts = fit_cuts(raw, grades)
    pred = np.digitize(raw, cuts)

    a, b = fit_platt(raw, referable)
    p = 1.0 / (1.0 + np.exp(-(a * raw + b)))
    temperature = fit_temperature(grade_logits(raw, cuts), grades)

    # In-sample, per source: shows how far one cut can serve sources that
    # disagree, which a pooled figure would hide.
    by_source = {n: summarise(grades[source == n], pred[source == n], raw[source == n])
                 for n in names}
    for n in names:
        sel = source == n
        by_source[n]["n"] = int(sel.sum())
        by_source[n]["highest_cut_reaching_target"] = float(np.sort(
            raw[sel & (referable == 1)])[int(np.floor((1 - TARGET_SENSITIVITY)
                                                       * (sel & (referable == 1)).sum()))])

    card = {
        "model": meta.get("model", "efficientnet_b3-ordinal-ens5-hflip"),
        "onnx": f"dr_effnetb3_ordinal_ens{meta['model'].split('-ens')[1].split('-')[0]}.onnx",
        "excluded_members": sorted(excluded),
        "score_range": [round(float(raw.min()) - RANGE_MARGIN, 3), round(float(raw.max()) + RANGE_MARGIN, 3)],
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
            "split": "Pooled selection set: APTOS train + DDR train (out-of-fold) + DDR official valid (ensemble), grades 0-4",
            "n": int(len(raw)),
            "note": ("Cut points and calibration are fitted on these images, so the "
                     "metrics below are in-sample for the operating point. The "
                     "held-out figures are the DDR test, IDRiD and Messidor-2 records."),
            "metrics": summarise(grades, pred, raw),
            "by_source": by_source,
        },
        "target_sensitivity": TARGET_SENSITIVITY,
        "revision": {
            "number": REVISION,
            "post_hoc": True,
            "previous": "Revision 1 fitted on DDR official valid alone; its card and records are in experiments/validation/v2_first_fit/.",
            "reason": ("Revision 1 over-referred on IDRiD and Messidor-2. On the selection data, the "
                       "sources disagree about where a 90%-sensitive cut sits, so a single-source fit "
                       "carried that source's quirks. Chosen after the external results were seen, so "
                       "the external figures under this revision are post-hoc."),
        },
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
    for n, d in by_source.items():
        r = d["referable"]
        print(f"  {n:28} n={d['n']:5}  sens {r['sensitivity']:.3f}  spec {r['specificity']:.3f}"
              f"  AUC {r['roc_auc']:.3f}  (own 90% cut {d['highest_cut_reaching_target']:.3f})")
    print(f"wrote {CARD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
