"""Ablate the shipped grader (v2) one technique at a time.

The PS asks for evidence that the integrated pipeline beats any single
technique. This produces it for the model the app actually runs, and keeps
apart two kinds of row that would otherwise be read against each other.

**Decision-rule and ensemble ablations** change how scores become a grade, or
how many networks are averaged. They need no new inference: they re-decide
the scores Kaggle recorded on DDR's official test split, which was never used
to fit, select or tune anything (cut points come from the pooled selection
set). Every row in this section is on the same 3,759 images.

**Input ablations** change what the network sees, so they run the ONNX model
through the app's own code path. They use the two external sets, IDRiD and
Messidor-2, which no member trained on. Each set is reported on its own and
paired: the same images through both paths.

Not attempted, and declared on the record: an ordinal head against a 5-class
softmax head, and the mirror test-time augmentation (both need new networks
or per-member exports to run without it).

    python scripts/ablation.py
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.services import classifier, enhancement, quality  # noqa: E402
import validate_idrid  # noqa: E402
import validate_messidor2  # noqa: E402
from validate_idrid import summarise as _summarise  # noqa: E402

RUN = ROOT / "local-data" / "v2-run"
MEMBERS = RUN / "member_scores.csv"
TEST = RUN / "test_predictions.csv"
OUT_DIR = ROOT / "experiments" / "ablation"


def summarise(truth, pred, raw, removes):
    out = _summarise(np.asarray(truth), np.asarray(pred), np.asarray(raw))
    out["removes"] = removes
    return out


def decide(raw: np.ndarray, cuts: np.ndarray, rule: str) -> np.ndarray:
    """Turn severity scores into grades three different ways."""
    if rule == "tuned":
        return np.digitize(raw, cuts)
    if rule == "rounding":
        # Equally spaced boundaries at .5, 1.5, 2.5, 3.5 - what you get without
        # fitting the cut points to anything.
        return np.clip(np.rint(raw), 0, 4).astype(int)
    if rule == "nearest":
        edges = np.concatenate(([cuts[0] - 1.0], cuts, [cuts[-1] + 1.0]))
        centres = (edges[:-1] + edges[1:]) / 2
        return np.argmin(np.abs(raw[:, None] - centres[None, :]), axis=1)
    raise ValueError(rule)


def decision_section(card: dict, cuts: np.ndarray) -> dict:
    shipped = {r["id"]: (int(r["label"]), float(r["raw"])) for r in csv.DictReader(TEST.open())}
    members = [r for r in csv.DictReader(MEMBERS.open()) if r["role"] == "test"]
    if {r["id"] for r in members} != set(shipped):
        sys.exit("member scores and shipped test scores cover different images")
    ids = sorted(shipped)
    by_id = {r["id"]: r for r in members}
    truth = np.array([shipped[i][0] for i in ids])
    raw = np.array([shipped[i][1] for i in ids])

    excluded = card.get("excluded_members", [])
    cols = [c for c in members[0] if c.startswith("m")]
    kept = [c for c in cols if int(c[1:]) not in excluded]
    member = {c: np.array([float(by_id[i][c]) for i in ids]) for c in cols}

    # The shipped score must be the mean of the kept members, or the ensemble
    # rows below are not ablations of the system that ships.
    gap = np.abs(np.mean([member[c] for c in kept], axis=0) - raw).max()
    if gap > 1e-4:
        sys.exit(f"shipped scores are not the mean of members {kept} (max gap {gap})")

    variants = {
        "full": summarise(truth, decide(raw, cuts, "tuned"), raw, None),
        "naive_rounding": summarise(truth, decide(raw, cuts, "rounding"), raw,
                                    "the fitted cut points"),
        "nearest_centre_argmax": summarise(truth, decide(raw, cuts, "nearest"), raw,
                                           "the interval decision rule"),
    }
    for c in kept:
        variants[f"single_member_{c}"] = summarise(
            truth, decide(member[c], cuts, "tuned"), member[c],
            f"the ensemble: cross-validation model {c[1:]} alone")
    for c in cols:
        if int(c[1:]) in excluded:
            with_it = np.mean([member[k] for k in kept + [c]], axis=0)
            v = summarise(truth, decide(with_it, cuts, "tuned"), with_it,
                          f"the exclusion of member {c[1:]}, which produced runaway scores")
            v["max_score"] = round(float(with_it.max()), 3)
            variants[f"ensemble_with_{c}"] = v

    return {
        "footing": ("DDR official test split, locked - never used to fit, select or "
                    "tune anything. Scores recorded by the Kaggle run; re-decided here."),
        "n": int(len(ids)),
        "variants": variants,
    }


def input_section(name: str, rows: list[tuple[Path, int]], cuts: np.ndarray) -> dict:
    print(f"{name}: grading {len(rows)} images twice (original, CLAHE)", flush=True)
    truth = np.array([g for _, g in rows])
    original, enhanced = np.empty(len(rows)), np.empty(len(rows))
    refused = np.zeros(len(rows), dtype=bool)
    started = time.time()
    for i, (path, _) in enumerate(rows):
        img = Image.open(path).convert("RGB")
        refused[i] = quality.assess_quality(img).status.value == "ungradable"
        original[i] = classifier.predict_dr(img)["raw_logit"]
        enhanced[i] = classifier.predict_dr(enhancement.enhance(img))["raw_logit"]
        if (i + 1) % 200 == 0:
            rate = (time.time() - started) / (i + 1)
            print(f"  {i + 1}/{len(rows)}  eta {rate * (len(rows) - i - 1) / 60:.1f}m", flush=True)

    shipped = decide(original, cuts, "tuned")
    wrong = shipped != truth
    few = refused.sum() < 30
    return {
        "input": {
            "footing": (f"{name}: external, no member trained on it. Paired: the same "
                        "images, held out, through both paths."),
            "n": int(len(rows)),
            "variants": {
                "original": summarise(truth, shipped, original, None),
                "clahe_into_classifier": summarise(
                    truth, decide(enhanced, cuts, "tuned"), enhanced,
                    "the un-enhanced input the network was trained on"),
            },
        },
        "quality_gate": {
            "refused": int(refused.sum()),
            "retained": int((~refused).sum()),
            "error_rate_refused": float(wrong[refused].mean()) if refused.any() else None,
            "error_rate_retained": float(wrong[~refused].mean()),
            "note": ("Too few images refused to compare error rates; both are shown, "
                     "but no conclusion about the gate is drawn from them."
                     if few else
                     "Error rate of the shipped grade on refused versus retained images."),
        },
    }


def main() -> None:
    if not classifier.IS_V2:
        sys.exit("the v2 model is not active; this ablation is of the shipped v2 grader")
    card = json.loads(classifier.CARD_PATH.read_text())
    cuts = np.asarray(card["grade_thresholds"], dtype=np.float64)

    decision = decision_section(card, cuts)
    idrid = input_section(
        "IDRiD", validate_idrid.load_split("train") + validate_idrid.load_split("test"), cuts)
    messidor, _ = validate_messidor2.load()
    messidor2 = input_section("Messidor-2", messidor, cuts)

    record = {
        "model": card["model"],
        "claim": ("The integrated pipeline is compared against itself with one "
                  "technique removed at a time."),
        "decision_rule": decision,
        "input": {"idrid": idrid["input"], "messidor2": messidor2["input"]},
        "quality_gate": {"idrid": idrid["quality_gate"], "messidor2": messidor2["quality_gate"]},
        "not_attempted": {
            "five_class_softmax_head": (
                "Requires training a second network. The ordinal head is not compared "
                "against a 5-class softmax head anywhere in this record."),
            "mirror_test_time_augmentation": (
                "Every recorded score already averages each image with its mirror, and "
                "the shipped ONNX does the same internally, so no row here removes it."),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ablation.json").write_text(json.dumps(record, indent=2) + "\n")

    print(f"\n{'variant':<28} {'n':>5} {'QWK':>7} {'sens':>7} {'spec':>7}")
    sections = [("DDR test", decision)] + list(record["input"].items())
    for label, sec in sections:
        print(f"-- {label}")
        for name, v in sec["variants"].items():
            r = v["referable"]
            print(f"{name:<28} {v['n']:>5} {v['qwk']:>7.4f} "
                  f"{r['sensitivity']:>7.4f} {r['specificity']:>7.4f}")
    print(json.dumps(record["quality_gate"], indent=1))
    print(f"\nwrote {OUT_DIR / 'ablation.json'}")


if __name__ == "__main__":
    main()
