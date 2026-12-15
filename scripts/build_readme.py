"""Fill the README's result blocks from the measured records.

Every figure in README.md sits between `<!-- gen:NAME -->` and
`<!-- /gen:NAME -->` markers and is written here from a JSON file a
measurement script produced - never typed. A measurement that does not exist
yet prints as "not measured yet". The prose around the blocks carries no
numbers, so it cannot go stale.

    python scripts/build_readme.py           # rewrite the blocks
    python scripts/build_readme.py --check   # exit 1 if README is stale
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
EXP = ROOT / "experiments"
VAL = EXP / "validation"
PENDING = "not measured yet"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(x) -> str:
    return PENDING if x is None else f"{x * 100:.1f}%"


def num(x, places: int = 3) -> str:
    return PENDING if x is None else f"{x:.{places}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def grading() -> str:
    v1 = load(ROOT / "matlab" / "models" / "model_card.json") or {}
    v2_card = load(EXP / "classification_v2" / "model_card.json")
    ddr = load(VAL / "ddr_test_v2.json")
    r1 = v1.get("referable", {})
    m2 = (ddr or {}).get("metrics", {})
    r2 = m2.get("referable", {})
    rows = [
        ["Quadratic weighted kappa", num(v1.get("qwk")), num(m2.get("qwk"))],
        ["Referable sensitivity (grade 2+)", pct(r1.get("sensitivity")), pct(r2.get("sensitivity"))],
        ["Referable specificity", pct(r1.get("specificity")), pct(r2.get("specificity"))],
        ["Referable ROC-AUC", num(r1.get("roc_auc")), num(r2.get("roc_auc"))],
        ["Images", str(sum(map(sum, v1["confusion_matrix"]))) if v1.get("confusion_matrix") else PENDING,
         str(m2["n"]) if m2.get("n") else PENDING],
    ]
    rev = (v2_card or {}).get("revision", {})
    note = ("\n\nv2 is training; its column fills in when its locked DDR test has run."
            if not v2_card else
            f"\n\nv2 column: cut points revision {rev['number']}, fitted on a pooled selection "
            "set (APTOS and DDR train out-of-fold, DDR valid); the DDR test set was never "
            "used to choose anything." if rev else "")
    return table(["", "v1 - APTOS 5-fold CV", "v2 - DDR test (locked)"], rows) + note


EXTERNAL = [
    ("IDRiD (India), all 516", "idrid.json", "idrid_v2.json", ("splits", "all")),
    ("Messidor-2 (France), specialist-adjudicated", "messidor2_v1.json", "messidor2_v2.json",
     ("metrics",)),
]


def dig(d, path):
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def external() -> str:
    rows = []
    for label, v1_name, v2_name, path in EXTERNAL:
        # Revision 1 is the first look at each external set; revision 2's cut
        # points were refitted after it was seen, so both are shown and the
        # second is labelled post-hoc rather than replacing the first.
        for model, file in (("v1", VAL / v1_name),
                            ("v2 rev 1", VAL / "v2_first_fit" / v2_name),
                            ("v2 rev 2 (post-hoc cut)", VAL / v2_name)):
            m = dig(load(file), path) or {}
            r = m.get("referable", {})
            rows.append([label, model, str(m["n"]) if m.get("n") else PENDING, num(m.get("qwk")),
                         pct(r.get("sensitivity")), pct(r.get("specificity")),
                         num(r.get("roc_auc"))])
    return table(["Test set (never trained on)", "Model", "n", "QWK", "Referable sensitivity",
                  "Specificity", "ROC-AUC"], rows)


def misses() -> str:
    f = load(EXP / "failures" / "failures.json") or {}
    rows = [[f"{g['grade']} - {g['label']}", str(g["n"]), str(g["missed"]), pct(g["sensitivity"])]
            for g in f.get("by_severity", [])]
    st = f.get("sight_threatening", {})
    if st:
        rows.append(["Sight-threatening (3+)", str(st.get("n")), str(st.get("missed")),
                     pct(st.get("sensitivity"))])
    return table(["True grade (v1, APTOS CV)", "n", "Missed", "Referral sensitivity"], rows)


def calibration() -> str:
    c = load(EXP / "calibration" / "calibration.json") or {}
    idrid = dig(load(VAL / "idrid.json"), ("calibration_transfer", "ece_on_idrid"))
    messidor = dig(load(VAL / "messidor2_v1.json"), ("calibration_transfer", "ece"))
    rows = [["APTOS (fitted here, cross-validated)", num(c.get("ece_referral_cv")),
             num(c.get("brier_referral"))],
            ["IDRiD (transferred, not refitted)", num(idrid), "-"],
            ["Messidor-2 (transferred, not refitted)", num(messidor), "-"]]
    return table(["v1 referral probability", "ECE", "Brier"], rows)


def lesions() -> str:
    card = load(EXP / "lesions" / "lesion_card.json")
    if not card:
        return "Training is in progress; results fill in when the locked tests have run."
    names = {"microaneurysm": "Microaneurysms", "hemorrhage": "Haemorrhages",
             "hard_exudate": "Hard exudates", "soft_exudate": "Soft exudates",
             "optic_disc": "Optic disc"}
    rows = []
    for cls, label in names.items():
        row = [label]
        for test in ("idrid_test", "ddr_test"):
            r = card["test"].get(test, {}).get(cls)
            row += [num(r.get("aupr")), num(r.get("dice"))] if r else ["-", "-"]
        rows.append(row)
    n = {t: max(r["images"] for r in card["test"][t].values()) for t in ("idrid_test", "ddr_test")}
    return table(["Class", f"IDRiD test AUPR (n={n['idrid_test']})", "IDRiD Dice",
                  f"DDR test AUPR (n={n['ddr_test']})", "DDR Dice"], rows)


def disc() -> str:
    card = load(EXP / "optic_disc" / "disc_card.json")
    if not card or "test" not in card:
        return f"Optic disc model {PENDING}."
    new, old, m = (card["test"]["idrid"], card["test"]["idrid_lesion_channel_baseline"],
                   card["test"]["messidor2"])
    rows = [
        ["Dedicated whole-retina model (shipped)", num(new["dice_mean"]), num(new["iou_mean"]),
         f"{new['drawn']}/{new['n']}", f"{m['sample_120_drawn']}/120"],
        ["Lesion network's disc channel (before)", num(old["dice_mean"]), num(old["iou_mean"]),
         f"{old['drawn']}/{old['n']}", f"{m['sample_120_drawn_lesion_channel']}/120"],
    ]
    return (table(["Optic disc", "IDRiD test Dice", "IDRiD test IoU", "IDRiD disc drawn",
                   "Messidor-2 disc drawn (sample)"], rows)
            + f"\n\nOn all {m['all_n']} Messidor-2 photographs a disc is drawn on "
            f"{m['all_drawn']}. Messidor-2 has no disc masks, so these counts show how often "
            "a disc is drawn, not whether it is in the right place.")


def vessels() -> str:
    card = load(EXP / "vessels" / "vessel_card.json")
    if not card:
        return PENDING
    t = card["test"]
    rows = [["All", str(t["n"])] + [num(t["overall"][k]) for k in
                                     ("dice", "sensitivity", "specificity", "roc_auc")]]
    for g, s in t["by_group"].items():
        rows.append([t["group_names"][g].capitalize(), ""] + [num(s[k]) for k in
                                                ("dice", "sensitivity", "specificity", "roc_auc")])
    return table(["FIVES test", "n", "Dice", "Sensitivity", "Specificity", "ROC-AUC"], rows)


def simulation() -> str:
    sys.path.insert(0, str(ROOT / "backend"))
    from app.services import simulation as sim
    runs = [sim.run(s) for s in sim.DEFAULT_SCENARIOS]
    op = runs[0]["operating_point"]
    rows = [[r["scenario"], r["bottleneck"], pct(r["utilization"]["doctor"]),
             f"{r['specialist_wait_days']['p90']['mean']:.0f} d",
             f"{r['per_year']['referred']['mean']:,.0f}",
             f"{r['per_year']['missed_referable']['mean']:,.0f}",
             "yes" if r["meets_demand"] else "no"] for r in runs]
    return (table(["Scenario", "Bottleneck", "Specialist load", "Wait, 90th pct",
                   "Referred / yr", "Missed referable / yr", "Meets demand"], rows)
            + f"\n\n{runs[0]['source']}. Operating point measured: sensitivity "
            f"{pct(op['sensitivity'])}, specificity {pct(op['specificity'])} "
            f"({op['source']}). Prevalence {pct(runs[0]['config']['referable_prevalence'])} "
            "from India's National DR Survey 2015-19; staffing and timing are assumed.")


ABLATION_LABELS = {
    "full": "Shipped pipeline",
    "naive_rounding": "Rounded scores instead of fitted cut points",
    "nearest_centre_argmax": "Nearest grade centre instead of interval rule",
    "clahe_into_classifier": "CLAHE-enhanced image into the classifier",
    "original": "Shipped pipeline (photo as captured)",
}

NOT_MEASURED = {
    "five_class_softmax_head": "ordinal head against a 5-class softmax head (needs a second network)",
    "mirror_test_time_augmentation": "removing the mirror averaging (it is inside every recorded score)",
}


def ablation() -> str:
    rec = load(EXP / "ablation" / "ablation.json")
    if not rec:
        return f"Ablation {PENDING}."
    sets = [("DDR test (locked)", rec["decision_rule"])] + [
        ({"idrid": "IDRiD", "messidor2": "Messidor-2"}.get(k, k), v)
        for k, v in rec["input"].items()]
    rows = []
    for label, sec in sets:
        for name, v in sec["variants"].items():
            r = v["referable"]
            what = ABLATION_LABELS.get(name) or (
                f"One model alone (member {name[-1]})" if name.startswith("single_member_")
                else f"Five models, member {name[-1]} added back" if name.startswith("ensemble_with_")
                else name)
            rows.append([label, what, str(v["n"]), num(v["qwk"]), pct(r["sensitivity"]),
                         pct(r["specificity"]), num(r["roc_auc"])])
    return (table(["Images", "Variant", "n", "QWK", "Referable sensitivity", "Specificity",
                   "ROC-AUC"], rows)
            + "\n\nRows are compared only within the same image set. Not measured: "
            + "; ".join(NOT_MEASURED.get(k, k) for k in rec["not_attempted"]) + ".")


BLOCKS = {"grading": grading, "external": external, "misses": misses,
          "calibration": calibration, "lesions": lesions, "vessels": vessels,
          "simulation": simulation, "ablation": ablation, "disc": disc}


def render(text: str) -> str:
    for name, fn in BLOCKS.items():
        pattern = re.compile(rf"(<!-- gen:{name} -->\n).*?(<!-- /gen:{name} -->)", re.S)
        if not pattern.search(text):
            sys.exit(f"README has no gen:{name} block")
        body = fn()
        text = pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    return text


def main() -> None:
    import build_readme_art  # the results strip reads the same records

    current = README.read_text(encoding="utf-8")
    new = render(current)
    art = build_readme_art.render_all()
    if "--check" in sys.argv:
        if new != current:
            sys.exit("README.md is stale: run python scripts/build_readme.py")
        stale = [p.name for p, svg in art.items()
                 if not p.exists() or p.read_text(encoding="utf-8") != svg]
        if stale:
            sys.exit(f"README images are stale ({', '.join(stale)}): run python scripts/build_readme.py")
        print("README.md and its images are up to date")
        return
    README.write_text(new, encoding="utf-8")
    for path, svg in art.items():
        path.write_text(svg, encoding="utf-8", newline="\n")
    print("README.md blocks and images rewritten")


if __name__ == "__main__":
    main()
