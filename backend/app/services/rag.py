"""Clinical assistant: extractive retrieval over published guidelines.

Architectural rule, and the thing that must not be broken: the assistant
explains, it never diagnoses. The vision model is the sole source of truth for
the grade; when a screening is in scope its stored output is restated, not
interpreted.

No language model writes the answer. A question is matched (BM25) against
passages from open-access Indian guideline papers (built by
scripts/build_rag_library.py into local-data/rag/library.json) and against
model documentation generated from this project's own measured records. The
answer is made of sentences quoted verbatim from the best passages, each with
its citation. Nothing is paraphrased, so nothing can be invented, and a
question the library does not cover gets "no passage answers this" rather
than a plausible guess.
"""

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from ..contract import Citation, ClinicalAnswer
from . import classifier

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = ROOT / "local-data" / "rag" / "library.json"
VALIDATION = ROOT / "experiments" / "validation"

K1, B = 1.5, 0.75
TOP_PASSAGES = 3
SENTENCES_PER_PASSAGE = 2
#: Below this BM25 score a passage shares too little with the question to be
#: quoted as an answer to it. Set by reading results for a fixed set of
#: in-scope and out-of-scope questions (backend/tests/test_rag.py).
MIN_SCORE = 5.0

STOPWORDS = set("""a an and are as at be by can do does for from has have how i
if in into is it its me my of on or should so that the their them there these
this to was we what when where which who why will with would you your about
than then they not no yes any all also may per""".split())

#: Abbreviations a clinician types, spelled the way the papers write them.
#: Vocabulary, not clinical judgment.
EXPANSIONS = {
    "dr": "diabetic retinopathy",
    "npdr": "non proliferative diabetic retinopathy",
    "pdr": "proliferative diabetic retinopathy",
    "dme": "diabetic macular edema",
    "dmo": "diabetic macular oedema",
    "csme": "clinically significant macular edema",
    "stdr": "sight threatening diabetic retinopathy",
    "vtdr": "vision threatening diabetic retinopathy",
    "oct": "optical coherence tomography",
    "ai": "artificial intelligence",
    "gradcam": "grad cam",
    "accurate": "accuracy",
    "often": "often interval frequency",
    "frequently": "interval frequency",
}


def _stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("oedema", "edema"))
    out = []
    for w in words:
        out.extend(EXPANSIONS.get(w, w).split())
    return [_stem(w) for w in out if w not in STOPWORDS and len(w) > 1]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def model_documentation() -> list[dict]:
    """Passages about this model, generated from its card and validation
    records - every number is read from a file a script wrote."""
    version = classifier.MODEL_VERSION
    cite = {"title": "Drishti-AI model documentation", "licence": "project record",
            "url": None}
    docs = []
    card = json.loads(classifier.CARD_PATH.read_text()) if classifier.CARD_PATH.exists() else None
    if card:
        ref = card.get("referable", {})
        text = (f"Accuracy and performance of this AI grading model: the model in use is "
                f"{version}, trained on {card.get('trained_on')}. "
                f"It outputs one of five DR grades; grade 2 and above is referable. ")
        if ref.get("sensitivity") is not None:
            text += (f"On its own development data it detected referable DR with sensitivity "
                     f"{_pct(ref['sensitivity'])} and specificity {_pct(ref['specificity'])}. "
                     f"{card.get('caveat', '')}")
        docs.append({**cite, "id": "model-card", "section": "Model card",
                     "citation": f"{classifier.CARD_PATH.relative_to(ROOT).as_posix()}",
                     "text": text.strip()})
    for path in sorted(VALIDATION.glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("model_version") != version:
            continue
        m = rec.get("metrics") or rec.get("splits", {}).get("all")
        if not m or "referable" not in m:
            continue
        r = m["referable"]
        text = (f"Accuracy of this AI model on new data (external validation of {version} on "
                f"{rec['dataset']}): {m['n']} images, "
                f"referable DR sensitivity {_pct(r['sensitivity'])}, specificity "
                f"{_pct(r['specificity'])}, ROC AUC {r['roc_auc']:.3f}, quadratic weighted "
                f"kappa {m['qwk']:.3f}. {rec.get('caveat', '')}")
        docs.append({**cite, "id": f"validation-{path.stem}", "section": "External validation",
                     "citation": f"experiments/validation/{path.name}", "text": text.strip()})
    docs.append({**cite, "id": "limitations", "section": "Limitations",
                 "citation": "AGENTS.md (project rules)",
                 "text": (
                     "Limitations of this screening system: it has been evaluated on public "
                     "benchmark and external datasets only and has not undergone clinical "
                     "validation. Grad-CAM shows which image regions influenced the grade; it "
                     "does not prove a lesion is present. Lesion counts are detector output, "
                     "not clinically authoritative counts. Neovascularization is not detected or assessed, "
                     "because no public pixel-level neovascularization annotations exist. An "
                     "ungradable photograph is never given a grade; it must be recaptured.")})
    return docs


@lru_cache(maxsize=1)
def _index() -> tuple[list[dict], list[Counter], list[int], dict[str, float], float]:
    passages = model_documentation()
    if LIBRARY.exists():
        passages += json.loads(LIBRARY.read_text(encoding="utf-8"))
    tfs = [Counter(tokens(p["section"] + " " + p["text"])) for p in passages]
    lengths = [sum(tf.values()) for tf in tfs]
    df = Counter(t for tf in tfs for t in tf)
    n = len(passages)
    idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
    return passages, tfs, lengths, idf, sum(lengths) / max(n, 1)


def library_available() -> bool:
    return LIBRARY.exists()


def retrieve(question: str, k: int = TOP_PASSAGES) -> list[tuple[float, dict]]:
    """Passages ranked by BM25, best first, above MIN_SCORE."""
    passages, tfs, lengths, idf, avg = _index()
    q = set(tokens(question))
    scored = []
    for p, tf, length in zip(passages, tfs, lengths):
        s = sum(idf[t] * tf[t] * (K1 + 1) / (tf[t] + K1 * (1 - B + B * length / avg))
                for t in q if t in tf)
        # One shared word is coincidence ("capital" of France vs capital
        # costs); a passage must share two terms with any longer question.
        if s >= MIN_SCORE and len(q & tf.keys()) >= min(2, len(q)):
            scored.append((s, p))
    scored.sort(key=lambda x: -x[0])
    return scored[:k]


def _best_sentences(text: str, q: set[str], n: int) -> str:
    """The n sentences sharing most terms with the question, in their
    original order, quoted verbatim."""
    sentences = [s for s in re.split(r"(?<=[.!?;])\s+(?=[A-Z(])", text) if s.strip()]
    ranked = sorted(range(len(sentences)),
                    key=lambda i: -len(q & set(tokens(sentences[i]))))[:n]
    return " ".join(sentences[i] for i in sorted(ranked))


def _screening_line(model_output: dict) -> str | None:
    if model_output.get("grade") is None:
        if model_output.get("recapture_required"):
            return ("This screening has no grade: the photographs could not be graded and "
                    "must be recaptured.")
        return None
    line = (f"This screening's stored result: {model_output.get('grade_label')} "
            f"(grade {model_output['grade']}), "
            f"{'referable' if model_output.get('referable') else 'not referable'}")
    if model_output.get("referral_probability") is not None:
        line += f", probability of referable DR {model_output['referral_probability']:.0%}"
    return line + ". The assistant restates the model's result; it does not grade."


def ask(question: str, model_output: dict | None = None) -> ClinicalAnswer:
    """Answer with verbatim, cited passages - or say that none answers."""
    hits = retrieve(question)
    q = set(tokens(question))
    parts = []
    if model_output:
        line = _screening_line(model_output)
        if line:
            parts.append(line)

    if not hits:
        parts.append("No passage in the guideline library answers this question."
                     + ("" if library_available() else
                        " (The guideline library is not built on this machine: run "
                        "scripts/build_rag_library.py.)"))
    for i, (_, p) in enumerate(hits, 1):
        parts.append(f"[{i}] “{_best_sentences(p['text'], q, SENTENCES_PER_PASSAGE)}”")

    return ClinicalAnswer(
        answer="\n\n".join(parts),
        citations=[
            Citation(
                title=f"[{i}] {p['title']} - {p['section']}",
                source=p["citation"] + (f" {p['url']}" if p.get("url") else "")
                + (f" ({p['licence']})" if p.get("licence") else ""),
                snippet=p["text"][:400],
            )
            for i, (_, p) in enumerate(hits, 1)
        ],
        grounded_in_model_output=model_output is not None,
    )
