"""Build the clinical assistant's guideline library.

Downloads open-access guideline papers from Europe PMC as JATS XML, splits
them into passages that keep their section heading, and writes
local-data/rag/library.json. The papers are CC BY-NC-SA 4.0: they are fetched
like the datasets and never committed, so the share-alike terms are not pulled
into this repository. Every passage carries its full citation and licence so
the assistant can credit it wherever it is shown.

    .venv/Scripts/python.exe scripts/build_rag_library.py
"""

import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "local-data" / "rag"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/{}/fullTextXML"

SOURCES = [
    {
        "pmcid": "PMC7942107",
        "short": "AIOS/VRSI DR screening consensus (India, 2021)",
        "citation": "Raman R, Ramasamy K, Rajalakshmi R, Sivaprasad S, Natarajan S. "
                    "Diabetic retinopathy screening guidelines in India: All India "
                    "Ophthalmological Society diabetic retinopathy task force and "
                    "Vitreoretinal Society of India Consensus Statement. Indian J "
                    "Ophthalmol. 2021;69(3):678-688.",
    },
    {
        "pmcid": "PMC7001164",
        "short": "Operational guidelines for DR in India (2020)",
        "citation": "Operational guidelines for diabetic retinopathy in India: Summary. "
                    "Indian J Ophthalmol. 2020;68(Suppl 1).",
    },
    {
        "pmcid": "PMC8725073",
        "short": "National DR Survey of India 2015-19 (2021)",
        "citation": "Vashist P, Senjam SS, Gupta V, et al. Prevalence of diabetic "
                    "retinopathy in India: Results from the National Survey 2015-19. "
                    "Indian J Ophthalmol. 2021;69(11):3087-3094.",
    },
]

#: Passages are whole paragraphs; very short ones are joined to the next one
#: in the same section so a heading or one-line paragraph is never a passage
#: on its own, and long ones are split on sentence boundaries.
MIN_WORDS, MAX_WORDS = 40, 220


def text_of(el) -> str:
    """Visible text of an element, without citation markers like [12]."""
    parts = []
    for node in el.iter():
        if node.tag in ("xref",) and node.get("ref-type") == "bibr":
            if node.tail:
                parts.append(node.tail)
            continue
        if node.text:
            parts.append(node.text)
        if node.tail and node is not el:
            parts.append(node.tail)
    s = re.sub(r"\s+", " ", "".join(parts)).strip()
    s = re.sub(r"\s*\[\s*[\d,\s–-]*\]", "", s)
    return re.sub(r"\(\s*\)", "", s).strip()


def split_long(text: str) -> list[str]:
    words = text.split()
    if len(words) <= MAX_WORDS:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    out, cur = [], []
    for s in sentences:
        if cur and len(" ".join(cur + [s]).split()) > MAX_WORDS:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def table_text(tw) -> str:
    """A table as 'caption. header: cell; header: cell.' rows, so its content
    can be retrieved and quoted like prose."""
    caption = text_of(tw.find("caption")) if tw.find("caption") is not None else ""
    rows = [[text_of(c) for c in tr if c.tag in ("td", "th")] for tr in tw.iter("tr")]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    lines = []
    for r in body:
        cells = [f"{h}: {c}" if h else c for h, c in zip(header, r) if c]
        lines.append("; ".join(cells) + ".")
    return (caption + " " + " ".join(lines)).strip()


def passages(root) -> list[tuple[str, str]]:
    out = []

    def walk(sec, path):
        title = sec.findtext("title") or ""
        if title.lower() in ("references", "acknowledgements", "acknowledgments",
                             "financial support and sponsorship", "conflicts of interest"):
            return
        here = path + [title] if title else path
        pending = ""
        for child in sec:
            if child.tag == "p":
                t = text_of(child)
                pending = f"{pending} {t}".strip() if pending else t
                if len(pending.split()) >= MIN_WORDS:
                    out.extend((" > ".join(here), p) for p in split_long(pending))
                    pending = ""
            elif child.tag == "table-wrap":
                t = table_text(child)
                if t:
                    out.extend((" > ".join(here), p) for p in split_long(t))
            elif child.tag == "sec":
                walk(child, here)
        if pending:
            out.append((" > ".join(here), pending))

    abstract = root.find(".//front//abstract")
    if abstract is not None:
        # The abstract's own "Abstract" heading would run into its first word.
        text = " ".join(text_of(p) for p in abstract.iter("p"))
        out.extend(("Abstract", p) for p in split_long(text))
    for sec in root.findall("./body/sec"):
        walk(sec, [])
    # Tables placed outside sections (floats-group at the end).
    for tw in root.findall(".//floats-group/table-wrap"):
        t = table_text(tw)
        if t:
            out.extend(("Tables", p) for p in split_long(t))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    library = []
    for src in SOURCES:
        path = OUT / f"{src['pmcid']}.xml"
        if not path.exists():
            req = urllib.request.Request(EUROPE_PMC.format(src["pmcid"]),
                                         headers={"User-Agent": "drishti-ai-rag-builder"})
            path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        root = ET.parse(path).getroot()
        licence = text_of(root.find(".//license")) if root.find(".//license") is not None else ""
        if "NonCommercial-ShareAlike 4.0" not in licence.replace("Noncommercial-Share Alike",
                                                                  "NonCommercial-ShareAlike"):
            sys.exit(f"{src['pmcid']}: unexpected licence, refusing to ingest: {licence[:120]}")
        doi = root.findtext(".//article-id[@pub-id-type='doi']")
        found = passages(root)
        for i, (section, text) in enumerate(found):
            library.append({
                "id": f"{src['pmcid']}-{i:03d}",
                "title": src["short"],
                "citation": src["citation"] + (f" doi:{doi}" if doi else ""),
                "url": f"https://europepmc.org/article/PMC/{src['pmcid'][3:]}",
                "licence": "CC BY-NC-SA 4.0",
                "section": section,
                "text": text,
            })
        print(f"{src['pmcid']}: {len(found)} passages")
    (OUT / "library.json").write_text(json.dumps(library, indent=1), encoding="utf-8")
    print(f"{len(library)} passages -> {OUT / 'library.json'}")


if __name__ == "__main__":
    main()
