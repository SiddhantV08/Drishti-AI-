"""Draw the README's banner, results strip and pipeline diagram as SVGs.

GitHub strips CSS and fonts from a README, so everything visual lives in images.
An SVG shown through <img> keeps its own colours, type and CSS animation. Each
image comes in a light and a dark variant (the README picks one with <picture>
and prefers-color-scheme), uses the app's own palette, and turns its animation
off under prefers-reduced-motion: every element's resting state is its final
state, so with motion off nothing is left hidden.

The results strip reads its figures from the same records as the README tables
(via build_readme), so no number here is typed by hand either.

    python scripts/build_readme_art.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
sys.path.insert(0, str(ROOT / "scripts"))

THEMES = {
    "light": {"bg": "#f4efe6", "ink": "#25201b", "muted": "#6f665c", "rule": "#d9cfc0",
              "card": "#fbf8f2", "grain": 0.05},
    "dark": {"bg": "#0d1117", "ink": "#f2efe9", "muted": "#9aa3ae", "rule": "#2a313b",
             "card": "#141a23", "grain": 0.035},
}
RETINA, DISC, CLEAR, VEIN, ARTERY = "#c9552e", "#e8c77a", "#4fa88b", "#6b1d10", "#a3341b"
SERIF = "Georgia, 'Iowan Old Style', 'Palatino Linotype', 'Times New Roman', serif"
SANS = "-apple-system, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
DEVANAGARI = ("'Nirmala UI', 'Kohinoor Devanagari', 'Devanagari Sangam MN', "
              "'Noto Serif Devanagari', 'Noto Sans Devanagari', 'Mangal', sans-serif")
MONO = "ui-monospace, 'SF Mono', 'Cascadia Mono', Consolas, monospace"

REDUCED = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }"


def grain(t: dict) -> str:
    """A faint paper texture, so the page reads as printed rather than flat."""
    return f"""
  <filter id="grain" x="0" y="0" width="100%" height="100%">
    <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="7"/>
    <feColorMatrix values="0 0 0 0 0.5  0 0 0 0 0.45  0 0 0 0 0.4  0 0 0 {t['grain']} 0"/>
  </filter>"""


# Vessels leave the disc and arc around the macula, as on a real left fundus.
VEINS = [
    "M300,158 C270,120 210,98 150,110 C120,116 104,128 96,140",
    "M300,174 C270,216 214,246 154,238 C124,234 106,222 97,210",
    "M212,103 C200,84 186,70 164,58",
    "M214,244 C204,264 190,277 168,290",
    "M306,152 C320,124 334,100 346,84",
    "M306,182 C322,210 336,236 344,256",
]
ARTERIES = [
    "M296,162 C262,132 214,116 160,124 C134,128 118,136 108,146",
    "M296,170 C264,204 218,228 166,226 C138,224 120,216 110,206",
    "M240,120 C228,140 222,158 219,172",
    "M240,224 C230,212 223,203 219,196",
    "M309,160 C328,140 346,128 364,122",
    "M309,176 C328,192 346,204 364,210",
]


def banner(name: str, t: dict) -> str:
    def vessels(paths, colour, width, start):
        return "\n".join(
            f'    <path d="{d}" pathLength="1" stroke="{colour}" stroke-width="{width}" '
            f'class="v" style="animation-delay:{start + i * 0.18:.2f}s"/>'
            for i, d in enumerate(paths))

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 360" width="1280" height="360"
     role="img" aria-label="Drishti-AI: diabetic retinopathy screening and referral">
  <style>
    .v {{ fill: none; stroke-linecap: round; stroke-dasharray: 1; stroke-dashoffset: 0;
          animation: draw 1.6s cubic-bezier(.4,0,.2,1) backwards; }}
    @keyframes draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
    .glow {{ animation: breathe 5s ease-in-out 2.6s infinite; transform-origin: 300px 166px; }}
    @keyframes breathe {{ 0%, 100% {{ opacity: .55; transform: scale(1); }}
                          50% {{ opacity: .9; transform: scale(1.12); }} }}
    .eye {{ animation: open 1.2s ease-out backwards; transform-origin: 230px 180px; }}
    @keyframes open {{ from {{ opacity: 0; transform: scale(.96); }} }}
    .rise {{ animation: rise .9s ease-out backwards; }}
    @keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} }}
    .line {{ animation: draw 1.4s ease-out 1.2s backwards; }}
    {REDUCED}
  </style>
  <defs>{grain(t)}
    <radialGradient id="fundus" cx="62%" cy="44%" r="68%">
      <stop offset="0" stop-color="#e2793f"/>
      <stop offset=".55" stop-color="{RETINA}"/>
      <stop offset="1" stop-color="#5c1d0d"/>
    </radialGradient>
    <radialGradient id="disc" cx="50%" cy="50%" r="50%">
      <stop offset="0" stop-color="#fff4d6"/>
      <stop offset=".6" stop-color="{DISC}"/>
      <stop offset="1" stop-color="{DISC}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="macula" cx="50%" cy="50%" r="50%">
      <stop offset="0" stop-color="#5a1a0b" stop-opacity=".75"/>
      <stop offset="1" stop-color="#5a1a0b" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="round"><circle cx="230" cy="180" r="134"/></clipPath>
  </defs>

  <rect width="1280" height="360" fill="{t['bg']}"/>
  <rect width="1280" height="360" filter="url(#grain)"/>

  <g class="eye">
    <circle cx="230" cy="180" r="141" fill="none" stroke="{t['rule']}" stroke-width="1.5"/>
    <circle cx="230" cy="180" r="134" fill="url(#fundus)"/>
    <g clip-path="url(#round)">
      <circle cx="196" cy="188" r="30" fill="url(#macula)"/>
{vessels(VEINS, VEIN, 4.2, 0.5)}
{vessels(ARTERIES, ARTERY, 2.6, 0.7)}
      <circle class="glow" cx="300" cy="166" r="30" fill="url(#disc)"/>
      <circle cx="300" cy="166" r="17" fill="{DISC}" opacity=".95"/>
      <circle cx="303" cy="164" r="7" fill="#fff4d6" opacity=".9"/>
    </g>
  </g>

  <g font-family="{SERIF}" fill="{t['ink']}">
    <text class="rise" style="animation-delay:.9s" x="440" y="150" font-size="96"
          letter-spacing="-1">Drishti</text>
    <text class="rise" style="animation-delay:1.05s" x="752" y="150" font-size="34"
          font-family="{SANS}" letter-spacing="6" fill="{RETINA}">AI</text>
  </g>
  <path class="line" pathLength="1" stroke-dasharray="1" d="M443,170 C560,165 680,172 806,166"
        stroke="{RETINA}" stroke-width="2.2" fill="none" stroke-linecap="round"/>
  <text class="rise" style="animation-delay:1.3s" x="442" y="208" font-size="21" fill="{t['muted']}">
    <tspan font-family="{DEVANAGARI}" font-size="23">दृष्टि</tspan><tspan
      font-family="{SERIF}" font-style="italic" dx="10">·  sight, in Sanskrit and Hindi</tspan></text>
  <g class="rise" style="animation-delay:1.55s" font-family="{SANS}" font-size="23" fill="{t['ink']}">
    <text x="442" y="256">Checks a retinal photograph, grades diabetic retinopathy,</text>
    <text x="442" y="288">shows its evidence, and puts the urgent patients first.</text>
  </g>
</svg>
"""


def headline() -> list[dict]:
    """Four figures, each read from the record that measured it."""
    import json

    def rec(*parts):
        return json.loads(ROOT.joinpath("experiments", *parts).read_text())

    idrid = rec("validation", "idrid_v2.json")["splits"]["all"]["referable"]
    mess = rec("validation", "messidor2_v2.json")
    missed = mess["missed_referable_by_grade"]
    severe_n = sum(missed[g]["n"] for g in ("3", "4"))
    severe_missed = sum(missed[g]["missed"] for g in ("3", "4"))
    vessels = rec("vessels", "vessel_card.json")["test"]
    return [
        {"value": f"{idrid['roc_auc']:.3f}", "fill": idrid["roc_auc"],
         "label": "ROC-AUC, IDRiD", "sub": "India, 516 photos never trained on"},
        {"value": f"{mess['metrics']['referable']['roc_auc']:.3f}",
         "fill": mess["metrics"]["referable"]["roc_auc"],
         "label": "ROC-AUC, Messidor-2", "sub": "France, specialist-adjudicated"},
        {"value": f"{severe_missed} of {severe_n}", "fill": 1 - severe_missed / severe_n,
         "label": "severe eyes missed", "sub": "grade 3-4 on Messidor-2", "good": True},
        {"value": f"{vessels['overall']['dice']:.3f}", "fill": vessels["overall"]["dice"],
         "label": "vessel Dice, FIVES", "sub": f"{vessels['n']} held-out test photos"},
    ]


def stats(name: str, t: dict) -> str:
    cards = []
    for i, h in enumerate(headline()):
        x, delay = 8 + i * 318, 0.15 + i * 0.15
        bar = CLEAR if h.get("good") else RETINA
        cards.append(f"""
  <g class="rise" style="animation-delay:{delay:.2f}s">
    <rect x="{x}" y="8" width="302" height="156" rx="14" fill="{t['card']}" stroke="{t['rule']}"/>
    <text x="{x + 24}" y="70" font-family="{SERIF}" font-size="50" fill="{t['ink']}">{h['value']}</text>
    <text x="{x + 24}" y="104" font-family="{SANS}" font-size="20" fill="{t['ink']}">{h['label']}</text>
    <text x="{x + 24}" y="128" font-family="{SANS}" font-size="16" fill="{t['muted']}">{h['sub']}</text>
    <rect x="{x + 24}" y="144" width="254" height="4" rx="2" fill="{t['rule']}"/>
    <rect class="fill" style="animation-delay:{delay + .4:.2f}s" x="{x + 24}" y="144"
          width="{254 * h['fill']:.1f}" height="4" rx="2" fill="{bar}"/>
  </g>""")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 172" width="1280" height="172"
     role="img" aria-label="Headline results on external test sets">
  <style>
    .rise {{ animation: rise .8s ease-out backwards; }}
    @keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} }}
    .fill {{ animation: grow 1.4s cubic-bezier(.2,.7,.2,1) backwards; transform-box: fill-box; }}
    @keyframes grow {{ from {{ transform: scaleX(0); }} }}
    {REDUCED}
  </style>{''.join(cards)}
</svg>
"""


STEPS = [
    ("Capture", "a health worker photographs", "each eye at the clinic"),
    ("Check", "blurred or dark photos are", "refused, never graded"),
    ("Grade", "four networks agree on", "a severity from 0 to 4"),
    ("Explain", "lesions, vessels and disc", "are mapped on the photo"),
    ("Refer", "urgent patients reach", "the specialist first"),
]


def pipeline(name: str, t: dict) -> str:
    xs = [128 + i * 256 for i in range(len(STEPS))]
    stations = []
    for i, ((title, a, b), x) in enumerate(zip(STEPS, xs)):
        colour = RETINA if title in ("Grade", "Refer") else t["ink"]
        stations.append(f"""
  <g class="rise" style="animation-delay:{0.2 + i * 0.18:.2f}s">
    <circle cx="{x}" cy="56" r="17" fill="none" stroke="{colour}" stroke-width="2"/>
    <text x="{x}" y="62" text-anchor="middle" font-family="{SERIF}" font-size="17" fill="{colour}">{i + 1}</text>
    <text x="{x}" y="112" text-anchor="middle" font-family="{SERIF}" font-size="30" fill="{t['ink']}">{title}</text>
    <text x="{x}" y="146" text-anchor="middle" font-family="{SANS}" font-size="18" fill="{t['muted']}">{a}</text>
    <text x="{x}" y="170" text-anchor="middle" font-family="{SANS}" font-size="18" fill="{t['muted']}">{b}</text>
  </g>""")
    path = f"M{xs[0] + 20},56 L{xs[-1] - 20},56"
    gaps = "".join(
        f'<path d="M{a + 26},56 L{b - 26},56" stroke="{t["rule"]}" stroke-width="2" '
        f'stroke-dasharray="2 7" stroke-linecap="round"/>' for a, b in zip(xs, xs[1:]))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 190" width="1280" height="190"
     role="img" aria-label="Capture, check, grade, explain, refer">
  <style>
    .rise {{ animation: rise .8s ease-out backwards; }}
    @keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} }}
    .travel {{ offset-path: path('{path}'); animation: travel 7s ease-in-out 1.4s infinite; opacity: 0; }}
    @keyframes travel {{ 0% {{ offset-distance: 0%; opacity: 0; }} 8% {{ opacity: 1; }}
                         92% {{ opacity: 1; }} 100% {{ offset-distance: 100%; opacity: 0; }} }}
    {REDUCED}
  </style>
  {gaps}{''.join(stations)}
  <circle class="travel" r="5" fill="{RETINA}"/>
</svg>
"""


def render_all() -> dict[Path, str]:
    """Every art file and its content, keyed by path."""
    return {OUT / f"{kind}-{name}.svg": draw(name, t)
            for name, t in THEMES.items()
            for kind, draw in (("banner", banner), ("stats", stats), ("pipeline", pipeline))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path, svg in render_all().items():
        path.write_text(svg, encoding="utf-8", newline="\n")
    print(f"wrote banner, stats and pipeline SVGs to {OUT}")


if __name__ == "__main__":
    main()
