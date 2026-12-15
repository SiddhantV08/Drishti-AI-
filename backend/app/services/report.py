"""The printable screening report.

Built from the stored result, never by re-running the models: the PDF must say
exactly what the screen said when the health worker acted on it, even after a
model upgrade. Everything on the page is a field of the stored result or of the
clinician's review; nothing is computed here that the result does not contain.

The report carries the same guards as the UI, because a PDF travels further
than a screen and loses the context around it:
- an ungradable eye shows the recapture reason and no grade;
- lesion counts are labelled detector output;
- Grad-CAM is labelled as influence, not lesion evidence;
- neovascularization is stated as not assessed;
- the disclaimer and model versions are always printed.
"""

import io
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ..contract import GRADE_LABELS

LESION_NAMES = {
    "microaneurysm": "Microaneurysms",
    "hemorrhage": "Haemorrhages",
    "hard_exudate": "Hard exudates",
    "soft_exudate": "Soft exudates (cotton-wool spots)",
    "neovascularization": "Neovascularization",
}

SEX = {"M": "male", "F": "female", "O": "other"}

PRIORITY_COLOURS = {
    "urgent": colors.HexColor("#b42318"),
    "review": colors.HexColor("#b54708"),
    "low": colors.HexColor("#027a48"),
}

_styles = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=_styles["Heading1"], fontSize=16, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=_styles["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("body", parent=_styles["BodyText"], fontSize=9, leading=12)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=10,
                       textColor=colors.HexColor("#475467"))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=11)

GRID = TableStyle([
    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d5dd")),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f4f7")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
])


def _pct(p: float | None) -> str:
    # "0%" would read as certainty the calibration never claims.
    if p is None:
        return "-"
    if p < 0.01:
        return "below 1%"
    if p > 0.99:
        return "above 99%"
    return f"{p * 100:.0f}%"


def _asset(url: str | None, asset_dir: Path) -> Path | None:
    """Resolve an /assets/ URL to its file, refusing anything outside the
    asset folder - the URL comes from stored JSON."""
    if not url or not url.startswith("/assets/"):
        return None
    path = (asset_dir / url.removeprefix("/assets/")).resolve()
    if asset_dir.resolve() not in path.parents or not path.is_file():
        return None
    return path


def _picture(base: Path, layers: list[Path], width: float) -> RLImage:
    """The photograph with any transparent overlays composited on it, shrunk
    for print. Overlays are saved at the photograph's own size."""
    img = Image.open(base).convert("RGBA")
    for layer in layers:
        over = Image.open(layer).convert("RGBA")
        if over.size == img.size:
            img = Image.alpha_composite(img, over)
    img = img.convert("RGB")
    img.thumbnail((900, 900))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    return RLImage(buf, width=width, height=width * img.height / img.width)


def _eye_section(eye: dict, asset_dir: Path) -> list:
    side = eye["eye"].capitalize()
    q = eye["quality"]
    out: list = [Paragraph(f"{side} eye", H2)]

    quality_line = (
        f"Image quality: <b>{q['status']}</b> (score {q['score']:.2f}; focus "
        f"{q['focus']:.2f}, illumination {q['illumination']:.2f}, field of view "
        f"{q['field_of_view']:.2f})"
        + ("; enhancement applied for review" if q.get("enhancement_applied") else "")
    )
    out.append(Paragraph(quality_line, BODY))

    if eye.get("grade") is None:
        reason = eye.get("recapture_reason") or "The image could not be graded."
        out.append(Paragraph(
            f"<b>No grade reported.</b> {reason} Recapture this eye.", BODY))
        image = _asset(eye.get("image_url"), asset_dir)
        if image:
            out.append(Spacer(1, 3))
            out.append(_picture(image, [], 60 * mm))
        return out

    rows = [
        ["Grade", f"{eye['grade']} - {eye.get('grade_label') or GRADE_LABELS[eye['grade']]}"],
        ["Referable (grade 2 or above)", "Yes" if eye.get("referable") else "No"],
        ["Probability of referable DR", _pct(eye.get("referral_probability"))
         + ("" if eye.get("calibrated") else " (uncalibrated)")],
    ]
    t = Table(rows, colWidths=[55 * mm, 110 * mm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d5dd")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f4f7")),
    ]))
    out += [Spacer(1, 3), t]

    found = [les for les in eye.get("lesions", []) if les["count"] > 0]
    if not eye.get("lesions"):
        out.append(Spacer(1, 4))
        out.append(Paragraph("Lesion detection was not available for this screening.", BODY))
    else:
        out.append(Spacer(1, 4))
        out.append(Paragraph(
            "Lesion detector output (automated regions, not a clinical lesion count):",
            BODY))
        rows = [["Finding", "Regions", "Area (px)", "Mean detector probability"]]
        for les in eye["lesions"]:
            rows.append([LESION_NAMES.get(les["type"], les["type"]), str(les["count"]),
                         str(les["area_px"]),
                         f"{les['confidence']:.2f}" if les["count"] else "-"])
        rows.append([LESION_NAMES["neovascularization"], "not assessed", "-", "-"])
        t = Table(rows, colWidths=[60 * mm, 25 * mm, 30 * mm, 50 * mm])
        t.setStyle(GRID)
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8)]))
        out.append(t)

    photo = _asset(eye.get("image_url"), asset_dir)
    gradcam = _asset(eye.get("gradcam_url"), asset_dir)
    masks = [p for p in (_asset(les.get("mask_url"), asset_dir) for les in found) if p]
    if photo:
        width = 80 * mm
        pics = [_picture(photo, masks, width)]
        captions = [Paragraph(
            "Photograph" + (" with detected lesion regions" if masks else ""), SMALL)]
        if gradcam:
            pics.append(_picture(gradcam, [], width))
            captions.append(Paragraph(
                "Grad-CAM: regions that most influenced the grade. "
                "Influence, not proof that a lesion is present.", SMALL))
        grid = Table([pics, captions], colWidths=[width + 4 * mm] * len(pics))
        grid.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                  ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        out += [Spacer(1, 4), grid]
    return out


def build_pdf(result: dict, created_at: str | None, patient: dict | None,
              reviews: list[dict], asset_dir: Path) -> bytes:
    """Render one stored screening as a PDF and return its bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm,
                            title=f"DR screening report {result['screening_id']}")
    story: list = [Paragraph("Diabetic retinopathy screening report", H1)]

    meta = [
        f"Patient: <b>{result['patient_ref']}</b>",
        f"Screening: {result['screening_id']}",
        f"Date (UTC): {created_at or '-'}",
    ]
    if patient:
        details = [f"age {patient['age']}" if patient.get("age") is not None else None,
                   f"sex {SEX.get(patient['sex'], patient['sex'])}" if patient.get("sex") else None,
                   (f"diabetes for {patient['diabetes_duration_years']:g} years"
                    if patient.get("diabetes_duration_years") is not None else None)]
        details = [d for d in details if d]
        if details:
            meta.append(", ".join(details))
    story.append(Paragraph(" &nbsp;|&nbsp; ".join(meta), BODY))

    story.append(Paragraph("Outcome", H2))
    priority = result.get("priority")
    if result.get("grade") is None:
        verdict = "<b>No grade.</b> No eye could be graded from these photographs."
    else:
        verdict = (f"<b>{result['grade_label']} (grade {result['grade']})</b>, from the "
                   f"worse graded eye. {'Referable' if result.get('referable') else 'Not referable'}.")
    if priority:
        colour = PRIORITY_COLOURS.get(priority, colors.black).hexval()[2:]
        verdict += f" Priority: <font color='#{colour}'><b>{priority.upper()}</b></font>."
    if result.get("referral_probability") is not None:
        verdict += (f" Probability of referable DR: "
                    f"{_pct(result['referral_probability'])}.")
    story.append(Paragraph(verdict, BODY))
    if result.get("summary"):
        story.append(Paragraph(result["summary"], BODY))
    if result.get("recapture_required"):
        eyes = " and ".join(result.get("recapture_eyes", []))
        story.append(Paragraph(f"<b>Recapture required:</b> {eyes} eye.", BODY))

    for side in ("right", "left"):
        if result.get(side):
            story.append(KeepTogether(_eye_section(result[side], asset_dir)))

    story.append(Paragraph("Clinician review", H2))
    if reviews:
        rows = [["When (UTC)", "Reviewer", "Action", "Grade set", "Notes"]]
        for r in reviews:
            rows.append([r["created_at"], r["reviewer_ref"], r["action"],
                         "-" if r["override_grade"] is None else str(r["override_grade"]),
                         Paragraph(r["notes"] or "-", CELL)])
        t = Table(rows, colWidths=[32 * mm, 28 * mm, 28 * mm, 18 * mm, 68 * mm])
        t.setStyle(GRID)
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8)]))
        story.append(t)
    else:
        story.append(Paragraph("Not yet reviewed by an ophthalmologist.", BODY))

    eyes = [result[s] for s in ("right", "left") if result.get(s)]
    versions = sorted({f"{e['model_version']} / thresholds {e['threshold_version']}"
                       for e in eyes})
    story += [
        Spacer(1, 8),
        Paragraph(result["disclaimer"], BODY),
        Paragraph(
            "Benchmark and external-dataset performance only; not clinically "
            "validated. Neovascularization is not assessed by this system. "
            f"Model: {'; '.join(versions)}.", SMALL),
    ]
    doc.build(story)
    return buf.getvalue()
