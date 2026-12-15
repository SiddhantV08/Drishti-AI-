"""The printable report must say what the screen said, including the guards.

The guard wording is checked on the flowables reportlab is handed, which is
exact and needs no PDF text extractor; the endpoint test checks that a real,
complete PDF comes back.
"""

from fastapi.testclient import TestClient

from app.contract import Eye
from app.services import fusion, pipeline, report
from tests.test_pipeline import synthetic_fundus


def _text(flowables) -> str:
    """Flatten the paragraphs and table cells reportlab would draw."""
    out = []
    for f in flowables:
        if hasattr(f, "text"):
            out.append(f.text)
        for attr in ("_cellvalues", "_content"):
            for item in getattr(f, attr, []) or []:
                row = item if isinstance(item, (list, tuple)) else [item]
                for cell in row:
                    out.append(cell.text if hasattr(cell, "text") else str(cell))
    return " ".join(out)


def _eye_dict(img, eye, sid):
    return pipeline.analyze_eye(img, eye, sid).model_dump(mode="json")


def test_ungradable_eye_prints_no_grade():
    eye = _eye_dict(synthetic_fundus(blur=12), Eye.LEFT, "rp1")
    assert eye["grade"] is None
    text = _text(report._eye_section(eye, pipeline.ASSET_DIR))
    assert "No grade reported" in text
    assert "Grade" not in text.replace("No grade reported", "")


def test_gradable_eye_prints_guards():
    eye = _eye_dict(synthetic_fundus(), Eye.RIGHT, "rp2")
    assert eye["grade"] is not None
    text = _text(report._eye_section(eye, pipeline.ASSET_DIR))
    assert f"{eye['grade']} - " in text
    if eye["lesions"]:
        assert "not a clinical lesion count" in text
        assert "not assessed" in text
    if eye["gradcam_url"]:
        assert "not proof that a lesion is present" in text


def test_asset_paths_cannot_escape(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    assert report._asset("/assets/a.png", tmp_path) == (tmp_path / "a.png").resolve()
    assert report._asset("/assets/../secret.png", tmp_path) is None
    assert report._asset("/elsewhere/a.png", tmp_path) is None


def test_report_endpoint_returns_a_pdf(tmp_path, monkeypatch):
    from app import db, main
    from app.contract import ReviewAction

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.sqlite")
    db.init()
    result = fusion.fuse(
        "rp3", "IND-9",
        pipeline.analyze_eye(synthetic_fundus(), Eye.LEFT, "rp3"),
        pipeline.analyze_eye(synthetic_fundus(blur=12), Eye.RIGHT, "rp3"),
    )
    with db.session() as conn:
        conn.execute("INSERT INTO patients (patient_ref, age) VALUES ('IND-9', 54)")
        db.save_screening(conn, result)
        db.save_review(conn, "rp3", ReviewAction(action="confirm", reviewer_ref="DR-1",
                                                 notes="Agree."))

    client = TestClient(main.app)
    res = client.get("/screening/rp3/report.pdf")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF") and len(res.content) > 5000
    assert client.get("/screening/nope/report.pdf").status_code == 404
