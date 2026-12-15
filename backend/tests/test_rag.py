"""The clinical assistant quotes, cites, and refuses - it never composes.

These questions also fix MIN_SCORE: every in-scope question must find a
passage from the expected source, and every out-of-scope question none.
"""

import re

import pytest

from app.services import rag

needs_library = pytest.mark.skipif(
    not rag.library_available(),
    reason="guideline library not built (scripts/build_rag_library.py)",
)


@pytest.mark.parametrize("question", [
    "What is the capital of France?",
    "How do I bake bread?",
    "who won the cricket world cup",
])
def test_off_topic_questions_get_no_passage(question):
    answer = rag.ask(question)
    assert answer.citations == []
    assert "No passage in the guideline library answers this question" in answer.answer


@pytest.mark.parametrize("question, expected", [
    ("How accurate is this model?", "validation-"),
    ("Does the heatmap prove a lesion?", "limitations"),
    ("Is neovascularization detected?", "limitations"),
])
def test_model_questions_are_answered_from_project_records(question, expected):
    ids = [p["id"] for _, p in rag.retrieve(question)]
    assert any(i.startswith(expected) for i in ids)


@needs_library
@pytest.mark.parametrize("question, section", [
    ("How often should a person with diabetes be screened for DR?", "Screening Intervals"),
    ("What is the treatment for macular edema?", "Clinical Standards"),
    ("What is the prevalence of sight threatening diabetic retinopathy in India?", ""),
])
def test_guideline_questions_find_the_right_section(question, section):
    hits = rag.retrieve(question)
    assert hits
    assert any(section in p["section"] for _, p in hits)


@needs_library
def test_every_quote_is_verbatim_and_cited():
    answer = rag.ask("When should a patient be referred to an ophthalmologist?")
    quotes = re.findall(r"\[(\d)\] “(.+?)”", answer.answer, flags=re.S)
    assert quotes and len(quotes) == len(answer.citations)
    passages = {p["text"] for _, p in rag.retrieve(
        "When should a patient be referred to an ophthalmologist?")}
    for _, quote in quotes:
        for sentence in re.split(r"(?<=[.!?;])\s+(?=[A-Z(])", quote):
            assert any(sentence in text for text in passages), sentence
    for c in answer.citations:
        assert "CC BY-NC-SA 4.0" in c.source and "Indian J Ophthalmol" in c.source


def test_screening_result_is_restated_not_reinterpreted():
    out = {"grade": 3, "grade_label": "Severe NPDR", "referable": True,
           "referral_probability": 0.93}
    answer = rag.ask("Does the heatmap prove a lesion?", out)
    assert answer.answer.startswith("This screening's stored result: Severe NPDR (grade 3), "
                                    "referable, probability of referable DR 93%.")
    assert answer.grounded_in_model_output


def test_ungradable_screening_says_no_grade():
    answer = rag.ask("Is neovascularization detected?",
                     {"grade": None, "recapture_required": True})
    assert answer.answer.startswith("This screening has no grade")
