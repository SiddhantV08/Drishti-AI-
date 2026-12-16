import type { PatientResult } from "../api";
import { colourFor, pct } from "../lib/grade";
import { RecaptureNotice } from "./RecaptureNotice";
import { SeverityLadder } from "./SeverityLadder";
import "./VerdictPanel.css";

/**
 * The referral decision, and the page's centre of gravity.
 *
 * Two outcomes occupy the same position at the same size: a grade, or a
 * refusal to grade. Rendering the refusal smaller, or lower, or as an error
 * would misrepresent what the system did - it did not fail, it declined, and
 * declining is a result.
 */
export function VerdictPanel({ result }: { result: PatientResult }) {
  const ungradable = [result.left, result.right].filter(
    (e) => e && e.recapture_required,
  );

  if (result.grade === null && result.manual_review_required) {
    // The photograph was fine but the model's output was not one it produces
    // on real photographs. Not a recapture: a specialist grades the image.
    return (
      <section className="verdict">
        <h2 className="verdict-grade">Needs ophthalmologist grading</h2>
        <p className="verdict-summary">{result.summary}</p>
        {ungradable[0] && <RecaptureNotice eye={ungradable[0]} />}
      </section>
    );
  }

  if (result.grade === null) {
    // No eye survived the gate, so there is no grade to show. The refusal is
    // the verdict.
    const eye = ungradable[0];
    return (
      <section className="verdict">
        {eye ? (
          // RecaptureNotice already states that no grade is reported, so the
          // backend summary would say the same thing twice.
          <RecaptureNotice eye={eye} prominent />
        ) : (
          <>
            <h2 className="verdict-grade">No gradable image</h2>
            <p className="verdict-summary">{result.summary}</p>
          </>
        )}
      </section>
    );
  }

  const priority =
    result.priority === "urgent"
      ? { cls: "urgent", text: "Urgent referral" }
      : result.referable
        ? { cls: "referable", text: "Referable" }
        : { cls: "clear", text: "Not referable" };

  return (
    <section className="verdict" key={result.screening_id}>
      <div className="verdict-head">
        <h2 className="verdict-grade" style={{ color: colourFor(result.grade) }}>
          {result.grade_label}
        </h2>
        <p className="verdict-meta">
          Grade {result.grade}
          <span className={`tag ${priority.cls}`}>{priority.text}</span>
        </p>
      </div>

      <SeverityLadder grade={result.grade} />

      <div className="verdict-next">
        <p>
          {result.referable
            ? "Queued for ophthalmologist review. The specialist confirms or overrides this result."
            : "No referral indicated at this screening. Repeat at the next routine interval."}
        </p>
        {result.manual_review_required && (
          <p>
            The {result.manual_review_eyes?.join(" and ")} eye could not be graded by the
            model and needs ophthalmologist grading.
          </p>
        )}
        {result.referral_probability !== null && (
          <p className="verdict-referral">
            <span className="readout">{pct(result.referral_probability)}</span> probability
            of referable DR
            <span className="verdict-provenance">calibrated on held-out predictions</span>
          </p>
        )}
        {result.confidence !== null && (
          <p className="verdict-likelihood">
            Likelihood of exactly this grade (derived):{" "}
            <span className="readout">{pct(result.confidence)}</span>
          </p>
        )}
      </div>

      {ungradable.map((eye) => eye && <RecaptureNotice key={eye.eye} eye={eye} />)}
    </section>
  );
}
