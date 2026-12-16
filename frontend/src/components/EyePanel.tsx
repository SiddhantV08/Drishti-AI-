import type { EyeResult } from "../api";
import { colourFor } from "../lib/grade";
import { EyeViewer } from "./EyeViewer";
import { LesionEvidence } from "./LesionEvidence";
import { QualityGauges } from "./QualityGauges";
import "./EyePanel.css";

/** What this one eye came to: a grade, a retake, or a specialist's read. */
function EyeStatus({ eye }: { eye: EyeResult }) {
  if (eye.recapture_required) {
    return <span className="eye-status" data-kind="retake">Retake needed</span>;
  }
  if (eye.manual_review_required) {
    return <span className="eye-status" data-kind="manual">Needs specialist grading</span>;
  }
  if (eye.grade === null) return null;
  return (
    <span className="eye-status" style={{ ["--reading" as string]: colourFor(eye.grade) }}>
      Grade {eye.grade} · {eye.grade_label}
    </span>
  );
}

/** What the camera captured, and what the system made of it. */
export function EyePanel({ eye, index = 0 }: { eye: EyeResult; index?: number }) {
  return (
    <section className="eye card rise" style={{ ["--i" as string]: index + 1 }}>
      <header className="eye-head">
        <h3 className="eye-name">{eye.eye} eye</h3>
        <EyeStatus eye={eye} />
      </header>

      <EyeViewer eye={eye} />

      <div className="eye-readings">
        <div>
          <h4 className="eye-sub">Photograph quality</h4>
          <QualityGauges quality={eye.quality} />
        </div>
        <LesionEvidence lesions={eye.lesions} />
      </div>
    </section>
  );
}
