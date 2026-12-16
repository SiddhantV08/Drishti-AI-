import { reportUrl, type PatientResult } from "../api";
import { EyePanel } from "./EyePanel";
import { VerdictPanel } from "./VerdictPanel";
import "./PatientResultView.css";

/**
 * One screening: the evidence on the left, the decision on the right.
 *
 * The decision column is sticky, so scrolling through both eyes never takes
 * the referral verdict off screen. That is the reading order a clinician
 * actually uses - check the finding, look back at the call, check the next
 * finding - and it is the reason the verdict is not simply stacked on top.
 */
export function PatientResultView({ result }: { result: PatientResult }) {
  const eyes = [result.left, result.right].filter((e) => e !== null);

  return (
    <article className="result" id="result" key={result.screening_id}>
      <header className="result-head rise">
        <p className="result-kicker">Screening result</p>
        <h2>
          Patient <span className="readout">{result.patient_ref}</span>
        </h2>
      </header>

      <div className="result-body">
        <div className="result-evidence">
          {eyes.map((eye, i) => (
            <EyePanel key={eye.eye} eye={eye} index={i} />
          ))}
        </div>

        <aside className="result-decision card rise" style={{ ["--i" as string]: 1 }}>
          <VerdictPanel result={result} />
          <a
            className="result-report"
            href={reportUrl(result.screening_id)}
            target="_blank"
            rel="noreferrer"
          >
            Download the report (PDF)
          </a>
          <p className="result-disclaimer">{result.disclaimer}</p>
        </aside>
      </div>
    </article>
  );
}
