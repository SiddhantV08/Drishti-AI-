import { useEffect } from "react";
import { EMPTY_FORM, type ScreeningFormState } from "../lib/screeningForm";
import { DemoSamples } from "./DemoSamples";
import { Icon, type IconName } from "./Icon";
import { PatientResultView } from "./PatientResultView";
import { ProvenanceBar } from "./ProvenanceBar";
import { ScreeningForm } from "./ScreeningForm";
import "./Workspace.css";

type Props = {
  form: ScreeningFormState;
  setForm: (update: Partial<ScreeningFormState>) => void;
  onDone: () => void;
};

/**
 * The health worker's workspace.
 *
 * Before grading: where they are in the form on the left, the form itself in
 * the middle, and how to take a good photograph on the right. After grading the
 * result takes the whole page, with the patient and the next actions in the
 * left rail, so the form and the result never compete for the same screen.
 */
export function ScreeningWorkspace({ form, setForm, onDone }: Props) {
  const resultId = form.result?.screening_id;
  useEffect(() => {
    if (!resultId) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: 0, behavior: still ? "auto" : "smooth" });
  }, [resultId]);

  if (form.result) return <ResultWorkspace form={form} setForm={setForm} />;

  return (
    <div className="workspace workspace-three">
      <aside className="rail" aria-label="Progress and sample patients">
        <StepTracker form={form} />
        <section className="rail-card">
          <DemoSamples setForm={setForm} />
        </section>
      </aside>

      <ScreeningForm form={form} setForm={setForm} onDone={onDone} />

      <aside className="rail" aria-label="Guidance">
        <PhotoGuide />
        <NextSteps />
      </aside>
    </div>
  );
}

/** Where the health worker is: each step ticks itself off as it is filled in. */
function StepTracker({ form }: { form: ScreeningFormState }) {
  const eyes = [form.left, form.right].filter(Boolean).length;
  const steps: { title: string; detail: string; done: boolean }[] = [
    {
      title: "Photographs",
      detail: eyes ? `${eyes} of 2 eyes added` : "Add at least one eye",
      done: eyes > 0,
    },
    {
      title: "Patient details",
      detail: form.patientRef.trim() || "Patient ID needed",
      done: !!form.patientRef.trim(),
    },
    {
      title: "Grade",
      detail: eyes ? "Ready to grade" : "Waiting for a photograph",
      done: false,
    },
  ];
  const go = (n: number) =>
    document.getElementById(`step-${n}`)?.scrollIntoView({ behavior: "smooth", block: "center" });

  return (
    <section className="rail-card">
      <h3 className="rail-title">This screening</h3>
      <ol className="tracker">
        {steps.map((s, i) => (
          <li key={s.title} data-done={s.done} data-ready={i === 2 && eyes > 0}>
            <button type="button" onClick={() => go(i + 1)}>
              <span className="tracker-dot">{s.done ? <Icon name="check" size={14} /> : i + 1}</span>
              <span className="tracker-text">
                <strong>{s.title}</strong>
                <small>{s.detail}</small>
              </span>
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}

const TIPS: [IconName, string, string][] = [
  ["frame", "Disc and macula in view", "Centre the eye so the optic disc and the dark macula are both in frame."],
  ["focus", "Steady and sharp", "Hold still and refocus until the small vessels look crisp."],
  ["light", "Even light", "Avoid glare and dark edges; dilate the pupil if the image is too dim."],
  ["label", "The right eye in the right box", "A left eye uploaded as the right one is graded as the right."],
];

function PhotoGuide() {
  return (
    <section className="rail-card">
      <h3 className="rail-title">A good photograph</h3>
      <ul className="tips">
        {TIPS.map(([icon, title, text]) => (
          <li key={title}>
            <span className="tips-icon"><Icon name={icon} size={18} /></span>
            <span>
              <strong>{title}</strong>
              <small>{text}</small>
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function NextSteps() {
  return (
    <section className="rail-card">
      <h3 className="rail-title">What happens next</h3>
      <ol className="timeline">
        <li>Each photograph is checked for focus, light and framing.</li>
        <li>Readable eyes are graded 0 to 4, with the evidence marked.</li>
        <li>Grade 2 or above joins the eye specialist's queue.</li>
        <li>You print a report for the patient.</li>
      </ol>
    </section>
  );
}

/** After grading: the patient and the next actions on the left, the result
 *  (evidence and decision) across the rest of the page. */
function ResultWorkspace({ form, setForm }: Omit<Props, "onDone">) {
  const result = form.result!;
  const eye = result.left ?? result.right;
  const eyes = result.left && result.right ? "Both" : result.left ? "Left only" : "Right only";

  return (
    <div className="workspace workspace-left">
      <aside className="rail" aria-label="Patient and actions">
        <section className="rail-card rise">
          <h3 className="rail-title">Patient</h3>
          <p className="patient-id readout">{result.patient_ref}</p>
          <dl className="facts">
            {form.age && (<><dt>Age</dt><dd>{form.age}</dd></>)}
            {form.years && (<><dt>Diabetes for</dt><dd>{form.years} years</dd></>)}
            <dt>Eyes</dt>
            <dd>{eyes}</dd>
          </dl>
        </section>
        <section className="rail-card rail-actions rise" style={{ ["--i" as string]: 1 }}>
          <button className="primary" onClick={() => setForm({ ...EMPTY_FORM })}>
            <Icon name="plus" size={18} /> Next patient
          </button>
          <button className="secondary" onClick={() => setForm({ result: null })}>
            <Icon name="back" size={16} /> Change photographs
          </button>
        </section>
        <ProvenanceBar modelVersion={eye?.model_version} thresholdVersion={eye?.threshold_version} />
      </aside>

      <PatientResultView result={result} />
    </div>
  );
}
