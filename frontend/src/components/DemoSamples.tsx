import { useEffect, useState } from "react";
import type { ScreeningFormState } from "../lib/screeningForm";
import "./DemoSamples.css";

/** The hosted demo build (VITE_DEMO=1), which carries the research-demo banner. */
export const IS_DEMO = import.meta.env.VITE_DEMO === "1";

type Sample = {
  label: string;
  patientRef: string;
  left: string | null;
  right: string | null;
  note: string;
};

/** Sample patients made from openly licensed photographs, so anyone can try the
 *  pipeline without uploading anything of their own. Shown wherever the sample
 *  folder is served: by the API in the hosted demo, by Vite in development. */
async function load(name: string | null): Promise<File | null> {
  if (!name) return null;
  const blob = await (await fetch(`samples/${name}`)).blob();
  return new File([blob], name, { type: blob.type });
}

export function DemoSamples({
  setForm,
}: {
  setForm: (update: Partial<ScreeningFormState>) => void;
}) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);

  useEffect(() => {
    fetch("samples/index.json")
      .then((r) => (r.ok ? r.json() : []))
      .then((d) => setSamples(Array.isArray(d) ? d : []))
      .catch(() => setSamples([]));
  }, []);

  if (!samples.length) return null;

  async function pick(s: Sample) {
    setBusy(s.label);
    const [left, right] = await Promise.all([load(s.left), load(s.right)]);
    setForm({ patientRef: s.patientRef, left, right, result: null });
    setChosen(s.label);
    setBusy(null);
  }

  return (
    <div className="samples">
      <p className="samples-title">
        No photographs to hand? <span>Try a sample patient.</span>
      </p>
      <div className="samples-row">
        {samples.map((s, i) => (
          <button
            key={s.label}
            className="sample rise"
            style={{ ["--i" as string]: i }}
            onClick={() => pick(s)}
            disabled={busy !== null}
            data-chosen={chosen === s.label}
            title={s.note}
          >
            <span className="sample-eyes" aria-hidden="true">
              {[s.left, s.right].map((name, j) =>
                name ? <img key={j} src={`samples/${name}`} alt="" loading="lazy" /> : null,
              )}
            </span>
            <span className="sample-label">{busy === s.label ? "Loading…" : s.label}</span>
          </button>
        ))}
      </div>
      <p className="samples-credit">
        Photographs from IDRiD (Porwal et al., 2018, CC BY 4.0), never used to train the
        grader. Each sample pairs two photographs from different people, for illustration.
      </p>
    </div>
  );
}

export function DemoBanner() {
  if (!IS_DEMO) return null;
  return (
    <div className="demo-banner" role="note">
      <strong>Research demo.</strong>
      <span>
        Not a medical device and not for diagnosis. Please don't upload real patients'
        photographs; uploads are deleted when the demo restarts.
      </span>
    </div>
  );
}
