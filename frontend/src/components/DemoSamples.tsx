import { useEffect, useState } from "react";
import type { ScreeningFormState } from "../lib/screeningForm";
import "./DemoSamples.css";

/** Only in the hosted demo build (VITE_DEMO=1): sample patients made from
 *  openly licensed photographs, so a visitor can try the pipeline without
 *  uploading anything of their own. */
export const IS_DEMO = import.meta.env.VITE_DEMO === "1";

type Sample = {
  label: string;
  patientRef: string;
  left: string | null;
  right: string | null;
  note: string;
};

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

  useEffect(() => {
    fetch("samples/index.json")
      .then((r) => (r.ok ? r.json() : []))
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  if (!samples.length) return null;

  async function pick(s: Sample) {
    setBusy(s.label);
    const [left, right] = await Promise.all([load(s.left), load(s.right)]);
    setForm({ patientRef: s.patientRef, left, right });
    setBusy(null);
  }

  return (
    <div className="demo-samples">
      <span className="field-name">Try a sample patient</span>
      <div className="demo-samples-row">
        {samples.map((s) => (
          <button key={s.label} onClick={() => pick(s)} disabled={busy !== null} title={s.note}>
            {busy === s.label ? "Loading…" : s.label}
          </button>
        ))}
      </div>
      <p className="form-hint">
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
      Research demo, not a medical device and not for diagnosis. Do not upload real
      patients' photographs. Uploads are deleted when the demo restarts.
    </div>
  );
}
