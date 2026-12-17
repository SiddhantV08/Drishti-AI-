import { useEffect, useState, type DragEvent } from "react";
import { analyze } from "../api";
import { DemoSamples } from "./DemoSamples";
import { RetinaMark } from "./Masthead";
import type { ScreeningFormState } from "../lib/screeningForm";
import "./ScreeningForm.css";

/** A preview of a held File, read asynchronously. Each preview remembers the
 *  file it was read from, so a replaced or removed photograph never shows its
 *  predecessor while the new one loads. */
function usePreview(file: File | null) {
  const [entry, setEntry] = useState<{ file: File; url: string } | null>(null);
  useEffect(() => {
    if (!file) return;
    let live = true;
    const reader = new FileReader();
    reader.onload = () => {
      if (live && typeof reader.result === "string") setEntry({ file, url: reader.result });
    };
    reader.readAsDataURL(file);
    return () => {
      live = false;
      reader.abort();
    };
  }, [file]);
  return file && entry?.file === file ? entry.url : null;
}

/** One eye's photograph: drop it, or click to choose it.
 *
 *  The photograph is shown as soon as it is chosen, so the health worker sees
 *  what they are about to submit and can catch the wrong eye or a blurred frame
 *  before the system has to refuse it. The file lives in App state, so the
 *  preview survives a switch to another tab and back. */
function EyeDrop({
  label,
  file,
  onPick,
}: {
  label: string;
  file: File | null;
  onPick: (f: File | null) => void;
}) {
  const preview = usePreview(file);
  const [over, setOver] = useState(false);

  function drop(e: DragEvent) {
    e.preventDefault();
    setOver(false);
    const f = e.dataTransfer.files?.[0];
    if (f && f.type.startsWith("image/")) onPick(f);
  }

  return (
    <div className="eyedrop">
      <div className="eyedrop-head">
        <span className="eyedrop-label">{label}</span>
        {file && (
          <button type="button" className="link" onClick={() => onPick(null)}>
            Remove
          </button>
        )}
      </div>
      <label
        className="eyedrop-zone"
        data-over={over}
        data-loaded={!!preview}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <input
          type="file"
          accept="image/*"
          aria-label={`${label} photograph`}
          onChange={(e) => {
            onPick(e.target.files?.[0] ?? null);
            e.target.value = "";
          }}
        />
        {preview ? (
          <>
            <img src={preview} alt={`${label} photograph to be screened`} />
            <span className="eyedrop-file">{file?.name} · click to replace</span>
          </>
        ) : (
          <span className="eyedrop-empty">
            <span className="eyedrop-ring" aria-hidden="true" />
            <span className="eyedrop-cta">Drop a retinal photograph</span>
            <span className="eyedrop-sub">or click to choose a file</span>
          </span>
        )}
      </label>
    </div>
  );
}

export function ScreeningForm({
  form,
  setForm,
  onDone,
}: {
  form: ScreeningFormState;
  setForm: (update: Partial<ScreeningFormState>) => void;
  onDone: () => void;
}) {
  const { patientRef, age, years, left, right } = form;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      setForm({
        result: await analyze({ patientRef, age, diabetesYears: years, left, right }),
      });
      onDone();
    } catch (e) {
      setError(e instanceof Error ? e.message : "The screening could not be completed.");
    } finally {
      setBusy(false);
    }
  }

  const ready = !!(left || right);

  return (
    <section className="screening card rise" data-busy={busy}>
      <div className="screening-intro">
        <h2>New screening</h2>
        <p>
          Photograph each eye, add the patient's details, and start. Photographs that
          can't be read are sent back for a retake rather than guessed at.
        </p>
      </div>

      <DemoSamples setForm={setForm} />

      <Step n={1} title="Photographs" note="One colour fundus photograph per eye. One eye is enough to begin.">
      <div className="screening-eyes">
        <EyeDrop label="Left eye" file={left} onPick={(f) => setForm({ left: f })} />
        <EyeDrop label="Right eye" file={right} onPick={(f) => setForm({ right: f })} />
      </div>
      </Step>

      <Step n={2} title="Patient details" note="Used on the report and in the review queue.">
      <div className="screening-patient">
        <label className="field">
          <span className="field-name">Patient ID</span>
          <input
            type="text"
            value={patientRef}
            onChange={(e) => setForm({ patientRef: e.target.value })}
          />
        </label>
        <label className="field">
          <span className="field-name">Age</span>
          <input type="number" value={age} onChange={(e) => setForm({ age: e.target.value })} />
        </label>
        <label className="field">
          <span className="field-name">Years with diabetes</span>
          <input type="number" value={years} onChange={(e) => setForm({ years: e.target.value })} />
        </label>
      </div>
      </Step>

      <Step n={3} title="Grade">
      <div className="screening-submit">
        <button className="primary" onClick={submit} disabled={busy || !ready}>
          {busy ? "Reading the photographs…" : "Start screening"}
        </button>
        {busy && <RetinaMark size={28} busy />}
        {!ready && !busy && (
          <p className="form-hint">Add a photograph of at least one eye to begin.</p>
        )}
        {error && <p className="form-error">{error}</p>}
      </div>
      </Step>
    </section>
  );
}

/** One numbered step of the form: a marker and title on the left, the fields
 *  on the right, as public-service forms lay out a sequence. */
function Step({ n, title, note, children }: {
  n: number; title: string; note?: string; children: React.ReactNode;
}) {
  return (
    <fieldset className="step" style={{ "--i": n } as React.CSSProperties}>
      <legend className="step-head">
        <span className="step-n" aria-hidden="true">{n}</span>
        <span className="step-title">{title}</span>
      </legend>
      {note && <p className="step-note">{note}</p>}
      <div className="step-body">{children}</div>
    </fieldset>
  );
}
