import { useState, type FormEvent } from "react";
import { askClinical, type ClinicalAnswer } from "../api";
import "./ClinicalAssistant.css";

const EXAMPLES = [
  "How often should this patient be screened?",
  "When should a patient be referred to an ophthalmologist?",
  "How accurate is this model?",
];

/** Questions answered with sentences quoted verbatim from published Indian
 *  guidelines and this project's own records - no language model writes the
 *  answer, so it cannot invent one. It restates the screening's result and
 *  never grades. */
export function ClinicalAssistant({ screeningId }: { screeningId: string }) {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<ClinicalAnswer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function ask(q: string) {
    if (!q.trim()) return;
    setQuestion(q);
    setBusy(true);
    setError(null);
    try {
      setAnswer(await askClinical(q, screeningId));
    } catch {
      setError("The assistant could not be reached.");
    } finally {
      setBusy(false);
    }
  }

  function submit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  return (
    <section className="assistant card rise">
      <h2 className="assistant-title">Ask the guidelines</h2>
      <p className="assistant-note">
        Answers are quoted word for word from published Indian guidelines and this
        model's validation records, with their sources. Nothing is generated, so
        nothing can be made up.
      </p>

      <form className="assistant-form" onSubmit={submit}>
        <input
          type="text"
          value={question}
          placeholder="e.g. When should a patient be referred?"
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button className="secondary" disabled={busy || !question.trim()}>
          Ask
        </button>
      </form>
      <div className="assistant-examples">
        {EXAMPLES.map((q) => (
          <button key={q} className="link" disabled={busy} onClick={() => void ask(q)}>
            {q}
          </button>
        ))}
      </div>

      {error && <p className="case-error">{error}</p>}
      {answer && <Answer key={answer.answer} answer={answer} />}
    </section>
  );
}

const QUOTE = /^\[(\d+)\] “([\s\S]*)”$/;

/** One quoted passage. Long passages fold to a few lines until asked for. */
function Quote({ n, text, section, i }: { n: number; text: string; section?: string; i: number }) {
  const [open, setOpen] = useState(false);
  const long = text.length > 420;
  return (
    <figure className="quote rise" style={{ ["--i" as string]: i }}>
      <span className="quote-n" aria-hidden="true">{n}</span>
      <blockquote data-open={open || !long}>{text}</blockquote>
      {long && (
        <button className="link" onClick={() => setOpen((o) => !o)}>
          {open ? "Show less" : "Show the full passage"}
        </button>
      )}
      {section && <figcaption>{section}</figcaption>}
    </figure>
  );
}

/** The answer as numbered quote cards, each naming the section it came from,
 *  then every source listed once, however many quotes it supplied. */
function Answer({ answer }: { answer: ClinicalAnswer }) {
  const meta = answer.citations.map((c) => {
    const title = c.title.replace(/^\[\d+\]\s*/, "");
    const cut = title.indexOf(" - ");
    return cut < 0
      ? { doc: title, section: undefined, source: c.source }
      : { doc: title.slice(0, cut), section: title.slice(cut + 3), source: c.source };
  });

  const sources = new Map<string, { doc: string; ns: number[] }>();
  meta.forEach((m, i) => {
    const s = sources.get(m.source) ?? { doc: m.doc, ns: [] };
    s.ns.push(i + 1);
    sources.set(m.source, s);
  });

  const parts = answer.answer.split("\n\n");
  let shown = 0;
  return (
    <div className="assistant-answer">
      {parts.map((para, i) => {
        const m = QUOTE.exec(para);
        if (!m) return <p key={i} className="assistant-lead rise">{para}</p>;
        const n = Number(m[1]);
        return <Quote key={i} n={n} text={m[2]} section={meta[n - 1]?.section} i={++shown} />;
      })}
      {sources.size > 0 && (
        <div className="assistant-sources">
          <p className="eye-sub">Sources</p>
          <ul>
            {[...sources.entries()].map(([source, s]) => (
              <li key={source}>
                <span className="assistant-source-title">
                  {s.doc} <span className="assistant-source-ns">[{s.ns.join(", ")}]</span>
                </span>
                <span className="assistant-source-ref">{source}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
