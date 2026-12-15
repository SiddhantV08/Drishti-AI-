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
    <section className="assistant">
      <h2 className="assistant-title">Ask the guidelines</h2>
      <p className="assistant-note">
        Answers are quoted word for word from published guidelines and the model's
        validation records, with their sources. Nothing is generated.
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
      {answer && (
        <div className="assistant-answer">
          {answer.answer.split("\n\n").map((para, i) => (
            <p key={i}>{para}</p>
          ))}
          {answer.citations.length > 0 && (
            <ol className="assistant-sources">
              {answer.citations.map((c) => (
                <li key={c.title}>
                  <span className="assistant-source-title">{c.title}</span>
                  <span className="assistant-source-ref">{c.source}</span>
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </section>
  );
}
