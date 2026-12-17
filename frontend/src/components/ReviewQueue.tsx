import { useEffect, useState } from "react";
import { reviewQueue, type QueueRow } from "../api";
import { GRADES, colourFor } from "../lib/grade";
import "./ReviewQueue.css";
import "./Workspace.css";

/** The specialist's ways of slicing the worklist. "To review" is the default:
 *  what still needs a decision, most urgent first. */
const FILTERS: { key: string; label: string; hint: string; test: (r: QueueRow) => boolean }[] = [
  { key: "pending", label: "To review", hint: "Waiting for your decision", test: (r) => r.review_status === "pending" },
  { key: "urgent", label: "Urgent", hint: "Grade 4 or uncertain", test: (r) => r.priority === "urgent" },
  { key: "review", label: "Referable", hint: "Grade 2 or 3", test: (r) => r.priority === "review" },
  { key: "recapture", label: "Retake needed", hint: "No readable photograph", test: (r) => r.priority === null },
  { key: "low", label: "Routine", hint: "Grade 0 or 1", test: (r) => r.priority === "low" },
  { key: "done", label: "Reviewed", hint: "Already decided", test: (r) => r.review_status !== "pending" },
  { key: "all", label: "All screenings", hint: "Everything on record", test: () => true },
];

/**
 * The ophthalmologist's worklist, most urgent first.
 *
 * The ordering is the product, not a convenience: the premise of the whole
 * system is that a scarce specialist spends their time on the patients most
 * likely to lose sight. Sorting is done in SQL (db.review_queue) so the
 * ordering is a property of the system rather than of this table.
 */
export function ReviewQueue({ onOpen }: { onOpen: (id: string) => void }) {
  const [rows, setRows] = useState<QueueRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("pending");

  useEffect(() => {
    reviewQueue()
      .then(setRows)
      .catch(() => setError("The queue could not be loaded. Is the API running?"));
  }, []);

  const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);

  const active = FILTERS.find((f) => f.key === filter)!;
  const shown = rows?.filter(active.test) ?? null;

  let body;
  if (error) body = <p className="queue-empty">{error}</p>;
  else if (!rows) body = <p className="queue-empty" data-working>Loading the queue…</p>;
  else if (!rows.length)
    body = <p className="queue-empty">No screenings yet. Run one and it appears here.</p>;
  else if (!shown?.length)
    body = <p className="queue-empty">Nothing here right now.</p>;
  else
    body = (
      <table className="queue">
        <thead>
          <tr>
            <th>Patient</th>
            <th>Grade</th>
            <th>Priority</th>
            <th>Review</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {shown!.map((r, i) => (
            <tr
              key={r.screening_id}
              className="queue-row rise"
              style={{ ["--i" as string]: Math.min(i, 12) }}
              onClick={() => onOpen(r.screening_id)}
            >
              <td className="readout">{r.patient_ref}</td>
              <td className="queue-grade" style={{ color: colourFor(r.grade) }}>
                {r.grade === null ? (
                  "No grade"
                ) : (
                  <>
                    <span className="queue-grade-n">{r.grade}</span> {GRADES[r.grade].label}
                  </>
                )}
              </td>
              <td>
                <span
                  className={`tag ${
                    r.priority === "urgent"
                      ? "urgent"
                      : r.priority === "review"
                        ? "referable"
                        : r.priority === "low"
                          ? "clear"
                          : "pending"
                  }`}
                >
                  {/* No priority means no gradable image, so the case is waiting
                      on a recapture rather than sitting at the bottom of the
                      queue as a low-severity pass. */}
                  {r.priority ?? "recapture"}
                </span>
              </td>
              <td className="queue-status">{cap(r.review_status)}</td>
              <td className="queue-action">
                <button className="link" onClick={(e) => { e.stopPropagation(); onOpen(r.screening_id); }}>
                  Open case
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    );

  return (
    <div className="workspace workspace-left">
      <aside className="rail" aria-label="Filter the queue">
        <section className="rail-card">
          <h3 className="rail-title">Worklist</h3>
          <div className="filters" role="tablist">
            {FILTERS.map((f) => (
              <button
                key={f.key}
                role="tab"
                aria-selected={filter === f.key}
                data-tone={f.key}
                onClick={() => setFilter(f.key)}
              >
                <span>
                  <strong>{f.label}</strong>
                  <small>{f.hint}</small>
                </span>
                <span className="filter-count readout">{rows ? rows.filter(f.test).length : "–"}</span>
              </button>
            ))}
          </div>
        </section>
        <section className="rail-card rail-note">
          <h3 className="rail-title">Your decision is final</h3>
          <p>
            The AI's grade is a suggestion. Open a case to confirm it, change it, or ask the
            clinic for a new photograph.
          </p>
        </section>
      </aside>

      <section className="panel card rise">
        <header className="panel-head">
          <h2>{active.label}</h2>
          <p>
            Most urgent first. Patients most likely to lose sight are always at the top.
          </p>
        </header>
        <div key={filter} className="queue-swap">{body}</div>
      </section>
    </div>
  );
}
