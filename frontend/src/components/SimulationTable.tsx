import { useEffect, useState } from "react";
import { scenarios, type MeanCI, type ScenarioResult } from "../api";
import { pct } from "../lib/grade";
import "./SimulationTable.css";
import "./Workspace.css";

const count = (v: MeanCI) => Math.round(v.mean).toLocaleString();
const days = (v: MeanCI) => (v.mean < 0.5 ? "same day" : `${v.mean.toFixed(0)} d`);
const daysInWords = (v: MeanCI) =>
  v.mean < 0.5 ? "less than a day" : `${v.mean.toFixed(0)} day${Math.round(v.mean) === 1 ? "" : "s"}`;

/** District-scale deployment. Every figure comes from a run of the stochastic
 *  simulation in services/simulation.py. The model's operating point is read
 *  from a validation record and printed as measured; prevalence and the
 *  resource figures are scenario inputs and printed as assumed, so the two
 *  can never be mistaken for each other. */
export function SimulationTable() {
  const [rows, setRows] = useState<ScenarioResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    scenarios()
      .then(setRows)
      .catch(() => setError("Scenarios could not be loaded. Is the API running?"));
  }, []);

  const head = (
    <header className="panel-head">
      <h2>Rollout planner</h2>
      <p>
        A year of screening across a district, simulated before it happens: how many
        patients are referred, whether the eye specialists can keep up, how long patients
        wait, and how many cases the model would miss.
      </p>
    </header>
  );

  if (error || !rows?.length)
    return (
      <PlannerLayout>
        <section className="panel card rise">
          {head}
          <p className="queue-empty" data-working={!error}>{error ?? "Running the scenarios…"}</p>
        </section>
      </PlannerLayout>
    );

  const op = rows[0].operating_point;
  const coping = rows.filter((r) => r.meets_demand).length;
  const strained = rows.filter((r) => !r.meets_demand);

  return (
    <PlannerLayout>
    <section className="panel card rise sim">
      {head}
      <p className="sim-takeaway">
        <strong>
          {coping} of {rows.length} scenarios keep up with demand.
        </strong>{" "}
        {strained.map((r) => (
          <span key={r.scenario}>
            In scenario {r.scenario.split(":")[0]}, the {r.bottleneck} is the bottleneck and
            the slowest tenth of referred patients wait {daysInWords(r.specialist_wait_days.p90)} for a
            specialist.{" "}
          </span>
        ))}
      </p>
      <div className="sim-scroll">
      <table className="queue">
        <thead>
          <tr>
            <th>Scenario</th>
            <th>Bottleneck</th>
            <th>Network</th>
            <th>Specialist</th>
            <th>Wait for review (90th pct)</th>
            <th>Referred / yr</th>
            <th>Missed referable / yr</th>
            <th>Meets demand</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.scenario} className="rise" style={{ ["--i" as string]: i + 2 }}>
              <td>{r.scenario}</td>
              <td className="sim-bottleneck">{r.bottleneck.charAt(0).toUpperCase() + r.bottleneck.slice(1)}</td>
              <td className="readout">{pct(r.utilization.network)}</td>
              <td className="readout">{pct(r.utilization.doctor)}</td>
              <td className="readout">{days(r.specialist_wait_days.p90)}</td>
              <td className="readout">{count(r.per_year.referred)}</td>
              <td className="readout">{count(r.per_year.missed_referable)}</td>
              <td>
                <span className={`tag ${r.meets_demand ? "clear" : "urgent"}`}>
                  {r.meets_demand ? "Yes" : "No"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
      <p className="sim-source readout">
        Source: {rows[0].source}. Measured: sensitivity {pct(op.sensitivity)}, specificity{" "}
        {pct(op.specificity)}, gate refusals {(op.ungradable_rate * 100).toFixed(1)}% (
        {op.source}).
      </p>
      <p className="sim-note">
        Not measured by this project: {(rows[0].config.referable_prevalence * 100).toFixed(1)}%
        of screened patients have referable DR (India National DR Survey 2015-19, people with
        diabetes aged 50+, retinopathy beyond mild; mapped approximately to grade 2+). Every
        staffing, bandwidth and timing figure in the scenario name is assumed. Missed cases follow from the measured sensitivity on an external test set,
        not from field data.
      </p>
    </section>
    </PlannerLayout>
  );
}

/** The planning tool with a plain-language guide beside it, because the people
 *  who use it plan budgets and staffing, not machine learning. */
function PlannerLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="workspace workspace-right">
      {children}
      <aside className="rail" aria-label="How to read the planner">
        <section className="rail-card">
          <h3 className="rail-title">What this is</h3>
          <p className="rail-text">
            Before a district switches screening on, it needs to know whether its eye
            specialists can keep up. Each scenario simulates a year of screening with
            different numbers of clinics, patients and doctors.
          </p>
        </section>
        <section className="rail-card">
          <h3 className="rail-title">Reading a row</h3>
          <dl className="legend">
            <dt>Bottleneck</dt>
            <dd>The part of the system that runs out of capacity first.</dd>
            <dt>Network, Specialist</dt>
            <dd>How busy each part is. Near 100% means patients start to wait.</dd>
            <dt>Wait for review</dt>
            <dd>How long the slowest tenth of referred patients wait for a specialist.</dd>
            <dt>Missed referable</dt>
            <dd>Patients who needed a specialist but were graded below the cut-off.</dd>
          </dl>
        </section>
        <section className="rail-card">
          <h3 className="rail-title">Measured or assumed</h3>
          <p className="rail-text">
            The model's accuracy is measured on photographs it never trained on. Staffing,
            bandwidth and patient numbers are assumptions for each scenario, and are
            labelled as such below the table.
          </p>
        </section>
      </aside>
    </div>
  );
}
