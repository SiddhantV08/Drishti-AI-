import { useEffect, useState } from "react";
import { scenarios, type MeanCI, type ScenarioResult } from "../api";
import { pct } from "../lib/grade";
import "./SimulationTable.css";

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
      <h2>Deployment simulation</h2>
      <p>
        What happens when a whole district screens with Drishti for a year: where the
        queue backs up, how long patients wait for a specialist, and how many referable
        cases the model's measured sensitivity would miss.
      </p>
    </header>
  );

  if (error || !rows?.length)
    return (
      <section className="panel card rise">
        {head}
        <p className="queue-empty" data-working={!error}>{error ?? "Running the scenarios…"}</p>
      </section>
    );

  const op = rows[0].operating_point;
  const coping = rows.filter((r) => r.meets_demand).length;
  const strained = rows.filter((r) => !r.meets_demand);

  return (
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
  );
}
