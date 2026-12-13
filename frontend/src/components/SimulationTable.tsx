import { useEffect, useState } from "react";
import { scenarios, type MeanCI, type ScenarioResult } from "../api";
import { pct } from "../lib/grade";
import "./SimulationTable.css";

const count = (v: MeanCI) => Math.round(v.mean).toLocaleString();
const days = (v: MeanCI) => (v.mean < 0.5 ? "same day" : `${v.mean.toFixed(0)} d`);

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

  if (error) return <p className="queue-empty">{error}</p>;
  if (!rows?.length) return <p className="queue-empty">Running scenarios…</p>;

  const op = rows[0].operating_point;

  return (
    <div className="sim">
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
          {rows.map((r) => (
            <tr key={r.scenario}>
              <td>{r.scenario}</td>
              <td className="sim-bottleneck">{r.bottleneck}</td>
              <td className="readout">{pct(r.utilization.network)}</td>
              <td className="readout">{pct(r.utilization.doctor)}</td>
              <td className="readout">{days(r.specialist_wait_days.p90)}</td>
              <td className="readout">{count(r.per_year.referred)}</td>
              <td className="readout">{count(r.per_year.missed_referable)}</td>
              <td>
                <span className={`tag ${r.meets_demand ? "clear" : "urgent"}`}>
                  {r.meets_demand ? "yes" : "no"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="sim-source readout">
        source: {rows[0].source}. Measured: sensitivity {pct(op.sensitivity)}, specificity{" "}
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
    </div>
  );
}
