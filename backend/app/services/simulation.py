"""District deployment simulation - PS requirement 5.

A stochastic discrete-time simulation of one district screening programme over
a working year, written in Python (it replaces the planned Simulink/SimEvents
model, and the analytical capacity formula that stood in for it).

Each working day: patients arrive (Poisson) at the health centres and queue
for a capture station; each capture is uploaded over the centre's link and
read by the AI; the quality gate sends some back to be photographed again the
next day; the rest are flagged referable or not with the model's *measured*
operating point; flagged cases wait in one FIFO specialist queue that the
ophthalmologists clear in the hours they give to screening, with variable
review times. Anything a stage cannot finish carries over to the next day, so
backlogs and waiting times emerge from the run rather than from a formula.

What is measured and what is assumed is kept apart, and both are returned:
- sensitivity, specificity and the gate's refusal rate come from a validation
  record in experiments/validation (an external test set, not the field);
- prevalence of referable DR and every resource figure are scenario inputs.
Every scenario is run REPLICATIONS times with fixed seeds, so the dashboard
shows the same numbers on every load, with their spread.
"""

import json
import zlib
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

WORKING_DAYS = 250
REPLICATIONS = 20

#: Utilization above this queues badly under variable arrivals, so it is the
#: service-level threshold rather than full saturation at 1.0.
SERVICE_LEVEL = 0.85

#: Review times vary case to case; lognormal with this coefficient of
#: variation around the scenario's mean. A modelling choice, stated.
REVIEW_TIME_CV = 0.5

VALIDATION = Path(__file__).resolve().parents[3] / "experiments" / "validation"
#: The external set the operating point is read from, newest model first.
#: Messidor-2 rather than IDRiD: it is the larger set and the one the model is
#: furthest from, so it is the more conservative figure for a new district.
OPERATING_POINT_RECORDS = ["messidor2_v2.json", "messidor2_v1.json"]


def operating_point() -> dict:
    """Sensitivity, specificity and gate refusal rate from the newest record."""
    for name in OPERATING_POINT_RECORDS:
        path = VALIDATION / name
        if path.is_file():
            rec = json.loads(path.read_text())
            ref = rec["metrics"]["referable"]
            gate = rec["quality_gate"]
            return {
                "sensitivity": ref["sensitivity"],
                "specificity": ref["specificity"],
                "ungradable_rate": gate["would_refuse"] / gate["of"],
                "source": f"experiments/validation/{name} ({rec['model_version']})",
            }
    raise FileNotFoundError("No validation record to read the operating point from.")


@dataclass
class Scenario:
    name: str
    patients_per_year: int = 100_000
    health_centres: int = 25
    doctors: int = 8
    #: Upload bandwidth of each centre's link.
    bandwidth_mbps: float = 2.0
    images_per_patient: int = 2
    image_size_mb: float = 3.0
    quality_check_sec: float = 1.5
    ai_inference_sec: float = 4.0
    doctor_review_sec: float = 30.0
    hours_per_day: float = 8.0
    screening_stations: int = 25
    capture_minutes_per_patient: float = 5.0
    #: Ophthalmologists do not read fundus images all day. This is the hours
    #: per day they actually spend on screening review alongside clinic duties,
    #: and it is the parameter that decides whether the programme is feasible.
    doctor_review_hours_per_day: float = 2.0
    #: Share of screened diabetics who truly have referable DR. An input, not a
    #: measurement of ours. Default: India's National Diabetes and DR Survey
    #: 2015-19 (Vashist et al., Indian J Ophthalmol 2021;69(11):3087-94,
    #: doi:10.4103/ijo.IJO_1310_21), Table 4, persons with diabetes aged 50+:
    #: retinopathy beyond mild, R2 2.6% + R3 1.9% + R4 0.6% = 5.1% (Scottish
    #: grading, indirect ophthalmoscopy). Reading R2-R4 as ICDR grade 2+ is our
    #: approximation, not the authors', and maculopathy is not added.
    referable_prevalence: float = 0.051


def _take(q: deque, n: int) -> list[tuple[int, int]]:
    """Remove up to n patients from a FIFO of [day, count] batches."""
    out = []
    while n > 0 and q:
        day, count = q[0]
        k = min(n, count)
        out.append((day, k))
        n -= k
        if k == count:
            q.popleft()
        else:
            q[0][1] -= k
    return out


def _replicate(s: Scenario, op: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    day_sec = s.hours_per_day * 3600
    capture_per_day = int(s.hours_per_day * 60 / s.capture_minutes_per_patient) * s.screening_stations
    upload_sec = s.image_size_mb * 8 / s.bandwidth_mbps * s.images_per_patient
    uploads_per_day = int(day_sec / upload_sec) * s.health_centres
    ai_sec = (s.quality_check_sec + s.ai_inference_sec) * s.images_per_patient
    ai_per_day = int(day_sec / ai_sec) * s.health_centres
    review_budget = s.doctor_review_hours_per_day * 3600 * s.doctors
    sigma = np.sqrt(np.log(1 + REVIEW_TIME_CV ** 2))
    mu = np.log(s.doctor_review_sec) - sigma ** 2 / 2

    capture_q: deque = deque()   # [arrival_day, count]
    upload_q: deque = deque()
    doctor_q: deque = deque()    # arrival day of each flagged case
    carry = 0.0                  # seconds left on a review running past close
    used = {"capture": 0, "network": 0, "ai": 0, "doctor": 0.0}
    waits, capture_waits = [], []
    referred = missed = false_ref = recaptures = arrivals = 0

    for day in range(WORKING_DAYS):
        new = int(rng.poisson(s.patients_per_year / WORKING_DAYS))
        arrivals += new
        if new:
            capture_q.append([day, new])

        for d, k in _take(capture_q, capture_per_day):
            used["capture"] += k
            capture_waits += [day - d] * k
            upload_q.append([day, k])

        # The AI runs on the centre's machine as each upload lands, so the two
        # share one daily limit: whichever is smaller.
        n = sum(k for _, k in _take(upload_q, min(uploads_per_day, ai_per_day)))
        used["network"] += n
        used["ai"] += n

        bad = int(rng.binomial(n, op["ungradable_rate"]))
        recaptures += bad
        if bad:
            capture_q.appendleft([day + 1, bad])
        graded = n - bad
        sick = int(rng.binomial(graded, s.referable_prevalence))
        tp = int(rng.binomial(sick, op["sensitivity"]))
        fp = int(rng.binomial(graded - sick, 1 - op["specificity"]))
        missed += sick - tp
        false_ref += fp
        referred += tp + fp
        doctor_q.extend([day] * (tp + fp))

        # Finish yesterday's unfinished review first, then take new cases.
        budget = review_budget
        spent = min(budget, carry)
        carry -= spent
        budget -= spent
        used["doctor"] += spent
        while budget > 0 and doctor_q:
            t = float(rng.lognormal(mu, sigma))
            waits.append(day - doctor_q.popleft())
            spent = min(t, budget)
            used["doctor"] += spent
            carry = t - spent
            budget -= spent

    cap = {
        "capture": capture_per_day * WORKING_DAYS,
        "network": uploads_per_day * WORKING_DAYS,
        "ai": ai_per_day * WORKING_DAYS,
        "doctor": review_budget * WORKING_DAYS,
    }
    waits_arr = np.array(waits or [0])
    return {
        "utilization": {k: used[k] / cap[k] for k in cap},
        "arrivals": arrivals,
        "referred": referred,
        "missed": missed,
        "false_referrals": false_ref,
        "recaptures": recaptures,
        "wait_median": float(np.median(waits_arr)),
        "wait_p90": float(np.percentile(waits_arr, 90)),
        "capture_wait_p90": float(np.percentile(capture_waits or [0], 90)),
        "review_backlog_end": len(doctor_q),
        "unscreened_end": sum(k for _, k in capture_q) + sum(k for _, k in upload_q),
        "capacity_per_day": {
            "capture_patients": capture_per_day,
            "network_patients": uploads_per_day,
            "ai_patients": ai_per_day,
            "doctor_reviews": round(review_budget / s.doctor_review_sec, 1),
        },
    }


def _mean_ci(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    half = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return {"mean": round(float(a.mean()), 3), "ci95": round(float(half), 3)}


def run(s: Scenario) -> dict:
    """Simulate one scenario REPLICATIONS times and summarise."""
    op = operating_point()
    base = zlib.crc32(json.dumps(asdict(s), sort_keys=True).encode())
    reps = [_replicate(s, op, base + i) for i in range(REPLICATIONS)]

    util = {k: _mean_ci([r["utilization"][k] for r in reps]) for k in reps[0]["utilization"]}
    bottleneck = max(util, key=lambda k: util[k]["mean"])
    review_backlog = _mean_ci([r["review_backlog_end"] for r in reps])
    unscreened = _mean_ci([r["unscreened_end"] for r in reps])
    capacity = reps[0]["capacity_per_day"]
    patients_per_day = s.patients_per_year / WORKING_DAYS

    return {
        "scenario": s.name,
        "config": asdict(s),
        "operating_point": op,
        "replications": REPLICATIONS,
        "patients_per_day": round(patients_per_day, 1),
        "images_per_day": round(patients_per_day * s.images_per_patient, 1),
        "referrals_per_day": round(float(np.mean([r["referred"] for r in reps])) / WORKING_DAYS, 1),
        "capacity": capacity,
        "utilization": {k: round(v["mean"], 3) for k, v in util.items()},
        "utilization_ci95": {k: v["ci95"] for k, v in util.items()},
        "bottleneck": bottleneck,
        "specialist_wait_days": {
            "median": _mean_ci([r["wait_median"] for r in reps]),
            "p90": _mean_ci([r["wait_p90"] for r in reps]),
        },
        "capture_wait_days_p90": _mean_ci([r["capture_wait_p90"] for r in reps]),
        "review_backlog_at_year_end": review_backlog,
        "unscreened_at_year_end": unscreened,
        "per_year": {
            "screened": _mean_ci([r["arrivals"] for r in reps]),
            "referred": _mean_ci([r["referred"] for r in reps]),
            "false_referrals": _mean_ci([r["false_referrals"] for r in reps]),
            "missed_referable": _mean_ci([r["missed"] for r in reps]),
            "recaptures": _mean_ci([r["recaptures"] for r in reps]),
        },
        # Kept for the dashboard: flagged cases still waiting at year end.
        "avg_doctor_queue": round(review_backlog["mean"], 1),
        # Without triage every screened patient needs a specialist read.
        "doctor_utilization_without_ai": round(patients_per_day / capacity["doctor_reviews"], 3),
        # A resource above 85% utilization queues badly even when it has not
        # saturated; and work left over at year end means demand was not met.
        "meets_demand": all(v["mean"] < SERVICE_LEVEL for v in util.values())
        and review_backlog["mean"] < capacity["doctor_reviews"]
        and unscreened["mean"] < patients_per_day,
        "source": f"stochastic simulation, {REPLICATIONS} replications x {WORKING_DAYS} days",
    }


DEFAULT_SCENARIOS = [
    Scenario("A: 4 doctors, 1 Mbps, 10 centres",
             doctors=4, bandwidth_mbps=1.0, health_centres=10, screening_stations=10),
    Scenario("B: 8 doctors, 2 Mbps, 25 centres",
             doctors=8, bandwidth_mbps=2.0, health_centres=25, screening_stations=25),
    Scenario("C: 12 doctors, 5 Mbps, 40 centres",
             doctors=12, bandwidth_mbps=5.0, health_centres=40, screening_stations=40),
    # The stress case: more patients, two specialists giving an hour a day to
    # slower, fuller reads. It exists to show the bottleneck moving.
    Scenario("D: 200k patients, 2 doctors at 1 h/day, 2-min reads",
             patients_per_year=200_000, doctors=2, doctor_review_hours_per_day=1.0,
             doctor_review_sec=120.0),
]
