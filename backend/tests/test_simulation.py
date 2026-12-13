"""The deployment simulation must be reproducible, read its operating point
from a real record, and actually respond to the resources it is given."""

import json

from app.services import simulation as sim


def test_same_scenario_same_numbers():
    s = sim.DEFAULT_SCENARIOS[0]
    assert sim.run(s) == sim.run(s)


def test_operating_point_is_the_measured_one():
    op = sim.operating_point()
    name = op["source"].split("/")[-1].split(" ")[0]
    rec = json.loads((sim.VALIDATION / name).read_text())
    assert op["sensitivity"] == rec["metrics"]["referable"]["sensitivity"]
    assert op["specificity"] == rec["metrics"]["referable"]["specificity"]


def test_missed_cases_follow_sensitivity():
    r = sim.run(sim.DEFAULT_SCENARIOS[1])
    op = r["operating_point"]
    screened = r["per_year"]["screened"]["mean"]
    graded = screened * (1 - op["ungradable_rate"])
    expected = graded * r["config"]["referable_prevalence"] * (1 - op["sensitivity"])
    assert abs(r["per_year"]["missed_referable"]["mean"] - expected) / expected < 0.03


def test_starving_specialists_moves_the_bottleneck_and_grows_the_wait():
    easy = sim.run(sim.Scenario("easy"))
    hard = sim.run(sim.Scenario("hard", patients_per_year=300_000, doctors=1,
                                doctor_review_hours_per_day=1.0, doctor_review_sec=120.0,
                                screening_stations=200))
    assert easy["meets_demand"] and not hard["meets_demand"]
    assert hard["bottleneck"] == "doctor"
    assert hard["specialist_wait_days"]["p90"]["mean"] > 10
    assert easy["specialist_wait_days"]["p90"]["mean"] < 1
