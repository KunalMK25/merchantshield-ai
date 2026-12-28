"""A person's decision on a payment the system held back: approve, deny or investigate."""

import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.case_routes import router
from ml.cases.store import CaseStore

DAY = [("p1", "ALLOW", 0), ("p2", "ALLOW_WITH_MONITORING", 20), ("p3", "STEP_UP_VERIFICATION", 50), ("p4", "BLOCK", 95)]


@pytest.fixture()
def site(tmp_path):
    payments = [{"id": i, "customer": f"cust_{i}", "action": a, "score": s} for i, a, s in DAY]
    (tmp_path / "live.json").write_text(json.dumps({"date": "2026-12-27", "payments": payments}))
    app = FastAPI()
    app.state.cases_store = CaseStore(tmp_path / "cases.db")
    app.state.analyst_token = None
    app.state.retrain_data_dir = str(tmp_path)
    app.include_router(router)
    return TestClient(app)


def decide(site, payment, decision, name="Asha Rao", note="", **kw):
    return site.post(f"/cases/payments/{payment}/review", json={"decision": decision, "decided_by": name, "note": note}, **kw)


def test_only_yellow_and_red_payments_wait_for_a_person(site):
    assert site.get("/cases/reviews").json() == {"waiting": 3, "reviews": []}


@pytest.mark.parametrize("decision", ["approve", "deny", "investigate"])
def test_a_decision_is_kept_with_name_time_and_note(site, decision):
    r = decide(site, "p4", decision, note="called the customer")
    assert r.status_code == 200
    out = site.get("/cases/reviews").json()
    assert out["waiting"] == 2 and out["reviews"] == [r.json()]
    kept = out["reviews"][0]
    assert (kept["payment_id"], kept["customer_id"], kept["decision"], kept["decided_by"], kept["note"]) == (
        "p4", "cust_p4", decision, "Asha Rao", "called the customer")
    assert kept["decided_at"]


def test_a_decision_can_change_and_every_step_stays_in_the_history(site):
    decide(site, "p3", "investigate")
    assert decide(site, "p3", "deny", name="Ravi K").status_code == 200
    assert decide(site, "p3", "deny").status_code == 409                 # nothing would change
    assert [r["decision"] for r in site.get("/cases/reviews").json()["reviews"]] == ["deny"]
    events = site.get("/cases/events").json()["events"]
    assert [(e["kind"], e["actor"], e["detail"]["payment_id"]) for e in events] == [
        ("payment_deny", "Ravi K", "p3"), ("payment_investigate", "Asha Rao", "p3")]


def test_wrong_requests_are_refused(site):
    assert decide(site, "p1", "deny").status_code == 409                 # allowed, nothing to review
    assert decide(site, "nope", "deny").status_code == 404
    assert decide(site, "p4", "delete").status_code == 422
    assert decide(site, "p4", "deny", name=" ").status_code == 422
    assert site.get("/cases/reviews").json()["reviews"] == []


def test_the_token_is_needed_when_one_is_set(site):
    site.app.state.analyst_token = "secret"
    assert decide(site, "p4", "deny").status_code == 401
    assert decide(site, "p4", "deny", headers={"X-Analyst-Token": "secret"}).status_code == 200


def test_results_packed_before_this_existed_still_work(site):
    # New nightly results replace cases.db while the site runs, possibly with a file that has no such table
    with sqlite3.connect(site.app.state.cases_store.path) as db:
        db.execute("DROP TABLE IF EXISTS payment_reviews")
    assert site.get("/cases/reviews").json()["reviews"] == []
    with sqlite3.connect(site.app.state.cases_store.path) as db:
        db.execute("DROP TABLE IF EXISTS payment_reviews")
    assert decide(site, "p4", "approve").status_code == 200


def test_no_payments_yet(site, tmp_path):
    (tmp_path / "live.json").unlink()
    assert site.get("/cases/reviews").json() == {"waiting": 0, "reviews": []}
