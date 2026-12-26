"""Payment attacks over HTTP: scenarios, evaluation, the live day and the hero endpoints."""

import json

import pytest

from backend.config.settings import resolve_store
from ml.registry.store import ModelRegistry

EXPECTED = {"copied_payment": "COPIED_PAYMENT", "fake_request": "FAKE_REQUEST", "changed_midway": "CHANGED_MIDWAY",
            "unsafe_redirect": "UNSAFE_REDIRECT", "device_switch": "DEVICE_SWITCH"}


@pytest.fixture()
def scenarios(client):
    return {s["id"]: s for s in client.get("/threats/scenarios").json()["scenarios"]}


def evaluate(client, s):
    r = client.post("/risk/evaluate", json={**s["request"], "source": "demo"})
    assert r.status_code == 200, r.text
    return r.json()


def test_scenarios_cover_a_normal_payment_and_every_attack(scenarios):
    assert set(scenarios) == {"normal", *EXPECTED}
    assert all(s["title"] and s["story"] for s in scenarios.values())


def test_a_normal_payment_raises_no_flag(client, scenarios):
    body = evaluate(client, scenarios["normal"])
    assert body["threats"] == [] and body["action"] == "ALLOW"


@pytest.mark.parametrize("attack,rule", EXPECTED.items())
def test_each_simulated_attack_is_flagged_and_not_allowed(client, scenarios, attack, rule):
    body = evaluate(client, scenarios[attack])
    assert rule in [t["rule_id"] for t in body["threats"]]
    assert body["action"] in ("STEP_UP_VERIFICATION", "BLOCK")


def test_an_unknown_request_type_is_rejected(client, scenarios):
    req = json.loads(json.dumps(scenarios["normal"]["request"]))
    req["transaction"]["initiated_by"] = "nobody"
    assert client.post("/risk/evaluate", json=req).status_code == 422


def test_live_results_and_comparison_are_empty_before_any_run(client, tmp_path):
    old, client.app.state.retrain_data_dir = client.app.state.retrain_data_dir, str(tmp_path)
    try:
        assert client.get("/threats/live").json() == {"payments": []}
        assert client.get("/retrain/comparison").json() == {"comparison": None}
        (tmp_path / "live.json").write_text(json.dumps({"payments": [{"id": "t"}]}))
        run = {"status": "ok", "comparison": {"today": 1}, "day_check": [], "threats": None, "decision": {}, "finished_at": "x"}
        (tmp_path / "retrain_log.jsonl").write_text(json.dumps(run) + "\n" + json.dumps({"status": "failed"}) + "\n")
        assert client.get("/threats/live").json()["payments"] == [{"id": "t"}]
        assert client.get("/threats/payments/t").status_code == 404
        (tmp_path / "day_details.json").write_text(json.dumps({"t": {"id": "t", "score": 7}}))
        assert client.get("/threats/payments/t").json() == {"id": "t", "score": 7}
        assert client.get("/threats/payments/other").status_code == 404
        assert client.get("/retrain/comparison").json()["comparison"] == {"today": 1}
    finally:
        client.app.state.retrain_data_dir = old


def test_recommendation_is_readable_but_cannot_be_approved_over_http(client, tmp_path):
    old, client.app.state.registry = client.app.state.registry, ModelRegistry(tmp_path)
    try:
        assert client.get("/registry/recommendation").json() == {"recommendation": None}
        assert client.post("/registry/recommendation").status_code in (404, 405)
    finally:
        client.app.state.registry = old


def test_the_blend_workspace_is_served_only_when_ready_and_not_overridden(tmp_path):
    default = (str(tmp_path / "ml/registry_store"), str(tmp_path / "ml/data_store"), None)
    assert resolve_store({}, str(tmp_path)) == default
    reg = tmp_path / "ml/workspaces/blend/registry_store"
    reg.mkdir(parents=True)
    (reg / "champion.json").write_text("{}")
    assert resolve_store({}, str(tmp_path)) == (str(reg), str(reg.parent / "data_store"), "blend")
    assert resolve_store({"MS_REGISTRY_DIR": "/r"}, str(tmp_path))[0] == "/r"
    assert resolve_store({"MS_REGISTRY_DIR": "/r"}, str(tmp_path))[2] is None
