"""The daily hero: recommended by the system, switched only by a person. Plus the midnight catch-up."""

import json

import pytest

from ml.contest import run as contest_cli
from ml.data.blend import prepare_workspace
from ml.datasets.workspace import Workspace
from ml.registry.store import ModelRegistry, RegistryError
from ml.retrain.job import RetrainConfig, run_daily_job

MODELS = ["random_forest", "lightgbm"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    ws = Workspace("blend", root=tmp_path_factory.mktemp("ws"))
    prepare_workspace(ws, end="2026-02-01", days=24, n_customers=260)
    kw = dict(models=MODELS, val_days=6, test_days=5)
    first = run_daily_job(RetrainConfig.from_workspace(ws, through="2026-02-02", **kw))
    served = ModelRegistry(ws.registry_dir).champion()
    second = run_daily_job(RetrainConfig.from_workspace(ws, through="2026-02-05", margin=-9.0, **kw))
    again = run_daily_job(RetrainConfig.from_workspace(ws, through="2026-02-05", **kw))
    return ws, first, served, second, again


def test_the_first_model_is_installed_because_nothing_else_can_serve(runs):
    _, first, served, _, _ = runs
    assert first["decision"]["promoted"] is True and served["model_name"] in MODELS


def test_later_runs_only_recommend(runs):
    ws, _, served, second, _ = runs
    reg = ModelRegistry(ws.registry_dir)
    assert second["decision"]["promoted"] is False and second["decision"]["action"] == "switch"
    assert reg.champion() == served
    rec = reg.recommendation()
    assert rec["run_id"] == second["run_id"] and rec["status"] == "awaiting_approval"


def test_catch_up_fills_missed_days_then_does_nothing(runs):
    _, first, _, second, again = runs
    assert len(first["sim_days"]) == 1 and len(second["sim_days"]) == 3
    assert again["status"] == "up_to_date"


def test_yesterdays_models_are_checked_on_payments_they_never_saw(runs):
    _, first, _, second, _ = runs
    assert first["day_check"] == []
    assert {c["name"] for c in second["day_check"]} == set(MODELS)
    assert all(c["rows"] == second["new_rows"] and "recall" in c for c in second["day_check"])


def test_yesterday_and_today_are_compared(runs):
    c = runs[3]["comparison"]
    assert (c["yesterday"]["date"], c["today"]["date"]) == ("2026-02-04", "2026-02-05")
    assert c["today"]["payments"] > 0 and "attacks" in c["today"]
    assert c["today"]["hero"]["model_name"] in MODELS and c["yesterday"]["hero"]["model_name"] in MODELS


def test_the_run_reports_who_caught_each_attack_and_saves_a_live_sample(runs):
    ws, _, _, second, _ = runs
    for a in second["threats"]["by_attack"]:
        assert 0 <= a["rules"] <= a["either"] <= a["total"] and a["model"] <= a["either"]
    live = json.loads((ws.data_dir / "live.json").read_text())
    assert live["payments"] and {"score", "action", "flags"} <= set(live["payments"][0])
    assert "attack_type" not in live["payments"][0]      # the answer key stays out of the live view


def test_a_person_approves_the_recommendation(runs, capsys):
    ws, _, _, second, _ = runs
    contest_cli.main(["--registry", str(ws.registry_dir), "--approve", "Asha"])
    reg = ModelRegistry(ws.registry_dir)
    assert reg.champion()["run_id"] == second["run_id"] and "Asha" in reg.champion()["reason"]
    assert reg.recommendation()["status"] == "approved"
    with pytest.raises(RegistryError):
        reg.approve("Asha")
