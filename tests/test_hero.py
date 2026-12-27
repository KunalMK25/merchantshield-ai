"""The daily hero: recommended by the system, switched only by a person. Plus the midnight catch-up."""

import json

import pandas as pd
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
    kw = dict(models=MODELS, val_days=6, test_days=5, objective="cost", auto_serve=False)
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


def test_the_blend_hero_scores_payments_at_once_and_every_payment_has_a_record(tmp_path):
    ws = Workspace("blend", root=tmp_path)
    prepare_workspace(ws, end="2026-02-01", days=24, n_customers=260)
    kw = dict(models=MODELS, val_days=6, test_days=5)
    run_daily_job(RetrainConfig.from_workspace(ws, through="2026-02-02", **kw))
    report = run_daily_job(RetrainConfig.from_workspace(ws, through="2026-02-04", **kw))
    reg = ModelRegistry(ws.registry_dir)
    hero, serving = reg.recommendation(), reg.champion()
    assert hero["status"] == "serving"
    assert (hero["run_id"], hero["model_name"], hero["threshold"]) == (serving["run_id"], serving["model_name"], serving["threshold"])

    live = json.loads((ws.data_dir / "live.json").read_text())
    details = json.loads((ws.data_dir / "day_details.json").read_text())
    assert live["date"] == "2026-02-04" and live["model"] == serving["model_name"]
    assert live["total_payments"] == len(live["payments"]) == len(details) == report["comparison"]["today"]["payments"]
    assert [p["time"] for p in live["payments"]] == sorted(p["time"] for p in live["payments"])
    for p in live["payments"]:
        d = details[p["id"]]
        assert len(d["checks"]) == 5 and len(d["reasons"]) == 6 and d["record"]["model"] == serving["model_name"]
        assert {c["id"] for c in d["checks"] if c["found"]} == set(p["flags"])
        assert "attack_type" not in d and "is_fraud" not in d


def test_a_better_hero_replaces_the_serving_one(tmp_path):
    import numpy as np
    from ml.contest.runner import run_contest
    from ml.evaluation.cost_model import CostAssumptions
    from ml.features.build_features import FEATURE_COLUMNS
    from ml.registry.store import recommend_hero

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(1500, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS).assign(amount=100.0)
    df["is_fraud"] = (df["amount_zscore"] + 0.3 * rng.normal(size=1500) > 1.3).astype(int)
    train, val = df[:1000], df[1000:]
    contest = lambda t, name: run_contest(t, val, names=[name], objective="f1")
    noisy = train.assign(is_fraud=np.where(rng.random(1000) < 0.15, 1 - train["is_fraud"], train["is_fraud"]))
    reg, kw = ModelRegistry(tmp_path), dict(cost=CostAssumptions(), objective="f1", auto_serve=True, min_recall=0.0)
    recommend_hero(reg, reg.register_run(contest(noisy[:150], "random_forest")), val, **kw)
    assert reg.champion()["model_name"] == "random_forest"
    out = recommend_hero(reg, reg.register_run(contest(train, "catboost")), val, **kw)
    assert out["action"] == "switch" and out["promoted"] and reg.champion()["model_name"] == "catboost"
    assert reg.rollback()["model_name"] == "random_forest"


@pytest.mark.parametrize("name", ["random_forest", "lightgbm", "xgboost", "catboost"])
def test_the_day_is_saved_whichever_model_wins(tmp_path, name):
    # The models return different number types, and XGBoost's is one that JSON rejects
    from ml.contest.runner import run_contest
    from ml.features.build_features import build_features
    from ml.retrain.daily_report import score, threat_results, write_day

    ws = Workspace("blend", root=tmp_path)
    prepare_workspace(ws, end="2026-02-01", days=20, n_customers=200)
    feats = build_features(pd.read_csv(ws.raw_path)).sort_values("timestamp")
    train, val, day = feats[:-1200], feats[-1200:-300], feats[-300:]
    reg = ModelRegistry(ws.registry_dir)
    model = reg.load_model(reg.register_run(run_contest(train, val, names=[name])), name)
    write_day(tmp_path, day, model, score(model, day), threat_results(day),
              {"model_name": name, "threshold": 0.4}, "2026-02-01")
    assert len(json.loads((tmp_path / "live.json").read_text())["payments"]) == 300
    assert len(json.loads((tmp_path / "day_details.json").read_text())) == 300
