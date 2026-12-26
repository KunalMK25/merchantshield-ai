"""Signals from the customer's recent past: right values, nothing from the future, and every old model still works."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.contest.runner import run_contest
from ml.contest.selection import pick_threshold
from ml.evaluation.cost_model import CostAssumptions
from ml.evaluation.explainability import RiskExplainer, _TEMPLATES
from ml.features.build_features import ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, WITH_THREATS, build_features, columns_for
from ml.features.history_features import HISTORY_FEATURE_COLUMNS

T0 = pd.Timestamp("2026-01-01 10:00")


def pay(i, hours, cust="c1", **kw):
    return {"transaction_id": f"{cust}_{i}", "customer_id": cust, "merchant_id": "shop", "merchant_category": "home",
            "timestamp": T0 + pd.Timedelta(hours=hours), "amount": 100.0, "device_id": "phone", "geo_region": "r1",
            "payment_method": "upi", "status": "success", "account_created": "2025-01-01", **kw}


def feats(rows):
    return build_features(pd.DataFrame(rows)).set_index("transaction_id")


def test_windows_count_only_this_customers_earlier_payments():
    f = feats([pay(0, 0), pay(1, 30, status="failed"), pay(2, 40), pay(3, 41, device_id="new", geo_region="r9"),
               pay(4, 42), pay(0, 41, cust="c2")])
    last = f.loc["c1_4"]
    assert (last.velocity_24h, last.velocity_72h, last.failed_24h) == (3, 4, 1)
    assert (last.new_device_72h, last.new_region_72h) == (1, 1)
    assert f.loc["c2_0", ["velocity_24h", "velocity_72h", "failed_24h"]].sum() == 0


def test_familiarity_of_device_and_receiver():
    f = feats([pay(0, 0), pay(1, 48, merchant_id="other"), pay(2, 72, device_id="new", merchant_category="person")])
    assert f.loc["c1_1", "device_age_days"] == 2 and f.loc["c1_1", "new_party"] == 1
    assert f.loc["c1_2", "device_age_days"] == 0 and f.loc["c1_2", "device_share"] == pytest.approx(1 / 3)
    assert f.loc["c1_2", ["new_party", "to_person"]].tolist() == [0, 1]


def test_amount_is_judged_against_the_customers_own_past():
    f = feats([pay(i, i * 24, amount=a) for i, a in enumerate([100, 110, 90, 105, 5000, 2])])
    assert abs(f.loc["c1_3", "log_amount_z"]) < 1 < 5 < f.loc["c1_4", "log_amount_z"]
    assert f.loc["c1_5", "log_amount_z"] < 0


def test_later_payments_change_nothing():
    rng = np.random.default_rng(0)
    rows = [pay(i, float(h), cust=f"c{i % 3}", amount=float(rng.uniform(10, 900)), device_id=str(rng.choice(["a", "b"])),
                status=str(rng.choice(["success", "failed"]))) for i, h in enumerate(np.sort(rng.uniform(0, 300, 90)))]
    early, full = feats(rows[:50]), feats(rows)
    pd.testing.assert_frame_equal(early[HISTORY_FEATURE_COLUMNS], full.loc[early.index, HISTORY_FEATURE_COLUMNS])


@pytest.mark.parametrize("columns", [FEATURE_COLUMNS, WITH_THREATS, ALL_FEATURE_COLUMNS])
def test_saved_models_of_every_generation_get_their_own_columns(columns):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(500, len(columns))), columns=columns).assign(amount=100.0)
    df["is_fraud"] = (df["account_age_days"] > 1.2).astype(int)
    for e in run_contest(df[:350], df[350:], objective="f1", columns=columns):
        buf = io.BytesIO()
        joblib.dump(e["model"], buf)
        buf.seek(0)
        assert columns_for(joblib.load(buf)) == list(columns), e["name"]


def test_f1_objective_prefers_fewer_false_alarms():
    y = np.array([1] * 10 + [0] * 90)
    prob = np.r_[np.full(9, .9), .1, np.full(20, .12), np.full(70, .01)]
    amounts = np.full(100, 100_000.0)
    by_cost, _ = pick_threshold(y, prob, amounts, CostAssumptions())
    by_f1, m = pick_threshold(y, prob, amounts, CostAssumptions(), objective="f1")
    assert by_cost < .12 < by_f1 and m["precision"] == 1.0 and m["recall_constraint_met"]


def test_every_signal_has_a_sentence_and_bulk_reasons_match_single_ones():
    assert set(ALL_FEATURE_COLUMNS) <= set(_TEMPLATES)
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(400, len(ALL_FEATURE_COLUMNS))), columns=ALL_FEATURE_COLUMNS)
    df["is_fraud"] = (df["burst_ratio"] > 1).astype(int)
    model = run_contest(df[:300], df[300:], names=["lightgbm"], objective="f1", columns=ALL_FEATURE_COLUMNS)[0]["model"]
    ex = RiskExplainer(model)
    bulk, _ = ex.shap_matrix(df.iloc[300:303][ALL_FEATURE_COLUMNS])
    one = {c["feature"]: c["shap_value"] for c in ex.explain(df.iloc[301])["contributions"]}
    assert np.allclose(bulk[1], [one[c] for c in ALL_FEATURE_COLUMNS])
