"""Payment-attack signals, the rules on top of them, and models that use them."""

import numpy as np
import pandas as pd
import pytest

from ml.contest.runner import run_contest
from ml.evaluation.decision_engine import make_decision
from ml.evaluation.explainability import RiskExplainer
from ml.features.build_features import (ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, THREAT_FEATURE_COLUMNS,
                                        build_features, columns_for)
from ml.features.threat_features import TRUSTED_HOSTS
from ml.threats.rules import evaluate_threats

T0 = pd.Timestamp("2026-05-01 10:00")


def txn(i, minutes, **kw):
    row = dict(transaction_id=f"t{i}", customer_id="c1", merchant_id="m1", merchant_category="food",
               timestamp=T0 + pd.Timedelta(minutes=minutes), amount=500.0, device_id="d1", geo_region="r1",
               payment_method="upi", status="success", account_created=pd.Timestamp("2025-01-01"),
               counterparty_id="m1", initiated_by="payer", payment_ref=f"ref{i}", intent_amount=500.0,
               intent_receiver="m1", redirect_host=TRUSTED_HOSTS[0], session_device="d1")
    row.update(kw)
    return row


def last(rows):
    f = build_features(pd.DataFrame(rows))
    return f[f["transaction_id"] == rows[-1]["transaction_id"]].iloc[0]


def fired(row):
    return {c for c in THREAT_FEATURE_COLUMNS if row[c] > 0}


# ------------------------------------------------------------- features

def test_feature_an_ordinary_payment_shows_no_signal():
    assert fired(last([txn(1, 0), txn(2, 60)])) == set()


def test_feature_frames_without_the_new_columns_are_neutral():
    old = pd.DataFrame([txn(1, 0), txn(2, 5)]).drop(columns=[
        "counterparty_id", "initiated_by", "payment_ref", "intent_amount", "intent_receiver", "redirect_host",
        "session_device"])
    assert (build_features(old)[THREAT_FEATURE_COLUMNS].to_numpy() == 0).all()


def test_feature_reused_reference_counts_only_after_a_successful_payment():
    assert last([txn(1, 0), txn(2, 5, payment_ref="ref1")])["ref_reused"] == 1
    # an honest retry after a failure keeps the same reference
    assert last([txn(1, 0, status="failed"), txn(2, 5, payment_ref="ref1")])["ref_reused"] == 0


def test_feature_request_from_someone_new_right_after_a_payment():
    ask = dict(initiated_by="request", counterparty_id="x9", intent_receiver="x9")
    assert fired(last([txn(1, 0), txn(2, 1, **ask)])) == {"request_from_new_party", "request_after_payment"}
    assert fired(last([txn(1, 0), txn(2, 600, **ask)])) == {"request_from_new_party"}
    known = [txn(1, 0, counterparty_id="x9", intent_receiver="x9"), txn(2, 1, **ask)]
    assert fired(last(known)) == set()


def test_feature_details_changed_midway():
    r = last([txn(1, 0), txn(2, 60, amount=1000.0, counterparty_id="x9")])
    assert r["amount_changed_ratio"] == pytest.approx(1.0) and r["receiver_changed"] == 1


def test_feature_redirect_and_device_switch():
    r = last([txn(1, 0), txn(2, 60, redirect_host="pay-verify.example", session_device="d2")])
    assert fired(r) == {"untrusted_redirect", "session_device_changed"}
    assert fired(last([txn(1, 0), txn(2, 60, redirect_host=None)])) == set()


def test_feature_later_payments_never_change_earlier_rows():
    rows = [txn(1, 0), txn(2, 1, initiated_by="request", counterparty_id="x9", intent_receiver="x9")]
    later = rows + [txn(3, 2, payment_ref="ref1"), txn(4, 3, payment_ref="ref2", counterparty_id="x9")]
    a = build_features(pd.DataFrame(rows))[THREAT_FEATURE_COLUMNS]
    b = build_features(pd.DataFrame(later)).head(2)[THREAT_FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- rules

def flags(**kw):
    return evaluate_threats({**{c: 0 for c in THREAT_FEATURE_COLUMNS}, **kw})


@pytest.mark.parametrize("signal,rule,action", [
    (dict(ref_reused=1), "COPIED_PAYMENT", "STEP_UP_VERIFICATION"),
    (dict(request_from_new_party=1, request_after_payment=1), "FAKE_REQUEST", "STEP_UP_VERIFICATION"),
    (dict(receiver_changed=1), "CHANGED_MIDWAY", "BLOCK"),
    (dict(amount_changed_ratio=0.5), "CHANGED_MIDWAY", "STEP_UP_VERIFICATION"),
    (dict(untrusted_redirect=1), "UNSAFE_REDIRECT", "STEP_UP_VERIFICATION"),
    (dict(session_device_changed=1), "DEVICE_SWITCH", "STEP_UP_VERIFICATION"),
])
def test_rule_each_attack_is_named(signal, rule, action):
    r = flags(**signal)
    assert [f["rule_id"] for f in r["flags"]] == [rule] and r["action"] == action
    assert r["flags"][0]["message"]


def test_rule_two_signals_together_recommend_a_block():
    assert flags(ref_reused=1, request_after_payment=1)["action"] == "BLOCK"


def test_rule_a_plain_request_or_a_small_tip_is_not_an_attack():
    r = flags(request_from_new_party=1, amount_changed_ratio=0.1)
    assert r == {"flags": [], "action": None}


def test_rule_raises_the_decision_but_never_lowers_it():
    step = flags(untrusted_redirect=1)
    raised = make_decision("t", 0.01, 100.0, threats=step)
    assert raised.action == "STEP_UP_VERIFICATION" and raised.policy_rule_id == "THREAT_UNSAFE_REDIRECT"
    assert raised.fraud_probability == 0.01
    kept = make_decision("t", 0.95, 100.0, threats=step)
    assert kept.action == "BLOCK" and kept.policy_rule_id == "CRITICAL_BLOCK"
    assert make_decision("t", 0.01, 100.0, threats=flags()).action == "ALLOW"


# ------------------------------------------------------- model columns

def frame(n, seed):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(ALL_FEATURE_COLUMNS))), columns=ALL_FEATURE_COLUMNS)
    df["is_fraud"] = (df["ref_reused"] + rng.normal(scale=.3, size=n) > 1.4).astype(int)
    df["amount"] = rng.uniform(10, 1000, n)
    return df


@pytest.mark.parametrize("columns", [FEATURE_COLUMNS, ALL_FEATURE_COLUMNS])
def test_columns_every_model_scores_and_explains_with_what_it_was_trained_on(columns):
    entries = run_contest(frame(600, 1), frame(300, 2), columns=columns)
    row = frame(5, 3).iloc[0]
    for e in entries:
        assert columns_for(e["model"]) == list(columns), e["name"]
        if e["tree_based"]:
            assert len(RiskExplainer(e["model"]).explain(row)["contributions"]) == len(columns)


def test_build_features_can_be_run_as_a_script_from_anywhere(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "ml" / "features" / "build_features.py"
    done = subprocess.run([sys.executable, "-c", f"import runpy; runpy.run_path({str(script)!r}, run_name='check')"],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
