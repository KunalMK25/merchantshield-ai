"""What the daily job says about a day: yesterday against today, who caught which attack, and a live sample."""

import json
from pathlib import Path

import pandas as pd

from ml.contest.selection import evaluate_at
from ml.evaluation.decision_engine import make_decision
from ml.features.build_features import columns_for
from ml.features.threat_features import THREAT_FEATURE_COLUMNS
from ml.threats.rules import evaluate_threats

LIVE_ORDINARY = 260     # ordinary payments kept for the live view, next to every suspicious one
LIVE_SUSPICIOUS = 80


def score(model, feats):
    return model.predict_proba(feats[columns_for(model)])[:, 1]


def threat_results(feats) -> list:
    """Rule results per row; only rows showing some signal need evaluating."""
    hit = (feats[THREAT_FEATURE_COLUMNS] > 0).any(axis=1).to_numpy()
    rows = feats[THREAT_FEATURE_COLUMNS].to_dict("records")
    return [evaluate_threats(r) if h else {"flags": [], "action": None} for r, h in zip(rows, hit)]


def day_check(registry, new_feats, cost) -> list:
    """The previous run's models on the new payments, which none of them has seen in any form."""
    runs = registry.runs_in_order()
    if not runs:
        return []
    last, out = runs[-1], []
    for c in last["candidates"]:
        model = registry.load_model(last["run_id"], c["name"])
        m = evaluate_at(new_feats["is_fraud"], score(model, new_feats), new_feats["amount"], cost, c["val"]["threshold"])
        out.append({"name": c["name"], "run_id": last["run_id"], "rows": len(new_feats),
                    "fraud": int(new_feats["is_fraud"].sum()), **m})
    return sorted(out, key=lambda r: r["cost"])


def day_stats(rows: pd.DataFrame, date) -> dict:
    kinds = rows["attack_type"].value_counts().to_dict() if "attack_type" in rows else {}
    return {"date": str(date), "payments": len(rows), "amount": float(rows["amount"].sum()),
            "median_amount": float(rows["amount"].median()) if len(rows) else None,
            "failed": int((rows["status"] == "failed").sum()), "fraud": int(rows["is_fraud"].sum()),
            "attacks": {k: int(v) for k, v in sorted(kinds.items())}}


def two_days(raw: pd.DataFrame, today, yesterdays_hero, todays_hero) -> dict:
    dates = pd.to_datetime(raw["timestamp"]).dt.date
    yesterday = max((d for d in dates.unique() if d < today), default=None)
    side = lambda d, hero: {**day_stats(raw[dates == d], d), "hero": hero}
    return {"yesterday": side(yesterday, yesterdays_hero) if yesterday else None, "today": side(today, todays_hero)}


def threat_report(feats, probability, threshold, results) -> dict:
    """Attacks caught by the rules, by the model, or by either, and honest payments the rules questioned."""
    by_rule = pd.Series([bool(r["flags"]) for r in results], index=feats.index)
    by_model = pd.Series(probability >= threshold, index=feats.index)
    kind = feats["attack_type"] if "attack_type" in feats else pd.Series(None, index=feats.index)
    rows = [{"attack": k, "total": int(m.sum()), "rules": int(by_rule[m].sum()), "model": int(by_model[m].sum()),
             "either": int((by_rule | by_model)[m].sum())}
            for k in sorted(kind.dropna().unique()) for m in [kind == k]]
    honest = feats["is_fraud"] == 0
    return {"by_attack": rows, "honest_payments": int(honest.sum()), "honest_questioned_by_rules": int(by_rule[honest].sum()),
            "honest_flagged_by_model": int(by_model[honest].sum())}


def write_live(path: Path, feats, probability, results, champion, date):
    """A sample of the day for the live view, in time order. The attack label is deliberately left out."""
    f = feats.assign(_p=probability, _r=results)
    suspicious = f[(f["_p"] >= champion["threshold"]) | f["_r"].map(lambda r: bool(r["flags"]))]
    ordinary = f.drop(suspicious.index)
    pick = pd.concat([suspicious.sample(min(len(suspicious), LIVE_SUSPICIOUS), random_state=0),
                      ordinary.sample(min(len(ordinary), LIVE_ORDINARY), random_state=0)]).sort_values("timestamp")
    payments = []
    for r in pick.itertuples():
        d = make_decision(r.transaction_id, float(pick.at[r.Index, "_p"]), float(r.amount),
                          decision_threshold=champion["threshold"], threats=pick.at[r.Index, "_r"])
        payments.append({"id": r.transaction_id, "time": str(r.timestamp), "customer": r.customer_id, "to": r.merchant_id,
                         "category": r.merchant_category, "method": r.payment_method, "amount": float(r.amount),
                         "score": d.risk_score, "level": d.risk_category, "action": d.action,
                         "flags": [x["name"] for x in d.threat_flags], "reason": d.policy_reason})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"date": str(date), "total_payments": len(feats), "model": champion["model_name"],
                               "payments": payments}))
    tmp.replace(path)
