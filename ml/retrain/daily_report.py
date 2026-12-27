"""What the daily job says about a day: yesterday against today, who caught which attack, and a full record of
every payment for the live view."""

import json
import re
from pathlib import Path

import pandas as pd

from ml.contest.selection import evaluate_at
from ml.evaluation.decision_engine import make_decision
from ml.evaluation.explainability import RiskExplainer, humanize_contribution
from ml.features.build_features import columns_for
from ml.features.threat_features import THREAT_FEATURE_COLUMNS
from ml.threats.rules import RULES, evaluate_threats

TOP_REASONS = 6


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


def _reasons(columns, values, effects) -> list:
    """The strongest reasons behind one score: a plain fact, its direction, and its share of the whole push."""
    order = sorted(range(len(columns)), key=lambda i: -abs(effects[i]))[:TOP_REASONS]
    total = float(sum(abs(e) for e in effects)) or 1.0
    out = []
    for i in order:
        text = humanize_contribution({"feature": columns[i], "value": float(values[i]), "shap_value": float(effects[i])})
        fact = re.sub(r",? (which )?(increased|decreased) risk$", "", text)
        out.append({"text": fact, "raises": bool(effects[i] > 0), "share": round(abs(float(effects[i])) / total, 3)})
    return out


def _against_usual(r) -> list:
    """How this payment compares with the customer's own past."""
    if not r.prior_txn_count:
        return []
    pace = r.velocity_24h / r.burst_ratio - 0.5 if r.burst_ratio else None    # burst_ratio = last day / (pace + 0.5)
    usual = float(r.amount) / r.amount_vs_avg_ratio if r.amount_vs_avg_ratio else 0.0
    return [
        {"what": "Amount", "usual": round(usual, 2), "now": float(r.amount), "money": True,
         "odd": bool(r.prior_txn_count >= 3 and abs(r.log_amount_z) > 2)},
        {"what": "Device", "usual": "a known device", "now": "never seen before" if r.new_device_flag else "a known device",
         "odd": bool(r.new_device_flag)},
        {"what": "Region", "usual": "a known region", "now": "never seen before" if r.new_geo_flag else "a known region",
         "odd": bool(r.new_geo_flag)},
        {"what": "Receiver", "usual": None, "now": "first payment to them" if r.new_party else "paid before", "odd": False},
        {"what": "Payments in the last 24 hours", "usual": None if pace is None else f"about {max(pace, 0):.1f} a day",
         "now": f"{int(r.velocity_24h)} before this one", "odd": bool(r.burst_ratio > 4)},
        {"what": "Failed in the last 24 hours", "usual": None, "now": str(int(r.failed_24h)), "odd": bool(r.failed_24h >= 3)},
    ]


def _none_if_nan(v):
    return None if v is None or v != v else v


def write_day(data_dir: Path, feats, model, probability, results, champion, date, alerts=None):
    """
    Every payment of the day: a light list for the live view (live.json) and a full record of each one
    (day_details.json). `alerts` maps a customer to that day's account alert. The attack label is left out,
    since in real use nobody has it.
    """
    alerts = alerts or {}
    columns = columns_for(model)
    X = feats[columns].astype(float)
    effects, _ = RiskExplainer(model).shap_matrix(X)
    f = feats.assign(_p=probability, _r=results, _i=range(len(feats))).sort_values("timestamp", kind="stable")
    probs, threats, positions, values = f["_p"].to_numpy(), f["_r"].tolist(), f["_i"].to_numpy(), X.to_numpy()
    payments, details = [], {}
    for n, r in enumerate(f.itertuples()):
        found = {x["rule_id"] for x in threats[n]["flags"]}
        d = make_decision(r.transaction_id, float(probs[n]), float(r.amount), decision_threshold=champion["threshold"],
                          threats=threats[n])
        alert = alerts.get(r.customer_id)
        payments.append({"id": r.transaction_id, "time": str(r.timestamp), "customer": r.customer_id, "to": r.merchant_id,
                         "category": r.merchant_category, "method": r.payment_method, "amount": float(r.amount),
                         "score": d.risk_score, "action": d.action, "flags": [x["rule_id"] for x in d.threat_flags],
                         "alert": alert["severity"] if alert else None})
        details[r.transaction_id] = {
            **payments[-1],
            "checks": [{"id": rid, "name": name, "message": message, "found": rid in found} for rid, name, _, message in RULES],
            "usual": _against_usual(r), "earlier_payments": int(r.prior_txn_count),
            "reasons": _reasons(columns, values[positions[n]], effects[positions[n]]),
            "alert": alert and {"severity": alert["severity"], "payments": alert["n_txns"], "total": alert["total_amount"],
                                "signals": [{"label": s["label"], "detail": s["detail"]} for s in alert["signals"]]},
            "session": {"started_on": _none_if_nan(getattr(r, "session_device", None)), "finished_on": r.device_id,
                        "first_amount": _none_if_nan(getattr(r, "intent_amount", None)),
                        "first_receiver": _none_if_nan(getattr(r, "intent_receiver", None)),
                        "page": _none_if_nan(getattr(r, "redirect_host", None)),
                        "asked_by": _none_if_nan(getattr(r, "initiated_by", None)),
                        "reference": _none_if_nan(getattr(r, "payment_ref", None))},
            "record": {"model": champion["model_name"], "threshold": champion["threshold"],
                       "probability": d.fraud_probability, "rule": d.policy_rule_id,
                       "region": r.geo_region, "status": r.status},
        }
    head = {"date": str(date), "total_payments": len(feats), "model": champion["model_name"], "threshold": champion["threshold"]}
    for name, body in (("day_details.json", details), ("live.json", {**head, "payments": payments})):
        path = Path(data_dir) / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body))
        tmp.replace(path)
