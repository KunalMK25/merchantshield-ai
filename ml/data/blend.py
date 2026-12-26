"""
Blended daily generator.

Spending and timing come from three public datasets, measured once and saved in blend_profile.json:

  sparkov    how often card customers pay, what they buy, how their amounts vary, when fraud happens
  tabformer  the same for a second kind of customer, with a clear day/night rhythm and failed payments
  paysim     size and timing of person-to-person transfers (its accounts appear once, so it says
             nothing about a customer's habits)

All three are themselves simulated by their authors; none is a bank's real data. They use different
currencies, so only shapes are taken (an amount relative to the customer's usual amount) and rescaled to
rupees. Devices, regions, references and payment sessions are in none of them and are simulated here.

Five attacks on the payment itself are added and labelled in `attack_type`, which is an answer key for
measuring detection and never a feature. Some attacks hide their traces, and some honest payments look
suspicious (a friend splitting a bill, a retry, a tip), so detection is not perfect by construction.

    python -m ml.data.blend --measure      rebuild the profile from the prepared public workspaces
    python -m ml.data.blend --prepare      create the workspace the nightly job extends
"""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.daily_batch import (EPISODE_DAYS, EPISODE_RATE, PATTERN_P, PATTERNS, RAW_COLUMNS, DriftConfig)
from ml.datasets.workspace import Workspace
from ml.features.threat_features import THREAT_RAW_COLUMNS, TRUSTED_HOSTS

PROFILE_PATH = Path(__file__).with_name("blend_profile.json")
BLEND_COLUMNS = RAW_COLUMNS[:-1] + THREAT_RAW_COLUMNS + ["attack_type", "is_fraud"]
ATTACKS = ["copied_payment", "fake_request", "changed_midway", "unsafe_redirect", "device_switch"]

TYPICAL_AMOUNT = 620.0      # rupees; the median payment of the project's original data
PAYMENTS_PER_DAY = 1.6      # average per customer, also as in the original data
ATTACK_RATE = 0.004         # attacks per honest payment
TRANSFER_SHARE = 0.20       # payments that go to a person rather than a shop
REGIONS = [f"region_{i:02d}" for i in range(1, 21)]
FAKE_HOSTS = ["pay-verify.example", "secure-refund.example", "kyc-update.example"]
SMALL_SHOP_HOSTS = ["orders.corner-shop.example", "pay.local-books.example"]   # honest but unknown
QUANTILES = np.linspace(0, 1, 41)


# --------------------------------------------------------------- measuring

def _shares(values, n):
    return [round(float(v), 5) for v in values.value_counts(normalize=True).reindex(range(n), fill_value=0)]


def _quantiles(values, lo=0.0, hi=1.0):
    return [round(float(v), 4) for v in np.quantile(values, lo + (hi - lo) * QUANTILES)]


def measure_profile(workspace_root=None) -> dict:
    kw = {"root": workspace_root} if workspace_root else {}
    sources = {}
    for name in ("sparkov", "tabformer"):
        df = pd.read_csv(Workspace(name, **kw).raw_path, parse_dates=["timestamp"],
                         usecols=["customer_id", "merchant_category", "timestamp", "amount", "status", "is_fraud"])
        legit = df[df["is_fraud"] == 0]
        g = legit.groupby("customer_id")
        days = (g["timestamp"].max() - g["timestamp"].min()).dt.days + 1
        keep = days.index[(days >= 60) & (g.size() >= 30)]
        median = g["amount"].median().loc[keep]
        rate = (g.size() / days).loc[keep]
        spread = np.log(legit["amount"].clip(lower=0.5)).groupby(legit["customer_id"]).std().loc[keep]
        fraud = df[(df["is_fraud"] == 1) & df["customer_id"].isin(keep)]
        sources[name] = {
            "customers": int(len(keep)), "payments": int(len(legit)),
            "hours": _shares(legit["timestamp"].dt.hour, 24), "weekdays": _shares(legit["timestamp"].dt.dayofweek, 7),
            "rate": _quantiles(rate / rate.mean(), .02, .98), "customer_amount": _quantiles(median / median.median(), .02, .98),
            "spread": _quantiles(spread, .02, .98), "failed": round(float((legit["status"] == "failed").mean()), 4),
            "fraud_hours": _shares(fraud["timestamp"].dt.hour, 24),
            "fraud_ratio": _quantiles(fraud["amount"] / fraud["customer_id"].map(median), .05, .95),
        }
        if name == "sparkov":
            sources[name]["categories"] = legit["merchant_category"].value_counts(normalize=True).round(4).to_dict()
    df = pd.read_csv(Workspace("paysim", **kw).raw_path, parse_dates=["timestamp"],
                     usecols=["merchant_category", "timestamp", "amount", "is_fraud"])
    t = df[(df["is_fraud"] == 0) & (df["merchant_category"] == "TRANSFER")]
    sources["paysim"] = {"payments": int(len(t)), "hours": _shares(t["timestamp"].dt.hour, 24),
                         "amount_ratio": _quantiles(t["amount"] / t["amount"].median(), .05, .95)}
    return {"sources": sources}


def load_profile() -> dict:
    return json.loads(PROFILE_PATH.read_text())


# -------------------------------------------------------------- population

def _draw(rng, quantiles, n):
    return np.interp(rng.random(n), QUANTILES, quantiles)


def _device(rng):
    return f"dev_{int(rng.integers(0, 16 ** 10)):010x}"


def make_population(profile, day0, seed=42, n_customers=2200, n_merchants=300) -> dict:
    """Customers and shops. Depends only on its arguments, so it never has to be stored."""
    rng = np.random.default_rng([seed, 1_000_003])
    src, day0 = profile["sources"], pd.Timestamp(day0)
    cats = list(src["sparkov"]["categories"])
    p = np.array([src["sparkov"]["categories"][c] for c in cats])
    shops = [{"merchant_id": f"shop_{i:04d}", "category": c}
             for i, c in enumerate(rng.choice(cats, size=n_merchants, p=p / p.sum()))]

    kinds = rng.choice(["sparkov", "tabformer"], size=n_customers)
    customers = []
    for i, kind in enumerate(kinds):
        s = src[kind]
        rate, amount, spread = (float(_draw(rng, s[k], 1)[0]) for k in ("rate", "customer_amount", "spread"))
        age = int(rng.integers(-40, 30)) if rng.random() < 0.06 else int(rng.integers(30, 1500))
        home = int(rng.integers(0, len(REGIONS)))
        customers.append({
            "customer_id": f"cust_{i:05d}", "kind": str(kind),
            "rate": float(np.clip(rate * PAYMENTS_PER_DAY, 0.05, 8)),
            "amount": float(np.clip(amount, 0.2, 5) * TYPICAL_AMOUNT), "spread": float(np.clip(spread, 0.2, 1.2)),
            "created": day0 - timedelta(days=age), "home": REGIONS[home],
            "devices": [_device(rng) for _ in range(1 + int(rng.random() < 0.35))],
            "travels": bool(rng.random() < 0.25),
            "shops": [int(x) for x in rng.integers(0, n_merchants, int(rng.integers(6, 16)))],
            "contacts": [f"person_{int(x):05d}" for x in rng.integers(0, 40_000, int(rng.integers(3, 9)))],
        })
    return {"customers": customers, "shops": shops, "seed": seed}


def blend_state(day0) -> dict:
    return {"day0": pd.Timestamp(day0).isoformat(), "next_day": 0, "txn_counter": 0, "episodes": {}}


# --------------------------------------------------------------- one day

def _new_person(rng):
    return f"person_{int(rng.integers(50_000, 10 ** 7)):07d}"


def _new_ref(rng):
    return f"ref_{int(rng.integers(0, 16 ** 12)):012x}"


def _follow_up(rng, base, kind):
    """A second payment soon after a real one: a copy of it, or a request from someone new."""
    row = dict(base, status="success", is_fraud=1, attack_type=kind)
    row["timestamp"] = base["timestamp"] + timedelta(seconds=int(np.clip(rng.lognormal(5.0, 0.9), 15, 3000)))
    keeps_stolen_ref = rng.random() < (0.85 if kind == "copied_payment" else 0.30)
    if not keeps_stolen_ref:
        row["payment_ref"] = _new_ref(rng)
    if kind == "fake_request" or rng.random() < 0.5:
        row["counterparty_id"] = row["intent_receiver"] = _new_person(rng)
        row["merchant_category"] = "person"
    if kind == "fake_request":
        row["initiated_by"], row["redirect_host"] = "request", None
        row["amount"] = round(base["amount"] * float(rng.uniform(0.5, 3)), 2)
    elif rng.random() < 0.5:
        row["device_id"] = _device(rng)
    row["intent_amount"], row["session_device"] = row["amount"], row["device_id"]
    row["merchant_id"] = row["counterparty_id"]
    return row


def _tamper(rng, row, kind, cust):
    """An attack inside the payment itself."""
    row.update(is_fraud=1, attack_type=kind, status="success")
    if kind == "changed_midway":
        if rng.random() < 0.75:
            row["counterparty_id"] = row["merchant_id"] = _new_person(rng)
        if rng.random() < 0.65:
            row["amount"] = round(row["amount"] * float(rng.uniform(1.15, 5)), 2)
    elif kind == "unsafe_redirect":
        if rng.random() < 0.9:
            row["redirect_host"] = str(rng.choice(FAKE_HOSTS))
        if rng.random() < 0.4:
            row["amount"] = round(row["amount"] * float(rng.uniform(1.05, 4)), 2)
    else:
        row["device_id"] = _device(rng)
        if rng.random() < 0.12:
            row["session_device"] = row["device_id"]           # the whole session was taken over
        if rng.random() < 0.6:
            row["geo_region"] = str(rng.choice([r for r in REGIONS if r != cust["home"]]))
    return row


def _look_alike(rng, row, cust):
    """Honest payments that resemble an attack."""
    u = rng.random()
    if u < 0.010:                                              # a tip or delivery fee
        row["amount"] = round(row["amount"] * float(rng.uniform(1.02, 1.18)), 2)
    elif u < 0.012:                                            # weighed goods, final bill differs
        row["amount"] = round(row["amount"] * float(rng.uniform(1.2, 1.6)), 2)
    elif u < 0.016 and row["redirect_host"]:                   # a small shop's own page
        row["redirect_host"] = str(rng.choice(SMALL_SHOP_HOSTS))
    elif u < 0.021 and len(cust["devices"]) > 1:               # started on the phone, finished on the laptop
        row["session_device"] = next(d for d in cust["devices"] if d != row["device_id"])
    return row


def simulate_blend_day(pop, profile, day_index: int, state: dict, seed: int = 42, drift: DriftConfig = None):
    """One day in the blend schema and the new state. The input state is not changed."""
    drift = drift or DriftConfig()
    rng = np.random.default_rng([seed, 7, day_index])
    src = profile["sources"]
    day = pd.Timestamp(state["day0"]) + timedelta(days=day_index)
    episodes = {k: dict(v) for k, v in state["episodes"].items()}
    rows = []

    def clock(weights):
        return day + timedelta(seconds=int(rng.choice(24, p=weights)) * 3600 + int(rng.integers(0, 3600)))

    norm = lambda w: np.array(w) / np.sum(w)
    hours = {k: norm(s["hours"]) for k, s in src.items()}
    fraud_hours = {k: norm(src[k]["fraud_hours"]) for k in ("sparkov", "tabformer")}

    for c in pop["customers"]:
        if day < c["created"]:
            continue
        cid, s = c["customer_id"], src[c["kind"]]
        ep = episodes.get(cid)
        if ep and day_index > ep["onset_day"] + EPISODE_DAYS:
            del episodes[cid]
            ep = None
        if ep is None and rng.random() < EPISODE_RATE * drift.fraud_rate_multiplier:
            ep = episodes[cid] = {"onset_day": day_index, "pattern": str(rng.choice(PATTERNS, p=PATTERN_P)),
                                  "peak_intensity": float(rng.uniform(0.5, 1.0))}

        def payment(fraud=None):
            person = fraud is None and rng.random() < TRANSFER_SHARE
            if person:
                to = str(rng.choice(c["contacts"])) if rng.random() < 0.88 else _new_person(rng)
                amount = c["amount"] * float(np.clip(_draw(rng, src["paysim"]["amount_ratio"], 1)[0], 0.05, 6))
                method, category, when = "upi", "person", clock(hours["paysim"])
            else:
                shop = pop["shops"][int(rng.choice(c["shops"])) if rng.random() < 0.75
                                    else int(rng.integers(0, len(pop["shops"])))]
                to, category = shop["merchant_id"], shop["category"]
                amount = c["amount"] * float(np.exp(c["spread"] * np.clip(rng.normal(), -3, 3)))
                method = str(rng.choice(["card", "upi", "netbanking", "wallet"], p=[.5, .35, .1, .05]))
                when = clock(hours[c["kind"]])
            device, geo, status = c["devices"][0], c["home"], "success"
            if len(c["devices"]) > 1 and rng.random() < 0.10 * drift.new_device_multiplier:
                device = c["devices"][1]
            elif rng.random() < 0.002 * drift.new_device_multiplier:
                device = _device(rng)                          # a new phone
            if c["travels"] and rng.random() < 0.03 * drift.new_device_multiplier:
                geo = str(rng.choice(REGIONS))
            if rng.random() < max(s["failed"], 0.03):
                status = "failed"

            if fraud:
                when = clock(fraud_hours[c["kind"]])
                strange = rng.random() < 0.8 * ep["peak_intensity"] * np.exp(-0.4 * (day_index - ep["onset_day"])) + 0.15
                if fraud in ("takeover_burst", "synthetic_new_account"):
                    amount = c["amount"] * max(float(_draw(rng, s["fraud_ratio"], 1)[0]), 1.0)
                    if strange:
                        device, geo = _device(rng), str(rng.choice([r for r in REGIONS if r != c["home"]]))
                elif fraud == "card_testing":
                    amount, status = rng.uniform(1, 50), "failed" if rng.random() < 0.75 else "success"
            amount = round(max(float(amount) * drift.amount_scale, 1.0), 2)
            online = method != "wallet" and category != "person" and rng.random() < 0.5
            return {
                "customer_id": cid, "merchant_id": to, "merchant_category": category, "timestamp": when,
                "amount": amount, "device_id": device, "geo_region": geo, "payment_method": method, "status": status,
                "account_created": c["created"].strftime("%Y-%m-%d"), "counterparty_id": to,
                "initiated_by": "request" if person and rng.random() < 0.25 else "payer", "payment_ref": _new_ref(rng),
                "intent_amount": amount, "intent_receiver": to,
                "redirect_host": str(rng.choice(TRUSTED_HOSTS)) if online else None, "session_device": device,
                "attack_type": None, "is_fraud": int(bool(fraud)),
            }

        weekday = s["weekdays"][day.dayofweek] * 7
        for _ in range(int(rng.poisson(c["rate"] * weekday))):
            row = _look_alike(rng, payment(), c)
            u = rng.random()
            if row["status"] == "failed" and u < 0.5:          # an honest retry keeps the reference
                rows.append(dict(row, status="success", timestamp=row["timestamp"] + timedelta(seconds=int(rng.integers(20, 240)))))
            elif row["status"] == "success" and u < ATTACK_RATE * drift.fraud_rate_multiplier:
                kind = str(rng.choice(ATTACKS))
                if kind in ("copied_payment", "fake_request"):
                    rows.append(_follow_up(rng, row, kind))
                else:
                    row = _tamper(rng, row, kind, c)
            elif u > 0.999:                                    # double tap: charged twice by mistake
                rows.append(dict(row, timestamp=row["timestamp"] + timedelta(seconds=int(rng.integers(2, 20)))))
            elif u > 0.996:                                    # a new friend asks to split the bill
                friend = _new_person(rng)
                share = round(row["amount"] * float(rng.uniform(0.3, 0.6)) + 1, 2)
                rows.append(dict(row, timestamp=row["timestamp"] + timedelta(minutes=int(rng.integers(2, 40))),
                                 merchant_id=friend, counterparty_id=friend, intent_receiver=friend, amount=share,
                                 intent_amount=share, merchant_category="person", payment_method="upi",
                                 initiated_by="request", payment_ref=_new_ref(rng), redirect_host=None))
            rows.append(row)

        if ep:
            extra = {"takeover_burst": (4, 9), "card_testing": (6, 14)}.get(ep["pattern"], (1, 2))
            rows += [payment(ep["pattern"]) for _ in range(int(rng.integers(*extra)))]

    df = pd.DataFrame(rows, columns=[c for c in BLEND_COLUMNS if c != "transaction_id"])
    df["timestamp"] = df["timestamp"].clip(upper=day + timedelta(seconds=86_399))
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = state["txn_counter"]
    df["transaction_id"] = [f"txn_{n + i:07d}" for i in range(1, len(df) + 1)]
    return df[BLEND_COLUMNS], {**state, "next_day": day_index + 1, "txn_counter": n + len(df), "episodes": episodes}


# ------------------------------------------------------------- workspace

def prepare_workspace(ws: Workspace, end=None, days: int = 60, n_customers: int = 2200, seed: int = 42) -> dict:
    """Write the starting history, ending on `end` (default: two days ago, so tonight's run has a day to add)."""
    if ws.exists():
        raise FileExistsError(f"{ws.path} already holds a history; remove it first to start again.")
    end = pd.Timestamp(end or date.today() - timedelta(days=2)).normalize()
    day0 = (end - timedelta(days=days - 1)).date().isoformat()
    profile = load_profile()
    pop, state, frames = make_population(profile, day0, seed, n_customers), blend_state(day0), []
    for d in range(days):
        df, state = simulate_blend_day(pop, profile, d, state, seed=seed)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    ws.data_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(ws.raw_path, index=False)
    (ws.data_dir / "state.json").write_text(json.dumps(state))
    config = {"dataset": "blend", "generator": "blend", "currency": "INR", "rows": len(raw), "day0": day0, "seed": seed,
              "n_customers": n_customers, "objective": "f1", "auto_serve": True, "fp_cost": 50.0, "fn_cost_fraction": 0.5,
              "sources": {k: v["payments"] for k, v in profile["sources"].items()}}
    ws.config_path.write_text(json.dumps(config, indent=2))
    return config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    args = ap.parse_args(argv)
    if args.measure:
        PROFILE_PATH.write_text(json.dumps(measure_profile(), indent=1))
        print(f"Wrote {PROFILE_PATH}")
    if args.prepare:
        print(json.dumps(prepare_workspace(Workspace("blend")), indent=2))
    if not (args.measure or args.prepare):
        ap.print_help()


if __name__ == "__main__":
    main()
