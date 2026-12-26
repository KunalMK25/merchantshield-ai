"""
Signals of an attack on the payment itself, rather than unusual spending.

The raw columns are optional. A dataset or request without them reads as neutral (all zeros), so older
data and models are unaffected. Like every other feature, a value depends only on the payment being
scored and the same customer's earlier payments.

A copied or altered payment leaves these traces. Someone who only listens in, and changes nothing, does
not leave any: that cannot be detected from payment records.
"""

import numpy as np
import pandas as pd

THREAT_RAW_COLUMNS = [
    "counterparty_id",   # who receives the money
    "initiated_by",      # "payer", or "request" when the other side asked for it
    "payment_ref",       # one-time reference of the payment
    "intent_amount",     # amount and receiver the customer saw at the start
    "intent_receiver",
    "redirect_host",     # page the payment was completed on; empty if none
    "session_device",    # device that opened the payment session
]

THREAT_FEATURE_COLUMNS = [
    "ref_reused", "request_from_new_party", "request_after_payment", "amount_changed_ratio",
    "receiver_changed", "untrusted_redirect", "session_device_changed",
]

# Placeholder names (reserved domains): the pages this demo treats as known payment pages.
TRUSTED_HOSTS = ("checkout.pay.example", "bank-auth.example", "upi-collect.example")
REQUEST_WINDOW_MIN = 10


def add_threat_features(df: pd.DataFrame) -> pd.DataFrame:
    """`df` must be ordered by customer, then time."""
    df = df.copy()
    if not set(THREAT_RAW_COLUMNS) & set(df.columns):
        for c in THREAT_FEATURE_COLUMNS:
            df[c] = 0.0
        return df

    col = lambda name: df[name] if name in df else pd.Series(np.nan, index=df.index, dtype=object)
    cust, ts = df["customer_id"], df["timestamp"]
    ok = df["status"].eq("success")
    party = col("counterparty_id").fillna(df["merchant_id"])

    ref = col("payment_ref")
    ok_with_ref = ok.astype(int).groupby([cust, ref], dropna=False).cumsum() - ok.astype(int)
    df["ref_reused"] = ((ok_with_ref > 0) & ref.notna()).astype(float)

    first_time = df.groupby([cust, party]).cumcount().eq(0)
    new_request = col("initiated_by").eq("request") & first_time
    df["request_from_new_party"] = new_request.astype(float)
    last_ok = ts.where(ok).groupby(cust).ffill().groupby(cust).shift(1)
    gap = (ts - last_ok).dt.total_seconds() / 60
    df["request_after_payment"] = (new_request & gap.le(REQUEST_WINDOW_MIN)).astype(float)

    intent = pd.to_numeric(col("intent_amount"), errors="coerce")
    change = (df["amount"] - intent).abs() / intent.where(intent > 0)
    df["amount_changed_ratio"] = change.fillna(0.0).clip(upper=10.0).astype(float)

    differs = lambda a, b: (a.notna() & a.ne(b)).astype(float)
    df["receiver_changed"] = differs(col("intent_receiver"), party)
    df["session_device_changed"] = differs(col("session_device"), df["device_id"])
    host = col("redirect_host").fillna("")
    df["untrusted_redirect"] = (host.ne("") & ~host.isin(TRUSTED_HOSTS)).astype(float)
    return df
