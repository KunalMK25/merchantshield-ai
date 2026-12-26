"""
Signals from the customer's own recent past: sudden bursts, how familiar the device, region and receiver
are, and how far the amount is from what this customer normally pays.

A stolen account rarely shows itself in one payment. It shows in several payments that do not look like the
customer, so these signals look back over days. As everywhere else, a value uses only the payment being
scored and the same customer's earlier payments.
"""

import numpy as np
import pandas as pd

HISTORY_FEATURE_COLUMNS = [
    "velocity_24h", "velocity_72h", "burst_ratio", "new_device_72h", "new_region_72h", "failed_24h",
    "tiny_24h", "log_amount_z", "device_age_days", "device_share", "region_share", "new_party", "to_person",
]

SMALL_FOR_CUSTOMER = -2.0   # log-amount this far under the customer's average counts as a tiny test payment


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """`df` must be ordered by customer, then time, and already hold new_device_flag and new_geo_flag."""
    df = df.copy()
    n = len(df)
    here = np.arange(n)
    codes = pd.factorize(df["customer_id"])[0]
    first = np.maximum.accumulate(np.where(np.r_[True, codes[1:] != codes[:-1]], here, 0)) if n else here
    earlier = here - first
    ts = df["timestamp"].values.astype("datetime64[s]").astype(np.int64)
    key = codes * 10 ** 11 + ts      # increasing across the whole frame, so windows can be found by bisection

    def in_last(hours, values):
        """Sum of `values` over the customer's earlier payments in the last `hours`."""
        total = np.r_[0.0, np.cumsum(values)]
        return total[here] - total[np.maximum(np.searchsorted(key, key - hours * 3600, "left"), first)]

    df["velocity_24h"] = in_last(24, np.ones(n))
    df["velocity_72h"] = in_last(72, np.ones(n))
    per_day = earlier / np.maximum((ts - ts[first]) / 86_400, 1)
    df["burst_ratio"] = df["velocity_24h"] / (per_day + 0.5)
    df["new_device_72h"] = in_last(72, df["new_device_flag"].to_numpy(float))
    df["new_region_72h"] = in_last(72, df["new_geo_flag"].to_numpy(float))
    df["failed_24h"] = in_last(24, df["status"].eq("failed").to_numpy(float))

    size = np.log(df["amount"].clip(lower=0.5)).to_numpy(float)
    s1, s2 = np.r_[0.0, np.cumsum(size)], np.r_[0.0, np.cumsum(size ** 2)]
    count = np.maximum(earlier, 1)
    mean = np.where(earlier > 0, (s1[here] - s1[first]) / count, size)
    spread = np.sqrt(np.clip((s2[here] - s2[first]) / count - mean ** 2, 0, None))
    df["log_amount_z"] = np.where(earlier >= 3, (size - mean) / np.maximum(spread, 0.2), 0.0)
    df["tiny_24h"] = in_last(24, (size - mean < SMALL_FOR_CUSTOMER).astype(float))

    party = df["counterparty_id"].fillna(df["merchant_id"]) if "counterparty_id" in df else df["merchant_id"]
    seen = lambda c: df.groupby([codes, c], dropna=False)
    df["device_age_days"] = (df["timestamp"] - seen(df["device_id"])["timestamp"].transform("min")).dt.total_seconds() / 86_400
    df["device_share"] = (seen(df["device_id"]).cumcount() + 1) / (earlier + 1)
    df["region_share"] = (seen(df["geo_region"]).cumcount() + 1) / (earlier + 1)
    df["new_party"] = seen(party).cumcount().eq(0).astype(float)
    df["to_person"] = df["merchant_category"].eq("person").astype(float)
    return df
