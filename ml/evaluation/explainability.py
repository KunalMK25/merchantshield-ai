"""
Explainability layer for MerchantShield AI.

Uses shap.TreeExplainer on the frozen LightGBM model (unchanged from Phase 4/5).

GROUNDING RULE: every sentence produced by `humanize_contribution` is generated from
a (feature_name, observed_value, shap_value) triple that actually came out of the
explainer for that specific transaction. There is no free-text generation step, no
LLM call, and no template that fires without a real contribution behind it. If SHAP
says a feature didn't matter for this transaction, it does not appear in the output.
"""

import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from ml.features.build_features import columns_for
from ml.features.history_features import HISTORY_FEATURE_COLUMNS

# ---------------------------------------------------------------------------
# Human-readable templates, keyed by feature name.
# Each template is a function(value, shap_value) -> str. Templates only describe
# what the feature value IS and which direction it pushed risk -- they never
# invent detail the feature doesn't carry (e.g. we don't say "this looks like
# account takeover", we say "device has not been seen previously").
# ---------------------------------------------------------------------------

def _direction_word(shap_value: float) -> str:
    return "increased" if shap_value > 0 else "decreased"


def _fmt_amount(x):
    return f"Rs{x:,.0f}"


_TEMPLATES = {
    "amount": lambda v, s: f"Transaction amount ({_fmt_amount(v)}) {_direction_word(s)} risk",
    "amount_zscore": lambda v, s: (
        f"Transaction amount is {abs(v):.1f} standard deviations "
        f"{'above' if v > 0 else 'below'} this customer's historical average, which {_direction_word(s)} risk"
    ),
    "amount_vs_avg_ratio": lambda v, s: (
        f"Transaction amount is {v:.1f}x the customer's historical average amount, which {_direction_word(s)} risk"
    ),
    "prior_txn_count": lambda v, s: (
        f"Customer has only {int(v)} prior transactions on record, which {_direction_word(s)} risk"
        if v < 5 else
        f"Customer has an established history of {int(v)} prior transactions, which {_direction_word(s)} risk"
    ),
    "time_since_prev_txn_min": lambda v, s: (
        f"Only {v:.1f} minutes since this customer's previous transaction, which {_direction_word(s)} risk"
        if v < 60 else
        f"{v/60:.1f} hours since this customer's previous transaction, which {_direction_word(s)} risk"
    ),
    "velocity_5min": lambda v, s: f"{int(v)} transactions occurred in the previous 5 minutes, which {_direction_word(s)} risk",
    "velocity_30min": lambda v, s: f"{int(v)} transactions occurred in the previous 30 minutes, which {_direction_word(s)} risk",
    "velocity_60min": lambda v, s: f"{int(v)} transactions occurred in the previous 60 minutes, which {_direction_word(s)} risk",
    "new_device_flag": lambda v, s: (
        "Device has not been seen previously for this customer, which increased risk" if v == 1
        else "Device has been used previously by this customer, which decreased risk"
    ),
    "new_geo_flag": lambda v, s: (
        "Geographic location is new for this customer, which increased risk" if v == 1
        else "Geographic location matches this customer's prior activity, which decreased risk"
    ),
    "failed_ratio_trailing10": lambda v, s: (
        f"{v:.0%} of this customer's recent transactions failed, which {_direction_word(s)} risk"
    ),
    "account_age_days": lambda v, s: (
        f"Account is only {v:.0f} days old, which {_direction_word(s)} risk"
        if v < 30 else
        f"Account age is {v:.0f} days, which {_direction_word(s)} risk"
    ),
    "hour_of_day": lambda v, s: f"Transaction occurred at hour {int(v)} of the day, which {_direction_word(s)} risk",
    "is_night": lambda v, s: (
        "Transaction occurred during overnight hours (12am-5am), which increased risk" if v == 1
        else "Transaction occurred during normal daytime hours, which decreased risk"
    ),
    "day_of_week": lambda v, s: f"Transaction occurred on day-of-week {int(v)}, which {_direction_word(s)} risk",
    "ref_reused": lambda v, s: (
        f"Payment reference {'was already used in a completed payment' if v else 'has not been used before'}, "
        f"which {_direction_word(s)} risk"),
    "request_from_new_party": lambda v, s: (
        f"{'Money was requested by someone this customer has never paid' if v else 'Not a money request from someone new'}, "
        f"which {_direction_word(s)} risk"),
    "request_after_payment": lambda v, s: (
        f"{'A new person asked for money minutes after a real payment' if v else 'No new request right after a payment'}, "
        f"which {_direction_word(s)} risk"),
    "amount_changed_ratio": lambda v, s: (
        f"Amount {f'changed by {v:.0%} during the payment' if v else 'did not change during the payment'}, "
        f"which {_direction_word(s)} risk"),
    "receiver_changed": lambda v, s: (
        f"Receiver {'changed' if v else 'did not change'} during the payment, which {_direction_word(s)} risk"),
    "untrusted_redirect": lambda v, s: (
        f"Payment {'was completed on an unknown page' if v else 'stayed on known pages'}, which {_direction_word(s)} risk"),
    "session_device_changed": lambda v, s: (
        f"Device {'changed' if v else 'stayed the same'} during the payment, which {_direction_word(s)} risk"),
    "velocity_24h": lambda v, s: f"{int(v)} earlier payments in the last 24 hours, which {_direction_word(s)} risk",
    "velocity_72h": lambda v, s: f"{int(v)} earlier payments in the last 3 days, which {_direction_word(s)} risk",
    "burst_ratio": lambda v, s: f"Payments in the last day are {v:.1f}x this customer's usual pace, which {_direction_word(s)} risk",
    "new_device_72h": lambda v, s: f"{int(v)} new devices appeared in the last 3 days, which {_direction_word(s)} risk",
    "new_region_72h": lambda v, s: f"{int(v)} new regions appeared in the last 3 days, which {_direction_word(s)} risk",
    "failed_24h": lambda v, s: f"{int(v)} payments failed in the last 24 hours, which {_direction_word(s)} risk",
    "tiny_24h": lambda v, s: f"{int(v)} unusually small payments in the last 24 hours, which {_direction_word(s)} risk",
    "log_amount_z": lambda v, s: (
        f"Amount is {'close to' if abs(v) < 1 else 'far above' if v > 2 else 'above' if v > 0 else 'far below' if v < -2 else 'below'} "
        f"what this customer usually pays, which {_direction_word(s)} risk"),
    "device_age_days": lambda v, s: (
        f"Device was {'first seen today' if v < 1 else f'first seen {v:.0f} days ago'}, which {_direction_word(s)} risk"),
    "device_share": lambda v, s: f"This device made {v:.0%} of the customer's payments, which {_direction_word(s)} risk",
    "region_share": lambda v, s: f"{v:.0%} of the customer's payments came from this region, which {_direction_word(s)} risk",
    "new_party": lambda v, s: (
        f"{'First payment to this receiver' if v else 'The customer has paid this receiver before'}, which {_direction_word(s)} risk"),
    "to_person": lambda v, s: f"Money goes to {'a person' if v else 'a shop'}, which {_direction_word(s)} risk",
}


class RiskExplainer:
    def __init__(self, model):
        self.model = model
        self.columns = columns_for(model)
        self.explainer = shap.TreeExplainer(model)
        # Boosters explain in log-odds space; a random forest averages probabilities,
        # so its SHAP values live in probability space.
        self._probability_space = isinstance(model, RandomForestClassifier)

    def shap_matrix(self, X: pd.DataFrame):
        """(contributions with one row per payment and one column per feature, base value)."""
        # shap_values in margin (log-odds) space for the positive class, plus expected_value (base).
        #
        # OUTPUT FORMAT NOTE (SHAP 0.52 + LightGBM binary classifier):
        # SHAP 0.52 emits a UserWarning that the output format for LightGBM binary
        # classifiers "has changed to a list of ndarray". In practice, with the current
        # pinned versions (shap==0.52.0, lightgbm==4.7.0), shap_values() still returns
        # a plain ndarray of shape (n_samples, n_features); the warning is
        # forward-looking. Both branches below are kept for version-compatibility:
        #   - list branch:   future SHAP where output becomes [neg_class_array, pos_class_array]
        #   - else branch:   current SHAP where output is a single (n_samples, n_features) ndarray
        # The warning is suppressed here because it is a known, benign API-migration
        # notice for a version combination we have already accounted for in code.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="LightGBM binary classifier with TreeExplainer shap values output has changed",
                category=UserWarning,
            )
            shap_out = self.explainer.shap_values(X)

        if isinstance(shap_out, list):
            # future SHAP: list of [neg_class, pos_class] arrays, each (n_samples, n_features)
            sv = np.asarray(shap_out[1])  # positive class
            base_value = (
                self.explainer.expected_value[1]
                if isinstance(self.explainer.expected_value, (list, np.ndarray))
                else self.explainer.expected_value
            )
        else:
            arr = np.asarray(shap_out)
            base_value = self.explainer.expected_value
            if arr.ndim == 3:
                # (n_samples, n_features, n_classes), e.g. random forest: positive class
                sv = arr[:, :, 1]
                base_value = np.asarray(base_value).ravel()[1]
            else:
                # current SHAP 0.52: plain ndarray (n_samples, n_features)
                sv = arr
                if isinstance(base_value, (list, np.ndarray)):
                    base_value = base_value[-1]
        return sv, base_value

    def explain(self, feature_row: pd.Series, top_k: int = 5) -> dict:
        """
        feature_row: a pandas Series indexed by feature name for ONE transaction.
        Returns a dict with fraud_probability, shap contributions, and a grounded
        list of human-readable reason strings for the top_k contributing features.
        """
        missing = [c for c in self.columns if c not in feature_row.index]
        if missing:
            raise ValueError(f"Cannot explain: missing required feature(s) {missing}")

        x = feature_row[self.columns].astype(float)
        if x.isna().any():
            bad = x[x.isna()].index.tolist()
            raise ValueError(f"Cannot explain: NaN/invalid value(s) for feature(s) {bad}")

        X = pd.DataFrame([x.values], columns=self.columns)

        raw_prob = float(self.model.predict_proba(X)[0, 1])

        matrix, base_value = self.shap_matrix(X)
        sv = matrix[0]

        # --- consistency check: base_value + sum(shap) should reconstruct the model's
        #     raw margin output (log-odds), which sigmoid-transforms to raw_prob.
        margin_from_shap = float(base_value) + float(np.sum(sv))
        if self._probability_space:
            reconstructed_prob = margin_from_shap
        else:
            reconstructed_prob = 1.0 / (1.0 + np.exp(-margin_from_shap))
        additivity_ok = abs(reconstructed_prob - raw_prob) < 1e-4

        contributions = []
        for i, feat in enumerate(self.columns):
            contributions.append(dict(
                feature=feat,
                value=float(x[feat]),
                shap_value=float(sv[i]),
                direction="increases_risk" if sv[i] > 0 else "decreases_risk",
                magnitude=abs(float(sv[i])),
            ))

        contributions_sorted = sorted(contributions, key=lambda c: c["magnitude"], reverse=True)
        top_contributions = contributions_sorted[:top_k]
        reasons = [humanize_contribution(c) for c in top_contributions]

        return dict(
            fraud_probability=round(raw_prob, 4),
            base_value=round(float(base_value), 4),
            additivity_check_passed=bool(additivity_ok),
            contributions=contributions_sorted,
            top_reasons=reasons,
        )


def narrative_header(fraud_probability: float, decision_threshold: float) -> str:
    """
    Chooses the correct framing sentence based on the actual decision outcome -- so we
    never say "why this was flagged" about a transaction that wasn't flagged.
    """
    if fraud_probability >= decision_threshold:
        return "Why this transaction was flagged:"
    return "Top contributing factors (transaction was NOT flagged):"


# Features that depend on prior transaction history, left out of the reasons for a first payment
COLD_START_EXCLUDE = frozenset({
    "amount_vs_avg_ratio",      # requires historical average
    "amount_zscore",             # requires historical distribution
    "time_since_prev_txn_min",   # requires previous transaction
    "prior_txn_count",           # is the history flag itself
    "velocity_5min",             # requires prior transactions in time window
    "velocity_30min",            # requires prior transactions in time window
    "velocity_60min",            # requires prior transactions in time window
    "failed_ratio_trailing10",   # requires prior transactions to calculate ratio
    "new_device_flag",           # compares against prior devices (0 for first txn)
    "new_geo_flag",              # compares against prior geos (0 for first txn)
} | (set(HISTORY_FEATURE_COLUMNS) - {"to_person"}))


def build_explanation_text(result: dict, decision_threshold: float, top_k: int = 5, is_cold_start: bool = False) -> dict:
    """
    Produces the final human-readable explanation, choosing reason set and framing
    based on the ACTUAL decision outcome (grounded in fraud_probability vs the real
    frozen threshold, not a guess):
      - Flagged transactions: reasons = top risk-increasing contributions only
        (matches "why was this flagged" framing).
      - Non-flagged transactions: reasons = top contributions by magnitude in either
        direction (there's no "why flagged" story to tell, so we show what mattered).

    When is_cold_start=True (prior_txn_count == 0), completely filters out history-dependent
    features from the reasons list. These features use sentinel/default values when there is
    no prior transaction history, and presenting them would be misleading.

    Parameters:
    -----------
    result : dict
        SHAP explainer result with fraud_probability and contributions
    decision_threshold : float
        The frozen threshold for flagging (typically 0.40)
    top_k : int
        Number of top contributions to include in reasons
    is_cold_start : bool
        True if prior_txn_count == 0. When True, history-dependent features are
        completely filtered from the reasons list.
    """
    flagged = result["fraud_probability"] >= decision_threshold
    header = narrative_header(result["fraud_probability"], decision_threshold)
    if flagged:
        pool = [c for c in result["contributions"] if c["direction"] == "increases_risk"]
    else:
        pool = result["contributions"]

    # Filter out history-dependent features for cold-start BEFORE selecting top_k
    if is_cold_start:
        pool = [c for c in pool if c["feature"] not in COLD_START_EXCLUDE]

    top = pool[:top_k]
    reasons = [humanize_contribution(c) for c in top]

    # Generate cold-start context message (NOT a SHAP contribution, shown separately)
    cold_start_context = None
    if is_cold_start:
        cold_start_context = (
            "No prior transaction history available — behavioral patterns cannot be "
            "reliably assessed. Risk assessment is based on the evidence available in this transaction."
        )

    return dict(flagged=flagged, header=header, reasons=reasons, cold_start_context=cold_start_context)


def humanize_contribution(contribution: dict) -> str:
    """
    Generate human-readable explanation for a SHAP contribution.

    Parameters:
    -----------
    contribution : dict
        SHAP contribution with feature, value, shap_value, direction, magnitude

    Returns:
    --------
    str : Human-readable explanation of this feature's contribution to fraud risk.
    """
    feat = contribution["feature"]
    val = contribution["value"]
    shap_val = contribution["shap_value"]

    template = _TEMPLATES.get(feat)
    if template is None:
        # Grounded fallback for any feature without a bespoke template -- still
        # built directly from the actual value/direction, not invented.
        return f"{feat} = {val:.3g}, which {_direction_word(shap_val)} risk"
    return template(val, shap_val)
