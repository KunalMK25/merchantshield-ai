"""
Threshold choice and winner selection for the model contest.

The rule is the project's existing one (see ml/models/lgbm_v1_metadata.json):
choose the threshold that minimises total expected cost on the VALIDATION set,
subject to a recall floor. The blended workspace uses the "f1" objective instead: the best
balance of precision and recall, with the same recall floor. Nothing in this module ever receives test data.
"""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from ml.evaluation.cost_model import CostAssumptions, expected_cost

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def evaluate_at(y_true, y_prob, amounts, cost: CostAssumptions, threshold: float) -> dict:
    """Metrics for one operating point."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    total_cost = expected_cost(y_true, y_pred, amounts, cost)["total_expected_cost"]
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        roc_auc = pr_auc = None
    # a window with a single class makes these undefined (NaN); report None so saved JSON stays valid
    roc_auc = roc_auc if roc_auc is not None and np.isfinite(roc_auc) else None
    pr_auc = pr_auc if pr_auc is not None and np.isfinite(pr_auc) else None
    return {
        "threshold": float(threshold),
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost": float(total_cost), "roc_auc": roc_auc, "pr_auc": pr_auc,
    }


def rank(metrics: dict) -> float:
    """Sort key for validation metrics: lower is better, whichever objective picked them."""
    return -metrics["f1"] if metrics.get("objective") == "f1" else metrics["cost"]


def pick_threshold(y_true, y_prob, amounts, cost: CostAssumptions, min_recall: float = 0.8,
                   objective: str = "cost"):
    """
    Best threshold (lowest cost, or highest F1) on `THRESHOLD_GRID` whose recall meets `min_recall`.
    If no threshold reaches the floor, fall back to the overall best one and
    flag it with recall_constraint_met=False so callers can refuse to promote it.
    """
    rows = [evaluate_at(y_true, y_prob, amounts, cost, t) for t in THRESHOLD_GRID]
    feasible = [r for r in rows if r["recall"] >= min_recall]
    pool, met = (feasible, True) if feasible else (rows, False)
    for r in rows:
        r["objective"] = objective
    best = min(pool, key=rank)  # first minimum wins ties
    best["recall_constraint_met"] = met
    return best["threshold"], best


def select_winner(entries):
    """
    Best on validation among entries that met the recall floor.
    Ties are broken by name so the result is deterministic. None if nobody qualifies.
    """
    qualified = [e for e in entries if e["val"].get("recall_constraint_met")]
    if not qualified:
        return None
    return min(qualified, key=lambda e: (rank(e["val"]), e["name"]))
