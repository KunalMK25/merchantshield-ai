"""
Do the attack signals help the models? Train the same models with and without them and compare.

Both versions use the same payments and the same split, and are judged on the latest days, which neither
training nor threshold choice has seen. The attacks are simulated, so this shows how well simulated attacks
are caught, not how a real bank's would be.

    python -m ml.threats.signal_study --workspace blend
"""

import argparse
import json
import time

import pandas as pd

from ml.contest.runner import run_contest
from ml.data.blend import ATTACKS
from ml.data.daily_batch import DailyStore
from ml.datasets.workspace import Workspace
from ml.evaluation.cost_model import CostAssumptions
from ml.features.build_features import ALL_FEATURE_COLUMNS, FEATURE_COLUMNS, build_features
from ml.retrain.daily_report import score, threat_results
from ml.retrain.job import rolling_split

KEEP = ("precision", "recall", "cost", "pr_auc", "fp", "fn")


def study(raw, cost, names=None, val_days=10, test_days=10, seed=42) -> dict:
    train, val, test = rolling_split(build_features(raw), val_days, test_days)
    attack = test["attack_type"].isin(ATTACKS).to_numpy()
    out = {"test_payments": len(test), "test_attacks": int(attack.sum()), "test_fraud": int(test["is_fraud"].sum()), "models": []}
    versions = {}
    for label, columns in (("without", FEATURE_COLUMNS), ("with", ALL_FEATURE_COLUMNS)):
        for e in run_contest(train, val, test, names=names, cost=cost, seed=seed, columns=columns):
            caught = score(e["model"], test) >= e["val"]["threshold"]
            versions.setdefault(e["name"], {})[label] = {**{k: e["test"][k] for k in KEEP},
                                                         "attacks_caught": int(caught[attack].sum())}
    out["models"] = [{"name": n, **v} for n, v in versions.items()]
    flagged = pd.Series([bool(r["flags"]) for r in threat_results(test)]).to_numpy()
    honest = (test["is_fraud"] == 0).to_numpy()
    out["rules"] = {"attacks_caught": int(flagged[attack].sum()), "honest_questioned": int(flagged[honest].sum()),
                    "honest_payments": int(honest.sum())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", default="blend")
    ws = Workspace(ap.parse_args(argv).workspace)
    meta = ws.config()
    raw = pd.concat([pd.read_csv(ws.raw_path), DailyStore(ws.data_dir).load_daily()], ignore_index=True)
    result = study(raw, CostAssumptions(fp_cost=meta["fp_cost"], fn_cost_fraction=meta["fn_cost_fraction"]))
    result["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (ws.data_dir / "signal_study.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
