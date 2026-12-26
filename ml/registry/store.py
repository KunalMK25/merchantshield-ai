"""
File-based model registry.

Layout under `root`:
  runs/<run_id>/run.json        metrics of every candidate in that contest run
  runs/<run_id>/<name>.pkl      the fitted models
  champion.json                 the model currently designated for serving
  history.json                  stack of past champions (used by rollback)
  events.jsonl                  append-only audit trail of promotions and rollbacks

Promotion is guarded: only tree-based models (SHAP-explainable) can serve, and a
challenger must beat the champion's validation cost by a relative margin when both
are scored on the same, current validation data.
"""

import json
import math
import os
import shutil
import time
from pathlib import Path

import joblib

from ml.contest.selection import pick_threshold, rank, select_winner
from ml.features.build_features import columns_for


class RegistryError(RuntimeError):
    pass


def _clean(obj):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ModelRegistry:
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------- io
    def _read(self, name, default):
        p = self.root / name
        return json.loads(p.read_text()) if p.exists() else default

    def _write(self, name, data):
        tmp = self.root / (name + ".tmp")
        tmp.write_text(json.dumps(_clean(data), indent=2))
        os.replace(tmp, self.root / name)  # atomic: readers never see a half-written file

    def _event(self, kind, **fields):
        with open(self.root / "events.jsonl", "a") as f:
            f.write(json.dumps(_clean({"at": _now(), "event": kind, **fields})) + "\n")

    # --------------------------------------------------------------- runs
    def register_run(self, entries, data_note: str = "") -> str:
        n = len(self.list_runs()) + 1
        run_id = f"run_{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}_{n:04d}"
        run_dir = self.root / "runs" / run_id
        run_dir.mkdir(parents=True)

        candidates = []
        for e in entries:
            joblib.dump(e["model"], run_dir / f"{e['name']}.pkl")
            candidates.append({k: v for k, v in e.items() if k != "model"})
        winner = select_winner(entries)
        record = {
            "run_id": run_id, "created_at": _now(), "data_note": data_note,
            "winner": winner["name"] if winner else None, "candidates": candidates,
        }
        (run_dir / "run.json").write_text(json.dumps(_clean(record), indent=2))
        self._event("run_registered", run_id=run_id, winner=record["winner"])
        return run_id

    def list_runs(self):
        runs = []
        for d in sorted((self.root / "runs").iterdir()):
            f = d / "run.json"
            if f.exists():
                runs.append(json.loads(f.read_text()))
        return runs

    def get_run(self, run_id):
        f = self.root / "runs" / run_id / "run.json"
        if not f.exists():
            raise RegistryError(f"Unknown run: {run_id}")
        return json.loads(f.read_text())

    def load_model(self, run_id, name):
        f = self.root / "runs" / run_id / f"{name}.pkl"
        if not f.exists():
            raise RegistryError(f"No model {name!r} in run {run_id!r}")
        return joblib.load(f)

    def runs_in_order(self):
        """Oldest first, by creation time then the run's counter (imported runs are named differently)."""
        return sorted(self.list_runs(), key=lambda r: (r["created_at"], int(r["run_id"].rsplit("_", 1)[1])))

    def runs_since_champion(self, run_id=None):
        """
        Daily runs registered after the champion's own run, counting up to `run_id` (default: the newest).
        None if there is no champion. Ordered by creation (time, then the run's counter), not by name:
        imported runs are named differently and would otherwise sort in the wrong place.
        """
        champ = self.champion()
        if champ is None:
            return None
        ids = [r["run_id"] for r in self.runs_in_order()]
        if champ["run_id"] not in ids:
            return None
        end = ids.index(run_id) if run_id in ids else len(ids) - 1
        return end - ids.index(champ["run_id"])

    def import_existing(self, model_path, name, tree_based, threshold, val_metrics, note="", metadata=None):
        """Register an already-trained artifact (e.g. the original lgbm_v1) as a run."""
        n = len(self.list_runs()) + 1
        run_id = f"run_import_{n:04d}"
        run_dir = self.root / "runs" / run_id
        run_dir.mkdir(parents=True)
        shutil.copy(model_path, run_dir / f"{name}.pkl")
        entry = {"name": name, "tree_based": tree_based, "train_seconds": None,
                 "val": {**val_metrics, "threshold": threshold, "recall_constraint_met": True},
                 "test": None}
        if metadata is not None:
            entry["metadata"] = metadata   # served as-is, so the original model keeps its label
        record = {"run_id": run_id, "created_at": _now(), "data_note": note,
                  "winner": name, "candidates": [entry]}
        (run_dir / "run.json").write_text(json.dumps(_clean(record), indent=2))
        self._event("run_imported", run_id=run_id, model=name)
        return run_id

    # ----------------------------------------------------------- champion
    def champion(self):
        return self._read("champion.json", None)

    def history(self):
        return self._read("history.json", [])

    def events(self):
        p = self.root / "events.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]

    def promote(self, run_id, model_name, reason, threshold=None, val_cost=None):
        run = self.get_run(run_id)
        cand = next((c for c in run["candidates"] if c["name"] == model_name), None)
        if cand is None:
            raise RegistryError(f"No candidate {model_name!r} in run {run_id!r}")
        if not cand["tree_based"]:
            raise RegistryError(f"{model_name!r} is not tree-based; only tree models can serve "
                                f"because decisions are explained with SHAP.")
        record = {
            "run_id": run_id, "model_name": model_name,
            "threshold": threshold if threshold is not None else cand["val"]["threshold"],
            "val_cost": val_cost if val_cost is not None else cand["val"]["cost"],
            "promoted_at": _now(), "reason": reason,
        }
        history = self.history()
        history.append(record)
        self._write("history.json", history)
        self._write("champion.json", record)
        self._event("promoted", **record)
        return record

    # ---------------------------------------------------- recommendation
    def recommendation(self):
        return self._read("recommendation.json", None)

    def save_recommendation(self, rec):
        self._write("recommendation.json", rec)
        self._event("hero_recommended", **{k: rec[k] for k in ("run_id", "model_name", "action", "reason")})

    def approve(self, approved_by):
        """A named person accepts the pending recommendation. This is the only way the daily hero starts serving."""
        name = (approved_by or "").strip()
        if len(name) < 2:
            raise RegistryError("Approval needs the name of the person approving.")
        rec = self.recommendation()
        if not rec or rec.get("status") != "awaiting_approval":
            raise RegistryError("There is no recommendation waiting for approval.")
        champ = self.promote(rec["run_id"], rec["model_name"], threshold=rec["threshold"], val_cost=rec["cost"],
                             reason=f"Approved by {name}. {rec['reason']}")
        self._write("recommendation.json", {**rec, "status": "approved", "approved_by": name})
        return champ

    def rollback(self):
        history = self.history()
        if len(history) < 2:
            raise RegistryError("Nothing to roll back to: no earlier champion.")
        undone = history.pop()
        previous = history[-1]
        self._write("history.json", history)
        self._write("champion.json", previous)
        self._event("rolled_back", from_run=undone["run_id"], to_run=previous["run_id"])
        return previous


NOTHING_CAN_SERVE = "No tree-based candidate met the recall floor, so nothing can serve."


def _best_servable(registry, run_id):
    qualified = [c for c in registry.get_run(run_id)["candidates"]
                 if c["tree_based"] and c["val"].get("recall_constraint_met")]
    return min(qualified, key=lambda c: (rank(c["val"]), c["name"])) if qualified else None


def _on_validation(registry, run_id, name, val, cost, min_recall, objective="cost"):
    model = registry.load_model(run_id, name)
    prob = model.predict_proba(val[columns_for(model)])[:, 1]
    return pick_threshold(val["is_fraud"].values, prob, val["amount"].values, cost, min_recall, objective)


def recommend_hero(registry: ModelRegistry, run_id, val, cost, margin=0.10, min_recall=0.8, objective="cost",
                   auto_serve=False):
    """
    Name today's hero without changing what serves. The best model of `run_id` and the serving model are
    scored on the same validation payments; the new one is recommended only if it is at least `margin`
    cheaper, otherwise the serving model stays the hero. A person applies it with ModelRegistry.approve.
    The one exception is an empty registry, where the first model is installed so that something can serve.

    With objective "f1" the better balance of precision and recall wins outright and `margin` is not used.
    With `auto_serve` a new hero starts serving at once, so the day's hero and the model that scores payments
    are always the same one. The change is logged and ModelRegistry.rollback undoes it.
    """
    best, champ = _best_servable(registry, run_id), registry.champion()
    if best is None:
        return {"promoted": False, "action": "none", "run_id": run_id, "reason": NOTHING_CAN_SERVE}
    if champ is None:
        champ = registry.promote(run_id, best["name"], reason="First model: nothing was serving yet.")
        rec = {"run_id": run_id, "model_name": best["name"], "threshold": champ["threshold"], "cost": champ["val_cost"],
               "serving_cost": None, "saving": None, "action": "installed", "status": "serving", "reason": champ["reason"]}
        promoted = True
    else:
        thr, new = _on_validation(registry, run_id, best["name"], val, cost, min_recall, objective)
        _, old = _on_validation(registry, champ["run_id"], champ["model_name"], val, cost, min_recall, objective)
        saving = 1 - new["cost"] / old["cost"] if old["cost"] else 0.0
        if objective == "f1":
            better = new["f1"] > old["f1"]
            again = best["name"] == champ["model_name"]
            fresh, serving = (f"Tonight's {best['name']}", "the earlier one") if again else (best["name"], champ["model_name"])
            why = (f"{fresh} balances catching fraud and avoiding false alarms better than {serving} "
                   f"on the same payments (F1 {new['f1']:.2f} against {old['f1']:.2f}).")
            why_not = (f"Keep the serving {champ['model_name']}. The best new model, {best['name']}, does not beat it on the same "
                       f"payments (F1 {new['f1']:.2f} against {old['f1']:.2f}).")
        else:
            better = new["cost"] < old["cost"] * (1 - margin)
            why = f"{best['name']} costs {saving:.0%} less than the serving {champ['model_name']} on the same payments."
            why_not = (f"Keep {champ['model_name']}. The best new model, {best['name']}, is not at least "
                       f"{margin:.0%} cheaper on the same payments ({new['cost']:,.0f} against {old['cost']:,.0f}).")
        switch = new["recall_constraint_met"] and better
        promoted = False
        if switch:
            rec = {"run_id": run_id, "model_name": best["name"], "threshold": thr, "cost": new["cost"],
                   "action": "switch", "status": "serving" if auto_serve else "awaiting_approval", "reason": why}
            if auto_serve:
                registry.promote(run_id, best["name"], reason=why, threshold=thr, val_cost=new["cost"])
                promoted = True
        else:
            rec = {"run_id": champ["run_id"], "model_name": champ["model_name"], "threshold": champ["threshold"],
                   "cost": old["cost"], "action": "keep", "status": "serving",
                   "reason": why_not}
        rec.update(serving_cost=old["cost"], challenger=best["name"], challenger_cost=new["cost"], saving=saving)
    rec["recommended_at"] = _now()
    registry.save_recommendation(rec)
    return {"promoted": promoted, **rec}


def maybe_promote(registry: ModelRegistry, run_id, val, cost, margin=0.01, min_recall=0.8, cooldown_runs=0):
    """
    Decide whether the best tree-based candidate of `run_id` should replace the champion.
    Both are scored on the SAME current validation frame with the same threshold rule,
    so a model trained on older data can't win or lose just because the data changed.

    Churn control: a champion keeps its place for at least `cooldown_runs` daily runs after it was promoted.
    On one validation window the relative saving of an EQUIVALENT model has a heavy right tail (95th percentile
    +15.7%, sd 7.8%), so no margin separates small real gains from noise; a cooldown bounds the swap rate
    directly. (A paired bootstrap and a sign-flip permutation test were tried and both still promoted
    equivalent models on 9-10% of windows at a nominal 1%.) The first champion is never delayed.
    """
    best = _best_servable(registry, run_id)
    if best is None:
        return {"promoted": False, "run_id": run_id, "reason": NOTHING_CAN_SERVE}
    champ = registry.champion()
    if champ is None:
        rec = registry.promote(run_id, best["name"], reason="First champion: no incumbent to beat.")
        return {"promoted": True, "run_id": run_id, "model_name": best["name"], "reason": rec["reason"]}

    if cooldown_runs:
        age = registry.runs_since_champion(run_id)
        if age is not None and age < cooldown_runs:
            reason = (f"Champion {champ['model_name']} was promoted {age} run(s) ago; waiting for {cooldown_runs} "
                      f"runs before another swap, to avoid churn.")
            registry._event("promotion_declined", run_id=run_id, reason=reason)
            return {"promoted": False, "run_id": run_id, "reason": reason,
                    "cooldown": {"age": age, "required": cooldown_runs}}

    cand_thr, cand_m = _on_validation(registry, run_id, best["name"], val, cost, min_recall)
    _, champ_m = _on_validation(registry, champ["run_id"], champ["model_name"], val, cost, min_recall)

    needed = champ_m["cost"] * (1 - margin)
    detail = {"challenger_cost": cand_m["cost"], "champion_cost": champ_m["cost"], "margin": margin}
    if cand_m["recall_constraint_met"] and cand_m["cost"] < needed:
        rec = registry.promote(
            run_id, best["name"], threshold=cand_thr, val_cost=cand_m["cost"],
            reason=f"Beat champion on validation cost: {cand_m['cost']:.0f} vs {champ_m['cost']:.0f} "
                   f"(required at least {margin:.0%} lower).")
        return {"promoted": True, "run_id": run_id, "model_name": best["name"],
                "reason": rec["reason"], **detail}
    reason = (f"Challenger {best['name']} did not beat the champion by {margin:.0%}: "
              f"{cand_m['cost']:.0f} vs {champ_m['cost']:.0f}.")
    registry._event("promotion_declined", run_id=run_id, reason=reason)
    return {"promoted": False, "run_id": run_id, "reason": reason, **detail}
