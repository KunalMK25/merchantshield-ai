"""Read-only endpoints for payment attacks: the simulator's payments, the newest day's payments and measured results."""

import json
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from ml.threats.scenarios import scenarios

router = APIRouter(prefix="/threats", tags=["threats"])


def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


@router.get("/scenarios", summary="Made-up payments for the attack simulator, ready for /risk/evaluate")
def list_scenarios():
    return {"scenarios": scenarios()}


@router.get("/live", summary="Every payment of the newest generated day, already scored")
def live(request: Request):
    return _read(Path(request.app.state.retrain_data_dir) / "live.json", {"payments": []})


@lru_cache(maxsize=1)
def _details(path: str, changed_at: int) -> dict:
    return _read(Path(path), {})


@router.get("/payments/{payment_id}", summary="Everything known about one payment of the newest day")
def payment(payment_id: str, request: Request):
    path = Path(request.app.state.retrain_data_dir) / "day_details.json"
    found = _details(str(path), path.stat().st_mtime_ns).get(payment_id) if path.exists() else None
    if found is None:
        raise HTTPException(status_code=404, detail=f"Unknown payment: {payment_id}")
    return found


@router.get("/signal-study", summary="The same models with and without the attack signals")
def signal_study(request: Request):
    return {"study": _read(Path(request.app.state.retrain_data_dir) / "signal_study.json", None)}
