"""Read-only endpoints for payment attacks: the simulator's payments, the live sample and measured results."""

import json
from pathlib import Path

from fastapi import APIRouter, Request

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


@router.get("/live", summary="Sample of the newest generated day, already scored")
def live(request: Request):
    return _read(Path(request.app.state.retrain_data_dir) / "live.json", {"payments": []})


@router.get("/signal-study", summary="The same models with and without the attack signals")
def signal_study(request: Request):
    return {"study": _read(Path(request.app.state.retrain_data_dir) / "signal_study.json", None)}
