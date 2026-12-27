"""
The nightly results as one file, so the job and the website can run on different machines.

GitHub Actions runs the nightly job (.github/workflows/nightly.yml), packs the workspace and attaches it to
the `nightly` release. The hosted website, which cannot retrain itself, fetches that file when it starts.

    python -m ml.retrain.snapshot pack  blend.tar.gz
    python -m ml.retrain.snapshot fetch https://.../blend.tar.gz     # a web address or a local file
"""

import argparse
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

from ml.datasets.workspace import Workspace
from ml.registry.store import ModelRegistry

KEEP_RUNS = 3      # newest runs whose models are kept; older ones keep only their results


def _dropped_models(registry_dir: Path) -> set:
    """Model files too old to be needed: not in the newest runs, not serving and not what a rollback returns to."""
    registry = ModelRegistry(registry_dir)
    ids = [r["run_id"] for r in registry.runs_in_order()]
    in_use = [registry.champion(), registry.recommendation(), *registry.history()[-2:]]
    needed = set(ids[-KEEP_RUNS:]) | {h["run_id"] for h in in_use if h}
    return {f for i in ids if i not in needed for f in (registry_dir / "runs" / i).glob("*.pkl")}


def pack(ws: Workspace, target) -> Path:
    dropped = _dropped_models(ws.registry_dir)
    with tarfile.open(target, "w:gz") as tar:
        for path in sorted(ws.path.rglob("*")):
            if path.is_file() and path not in dropped and path.name != "job.lock":
                tar.add(path, arcname=path.relative_to(ws.path))
    return Path(target)


def _download(source: str, target: Path, attempts: int, wait: float):
    if "://" not in source:
        shutil.copy(source, target)
        return
    for left in reversed(range(attempts)):
        try:
            with urllib.request.urlopen(source, timeout=60) as r, open(target, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except OSError:
            if not left:
                raise
            time.sleep(wait)      # the file is briefly missing while the nightly job replaces it


def fetch(source: str, ws: Workspace, attempts: int = 3, wait: float = 5):
    """Replace the workspace with a packed one. It is unpacked next to it first, so a failure changes nothing."""
    ws.path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ws.path.parent) as tmp:
        archive, fresh = Path(tmp) / "snapshot.tar.gz", Path(tmp) / "workspace"
        _download(source, archive, attempts, wait)
        with tarfile.open(archive) as tar:
            tar.extractall(fresh, filter="data")
        if not (fresh / "registry_store" / "champion.json").exists():
            raise ValueError("The file holds no serving model.")
        if ws.path.exists():
            ws.path.rename(Path(tmp) / "old")
        fresh.rename(ws.path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pack", "fetch"])
    ap.add_argument("path", help="file to write, or the file or address to read")
    ap.add_argument("--workspace", default="blend")
    args = ap.parse_args(argv)
    ws = Workspace(args.workspace)
    if args.action == "pack":
        print(f"packed {ws.path.name}: {pack(ws, args.path).stat().st_size / 1e6:.1f} MB")
    else:
        fetch(args.path, ws)
        print(f"{ws.path.name} now holds the newest nightly results")


if __name__ == "__main__":
    main()
