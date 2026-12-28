"""
The nightly results as one file, so the job and the website can run on different machines.

GitHub Actions runs the nightly job (.github/workflows/nightly.yml), packs the workspace and attaches it to
the `nightly` release. The hosted website, which cannot retrain itself, fetches that file when it starts and
looks for a newer one while it runs.

    python -m ml.retrain.snapshot pack  blend.tar.gz
    python -m ml.retrain.snapshot fetch https://.../blend.tar.gz     # a web address or a local file
"""

import argparse
import logging
import shutil
import tarfile
import tempfile
import threading
import time
import urllib.request
from http.client import HTTPException
from pathlib import Path

from ml.datasets.workspace import Workspace
from ml.registry.store import ModelRegistry

logger = logging.getLogger("merchantshield")

TAG_FILE = "snapshot.tag"      # which published file this workspace came from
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
            if path.is_file() and path not in dropped and path.name not in ("job.lock", TAG_FILE):
                tar.add(path, arcname=path.relative_to(ws.path))
    return Path(target)


def _download(source: str, target: Path, attempts: int, wait: float, known: str = None):
    """The file's version tag (None for a local file), or False if it is still the `known` version."""
    if "://" not in source:
        shutil.copy(source, target)
        return None
    for left in reversed(range(attempts)):
        try:
            with urllib.request.urlopen(source, timeout=60) as r:
                tag = r.headers.get("ETag")
                if known and tag == known:
                    return False
                with open(target, "wb") as f:
                    shutil.copyfileobj(r, f)
                size = r.headers.get("Content-Length")
                if size and target.stat().st_size != int(size):
                    raise OSError("The download broke off")
            return tag
        except (OSError, HTTPException):
            if not left:
                raise
            time.sleep(wait)      # the file is briefly missing while the nightly job replaces it


def fetch(source: str, ws: Workspace, attempts: int = 3, wait: float = 5, known: str = None) -> bool:
    """
    Replace the workspace with a packed one. It is unpacked next to it first, so a failure changes nothing.
    False if the published file is still the `known` version.
    """
    ws.path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ws.path.parent) as tmp:
        archive, fresh = Path(tmp) / "snapshot.tar.gz", Path(tmp) / "workspace"
        tag = _download(source, archive, attempts, wait, known)
        if tag is False:
            return False
        with tarfile.open(archive) as tar:
            tar.extractall(fresh, filter="data")
        if not (fresh / "registry_store" / "champion.json").exists():
            raise ValueError("The file holds no serving model.")
        if tag:
            (fresh / TAG_FILE).write_text(tag)
        if ws.path.exists():
            shutil.move(ws.path, Path(tmp) / "old")      # copies if the folder came with a Docker image and cannot be renamed
        fresh.rename(ws.path)
    return True


def fetch_if_newer(source: str, ws: Workspace) -> bool:
    tag = ws.path / TAG_FILE
    return fetch(source, ws, known=tag.read_text() if tag.exists() else None)


def follow(source: str, ws: Workspace, every: float, report: dict):
    """
    Look for newer results every `every` seconds, in the background. Returns a function that stops it.
    `report` is kept up to date with when it last looked, when it last loaded something and what went wrong.
    """
    stop = threading.Event()
    report.update(checked_at=None, loaded_at=None, error=None)

    def loop():
        while not stop.wait(every):
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            try:
                if fetch_if_newer(source, ws):
                    report["loaded_at"] = now
                    logger.info("Newer nightly results loaded")
                report.update(checked_at=now, error=None)
            except Exception as e:      # the current results stay in place; the next check tries again
                report.update(checked_at=now, error=type(e).__name__)
                logger.warning(f"Could not check for newer nightly results: {e}")

    threading.Thread(target=loop, name="snapshot-follower", daemon=True).start()
    return stop.set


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
