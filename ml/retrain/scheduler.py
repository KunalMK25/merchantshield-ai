"""
In-process scheduler for the retraining job.

Meant for a single long-running API process. It runs `job` every `interval_seconds`
(first run one interval after start, not immediately), never overlaps two runs, survives
a failing run, and treats "another process holds the job lock" as a skip rather than an
error. `next_midnight` with `run_at_start` gives the nightly run: missed days are added as soon as the API
starts, then again every midnight. If you run the API under several workers, or serverless, use cron instead:

    0 0 * * *  cd /path/to/merchantshield-ai && .venv/bin/python -m ml.retrain.job --workspace blend --catch-up >> ml/data_store/cron.log 2>&1
"""

import logging
import threading
import time
from datetime import datetime, timedelta

from ml.retrain.job import JobAlreadyRunning

logger = logging.getLogger("merchantshield")


def next_midnight(now: float) -> float:
    """The next local midnight after `now`, both as epoch seconds."""
    tomorrow = datetime.fromtimestamp(now).date() + timedelta(days=1)
    return datetime.combine(tomorrow, datetime.min.time()).timestamp()


class RetrainScheduler:
    def __init__(self, job, interval_seconds: float = None, next_run=None, run_at_start: bool = False):
        """Either every `interval_seconds`, or at the time `next_run(now)` returns (see next_midnight)."""
        self._job = job
        self.interval = float(interval_seconds) if interval_seconds is not None else None
        self._next = next_run or (lambda now: now + self.interval)
        self._run_at_start = run_at_start
        self._stop = threading.Event()
        self._thread = None
        self._run_lock = threading.Lock()
        self._next_run_at = None
        self._running = False
        self._last_result = None
        self._last_error = None
        self._skipped = 0

    def start(self):
        if self._thread is not None:
            return
        self._stop.clear()
        self._next_run_at = time.time() if self._run_at_start else self._next(time.time())
        self._thread = threading.Thread(target=self._loop, name="retrain-scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None
        self._next_run_at = None

    def _loop(self):
        # Waits in short steps: a single long wait stands still while a laptop sleeps and would fire hours late.
        while not self._stop.wait(min(max(self._next_run_at - time.time(), 0), 60)):
            if time.time() < self._next_run_at:
                continue
            self._run_once()
            self._next_run_at = self._next(time.time())

    def _run_once(self):
        if not self._run_lock.acquire(blocking=False):
            return
        try:
            self._running = True
            result = self._job()
            self._last_result = {"status": (result or {}).get("status", "ok"),
                                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            self._last_error = None
        except JobAlreadyRunning:
            self._skipped += 1
        except Exception as e:  # keep the schedule alive; the job already logged its own failure
            logger.error(f"Scheduled retraining failed: {e}")
            self._last_error = f"{type(e).__name__}: {e}"
        finally:
            self._running = False
            self._run_lock.release()

    def status(self) -> dict:
        active = self._thread is not None
        return {
            "enabled": active,
            "interval_hours": self.interval / 3600.0 if self.interval is not None else None,
            "running": self._running,
            "next_run_at": (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._next_run_at))
                            if active and self._next_run_at else None),
            "last_result": self._last_result,
            "last_error": self._last_error,
            "skipped_runs": self._skipped,
        }
