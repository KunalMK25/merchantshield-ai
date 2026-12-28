"""The nightly results travel as one file from the job to the hosted website."""

import errno
import json
import os
import tarfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from ml.datasets.workspace import Workspace
from ml.retrain import snapshot


@pytest.fixture()
def ws(tmp_path):
    ws = Workspace("blend", tmp_path / "job")
    ws.data_dir.mkdir(parents=True)
    ws.config_path.write_text("{}")
    ws.raw_path.write_text("history")
    (ws.data_dir / "live.json").write_text('{"payments": [1]}')
    (ws.data_dir / "job.lock").write_text("")
    for i in range(1, 7):
        run = ws.registry_dir / "runs" / f"run_{i}"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"run_id": run.name, "created_at": f"2026-12-0{i}"}))
        (run / "catboost.pkl").write_text(run.name)
    runs = [{"run_id": "run_1"}, {"run_id": "run_2"}, {"run_id": "run_3"}]
    (ws.registry_dir / "history.json").write_text(json.dumps(runs))
    (ws.registry_dir / "champion.json").write_text(json.dumps(runs[-1]))
    return ws


def test_the_website_receives_what_the_job_packed(ws, tmp_path):
    file = snapshot.pack(ws, tmp_path / "blend.tar.gz")
    site = Workspace("blend", tmp_path / "site")
    snapshot.fetch(str(file), site)
    assert (site.data_dir / "live.json").read_text() == '{"payments": [1]}'
    assert site.raw_path.read_text() == "history" and site.exists()
    assert not (site.data_dir / "job.lock").exists()


def test_old_models_are_left_out_but_their_results_and_the_rollback_model_stay(ws, tmp_path):
    file = snapshot.pack(ws, tmp_path / "blend.tar.gz")
    with tarfile.open(file) as tar:
        names = tar.getnames()
    models = {n.split("/")[2] for n in names if n.endswith(".pkl")}
    assert models == {"run_2", "run_3", "run_4", "run_5", "run_6"}     # rollback target, serving, newest three
    assert sum(n.endswith("run.json") for n in names) == 6
    assert (ws.registry_dir / "runs" / "run_1" / "catboost.pkl").exists()     # packing deletes nothing here


def test_newer_results_replace_older_ones(ws, tmp_path):
    site = Workspace("blend", tmp_path / "site")
    snapshot.fetch(str(snapshot.pack(ws, tmp_path / "1.tar.gz")), site)
    (site.data_dir / "stale.json").write_text("{}")
    (ws.data_dir / "live.json").write_text('{"payments": [2]}')
    snapshot.fetch(str(snapshot.pack(ws, tmp_path / "2.tar.gz")), site)
    assert (site.data_dir / "live.json").read_text() == '{"payments": [2]}'
    assert not (site.data_dir / "stale.json").exists()
    assert [p.name for p in site.path.parent.iterdir()] == ["blend"]


@pytest.mark.parametrize("bad", ["missing", "broken", "no_model"])
def test_a_failed_fetch_leaves_the_site_as_it_was(ws, tmp_path, bad):
    file = tmp_path / "bad.tar.gz"
    if bad == "broken":
        file.write_text("not an archive")
    if bad == "no_model":
        (ws.registry_dir / "champion.json").rename(tmp_path / "champion.json")
        snapshot.pack(ws, file)
    source = "http://127.0.0.1:9/none.tar.gz" if bad == "missing" else str(file)
    with pytest.raises((OSError, ValueError, tarfile.TarError)):
        snapshot.fetch(source, ws, attempts=2, wait=0)
    assert (ws.data_dir / "live.json").read_text() == '{"payments": [1]}'


@pytest.fixture()
def release(ws, tmp_path):
    """A web address holding the packed results, tagged like GitHub's; publish() puts up a newer file."""
    folder = tmp_path / "release"
    folder.mkdir()

    cuts = []      # one entry per download that should break off halfway

    class Handler(SimpleHTTPRequestHandler):
        def copyfile(self, source, outputfile):
            data = source.read()
            outputfile.write(data[:len(data) // 2] if cuts and cuts.pop() else data)

        def end_headers(self):
            self.send_header("ETag", f'"{(folder / "blend.tar.gz").stat().st_mtime_ns}"')
            super().end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def publish(payments):
        (ws.data_dir / "live.json").write_text(json.dumps({"payments": payments}))
        snapshot.pack(ws, folder / "blend.tar.gz")

    publish([1])
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/blend.tar.gz", publish=publish, cuts=cuts)
    server.shutdown()


def test_only_newer_results_are_loaded(release, tmp_path):
    site = Workspace("blend", tmp_path / "site")
    assert snapshot.fetch_if_newer(release.url, site) is True         # nothing loaded yet
    (site.data_dir / "mark").write_text("")
    assert snapshot.fetch_if_newer(release.url, site) is False
    assert (site.data_dir / "mark").exists()
    release.publish([2])
    assert snapshot.fetch_if_newer(release.url, site) is True
    assert (site.data_dir / "live.json").read_text() == '{"payments": [2]}'


def test_results_loaded_at_the_start_are_not_loaded_again(release, tmp_path):
    site = Workspace("blend", tmp_path / "site")
    snapshot.fetch(release.url, site)
    assert snapshot.fetch_if_newer(release.url, site) is False


def test_a_running_site_picks_up_a_new_night_and_survives_a_failed_check(release, tmp_path, monkeypatch):
    site = Workspace("blend", tmp_path / "site")
    snapshot.fetch(release.url, site)
    real, calls = snapshot.fetch_if_newer, []

    def flaky(*args):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("GitHub is down")
        return real(*args)

    monkeypatch.setattr(snapshot, "fetch_if_newer", flaky)
    release.publish([1, 2])
    seen = {}
    stop = snapshot.follow(release.url, site, every=0.05, report=seen)
    for _ in range(100):
        if (site.data_dir / "live.json").exists() and "2" in (site.data_dir / "live.json").read_text():
            break
        time.sleep(0.05)
    for _ in range(100):
        if seen.get("loaded_at"):
            break
        time.sleep(0.05)
    stop()
    assert seen["loaded_at"] and seen["checked_at"] and seen["error"] is None
    assert len(calls) > 1 and (site.data_dir / "live.json").read_text() == '{"payments": [1, 2]}'


def test_a_download_that_breaks_off_is_tried_again(release, tmp_path):
    site = Workspace("blend", tmp_path / "site")
    release.cuts.append(True)
    snapshot.fetch(release.url, site, wait=0)
    assert (site.data_dir / "live.json").read_text() == '{"payments": [1]}'


def test_results_that_are_part_of_a_docker_image_can_be_replaced(ws, tmp_path, monkeypatch):
    site = Workspace("blend", tmp_path / "site")
    snapshot.fetch(str(snapshot.pack(ws, tmp_path / "1.tar.gz")), site)
    (ws.data_dir / "live.json").write_text('{"payments": [2]}')
    newer = snapshot.pack(ws, tmp_path / "2.tar.gz")
    real = os.rename

    def rename(src, dst, **kw):      # some hosts refuse to rename a folder that came with the image
        if Path(src) == site.path:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(src, dst, **kw)

    monkeypatch.setattr(os, "rename", rename)
    snapshot.fetch(str(newer), site)
    assert (site.data_dir / "live.json").read_text() == '{"payments": [2]}'
    assert [p.name for p in site.path.parent.iterdir()] == ["blend"]
