"""The nightly results travel as one file from the job to the hosted website."""

import json
import tarfile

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
