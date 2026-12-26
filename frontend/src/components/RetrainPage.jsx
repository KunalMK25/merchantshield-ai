import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "../api/client";
import ErrorBanner from "./ErrorBanner";

const CRON = "0 0 * * *  cd /path/to/merchantshield-ai && .venv/bin/python -m ml.retrain.job --workspace blend --catch-up";

const when = (iso) => (iso ? new Date(iso).toLocaleString() : "—");
const num = (v) => (typeof v === "number" ? v.toLocaleString("en-IN") : "—");

function Decision({ run }) {
  if (run.status !== "ok") return <span className="pill pill-bad">failed</span>;
  const d = run.decision || {};
  if (d.promoted) return <span className="pill pill-win">{d.action === "installed" ? "first model" : "promoted"}</span>;
  return <span className="pill pill-muted">{d.action === "switch" ? "new hero recommended" : "hero kept"}</span>;
}

export default function RetrainPage() {
  const [status, setStatus] = useState(null);
  const [runs, setRuns] = useState(null);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      const [s, l] = await Promise.all([api.getRetrainStatus(), api.getRetrainLog(30)]);
      setStatus(s);
      setRuns(l.runs);
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load retraining status.");
    }
  }, []);

  useEffect(() => {
    load();
    const t = setInterval(load, 15000);
    return () => clearInterval(t);
  }, [load]);

  const sch = status?.scheduler;
  const last = status?.last_run;

  return (
    <>
      <header className="page-head">
        <h1 className="page-title">Automatic retraining</h1>
        <p className="page-sub">
          Every midnight adds the day that just ended, retrains five models and recommends a hero.
          If the app was closed, missed days are added the next time it starts.
        </p>
      </header>

      {error && <ErrorBanner message="Retraining status unavailable." detail={error} />}

      {status && (
        <div className="stat-row">
          <div className={`stat-card${sch?.enabled ? " tone-good" : ""}`}>
            <div className="stat-label">Schedule</div>
            <div className="stat-value mono">{sch?.enabled ? "On" : "Off"}</div>
            <div className="stat-hint">
              {sch?.enabled ? sch.interval_hours == null ? "Every midnight" : `Every ${Number(sch.interval_hours).toFixed(2).replace(/\.?0+$/, "")} h` : "Use cron or set an interval"}
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Next run</div>
            <div className="stat-value mono small-value">{sch?.running ? "Running…" : when(sch?.next_run_at)}</div>
            <div className="stat-hint">In-app scheduler</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Next simulated day</div>
            <div className="stat-value mono">{status.next_simulated_day ?? "—"}</div>
            <div className="stat-hint">Day 0 = first day of history</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Last run</div>
            <div className="stat-value mono small-value">{last ? last.status : "—"}</div>
            <div className="stat-hint">{last ? when(last.finished_at) : "Nothing has run yet"}</div>
          </div>
        </div>
      )}

      <div className="stack">
        <section className="panel">
          <div className="panel-header">
            <span className="panel-title">Run history</span>
          </div>
          {runs && runs.length === 0 ? (
            <div className="empty-state">
              No retraining has run yet. Run <span className="mono">python -m ml.retrain.job</span> or turn
              on the schedule below.
            </div>
          ) : (
            <div className="panel-body table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Finished</th>
                    <th>Day</th>
                    <th>New transactions</th>
                    <th>Fraud</th>
                    <th>Contest winner</th>
                    <th>Outcome</th>
                    <th>Took</th>
                  </tr>
                </thead>
                <tbody>
                  {(runs || []).map((r) => (
                    <tr key={r.job_id} title={r.decision?.reason || r.error || ""}>
                      <td>{when(r.finished_at)}</td>
                      <td className="mono">{r.sim_days ? r.sim_days.join(", ") : "—"}</td>
                      <td className="mono">{num(r.new_rows)}</td>
                      <td className="mono">{num(r.new_fraud_rows)}</td>
                      <td className="mono">{r.winner || "—"}</td>
                      <td><Decision run={r} /></td>
                      <td className="mono">{r.duration_seconds != null ? `${r.duration_seconds}s` : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="panel">
          <div className="panel-header">
            <span className="panel-title">How to schedule it</span>
          </div>
          <div className="panel-body">
            <p className="page-sub" style={{ marginTop: 0 }}>
              While the app is running it schedules itself. On a server with several workers, switch that off
              with <span className="mono">MS_RETRAIN_INTERVAL_HOURS=0</span> and use cron instead.
            </p>
            <pre className="code-block">{CRON}</pre>
            <p className="context-note" style={{ margin: "12px 0 0" }}>
              A new model starts serving only after a person approves it, and every decision records which
              model made it.
            </p>
          </div>
        </section>
      </div>
    </>
  );
}
