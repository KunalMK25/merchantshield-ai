import { useEffect, useState, useCallback } from "react";
import { MotionConfig, motion } from "motion/react";
import { api, ApiError } from "./api/client";
import TransactionForm from "./components/TransactionForm";
import RiskResultCard from "./components/RiskResultCard";
import ExplanationPanel from "./components/ExplanationPanel";
import AuditLogTable from "./components/AuditLogTable";
import ModelInfoPanel from "./components/ModelInfoPanel";
import ErrorBanner from "./components/ErrorBanner";
import TopBar from "./components/TopBar";
import { RECORDS } from "./utils/names";
import LivePage from "./components/LivePage";
import HeroPage from "./components/HeroPage";
import AttacksPage from "./components/AttacksPage";
import StatCard from "./components/StatCard";
import RegistryPage from "./components/RegistryPage";
import RetrainPage from "./components/RetrainPage";
import DriftPage from "./components/DriftPage";
import AlertsPage from "./components/AlertsPage";
import { useTheme } from "./hooks/useTheme";
import { setCurrency } from "./utils/currency";
import "@fontsource/libre-caslon-display";
import "@fontsource-variable/archivo/wdth.css";
import "./styles/App.css";
import "./styles/shell.css";

const VIEWS = ["live", "hero", "attacks", "evaluate", "monitor", "registry", "retrain", "drift", "alerts"];

// Each page has its own URL (#/alerts), so refresh, back and shared links land on the same page.
function viewFromHash() {
  const id = window.location.hash.replace(/^#\/?/, "").split("?")[0];
  return VIEWS.includes(id) ? id : "live";
}

export default function App() {
  const { theme, toggle } = useTheme();
  const [view, setView] = useState(viewFromHash);

  useEffect(() => {
    const onHash = () => setView(viewFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = useCallback((id) => {
    if (window.location.hash !== `#/${id}`) window.location.hash = `/${id}`;
    setView(id);
  }, []);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);

  const [modelInfo, setModelInfo] = useState(null);
  const [modelInfoError, setModelInfoError] = useState(null);
  const [modelInfoLoading, setModelInfoLoading] = useState(true);

  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [currentPayload, setCurrentPayload] = useState(null);  // V2: track payload for history visualization
  const [evaluateLoading, setEvaluateLoading] = useState(false);
  const [evaluateError, setEvaluateError] = useState(null);

  const [alertCount, setAlertCount] = useState(0);

  const [auditEntries, setAuditEntries] = useState(null);
  const [auditLoading, setAuditLoading] = useState(true);
  const [auditError, setAuditError] = useState(null);

  const loadHealth = useCallback(async () => {
    try {
      const data = await api.getHealth();
      setCurrency(data.currency);
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof ApiError ? err.message : "Unknown error");
    }
  }, []);

  const loadModelInfo = useCallback(async () => {
    setModelInfoLoading(true);
    try {
      const data = await api.getModelInfo();
      setModelInfo(data);
      setModelInfoError(null);
    } catch (err) {
      setModelInfo(null);
      setModelInfoError(err instanceof ApiError ? err.message : "Unknown error");
    } finally {
      setModelInfoLoading(false);
    }
  }, []);

  const loadAuditLog = useCallback(async () => {
    setAuditLoading(true);
    try {
      const data = await api.getAuditLog(20);
      setAuditEntries(data);
      setAuditError(null);
    } catch (err) {
      setAuditError(err instanceof ApiError ? err.message : "Unknown error");
    } finally {
      setAuditLoading(false);
    }
  }, []);

  const loadAlertCount = useCallback(async () => {
    try {
      const s = await api.getCaseSummary();
      setAlertCount((s.open_critical || 0) + (s.open_high || 0));
    } catch {
      /* the queue is optional; the badge simply stays hidden */
    }
  }, []);

  useEffect(() => {
    loadAlertCount();
    const t = setInterval(loadAlertCount, 30000);
    return () => clearInterval(t);
  }, [loadAlertCount]);

  useEffect(() => {
    loadHealth();
    loadModelInfo();
    loadAuditLog();
  }, [loadHealth, loadModelInfo, loadAuditLog]);

  async function handleEvaluate(payload) {
    setEvaluateLoading(true);
    setEvaluateError(null);
    setResult(null);
    setExplanation(null);
    setCurrentPayload(payload);  // V2: store for history visualization
    try {
      // /risk/evaluate: the authoritative decision (runs the decision engine + audit write)
      // /risk/explain: same underlying model/SHAP computation, used to obtain raw
      //   per-feature contributions for the visual breakdown — both call real endpoints;
      //   nothing is duplicated or recomputed client-side.
      const [evaluateResult, explainResult] = await Promise.all([
        api.evaluateTransaction(payload),
        api.explainTransaction(payload),
      ]);
      setResult(evaluateResult);
      setExplanation({
        header: evaluateResult.explanation_header,
        reasons: evaluateResult.reasons,
        contributions: explainResult.contributions,
      });
      loadAuditLog();
    } catch (err) {
      setEvaluateError(
        err instanceof ApiError
          ? err.message
          : "Unexpected error while evaluating the transaction."
      );
    } finally {
      setEvaluateLoading(false);
    }
  }

  const isOk = health?.status === "ok" && health?.model_loaded;
  const modelVersion = health?.model_version || modelInfo?.model_version || "—";
  // Registry champions are labelled "algorithm@run_id"; show the algorithm big and the run small.
  const [modelName, modelRun] = String(modelVersion).split("@");
  const threshold = modelInfo?.decision_threshold ?? "—";
  const m = modelInfo?.test_metrics_at_frozen_threshold;
  const pct = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—");

  const status = healthError
    ? { tone: "degraded", label: "API unreachable" }
    : isOk
      ? { tone: "ok", label: "Model running" }
      : { tone: "degraded", label: "Model degraded" };

  const modelStats = (
    <div className="stat-row">
      <StatCard label="Model" value={modelName} hint={modelRun ? `Run ${modelRun}` : "Active classifier"} />
      <StatCard label="Threshold" value={threshold} hint="Cost-optimised cut-off" />
      <StatCard label="Precision" value={pct(m?.precision)} hint="Held-out test set" />
      <StatCard label="Recall" value={pct(m?.recall)} hint="Fraud caught" tone="good" />
    </div>
  );

  useEffect(() => { window.scrollTo(0, 0); }, [view]);

  return (
    <MotionConfig reducedMotion="user">
    <div className="app-shell">
      <TopBar view={view} onNavigate={navigate} theme={theme} onToggleTheme={toggle} status={status} alertCount={alertCount} />

      {view === "live" ? <main><LivePage theme={theme} onEvaluated={loadAuditLog} /></main> : (
      <motion.main key={view} className="main-col" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
        {RECORDS.some(([id]) => id === view) && (
          <div className="subnav" role="group" aria-label="Records">
            {RECORDS.map(([id, label]) => (
              <button key={id} type="button" className={`btn btn-ghost${view === id ? " active" : ""}`} aria-pressed={view === id} onClick={() => navigate(id)}>{label}</button>
            ))}
          </div>
        )}
        {view === "hero" && <HeroPage theme={theme} />}
        {view === "attacks" && <AttacksPage />}
        {view === "evaluate" && (
          <>
            <header className="page-head">
              <h1 className="page-title">Evaluate a transaction</h1>
              <p className="page-sub">
                Score a payment, see which signals drove the risk, and record the recommended action.
              </p>
            </header>
            {modelStats}
            <div className="main-grid">
              <TransactionForm onSubmit={handleEvaluate} isSubmitting={evaluateLoading} />
              <div className="stack">
                {evaluateError && (
                  <ErrorBanner
                    message="Could not evaluate this transaction."
                    detail={evaluateError}
                  />
                )}
                <RiskResultCard result={result} isLoading={evaluateLoading} />
                <ExplanationPanel
                  explanation={explanation}
                  isLoading={evaluateLoading}
                  payload={currentPayload}
                />
              </div>
            </div>
          </>
        )}

        {view === "monitor" && (
          <>
            <header className="page-head">
              <h1 className="page-title">Model &amp; audit trail</h1>
              <p className="page-sub">
                What the model was trained on, how it performed, and every decision it has made.
              </p>
            </header>
            {modelStats}
            <div className="stack">
              <ModelInfoPanel
                modelInfo={modelInfo}
                isLoading={modelInfoLoading}
                error={modelInfoError}
              />
              <AuditLogTable
                entries={auditEntries}
                isLoading={auditLoading}
                error={auditError}
                onRefresh={loadAuditLog}
              />
            </div>
          </>
        )}
        {view === "registry" && <RegistryPage />}
        {view === "retrain" && <RetrainPage />}
        {view === "drift" && <DriftPage />}
        {view === "alerts" && <AlertsPage onChanged={loadAlertCount} />}
      </motion.main>
      )}
      <p className="foot-note">Final-year project on simulated payments. It recommends; people decide. Not connected to any bank or payment company.</p>
    </div>
    </MotionConfig>
  );
}
