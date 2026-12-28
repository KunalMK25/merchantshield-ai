import { useEffect, useRef, useState, useCallback } from "react";
import { MotionConfig, motion } from "motion/react";
import { api, ApiError } from "./api/client";
import TransactionForm from "./components/TransactionForm";
import RiskResultCard from "./components/RiskResultCard";
import ExplanationPanel from "./components/ExplanationPanel";
import ErrorBanner from "./components/ErrorBanner";
import TopBar from "./components/TopBar";
import { modelName, percent } from "./utils/names";
import InfoPage from "./components/InfoPage";
import LivePage from "./components/LivePage";
import HeroPage from "./components/HeroPage";
import ReviewPage from "./components/ReviewPage";
import StatCard from "./components/StatCard";
import { useTheme } from "./hooks/useTheme";
import { setCurrency } from "./utils/currency";
import "@fontsource-variable/archivo/wdth.css";
import "./styles/App.css";
import "./styles/shell.css";

const SECTIONS = ["attacks", "drift", "alerts", "records"];

// Each page has its own URL, so refresh, back and shared links land on the same place:
// #/live, #/live/<payment>, #/evaluate, #/hero, #/info/<section>, #/review
function placeFromHash() {
  const [view, rest] = window.location.hash.replace(/^#\/?/, "").split("/");
  if (view === "info") return { view, section: SECTIONS.includes(rest) ? rest : "attacks" };
  if (SECTIONS.includes(view)) return { view: "info", section: view };        // links from before the pages were joined
  if (["evaluate", "hero", "review"].includes(view)) return { view };
  return { view: "live", payment: view === "live" && rest ? decodeURIComponent(rest) : null };
}

export default function App() {
  const { theme, toggle } = useTheme();
  const [place, setPlace] = useState(placeFromHash);
  const { view } = place;

  useEffect(() => {
    const onHash = () => setPlace(placeFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = useCallback((path) => { window.location.hash = `/${path}`; }, []);
  const openPayment = useCallback((id) => navigate(id ? `live/${encodeURIComponent(id)}` : "live"), [navigate]);
  const openSection = useCallback((id) => navigate(`info/${id}`), [navigate]);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);

  const [modelInfo, setModelInfo] = useState(null);

  const [result, setResult] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [currentPayload, setCurrentPayload] = useState(null);  // V2: track payload for history visualization
  const [evaluateLoading, setEvaluateLoading] = useState(false);
  const [evaluateError, setEvaluateError] = useState(null);

  const [alertCount, setAlertCount] = useState(0);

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
    try { setModelInfo(await api.getModelInfo()); } catch { setModelInfo(null); }
  }, []);

  const loadAlertCount = useCallback(async () => {
    try {
      const s = await api.getCaseSummary();
      setAlertCount((s.open_critical || 0) + (s.open_high || 0));
    } catch {
      /* the queue is optional; the badge simply stays hidden */
    }
  }, []);

  const [reviews, setReviews] = useState({ waiting: 0, byPayment: {} });
  const loadReviews = useCallback(async () => {
    try {
      const { waiting, reviews: made } = await api.getReviews();
      setReviews({ waiting, byPayment: Object.fromEntries(made.map((r) => [r.payment_id, r])) });
    } catch { /* the last known decisions stay on screen */ }
  }, []);

  useEffect(() => {
    const load = () => { loadAlertCount(); loadReviews(); };
    load();
    const t = setInterval(load, 30000);
    return () => clearInterval(t);
  }, [loadAlertCount, loadReviews]);

  // A tab left open moves on to a new night by itself: a new edition loads Live, Daily hero and Human review afresh.
  // It waits while a payment is open, so nothing disappears under the reader.
  const [edition, setEdition] = useState(0);
  const latestRun = useRef(null);
  useEffect(() => {
    if (place.payment) return undefined;
    const check = async () => {
      try {
        const id = (await api.getRetrainStatus()).last_run?.job_id;
        if (id && latestRun.current && id !== latestRun.current) setEdition((n) => n + 1);
        if (id) latestRun.current = id;
      } catch { /* the next check tries again */ }
    };
    check();
    const t = setInterval(check, 5 * 60_000);
    return () => clearInterval(t);
  }, [place.payment]);

  useEffect(() => {
    loadHealth();
    loadModelInfo();      // again on every page and every night, since the hero can change
  }, [loadHealth, loadModelInfo, view, edition]);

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
  const [hero] = String(modelInfo?.model_version || health?.model_version || "").split("@");
  const m = modelInfo?.test_metrics_at_frozen_threshold;

  const status = healthError
    ? { tone: "degraded", label: "API unreachable" }
    : isOk
      ? { tone: "ok", label: "Model running" }
      : { tone: "degraded", label: "Model degraded" };

  const modelStats = (
    <section aria-label="Today's hero model">
      <div className="stat-row">
        <StatCard label="Today's hero scores this" value={modelName(hero)} hint={<a href="#/hero">See why it was picked</a>} />
        <StatCard label="Precision" value={percent(m?.precision)} hint="Alerts that were really fraud" />
        <StatCard label="Recall" value={percent(m?.recall)} hint="Fraud that was caught" />
        <StatCard label="F1 score" value={percent(m?.f1)} hint="Precision and recall together" />
        <StatCard label="Alert line" value={percent(modelInfo?.decision_threshold)} hint="Scores above this raise an alert" />
      </div>
      <p className="stat-note">Measured on ten days of simulated payments the model did not learn from.</p>
    </section>
  );

  useEffect(() => { window.scrollTo(0, 0); }, [view, place.section]);

  return (
    <MotionConfig reducedMotion="user">
    <div className="app-shell">
      <TopBar view={view} onNavigate={navigate} theme={theme} onToggleTheme={toggle} status={status} alertCount={alertCount} waiting={reviews.waiting} />

      {view === "live" ? <main><LivePage key={edition} openId={place.payment} onOpen={openPayment} reviews={reviews.byPayment} onReviewed={loadReviews} /></main> : (
      <motion.main key={view} className="main-col" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
        {view === "hero" && <HeroPage key={edition} theme={theme} />}
        {view === "review" && <ReviewPage key={edition} reviews={reviews.byPayment} onReviewed={loadReviews} />}
        {view === "info" && <InfoPage section={place.section} onSection={openSection} alertCount={alertCount} onAlertsChanged={loadAlertCount} />}
        {view === "evaluate" && (
          <>
            <header className="page-head">
              <h1 className="page-title">Score a payment</h1>
              <p className="page-sub">
                Try a payment of your own. Whichever model is today&apos;s hero scores it.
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
                  calm={result?.action === "ALLOW"}
                />
              </div>
            </div>
          </>
        )}

      </motion.main>
      )}
      <p className="foot-note">Final-year project on simulated payments. It recommends; people decide. Not connected to any bank or payment company.</p>
    </div>
    </MotionConfig>
  );
}
