import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, animate, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { money } from "../utils/currency";
import { LEVEL_VAR, prefersStill } from "../utils/engraving";
import ErrorBanner from "./ErrorBanner";
import PaymentStage from "./PaymentStage";

const ACTION = { ALLOW: "Allow", ALLOW_WITH_MONITORING: "Allow and watch", STEP_UP_VERIFICATION: "Ask for a check", BLOCK: "Block and review" };
const LEVEL = { LOW: "Low risk", MEDIUM: "Medium risk", HIGH: "High risk", CRITICAL: "Critical risk" };
const TRAVEL_MS = 1900;                  // time the payment needs to reach the rosette
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

function Score({ value }) {
  const ref = useRef(null);
  const shown = useRef(0);
  useEffect(() => {
    const run = animate(shown.current, value, {
      duration: prefersStill() ? 0 : 0.9, ease: "easeOut",
      onUpdate: (v) => { shown.current = v; if (ref.current) ref.current.textContent = Math.round(v); },
    });
    return () => run.stop();
  }, [value]);
  return <span ref={ref}>0</span>;
}

export default function LivePage({ theme, onEvaluated }) {
  const [day, setDay] = useState(null);
  const [scenarios, setScenarios] = useState([]);
  const [error, setError] = useState(null);
  const [active, setActive] = useState(null);      // the scenario being shown
  const [result, setResult] = useState(null);
  const [focus, setFocus] = useState(null);
  const [busy, setBusy] = useState(false);
  const [ledger, setLedger] = useState([]);

  useEffect(() => {
    Promise.all([api.getLivePayments(), api.getThreatScenarios()])
      .then(([d, s]) => { setDay(d); setScenarios(s.scenarios); })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load live payments."));
  }, []);

  const addToLedger = useCallback((p) => setLedger((rows) => [{ ...p, row: `${p.id}-${Date.now()}` }, ...rows].slice(0, 7)), []);

  async function launch(s) {
    setBusy(true); setError(null); setActive(s); setResult(null);
    const t = s.request.transaction;
    const started = { key: `${s.id}-${Date.now()}`, id: t.transaction_id, amount: t.amount, category: s.title, time: t.timestamp };
    try {
      const r = await api.evaluateTransaction({ ...s.request, source: "demo" });
      const scored = { ...started, action: r.action, score: null };
      setFocus(scored);
      await wait(prefersStill() ? 0 : TRAVEL_MS);
      // A named attack lifts the picture even when the model alone is calm, so the rosette matches the action
      const lifted = r.threats.length ? Math.max(r.risk_score, r.action === "BLOCK" ? 90 : 60) : r.risk_score;
      setFocus({ ...scored, score: lifted });
      setResult(r);
      addToLedger({ ...started, score: r.risk_score, level: r.risk_category, action: r.action });
      onEvaluated?.();
    } catch (e) {
      setFocus(null);
      setError(e instanceof ApiError ? e.message : "Could not score this payment.");
    } finally {
      setBusy(false);
    }
  }

  const txn = active?.request.transaction;
  const payments = day?.payments || [];
  return (
    <div className="live">
      <div className="live-stage">
        <PaymentStage payments={payments} focus={focus} theme={theme} onPass={addToLedger} />
        <div className="live-label in"><strong>Payments in</strong>{day?.date ? `Sample from ${day.date}` : "Waiting for the first daily run"}</div>
        <div className="live-label out"><strong>Allowed</strong>They carry on</div>
        <div className="live-label held"><strong>Held for a check</strong></div>
        <div className="live-score">
          {result ? (
            <>
              <div className="live-number"><Score value={result.risk_score} /></div>
              <div className="live-level" style={{ color: `var(${LEVEL_VAR[result.risk_category]})` }}>{LEVEL[result.risk_category]}</div>
            </>
          ) : <div className="live-level">{busy ? "Checking" : "Ready"}</div>}
        </div>
      </div>

      <div className="launcher" role="group" aria-label="Send a payment">
        {scenarios.map((s) => (
          <motion.button key={s.id} type="button" whileTap={{ scale: 0.97 }} disabled={busy} onClick={() => launch(s)}
            className={`launch${s.id === "normal" ? "" : " attack"}${active?.id === s.id ? " on" : ""}`}>
            {s.title}
          </motion.button>
        ))}
      </div>

      <div className="live-detail">
        <section aria-live="polite">
          {error && <ErrorBanner message="Live view problem." detail={error} />}
            <motion.div key={`${active?.id || "start"}-${result ? "done" : "wait"}`} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }}>
              <h1>{!active ? "Launch an attack and watch it get caught" : !result ? active.title : `${active.title}: ${ACTION[result.action].toLowerCase()}`}</h1>
              <p className="live-story">{active ? active.story : "Pick a payment above. It is scored by the model that is serving now, checked against the attack rules, and either passes or drops out."}</p>
              {result && (
                <>
                  <dl className="facts">
                    <div><dt>Amount</dt><dd>{money(txn.amount)}</dd></div>
                    <div><dt>Model&apos;s fraud estimate</dt><dd>{(result.fraud_probability * 100).toFixed(1)}%</dd></div>
                    <div><dt>Recommended action</dt><dd>{ACTION[result.action]}</dd></div>
                  </dl>
                  <motion.ul className="flag-list" initial="off" animate="on" variants={{ on: { transition: { staggerChildren: 0.12 } } }}>
                    {(result.threats.length ? result.threats.map((t) => [t.name, t.message]) : result.reasons.slice(0, 3).map((r) => [null, r])).map(([name, text]) => (
                      <motion.li key={text} variants={{ off: { opacity: 0, x: -12 }, on: { opacity: 1, x: 0 } }}>{name && <strong>{name}</strong>}<span>{text}</span></motion.li>
                    ))}
                  </motion.ul>
                </>
              )}
            </motion.div>
        </section>

        <section>
          <h2>Just checked</h2>
          {payments.length === 0 && ledger.length === 0 && <p className="live-story">Payments appear here after the first daily run.</p>}
          <ul className="ledger">
            <AnimatePresence initial={false}>
              {ledger.map((p) => (
                <motion.li key={p.row} layout="position" initial={{ opacity: 0, y: -14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.25 }}>
                  <span>{String(p.time).slice(11, 16)}</span>
                  <span className="what">{p.category.replace(/_/g, " ")}{p.action !== "ALLOW" && `, ${ACTION[p.action].toLowerCase()}`}</span>
                  <span>{money(p.amount)}</span>
                  <span className={`score lv-${p.level}`}>{p.score}</span>
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        </section>
      </div>
    </div>
  );
}
