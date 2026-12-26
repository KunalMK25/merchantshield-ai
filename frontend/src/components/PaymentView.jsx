import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { money } from "../utils/currency";
import { modelName, percent } from "../utils/names";
import { METHOD, actionLabel, clock, flagName, kindName, kindOf, toneOf, words } from "../utils/verdict";
import ErrorBanner from "./ErrorBanner";
import StoryScene from "./StoryScene";

const Fact = ({ name, children }) => <div><dt>{name}</dt><dd>{children}</dd></div>;

function headline(p) {
  const kind = kindOf(p), tone = toneOf(p);
  if (kind === "normal") return "Normal payment, allowed";
  const name = p.flags.length && tone !== "bad" ? `Possible ${kindName(kind).toLowerCase()}` : kindName(kind);
  return `${name}: ${tone === "bad" ? "stopped" : p.action === "STEP_UP_VERIFICATION" ? "extra check asked" : "allowed, being watched"}`;
}

function why(p) {
  if (p.flags.length) return `${p.flags.length > 1 ? `${p.flags.length} attack rules` : "An attack rule"} matched, so it was held back whatever the model thought. The model's own score is ${p.score} out of 100.`;
  const cut = Math.round(p.record.threshold * 100);
  if (p.action === "BLOCK") return `The model scored it ${p.score} out of 100. From 80 upwards a payment is stopped.`;
  if (p.record.rule === "MEDIUM_AMOUNT_ESCALATION") return `The model scored it ${p.score}. That is under the alert line of ${cut}, but the amount is large, so an extra check is asked.`;
  if (p.action === "STEP_UP_VERIFICATION") return `The model scored it ${p.score} out of 100, above the alert line of ${cut}.`;
  if (p.action === "ALLOW_WITH_MONITORING") return `The model scored it ${p.score}. That is under the alert line of ${cut} but higher than usual, so it goes through and is watched.`;
  return `The model scored it ${p.score} out of 100, well under the alert line of ${cut}.`;
}

function Reasons({ p }) {
  const most = Math.max(...p.reasons.map((r) => r.share), 0.01);
  return (
    <>
      <p>{why(p)} These facts moved the score most.</p>
      <ul className="reasons">{p.reasons.map((r) => (
        <li key={r.text} className={r.raises ? "raises" : "lowers"}>
          <span>{r.text}</span><em>{r.raises ? "raises risk" : "lowers risk"}</em>
          <i><motion.b initial={{ width: 0 }} animate={{ width: `${(r.share / most) * 100}%` }} transition={{ duration: 0.6 }} /></i>
        </li>))}
      </ul>
    </>
  );
}

const Checks = ({ p }) => (
  <ul className="checks">{p.checks.map((c) => (
    <li key={c.id} className={c.found ? "found" : ""}><strong>{flagName(c.id)}</strong><span>{c.found ? c.message : "No sign of it on this payment."}</span><em>{c.found ? "Found" : "Clear"}</em></li>))}
  </ul>
);

function Drift({ p }) {
  if (!p.usual.length) return <p>This is the customer&apos;s first payment, so there is nothing to compare it with yet.</p>;
  return (
    <>
      <p>Compared with {p.earlier_payments} earlier payments from this customer.</p>
      <div className="table-scroll"><table className="compare">
        <thead><tr><th>What</th><th>Usual</th><th>This payment</th></tr></thead>
        <tbody>{p.usual.map((u) => <tr key={u.what} className={u.odd ? "odd" : ""}><th>{u.what}</th><td>{u.money ? money(u.usual) : u.usual || "–"}</td><td className="strong">{u.money ? money(u.now) : u.now}{u.odd && ", unusual"}</td></tr>)}</tbody>
      </table></div>
    </>
  );
}

function Alert({ p }) {
  if (!p.alert) return <p>No alert was raised on {p.customer} that day.</p>;
  return (
    <>
      <p>{p.customer} has a {p.alert.severity} alert for the day: {p.alert.payments} payments totalling {money(p.alert.total)}. This is about the account, not only this payment.</p>
      <ul className="checks">{p.alert.signals.map((s) => <li key={s.label} className="found"><strong>{s.label}</strong><span>{s.detail}</span></li>)}</ul>
    </>
  );
}

const Record = ({ p }) => (
  <dl className="facts">
    <Fact name="Payment">{p.id}</Fact><Fact name="Time">{p.time}</Fact><Fact name="Customer">{p.customer}</Fact><Fact name="Receiver">{p.to}</Fact>
    <Fact name="Paid by">{METHOD[p.method] || p.method}</Fact><Fact name="For">{words(p.category)}</Fact><Fact name="Region">{p.record.region}</Fact>
    <Fact name="Device">{p.session.finished_on}</Fact><Fact name="Reference">{p.session.reference || "–"}</Fact><Fact name="Bank result">{p.record.status}</Fact>
    <Fact name="Scored by">{modelName(p.record.model)}, today&apos;s hero</Fact><Fact name="Model's estimate">{percent(p.record.probability)}</Fact>
    <Fact name="Alert line">{percent(p.record.threshold)}</Fact><Fact name="Decision">{actionLabel(p)}</Fact>
  </dl>
);

function panels(p) {
  const found = p.checks.filter((c) => c.found).length, odd = p.usual.filter((u) => u.odd).length;
  return [
    ["why", "Risk score", `${p.score} out of 100`, toneOf(p), Reasons],
    ["attacks", "Attacks", found ? `${found} found` : "None found", found ? toneOf(p) : "ok", Checks],
    ["drift", "Drift", odd ? `${odd} unlike usual` : "Like their usual", odd ? "mid" : "ok", Drift],
    ["alerts", "Alerts", p.alert ? `${p.alert.severity[0].toUpperCase()}${p.alert.severity.slice(1)}, on the account` : "None", p.alert ? (p.alert.severity === "critical" ? "bad" : "mid") : "ok", Alert],
    ["record", "Record", actionLabel(p), toneOf(p), Record],
  ];
}

// One payment, over the whole page. `onStep(-1 | 1)` moves through the list it was opened from.
export default function PaymentView({ id, onClose, onStep }) {
  const ref = useRef(null);
  const [state, setState] = useState({ p: null, error: null });
  const [open, setOpen] = useState("why");
  useEffect(() => { const d = ref.current; if (!d.open) d.showModal(); return () => d.close(); }, []);
  useEffect(() => {
    let on = true;
    api.getPayment(id).then((p) => { if (on) { setState({ p, error: null }); setOpen(p.flags.length ? "attacks" : kindOf(p) === "unusual" ? "drift" : "why"); ref.current?.scrollTo(0, 0); } })
      .catch((e) => on && setState({ p: null, error: e instanceof ApiError ? e.message : "Could not load this payment." }));
    return () => { on = false; };
  }, [id]);
  const { p, error } = state, tiles = p ? panels(p) : [], Panel = tiles.find(([k]) => k === open)?.[4];
  return (
    <dialog ref={ref} className={`payment tone-${p ? toneOf(p) : "none"}`} aria-label="Payment details" onCancel={(e) => { e.preventDefault(); onClose(); }}
      onClick={(e) => e.target === ref.current && onClose()}
      onKeyDown={(e) => { if (e.key === "ArrowLeft") onStep(-1); if (e.key === "ArrowRight") onStep(1); }}>
      <div className="payment-bar">
        <button type="button" className="btn btn-ghost" onClick={() => onStep(-1)}>Previous</button>
        <button type="button" className="btn btn-ghost" onClick={() => onStep(1)}>Next</button>
        <button type="button" className="btn btn-ghost payment-close" onClick={onClose}>Close</button>
      </div>
      {error && <ErrorBanner message="Could not open this payment." detail={error} />}
      {p && (
        <>
          <header className="payment-head">
            <h1>{headline(p)}</h1>
            <p><strong>{money(p.amount)}</strong> from {p.customer} to {p.to}, {clock(p.time)}, {METHOD[p.method] || p.method}, {words(p.category)}</p>
          </header>
          <StoryScene payment={p} />
          <div className="tiles" role="tablist" aria-label="About this payment">
            {tiles.map(([key, name, value, tone]) => (
              <button key={key} type="button" role="tab" id={`tab-${key}`} aria-controls="payment-panel" aria-selected={open === key} className={`tile tone-${tone}${open === key ? " on" : ""}`} onClick={() => setOpen(key)}><span>{name}</span><strong>{value}</strong></button>
            ))}
          </div>
          <AnimatePresence mode="wait" initial={false}>
            <motion.section key={`${p.id}-${open}`} id="payment-panel" role="tabpanel" aria-labelledby={`tab-${open}`} className="payment-panel" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.16 }}><Panel p={p} /></motion.section>
          </AnimatePresence>
        </>
      )}
    </dialog>
  );
}
