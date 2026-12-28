import { useMemo, useState } from "react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import { DECISIONS } from "../utils/analyst";
import { money } from "../utils/currency";
import { count, day as dayName } from "../utils/names";
import { METHOD, actionLabel, clock, flagName, kindName, toneOf } from "../utils/verdict";
import ErrorBanner from "./ErrorBanner";
import PaymentView from "./PaymentView";

const GROUPS = [["waiting", "Waiting for a person", "all"], ...Object.entries(DECISIONS).map(([id, [, done, tone]]) => [id, done, tone])];
const EMPTY = { waiting: "Every payment has a decision.", approve: "Nothing approved yet.", deny: "Nothing denied yet.", investigate: "Nothing under investigation." };
const reason = (p) => (p.flags.length ? p.flags.map(flagName).join(", ") : p.alert ? `${kindName("unusual")}, account alert` : kindName("unusual"));

// Every yellow and red payment of the day, red and riskiest first, until a person has decided on it
export default function ReviewPage({ reviews, onReviewed }) {
  const { data: day, error } = useLoad(api.getLivePayments);
  const [group, setGroup] = useState("waiting");
  const [openId, setOpenId] = useState(null);
  const risky = useMemo(() => (day?.payments || []).filter((p) => toneOf(p) !== "ok")
    .sort((a, b) => (toneOf(b) === "bad") - (toneOf(a) === "bad") || b.score - a.score || b.amount - a.amount), [day]);
  const groupOf = (p) => reviews[p.id]?.decision || "waiting";
  const rows = risky.filter((p) => groupOf(p) === group);

  const step = (by) => {
    const at = rows.findIndex((p) => p.id === openId);
    if (rows.length) setOpenId(rows[(Math.max(at, 0) + by + rows.length) % rows.length].id);
  };
  // After a decision, move on to the next payment in the same list
  const decided = async () => {
    const at = rows.findIndex((p) => p.id === openId), left = rows.filter((p) => p.id !== openId);
    await onReviewed();
    setOpenId(left.length ? left[Math.min(Math.max(at, 0), left.length - 1)].id : null);
  };

  return (
    <>
      <header className="page-head">
        <h1 className="page-title">Human review</h1>
        <p className="page-sub">The system only recommends. A person has the final say on every payment it questioned or stopped{day?.date ? ` on ${dayName(day.date)}` : ""}. Each decision is kept with a name and time. Payments here are simulated, so no real money moves.</p>
      </header>
      {error && <ErrorBanner message="Could not load the payments." detail={error} />}
      <div className="tone-keys" role="group" aria-label="Show">
        {GROUPS.map(([id, label, tone]) => (
          <button key={id} type="button" className={`tone-key tone-${tone}${group === id ? " on" : ""}`} aria-pressed={group === id} onClick={() => setGroup(id)}><strong>{day ? count(risky.filter((p) => groupOf(p) === id).length) : "–"}</strong><span>{label}</span></button>
        ))}
      </div>
      <p className="pay-count review-count" role="status">{day && (rows.length ? "Riskiest first. Open one to see the evidence and decide." : EMPTY[group])}</p>
      <ul className="pay-rows">
        {rows.map((p) => (
          <li key={p.id}><button type="button" className={`pay-row review-row tone-${toneOf(p)}`} onClick={() => setOpenId(p.id)}>
            <span className="t">{clock(p.time)}</span><span className="who">{p.customer} <i aria-label="to">→</i> {p.to}</span><span className="amt">{money(p.amount)}</span>
            <span className="why">{reason(p)}</span><span className="cat">{reviews[p.id] ? `By ${reviews[p.id].decided_by}` : `${actionLabel(p)}, ${METHOD[p.method] || p.method}`}</span>
            <span className="sc"><b style={{ width: `${Math.max(p.score, 2)}%` }} /><em>{p.score}</em></span>
          </button></li>
        ))}
      </ul>
      {openId && <PaymentView id={openId} onClose={() => setOpenId(null)} onStep={step} payments={day.payments} review={reviews[openId]} onDecided={decided} />}
    </>
  );
}
