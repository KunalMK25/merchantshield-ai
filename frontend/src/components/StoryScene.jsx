import { motion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { money } from "../utils/currency";
import { TONE, kindOf, toneOf } from "../utils/verdict";

const PLAIN = "#e9ecf0";
const short = (id) => (id && id.length > 18 ? `${id.slice(0, 16)}…` : id || "");

function Track({ points, color, from, time, dashed }) {
  const d = points.map(([x, y], i) => `${i ? "L" : "M"}${x} ${y}`).join("");
  if (dashed) return <motion.path d={d} stroke={color} strokeWidth="2" strokeDasharray="6 7" fill="none" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: from, duration: 0.3 }} />;
  return <motion.path d={d} stroke={color} strokeWidth="2.5" fill="none" initial={{ pathLength: 0, opacity: 0 }} animate={{ pathLength: 1, opacity: 1 }}
    transition={{ pathLength: { delay: from, duration: time, ease: "easeInOut" }, opacity: { delay: from, duration: 0.01 } }} />;
}

function Pulse({ points, color, from, time }) {
  const steps = points.slice(1).map(([x, y], i) => Math.hypot(x - points[i][0], y - points[i][1]));
  const total = steps.reduce((a, b) => a + b, 0) || 1;
  const times = steps.reduce((t, s) => [...t, t[t.length - 1] + s / total], [0]);
  return <motion.circle r="7" fill={color} initial={{ cx: points[0][0], cy: points[0][1], opacity: 0 }}
    animate={{ cx: points.map((p) => p[0]), cy: points.map((p) => p[1]), opacity: 1 }}
    transition={{ cx: { delay: from, duration: time, times, ease: "linear" }, cy: { delay: from, duration: time, times, ease: "linear" }, opacity: { delay: from, duration: 0.05 } }} />;
}

function Spot({ at: [x, y], title, detail, color = PLAIN, from = 0, square, below = true, alarm }) {
  const line = below ? 34 : -44;
  return (
    <motion.g initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: from, duration: 0.3 }}>
      {alarm && <motion.circle cx={x} cy={y} fill="none" stroke={color} initial={{ r: 12, opacity: 0.9 }} animate={{ r: 34, opacity: 0 }} transition={{ delay: from, duration: 1.3, repeat: Infinity }} />}
      {square ? <rect x={x - 9} y={y - 15} width="18" height="30" rx="3" fill="#0b0c0f" stroke={color} strokeWidth="2.5" /> : <circle cx={x} cy={y} r="11" fill="#0b0c0f" stroke={color} strokeWidth="2.5" />}
      <text x={x} y={y + line} textAnchor="middle" fill={color} fontWeight="650" fontSize="15">{title}</text>
      {detail && <text x={x} y={y + line + 18} textAnchor="middle" fill="#aab1bb" fontSize="13">{detail}</text>}
    </motion.g>
  );
}

// The check itself: opens for an allowed payment, closes in front of a stopped one
function Gate({ at: [x, y], tone, score, from }) {
  const color = TONE[tone];
  return (
    <g>
      <circle cx={x} cy={y} r="31" fill="#0b0c0f" stroke="#3a3f47" strokeWidth="2" />
      <motion.circle cx={x} cy={y} r="31" fill="none" stroke={color} strokeWidth="4" initial={{ pathLength: 0, rotate: -90 }} animate={{ pathLength: Math.max(score, 3) / 100, rotate: -90 }} transition={{ delay: from, duration: 0.6 }} />
      <motion.text x={x} y={y + 7} textAnchor="middle" fill={color} fontSize="21" fontWeight="650" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: from + 0.2 }}>{score}</motion.text>
      {tone !== "ok" && <motion.line x1={x + 46} x2={x + 46} stroke={color} strokeWidth="5" initial={{ y1: y, y2: y }} animate={{ y1: y - 34, y2: y + 34 }} transition={{ delay: from + 0.3, duration: 0.25 }} />}
    </g>
  );
}

function scene(kind, p, narrow) {
  const w = narrow ? 420 : 960, h = narrow ? 330 : 290, mid = narrow ? 165 : 140;
  const a = [narrow ? 62 : 90, mid], gate = [narrow ? 262 : 640, mid], b = [narrow ? 364 : 860, mid], x = [narrow ? 160 : 350, narrow ? 70 : 62], low = [x[0], mid + (narrow ? 82 : 76)];
  const s = p.session, tone = toneOf(p), to = short(p.to), amount = money(p.amount);
  const stopAt = [gate[0] - 33, mid], after = [gate[0] + 33, mid];
  const base = { w, h, gate, exit: [after, [b[0] - 11, mid]] };
  const pay = (points, color, from, time = 1) => [<Track key={`t${from}`} points={points} color={color} from={from} time={time} />, <Pulse key={`p${from}`} points={points} color={color} from={from} time={time} />];
  const me = <Spot key="me" at={a} title="Customer" detail={short(p.customer)} />;
  const end = (title = "Receiver", detail = to, color) => <Spot key="end" at={b} title={title} detail={detail} color={color} />;
  const bad = TONE[tone];      // yellow while it is only questioned, red once it is stopped
  const wasAmount = s.first_amount != null && Math.abs(s.first_amount - p.amount) > 0.01, wasReceiver = s.first_receiver && s.first_receiver !== p.to;

  switch (kind) {
    case "changed_midway": return { ...base, score: 2.2, parts: [pay([a, x], PLAIN, 0.2, 0.7), pay([x, stopAt], bad, 1.2, 0.9), me,
      <Spot key="x" at={x} title="Changed on the way" color={bad} from={0.8} alarm below={false} />, end("Would reach", to, wasReceiver ? bad : PLAIN)],
      steps: [`The customer first saw ${money(s.first_amount ?? p.amount)}${s.first_receiver ? ` to ${s.first_receiver}` : ""}.`,
        `By the end it was ${amount} to ${p.to}.`, wasReceiver && wasAmount ? "Both the receiver and the amount were changed." : wasReceiver ? "The receiver was changed." : "The amount was changed."] };
    case "copied_payment": {
      const second = [[a[0], mid + 16], [gate[0] - 33, mid + 16]];
      return { ...base, score: 2.6, parts: [pay([a, stopAt], PLAIN, 0.2, 0.8), <Track key="first" points={[after, b]} color={PLAIN} from={1} time={0.4} />, pay(second, bad, 1.6, 0.9),
        <Spot key="copy" at={low} title="Same reference again" detail={s.reference} color={bad} from={1.6} />, me, end()],
        steps: ["A payment with this reference had already gone through.", `Then ${amount} was sent with the same reference.`, "A reference should be used only once, so this looks like a copy."] };
    }
    case "fake_request": return { ...base, score: 2.6, parts: [<Track key="ask" points={[low, a]} color={bad} from={0.3} dashed />, <Pulse key="askp" points={[low, a]} color={bad} from={0.3} time={0.9} />, pay([a, stopAt], bad, 1.5, 0.9), me,
      <Spot key="x" at={low} title="Asks for money" detail={to} color={bad} alarm />, end("Same person", to, bad)],
      steps: ["The customer had just made a real payment.", `Minutes later ${p.to} asked for ${amount}.`, "The customer has never paid them before, so the request may be fake."] };
    case "unsafe_redirect": return { ...base, score: 2.3, parts: [<Track key="right" points={[a, x, stopAt]} color="#59606b" from={0} dashed />, pay([a, low], bad, 0.4, 0.8), pay([low, stopAt], bad, 1.3, 0.8), me,
      <Spot key="ok" at={x} title="Known payment page" color="#aab1bb" below={false} />, <Spot key="x" at={low} title="Unknown page" detail={s.page} color={bad} from={0.9} alarm />, end()],
      steps: ["The payment should finish on a known payment page.", `It finished on ${s.page || "an unknown page"} instead.`, "A look-alike page can steal the payment or its details."] };
    case "device_switch": return { ...base, score: 2.6, parts: [pay([a, x], PLAIN, 0.2, 0.7), <Track key="hop" points={[x, low]} color={bad} from={1} dashed />, pay([low, stopAt], bad, 1.5, 0.9), me,
      <Spot key="one" at={x} title="Started here" detail={null} square below={false} />, <Spot key="two" at={low} title="Finished on another device" detail={short(s.finished_on)} color={bad} from={1} square alarm />, end()],
      steps: [`The payment was started on ${short(s.started_on) || "one device"}.`, `It was finished on ${short(s.finished_on)}.`, "Someone else may have taken over in the middle."] };
    default: return { ...base, score: 1.2, parts: [pay([a, stopAt], PLAIN, 0.2, 1), me, end()],
      steps: [`${amount} goes from ${p.customer} to ${p.to}.`, "The model and the five attack rules check it.", tone === "ok" ? "Nothing looks out of place, so it carries on." : "Something looks out of place, so it waits."] };
  }
}

// Behaviour that moved away from the customer's usual: each mark slides as far as it differs
function Drift({ p, narrow }) {
  const rows = p.usual.filter((u) => u.odd || ["Amount", "Device", "Region", "Payments in the last 24 hours"].includes(u.what));
  const w = narrow ? 420 : 960, h = 60 + rows.length * 58, left = narrow ? 20 : 230, right = w - (narrow ? 20 : 210), band = left + (right - left) * 0.16;
  const show = (u) => (u.money ? money(u.now) : u.now);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label="How this payment differs from the customer's usual behaviour">
      <rect x={left} y="30" width={(band - left) * 2} height={h - 44} fill="rgba(255,255,255,.05)" />
      <text x={band} y="20" textAnchor="middle" fill="#aab1bb" fontSize="13">Usual for them</text>
      {rows.map((u, i) => {
        const y = 66 + i * 58, color = u.odd ? TONE[toneOf(p)] : TONE.ok, x = u.odd ? right - 14 : band + 8;
        return (
          <g key={u.what}>
            <text x={narrow ? left : left - 20} y={narrow ? y - 18 : y + 5} textAnchor={narrow ? "start" : "end"} fill={PLAIN} fontSize="14" fontWeight="600">{narrow ? u.what.replace("the last ", "") : u.what}</text>
            <line x1={left} x2={right} y1={y} y2={y} stroke="#2b3037" strokeWidth="1.5" />
            <motion.line y1={y} y2={y} x1={band} stroke={color} strokeWidth="2.5" initial={{ x2: band }} animate={{ x2: x }} transition={{ delay: 0.3 + i * 0.25, duration: 0.9, ease: "easeInOut" }} />
            <motion.circle cy={y} r="7" fill={color} initial={{ cx: band }} animate={{ cx: x }} transition={{ delay: 0.3 + i * 0.25, duration: 0.9, ease: "easeInOut" }} />
            <motion.text x={narrow ? right : right + 14} y={narrow ? y - 18 : y + 5} textAnchor={narrow ? "end" : "start"} fill={u.odd ? color : "#aab1bb"} fontSize="14" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1 + i * 0.25 }}>{show(u)}</motion.text>
          </g>
        );
      })}
    </svg>
  );
}

function driftSteps(p) {
  const odd = p.usual.filter((u) => u.odd).map((u) => u.what.toLowerCase());
  return [`The model compared this payment with ${p.earlier_payments} earlier ones from the same customer.`,
    odd.length ? `What moved away from their usual: ${odd.join(", ")}.` : "No single thing is far off. The mix of small signs raised the score.",
    "No attack rule matched. The behaviour itself is the warning."];
}

// The animation that explains one payment. `kind` defaults to what was found on it.
export default function StoryScene({ payment: p, kind = kindOf(p) }) {
  const box = useRef(null);
  const [narrow, setNarrow] = useState(false);
  const [run, setRun] = useState(0);
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setNarrow(e.contentRect.width < 620));
    watch.observe(box.current);
    return () => watch.disconnect();
  }, []);
  const drift = kind === "unusual" && p.usual.length > 0;
  const s = drift ? null : scene(kind, p, narrow);
  return (
    <div className="story" ref={box}>
      <div key={`${p.id}-${kind}-${narrow}-${run}`}>
        {drift ? <Drift p={p} narrow={narrow} /> : (
          <svg viewBox={`0 0 ${s.w} ${s.h}`} role="img" aria-label={s.steps.join(" ")}>{s.parts}<Gate at={s.gate} tone={toneOf(p)} score={p.score} from={s.score} />
            {toneOf(p) === "ok" && <><Track points={s.exit} color={TONE.ok} from={s.score + 0.7} time={0.6} /><Pulse points={s.exit} color={TONE.ok} from={s.score + 0.7} time={0.6} /></>}
          </svg>
        )}
        <ol className="story-steps">{(drift ? driftSteps(p) : s.steps).map((t, i) => <motion.li key={t} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 + i * 0.8 }}>{t}</motion.li>)}</ol>
      </div>
      <button type="button" className="story-again" onClick={() => setRun((n) => n + 1)}>Play again</button>
    </div>
  );
}
