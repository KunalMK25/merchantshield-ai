import { motion } from "motion/react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import { money } from "../utils/currency";
import { MODEL_IDS, count, day, modelName, percent } from "../utils/names";
import ErrorBanner from "./ErrorBanner";
import Seal from "./Seal";

const load = async () => {
  const [cmp, rec, champ, runs] = await Promise.all([api.getComparison(), api.getRecommendation(), api.getRegistryChampion(), api.getRegistryRuns()]);
  return { ...cmp, rec: rec.recommendation, champion: champ.champion, run: runs.runs[0] };
};

function change(now, before) {
  if (typeof now !== "number" || typeof before !== "number" || !before) return "–";
  const d = ((now - before) / before) * 100;
  return `${d >= 0 ? "+" : "−"}${Math.abs(d).toFixed(1)}%`;
}

export default function HeroPage({ theme }) {
  const { data, error } = useLoad(load);
  if (error) return <ErrorBanner message="Could not load the daily results." detail={error} />;
  if (!data) return <p>Loading the latest run.</p>;
  const { comparison: c, rec, champion, day_check: check, run } = data;
  if (!rec) return (
    <><h1 className="page-title">Daily hero</h1><p className="page-sub">No daily run has finished yet. The first one names a hero here.</p></>
  );
  const attacks = (d) => Object.values(d?.attacks || {}).reduce((a, b) => a + b, 0);
  const rows = c && [["Payments", (d) => d.payments, count], ["Money moved", (d) => d.amount, money], ["Typical payment", (d) => d.median_amount, money],
    ["Failed payments", (d) => d.failed, count], ["Fraudulent payments", (d) => d.fraud, count], ["Attacks on a payment", attacks, count]];
  const ranked = run ? [...run.candidates].sort((a, b) => b.val.f1 - a.val.f1) : [];
  const waiting = rec.status === "awaiting_approval";
  const reason = MODEL_IDS.reduce((text, id) => text.replaceAll(id, modelName(id)), rec.reason);
  const right = (m) => (m.tp + m.tn) / (m.tp + m.tn + m.fp + m.fn);

  return (
    <>
      <header className="hero-head board">
        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
          <div>Today&apos;s hero model{c?.today && `, ${day(c.today.date)}`}</div>
          <h1 className="hero-name">{modelName(rec.model_name)}</h1>
          <p className="hero-why">{reason}</p>
          <p className="hero-person">
            {waiting ? `A person reviews this before it takes over. ${modelName(champion?.model_name)} is serving until then.` : "It is scoring every payment on Live and on Score a payment."}
          </p>
        </motion.div>
        <Seal risk={0.04} theme={theme} />
      </header>

      {c?.yesterday && (
        <section className="section">
          <h2>Yesterday and today</h2>
          <p>The two latest days in the data.</p>
          <div className="table-scroll"><table className="compare">
            <thead><tr><th>What</th><th>{day(c.yesterday.date)}</th><th>{day(c.today.date)}</th><th>Change</th></tr></thead>
            <tbody>
              <tr><th>Hero model</th><td>{c.yesterday.hero ? modelName(c.yesterday.hero.model_name) : "–"}</td><td className="strong">{modelName(c.today.hero?.model_name)}</td><td>–</td></tr>
              {rows.map(([label, get, fmt]) => <tr key={label}><th>{label}</th><td>{fmt(get(c.yesterday))}</td><td className="strong">{fmt(get(c.today))}</td><td>{change(get(c.today), get(c.yesterday))}</td></tr>)}
            </tbody>
          </table></div>
        </section>
      )}

      <section className="section">
        <h2>Today&apos;s contest</h2>
        <p>Five models learned from the same payments. The one that best balances catching fraud with not disturbing honest customers becomes the hero. The other figures come from ten later days that no model learned from.</p>
        <div className="table-scroll"><table className="compare">
          <thead><tr><th>Model</th><th>Score that decides</th><th>Precision</th><th>Recall</th><th>F1 score</th><th>Accuracy</th><th aria-label="F1 score compared" /></tr></thead>
          <tbody>{ranked.map((m, i) => (
            <tr key={m.name} className={m.name === rec.model_name && run.run_id === rec.run_id ? "lead" : ""}><th>{modelName(m.name)}</th><td className="strong">{percent(m.val.f1)}</td><td>{percent(m.test?.precision)}</td><td>{percent(m.test?.recall)}</td><td>{percent(m.test?.f1)}</td><td>{m.test ? percent(right(m.test)) : "–"}</td>
              <td><span className={`bar${i === 0 ? " lead" : ""}`}><motion.i initial={{ width: 0 }} animate={{ width: `${(m.test?.f1 || 0) * 100}%` }} transition={{ duration: 0.7, delay: i * 0.08 }} /></span></td></tr>
          ))}</tbody>
        </table></div>
        <ul className="meanings">
          <li><strong>Precision</strong> Of the payments it raised an alert on, how many were really fraud.</li>
          <li><strong>Recall</strong> Of all the fraud, how much it caught.</li>
          <li><strong>F1 score</strong> One number that is high only when precision and recall are both high.</li>
          <li><strong>Accuracy</strong> How often it was right overall. It is always high here because most payments are honest, so the other three matter more.</li>
        </ul>
      </section>

      {check?.length > 0 && (
        <section className="section">
          <h2>Yesterday&apos;s models on today&apos;s payments</h2>
          <p>The fairest check: {count(check[0].rows)} new payments, {count(check[0].fraud)} of them fraud, that none of these models had seen. One day is a small sample, so expect it to move around.</p>
          <div className="table-scroll"><table className="compare">
            <thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1 score</th><th>Fraud missed</th><th>False alarms</th></tr></thead>
            <tbody>{[...check].sort((x, y) => y.f1 - x.f1).map((m) => <tr key={m.name}><th>{modelName(m.name)}</th><td>{percent(m.precision)}</td><td>{percent(m.recall)}</td><td className="strong">{percent(m.f1)}</td><td>{count(m.fn)}</td><td>{count(m.fp)}</td></tr>)}</tbody>
          </table></div>
        </section>
      )}
    </>
  );
}
