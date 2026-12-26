import { motion } from "motion/react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import { money } from "../utils/currency";
import { count, day, modelName, percent } from "../utils/names";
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
  const ranked = run ? [...run.candidates].sort((a, b) => a.val.cost - b.val.cost) : [];
  const worst = Math.max(...ranked.map((m) => m.val.cost), 1);
  const waiting = rec.status === "awaiting_approval";

  return (
    <>
      <header className="hero-head board">
        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
          <div>Today&apos;s hero model{c?.today && `, ${day(c.today.date)}`}</div>
          <h1 className="hero-name">{modelName(rec.model_name)}</h1>
          <p className="hero-why">{rec.reason}</p>
          <p className="hero-person">
            {waiting ? `A person reviews this before it takes over. ${modelName(champion?.model_name)} is serving until then.` : "Serving now. Any change of model is reviewed by a person first."}
          </p>
        </motion.div>
        <Seal risk={0.3} theme={theme} />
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
        <p>Five models were retrained on the same payments. Cost adds up missed fraud and wrongly stopped customers, so lower is better.</p>
        <div className="table-scroll"><table className="compare">
          <thead><tr><th>Model</th><th>Fraud caught</th><th>Alerts that were right</th><th>Cost</th><th aria-label="Cost compared" /></tr></thead>
          <tbody>{ranked.map((m, i) => (
            <tr key={m.name}><th>{modelName(m.name)}</th><td>{percent(m.val.recall)}</td><td>{percent(m.val.precision)}</td><td className="strong">{money(m.val.cost)}</td>
              <td><span className={`bar${i === 0 ? " lead" : ""}`}><motion.i initial={{ width: 0 }} animate={{ width: `${(m.val.cost / worst) * 100}%` }} transition={{ duration: 0.7, delay: i * 0.08 }} /></span></td></tr>
          ))}</tbody>
        </table></div>
      </section>

      {check?.length > 0 && (
        <section className="section">
          <h2>Yesterday&apos;s models on today&apos;s payments</h2>
          <p>The fairest check: {count(check[0].rows)} new payments, {count(check[0].fraud)} of them fraud, that none of these models had seen. One day is a small sample, so expect it to move around.</p>
          <div className="table-scroll"><table className="compare">
            <thead><tr><th>Model</th><th>Fraud caught</th><th>Alerts that were right</th><th>Fraud missed</th><th>Cost</th></tr></thead>
            <tbody>{check.map((m) => <tr key={m.name}><th>{modelName(m.name)}</th><td>{percent(m.recall)}</td><td>{percent(m.precision)}</td><td>{count(m.fn)}</td><td className="strong">{money(m.cost)}</td></tr>)}</tbody>
          </table></div>
        </section>
      )}
    </>
  );
}
