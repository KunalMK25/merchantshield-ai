import { useState } from "react";
import { motion } from "motion/react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import { attackName, count, day, modelName } from "../utils/names";
import StoryScene from "./StoryScene";
import ErrorBanner from "./ErrorBanner";

const load = async () => {
  const [cmp, study] = await Promise.all([api.getComparison(), api.getSignalStudy()]);
  return { threats: cmp.threats, date: cmp.comparison?.today?.date, study: study.study };
};

function Row({ label, value, total, now }) {
  return (
    <div className={`pair-row${now ? " now" : ""}`}>
      <span className="bar"><motion.i initial={{ width: 0 }} animate={{ width: `${(value / total) * 100}%` }} transition={{ duration: 0.8 }} /></span>
      <span>{label} {value} of {total}</span>
    </div>
  );
}

const START = { id: "example", customer: "a customer", to: "a shop", amount: 1200, score: 96, action: "BLOCK", usual: [], flags: [], session: {} };
const sample = (kind, change, session) => ({ ...START, ...change, kind, flags: [kind.toUpperCase()], session });
const EXAMPLES = [
  sample("changed_midway", { amount: 6400, to: "a stranger" }, { first_amount: 1200, first_receiver: "a shop" }),
  sample("copied_payment", { score: 82 }, { reference: "ref_7f21" }),
  sample("fake_request", { amount: 8500, to: "a stranger", score: 91 }, {}),
  sample("unsafe_redirect", { score: 88 }, { page: "pay-verify.example" }),
  sample("device_switch", { score: 97 }, { started_on: "the customer's phone", finished_on: "an unknown device" }),
];

export default function AttacksPage() {
  const [example, setExample] = useState(EXAMPLES[0]);
  const { data, error } = useLoad(load);
  if (error) return <ErrorBanner message="Could not load attack results." detail={error} />;
  if (!data) return <p>Loading attack results.</p>;
  const { threats: t, study: s, date } = data;
  return (
    <>
      <p className="info-lead">Five ways a payment itself can be attacked. All attacks here are simulated, so the figures show how well simulated attacks are caught.</p>
      <div className="subnav" role="group" aria-label="Attacks">
        {EXAMPLES.map((e) => <button key={e.kind} type="button" className={`btn btn-ghost${example === e ? " active" : ""}`} aria-pressed={example === e} onClick={() => setExample(e)}>{attackName(e.kind)}</button>)}
      </div>
      <StoryScene payment={example} kind={example.kind} />

      {!t && !s && <p>No results yet. They appear after the first daily run.</p>}

      {t && (
        <section className="section">
          <h2>Caught on {date ? day(date) : "the latest day"}</h2>
          <p>Rules name the attack. The model judges the whole payment. Together they cover each other.</p>
          <div className="table-scroll"><table className="compare">
            <thead><tr><th>Attack</th><th>Happened</th><th>Rules</th><th>Model</th><th>Either</th></tr></thead>
            <tbody>{t.by_attack.map((a) => <tr key={a.attack}><th>{attackName(a.attack)}</th><td>{a.total}</td><td>{a.rules}</td><td>{a.model}</td><td className="strong">{a.either}</td></tr>)}</tbody>
          </table></div>
          <p style={{ marginTop: 16 }}>Of {count(t.honest_payments)} honest payments, the rules questioned {count(t.honest_questioned_by_rules)} and the model flagged {count(t.honest_flagged_by_model)}.</p>
        </section>
      )}

      {s && (
        <section className="section">
          <h2>What the attack signals added to the models</h2>
          <p>Each model was trained twice on the same payments, without and with the signals, then tested on {count(s.test_payments)} later payments holding {s.test_attacks} attacks. The rules alone caught {s.rules.attacks_caught}.</p>
          <div className="pairs">{s.models.map((m) => (
            <div className="pair" key={m.name}><strong>{modelName(m.name)}</strong>
              <div className="pair-bars"><Row label="Without" value={m.without.attacks_caught} total={s.test_attacks} /><Row label="With" value={m.with.attacks_caught} total={s.test_attacks} now /></div></div>
          ))}</div>
          <div className="table-scroll" style={{ marginTop: 28 }}><table className="compare">
            <thead><tr><th>False alarms</th><th>Without signals</th><th>With signals</th></tr></thead>
            <tbody>{s.models.map((m) => <tr key={m.name}><th>{modelName(m.name)}</th><td>{count(m.without.fp)}</td><td className="strong">{count(m.with.fp)}</td></tr>)}</tbody>
          </table></div>
        </section>
      )}

      <section className="section">
        <h2>What cannot be seen</h2>
        <p>Someone who only listens to a payment and changes nothing leaves no trace in the payment data. Encryption has to stop that. This system catches what they do next: copying, asking or altering.</p>
      </section>
    </>
  );
}
