import { motion } from "motion/react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import { count } from "../utils/names";
import AlertsPage from "./AlertsPage";
import AttacksPage from "./AttacksPage";
import DriftPage from "./DriftPage";
import RecordsPage from "./RecordsPage";

const DRIFT = { stable: ["Steady", "ok"], watch: ["Moving a little", "mid"], drifted: ["Changed", "bad"], insufficient_data: ["Too little data", "mid"] };

const load = async () => {
  const [cmp, drift, log] = await Promise.all([api.getComparison(), api.getDriftLatest(), api.getRetrainLog()]);
  return { attacks: cmp.threats?.by_attack, drift: drift?.drift?.status, runs: log.runs.length };
};

// Attacks, drift, alerts and records on one page. The tiles give the summary and open the details below.
export default function InfoPage({ section, onSection, alertCount, onAlertsChanged }) {
  const { data } = useLoad(load);
  const sum = (key) => (data?.attacks || []).reduce((n, a) => n + a[key], 0);
  const drift = DRIFT[data?.drift] || ["No check yet", "none"];
  const tiles = [
    ["attacks", "Attacks", data?.attacks ? `${sum("either")} of ${sum("total")} caught` : "–", data?.attacks ? (sum("either") === sum("total") ? "ok" : "mid") : "none"],
    ["drift", "Drift", ...drift],
    ["alerts", "Alerts", alertCount ? `${count(alertCount)} open` : "None open", alertCount ? "bad" : "ok"],
    ["records", "Records", data ? `${count(data.runs)} daily runs` : "–", "none"],
  ];
  return (
    <>
      <header className="page-head"><h1 className="page-title">Information</h1>
        <p className="page-sub">What happened on the latest day, and how the system keeps track of it. To look into a single payment, click it on the Live page.</p></header>
      <div className="tiles four" role="tablist" aria-label="Information">
        {tiles.map(([id, name, value, tone]) => (
          <button key={id} type="button" role="tab" id={`info-${id}`} aria-controls="info-panel" aria-selected={section === id} className={`tile tone-${tone}${section === id ? " on" : ""}`} onClick={() => onSection(id)}><span>{name}</span><strong>{value}</strong></button>
        ))}
      </div>
      <motion.div key={section} id="info-panel" role="tabpanel" aria-labelledby={`info-${section}`} className="info-panel" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2 }}>
        {section === "attacks" && <AttacksPage />}
        {section === "drift" && <DriftPage />}
        {section === "alerts" && <AlertsPage onChanged={onAlertsChanged} />}
        {section === "records" && <RecordsPage />}
      </motion.div>
    </>
  );
}
