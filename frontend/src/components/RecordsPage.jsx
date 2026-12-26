import { useState } from "react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import AuditLogTable from "./AuditLogTable";
import ModelInfoPanel from "./ModelInfoPanel";
import RegistryPage from "./RegistryPage";
import RetrainPage from "./RetrainPage";

const TABS = [["decisions", "Model and decisions"], ["contests", "Contest history"], ["runs", "Daily runs"]];
const loadLog = () => api.getAuditLog(20);

function Decisions() {
  const info = useLoad(api.getModelInfo);
  const [again, setAgain] = useState(0);
  return (
    <div className="stack">
      <ModelInfoPanel modelInfo={info.data} isLoading={!info.data && !info.error} error={info.error} />
      <Log key={again} onRefresh={() => setAgain((n) => n + 1)} />
    </div>
  );
}

function Log({ onRefresh }) {
  const log = useLoad(loadLog);
  return <AuditLogTable entries={log.data} isLoading={!log.data && !log.error} error={log.error} onRefresh={onRefresh} />;
}

export default function RecordsPage() {
  const [tab, setTab] = useState("decisions");
  return (
    <>
      <div className="subnav" role="group" aria-label="Records">
        {TABS.map(([id, label]) => <button key={id} type="button" className={`btn btn-ghost${tab === id ? " active" : ""}`} aria-pressed={tab === id} onClick={() => setTab(id)}>{label}</button>)}
      </div>
      {tab === "decisions" && <Decisions />}{tab === "contests" && <RegistryPage />}{tab === "runs" && <RetrainPage />}
    </>
  );
}
