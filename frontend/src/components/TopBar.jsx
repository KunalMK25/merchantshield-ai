import { motion } from "motion/react";
import { RECORDS } from "../utils/names";

const NAV = [["live", "Live"], ["evaluate", "Score a payment"], ["hero", "Daily hero"], ["attacks", "Attacks"], ["drift", "Drift"], ["alerts", "Alerts"], ["records", "Records"]];

export default function TopBar({ view, onNavigate, theme, onToggleTheme, status, alertCount = 0 }) {
  const section = RECORDS.some(([id]) => id === view) ? "records" : view;
  return (
    <header className="topbar">
      <div className="brand-name">Merchant Shield AI</div>
      <nav className="nav" aria-label="Main">
        {NAV.map(([id, label]) => (
          <button key={id} type="button" className={`nav-item${section === id ? " active" : ""}`} aria-current={section === id ? "page" : undefined}
            onClick={() => onNavigate(id === "records" ? "monitor" : id)}>
            {label}
            {id === "alerts" && alertCount > 0 && <span className="nav-badge" aria-label={`${alertCount} open alerts`}>{alertCount}</span>}
            {section === id && <motion.span className="nav-line" layoutId="nav-line" transition={{ type: "spring", stiffness: 500, damping: 40 }} />}
          </button>
        ))}
      </nav>
      <div className="topbar-end">
        <div className={`sys-status ${status.tone}`} role="status"><span className="sys-dot" aria-hidden="true" />{status.label}</div>
        <button type="button" className="theme-toggle" onClick={onToggleTheme}>{theme === "dark" ? "Light" : "Dark"}</button>
      </div>
    </header>
  );
}
