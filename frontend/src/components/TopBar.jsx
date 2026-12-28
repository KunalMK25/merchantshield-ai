import { useEffect, useRef } from "react";
import { motion } from "motion/react";

const NAV = [["live", "Live"], ["evaluate", "Score a payment"], ["hero", "Daily hero"], ["info", "Information"], ["review", "Human review"]];

export default function TopBar({ view, onNavigate, theme, onToggleTheme, status, alertCount = 0, waiting = 0 }) {
  const nav = useRef(null);
  // On a phone the tabs scroll sideways, so bring the open one into view
  useEffect(() => { const n = nav.current, on = n.querySelector(".active"); if (on) n.scrollLeft = on.offsetLeft - n.offsetLeft - (n.clientWidth - on.offsetWidth) / 2; }, [view, alertCount, waiting]);      // the counts make the tabs wider
  return (
    <header className="topbar">
      <div className="brand-name">Merchant Shield AI</div>
      <nav ref={nav} className="nav" aria-label="Main">
        {NAV.map(([id, label]) => (
          <button key={id} type="button" className={`nav-item${view === id ? " active" : ""}`} aria-current={view === id ? "page" : undefined}
            onClick={() => onNavigate(id)}>
            {label}
            {id === "review" && waiting > 0 && <span className="nav-badge" aria-label={`${waiting} payments waiting for a decision`}>{waiting}</span>}
            {id === "info" && alertCount > 0 && <span className="nav-badge" aria-label={`${alertCount} open alerts`}>{alertCount}</span>}
            {view === id && <motion.span className="nav-line" layoutId="nav-line" transition={{ type: "spring", stiffness: 500, damping: 40 }} />}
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
