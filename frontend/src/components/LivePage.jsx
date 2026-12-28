import { useCallback, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import { useLoad } from "../hooks/useLoad";
import { prefersStill } from "../utils/engraving";
import { NO_FILTER, filterPayments } from "../utils/filter";
import { count, day as dayName, modelName } from "../utils/names";
import { clock, toneOf } from "../utils/verdict";
import ErrorBanner from "./ErrorBanner";
import NetworkStage from "./NetworkStage";
import PaymentList from "./PaymentList";
import PaymentView from "./PaymentView";

const SPEEDS = [[3, "Slow"], [10, "Normal"], [60, "Fast"]];     // payments a second
const NONE = [];
const indexesOf = (rows, all) => { const keep = new Set(rows); return new Set(all.flatMap((p, i) => (keep.has(p) ? [i] : []))); };

export default function LivePage({ openId, onOpen, reviews, onReviewed }) {
  const { data: day, error } = useLoad(api.getLivePayments);
  const [filter, setFilter] = useState(NO_FILTER);
  const [playing, setPlaying] = useState(!prefersStill());
  const [perSecond, setPerSecond] = useState(10);
  const [jump, setJump] = useState(null);
  const [ended, setEnded] = useState(false);
  const clockRef = useRef(null), tallyRef = useRef(null), seen = useRef({ n: 0, ok: 0, mid: 0, bad: 0 });

  const payments = day?.payments || NONE;
  const rows = useMemo(() => filterPayments(payments, filter), [payments, filter]);
  const shown = useMemo(() => (rows.length === payments.length ? null : indexesOf(rows, payments)), [rows, payments]);

  // Written straight to the page: it changes many times a second and nothing else depends on it
  const onProgress = useCallback((n) => {
    const s = seen.current;
    if (n < s.n) Object.assign(s, { n: 0, ok: 0, mid: 0, bad: 0 });
    for (; s.n < n; s.n++) s[toneOf(payments[s.n])]++;
    if (clockRef.current) clockRef.current.textContent = n ? clock(payments[n - 1].time) : "00:00";
    if (tallyRef.current) ["ok", "mid", "bad"].forEach((k, i) => { tallyRef.current.children[i].firstChild.textContent = count(s[k]); });
    setEnded(n > 0 && n >= payments.length);
  }, [payments]);

  const go = (to) => { setJump({ id: Date.now(), to }); setPlaying(true); };
  const step = (by) => {
    const at = rows.findIndex((p) => p.id === openId);
    const from = at < 0 && by > 0 ? -1 : Math.max(at, 0);     // opened from outside the filter: start at the first row
    if (rows.length) onOpen(rows[(from + by + rows.length) % rows.length].id);
  };
  return (
    <div className="live">
      <h1 className="visually-hidden">Live payments</h1>
      {error && <ErrorBanner message="Could not load the day's payments." detail={error} />}
      <div className="live-stage">
        <NetworkStage payments={payments} shown={shown} playing={playing && !openId} perSecond={perSecond} jump={jump} onProgress={onProgress} onOpen={onOpen} />
        <div className="live-top">
          <strong>{day?.date ? <>{dayName(day.date)} <span ref={clockRef}>00:00</span></> : "Waiting for the first daily run"}</strong>
          {payments.length > 0 && <span>{count(payments.length)} payments, scored by {modelName(day.model)}</span>}
        </div>
        <div className="live-tally" ref={tallyRef} hidden={!payments.length}><span className="tone-ok"><b>0</b>allowed</span><span className="tone-mid"><b>0</b>in between</span><span className="tone-bad"><b>0</b>stopped</span></div>
        <div className="live-keys" role="group" aria-label="Replay">
          {ended ? <button type="button" onClick={() => go("start")}>Play the day again</button> : (
            <><button type="button" onClick={() => setPlaying((v) => !v)}>{playing ? "Pause" : "Play"}</button>
              {SPEEDS.map(([v, name]) => <button key={v} type="button" className={perSecond === v ? "on" : ""} aria-pressed={perSecond === v} onClick={() => setPerSecond(v)}>{name}</button>)}
              <button type="button" onClick={() => go("end")}>Show the whole day</button></>
          )}
        </div>
      </div>
      {payments.length > 0 && <PaymentList payments={payments} rows={rows} filter={filter} onFilter={setFilter} onOpen={onOpen} />}
      {openId && <PaymentView id={openId} onClose={() => onOpen(null)} onStep={step} payments={payments} review={reviews[openId]} onDecided={onReviewed} />}
    </div>
  );
}
