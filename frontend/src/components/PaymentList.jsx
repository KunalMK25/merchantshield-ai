import { useState } from "react";
import { money } from "../utils/currency";
import { NO_FILTER } from "../utils/filter";
import { count } from "../utils/names";
import { METHOD, TONE_LABEL, actionLabel, clock, flagName, kindName, toneOf, words } from "../utils/verdict";

const PAGE = 40;
const KINDS = [["all", "Any reason"], ...["changed_midway", "copied_payment", "fake_request", "unsafe_redirect", "device_switch", "unusual"].map((k) => [k, kindName(k)]),
  ["alert", "Account has an alert"]];
const SORTS = [["time", "Earliest first"], ["score", "Highest risk first"], ["amount", "Largest amount first"]];

const Pick = ({ id, label, value, options, onChange }) => (
  <label htmlFor={id}><span>{label}</span><select id={id} className="field-select" value={value} onChange={(e) => onChange(e.target.value)}>{options.map(([v, name]) => <option key={v} value={v}>{name}</option>)}</select></label>
);

export default function PaymentList({ payments, rows, filter, onFilter, onOpen }) {
  const [more, setMore] = useState({ filter, limit: PAGE });      // starts short again when the filter changes
  const limit = more.filter === filter ? more.limit : PAGE;
  const totals = payments.reduce((t, p) => { t[toneOf(p)]++; return t; }, { ok: 0, mid: 0, bad: 0 });
  const set = (change) => onFilter({ ...filter, ...change });
  return (
    <section className="pay-list" aria-label="All payments">
      <div className="tone-keys" role="group" aria-label="Show">
        {[["all", "All payments", payments.length], ...Object.entries(TONE_LABEL).map(([k, name]) => [k, name, totals[k]])].map(([k, name, n]) => (
          <button key={k} type="button" className={`tone-key tone-${k}${filter.tone === k ? " on" : ""}`} aria-pressed={filter.tone === k} onClick={() => set({ tone: k })}><strong>{count(n)}</strong><span>{name}</span></button>
        ))}
      </div>
      <div className="pay-filters">
        <label htmlFor="find" className="find"><span>Find</span><input id="find" type="search" className="field-input" placeholder="Customer, receiver or payment number" value={filter.find} onChange={(e) => set({ find: e.target.value })} /></label>
        <Pick id="kind" label="Reason" value={filter.kind} options={KINDS} onChange={(kind) => set({ kind })} />
        <Pick id="method" label="Paid by" value={filter.method} options={[["all", "Any way"], ...Object.entries(METHOD)]} onChange={(method) => set({ method })} />
        <Pick id="sort" label="Order" value={filter.sort} options={SORTS} onChange={(sort) => set({ sort })} />
      </div>
      <p className="pay-count" role="status">{count(rows.length)} of {count(payments.length)} payments. Click any one to see what happened.</p>
      <ul className="pay-rows">
        {rows.slice(0, limit).map((p) => (
          <li key={p.id}><button type="button" className={`pay-row tone-${toneOf(p)}`} onClick={() => onOpen(p.id)}>
            <span className="t">{clock(p.time)}</span><span className="who">{p.customer} <i aria-label="to">→</i> {p.to}</span><span className="cat">{words(p.category)}, {METHOD[p.method] || p.method}</span>
            <span className="amt">{money(p.amount)}</span><span className="why">{p.flags.length ? p.flags.map(flagName).join(", ") : actionLabel(p)}</span>
            <span className="sc"><b style={{ width: `${Math.max(p.score, 2)}%` }} /><em>{p.score}</em></span>
          </button></li>
        ))}
      </ul>
      {rows.length === 0 && <p className="empty-state">No payment matches these filters. <button type="button" className="btn btn-ghost" onClick={() => onFilter(NO_FILTER)}>Clear filters</button></p>}
      {rows.length > limit && <button type="button" className="btn btn-ghost more" onClick={() => setMore({ filter, limit: limit + PAGE * 3 })}>Show more</button>}
    </section>
  );
}
