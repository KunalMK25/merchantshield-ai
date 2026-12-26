import { kindOf, toneOf } from "./verdict";

export const NO_FILTER = { tone: "all", kind: "all", method: "all", find: "", sort: "time" };

const hasKind = (p, kind) => kind === "all" || (kind === "alert" ? Boolean(p.alert) : kind === "unusual" ? kindOf(p) === "unusual" : p.flags.includes(kind.toUpperCase()));

export function filterPayments(payments, f) {
  const find = f.find.trim().toLowerCase();
  const rows = payments.filter((p) => (f.tone === "all" || toneOf(p) === f.tone) && hasKind(p, f.kind) && (f.method === "all" || p.method === f.method)
    && (!find || [p.id, p.customer, p.to, p.category].some((v) => v.toLowerCase().includes(find))));
  return f.sort === "time" ? rows : rows.sort((a, b) => b[f.sort] - a[f.sort]);
}
