// What was decided about a payment, in one of three colours: green allowed, yellow in between, red stopped.
import { attackName } from "./names";

export const TONE = { ok: "#3ddc97", mid: "#ffd23f", bad: "#ff3d52" };
export const TONE_LABEL = { ok: "Allowed", mid: "In between", bad: "Stopped" };

const ACTIONS = {
  ALLOW: ["ok", "Allowed"], ALLOW_WITH_MONITORING: ["mid", "Allowed, being watched"],
  STEP_UP_VERIFICATION: ["mid", "Extra check asked"], BLOCK: ["bad", "Stopped for review"],
};
export const toneOf = (p) => ACTIONS[p.action]?.[0] || "mid";
export const actionLabel = (p) => ACTIONS[p.action]?.[1] || p.action;

export const flagName = (rule) => attackName(rule.toLowerCase());

// Which story explains the payment: a named attack, behaviour unlike the customer, or nothing unusual
export function kindOf(p) {
  if (p.flags.length) return p.flags[0].toLowerCase();
  return toneOf(p) === "ok" ? "normal" : "unusual";
}
export const kindName = (kind) => (kind === "unusual" ? "Unlike this customer" : kind === "normal" ? "Normal payment" : attackName(kind));

export const clock = (time) => String(time).slice(11, 16);
export const words = (category) => category.replace(/_net$/, " online").replace(/_pos$/, " in store").replace(/_/g, " ");
export const METHOD = { card: "Card", upi: "UPI", netbanking: "Net banking", wallet: "Wallet" };
