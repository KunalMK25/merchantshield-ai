// One payment told in plain sentences, for someone who would rather read than look at bars and numbers.
import { DECISIONS, when } from "./analyst";
import { money } from "./currency";
import { count, percent } from "./names";
import { METHOD, kindName, kindOf, toneOf, words } from "./verdict";

export const short = (id) => (id && id.length > 18 ? `${id.slice(0, 16)}…` : id || "");

// What gave an attack away, in three steps. The animation shows the same ones.
export function attackSteps(kind, p) {
  const s = p.session, amount = money(p.amount);
  const newAmount = s.first_amount != null && Math.abs(s.first_amount - p.amount) > 0.01, newReceiver = s.first_receiver && s.first_receiver !== p.to;
  return {
    changed_midway: [`The customer first saw ${money(s.first_amount ?? p.amount)}${s.first_receiver ? ` to ${s.first_receiver}` : ""}.`, `By the end it was ${amount} to ${p.to}.`,
      newReceiver && newAmount ? "Both the receiver and the amount were changed." : newReceiver ? "The receiver was changed." : "The amount was changed."],
    copied_payment: ["A payment with this reference had already gone through.", `Then ${amount} was sent with the same reference.`, "A reference should be used only once, so this looks like a copy."],
    fake_request: ["The customer had just made a real payment.", `Minutes later ${p.to} asked for ${amount}.`, "The customer has never paid them before, so the request may be fake."],
    unsafe_redirect: ["The payment should finish on a known payment page.", `It finished on ${s.page || "an unknown page"} instead.`, "A look-alike page can steal the payment or its details."],
    device_switch: [`The payment was started on ${short(s.started_on) || "one device"}.`, `It was finished on ${short(s.finished_on)}.`, "Someone else may have taken over in the middle."],
  }[kind];
}

const FOR = {
  shopping_net: "online shopping", shopping_pos: "shopping in a store", misc_net: "a general online purchase", misc_pos: "a general purchase in a store", grocery_net: "groceries ordered online",
  grocery_pos: "groceries in a store", food_dining: "food or dining", home: "something for the home", kids_pets: "something for children or pets", personal_care: "personal care",
  gas_transport: "fuel or transport", health_fitness: "health or fitness", entertainment: "entertainment", travel: "travel",
};
const BY = { card: "by card", upi: "by UPI", netbanking: "by net banking", wallet: "from a wallet" };
const nth = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th"}`;
const list = (items) => (items.length > 1 ? `${items.slice(0, -1).join(", ")} and ${items.at(-1)}` : items[0]);
const held = (p) => p.action === "BLOCK" || p.action === "STEP_UP_VERIFICATION";
const failed = (p) => p.record.status === "failed";

function happened(p, payments) {
  const at = new Date(p.time.replace(" ", "T"));
  const date = at.toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long", year: "numeric" }), time = at.toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit", hour12: true });
  const out = [`On ${date} at ${time}, customer ${p.customer} ${held(p) || failed(p) ? "tried to pay" : "paid"} ${money(p.amount)} to ${p.to} ${BY[p.method] || `by ${METHOD[p.method] || p.method}`}.`,
    p.session.first_receiver && p.session.first_receiver !== p.to ? `It started as a payment to ${p.session.first_receiver}.` : p.category === "person" ? "The money was for another person, not a shop." : `It was for ${FOR[p.category] || words(p.category)}.`];
  if (p.session.asked_by === "request") out.push("The receiver had asked for the money.");
  const own = payments.filter((x) => x.customer === p.customer), place = own.findIndex((x) => x.id === p.id) + 1;
  if (place) {
    const all = `${count(payments.length)} payments from all customers`;
    out.push(own.length === 1 ? `It was this customer's only payment that day, out of ${all}.`
      : `It was the ${nth(place)} of ${own.length} payments this customer made that day, worth ${money(own.reduce((sum, x) => sum + x.amount, 0))} in total. The system checked ${all} that day.`);
  }
  return out;
}

const facts = (p) => Object.fromEntries(p.usual.map((u) => [u.what, u]));

function normal(p) {
  if (!p.usual.length) return ["This is the customer's first payment, so there is nothing to compare it with yet."];
  const f = facts(p), amount = f.Amount, pace = f["Payments in the last 24 hours"], lost = Number(f["Failed in the last 24 hours"]?.now) || 0;
  const daily = pace?.usual ? parseFloat(pace.usual.replace(/^about /, "")) : null, before = parseInt(pace?.now, 10) || 0;
  const out = [`The customer has made ${count(p.earlier_payments)} earlier payments, usually of about ${money(amount.usual)}${daily === null ? "" : daily < 1 ? " and less than one a day" : ` and about ${daily} a day`}.`];
  const ratio = amount.usual ? amount.now / amount.usual : 1, way = ratio > 1 ? "higher" : "lower";
  out.push(amount.odd ? `This amount is much ${way} than their usual.` : ratio > 1.25 || ratio < 0.8 ? `This amount is ${way} than their average, but still within their normal range.` : "This amount is close to their usual.");
  const device = f.Device?.odd, region = f.Region?.odd, first = f.Receiver?.now.startsWith("first");
  out.push(device && region ? "They used a device and a region never seen for them before." : device ? "They used a device never seen for them before, in a region they have paid from before."
    : region ? "They used a device they have used before, but in a new region." : "The device and the region were both familiar.");
  out.push(first ? "They had never paid this receiver before." : "They had paid this receiver before.");
  if (pace?.odd) out.push(`They had already made ${before} payments in the last 24 hours, far more than usual.`);
  if (lost) out.push(`${lost} of their payments failed in the last 24 hours.`);
  return out;
}

const NEW = { Amount: "the amount", Device: "a new device", Region: "a new region", "Payments in the last 24 hours": "many payments in one day", "Failed in the last 24 hours": "several failed payments" };
const plain = (text) => text.replace(/^[A-Z]/, (c) => c.toLowerCase()).replace(/^transaction amount \(.*\)$/, "the amount itself").replace(/^transaction occurred at hour \d+ of the day$/, "the time of day").replace(/^transaction occurred during overnight hours.*/, "it was made at night");

function risk(p) {
  const chance = p.record.probability < 0.001 ? "under 0.1%" : percent(p.record.probability), line = Math.round(p.record.threshold * 100), odd = p.usual.filter((u) => u.odd).map((u) => NEW[u.what]);
  if (p.flags.length) {
    const names = p.flags.map((f) => kindName(f.toLowerCase()).toLowerCase());
    return [`This matches ${names.length > 1 ? "the signs of" : "the sign of"} ${list(names.map((n) => `“${n}”`))}, ${names.length > 1 ? "attacks" : "an attack"} the system looks for.`, ...attackSteps(kindOf(p), p), ...p.flags.slice(1).flatMap((f) => attackSteps(f.toLowerCase(), p).slice(0, 2)),
      p.record.probability >= p.record.threshold ? `The model agrees: it gives a risk score of ${p.score} out of 100.` : `The model alone gave it only ${p.score} out of 100, but one matched attack rule is enough to hold a payment back.`];
  }
  if (toneOf(p) === "ok") return [`The risk is ${p.score < 5 ? "very low" : "low"}: ${p.score} out of 100. The model puts the chance of fraud at ${chance}, and an alert starts at ${line}%.`, "None of the five attack rules matched.",
    odd.length ? `${odd.length > 1 ? "Some things were" : "One thing was"} unusual (${list(odd)}), but not enough to make the payment risky.` : "Nothing about it looked out of place."];
  const signs = p.reasons.filter((r) => r.raises).slice(0, 3).map((r) => plain(r.text));
  return [`The risk is ${p.score >= 80 ? "very high" : p.score >= line ? "high" : "above normal"}: ${p.score} out of 100, where an alert starts at ${line} and payments are stopped from 80.`,
    ...(odd.length ? [`What stood out: ${list(odd)}.`] : []), ...(signs.length ? [`The strongest signs for the model were: ${signs.join("; ")}.`] : []), "No attack rule matched. The behaviour itself is the warning."];
}

function decided(p, review) {
  const out = [p.action === "BLOCK" ? "The system stopped the payment." : p.action === "STEP_UP_VERIFICATION" ? "The system held the payment and asked for an extra check."
    : p.action === "ALLOW_WITH_MONITORING" ? "The system let the payment through but is watching it." : "The system allowed the payment, and nobody needs to do anything."];
  if (!held(p) && failed(p)) out.push("The bank did not complete it, which is not a sign of fraud on its own.");
  if (p.alert && ["critical", "high"].includes(p.alert.severity)) out.push(`Separately, this customer's account has a ${p.alert.severity} alert for the day.`);
  if (review) out.push(`${review.decided_by} reviewed it on ${when(review.decided_at)}. The final decision: ${DECISIONS[review.decision][1].toLowerCase()}.`);
  else if (toneOf(p) !== "ok") out.push("A person still has to make the final decision.");
  return out;
}

// `payments` is the whole day, for the counts; without it those sentences are left out
export const summarise = (p, payments = [], review = null) => [
  ["What happened", happened(p, payments)], ["Is it normal for this customer?", normal(p)], ["How risky is it, and why?", risk(p)], ["What was decided", decided(p, review)],
].map(([title, sentences]) => ({ title, text: sentences.join(" ") }));
