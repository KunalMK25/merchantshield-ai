// Geometry of the live board: customer clusters on the left, the seal in the middle, places on the right,
// joined by tracks with angled switches, as on a railway signal panel. Under it runs the day: every payment is a dot, placed by its time and risk score.

import { METHOD } from "./verdict";

const METHODS = Object.entries(METHOD);
const PLACES = [
  ["People", ["person"]],
  ["Online shops", ["shopping_net", "misc_net"]],
  ["Food and groceries", ["grocery_pos", "grocery_net", "food_dining"]],
  ["Home and family", ["home", "kids_pets"]],
  ["Health and care", ["health_fitness", "personal_care"]],
  ["Travel and fuel", ["gas_transport", "travel"]],
  ["Shops and outings", ["shopping_pos", "misc_pos", "entertainment"]],
];
const GOLDEN = 2.39996;

const methodIndex = (p) => Math.max(0, METHODS.findIndex(([id]) => id === p.method));
export const placeIndex = (p) => {
  const i = PLACES.findIndex(([, categories]) => categories.includes(p.category));
  return i < 0 ? PLACES.length - 1 : i;
};

// A track between two heights with one switch, at 45 degrees unless a phone leaves too little room. `turn` is the x where the switch meets the seal's side.
function track([x0, y0], [x1, y1], turn, rising) {
  const run = Math.min(Math.abs(y1 - y0), (rising ? x1 - turn : turn - x0) - 14);
  return rising ? [[x0, y0], [turn, y0], [turn + run, y1], [x1, y1]] : [[x0, y0], [turn - run, y0], [turn, y1], [x1, y1]];
}

export function buildBoard(w, h, payments) {
  const narrow = w < 760;
  const cx = w / 2, cy = h * 0.54, radius = Math.min(h * 0.38, w * (narrow ? 0.2 : 0.15));
  const top = narrow ? 96 : 78, floor = h - (narrow ? 44 : 52);
  const spread = (i, n) => top + ((floor - top) * i) / (n - 1);
  const lane = (i, n) => cy + (i - (n - 1) / 2) * Math.min(15, (radius * 1.1) / n);

  const members = METHODS.map(() => new Map());
  payments.forEach((p) => { const m = members[methodIndex(p)]; if (!m.has(p.customer)) m.set(p.customer, m.size); });
  const crowd = Math.max(...members.map((m) => m.size), 1);
  const hubs = METHODS.map(([, label], i) => {
    const x = w * (narrow ? 0.11 : [0.08, 0.17, 0.08, 0.17][i]), y = spread(i, METHODS.length) + (narrow ? 0 : 26 * (1 - i / (METHODS.length - 1)));
    const step = Math.min(narrow ? 2.7 : 5.2, (Math.min(h * 0.125, w * 0.1) - 9) / Math.sqrt(crowd));
    const dots = [...members[i].values()].map((k) => {
      const r = 9 + step * Math.sqrt(k + 1);
      return [x + Math.cos(k * GOLDEN) * r, y + Math.sin(k * GOLDEN) * r];
    });
    return { label, x, y, dots, reach: 9 + step * Math.sqrt(dots.length + 1) };
  });
  const gate = cx - radius * 0.86, exit = cx + radius * 0.86, tag = w - (narrow ? 12 : 168);
  const into = hubs.map((hub, i) => track([hub.x, hub.y], [gate, lane(i, hubs.length)], gate - (narrow ? 4 : 34), false));
  const places = PLACES.map(([label], i) => ({ label, x: tag, y: spread(i, PLACES.length) }));
  const out = places.map((p, i) => track([exit, lane(i, places.length)], [tag, p.y], exit + (narrow ? 4 : 34), true));
  return { narrow, cx, cy, radius, hubs, places, into, out };
}

export const startOf = (board, p) => {
  const i = methodIndex(p), hub = board.hubs[i];
  return { hub: i, dot: hub.dots.length ? hub.dots[[...String(p.customer)].reduce((a, c) => a * 7 + c.charCodeAt(0), 1) % hub.dots.length] : [hub.x, hub.y] };
};

export function lengthOf(points) {
  let sum = 0;
  for (let i = 1; i < points.length; i++) sum += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  return sum;
}

// The part of a polyline between two distances from its start.
export function slice(points, from, to) {
  const out = [];
  let gone = 0;
  for (let i = 1; i < points.length; i++) {
    const [a, b] = [points[i - 1], points[i]], len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const s = Math.max(0, from - gone), e = Math.min(len, to - gone);
    if (len && s <= e) {
      const at = (d) => [a[0] + ((b[0] - a[0]) * d) / len, a[1] + ((b[1] - a[1]) * d) / len];
      if (!out.length) out.push(at(s));
      out.push(at(e));
    }
    gone += len;
  }
  return out;
}

const DAY = 86_400;
const seconds = (time) => { const [h, m, s] = String(time).slice(11, 19).split(":").map(Number); return h * 3600 + m * 60 + s; };

// One dot per payment between `top` and `base`. Low scores crowd together, so they are spread a little.
export function buildDay(w, top, base, payments) {
  const left = w < 760 ? 14 : 32, right = w - left;
  return {
    left, right, top, base,
    at: (hour) => left + ((right - left) * hour) / 24,
    dots: payments.map((p, i) => [left + ((right - left) * seconds(p.time)) / DAY,
      base - 6 - (base - top - 14) * (p.score / 100) ** 0.7 - (p.score < 12 ? ((i * 7919) % 17) : 0)]),
  };
}
