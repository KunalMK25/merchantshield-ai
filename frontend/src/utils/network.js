// Geometry of the live board: customer clusters on the left, the seal in the middle, places on the right,
// joined by tracks with angled switches, as on a railway signal panel.

const METHODS = [["card", "Card"], ["upi", "UPI"], ["netbanking", "Net banking"], ["wallet", "Wallet"]];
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
export const HOME = 1;          // the cluster that payments sent by the viewer leave from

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
  const cx = w / 2, cy = h * (narrow ? 0.4 : 0.44), radius = Math.min(h * 0.33, w * (narrow ? 0.2 : 0.15));
  const top = narrow ? 84 : 78, floor = h - (narrow ? 150 : 132), wire = h - (narrow ? 62 : 58);
  const spread = (i, n) => top + ((floor - top) * i) / (n - 1);
  const lane = (i, n) => cy + (i - (n - 1) / 2) * Math.min(15, (radius * 1.1) / n);

  const members = METHODS.map(() => new Map());
  payments.forEach((p) => { const m = members[methodIndex(p)]; if (!m.has(p.customer)) m.set(p.customer, m.size); });
  const hubs = METHODS.map(([, label], i) => {
    const x = w * (narrow ? 0.11 : [0.08, 0.17, 0.08, 0.17][i]), y = spread(i, METHODS.length) + (narrow ? 0 : 26 * (1 - i / (METHODS.length - 1)));
    const step = narrow ? 2.7 : Math.min(5.2, h / 118);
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
  return { h, narrow, cx, cy, radius, hubs, places, into, out, wire, gate };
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

// How each attack looks on the board: extra nodes, and coloured stretches of line drawn between two moments
// (in seconds). Everything ends at the seal by 1.8 s, when the score arrives.
export function attackPlan(board, id) {
  const { hubs, into, gate, cy, radius, narrow, h } = board;
  const hub = hubs[HOME], path = into[HOME], end = path[path.length - 1];
  const above = [gate - (narrow ? 10 : 70), narrow ? 96 : 44], below = [gate - (narrow ? 0 : 60), Math.min(h - 150, cy + radius + (narrow ? 34 : 62))];
  const half = slice(path, 0, lengthOf(path) * 0.45), split = half[half.length - 1];
  const detour = (node) => [{ points: half, from: 0.1, to: 0.7 }, { points: [split, [split[0] + Math.abs(node[1] - split[1]) * 0.35, node[1]], node], from: 0.7, to: 1.2, bad: true },
    { points: [node, [node[0] + 26, node[1]], end], from: 1.2, to: 1.75, bad: true }];
  switch (id) {
    case "changed_midway": return { nodes: [{ at: above, label: "A stranger", from: 0.7 }], lines: detour(above) };
    case "unsafe_redirect": return { nodes: [{ at: below, label: "Look-alike page", from: 0.7 }], lines: detour(below) };
    case "copied_payment": return { nodes: [], lines: [{ points: path, from: 0, to: 0.8 }, { points: path, from: 0.95, to: 1.75, bad: true, copy: true }] };
    case "fake_request": return { nodes: [{ at: below, label: "A stranger asks", from: 0 }],
      lines: [{ points: [below, [hub.x + 60, below[1]], [hub.x, hub.y]], from: 0.1, to: 0.9, bad: true, dashed: true }, { points: path, from: 0.95, to: 1.75, bad: true }] };
    case "device_switch": {
      const device = [hub.x + (narrow ? 30 : 120), hub.y + hub.reach + (narrow ? 26 : 34)];
      return { nodes: [{ at: device, label: "Unknown device", from: 0, device: true }], lines: [{ points: [device, [hub.x + 8, device[1]], [hub.x, hub.y]], from: 0.15, to: 0.8, bad: true }, { points: path, from: 0.85, to: 1.75, bad: true }] };
    }
    default: return { nodes: [], lines: [{ points: path, from: 0.1, to: 1.6 }] };
  }
}
