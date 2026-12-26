// The line rosette engraved on banknotes (a guilloche): rings of overlapping waves. Risk 0..1 disturbs the
// pattern and turns its ink from blue through saffron to red.

export const LEVEL_VAR = { LOW: "--risk-low", MEDIUM: "--risk-medium", HIGH: "--risk-high", CRITICAL: "--risk-critical" };

export const cssColor = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

export function readInks() {
  return { low: rgb(cssColor("--risk-low")), mid: rgb(cssColor("--accent")), high: rgb(cssColor("--risk-critical")),
           line: cssColor("--border"), dash: cssColor("--border-strong") };
}

export function ink(inks, risk, alpha = 1) {
  const [a, b, t] = risk < 0.5 ? [inks.low, inks.mid, risk * 2] : [inks.mid, inks.high, risk * 2 - 1];
  return `rgba(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")},${alpha})`;
}

export function drawRosette(ctx, { x, y, radius, risk, time, inks, rings = 18 }) {
  const steps = 216;
  ctx.lineWidth = 0.8;
  for (let k = 0; k < rings; k++) {
    const depth = k / (rings - 1);
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      const wave = Math.sin(a * 12 + depth * 3.4 + time * 0.25) * 0.075 + Math.sin(a * 18 - depth * 5 - time * 0.18) * 0.045;
      const tear = risk * (Math.sin(a * 7 + time * 2.1 + depth * 2) * Math.sin(a * 3 - time * 1.3)) * 0.16;
      const r = radius * (0.7 + depth * 0.2 + wave + tear * depth);
      const px = x + Math.cos(a) * r, py = y + Math.sin(a) * r;
      if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    }
    // Two inks blend across the rings, as in rainbow printing on notes
    ctx.strokeStyle = ink(inks, Math.min(1, risk * 0.85 + depth * 0.32 * (1 - risk) + risk * 0.15), 0.35 + depth * 0.4);
    ctx.stroke();
  }
}

export const prefersStill = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Runs draw(ctx, width, height, seconds) every frame, or once when the viewer asked for less motion.
export function startCanvas(canvas, draw) {
  const ctx = canvas.getContext("2d");
  let frame, w = 0, h = 0;
  const still = prefersStill();
  const paint = (now) => {
    ctx.clearRect(0, 0, w, h);
    if (w) draw(ctx, w, h, now / 1000);
    if (!still) frame = requestAnimationFrame(paint);
  };
  const size = () => {
    const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
    w = canvas.clientWidth; h = canvas.clientHeight;
    canvas.width = w * ratio; canvas.height = h * ratio;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (still) paint(4000);
  };
  const watch = new ResizeObserver(size);
  watch.observe(canvas);
  size();
  if (!still) frame = requestAnimationFrame(paint);
  return { stop: () => { cancelAnimationFrame(frame); watch.disconnect(); }, repaint: () => still && paint(4000) };
}
