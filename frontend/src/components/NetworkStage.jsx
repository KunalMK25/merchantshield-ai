import { useEffect, useRef } from "react";
import { drawRosette, prefersStill, readInks, startCanvas } from "../utils/engraving";
import { buildBoard, buildDay, lengthOf, placeIndex, slice, startOf } from "../utils/network";
import { clock as timeOf, flagName, TONE, toneOf } from "../utils/verdict";
import { money } from "../utils/currency";

const INBOUND = 1.7, OUTBOUND = 1.6, FALL = 1.0, NOTE = 3.2;      // seconds
const FONT = '"Archivo Variable", "Helvetica Neue", Arial, sans-serif';
const TAU = Math.PI * 2;
const RAIL = "rgba(255,255,255,.11)", TEXT = "#c9ced6", GROUND = "#0b0c0f";
const clamp = (v) => Math.max(0, Math.min(1, v));
const ease = (t) => t * t * (3 - 2 * t);

function streak(ctx, points, color, width) {
  if (points.length < 2) return;
  ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.beginPath(); points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
}

function text(ctx, value, x, y, { align = "left", color = TEXT, size = 13, weight = 550 } = {}) {
  ctx.font = `${weight} ${size}px ${FONT}`; ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = "middle";
  ctx.fillText(value, x, y);
}

// A point on the curve a held payment follows from the seal down to its dot
function fall([x0, y0], [x1, y1], t) {
  const bend = [x1, y0 + (y1 - y0) * 0.25], u = 1 - t;
  return [u * u * x0 + 2 * u * t * bend[0] + t * t * x1, u * u * y0 + 2 * u * t * bend[1] + t * t * y1];
}

// The whole day on one board. Payments leave a customer, cross the seal and carry on to a place, or fall out
// of the flow to their dot below. `playing` and `perSecond` drive the replay, `shown` limits the dots to a
// filter, `onProgress(n)` reports how many payments have been checked and `onOpen` a payment that was clicked.
export default function NetworkStage({ payments, shown, playing, perSecond, jump, onProgress, onOpen }) {
  const canvasRef = useRef(null);
  const stageRef = useRef(null);
  const live = useRef({});
  useEffect(() => {
    live.current = { ...live.current, payments, shown, playing, perSecond, jump, onProgress, onOpen };
    stageRef.current?.repaint();
  }, [payments, shown, playing, perSecond, jump, onProgress, onOpen]);

  useEffect(() => {
    const canvas = canvasRef.current, still = prefersStill();
    let inks = readInks(canvas), board = null, day = null, boardKey = "", tones = [], web = null, crowd = null, byTone = {};
    let next = 0, reported = -1, due = 0, clock = 0, last = null, risk = 0.04, jumped = null, moving = [], falling = [], notes = [], lamps = [], pointer = null;

    // The payment under the pointer: a moving one first, then the closest dot
    const hit = () => {
      if (!pointer || !day) return -1;
      const [px, py] = pointer, near = (at, reach) => at && Math.hypot(at[0] - px, at[1] - py) < reach;
      const flying = [...moving, ...falling].find((m) => near(m.head, 16));
      if (flying) return flying.i;
      let best = -1, reach = 11;
      const { shown: only } = live.current;
      if (py > day.top - 12) day.dots.forEach(([x, y], i) => {
        const d = Math.hypot(x - px, y - py) - (tones[i] === "ok" ? 0 : 3);
        if (d < reach && (!only || only.has(i))) { reach = d; best = i; }
      });
      return best;
    };

    const stage = startCanvas(canvas, (ctx, w, h, now) => {
      const { payments: list = [], shown: only, playing: run, perSecond: rate = 8, jump: ask, onProgress: progress } = live.current;
      const dt = last === null ? 0 : Math.min(now - last, 0.05);
      last = now; clock += dt;
      const key = `${w}x${h}:${list.length}:${list[0]?.id}`;
      if (key !== boardKey) {
        // Up to 860px the replay buttons get a row of their own between the board and the day (.live-keys in shell.css)
        const [strip, keys] = w <= 860 ? [150, 52] : [176, 0];
        board = buildBoard(w, h - strip - keys, list); day = buildDay(w, h - strip + 18, h - 26, list); tones = list.map(toneOf);
        web = new Path2D(); crowd = new Path2D(); byTone = { ok: [], mid: [], bad: [] };
        board.hubs.forEach((hub) => hub.dots.forEach(([x, y]) => { web.moveTo(hub.x, hub.y); web.lineTo(x, y); crowd.moveTo(x + 1, y); crowd.arc(x, y, board.narrow ? 0.8 : 1.1, 0, TAU); }));
        tones.forEach((t, i) => byTone[t].push(i));
        boardKey = key; reported = -1; moving = []; falling = []; notes = [];
        if (still) { next = list.length; progress?.(next); }
      }
      if (ask && ask.id !== jumped) { jumped = ask.id; next = ask.to === "end" || still ? list.length : 0; moving = []; falling = []; notes = []; progress?.(next); }
      const b = board, z = b.narrow ? 0.72 : 1;
      ctx.lineCap = "round"; ctx.lineJoin = "round";

      // Customers around the way they pay
      ctx.strokeStyle = "rgba(255,255,255,.05)"; ctx.lineWidth = 1; ctx.stroke(web);
      ctx.fillStyle = "rgba(255,255,255,.42)"; ctx.fill(crowd);
      [...b.into, ...b.out].forEach((r) => streak(ctx, r, RAIL, 1.5));

      // Set off the next payments, in the order they were made
      if (run && !still && next < list.length) {
        for (due += dt * rate; due >= 1 && next < list.length; due -= 1) {
          moving.push({ i: next, at: clock, ...startOf(b, list[next]) }); next++;
        }
        if (next !== reported) { reported = next; progress?.(next); }
      }
      const trail = 34 * z, wide = rate > 20 ? 1.8 : 2.6;
      moving = moving.filter((m) => {
        const t = clock - m.at, tone = tones[m.i], inside = t < INBOUND;
        if (!inside && !m.passed) {
          m.passed = true;
          if (tone !== "ok") { risk = Math.max(risk, tone === "bad" ? 0.95 : 0.55); falling.push({ i: m.i, at: clock }); }
        }
        if (!inside && tone !== "ok") return false;
        const place = placeIndex(list[m.i]), path = inside ? [m.dot, ...b.into[m.hub]] : b.out[place];
        const head = lengthOf(path) * (inside ? t / INBOUND : (t - INBOUND) / OUTBOUND), tail = slice(path, Math.max(0, head - trail), head);
        streak(ctx, tail, inside ? "rgba(255,255,255,.85)" : TONE.ok, wide * z);
        m.head = tail[tail.length - 1];
        if (t > INBOUND + OUTBOUND) { lamps[place] = clock; return false; }
        return true;
      });

      // Labels, and a light at each place when a payment arrives
      b.places.forEach((p, i) => {
        const lit = clamp(1 - (clock - (lamps[i] ?? -9)) / 0.7);
        ctx.fillStyle = "#3a3f47"; ctx.beginPath(); ctx.arc(p.x, p.y, 4 * z, 0, TAU); ctx.fill();
        if (lit) { ctx.globalAlpha = lit; ctx.fillStyle = TONE.ok; ctx.beginPath(); ctx.arc(p.x, p.y, (4 + 3 * lit) * z, 0, TAU); ctx.fill(); ctx.globalAlpha = 1; }
        if (b.narrow) text(ctx, p.label, w - 6, p.y - 11, { align: "right", size: 11 }); else text(ctx, p.label, p.x + 14, p.y);
      });
      b.hubs.forEach((hub) => {
        ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(hub.x, hub.y, 4.5 * z, 0, TAU); ctx.fill();
        if (b.narrow) text(ctx, hub.label, Math.max(6, hub.x - hub.reach), hub.y + hub.reach + 9, { size: 11 }); else text(ctx, hub.label, hub.x, hub.y - hub.reach - 10, { align: "center" });
      });

      // The seal that checks them
      risk += (0.04 - risk) * Math.min(1, dt * 1.6);
      ctx.fillStyle = GROUND; ctx.beginPath(); ctx.arc(b.cx, b.cy, b.radius * 0.93, 0, TAU); ctx.fill();
      drawRosette(ctx, { x: b.cx, y: b.cy, radius: b.radius, risk, time: now, inks });

      // The day, one dot per payment
      ctx.strokeStyle = "rgba(255,255,255,.16)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(day.left, day.base); ctx.lineTo(day.right, day.base); ctx.stroke();
      for (let hour = 0; hour <= 24; hour += b.narrow ? 6 : 3) text(ctx, `${String(hour % 24).padStart(2, "0")}:00`, day.at(hour), day.base + 13, { align: hour === 0 ? "left" : hour === 24 ? "right" : "center", size: 11, color: "#8b929d" });
      const waiting = new Set(moving.concat(falling).map((m) => m.i));
      ["ok", "mid", "bad"].forEach((tone) => {
        const r = { ok: 1.5, mid: 3, bad: 3.8 }[tone] * (b.narrow ? 0.85 : 1);
        [false, true].forEach((past) => {
          ctx.fillStyle = past ? TONE[tone] : "#3b4049"; ctx.globalAlpha = past ? (tone === "ok" ? 0.75 : 1) : 0.55; ctx.beginPath();
          byTone[tone].forEach((i) => {
            const [x, y] = day.dots[i];
            if ((i < next && !waiting.has(i)) !== past || (only && !only.has(i))) return;
            const size = past ? r : 1.3;
            ctx.moveTo(x + size, y); ctx.arc(x, y, size, 0, TAU);
          });
          ctx.fill();
        });
      });
      ctx.globalAlpha = 1;
      if (next && next < list.length) { ctx.strokeStyle = "rgba(255,255,255,.5)"; ctx.beginPath(); ctx.moveTo(day.dots[next][0], day.top - 6); ctx.lineTo(day.dots[next][0], day.base); ctx.stroke(); }

      // Held and stopped payments drop to their dot and say why
      falling = falling.filter((f) => {
        const t = (clock - f.at) / FALL, from = [b.cx, b.cy + b.radius * 0.8], to = day.dots[f.i], color = TONE[tones[f.i]];
        if (t >= 1) { notes.push({ i: f.i, at: clock }); return false; }
        streak(ctx, [0, 1, 2, 3, 4, 5, 6].map((k) => fall(from, to, ease(clamp(t - 0.02 * (6 - k))))), color, 3.4 * z);
        f.head = fall(from, to, ease(t));
        return true;
      });
      notes = notes.filter((n) => clock - n.at < NOTE);
      notes.forEach((n) => {
        const t = clock - n.at, [x, y] = day.dots[n.i], color = TONE[tones[n.i]];
        ctx.globalAlpha = clamp(1 - t / 0.9); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 5 + t * 26, 0, TAU); ctx.stroke(); ctx.globalAlpha = 1;
      });
      const latest = notes.filter((n) => tones[n.i] === "bad").at(-1);
      const under = hit();
      canvas.style.cursor = under >= 0 ? "pointer" : "default";
      const label = under >= 0 ? under : latest?.i;
      if (label !== undefined) {
        const p = list[label], [x, y] = day.dots[label], color = TONE[tones[label]];
        const line = `${timeOf(p.time)}  ${money(p.amount)}  ${p.flags.length ? flagName(p.flags[0]) : `score ${p.score}`}`;
        ctx.font = `600 13px ${FONT}`;
        const wide2 = ctx.measureText(line).width + 20, left = Math.max(8, Math.min(w - wide2 - 8, x - wide2 / 2)), top = y - 38;
        ctx.fillStyle = "#1a1d22"; ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath(); ctx.rect(left, top, wide2, 26); ctx.fill(); ctx.stroke();
        ctx.beginPath(); ctx.arc(x, y, 7, 0, TAU); ctx.stroke();
        text(ctx, line, left + 10, top + 14, { color: "#fff", weight: 600 });
      }
    });
    stageRef.current = stage;

    const place = (e) => { const r = canvas.getBoundingClientRect(); pointer = [e.clientX - r.left, e.clientY - r.top]; };
    const leave = () => { pointer = null; };
    const click = (e) => { place(e); const i = hit(); if (i >= 0) live.current.onOpen?.(live.current.payments[i].id); };
    canvas.addEventListener("pointermove", place); canvas.addEventListener("pointerleave", leave); canvas.addEventListener("click", click);
    const refresh = requestAnimationFrame(() => { inks = readInks(canvas); stage.repaint(); });
    return () => {
      cancelAnimationFrame(refresh); stage.stop();
      canvas.removeEventListener("pointermove", place); canvas.removeEventListener("pointerleave", leave); canvas.removeEventListener("click", click);
    };
  }, []);

  return <canvas ref={canvasRef} role="img" aria-label="The day's payments moving through the check. The list below holds the same payments." />;
}
