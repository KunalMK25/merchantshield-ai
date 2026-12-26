import { useEffect, useRef } from "react";
import { drawRosette, prefersStill, readInks, startCanvas } from "../utils/engraving";
import { HOME, attackPlan, buildBoard, lengthOf, placeIndex, slice, startOf } from "../utils/network";

const SPAWN = 0.24, INBOUND = 2.3, OUTBOUND = 2.1, DROP = 1.3;      // seconds
const FONT = '"Archivo Variable", "Helvetica Neue", Arial, sans-serif';
const COLOR = { clear: "#ffffff", watch: "#ffc53d", stop: "#ff6a3d", deep: "#084a8c", housing: "#0a2a4c" };
const TAU = Math.PI * 2;
const clamp = (v) => Math.max(0, Math.min(1, v));
const ease = (t) => t * t * (3 - 2 * t);
const outcome = (p) => (p.action === "BLOCK" ? "stop" : p.action === "STEP_UP_VERIFICATION" ? "watch" : "clear");

function line(ctx, points, color, width) {
  if (points.length < 2) return;
  ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.beginPath(); points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke();
}

function tag(ctx, text, x, y, { fill = COLOR.housing, color = "#fff", align = "left" } = {}) {
  ctx.font = `600 14px ${FONT}`;
  const w = ctx.measureText(text).width + 14, left = align === "right" ? x - w : align === "center" ? x - w / 2 : x;
  ctx.fillStyle = fill; ctx.fillRect(left, y - 11, w, 22);
  ctx.fillStyle = color; ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(text, left + 7, y + 1);
}

function caption(ctx, text, x, y, align) {
  ctx.font = `600 11px ${FONT}`; ctx.fillStyle = "#fff"; ctx.textAlign = align; ctx.textBaseline = "middle"; ctx.fillText(text, x, y);
}

function flyingBird(ctx, x, y, angle, flap, size, color) {
  ctx.save(); ctx.translate(x, y); ctx.rotate(angle);
  ctx.strokeStyle = color; ctx.lineWidth = 2.4;
  ctx.beginPath(); ctx.moveTo(-size * 0.5 * flap, -size); ctx.lineTo(size * 0.35, 0); ctx.lineTo(-size * 0.5 * flap, size); ctx.stroke();
  ctx.restore();
}

function perchedBird(ctx, x, y, side, z, color) {
  ctx.fillStyle = color;
  ctx.beginPath(); ctx.ellipse(x, y - 8 * z, 4.6 * z, 7 * z, side * 0.28, 0, TAU); ctx.fill();
  ctx.beginPath(); ctx.arc(x + side * 2.6 * z, y - 15.5 * z, 3.5 * z, 0, TAU); ctx.fill();
  ctx.beginPath(); ctx.moveTo(x + side * 5.4 * z, y - 16.8 * z); ctx.lineTo(x + side * 9.6 * z, y - 15 * z); ctx.lineTo(x + side * 5.4 * z, y - 13.8 * z); ctx.fill();
  ctx.beginPath(); ctx.moveTo(x - side * z, y - 5 * z); ctx.lineTo(x - side * 6.4 * z, y + 8 * z); ctx.lineTo(x - side * 2.6 * z, y + 8.6 * z); ctx.lineTo(x + side * 2 * z, y - 2 * z); ctx.fill();
}

// The whole day on one board. Payments leave a customer, cross the seal and carry on to a place, or drop out
// and land on the wire. `focus` is the payment the viewer sent, `onTick` reports each payment as it
// sets off and `onPass` as it is checked.
export default function NetworkStage({ payments, focus, theme, onPass, onTick }) {
  const canvasRef = useRef(null);
  const stageRef = useRef(null);
  const live = useRef({});
  useEffect(() => {
    live.current = { payments, focus, onPass, onTick };
    stageRef.current?.repaint();
  }, [payments, focus, onPass, onTick]);

  useEffect(() => {
    const still = prefersStill();        // one frame and no elapsed time, so birds are shown already landed
    let inks = readInks(canvasRef.current);
    let board = null, boardKey = "", next = 0, clock = 0, spawned = 0, last = null, risk = 0.05;
    let moving = [], birds = [], lamps = [], sent = null;

    const reset = () => { next = 0; moving = []; lamps = []; birds.forEach((b) => { b.leaving ??= clock; }); };
    const land = (kind, key) => birds.push({ kind, from: [board.cx, board.cy + board.radius * 0.8], at: clock, key, side: birds.length % 3 ? 1 : -1 });

    const stage = startCanvas(canvasRef.current, (ctx, w, h, now) => {
      const { payments: list, focus: f, onPass: pass, onTick: tick } = live.current;
      const dt = last === null ? 0 : Math.min(now - last, 0.05);
      last = now; clock += dt;
      const key = `${w}x${h}:${list.length}:${list[0]?.id}`;
      if (key !== boardKey) { board = buildBoard(w, h, list); boardKey = key; reset(); birds = []; }
      const b = board, z = b.narrow ? 0.72 : 1;
      ctx.lineCap = "butt"; ctx.lineJoin = "miter";

      // Clusters of customers
      ctx.strokeStyle = "rgba(255,255,255,.2)"; ctx.lineWidth = 1; ctx.beginPath();
      b.hubs.forEach((hub) => hub.dots.forEach(([x, y]) => { ctx.moveTo(hub.x, hub.y); ctx.lineTo(x, y); }));
      ctx.stroke();
      ctx.fillStyle = "rgba(255,255,255,.78)"; ctx.beginPath();
      b.hubs.forEach((hub) => hub.dots.forEach(([x, y]) => { ctx.moveTo(x + 2, y); ctx.arc(x, y, b.narrow ? 1.2 : 2, 0, TAU); }));
      ctx.fill();

      // Tracks with a lamp housing at every switch
      const rails = [...b.into, ...b.out];
      rails.forEach((r) => line(ctx, r, "rgba(6,30,66,.55)", b.narrow ? 3 : 6));
      ctx.fillStyle = COLOR.housing;
      rails.forEach((r) => r.slice(1, 3).forEach(([x, y]) => ctx.fillRect(x - 5 * z, y - 5 * z, 10 * z, 10 * z)));

      // Send the day's payments, in order, then start the day again
      if (!f && list.length && clock - spawned > SPAWN) {
        if (next >= list.length) { if (!moving.length) reset(); }
        else { const p = list[next++]; moving.push({ p, at: clock, ...startOf(b, p) }); spawned = clock; tick?.(p); }
      }
      moving = moving.filter((m) => {
        const t = clock - m.at, kind = outcome(m.p);
        if (t < INBOUND) {
          const path = [m.dot, ...b.into[m.hub]], head = lengthOf(path) * (t / INBOUND);
          line(ctx, slice(path, Math.max(0, head - 30 * z), head), COLOR.clear, 4 * z);
          return true;
        }
        if (!m.passed) { m.passed = true; pass?.(m.p); if (kind !== "clear") land(kind); }
        if (kind !== "clear") return false;
        const place = placeIndex(m.p), path = b.out[place], head = lengthOf(path) * ((t - INBOUND) / OUTBOUND);
        line(ctx, slice(path, Math.max(0, head - 30 * z), head), COLOR.clear, 4 * z);
        if (t > INBOUND + OUTBOUND) { lamps[place] = clock; return false; }
        return true;
      });

      // Places, with a lamp that lights when a payment arrives
      b.places.forEach((p, i) => {
        const lit = clamp(1 - (clock - (lamps[i] ?? -9)) / 0.6);
        ctx.fillStyle = COLOR.housing; ctx.fillRect(p.x - 7 * z, p.y - 9 * z, 14 * z, 18 * z);
        ctx.fillStyle = lit ? `rgba(255,255,255,${0.25 + lit * 0.75})` : "rgba(255,255,255,.25)"; ctx.fillRect(p.x - 3.5 * z, p.y - 5.5 * z, 7 * z, 11 * z);
        if (b.narrow) caption(ctx, p.label, w - 6, p.y - 11, "right"); else tag(ctx, p.label, p.x + 7, p.y);
      });
      b.hubs.forEach((hub) => {
        ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(hub.x, hub.y, 7 * z, 0, TAU); ctx.fill();
        if (b.narrow) caption(ctx, hub.label, Math.max(6, hub.x - hub.reach), hub.y + hub.reach + 9, "left"); else tag(ctx, hub.label, hub.x, hub.y - hub.reach - 10, { align: "center" });
      });

      // The payment the viewer sent
      if (f && f.key !== sent?.key) sent = { key: f.key, at: clock, plan: attackPlan(b, f.scenario), done: false };
      if (!f) sent = null;
      if (sent) {
        const t = clock - sent.at;
        ctx.fillStyle = `rgba(10,95,174,${0.62 * clamp(t * 4)})`; ctx.fillRect(0, 0, w, h - 90);
        sent.plan.lines.forEach((l) => {
          const grown = lengthOf(l.points) * ease(clamp((t - l.from) / (l.to - l.from)));
          ctx.save(); if (l.dashed) ctx.setLineDash([9, 7]); if (l.copy) ctx.translate(0, 9 * z);
          line(ctx, slice(l.points, 0, grown), l.bad ? COLOR.stop : COLOR.clear, 7 * z); ctx.restore();
        });
        sent.plan.nodes.forEach((n) => {
          const a = clamp((t - n.from) * 5), [x, y] = n.at;
          ctx.globalAlpha = a; ctx.fillStyle = COLOR.stop;
          if (n.device) { ctx.fillRect(x - 9, y - 15, 18, 30); ctx.fillStyle = COLOR.housing; ctx.fillRect(x - 6, y - 11, 12, 19); }
          else { ctx.beginPath(); ctx.arc(x, y, 11, 0, TAU); ctx.fill(); ctx.strokeStyle = COLOR.stop; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, y, 11 + 9 * a, 0, TAU); ctx.stroke(); }
          tag(ctx, n.label, x + (b.narrow ? 0 : 26), y - (b.narrow ? 30 : 0), { fill: COLOR.stop, color: "#1c0b04", align: b.narrow ? "center" : "left" });
          ctx.globalAlpha = 1;
        });
        const hub = b.hubs[HOME];
        ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(hub.x, hub.y, 10, 0, TAU); ctx.fill();
        tag(ctx, "Customer", hub.x, hub.y - 26, { align: "center" });
        if (f.score != null) {
          if (!sent.done) { sent.done = true; sent.scored = clock; if (outcome(f) !== "clear") land(outcome(f), f.key); }
          if (outcome(f) === "clear") line(ctx, slice(b.out[0], 0, lengthOf(b.out[0]) * ease(clamp((clock - sent.scored) / 0.9))), COLOR.clear, 7 * z);
        }
      }

      // The wire: stopped payments on the left, checks on the right
      const sag = (x) => b.wire + Math.sin((x / w) * Math.PI) * 12;
      ctx.strokeStyle = "#071c3a"; ctx.lineWidth = 2; ctx.beginPath();
      for (let x = 0; x <= w; x += 20) ctx.lineTo(x, sag(x));
      ctx.stroke();
      const count = { stop: 0, watch: 0 }, gap = b.narrow ? 13 : 24, room = Math.floor((w * 0.44) / gap);
      birds = birds.filter((bird) => bird.leaving === undefined || clock - bird.leaving < DROP);
      const total = { stop: 0, watch: 0 }; birds.forEach((bird) => { total[bird.kind]++; });
      birds.forEach((bird) => {
        const nth = count[bird.kind]++, place = nth - Math.max(0, total[bird.kind] - room);
        if (place < 0) return;
        const x = bird.kind === "stop" ? w * 0.03 + place * gap + 8 : w * 0.97 - place * gap - 8, y = sag(x);
        bird.x = bird.x === undefined ? x : bird.x + (x - bird.x) * Math.min(1, dt * 6 || 1);
        const t = still ? 1 : ease(clamp((clock - bird.at) / DROP)), gone = bird.leaving === undefined ? 0 : ease(clamp((clock - bird.leaving) / DROP));
        const mark = bird.key && bird.key === f?.key;
        if (t < 1 || gone) {
          const px = bird.from[0] + (bird.x - bird.from[0]) * t + gone * 160, py = bird.from[1] + (y - 8 - bird.from[1]) * t - Math.sin(t * Math.PI) * 26 - gone * h * 0.8;
          flyingBird(ctx, px, py, gone ? -1 : bird.kind === "stop" ? 2.6 : 0.5, Math.sin(clock * 16 + nth), mark ? 13 : 8, COLOR[bird.kind]);
        } else {
          if (mark) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(bird.x, y - 9, 19, 0, TAU); ctx.stroke(); }
          perchedBird(ctx, bird.x, y, bird.side, b.narrow ? 0.7 : 1.15, COLOR[bird.kind]);
        }
      });

      // The banknote seal does the checking
      risk += ((f?.score != null ? f.score / 100 : 0.05) - risk) * Math.min(1, dt * 3 || 1);
      ctx.fillStyle = COLOR.deep; ctx.beginPath(); ctx.arc(b.cx, b.cy, b.radius * 0.93, 0, TAU); ctx.fill();
      drawRosette(ctx, { x: b.cx, y: b.cy, radius: b.radius, risk, time: now, inks });
    });
    stageRef.current = stage;
    const refresh = requestAnimationFrame(() => { inks = readInks(canvasRef.current); stage.repaint(); });
    return () => { cancelAnimationFrame(refresh); stage.stop(); };
  }, [theme]);

  return <canvas ref={canvasRef} aria-hidden="true" />;
}
