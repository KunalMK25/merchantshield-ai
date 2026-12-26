import { useEffect, useRef } from "react";
import { drawRosette, ink, readInks, startCanvas } from "../utils/engraving";

const LANES = 9;
const SPEED = 0.105;           // share of the width per second
const isHeld = (p) => p.action === "BLOCK" || p.action === "STEP_UP_VERIFICATION";

// Payments cross the stage from the left, pass through the rosette, and go on or drop out for a check.
export default function PaymentStage({ payments, focus, theme, onPass }) {
  const canvasRef = useRef(null);
  const stageRef = useRef(null);
  const live = useRef({ payments, focus, onPass });
  useEffect(() => {
    live.current = { payments, focus, onPass };
    stageRef.current?.repaint();
  }, [payments, focus, onPass]);

  useEffect(() => {
    let inks = readInks();
    let next = 0, clock = 0, lastSpawn = 0, last = null, risk = 0.05, shownFocus = null;
    const moving = [];
    const spawn = (p, at = -0.03, big = false) => moving.push({ p, at, lane: big ? (LANES - 1) / 2 : (next * 4) % LANES, big, passed: at > 0.5 });

    const stage = startCanvas(canvasRef.current, (ctx, w, h, now) => {
      const dt = last === null ? 0 : Math.min(now - last, 0.05);
      last = now; clock += dt;
      const { payments: list, focus: f, onPass: pass } = live.current;

      if (list.length && !moving.length && next === 0) for (let i = 0; i < 14; i++) { spawn(list[next % list.length], i / 14); next++; }
      if (list.length && clock - lastSpawn > 0.75) { spawn(list[next % list.length]); next++; lastSpawn = clock; }
      if (f && f.key !== shownFocus) { shownFocus = f.key; spawn(f, 0, true); }

      const target = f?.score != null ? f.score / 100 : 0.05;
      risk += (target - risk) * Math.min(1, dt * 3 || 1);

      const cx = w / 2, cy = h / 2, radius = Math.min(h * 0.47, w * 0.36);
      const laneY = (lane) => cy + (lane - (LANES - 1) / 2) * h * 0.082;
      ctx.strokeStyle = inks.line; ctx.lineWidth = 1;
      for (let i = 0; i < LANES; i++) { ctx.beginPath(); ctx.moveTo(0, laneY(i)); ctx.lineTo(w, laneY(i)); ctx.stroke(); }

      for (let i = moving.length - 1; i >= 0; i--) {
        const m = moving[i];
        m.at += dt * SPEED * (m.big ? 2.6 : 1);
        if (!m.passed && m.at > 0.5) { m.passed = true; if (!m.big) pass(m.p); }
        const done = m.passed, held = done && isHeld(m.p);
        const past = Math.max(0, m.at - 0.5);
        const y = laneY(m.lane) + (held ? Math.min(1, past * 6) ** 2 * (h * 0.965 - laneY(m.lane)) : 0);
        if (m.at > 1.05) { moving.splice(i, 1); continue; }
        ctx.fillStyle = done ? ink(inks, held ? 1 : (m.p.score || 0) / 100) : inks.dash;
        if (m.big && !done) ctx.fillStyle = ink(inks, 0.5);
        const len = m.big ? 54 : 10 + Math.min(34, Math.sqrt(m.p.amount || 0) * 0.55);
        ctx.fillRect(m.at * w - len / 2, y - (m.big ? 4 : 1.5), len, m.big ? 8 : 3);
      }

      // Clear the middle so the score stays readable, then engrave the rosette over the lanes
      ctx.save(); ctx.globalCompositeOperation = "destination-out";
      ctx.beginPath(); ctx.arc(cx, cy, radius * 0.62, 0, Math.PI * 2); ctx.fill(); ctx.restore();
      drawRosette(ctx, { x: cx, y: cy, radius, risk, time: now, inks });
    });
    stageRef.current = stage;
    const refresh = requestAnimationFrame(() => { inks = readInks(); stage.repaint(); });
    return () => { cancelAnimationFrame(refresh); stage.stop(); };
  }, [theme]);

  return <canvas ref={canvasRef} aria-hidden="true" />;
}
