#!/usr/bin/env node
// Captures the dashboard screenshots used in the README.
//
//   node scripts/capture_screenshots.mjs [baseUrl] [outDir]
//
// Needs the app running with at least one nightly run in it, and Google Chrome. No npm packages: it drives
// headless Chrome over its remote-debugging protocol. Set CHROME_PATH to use another Chrome.

import { spawn } from "node:child_process";
import { mkdtempSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const BASE = process.argv[2] || "http://localhost:8000";
const OUT = process.argv[3] || "docs/screenshots";
const CHROME = process.env.CHROME_PATH || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PORT = 9333;
const WIDTH = 1440;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const press = (text) => `[...document.querySelectorAll('button')].find((b) => b.textContent.includes(${JSON.stringify(text)}))?.click()`;
// Opens the most suspicious payment of the day that matches
const open = (test) => `fetch('/threats/live').then((r) => r.json()).then(({ payments }) => {
  const found = payments.filter((p) => ${test}).sort((a, b) => b.score - a.score)[0]; if (found) location.hash = '/live/' + found.id; })`;

const SHOTS = [
  { file: "live.png", route: "live", height: 900, run: press("Show the whole day"), after: 1500 },
  { file: "payments.png", route: "live", height: 900, run: `document.querySelector('.tone-key.tone-bad').click(); document.querySelector('.pay-list').scrollIntoView()`, after: 900 },
  { file: "man-in-the-middle.png", route: "live", height: 900, run: open(`p.action === 'BLOCK' && p.flags.includes('CHANGED_MIDWAY')`), after: 5000 },
  { file: "unlike-customer.png", route: "live", height: 900, run: open(`p.action === 'BLOCK' && !p.flags.length`), after: 5000 },
  { file: "score.png", route: "evaluate", height: 1000, run: press("New device, unfamiliar region"), after: 3000 },
  { file: "hero.png", route: "hero", height: 1500 },
  { file: "attacks.png", route: "info/attacks", height: 1100, after: 4000 },
  { file: "drift.png", route: "info/drift", height: 1000 },
  { file: "alerts.png", route: "info/alerts", height: 1000 },
  { file: "human-review.png", route: "review", height: 900 },
  { file: "decision.png", route: "review", height: 1000, run: `document.querySelector('.review-row').click(); setTimeout(() => { ${press("Risk score")}; }, 1500); setTimeout(() => document.querySelector('.tiles').scrollIntoView({ block: 'center' }), 2300)`, after: 5000 },
];

async function main() {
  mkdirSync(OUT, { recursive: true });
  const profile = mkdtempSync(join(tmpdir(), "ms-shots-"));
  const chrome = spawn(CHROME, [
    "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
    "--hide-scrollbars", "--no-first-run", "--disable-gpu", "about:blank",
  ], { stdio: "ignore" });

  try {
    let target;
    for (let i = 0; i < 50 && !target; i++) {
      await sleep(200);
      try {
        const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
        target = list.find((t) => t.type === "page");
      } catch { /* Chrome still starting */ }
    }
    if (!target) throw new Error("Could not connect to Chrome. Is CHROME_PATH correct?");

    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    let id = 0;
    const pending = new Map();
    ws.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    };
    const send = (method, params = {}) => new Promise((res) => {
      const myId = ++id;
      pending.set(myId, res);
      ws.send(JSON.stringify({ id: myId, method, params }));
    });
    const evalJs = async (expression) =>
      (await send("Runtime.evaluate", { expression, returnByValue: true })).result?.result?.value;

    await send("Page.enable");
    // The browser keeps the theme per site, so a page has to be open before it can be set
    await send("Page.navigate", { url: BASE });
    await sleep(600);
    await evalJs(`localStorage.setItem('ms-theme', 'dark')`);
    for (const shot of SHOTS) {
      await send("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: shot.height, deviceScaleFactor: 1.25, mobile: false });
      await send("Page.navigate", { url: `${BASE}/?t=${Date.now()}#/${shot.route}` });
      await sleep(2500);
      if (shot.run) await evalJs(shot.run);
      await sleep(shot.after || 500);
      const { result } = await send("Page.captureScreenshot", { format: "png" });
      writeFileSync(join(OUT, shot.file), Buffer.from(result.data, "base64"));
      console.log(`saved ${join(OUT, shot.file)}  (${WIDTH}x${shot.height})`);
    }
    ws.close();
  } finally {
    chrome.kill();
  }
}

main().catch((e) => { console.error(e.message); process.exit(1); });
