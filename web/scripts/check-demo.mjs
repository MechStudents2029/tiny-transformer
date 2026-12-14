// Headless smoke test of the demo (dependency-free: headless Chrome over CDP).
// Loads the page, waits for the weights, generates N characters, reads the timing the
// page reports, checks the attention panel rendered, and optionally saves a screenshot.
// usage: node scripts/check-demo.mjs <url> [chars=500] [screenshot.png] [width=1240] [height=1400]
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";

const [url, chars = "500", shot, w = "1240", h = "1400"] = process.argv.slice(2);
if (!url) { console.error("usage: node scripts/check-demo.mjs <url> [chars] [out.png]"); process.exit(2); }
const port = 9700 + Math.floor(Math.random() * 100);
const chrome = spawn(process.env.CHROME ?? "google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu",
  "--hide-scrollbars", `--remote-debugging-port=${port}`, `--user-data-dir=/tmp/tt-chrome-${port}`, "about:blank"],
  { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fail = (msg) => { console.error("FAIL:", msg); chrome.kill(); process.exit(1); };

let targets;
for (let i = 0; i < 50 && !targets; i++) {
  try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch { await sleep(200); }
}
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0;
const pending = new Map();
const errors = [];
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); }
  if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description ?? "exception");
  if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push(JSON.stringify(d.params.args));
  if (d.method === "Network.responseReceived" && d.params.response.status >= 400) errors.push(`${d.params.response.status} ${d.params.response.url}`);
};
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.result.value;

await send("Emulation.setDeviceMetricsOverride", { width: Number(w), height: Number(h), deviceScaleFactor: 1, mobile: false });
await send("Runtime.enable");
await send("Network.enable");
await send("Page.enable");
const t0 = Date.now();
await send("Page.navigate", { url });
for (let i = 0; i < 100 && !(await evaluate("document.body?.dataset.ready === '1'")); i++) {
  if (await evaluate("!!document.body?.dataset.error")) fail(await evaluate("document.body.dataset.error"));
  await sleep(100);
}
if (!(await evaluate("document.body.dataset.ready === '1'"))) fail("page never became ready");
console.log(`ready (weights loaded, model built) after ${Date.now() - t0} ms`);

await evaluate(`(() => { const l = document.getElementById('len'); l.max = '2000'; l.value = '${chars}';
  l.dispatchEvent(new Event('input')); document.getElementById('go').click(); })()`);
for (let i = 0; i < 600 && !(await evaluate("!!document.body.dataset.msPerChar")); i++) await sleep(100);
const res = await evaluate(`({ ms: document.body.dataset.msPerChar, n: document.body.dataset.generated,
  stats: document.getElementById('stats').textContent, out: document.getElementById('output').textContent,
  heads: document.querySelectorAll('#heads canvas').length, tokens: document.querySelectorAll('#tokens .tok').length,
  sources: document.getElementById('source').options.length, label: document.getElementById('head-label').textContent })`);
if (!res.ms) fail("generation did not finish");
console.log(`generated ${res.n} chars: ${res.stats}`);
console.log(`attention panel: ${res.heads} head thumbnails, ${res.tokens} context characters, ${res.sources} texts`);
console.log(`head label: ${res.label}`);
console.log("--- sample ---\n" + res.out.slice(0, 400) + "\n--------------");
if (res.heads !== 8 || res.tokens < 1 || Number(res.n) !== Number(chars)) fail("attention panel or output incomplete");
if (shot) {
  await evaluate("window.scrollTo(0, 0)");
  await sleep(300);
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
  writeFileSync(shot, Buffer.from(r.result.data, "base64"));
  console.log("screenshot:", shot);
}
if (errors.length) fail("page errors: " + errors.join(" | "));
console.log("OK");
ws.close(); chrome.kill(); process.exit(0);
