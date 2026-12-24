// Pass mark 4 of "Broken streams" (docs/PLAN_hybrid.md): videos with nothing playable in them. The player
// must say so clearly within 10 s of opening the page, as a file and live, and must not wait for ever.
//   node hybrid_nothing.mjs PORT FOLDER        # Chrome runs with --remote-debugging-port=PORT, about:blank;
//                                              # serve.py on 8765; FOLDER has the nothing_*.ts files
//   node hybrid_nothing.mjs PORT FOLDER a.mp4 ...      # only these files ("MP4 files", pass mark 5)
import http from "node:http";
import { readFileSync } from "node:fs";

const [port, folder, ...only] = process.argv.slice(2), HOST = "http://127.0.0.1:8765", LIMIT = 10000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let tab = null;
for (let i = 0; i < 80 && !tab; i++) {
  try { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page" && t.url === "about:blank"); } catch (e) { /* starting */ }
  if (!tab) await sleep(200);
}
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let id = 0;
const call = (method, params) => new Promise((r) => {
  const n = ++id, hear = (m) => { const d = JSON.parse(m.data); if (d.id === n) { ws.removeEventListener("message", hear); r(d); } };
  ws.addEventListener("message", hear);
  ws.send(JSON.stringify({ id: n, method, params }));
});
const shown = async () => (await call("Runtime.evaluate", { returnByValue: true, expression: "document.getElementById('status')?.textContent" })).result?.result?.value || "";
// a sender: the bytes go out at once, the connection stays open for `ms`
const send = (name, bytes, ms) => new Promise((done) => {
  const r = http.request(`${HOST}/live/${name}`, { method: "POST" }, (a) => { a.resume(); a.on("end", done); });
  r.on("error", done);
  r.flushHeaders();
  if (bytes.length) r.write(bytes);
  setTimeout(() => r.end(), ms);
});
const CLEAR = /^failed: (this file is empty|there is no |the video in this file is |this MP4 file is incomplete|the index of this|none of the pictures|the video could not be loaded|the live stream ended before|live stream: HTTP 404)|still waiting$/;
const out = [];
const look = async (name, query) => {
  const t = performance.now();
  await call("Page.navigate", { url: `${HOST}/hybrid/player.html?${query}&name=nothing_page` });
  let text = "", at = null;
  while (performance.now() - t < LIMIT + 5000) {
    text = await shown();
    if (CLEAR.test(text)) { at = (performance.now() - t) / 1000; break; }
    await sleep(100);
  }
  out.push({ case: name, seconds: at, says: text, passed: at !== null && at <= LIMIT / 1000 });
  await call("Page.navigate", { url: "about:blank" });
};
for (const f of only) await look(f, `stream=/scratch/${f}&decoder=software`);
if (only.length) { console.log(JSON.stringify(out)); process.exit(0); }
const NAMES = ["empty", "random", "page", "sound", "cut"];
for (const n of NAMES) await look(`file: ${n}`, `stream=/scratch/nothing_${n}.ts&decoder=software`);
await look("file: missing", "stream=/scratch/nothing_there.ts&decoder=software");
await look("file: random, named as raw H.264", "stream=/scratch/nothing_random.264&decoder=software");
for (const n of NAMES) {
  const bytes = readFileSync(`${folder}/nothing_${n}.ts`);
  await send(`ended_${n}`, bytes, 0);
  await look(`live, ended: ${n}`, `live=/live/ended_${n}.ts`);
  send(`open_${n}`, bytes, LIMIT + 6000);
  await sleep(200);
  await look(`live, sender still there: ${n}`, `live=/live/open_${n}.ts`);
}
await look("live: missing", "live=/live/nobody.ts");
console.log(JSON.stringify(out));
process.exit(0);
