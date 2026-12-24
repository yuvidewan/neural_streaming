// Opens a page in the test Chrome with its sound on one output device (2026-12-24: the sound's distance to
// its picture is measured on the laptop's speakers; Bluetooth headphones report an unsteady clock).
//   node hybrid_chrome_sound.mjs PORT URL SECONDS [DEVICE]    # Chrome runs with --remote-debugging-port=PORT, about:blank
const [port, url, seconds, device = "Speakers (Realtek"] = process.argv.slice(2);
let tab = null;
for (let i = 0; i < 80 && !tab; i++) {
  try { tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page" && t.url === "about:blank"); } catch (e) { /* starting */ }
  if (!tab) await new Promise((r) => setTimeout(r, 200));
}
const ws = new WebSocket(tab.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let id = 0;
const call = (method, params) => new Promise((r) => { const n = ++id; ws.addEventListener("message", (m) => { const d = JSON.parse(m.data); if (d.id === n) r(d); }); ws.send(JSON.stringify({ id: n, method, params })); });
const origin = new URL(url).origin;
await call("Page.enable", {});
console.log("speakerSelection:", JSON.stringify((await call("Browser.grantPermissions", { origin, permissions: ["speakerSelection"] })).error || "granted"));
await call("Page.navigate", { url: origin + "/hybrid/models.json" });
await new Promise((r) => setTimeout(r, 700));
const list = async () => (await call("Runtime.evaluate", { awaitPromise: true, returnByValue: true, expression: "navigator.mediaDevices.enumerateDevices().then((l)=>l.filter((d)=>d.kind==='audiooutput').map((d)=>[d.deviceId,d.label]))" })).result.result.value;
let all = await list();
if (!(all || []).some((d) => d[1].includes(device))) {
  await call("Browser.grantPermissions", { origin, permissions: ["audioCapture", "speakerSelection"] });   // names only, nothing is recorded
  all = await list();
}
const found = (all || []).find((d) => d[1].startsWith(device));
console.log("sound goes to:", found ? found[1] : `NOT FOUND in ${JSON.stringify(all)}`);
if (found) await call("Page.addScriptToEvaluateOnNewDocument", { source: `{ const A = AudioContext; window.AudioContext = class extends A { constructor(o = {}) { super({ ...o, sinkId: ${JSON.stringify(found[0])} }); } }; }` });
await call("Page.navigate", { url });
setTimeout(() => process.exit(0), 1000 * Number(seconds));
