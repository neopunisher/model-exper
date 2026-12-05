// model-exper in a Web Worker: loads the WebAssembly build and a model from Hugging
// Face, then runs REPL lines for web/index.html through transport.js.
//
// Messages in:  {type: "load", model, assets, hub}   {type: "cmd", id, line}
//               {type: "state", id}   {type: "next", id, steps, k}   {type: "stop"}
//               {type: "put", id, name, bytes} (an upload; the result is its path)
// Messages out: {t: "progress", label, loaded, total}   {t: "ready"}   {t: "fail", text}
//               {t: "ev", id, ev}   {t: "done", id}   {t: "result", id, value}
//
// Calls into the model run one at a time (a queue), except stop, which is a flag the
// `:gen` loop reads between tokens. CLIP's image tower is fetched only for the first
// `:canon picture`, with its progress sent as {t: "progress"} events of that command.
import init, { Playground } from "./pkg/model_exper_wasm.js";

let pg = null;
let manifest = {}, assetsUrl = null;
let stopping = false;
let queue = Promise.resolve();
const tick = () => new Promise((r) => setTimeout(r, 0));

// Fetch with progress, through the Cache API so a reload does not download again.
async function bytes(url, label, progress = (m) => postMessage(m)) {
  const cache = await caches.open("model-exper").catch(() => null);
  let res = cache && (await cache.match(url));
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`${label}: HTTP ${res.status}`);
    if (cache) cache.put(url, res.clone()).catch(() => {});
  }
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let loaded = 0, shown = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    if (loaded - shown > 1 << 20 || loaded === total) { progress({ t: "progress", label, loaded, total }); shown = loaded; }
  }
  const out = new Uint8Array(loaded);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

async function load({ model, assets, hub = "https://huggingface.co/" }) {
  postMessage({ t: "progress", label: "WebAssembly", loaded: 0, total: 0 });
  await init();
  const hf = (f) => `${hub}${model}/resolve/main/${f}`;
  const config = new TextDecoder().decode(await bytes(hf("config.json"), "config.json"));
  const tokenizer = await bytes(hf("tokenizer.json"), "tokenizer.json");
  const weights = await bytes(hf("model.safetensors"), "model weights");
  postMessage({ t: "progress", label: "building the model", loaded: 0, total: 0 });
  await tick();
  pg = new Playground(model, config, weights, tokenizer);
  // What has been built for this model: its directions and persona space.
  assetsUrl = assets;
  manifest = await fetch(new URL("manifest.json", assets)).then((r) => r.json());
  for (const name of manifest.directions || []) {
    pg.add_direction(name, await bytes(new URL(`dirs/d.${name}.safetensors`, assets).href, `direction: ${name}`));
  }
  if (manifest.persona) {
    const json = await fetch(new URL("persona/persona.json", assets)).then((r) => r.text());
    pg.set_persona(json, await bytes(new URL("persona/persona.safetensors", assets).href, "persona space"));
  }
  if (manifest.canonical) {
    const text = (f) => fetch(new URL(`canonical/${f}`, assets)).then((r) => r.text());
    pg.set_canonical(await text("canonical.json"), await bytes(new URL("canonical/canonical.safetensors", assets).href, "canonical space"),
      await text("atlas.json"), await bytes(new URL("canonical/atlas.safetensors", assets).href, "map of known subjects"));
    if (manifest.pictures) pg.offer_pictures();
  }
  postMessage({ t: "ready" });
}

// CLIP's image tower and the picture map, the first time a picture is placed.
async function loadPictures(id) {
  const progress = (ev) => postMessage({ t: "ev", id, ev });
  const at = (f) => new URL(`canonical/${f}`, assetsUrl).href;
  const json = await fetch(at("pictures.json")).then((r) => r.text());
  const map = await bytes(at("pictures.safetensors"), "picture map", progress);
  const clip = await bytes(at("clip_vision.safetensors"), "CLIP's image tower", progress);
  progress({ t: "progress", label: "building CLIP", loaded: 0, total: 0 });
  await tick();
  pg.set_pictures(json, map, clip);
}

async function cmd({ id, line }) {
  const on = (s) => postMessage({ t: "ev", id, ev: JSON.parse(s) });
  const started = performance.now();
  if (manifest.pictures && /^:canon\s+picture\b/.test(line.trim()) && !pg.pictures_loaded()) await loadPictures(id);
  stopping = false;
  let more = pg.exec(line, on);
  while (more) {
    await tick();
    if (stopping) { pg.cancel(on); break; }
    more = pg.resume(on);
  }
  stopping = false;
  postMessage({ t: "ev", id, ev: { t: "took", line, secs: (performance.now() - started) / 1000 } });
  postMessage({ t: "ev", id, ev: JSON.parse(pg.state()) });
  postMessage({ t: "done", id });
}

onmessage = (e) => {
  const m = e.data;
  if (m.type === "stop") { stopping = true; return; }
  queue = queue.then(async () => {
    try {
      if (m.type === "load") await load(m);
      else if (!pg) throw new Error("the model is not loaded");
      else if (m.type === "cmd") await cmd(m);
      else if (m.type === "state") postMessage({ t: "result", id: m.id, value: JSON.parse(pg.state()) });
      else if (m.type === "put") postMessage({ t: "result", id: m.id, value: pg.put_file(m.name, m.bytes) });
      else if (m.type === "next") postMessage({ t: "result", id: m.id, value: JSON.parse(pg.next(m.steps, m.k)) });
    } catch (err) {
      postMessage({ t: "fail", id: m.id, text: String(err?.message || err) });
    }
  });
};
