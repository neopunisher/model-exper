// The in-browser build's transport for web/index.html: sets window.MX_API, which the
// page uses instead of the --serve server's HTTP endpoints, and shows a loading screen
// while the model downloads. Load it before the page's own script:
//
//   <script src="wasm/transport.js" data-model="HuggingFaceTB/SmolLM2-135M-Instruct"
//           data-assets="assets/"></script>
//
// data-assets is the folder holding manifest.json, dirs/ and persona/ for that model,
// and demos.json, the scripts the Demo menu offers. data-hub, if set, is where the
// model's files are fetched from instead of Hugging Face (a site that hosts its own
// copy: HUB/<repo>/resolve/main/<file>).
(() => {
  const me = document.currentScript;
  const base = new URL(".", me.src);
  const model = me.dataset.model || "HuggingFaceTB/SmolLM2-135M-Instruct";
  const assets = new URL(me.dataset.assets || "assets/", document.baseURI);
  const hub = new URL(me.dataset.hub || "https://huggingface.co/", document.baseURI).href;
  const worker = new Worker(new URL("worker.js", base), { type: "module" });
  const hubHost = new URL(hub).host;
  const from = hubHost === "huggingface.co" ? "Hugging Face (huggingface.co)" : hubHost;

  let seq = 0;
  const pending = new Map();
  let ready, failed;
  const readyP = new Promise((res, rej) => { ready = res; failed = rej; });

  // A loading screen in the page's own colours, until the model is ready.
  const veil = document.createElement("div");
  veil.id = "mx-veil";
  veil.innerHTML = `<style>
    #mx-veil { position: fixed; inset: 0; z-index: 50; display: grid; place-items: center; background: color-mix(in srgb, var(--surface-0, #121211) 92%, transparent); }
    #mx-veil .box { width: min(460px, calc(100vw - 32px)); background: var(--surface-1, #1a1a19); border: 1px solid var(--border, #383835); border-radius: 10px; padding: 18px 20px; font: 14px/1.5 var(--sans, system-ui); color: var(--text-primary, #f0efec); }
    #mx-veil h2 { margin: 0 0 6px; font-size: 16px; }
    #mx-veil p { margin: 0 0 12px; color: var(--text-secondary, #c3c2b7); font-size: 13px; }
    #mx-veil .bar { height: 8px; border-radius: 4px; background: var(--surface-2, #242422); overflow: hidden; }
    #mx-veil .bar i { display: block; height: 100%; width: 0; background: var(--series-1, #3987e5); transition: width .2s; }
    #mx-veil .what { margin-top: 8px; font: 12px var(--mono, monospace); color: var(--text-muted, #8f8d85); }
    #mx-veil .err { color: var(--critical, #e66767); }
    #mx-veil button { margin-top: 4px; font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid var(--series-1, #3987e5); background: var(--series-1, #3987e5); color: #fff; cursor: pointer; }
    #mx-veil .progress { display: none; }
    #mx-veil.loading .progress { display: block; }
    #mx-veil.loading button { display: none; }
  </style><div class="box"><h2>Loading ${model.split("/")[1]}</h2>
    <p>The model runs in this tab, on WebAssembly. Loading it fetches its weights, about 260 MB, from ${from}, once: the browser keeps them for next time. Nothing you type is sent anywhere.</p>
    <button type="button">Load the model</button>
    <div class="progress"><div class="bar"><i></i></div><div class="what">starting</div></div></div>`;
  const show = () => document.body.append(veil);
  if (document.body) show(); else addEventListener("DOMContentLoaded", show);
  const mb = (n) => `${(n / 1048576).toFixed(0)} MB`;

  worker.onmessage = (e) => {
    const m = e.data;
    if (m.t === "progress") {
      veil.querySelector(".bar i").style.width = m.total ? `${(100 * m.loaded) / m.total}%` : "100%";
      veil.querySelector(".what").textContent = m.total ? `${m.label}: ${mb(m.loaded)} of ${mb(m.total)}` : m.label;
      return;
    }
    if (m.t === "ready") { veil.remove(); ready(); return; }
    const p = pending.get(m.id);
    if (m.t === "fail" && !p) {
      const w = veil.querySelector(".what"); w.textContent = m.text; w.classList.add("err");
      failed(new Error(m.text));
      return;
    }
    if (!p) return;
    if (m.t === "ev") p.onEvent?.(m.ev);
    else if (m.t === "done") { pending.delete(m.id); p.resolve(); }
    else if (m.t === "result") { pending.delete(m.id); p.resolve(m.value); }
    else if (m.t === "fail") { pending.delete(m.id); p.reject(new Error(m.text)); }
  };
  const call = (msg, onEvent) => new Promise((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve, reject, onEvent });
    worker.postMessage({ ...msg, id });
  });
  // Nothing is fetched from Hugging Face until the visitor asks, unless the weights
  // are already in this browser's cache from a visit before.
  const start = () => { veil.classList.add("loading"); worker.postMessage({ type: "load", model, assets: assets.href, hub }); };
  veil.querySelector("button").addEventListener("click", start);
  const weights = `${hub}${model}/resolve/main/model.safetensors`;
  (self.caches ? caches.open("model-exper").then((c) => c.match(weights)) : Promise.resolve(null))
    .then((hit) => { if (hit) start(); }, () => {});

  window.MX_API = {
    browser: true,
    ready: readyP,
    cmd: (line, onEvent) => call({ type: "cmd", line }, onEvent),
    state: () => call({ type: "state" }),
    next: (steps, k) => call({ type: "next", steps, k }).catch((err) => ({ t: "error", text: err.message })),
    demos: () => fetch(new URL("demos.json", assets)).then((r) => r.json()),
    stop: () => worker.postMessage({ type: "stop" }),
    // An upload stays in the worker, under a path `:canon picture` takes.
    upload: async (file) => ({ path: await call({ type: "put", name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) }) }),
  };
})();
