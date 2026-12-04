#!/usr/bin/env bash
# Assemble the in-browser playground as one static folder:
#
#   wasm/site.sh OUT [MODEL] [BASE]
#
#   SELF_HOST=1 also copies MODEL's files from the local Hugging Face cache into
#   OUT/hub/, and the page fetches them from there instead of huggingface.co.
#
#   OUT/index.html          web/index.html, with wasm/transport.js loaded first
#   OUT/wasm/               worker.js, transport.js, pkg/ (from wasm/build.sh)
#   OUT/assets/             manifest.json, dirs/, persona/, canonical/ and demos.json for MODEL
#
# MODEL (default HuggingFaceTB/SmolLM2-135M-Instruct) is fetched by the visitor's
# browser from Hugging Face; its directions and persona space come from this
# project's assets dir for it (out/models/<repo>/, made with
# data/demos/build_directions.repl and :persona build). BASE, if given, becomes the
# page's <base href>, for a host that serves the page at an address without a
# trailing slash (cartercole.net serves OUT/index.html as /model-exper/app).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
OUT="${1:?usage: wasm/site.sh OUT [MODEL] [BASE]}"
MODEL="${2:-HuggingFaceTB/SmolLM2-135M-Instruct}"
BASE="${3:-}"
ASSETS="$ROOT/out/models/${MODEL//\//__}"

[[ -f "$ROOT/web/wasm/pkg/model_exper_wasm_bg.wasm" ]] || "$HERE/build.sh"
[[ -d "$ASSETS" ]] || { echo "no assets for $MODEL in $ASSETS" >&2; exit 1; }

rm -rf "$OUT" && mkdir -p "$OUT/wasm" "$OUT/assets/dirs"
cp -R "$ROOT/web/wasm/worker.js" "$ROOT/web/wasm/transport.js" "$ROOT/web/wasm/pkg" "$OUT/wasm/"

HUB=""
if [[ -n "${SELF_HOST:-}" ]]; then
  SNAP="$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${MODEL//\//--}/snapshots/"* | head -1)"
  mkdir -p "$OUT/hub/$MODEL/resolve/main"
  for f in config.json tokenizer.json model.safetensors; do cp -L "$SNAP/$f" "$OUT/hub/$MODEL/resolve/main/$f"; done
  HUB="hub/"
fi

python3 -I - "$ROOT" "$OUT" "$MODEL" "$BASE" "$ASSETS" "$HUB" <<'PY'
import json, pathlib, shutil, sys
root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
model, base, assets, hub = sys.argv[3], sys.argv[4], pathlib.Path(sys.argv[5]), sys.argv[6]

page = (root / "web/index.html").read_text()
head = (f'<base href="{base}">\n' if base else "") + \
    f'<script src="wasm/transport.js" data-model="{model}" data-assets="assets/"' + (f' data-hub="{hub}"' if hub else '') + '></script>\n'
assert page.count("</title>") == 1
page = page.replace("</title>", "</title>\n" + head, 1)
(out / "index.html").write_text(page)

# Directions: every saved one, named as :dirs save names them (d.NAME.safetensors).
names = []
for sub in ("big5", "emotions", "dirs"):
    for f in sorted((assets / sub).glob("*.safetensors")):
        name = f.stem.rsplit(".", 1)[-1]
        shutil.copy(f, out / "assets/dirs" / f"d.{name}.safetensors")
        if name not in names:
            names.append(name)
persona = (assets / "persona/persona.json").exists()
if persona:
    (out / "assets/persona").mkdir()
    for f in ("persona.json", "persona.safetensors"):
        shutil.copy(assets / "persona" / f, out / "assets/persona" / f)
# The canonical key space and its map, if this model is one of its views.
canon_dir = root / "out/platos/canonical/256"
canonical = False
if (canon_dir / "atlas.json").exists():
    meta = json.loads((canon_dir / "canonical.json").read_text())
    if any(v.get("repo") == model for v in meta["views"]):
        (out / "assets/canonical").mkdir()
        for f in ("canonical.json", "canonical.safetensors", "atlas.json", "atlas.safetensors"):
            shutil.copy(canon_dir / f, out / "assets/canonical" / f)
        canonical = True
(out / "assets/manifest.json").write_text(json.dumps({"model": model, "directions": names, "persona": persona, "canonical": canonical}, indent=1))

# Demos that need nothing but the model: no files, no model switching.
demos = []
for p in ["data/demos/surgery.repl", "data/demos/live_rules.repl", "data/demos/browser_feelings.repl"] + (["data/demos/browser_canonical.repl"] if canonical else []):
    f = root / p
    if f.exists():
        name = f.stem.replace("browser_", "").replace("_", " ")
        demos.append({"name": name, "path": p, "lines": f.read_text().splitlines()})
(out / "assets/demos.json").write_text(json.dumps(demos, indent=1))
print(f"{out}: {len(names)} directions, persona {'yes' if persona else 'no'}, canonical space {'yes' if canonical else 'no'}, {len(demos)} demos")
PY
du -sh "$OUT"
