#!/usr/bin/env bash
# Build the in-browser playground's WebAssembly: web/wasm/pkg/ (the .wasm and its
# JavaScript glue), next to web/wasm/worker.js and transport.js.
#
#   wasm/build.sh
#
# Needs: rustup target add wasm32-unknown-unknown, and the wasm-bindgen CLI at the
# version wasm/Cargo.toml pins (cargo install wasm-bindgen-cli --version 0.2.127).
# wasm-opt (binaryen), if installed, shrinks the result further.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../web/wasm/pkg"

(cd "$HERE" && cargo build --release)
rm -rf "$OUT"
wasm-bindgen --target web --no-typescript --out-dir "$OUT" \
  "$HERE/target/wasm32-unknown-unknown/release/model_exper_wasm.wasm"
if command -v wasm-opt >/dev/null; then
  wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    "$OUT/model_exper_wasm_bg.wasm" -o "$OUT/model_exper_wasm_bg.wasm"
fi
ls -lh "$OUT"
