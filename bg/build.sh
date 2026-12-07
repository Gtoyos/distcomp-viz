#!/usr/bin/env bash
# Build the WASM module and embed it as base64 so the page also works from file://.
set -euo pipefail
cd "$(dirname "$0")"
out=../web/bg-simulation
cargo build --release --target wasm32-unknown-unknown
cp ../target/wasm32-unknown-unknown/release/bg_sim.wasm "$out/bg_sim.wasm"
printf 'window.BG_WASM_B64="%s";\n' "$(base64 -i "$out/bg_sim.wasm" | tr -d '\n')" > "$out/bg_sim.wasm.js"
echo "built $out/bg_sim.wasm ($(wc -c < "$out/bg_sim.wasm") bytes)"
