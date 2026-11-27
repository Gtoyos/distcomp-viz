#!/usr/bin/env bash
# Build the WASM module and embed it as base64 so the page also works from file://.
set -euo pipefail
cd "$(dirname "$0")"
out=../web/immediate-snapshot
cargo build --release --target wasm32-unknown-unknown
cp ../target/wasm32-unknown-unknown/release/iis_sim.wasm "$out/iis_sim.wasm"
printf 'window.IIS_WASM_B64="%s";\n' "$(base64 -i "$out/iis_sim.wasm" | tr -d '\n')" > "$out/iis_sim.wasm.js"
echo "built $out/iis_sim.wasm ($(wc -c < "$out/iis_sim.wasm") bytes)"
