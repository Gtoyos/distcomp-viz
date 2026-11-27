#!/usr/bin/env bash
# Build the WASM module and embed it as base64 so the page also works from file://.
set -euo pipefail
cd "$(dirname "$0")"
out=../web/obstruction-free-consensus
cargo build --release --target wasm32-unknown-unknown
cp ../target/wasm32-unknown-unknown/release/of_sim.wasm "$out/of_sim.wasm"
printf 'window.OF_WASM_B64="%s";\n' "$(base64 -i "$out/of_sim.wasm" | tr -d '\n')" > "$out/of_sim.wasm.js"
echo "built $out/of_sim.wasm ($(wc -c < "$out/of_sim.wasm") bytes)"
