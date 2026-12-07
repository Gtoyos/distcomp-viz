# distcomp-viz

Interactive visualizations of distributed algorithms.

| Simulator | Crate | Page |
|---|---|---|
| Obstruction-free consensus from commit-adopt | [`of/`](of) | [`web/obstruction-free-consensus/`](web/obstruction-free-consensus) |
| Immediate snapshot, atomic snapshot and collect over Ch(Δ) | [`iis/`](iis) | [`web/immediate-snapshot/`](web/immediate-snapshot) |
| BG simulation through safe agreement | [`bg/`](bg) | [`web/bg-simulation/`](web/bg-simulation) |

## Layout

```
of/, iis/, bg/  Rust crates: sim.rs (algorithm), scheduler.rs, wasm.rs (C ABI), tests/model_check.rs
web/<name>/     index.html + the built .wasm and its base64 copy (.wasm.js)
web/fonts/      STIX Two Text (SIL OFL 1.1), shared by all pages
```

`web/` is static and self-contained: serve it as-is, or open a page from `file://`.

## Build and test

Requires Rust with the `wasm32-unknown-unknown` target.

```bash
./of/build.sh && ./iis/build.sh && ./bg/build.sh   # rebuild web/*/*.wasm(.js)
cargo test --release              # exhaustive model checks
python3 -m http.server -d web     # then open http://localhost:8000/obstruction-free-consensus/
```

## License

GPL-3.0. Fonts: SIL Open Font License 1.1 (`web/fonts/OFL.txt`).
