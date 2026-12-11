<p align="center">
  <img src="assets/icon.png" width="128" alt="jtanukison" />
</p>

<h1 align="center"><a href="https://youtu.be/2DVE9H8IwR4">jtanukison</a></h1>

<p align="center">
  <code>#![no_std]</code> + <code>alloc</code> · zero dependencies · runtime-dispatched SIMD JSON engine
</p>

<p align="center">
  <a href="https://github.com/danalec/jtanukison/actions/workflows/ci.yml"><img src="https://github.com/danalec/jtanukison/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://crates.io/crates/jtanukison"><img src="https://img.shields.io/crates/v/jtanukison.svg" alt="crates.io" /></a>
  <a href="https://docs.rs/jtanukison"><img src="https://docs.rs/jtanukison/badge.svg" alt="docs.rs" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache-2.0" /></a>
</p>

Fast, self-contained JSON engine written cleanly in `#![no_std]` + `alloc` Rust with zero runtime dependencies. At runtime it automatically dispatches the fastest SIMD kernels available on your hardware (AVX-512, AVX2, SSE4.2, NEON, WASM `simd128`, or portable SWAR).

## Highlights

- **Tape & DOM Parsing:** Pick between a zero-copy 8B/word borrowed `Tape`, a reusable SOA `FlatArena`, or a classic interned `Arena`.
- **Lazy On-Demand Navigation:** Skip untouched objects and arrays cleanly at bitmask speed with `LazyOndemand`, `Ondemand`, and `KeyChoker`.
- **Standard Queries:** Navigate any representation with RFC 6901 JSON Pointer and RFC 9535 JSONPath.
- **Fast Output:** Serialize borrowed strings without re-scanning (`to_string`, `TapeValue::to_json_string`) and strip whitespace with `minify`.
- **Tesla Valve NDJSON Prefiltering:** Filter selective NDJSON streams and indexed `.tvj` packs before parsing with zero false negatives (`tesla`).

## Install

```toml
# Default (with std helpers)
jtanukison = "0.2.2"

# Bare-metal / no_std + alloc
jtanukison = { version = "0.2.2", default-features = false }
```

## Quick Start

```rust
use jtanukison::{minify, parse_tape, LazyOndemand};

// 1. Parse into a zero-copy tape, query via JSON Pointer, and round-trip
let input = r#"{"users":[{"id":42,"name":"ada"}]}"#;
let tape = parse_tape(input).unwrap();
assert_eq!(tape.at_pointer("/users/0/name").unwrap().as_str(), Some("ada"));
assert_eq!(tape.root().to_json_string(), input);

// 2. Pull only the fields you care about on demand
let mut od = LazyOndemand::new(input).unwrap();
let id = od.root().unwrap().at_pointer("/users/0/id").unwrap().as_u64().unwrap();
assert_eq!(id, Some(42));

// 3. Strip whitespace cleanly with SIMD minification
assert_eq!(minify(" { \"ok\" : true } ").unwrap(), r#"{"ok":true}"#);
```

## Documentation

- [Architecture & Modules](docs/architecture.md) — Stage 1/Stage 2 layout, `#![no_std]` targets, and local check commands
- [Tesla Valve Guide](docs/tesla-valve.md) — Diodic NDJSON masks, `.tvj` pack indexing, and when to use each layer
- [Benchmarks & Comparisons](docs/benchmarks.md) — `json_bench`, `tesla_bench`, and the companion [VLDB 2019 `simdjson` experiments](https://github.com/danalec/jtanukison_vs_simdjson_experiments_vldb2019)
- [API Reference](https://docs.rs/jtanukison) — Complete crate docs on `docs.rs`

## License

Copyright 2026 Dan Alec. Licensed under `Apache-2.0`; see [LICENSE](LICENSE), [LICENSE-APACHE](LICENSE-APACHE), [COPYING](COPYING), and [NOTICE](NOTICE).

## Star history

<a href="https://star-history.com/#danalec/jtanukison&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/jtanukison&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/jtanukison&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/jtanukison&type=Date&theme=dark">
</picture>
</a>
