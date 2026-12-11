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

## Install

```toml
# default (std)
jtanukison = "0.2"

# bare-metal / no_std + alloc
jtanukison = { version = "0.2", default-features = false }
```

## Modules & Architecture

| Module | Core APIs | Implementation |
| :--- | :--- | :--- |
| `json_scan`, `detect` | `scan_compact_into`, `scan_compact_light_into`, `scan_tokens_only_into`, `scan_slim_bitmasks_into` | Single-pass Stage 1 (`StructuralIndex`, `CompactIndex` + `u32::MAX` backslash sentinel, `CompactBitmasks`, `SlimBitmasks`); CPUID/XGETBV dispatch over AVX-512VBMI2+PCLMULQDQ, AVX2+PCLMULQDQ, SSE4.2, NEON, WASM `simd128`, SWAR |
| `tape` | `parse_tape`, `parse_tape_into`, `Tape`, `TapeValue`, `parse_flat`, `FlatArena` | Borrowed zero-copy 8B/word tape (`TapeNode`) with AVX-512/SWAR escape scan & direct unescaping; owned SOA `FlatArena` with `ShapeCache` |
| `index_parser`, `value` | `parse`, `parse_with_scratch`, `ParserScratch`, `Arena`, `Value`, `KnownKey` | Open-addressed process-seeded string interning + SWAR/Clinger/Eisel-Lemire `no_std` number parser (`parse_number_ptr_bounded`) |
| `ondemand` | `LazyOndemand`, `LazyValue`, `Ondemand`, `KeyChoker` | Interleaved 24B/64B `SlimBitmasks` and `CompactIndex` cursors; length-monotonic key matching, brace-bitmask skip, `find_field_with`, `object_entries_choked` |
| `query` | `at_pointer`, `at_pointer_root`, `CompiledJsonPath`, `at_path`, `query_path`, `for_each_at_path` | RFC 6901 JSON Pointer & RFC 9535 JSONPath across `Tape`, `FlatArena`, `Arena`, `LazyOndemand`, `Ondemand` |
| `serialize`, `dtoa`, `minify` | `to_string`, `to_string_into`, `TapeValue::to_json_string`, `TapeValue::to_json_into`, `minify`, `minify_into` | Zero-scan borrowed string copies on `Tape`, hoisted AVX-512BW escaping, `to_bcd8` ints, `no_std` `dtoa`, AVX-512VBMI2 `VPCOMPRESSB` minifier |
| `raw_value`, `stream` | `RawValue`, `StreamParser`, `ndjson`, `from_reader` (`std`) | Unvalidated `Rc<str>` slices; streaming parser & SIMD `memchr_newline` NDJSON iterator |
| `tesla` | `JsonMask`, `JsonSig512`, `NibblePrefilter`, `PackBuilder`, `parallel_ndjson_mask_*` (`std`) | OR-of-ANDs nibble-cover masks (`decides`, post-mask `line_cut`), 512-bit 4-grams, `.tvj` 64 KiB/clustered blocks, `ParallelBuffered` engine |

## Tesla Valve Architecture

Borrowing the physical intuition of Nikola Tesla's 1920 valvular conduit as formalized in [`rgx-paper`](https://github.com/danalec/rgx-paper), `tesla` implements an asymmetric **diodic** query path with zero moving parts: fixed bit/SIMD geometry (`JsonSig512` 4-gram signatures, `NibblePrefilter`, and OR-of-ANDs `JsonMask` nibble-cover bitmasks) settles and discards non-matching NDJSON records or `.tvj` blocks at memory bandwidth with **zero false negatives** and **zero Stage-1/Stage-2 parsing**. Surviving candidates pay for RFC 8259 parsing only after pruning, while one-time `.tvj` pack indexing (`cut_units`, `MAX_EXTENT_GAP` hole-skipping) amortizes across repeated queries.

**When to use which layer:**
- **Stateless `JsonMask` / `NibblePrefilter` (`parallel_ndjson_mask_*`)**: zero build cost and zero manifest; ideal for selective 1-shot or streaming NDJSON (`< 10%` hits).
- **Clustered 64 KiB `.tvj` (`PackBuilder::add_ndjson_clustered` + `parallel_pack_block_query_any`)**: best for cold-disk NDJSON with repeated queries on low-cardinality fields (`~73 KB` manifest, `> 98%` block pruning).
- **Per-doc `.tvj` (`PackBuilder::add_document` / `add_ndjson`)**: reserve for larger documents (`>= 16 KiB` each), as each `DocLoc` adds `93` bytes to `manifest.tvm`.
- **Direct parsing (`LazyOndemand`, `parse_tape_into`, `parse`)**: use for single JSON documents, dense scans (`> 15–25%` hits), or pretty-printed / escape-heavy payloads (`tesla` filters operate on raw UTF-8 bytes without whitespace normalization).

## Throughput Snapshot

Measured on x86_64 AVX-512BW/VBMI2 (runtime-dispatched):

| Operation | Measured Throughput | Scope |
| :--- | :--- | :--- |
| `parse_tape_into` (DOM) | `6.34 GB/s` (`twitter`), `8.28 GB/s` (`gsoc-2018`), `1.99 GB/s` (`marine_ik`) | 1T Stage 1 + 8B/word tape build |
| `TapeValue::to_json_string` | `7.51 GB/s` (`twitter`), `8.94 GB/s` (`citm_catalog`), `12.59 GB/s` (`gsoc-2018`) | Zero-scan borrowed strings + `dtoa` + `to_bcd8` |
| `minify_into` | `33.0–47.3 GB/s` across standard corpora | Raw-to-raw `VPCOMPRESSB` whitespace removal |
| `LazyOndemand::at_pointer` | `17.8–19.8 GB/s` (`twitter` / `citm_catalog`) | Slim bitmask seek + JSON Pointer |
| `tesla` (`16T`, `400k` docs / `51.2 MB`) | `53.65 GB/s` (`JsonMask::count_decided_lines`), `218.52 GB/s` (clustered `.tvj`) | Mask-first settlement / 64 KiB pruned blocks |

## Quick Start

```rust
use jtanukison::tesla::JsonMask;
use jtanukison::{minify, parse, parse_tape, to_string, LazyOndemand};

// 1. Borrowed 8B/word Tape + JSON Pointer + zero-scan serialization
let input = r#"{"users":[{"id":42,"name":"ada"}]}"#;
let tape = parse_tape(input).unwrap();
assert_eq!(tape.at_pointer("/users/0/name").unwrap().as_str(), Some("ada"));
assert_eq!(tape.root().to_json_string(), input);

// 2. Lazy On-Demand lookup via SlimBitmasks
let mut od = LazyOndemand::new(input).unwrap();
let id = od.root().unwrap().find_field_with("users", |arr| {
    let mut hit = None;
    arr.array_items(|i, v| if i == 0 { hit = v.find_field_with("id", |x| x.as_u64())?.flatten(); Ok(false) } else { Ok(true) })?;
    Ok(hit)
}).unwrap().flatten();
assert_eq!(id, Some(42));

// 3. Interned Arena DOM + compact serialization + SIMD minification
let arena = parse(" { \"ok\" : true } ").unwrap();
assert_eq!(to_string(arena.root(), &arena), r#"{"ok":true}"#);
assert_eq!(minify(" { \"ok\" : true } ").unwrap(), r#"{"ok":true}"#);

// 4. Tesla Valve mask-first NDJSON settlement (zero Stage-1/Stage-2 parse)
let logs = "{\"id\":1,\"status\":\"ok\"}\n{\"id\":2,\"status\":\"error\"}\n";
let mask = JsonMask::literal(br#""status":"error""#).unwrap();
assert_eq!(mask.count_decided_lines(logs.as_bytes()), 1);
```

## Features

- `default = ["std"]`: `stream::from_reader`, `tesla::parallel` thread pool & `.tvj` queries, `OnceLock` seed in `intern`, `f64::from_str` fast path.
- `--no-default-features`: `#![no_std]` + `alloc` (`parse_decimal` float fallback, bare-metal `x86_64`/`aarch64`/`wasm32` compatible).

## Verification & Benchmarks

```bash
cargo test --release
cargo test --release --no-default-features --lib
cargo build --release --no-default-features --target x86_64-unknown-none
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo run --release --example json_bench
cargo run --release --example tesla_bench   # JTANUKISON_ABLATE_{NGRAM,MASK,CLUSTER}=1
```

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
