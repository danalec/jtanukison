# Modules & Architecture

`jtanukison` splits JSON processing into Stage 1 structural indexing, three Stage 2 consumption models, unified RFC 6901/9535 querying, fast serialization/minification, and the Tesla Valve NDJSON prefiltering layer.

## Module Map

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

## Feature Flags & `#![no_std]`

- `default = ["std"]`: enables `stream::from_reader`, the `tesla::parallel` thread pool and `.tvj` pack queries, `OnceLock` hashing seed in `intern`, and `f64::from_str` fast paths.
- `--no-default-features`: builds cleanly with `core` + `alloc` only (`parse_decimal` float fallback, bare-metal `x86_64-unknown-none`, `aarch64-unknown-none`, and `wasm32-unknown-unknown` including `+simd128`).

## Local Verification

```bash
cargo test --release
cargo test --release --no-default-features --lib
cargo test --release --no-default-features --doc
cargo clippy --all-targets -- -D warnings
cargo clippy --no-default-features --lib --target x86_64-unknown-none -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```
