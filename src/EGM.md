# jtanukison

## Overview
Standalone `#![no_std]` + `alloc`, zero-dependency JSON engine extracted from `rgx-core` and accelerated across two parsing stages plus a Tesla Valve NDJSON/pack pruning layer.

Stage 1 (`json_scan`) classifies every 64-byte block into structural/whitespace/quote/backslash/control/container bitmasks and emits a `StructuralIndex` (two `BitSet`s), a fused `CompactIndex` (`scan_compact_into`, light `scan_compact_light_into`, or token-only `scan_tokens_only_into`), a bitmask-only `CompactBitmasks`, or an interleaved `SlimBitmasks` (`BitBlock`, 24B/64B via `scan_slim_bitmasks_into`) using AVX-512 (F/BW/VL/VBMI2 + PCLMULQDQ), AVX2 + PCLMULQDQ, SSE4.2, NEON, WASM `simd128`, or portable SWAR/scalar kernels selected at runtime via `detect`.

Stage 2 feeds `CompactIndex` / `SlimBitmasks` into three complementary consumption models (plus unified `query` RFC 6901 JSON Pointer & RFC 9535 JSONPath navigation):
1. **Indexed DOM (`index_parser`, `value`)**: populates an `Arena` with `Value` handles, deduplicated string interning (`Arena::intern_str`, process-seeded open-addressed table, `KnownKey`), last-object schema `ShapeCache`, single-pass SWAR + Clinger + Eisel-Lemire `no_std` number parsing (`numparse::parse_number_fast` / `parse_number_ptr`), and reusable buffers via `ParserScratch` / `parse_with_scratch`.
2. **Flat / Borrowed Tape (`tape`)**: `Tape` (`TapeNode`, `TapeValue`, `Tape::raw_words`, `parse_tape`, `parse_tape_into`) builds an 8-byte-per-word borrowed representation directly over the input slice with inline AVX-512/SWAR escape scanning and direct-to-buffer unescaping; `FlatArena` (`FlatValue`, `parse_flat`, `parse_flat_into`) builds a flat SOA owned DOM with `ShapeCache` key acceleration.
3. **On-Demand (`ondemand`)**: `Ondemand` over `CompactIndex` (`from_scratch`/`into_scratch`, `root_lazy()`, bitmask container skipping, `KeyChoker`) plus `LazyOndemand` / `LazyValue` over `SlimBitmasks` (`find_field_with`, `for_each_at_path`, instant early-exit container skipping).

Above single-document parsing sits `tesla` (`no_std` + `alloc` cores `mask`, `ngram`, `prefilter`, `pack`; `std` `parallel`), providing nibble-cover `JsonMask` (`ByteClass`, `compile_nibble_cover`, `decides`, post-mask `line_cut`), 512-bit 4-gram signatures (`JsonSig512`), rare-pair SIMD prefiltering (`NibblePrefilter`), SIMD `memchr_newline` / `is_pure_ascii_simd`, `.tvj` 16 MiB pack building (per-doc, 64 KiB page blocks, and clustered blocks with `FLAG_PURE_ASCII` ASCII-window bypass) and `ParallelBuffered` NDJSON/pack querying.

The crate is `no_std` + `alloc` with zero external dependencies and no `serde` feature. Only `stream::from_reader`, `tesla::parallel`, and `NoStdFloat` (`f64::from_str` fast path under `std`) use `std`.

## Interface
- `pub use parser::{parse, to_string, to_string_into, to_string_pretty, to_string_pretty_into}` — `parse(input: &str) -> Result<Arena, JsonParseError>`, fast `Vec<u8>`/string serializers, and `serialize_tape_*` for [`TapeValue::to_json_string`] / [`TapeValue::to_json_into`].
- `pub use minify::{minify, minify_into, minify_bytes_into}` — raw-to-raw SIMD JSON whitespace minifier (AVX-512VBMI2 `VPCOMPRESSB`, AVX2, SSE4.2, NEON, WASM `simd128`, scalar).
- `pub use index_parser::{parse_with_scratch, ParserScratch}` — reusable Stage-1/Stage-2 scratch parser returning `Arena`.
- `pub use intern::KnownKey` — pre-hashed key descriptor for `Arena::object_get_known`.
- `pub use tape::{Tape, TapeNode, TapeValue, TapeArrayIter, TapeObjectIter, parse_tape, parse_tape_into, FlatArena, FlatValue, parse_flat, parse_flat_into}` — 8-byte/word borrowed tape (with `to_json_string`/`to_json_into`) and flat SOA owned DOM parsers.
- `pub use query::{QueryError, CompiledJsonPath, PathSegment, PathSelector, json_path_to_pointer}` — RFC 6901 JSON Pointer & RFC 9535 JSONPath across all models.
- `pub use value::{escape_json_string, write_escaped, Arena, Number, Value}` — handles (`Value`, `Number`), `Arena` (`with_capacity`, `intern`, `intern_str`, `object_get`, `object_get_known`, `object_iter`, etc.).
- `pub use ondemand::{Ondemand, Value, LazyOndemand, LazyValue, KeyChoker}` — cursor parsers (`root_lazy`, `object_entries_choked`, `LazyOndemand`) plus [ondemand](./ondemand/EGM.md) differential suite.
- `pub use tesla::{ByteClass, JsonMask, MaskBranch, JsonSig512, NibblePrefilter, ...}` — `mask::{ByteClass, MaskBranch, JsonMask, compile_nibble_cover, extract_u64_after_key}`, `ngram::{build_sig512, build_query512, JsonSig512}`, `prefilter::{NibblePrefilter, memchr_newline, is_pure_ascii_simd}`, `pack::{PackHeader, Manifest, DocLoc, PackRecord, Unit, PackPlan, DEFAULT_BLOCK_BYTES, cut_units, merge_buckets, prune_by_ngram}`, and (`std`) `parallel::{PackBuilder, PackQueryStats, NdjsonUnit, cut_ndjson_units, parallel_ndjson_slice, parallel_ndjson_mask_slice, parallel_ndjson_mask_count, parallel_ndjson_file, parallel_pack_query, parallel_pack_query_manifest, parallel_pack_block_query}`.
- `pub use error::{ErrorCategory, JsonError, JsonResult}` — structured diagnostics and byte offsets.
- `pub use raw_value::RawValue` — unvalidated raw JSON fragment wrapper.
- `pub use stream::{ndjson, NdJsonIter, StreamParser}` and (`std`) `from_reader`.
- `json_scan` & `detect`: [json_scan](./json_scan/EGM.md) — Stage 1 (`StructuralIndex`, `CompactIndex`, `CompactBitmasks`, `SlimBitmasks`, `BitBlock`, `scan`, `scan_compact_into`, `scan_compact_light_into`, `scan_tokens_only_into`, `scan_bitmasks_into`, `scan_slim_bitmasks_into`, `has_sse42`, `has_avx2`, `has_avx512_json`, and `detect::bmi2_popcnt` probes).

## Invariants
- A parsed `Value` (arena), `TapeValue` (borrowed tape), or `FlatValue` (flat arena) never owns allocations directly; its parent `Arena`, `Tape`, or `FlatArena` owns the storage.
- `Arena::intern` and `Arena::intern_str` deduplicate distinct strings in a process-seeded open-addressed hash table; `Arena` object key iteration follows interned-index order, while `Tape` preserves source object order and `FlatArena` preserves first-appearance order (with last-wins values on duplicate keys).
- Stage 2 parsers (`index_parser`, `tape`, `ondemand`) navigate using `CompactIndex` token positions and bitmasks without re-scanning source bytes for structural boundaries.
- Lazy skipping in `ondemand` must preserve document validation parity with `Arena` on visited containers; `ondemand/tests.rs` verifies full differential agreement across strict and lazy paths.
- `tesla::ngram` and `tesla::prefilter` guarantee zero false negatives against UTF-8 literal substrings.
- Every `no_std` path (`--no-default-features`) must pass all unit tests and build cleanly for bare-metal `x86_64-unknown-none`.

## Side Effects
- Allocation only in container constructors (`Arena`, `Tape`, `FlatArena`, `ParserScratch`, `CompactIndex`, `StreamParser`, `tesla::pack`/`parallel`).
- CPU feature detection in `detect` caches XCR0/CPUID probes once in atomic/OnceLock globals; `intern` initializes process-wide hash seeds once under `std` (`OnceLock`) or uses compile-time constants under `no_std`.
- `stream::from_reader` and `tesla::parallel::{parallel_ndjson_file, PackBuilder, parallel_pack_query}` perform caller-requested file/reader I/O (`std` only).

## Verification
- Run: `cargo test --release`
- Run: `cargo test --release --no-default-features --lib`
- Run: `cargo build --release --no-default-features --target x86_64-unknown-none`
- Run: `cargo clippy --all-targets -- -D warnings`
- Run: `cargo clippy --no-default-features --lib -- -D warnings`
- Run: `cargo clippy --no-default-features --lib --target aarch64-unknown-none -- -D warnings`
- Run: `cargo clippy --no-default-features --lib --target wasm32-unknown-unknown -- -D warnings`
- Run: `cargo clippy --no-default-features --lib --target i686-unknown-linux-gnu -- -D warnings`
