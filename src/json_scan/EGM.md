# json_scan

## Overview
Stage 1 of the JSON parser. It computes per-byte structural/quote masks and dense structural token offsets in one vectorized pass over the document so Stage 2 never scans source bytes character by character for boundaries or string escapes.

The predicate is defined for byte `b` at offset `i`, with `in_string` the state *before* `b`:

```text
escaped(i)    = (the run of backslashes ending at i-1 has odd length)
boundary(i)   = b is '"' and not escaped(i)
structural(i) = boundary(i) or (b is ws or punctuation and not in_string)
quote(i)      = boundary(i)
```

Escape parity uses the `simdjson` `ODD_BITS` parity trick (`followed_by_potential_escape`) with a `backslash == 0` fast-path short-circuit when a 64-byte block has no backslashes.

SIMD byte classification uses a fused 2-`pshufb` `curlify` lookup (`v | 0x20`) combined with an `lteq_1f` (`<= 0x1F`) control mask to strip the two control-byte collisions (`0x0C` `\f` -> `,`, `0x1A` -> `:`). Runtime dispatch selects AVX-512 (F/BW/VL/VBMI2 + PCLMULQDQ, compressing structural `u32` offsets directly with `_mm512_maskz_compress_epi8` + `_mm512_cvtepu8_epi32`), AVX2 + PCLMULQDQ (`pext` / nibble LUT or scalar compress), SSE4.2 (`ssse3` + `sse4.1` + optional `pclmulqdq`), ARM64 NEON (`vld4q_u8` + `vqtbl1q_u8`), WebAssembly `simd128`, SWAR, or scalar `scan_scalar` / `scan_compact_scalar_into`.

## Interface
- `pub struct StructuralIndex` — `pub structural: BitSet`, `pub quote: BitSet`, `pub len: usize`, `pub end_in_string: bool`, `structural_positions()`, `quote_positions()`.
- `pub struct CompactIndex` — Stage-1 output tailored for reusable Stage-2 parsing (`tokens: Vec<u32>`, `bs_positions: Vec<u32>` with `u32::MAX` sentinel, `quote_words: Vec<u64>`, `string_backslashes: Vec<u64>`, `ctrl_words: Vec<u64>`, `open_braces: Vec<u64>`, `close_braces: Vec<u64>`, `has_ctrl_error`, `has_backslash`, `has_non_ascii`, `end_in_string`, `len`), with `next_quote_after`, `span_has_backslash`, `span_first_ctrl`, `skip_container_span`.
- `pub struct CompactBitmasks` — zero-`u32`-extraction bitmask output (`tokens_words`, `quote_words`, `string_backslashes`, `ctrl_words`, `open_braces`, `close_braces`, `first_token`, `next_token_after`, `matching_close_byte`).
- `pub struct SlimBitmasks` and `pub struct BitBlock` — 24B/64B interleaved bitmask stream (`tokens`, `open_braces`, `close_braces`) for `LazyOndemand`.
- `pub struct BitSet` and `pub struct BitSetIter<'a>` — dense 64-bit word bitsets and zero-alloc TZCNT iterator.
- `pub struct Classified16` — `classify16(bytes: &[u8; 16])` and `classify16_avx2(bytes: &[u8; 16])`.
- `pub fn scan(bytes: &[u8]) -> StructuralIndex` — dispatched Stage-1 bitset scanner.
- `pub fn scan_compact_into`, `scan_compact_light_into`, `scan_tokens_only_into` — dispatched fused scanners (full, light omitting braces, and token + backslash-position cursor for `Tape`).
- `pub fn scan_bitmasks_into` and `scan_slim_bitmasks_into` — bitmask-only and interleaved slim bitmask scanners for `LazyOndemand`.
- `pub fn scan_compact_scalar_into`, `pub fn scan_compact_light_scalar_into`, `pub fn scan_tokens_only_scalar_into`, `pub fn scan_bitmasks_scalar_into`, `pub fn scan_slim_bitmasks_scalar_into` — portable scalar references.
- `pub fn scan_scalar(bytes: &[u8]) -> StructuralIndex`, `pub fn scan_swar(bytes: &[u8]) -> StructuralIndex` — scalar and SWAR implementations.
- `pub const CLASS_OTHER: u8 = 0`, `CLASS_STRUCTURAL: u8 = 1`, `CLASS_QUOTE: u8 = 2`, `CLASS_BACKSLASH: u8 = 3`, `CLASS_TABLE: [u8; 256]`, `class_of`, `is_whitespace`, `rect_bytes`, `prefix_xor`, `Carry`.
- `pub fn has_sse42() -> bool`, `pub fn has_avx2() -> bool`, `pub fn has_avx2_pclmulqdq() -> bool`, `pub fn has_avx512_json() -> bool` — CPU capability probes backed by `crate::detect`.

## Invariants
- Bytes >= 0x80 are OTHER by construction (`pshufb` / `vpshufb` zero lanes with bit 7 set), while `ctrl_or_nonascii` records whether any byte in a block is `< 0x20` or `>= 0x80` so Stage 2 can skip UTF-8/control validation when clear.
- `scan_avx512`, `scan_avx2`, `scan_swar`, and `scan_scalar` compute the exact same `StructuralIndex` predicate; AVX-512, AVX2, SSE4.2, NEON, WASM `simd128`, and scalar kernels produce bit-for-bit identical `CompactIndex`, `CompactBitmasks`, and `SlimBitmasks` outputs.
- CPU probes come solely from `crate::detect` (CPUID + XGETBV, `no_std` compatible), so `std` and `no_std` builds select identical kernels on the same hardware.
- Private `avx2` and `avx512` modules confine all `unsafe` intrinsics behind documented target-feature guards.

## Side Effects
- None beyond allocation / reuse of `StructuralIndex` bitsets or caller-owned `CompactIndex` buffers.
- No file I/O, no locks, no panics; CPU probes cache results once process-wide.

## Verification
- Run: `cargo test --release`
- Run: `cargo test --release --no-default-features --lib`
