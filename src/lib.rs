// SPDX-License-Identifier: Apache-2.0

//! Standalone `#![no_std]` + `alloc`, zero-dependency SIMD JSON engine.
//!
//! Designed for bare-metal, embedded, WebAssembly, and high-throughput server
//! workloads alike: `jtanukison` compiles without `std`, has zero runtime
//! crate dependencies, and dispatches SIMD kernels at runtime across modern
//! CPUs with a portable 64-bit SWAR/scalar fallback.
//!
//! ## Architecture
//!
//! * **Stage 1** ([`json_scan`] + [`detect`]) classifies 64-byte blocks with
//!   runtime-dispatched AVX-512 (F/BW/VL/VBMI2 + PCLMULQDQ), AVX2 + PCLMULQDQ,
//!   SSE4.2/SSSE3, ARM64 `NEON`, WebAssembly `simd128`, or 64-bit SWAR/scalar
//!   kernels, producing [`StructuralIndex`](json_scan::StructuralIndex), fused
//!   [`CompactIndex`](json_scan::CompactIndex), bitmask-only
//!   [`CompactBitmasks`](json_scan::CompactBitmasks), or interleaved
//!   [`SlimBitmasks`].
//! * **Stage 2** consumes Stage-1 output through three data models plus [`query`]
//!   (RFC 6901 JSON Pointer & RFC 9535 JSONPath):
//!   - [`tape`]: borrowed 8-byte/word compact [`Tape`] and owned SOA [`FlatArena`].
//!   - [`index_parser`] / [`value`]: interned [`Arena`] DOM with [`KnownKey`] lookups.
//!   - [`ondemand`]: lazy [`LazyOndemand`] / [`LazyValue`] and [`Ondemand`]
//!     views with [`KeyChoker`] key quenching and brace-bitmask subtree skipping.
//! * **Serialization, Minification & Streaming**: fast `Vec<u8>` compact/pretty
//!   formatting ([`to_string`], [`to_string_into`], [`TapeValue::to_json_string`],
//!   [`TapeValue::to_json_into`]), raw-to-raw SIMD [`minify()`](fn@minify), unvalidated
//!   [`RawValue`] slices, and [`stream`] ([`StreamParser`], [`ndjson`], plus
//!   `std`-gated `from_reader`).
//! * **Tesla Valve ([`tesla`])**: [`JsonMask`] nibble-cover prefiltering,
//!   [`JsonSig512`] 4-gram signatures, [`NibblePrefilter`], `.tvj` packs, and
//!   (`std`) parallel NDJSON/pack queries (`tesla::parallel`).
//!
//! ## Choosing a Model
//!
//! | Model | Entry Points | Lifetime | Best For |
//! |---|---|---|---|
//! | [`Tape`] / [`TapeValue`] | [`parse_tape`], [`parse_tape_into`] | Borrows `&str` | Fastest full parse, linear scans, direct zero-scan JSON serialization |
//! | [`FlatArena`] / [`FlatValue`] | [`parse_flat`], [`parse_flat_into`] | `'static` (owned) | Lifetime-free owned DOM with contiguous SOA buffers and zero per-container heap allocs |
//! | [`Arena`] / [`Value`] | [`parse`], [`parse_with_scratch`] | `'static` (owned) | Classic DOM with interned strings and pre-hashed [`KnownKey`] lookups |
//! | [`LazyOndemand`] / [`LazyValue`] | [`LazyOndemand::new`], [`LazyOndemand::from_scratch`] | Borrows `&str` | Selective field/pointer extraction; untouched subtrees skipped in `O(words)` |
//! | [`Ondemand`] | [`Ondemand::new`], [`Ondemand::root`], [`Ondemand::root_lazy`] | Borrows `&str` | Index-backed On-Demand iteration with optional upfront validation and [`KeyChoker`] |
//! | [`RawValue`] | [`RawValue::from_str`], [`RawValue::new`] | `'static` (`Rc<str>`) | Preserving raw JSON slices verbatim without decoding |
//!
//! ## Tesla Valve (Diodic) Acceleration
//!
//! Following the valvular-conduit design detailed in
//! [`rgx-paper`](https://github.com/danalec/rgx-paper), the [`tesla`] layer
//! acts as a fixed-geometry, zero-moving-parts filter ahead of parsing:
//! [`JsonMask`] nibble covers, [`JsonSig512`] 4-gram signatures, and
//! [`NibblePrefilter`] settle or discard non-matching NDJSON lines and `.tvj`
//! pack blocks at memory bandwidth with **zero false negatives**, leaving full
//! Stage-1/Stage-2 parsing exclusively for matching candidates.
//!
//! ## Quick Start (`#![no_std]` + `alloc`)
//!
//! All core APIs work identically with `default-features = false`:
//!
//! Borrowed [`Tape`] + RFC 6901 JSON Pointer + direct zero-scan serialization:
//!
//! ```rust
//! use jtanukison::{parse_tape, QueryError};
//!
//! let tape = parse_tape(r#"{"user":{"id":42,"tags":["fast","simd"]}}"#)?;
//! assert_eq!(tape.at_pointer("/user/id")?.as_i64(), Some(42));
//! assert_eq!(tape.at_pointer("/user/tags/1")?.as_str(), Some("simd"));
//! assert_eq!(
//!     tape.root().to_json_string(),
//!     r#"{"user":{"id":42,"tags":["fast","simd"]}}"#
//! );
//! # Ok::<(), QueryError>(())
//! ```
//!
//! Zero-upfront-validation [`LazyOndemand`] selective extraction:
//!
//! ```rust
//! use jtanukison::{LazyOndemand, QueryError};
//!
//! let mut doc = LazyOndemand::new(r#"{"skip":[1,2,3],"hits":99}"#)?;
//! assert_eq!(doc.root()?.at_pointer("/hits")?.as_i64()?, Some(99));
//! # Ok::<(), QueryError>(())
//! ```
//!
//! Raw-to-raw SIMD minification and Tesla Valve [`JsonMask`] line filtering:
//!
//! ```rust
//! use jtanukison::{minify, JsonMask, JsonParseError};
//!
//! assert_eq!(minify("{\n  \"a\": 1,\n  \"b\": true\n}")?, r#"{"a":1,"b":true}"#);
//!
//! let ndjson = "{\"status\":\"ok\"}\n{\"status\":\"error\"}\n";
//! let mask = JsonMask::literal(br#""status":"error""#).unwrap();
//! assert_eq!(mask.count_decided_lines(ndjson.as_bytes()), 1);
//! # Ok::<(), JsonParseError>(())
//! ```
//!
//! ## Feature Flags & `#![no_std]`
//!
//! Disable default features to build purely on `core` + `alloc` (tested on
//! `x86_64-unknown-none`, `aarch64-unknown-none`, and `wasm32-unknown-unknown`):
//!
//! ```toml
//! [dependencies]
//! jtanukison = { version = "0.2", default-features = false }
//! ```
//!
//! The default `std` feature adds:
//! - `from_reader`: buffered `std::io::Read` adapter over [`StreamParser`].
//! - `tesla::parallel`: multi-threaded NDJSON and `.tvj` pack query engine.
//! - Standard library `f64::from_str` fast path and `OnceLock`-seeded key hashing in `intern`.
//!
//! Under `default-features = false`, floating-point parsing uses the bundled
//! Eisel–Lemire + fallback [`parse_decimal`] implementation matching RFC 8259.
//!
//! ## Runtime SIMD Dispatch
//!
//! Every hot kernel selects the widest ISA supported by both the CPU and OS
//! without requiring compile-time `-C target-cpu` flags (while still honoring
//! them when enabled): AVX-512 (`F/BW/VL/VBMI2 + PCLMULQDQ`), AVX2 + `PCLMULQDQ`,
//! SSE4.2/SSSE3, ARM64 `NEON`, WebAssembly `simd128`, or 64-bit SWAR/scalar.

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[macro_use]
extern crate alloc;

#[cfg(any(feature = "std", test))]
extern crate std;

pub(crate) mod byte_scan;
#[allow(dead_code)]
pub mod detect;
mod dtoa;
pub mod error;
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod fuzzkit;
pub mod index_parser;
mod intern;
pub mod json_scan;
pub mod minify;
mod numparse;
pub mod ondemand;
pub mod parser;
mod pow5_table;
pub mod query;
pub mod raw_value;
mod serialize;
pub mod stream;
pub mod tape;
pub mod tesla;
pub mod value;

pub use error::{ErrorCategory, JsonError, JsonResult};
pub use index_parser::{ParserScratch, parse_with_scratch};
pub use intern::KnownKey;
pub use json_scan::{
    BitBlock, SlimBitmasks, has_avx2, has_avx2_pclmulqdq, has_avx512_json, has_sse42,
    scan_bitmasks_into, scan_compact_into, scan_compact_light_into, scan_slim_bitmasks_into,
    scan_tokens_only_into,
};
pub use minify::{minify, minify_bytes_into, minify_into};
pub use ondemand::{KeyChoker, LazyOndemand, LazyValue, Ondemand};
pub use parser::{
    JsonParseError, parse, to_string, to_string_into, to_string_pretty, to_string_pretty_into,
};
pub use query::{CompiledJsonPath, QueryError, json_path_to_pointer};
pub use raw_value::RawValue;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use stream::from_reader;
pub use stream::{NdJsonIter, StreamParser, ndjson};
pub use tape::{
    FlatArena, FlatValue, Tape, TapeNode, TapeValue, parse_flat, parse_flat_into, parse_tape,
    parse_tape_into,
};
pub use tesla::{ByteClass, JsonMask, JsonSig512, MaskBranch, NibblePrefilter};
pub use value::{Arena, Number, Value, escape_json_string, write_escaped};

/// `f64::from_str` is in `std`, not `core`, so a `no_std` build cannot parse
/// a JSON float cleanly without a dedicated decimal parser.
///
/// Under `std` the impl is the standard parser. Under `alloc` alone it is a
/// decimal parser over what RFC 8259 allows: an optional sign, an integer part
/// with no redundant leading zero, an optional fraction, an optional exponent.
/// Anything else is `Err`, which the caller turns into its own message.
pub trait NoStdFloat: Sized {
    /// Parse a float. The error carries no detail: the standard library's
    /// error type does not exist here, and the caller supplies the message.
    #[allow(clippy::result_unit_err)]
    fn parse(s: &str) -> Result<Self, ()>;
}

#[cfg(feature = "std")]
impl NoStdFloat for f64 {
    fn parse(s: &str) -> Result<Self, ()> {
        use core::str::FromStr;
        f64::from_str(s).map_err(|_| ())
    }
}

/// The `alloc`-only decimal parser behind the `no_std` impl.
///
/// Compiled under every feature, not just `no_std`, so that the tests can
/// hold it against the standard library's parser on a build that has one.
///
/// Parse a JSON number without `std`.
#[allow(clippy::result_unit_err)]
pub fn parse_decimal(s: &str) -> Result<f64, ()> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let mut neg = false;
    if i < b.len() && b[i] == b'-' {
        neg = true;
        i += 1;
    }

    let mut mant = numparse::Mantissa::new();
    let mut scale: i32 = 0;

    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        if !mant.push(b[i] - b'0') {
            scale += 1;
        }
        i += 1;
    }
    if i == int_start {
        return Err(());
    }
    if b[int_start] == b'0' && i - int_start > 1 {
        return Err(());
    }

    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            if mant.push(b[i] - b'0') {
                scale -= 1;
            }
            i += 1;
        }
        if i == frac_start {
            return Err(());
        }
    }

    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        let mut eneg = false;
        if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
            eneg = b[i] == b'-';
            i += 1;
        }
        let exp_start = i;
        let mut exp: i32 = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            exp = exp
                .saturating_mul(10)
                .saturating_add(i32::from(b[i] - b'0'));
            i += 1;
        }
        if i == exp_start {
            return Err(());
        }
        scale = scale.saturating_add(if eneg { -exp } else { exp });
    }
    if i != b.len() {
        return Err(());
    }

    if !mant.dropped_nonzero()
        && mant.value() <= u64::MAX as u128
        && let Some(v) = numparse::try_eisel_lemire(mant.value() as u64, scale, neg)
    {
        return Ok(v);
    }

    let value = numparse::scale_decimal(mant.value(), scale, mant.dropped_nonzero());
    Ok(if neg { -value } else { value })
}

#[cfg(not(feature = "std"))]
impl NoStdFloat for f64 {
    fn parse(s: &str) -> Result<Self, ()> {
        parse_decimal(s)
    }
}
