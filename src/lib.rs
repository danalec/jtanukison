// SPDX-License-Identifier: Apache-2.0

//! Standalone `#![no_std]` + `alloc`, zero-dependency SIMD JSON engine.
//!
//! Dispatches AVX-512 (F/BW/VL/VBMI2 + PCLMULQDQ), AVX2 + PCLMULQDQ, SSE4.2/SSSE3, ARM64 NEON,
//! WebAssembly `simd128`, or 64-bit SWAR/scalar at runtime across Stage 1 ([`json_scan`], [`detect`]),
//! Stage 2 ([`tape`], [`index_parser`]/[`value`], [`ondemand`], [`query`] RFC 6901/9535),
//! serialization/minification/streaming ([`to_string`], [`minify()`](fn@minify), [`RawValue`],
//! [`stream`]), and Tesla Valve diodic prefiltering ([`tesla`]).
//!
//! ```rust
//! use jtanukison::{parse_tape, QueryError};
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
//! ```rust
//! use jtanukison::{LazyOndemand, QueryError};
//! let mut doc = LazyOndemand::new(r#"{"skip":[1,2,3],"hits":99}"#)?;
//! assert_eq!(doc.root()?.at_pointer("/hits")?.as_i64()?, Some(99));
//! # Ok::<(), QueryError>(())
//! ```
//!
//! ```rust
//! use jtanukison::{minify, JsonMask, JsonParseError};
//! assert_eq!(minify("{\n  \"a\": 1,\n  \"b\": true\n}")?, r#"{"a":1,"b":true}"#);
//! let mask = JsonMask::literal(br#""status":"error""#).unwrap();
//! assert_eq!(mask.count_decided_lines(b"{\"status\":\"ok\"}\n{\"status\":\"error\"}\n"), 1);
//! # Ok::<(), JsonParseError>(())
//! ```
//!
//! Disable default `std` feature (`default-features = false`) for `core` + `alloc` (`x86_64-unknown-none`,
//! `aarch64-unknown-none`, `wasm32-unknown-unknown`), omitting `from_reader` and `tesla::parallel`.
#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#[allow(unused_imports)]
#[macro_use]
extern crate alloc;
#[cfg(any(feature = "std", test))]
extern crate std;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub(crate) mod x86_arch {
    #[cfg(target_arch = "x86")]
    pub(crate) use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    pub(crate) use core::arch::x86_64::*;
}
macro_rules! x86_sse2 {
    ($($it:item)*) => { $(#[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"))] $it)* };
}
pub(crate) use x86_sse2;
macro_rules! impl_methods {
    ($($(#[$m:meta])* $vis:vis fn $name:ident $(<$($lt:lifetime),+>)? ($($arg:tt)*) $(-> $ret:ty)? => $body:expr;)*) => {
        $($(#[$m])* $vis fn $name $(<$($lt),+>)? ($($arg)*) $(-> $ret)? { $body })*
    };
}
pub(crate) use impl_methods;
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
/// Float parsing trait supporting both `std` and `alloc`-only (`#![no_std]`) builds.
pub trait NoStdFloat: Sized {
    /// Parse a JSON float string.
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
/// Parse a JSON number using the bundled `alloc`-only RFC 8259 decimal parser.
#[allow(clippy::result_unit_err)]
pub fn parse_decimal(s: &str) -> Result<f64, ()> {
    numparse::parse_decimal(s)
}
#[cfg(not(feature = "std"))]
impl NoStdFloat for f64 {
    fn parse(s: &str) -> Result<Self, ()> {
        parse_decimal(s)
    }
}
