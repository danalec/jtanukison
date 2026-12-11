// SPDX-License-Identifier: Apache-2.0

//! Flat [`Tape`] (borrowed zero-copy, 8-byte words) and [`FlatArena`] (owned SOA DOM) parsers (`#![no_std]` + `alloc`).
//!
//! Both use an iterative state machine (`MAX_DEPTH = 128`) over
//! [`CompactIndex`] (via token-only Stage 1 [`json_scan::scan_tokens_only_into`])
//! so there is zero recursion and zero per-container heap allocation.
//!
//! ```rust
//! use jtanukison::{parse_tape, parse_tape_into, JsonParseError, ParserScratch, Tape};
//!
//! let tape = parse_tape(r#"{"a":1,"b":"ok"}"#)?;
//! assert_eq!(tape.root().get("a").and_then(|v| v.as_i64()), Some(1));
//! assert_eq!(tape.root().to_json_string(), r#"{"a":1,"b":"ok"}"#);
//!
//! // Reuse scratch and tape allocations across documents:
//! let mut scratch = ParserScratch::with_capacity(64);
//! let mut tape = Tape::new();
//! parse_tape_into(r#"[10,20]"#, &mut scratch, &mut tape)?;
//! assert_eq!(tape.root().get_index(1).and_then(|v| v.as_i64()), Some(20));
//! # Ok::<(), JsonParseError>(())
//! ```

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::str;

use crate::index_parser::{
    ParserScratch, ShapeCache, error_at, error_at_static, find_backslash_swar, find_ctrl_in_slice,
    unescape_into_bytes,
};
use crate::intern::{KnownKey, hash_bytes};
use crate::json_scan::{self, CompactIndex};
use crate::numparse::{parse_number_into_tape_bounded, parse_number_ptr};
use crate::parser::JsonParseError;
use crate::value::{Number, write_escaped};

const MAX_DEPTH: usize = 128;

// ============================================================================
// 1. Borrowed Compact 8-Byte/Word Tape
// ============================================================================

pub(crate) const TAG_NULL: u64 = 0;
pub(crate) const TAG_FALSE: u64 = 1;
pub(crate) const TAG_TRUE: u64 = 2;
pub(crate) const TAG_I64_INLINE: u64 = 3;
pub(crate) const TAG_STR_BORROWED: u64 = 4;
pub(crate) const TAG_STR_OWNED: u64 = 5;
pub(crate) const TAG_OBJECT: u64 = 6;
pub(crate) const TAG_ARRAY: u64 = 7;
pub(crate) const TAG_I64_EXT: u64 = 8;
pub(crate) const TAG_U64_EXT: u64 = 9;
pub(crate) const TAG_F64: u64 = 10;
pub(crate) const TAG_STR_BORROWED_LONG: u64 = 11;
pub(crate) const TAG_STR_OWNED_LONG: u64 = 12;

pub(crate) const LEN28_MASK: u64 = (1u64 << 28) - 1;

#[inline(always)]
const fn encode_container_word(tag: u64, end_idx: u32, count: u32) -> u64 {
    (tag << 60) | (((count as u64) & LEN28_MASK) << 32) | (end_idx as u64)
}

#[inline(always)]
unsafe fn write_str_words<const SHORT_DOC: bool>(
    wp: *mut u64,
    tag_short: u64,
    tag_long: u64,
    start: u32,
    len: u32,
) -> *mut u64 {
    // SAFETY: caller ensures `wp` has at least 2 writable `u64` slots.
    unsafe {
        if SHORT_DOC || (len as u64) <= LEN28_MASK {
            wp.write((tag_short << 60) | ((len as u64) << 32) | (start as u64));
            wp.add(1)
        } else {
            wp.write(tag_long << 60);
            wp.add(1).write(((len as u64) << 32) | (start as u64));
            wp.add(2)
        }
    }
}

#[cold]
#[inline(never)]
fn unexpected_char_error(bytes: &[u8], pos: usize, b: u8) -> JsonParseError {
    error_at(bytes, pos, format!("Unexpected character '{}'", b as char))
}

/// A decoded view of a single node in a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TapeNode {
    /// JSON `null` literal.
    Null,
    /// JSON boolean (`true` / `false`).
    Bool(bool),
    /// Signed 64-bit integer.
    I64(i64),
    /// Unsigned 64-bit integer (`> i64::MAX`).
    U64(u64),
    /// IEEE-754 double-precision floating-point number.
    F64(f64),
    /// Slice into the original `input` (`start..start + len`).
    StrBorrowed { start: u32, len: u32 },
    /// Slice into `Tape::string_buf` (`start..start + len`) for strings that had escapes.
    StrOwned { start: u32, len: u32 },
    /// Object header; `end` is the word index of the first node after this object.
    Object { end: u32, count: u32 },
    /// Array header; `end` is the word index of the first node after this array.
    Array { end: u32, count: u32 },
}

/// Linearized, zero-per-node-allocation 8-byte-word JSON tape borrowing unescaped strings from `input`.
#[derive(Clone, Debug)]
pub struct Tape<'a> {
    pub(crate) input: &'a str,
    pub(crate) words: Vec<u64>,
    pub(crate) string_buf: Vec<u8>,
}

impl Default for Tape<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Tape<'a> {
    /// Create an empty tape.
    #[must_use]
    pub fn new() -> Self {
        Self {
            input: "",
            words: Vec::new(),
            string_buf: Vec::new(),
        }
    }

    /// Create an empty tape with pre-allocated word and unescape buffer capacities.
    #[must_use]
    pub fn with_capacity(words: usize, string_bytes: usize) -> Self {
        Self {
            input: "",
            words: Vec::with_capacity(words),
            string_buf: Vec::with_capacity(string_bytes),
        }
    }

    /// Clear all parsed words while preserving buffer capacities.
    pub fn clear(&mut self) {
        self.input = "";
        self.words.clear();
        self.string_buf.clear();
    }

    /// Clear the tape and reset its lifetime so allocations can be reused across inputs.
    #[must_use]
    pub fn reset<'b>(mut self) -> Tape<'b> {
        self.clear();
        // SAFETY: `self.input` is `""` (`'static`) and `words`/`string_buf` hold
        // no borrowed references, so rebinding `'a` to `'b` is sound.
        unsafe { core::mem::transmute::<Tape<'a>, Tape<'b>>(self) }
    }

    /// Number of 64-bit words in the tape.
    #[must_use]
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Whether the tape is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// Raw packed 64-bit tape words.
    #[must_use]
    pub fn raw_words(&self) -> &[u64] {
        &self.words
    }

    /// Root value view (panics if tape is empty).
    #[must_use]
    pub fn root(&self) -> TapeValue<'_, 'a> {
        debug_assert!(!self.words.is_empty(), "Tape::root called on empty Tape");
        TapeValue { tape: self, idx: 0 }
    }

    /// Try to get the root value, returning `None` if the tape is empty.
    #[must_use]
    pub fn try_root(&self) -> Option<TapeValue<'_, 'a>> {
        if self.words.is_empty() {
            None
        } else {
            Some(TapeValue { tape: self, idx: 0 })
        }
    }

    #[inline(always)]
    fn decode_node(&self, idx: usize) -> TapeNode {
        let w = self.words[idx];
        match w >> 60 {
            TAG_NULL => TapeNode::Null,
            TAG_FALSE => TapeNode::Bool(false),
            TAG_TRUE => TapeNode::Bool(true),
            TAG_I64_INLINE => TapeNode::I64(((w as i64) << 4) >> 4),
            TAG_STR_BORROWED => TapeNode::StrBorrowed {
                start: w as u32,
                len: ((w >> 32) & LEN28_MASK) as u32,
            },
            TAG_STR_OWNED => TapeNode::StrOwned {
                start: w as u32,
                len: ((w >> 32) & LEN28_MASK) as u32,
            },
            TAG_OBJECT => TapeNode::Object {
                end: w as u32,
                count: ((w >> 32) & LEN28_MASK) as u32,
            },
            TAG_ARRAY => TapeNode::Array {
                end: w as u32,
                count: ((w >> 32) & LEN28_MASK) as u32,
            },
            TAG_I64_EXT => TapeNode::I64(self.words[idx + 1] as i64),
            TAG_U64_EXT => TapeNode::U64(self.words[idx + 1]),
            TAG_F64 => TapeNode::F64(f64::from_bits(self.words[idx + 1])),
            TAG_STR_BORROWED_LONG => {
                let w2 = self.words[idx + 1];
                TapeNode::StrBorrowed {
                    start: w2 as u32,
                    len: (w2 >> 32) as u32,
                }
            }
            TAG_STR_OWNED_LONG => {
                let w2 = self.words[idx + 1];
                TapeNode::StrOwned {
                    start: w2 as u32,
                    len: (w2 >> 32) as u32,
                }
            }
            _ => TapeNode::Null,
        }
    }

    #[inline(always)]
    fn next_idx_at(&self, idx: usize) -> usize {
        let w = self.words[idx];
        if (w >> 61) == 3 {
            (w as u32) as usize
        } else {
            idx + 1 + ((w >> 63) as usize)
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn next_idx_at_unchecked(&self, idx: usize) -> usize {
        // SAFETY: caller ensures `idx < self.words.len()`.
        let w = unsafe { *self.words.get_unchecked(idx) };
        if (w >> 61) == 3 {
            (w as u32) as usize
        } else {
            idx + 1 + ((w >> 63) as usize)
        }
    }

    #[inline(always)]
    fn resolve_str_at(&self, idx: usize) -> Option<(&str, usize)> {
        let w = self.words[idx];
        match w >> 60 {
            TAG_STR_BORROWED => {
                let s = (w as u32) as usize;
                let e = s + (((w >> 32) & LEN28_MASK) as usize);
                // SAFETY: `StrBorrowed` spans come from valid UTF-8 sub-slices of `input`.
                Some((
                    unsafe { str::from_utf8_unchecked(&self.input.as_bytes()[s..e]) },
                    idx + 1,
                ))
            }
            TAG_STR_OWNED => {
                let s = (w as u32) as usize;
                let e = s + (((w >> 32) & LEN28_MASK) as usize);
                // SAFETY: `StrOwned` spans come from valid UTF-8 unescape outputs.
                Some((
                    unsafe { str::from_utf8_unchecked(&self.string_buf[s..e]) },
                    idx + 1,
                ))
            }
            TAG_STR_BORROWED_LONG => {
                let w2 = self.words[idx + 1];
                let s = (w2 as u32) as usize;
                let e = s + ((w2 >> 32) as usize);
                // SAFETY: `StrBorrowed` spans come from valid UTF-8 sub-slices of `input`.
                Some((
                    unsafe { str::from_utf8_unchecked(&self.input.as_bytes()[s..e]) },
                    idx + 2,
                ))
            }
            TAG_STR_OWNED_LONG => {
                let w2 = self.words[idx + 1];
                let s = (w2 as u32) as usize;
                let e = s + ((w2 >> 32) as usize);
                // SAFETY: `StrOwned` spans come from valid UTF-8 unescape outputs.
                Some((
                    unsafe { str::from_utf8_unchecked(&self.string_buf[s..e]) },
                    idx + 2,
                ))
            }
            _ => None,
        }
    }
}

/// Borrowed cursor into a [`Tape`].
#[derive(Clone, Copy)]
pub struct TapeValue<'t, 'a> {
    pub(crate) tape: &'t Tape<'a>,
    pub(crate) idx: usize,
}

impl<'t, 'a> TapeValue<'t, 'a> {
    #[inline(always)]
    #[must_use]
    pub fn node(&self) -> TapeNode {
        self.tape.decode_node(self.idx)
    }

    /// Word index immediately following this value (O(1) subtree skip).
    #[inline(always)]
    #[must_use]
    pub fn next_idx(&self) -> usize {
        self.tape.next_idx_at(self.idx)
    }

    #[inline(always)]
    #[must_use]
    pub fn is_null(&self) -> bool {
        (self.tape.words[self.idx] >> 60) == TAG_NULL
    }

    #[inline(always)]
    #[must_use]
    pub fn is_bool(&self) -> bool {
        let tag = self.tape.words[self.idx] >> 60;
        tag == TAG_FALSE || tag == TAG_TRUE
    }

    #[inline(always)]
    #[must_use]
    pub fn is_number(&self) -> bool {
        let tag = self.tape.words[self.idx] >> 60;
        matches!(tag, TAG_I64_INLINE | TAG_I64_EXT | TAG_U64_EXT | TAG_F64)
    }

    #[inline(always)]
    #[must_use]
    pub fn is_string(&self) -> bool {
        let tag = self.tape.words[self.idx] >> 60;
        matches!(
            tag,
            TAG_STR_BORROWED | TAG_STR_OWNED | TAG_STR_BORROWED_LONG | TAG_STR_OWNED_LONG
        )
    }

    #[inline(always)]
    #[must_use]
    pub fn is_array(&self) -> bool {
        (self.tape.words[self.idx] >> 60) == TAG_ARRAY
    }

    #[inline(always)]
    #[must_use]
    pub fn is_object(&self) -> bool {
        (self.tape.words[self.idx] >> 60) == TAG_OBJECT
    }

    #[inline(always)]
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self.tape.words[self.idx] >> 60 {
            TAG_FALSE => Some(false),
            TAG_TRUE => Some(true),
            _ => None,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn as_number(&self) -> Option<Number> {
        let w = self.tape.words[self.idx];
        match w >> 60 {
            TAG_I64_INLINE => Some(Number::I64(((w as i64) << 4) >> 4)),
            TAG_I64_EXT => Some(Number::I64(self.tape.words[self.idx + 1] as i64)),
            TAG_U64_EXT => Some(Number::U64(self.tape.words[self.idx + 1])),
            TAG_F64 => Some(Number::F64(f64::from_bits(self.tape.words[self.idx + 1]))),
            _ => None,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_number().and_then(|n| n.as_i64())
    }

    #[inline(always)]
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        self.as_number().and_then(|n| n.as_u64())
    }

    #[inline(always)]
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        self.as_number().map(|n| n.as_f64())
    }

    #[inline(always)]
    #[must_use]
    pub fn as_str(&self) -> Option<&'t str> {
        self.tape.resolve_str_at(self.idx).map(|(s, _)| s)
    }

    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        let w = self.tape.words[self.idx];
        let tag = w >> 60;
        if tag == TAG_OBJECT || tag == TAG_ARRAY {
            ((w >> 32) & LEN28_MASK) as usize
        } else {
            0
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Look up an object key (last-wins semantics on duplicate keys, matching `Arena`).
    #[inline]
    #[must_use]
    pub fn get(&self, key: &str) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_OBJECT {
            return None;
        }
        let end = (w & 0xFFFF_FFFF) as usize;
        let mut cur = self.idx + 1;
        let mut found: Option<usize> = None;
        while cur < end {
            let (k, val_idx) = self.tape.resolve_str_at(cur)?;
            let next = self.tape.next_idx_at(val_idx);
            if k == key {
                found = Some(val_idx);
            }
            cur = next;
        }
        found.map(|idx| TapeValue {
            tape: self.tape,
            idx,
        })
    }

    /// Look up the first occurrence of an object key (short-circuits on hit).
    #[inline]
    #[must_use]
    pub fn get_first(&self, key: &str) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_OBJECT {
            return None;
        }
        let end = (w & 0xFFFF_FFFF) as usize;
        let words = self.tape.words.as_slice();
        let input_bytes = self.tape.input.as_bytes();
        let target = key.as_bytes();
        let target_len = target.len();
        let expected_hi = if target_len <= LEN28_MASK as usize {
            (TAG_STR_BORROWED << 28) | (target_len as u64)
        } else {
            // Impossible tag+len so keys >= 2^28 bytes cannot alias `TAG_STR_OWNED` etc.
            u64::MAX
        };
        let mut cur = self.idx + 1;
        while cur < end {
            // SAFETY: `cur < end <= words.len()`.
            let kw = unsafe { *words.get_unchecked(cur) };
            let hi = kw >> 32;
            if hi == expected_hi {
                let val_idx = cur + 1;
                let s = (kw as u32) as usize;
                // SAFETY: `s + target_len <= input_bytes.len()`.
                if unsafe { input_bytes.get_unchecked(s..s + target_len) } == target {
                    return Some(TapeValue {
                        tape: self.tape,
                        idx: val_idx,
                    });
                }
                // SAFETY: `val_idx < end <= words.len()`.
                cur = unsafe { self.tape.next_idx_at_unchecked(val_idx) };
            } else if (hi >> 28) == TAG_STR_BORROWED {
                // SAFETY: `cur + 1 < end <= words.len()`.
                cur = unsafe { self.tape.next_idx_at_unchecked(cur + 1) };
            } else {
                let (k, val_idx) = self.tape.resolve_str_at(cur)?;
                if k == key {
                    return Some(TapeValue {
                        tape: self.tape,
                        idx: val_idx,
                    });
                }
                // SAFETY: `val_idx < end <= words.len()`.
                cur = unsafe { self.tape.next_idx_at_unchecked(val_idx) };
            }
        }
        None
    }

    /// Look up the `index`-th element of an array.
    #[inline]
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_ARRAY {
            return None;
        }
        let count = ((w >> 32) & LEN28_MASK) as usize;
        if index >= count {
            return None;
        }
        let mut cur = self.idx + 1;
        if index == 0 {
            return Some(TapeValue {
                tape: self.tape,
                idx: cur,
            });
        }
        let words = &self.tape.words;
        let mut rem = index;
        loop {
            // SAFETY: `index < count`, so all `0..index` elements lie within `[self.idx + 1 .. end)`.
            let mut ew = unsafe { *words.get_unchecked(cur) };
            while (ew >> 61) == 3 {
                cur = (ew as u32) as usize;
                rem -= 1;
                if rem == 0 {
                    return Some(TapeValue {
                        tape: self.tape,
                        idx: cur,
                    });
                }
                ew = unsafe { *words.get_unchecked(cur) };
            }
            cur += 1 + ((ew >> 63) as usize);
            rem -= 1;
            if rem == 0 {
                return Some(TapeValue {
                    tape: self.tape,
                    idx: cur,
                });
            }
        }
    }

    /// Iterate array elements in source order (O(1) step per element).
    pub fn array_iter(&self) -> TapeArrayIter<'t, 'a> {
        let w = self.tape.words[self.idx];
        if (w >> 60) == TAG_ARRAY {
            TapeArrayIter {
                tape: self.tape,
                cur: self.idx + 1,
                end: (w & 0xFFFF_FFFF) as usize,
            }
        } else {
            TapeArrayIter {
                tape: self.tape,
                cur: 0,
                end: 0,
            }
        }
    }

    /// Iterate object `(key, value)` pairs in source order (O(1) step per entry).
    pub fn object_iter(&self) -> TapeObjectIter<'t, 'a> {
        let w = self.tape.words[self.idx];
        if (w >> 60) == TAG_OBJECT {
            TapeObjectIter {
                tape: self.tape,
                cur: self.idx + 1,
                end: (w & 0xFFFF_FFFF) as usize,
            }
        } else {
            TapeObjectIter {
                tape: self.tape,
                cur: 0,
                end: 0,
            }
        }
    }

    /// Serialize this value to compact JSON.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        crate::serialize::serialize_tape_string(self.tape, self.idx)
    }

    /// Serialize this value as compact JSON, appending directly into `out`.
    pub fn to_json_into(&self, out: &mut Vec<u8>) {
        crate::serialize::serialize_tape_into(self.tape, self.idx, out);
    }
}

/// Iterator over a [`TapeValue`] array's elements.
pub struct TapeArrayIter<'t, 'a> {
    tape: &'t Tape<'a>,
    cur: usize,
    end: usize,
}

impl<'t, 'a> Iterator for TapeArrayIter<'t, 'a> {
    type Item = TapeValue<'t, 'a>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur >= self.end {
            return None;
        }
        let v = TapeValue {
            tape: self.tape,
            idx: self.cur,
        };
        self.cur = self.tape.next_idx_at(self.cur);
        Some(v)
    }
}

/// Iterator over a [`TapeValue`] object's `(key, value)` entries.
pub struct TapeObjectIter<'t, 'a> {
    tape: &'t Tape<'a>,
    cur: usize,
    end: usize,
}

impl<'t, 'a> Iterator for TapeObjectIter<'t, 'a> {
    type Item = (&'t str, TapeValue<'t, 'a>);

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur >= self.end {
            return None;
        }
        let (key, val_idx) = self.tape.resolve_str_at(self.cur)?;
        let val = TapeValue {
            tape: self.tape,
            idx: val_idx,
        };
        self.cur = self.tape.next_idx_at(val_idx);
        Some((key, val))
    }
}

/// Parse `input` into a fresh [`Tape`].
pub fn parse_tape<'a>(input: &'a str) -> Result<Tape<'a>, JsonParseError> {
    let mut scratch = ParserScratch::with_capacity(input.len());
    let mut tape = Tape::with_capacity(input.len() / 6, 64);
    parse_tape_into(input, &mut scratch, &mut tape)?;
    Ok(tape)
}

#[inline(always)]
pub(crate) fn closing_quote_from_next(
    bytes: &[u8],
    open: usize,
    next_pos: usize,
) -> Result<usize, JsonParseError> {
    let min_close = open + 1;
    // SAFETY: if `next_pos > min_close`, `next_pos - 1` lies inside `bytes` because
    // `next_pos <= bytes.len()`.
    if next_pos > min_close && unsafe { *bytes.get_unchecked(next_pos - 1) } == b'"' {
        return Ok(next_pos - 1);
    }
    closing_quote_slow(bytes, open, next_pos)
}

#[inline(never)]
fn closing_quote_slow(bytes: &[u8], open: usize, next_pos: usize) -> Result<usize, JsonParseError> {
    let min_close = open + 1;
    let mut c = next_pos;
    while c > min_close && json_scan::is_whitespace(unsafe { *bytes.get_unchecked(c - 1) }) {
        c -= 1;
    }
    if c <= min_close || unsafe { *bytes.get_unchecked(c - 1) } != b'"' {
        return Err(error_at_static(bytes, open, "Unterminated string"));
    }
    Ok(c - 1)
}

/// Find the first `b'\\'` inside `bytes[start..end]`, using SWAR/scalar.
#[inline(always)]
pub(crate) fn find_backslash_in_span_generic(
    bytes: &[u8],
    start: usize,
    end: usize,
) -> Option<usize> {
    find_backslash_swar(&bytes[start..end])
}

/// Parse `input` into an existing [`Tape`] using a reusable [`ParserScratch`].
pub fn parse_tape_into<'a>(
    input: &'a str,
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
) -> Result<(), JsonParseError> {
    let bytes = input.as_bytes();
    if bytes.len() >= u32::MAX as usize {
        return Err(error_at_static(
            &[],
            0,
            "Input exceeds maximum supported size (4 GiB - 1)",
        ));
    }
    json_scan::scan_tokens_only_into(bytes, &mut scratch.index);
    if scratch.index.end_in_string {
        return Err(error_at_static(bytes, 0, "Unterminated string"));
    }
    let tokens_len = scratch.index.tokens.len();
    if tokens_len == 0 {
        return Err(error_at_static(
            bytes,
            bytes.len(),
            "Unexpected end of input",
        ));
    }

    tape.clear();
    tape.input = input;
    tape.words.reserve(tokens_len.saturating_add(32));

    let short_doc = bytes.len() <= LEN28_MASK as usize;
    #[cfg(target_arch = "x86_64")]
    let res = if crate::detect::bmi2_popcnt() {
        match (
            !scratch.index.has_ctrl_error && !scratch.index.has_backslash,
            scratch.index.has_ctrl_error,
            short_doc,
        ) {
            (true, _, true) => unsafe {
                parse_tape_bmi2::<true, false, true>(bytes, &scratch.index, tape)
            },
            (false, false, true) => unsafe {
                parse_tape_bmi2::<false, false, true>(bytes, &scratch.index, tape)
            },
            (false, true, true) => unsafe {
                parse_tape_bmi2::<false, true, true>(bytes, &scratch.index, tape)
            },
            (true, _, false) => unsafe {
                parse_tape_bmi2::<true, false, false>(bytes, &scratch.index, tape)
            },
            (false, false, false) => unsafe {
                parse_tape_bmi2::<false, false, false>(bytes, &scratch.index, tape)
            },
            (false, true, false) => unsafe {
                parse_tape_bmi2::<false, true, false>(bytes, &scratch.index, tape)
            },
        }
    } else {
        match (
            !scratch.index.has_ctrl_error && !scratch.index.has_backslash,
            scratch.index.has_ctrl_error,
            short_doc,
        ) {
            (true, _, true) => unsafe {
                parse_tape_generic::<true, false, true>(bytes, &scratch.index, tape)
            },
            (false, false, true) => unsafe {
                parse_tape_generic::<false, false, true>(bytes, &scratch.index, tape)
            },
            (false, true, true) => unsafe {
                parse_tape_generic::<false, true, true>(bytes, &scratch.index, tape)
            },
            (true, _, false) => unsafe {
                parse_tape_generic::<true, false, false>(bytes, &scratch.index, tape)
            },
            (false, false, false) => unsafe {
                parse_tape_generic::<false, false, false>(bytes, &scratch.index, tape)
            },
            (false, true, false) => unsafe {
                parse_tape_generic::<false, true, false>(bytes, &scratch.index, tape)
            },
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let res = match (
        !scratch.index.has_ctrl_error && !scratch.index.has_backslash,
        scratch.index.has_ctrl_error,
        short_doc,
    ) {
        (true, _, true) => unsafe {
            parse_tape_generic::<true, false, true>(bytes, &scratch.index, tape)
        },
        (false, false, true) => unsafe {
            parse_tape_generic::<false, false, true>(bytes, &scratch.index, tape)
        },
        (false, true, true) => unsafe {
            parse_tape_generic::<false, true, true>(bytes, &scratch.index, tape)
        },
        (true, _, false) => unsafe {
            parse_tape_generic::<true, false, false>(bytes, &scratch.index, tape)
        },
        (false, false, false) => unsafe {
            parse_tape_generic::<false, false, false>(bytes, &scratch.index, tape)
        },
        (false, true, false) => unsafe {
            parse_tape_generic::<false, true, false>(bytes, &scratch.index, tape)
        },
    };
    if res.is_err() {
        tape.words.clear();
    }
    res
}

#[inline(never)]
unsafe fn parse_tape_generic<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'_>,
) -> Result<(), JsonParseError> {
    unsafe { parse_tape_core::<CLEAN, HAS_CTRL, SHORT_DOC>(bytes, index, tape) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
unsafe fn parse_tape_bmi2<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'_>,
) -> Result<(), JsonParseError> {
    unsafe { parse_tape_core::<CLEAN, HAS_CTRL, SHORT_DOC>(bytes, index, tape) }
}

#[inline(always)]
const fn pack_frame(is_object: bool, node_idx: u32, count: u32) -> u64 {
    ((is_object as u64) << 63) | ((count as u64) << 32) | (node_idx as u64)
}

#[inline(always)]
unsafe fn parse_tape_core<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'_>,
) -> Result<(), JsonParseError> {
    use core::mem::MaybeUninit;

    let tokens = index.tokens.as_slice();
    let tokens_len = tokens.len();
    let bytes_len = bytes.len();
    let mut tok_ptr = tokens.as_ptr();
    // SAFETY: `tokens` has `tokens_len` elements plus two sentinel slots past `tok_end`.
    let tok_end = unsafe { tok_ptr.add(tokens_len) };
    let bytes_ptr = bytes.as_ptr();
    let words_base = tape.words.as_mut_ptr();
    let mut wp = words_base;

    let mut bs_ptr = if !CLEAN {
        index.bs_positions.as_ptr()
    } else {
        core::ptr::null()
    };
    let mut next_bs = if !CLEAN && !index.bs_positions.is_empty() {
        // SAFETY: `bs_positions` non-empty, first entry valid.
        unsafe { *bs_ptr as usize }
    } else {
        usize::MAX
    };

    const UNESCAPE_TABLE: [u8; 256] = {
        let mut t = [0u8; 256];
        t[b'"' as usize] = b'"';
        t[b'\\' as usize] = b'\\';
        t[b'/' as usize] = b'/';
        t[b'b' as usize] = 0x08;
        t[b'f' as usize] = 0x0C;
        t[b'n' as usize] = b'\n';
        t[b'r' as usize] = b'\r';
        t[b't' as usize] = b'\t';
        t
    };

    const HEX_NIBBLE: [u8; 256] = {
        let mut t = [0xFFu8; 256];
        let mut i = b'0';
        while i <= b'9' {
            t[i as usize] = i - b'0';
            i += 1;
        }
        let mut i = b'a';
        while i <= b'f' {
            t[i as usize] = i - b'a' + 10;
            i += 1;
        }
        let mut i = b'A';
        while i <= b'F' {
            t[i as usize] = i - b'A' + 10;
            i += 1;
        }
        t
    };

    #[inline(always)]
    unsafe fn copy_small_or_memcpy(src: *const u8, dst: *mut u8, len: usize) {
        // SAFETY: caller guarantees `src..src+len` and `dst..dst+len` are valid non-overlapping ranges.
        unsafe {
            if len > 64 {
                core::ptr::copy_nonoverlapping(src, dst, len);
            } else if len >= 32 {
                let s = src as *const u128;
                let d = dst as *mut u128;
                d.write_unaligned(s.read_unaligned());
                d.add(1).write_unaligned(s.add(1).read_unaligned());
                let tail_s = src.add(len - 32) as *const u128;
                let tail_d = dst.add(len - 32) as *mut u128;
                tail_d.write_unaligned(tail_s.read_unaligned());
                tail_d
                    .add(1)
                    .write_unaligned(tail_s.add(1).read_unaligned());
            } else if len >= 16 {
                (dst as *mut u128).write_unaligned((src as *const u128).read_unaligned());
                (dst.add(len - 16) as *mut u128)
                    .write_unaligned((src.add(len - 16) as *const u128).read_unaligned());
            } else if len >= 8 {
                (dst as *mut u64).write_unaligned((src as *const u64).read_unaligned());
                (dst.add(len - 8) as *mut u64)
                    .write_unaligned((src.add(len - 8) as *const u64).read_unaligned());
            } else if len >= 4 {
                (dst as *mut u32).write_unaligned((src as *const u32).read_unaligned());
                (dst.add(len - 4) as *mut u32)
                    .write_unaligned((src.add(len - 4) as *const u32).read_unaligned());
            } else if len >= 2 {
                (dst as *mut u16).write_unaligned((src as *const u16).read_unaligned());
                *dst.add(len - 1) = *src.add(len - 1);
            } else if len == 1 {
                *dst = *src;
            }
        }
    }

    #[inline(never)]
    unsafe fn unescape_with_bs_cursor(
        bytes: &[u8],
        content_start: usize,
        close: usize,
        string_buf: &mut Vec<u8>,
        bs_ptr: *const u32,
        next_bs: usize,
    ) -> Result<(*const u32, usize), JsonParseError> {
        let mut bp = bs_ptr;
        let mut nb = next_bs;
        let buf_start = string_buf.len();
        string_buf.reserve(close - content_start);
        let buf_base = string_buf.as_mut_ptr();
        // SAFETY: `string_buf` has reserved at least `close - content_start` additional bytes,
        // and unescaping never increases byte length.
        let mut dst = unsafe { buf_base.add(buf_start) };
        let mut chunk_start = content_start;
        let mut pos = nb;

        loop {
            let clean_len = pos - chunk_start;
            if clean_len > 0 {
                // SAFETY: `content_start <= chunk_start < pos < close <= bytes.len()` and `dst`
                // has `>= close - content_start - (chunk_start - content_start)` bytes free.
                unsafe {
                    copy_small_or_memcpy(bytes.as_ptr().add(chunk_start), dst, clean_len);
                    dst = dst.add(clean_len);
                }
            }
            if pos + 1 >= close {
                return Err(error_at_static(bytes, pos, "Unterminated escape"));
            }
            // SAFETY: `pos + 1 < close <= bytes.len()`.
            let esc = unsafe { *bytes.get_unchecked(pos + 1) };
            let mapped = UNESCAPE_TABLE[esc as usize];
            if mapped != 0 {
                // SAFETY: `dst` stays within `buf_start + (close - content_start)`.
                unsafe {
                    *dst = mapped;
                    dst = dst.add(1);
                }
                pos += 2;
                while pos + 1 < close && unsafe { *bytes.get_unchecked(pos) } == b'\\' {
                    let next_esc = unsafe { *bytes.get_unchecked(pos + 1) };
                    let next_mapped = UNESCAPE_TABLE[next_esc as usize];
                    if next_mapped == 0 {
                        break;
                    }
                    unsafe {
                        *dst = next_mapped;
                        dst = dst.add(1);
                    }
                    pos += 2;
                }
            } else if esc == b'u' {
                let after = pos + 2;
                if after + 4 > close {
                    return Err(error_at_static(bytes, pos, "Incomplete unicode escape"));
                }
                // SAFETY: `after + 4 <= close <= bytes.len()`.
                let (d0, d1, d2, d3) = unsafe {
                    (
                        HEX_NIBBLE[*bytes.get_unchecked(after) as usize],
                        HEX_NIBBLE[*bytes.get_unchecked(after + 1) as usize],
                        HEX_NIBBLE[*bytes.get_unchecked(after + 2) as usize],
                        HEX_NIBBLE[*bytes.get_unchecked(after + 3) as usize],
                    )
                };
                if (d0 | d1 | d2 | d3) >= 16 {
                    return Err(error_at_static(bytes, after, "Invalid hex digit"));
                }
                let cp =
                    ((d0 as u32) << 12) | ((d1 as u32) << 8) | ((d2 as u32) << 4) | (d3 as u32);
                if !(0xD800..=0xDFFF).contains(&cp) {
                    // SAFETY: `dst` stays within reserved capacity; UTF-8 encoding of `cp` is 1..=3 bytes.
                    unsafe {
                        if cp < 0x80 {
                            *dst = cp as u8;
                            dst = dst.add(1);
                        } else if cp < 0x800 {
                            *dst = (0xC0 | (cp >> 6)) as u8;
                            *dst.add(1) = (0x80 | (cp & 0x3F)) as u8;
                            dst = dst.add(2);
                        } else {
                            *dst = (0xE0 | (cp >> 12)) as u8;
                            *dst.add(1) = (0x80 | ((cp >> 6) & 0x3F)) as u8;
                            *dst.add(2) = (0x80 | (cp & 0x3F)) as u8;
                            dst = dst.add(3);
                        }
                    }
                    pos = after + 4;
                } else {
                    if cp > 0xDBFF {
                        return Err(error_at_static(bytes, pos, "Invalid high surrogate"));
                    }
                    if after + 10 > close
                        || unsafe { *bytes.get_unchecked(after + 4) } != b'\\'
                        || unsafe { *bytes.get_unchecked(after + 5) } != b'u'
                    {
                        return Err(error_at_static(bytes, pos, "Expected low surrogate"));
                    }
                    let lo_off = after + 6;
                    // SAFETY: `lo_off + 4 <= close <= bytes.len()`.
                    let (l0, l1, l2, l3) = unsafe {
                        (
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off) as usize],
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off + 1) as usize],
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off + 2) as usize],
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off + 3) as usize],
                        )
                    };
                    if (l0 | l1 | l2 | l3) >= 16 {
                        return Err(error_at_static(bytes, lo_off, "Invalid hex digit"));
                    }
                    let lo =
                        ((l0 as u32) << 12) | ((l1 as u32) << 8) | ((l2 as u32) << 4) | (l3 as u32);
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return Err(error_at_static(bytes, pos, "Invalid low surrogate"));
                    }
                    let full_cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    // SAFETY: `dst` has room for 4 bytes and `full_cp` is a valid Unicode scalar value.
                    unsafe {
                        *dst = (0xF0 | (full_cp >> 18)) as u8;
                        *dst.add(1) = (0x80 | ((full_cp >> 12) & 0x3F)) as u8;
                        *dst.add(2) = (0x80 | ((full_cp >> 6) & 0x3F)) as u8;
                        *dst.add(3) = (0x80 | (full_cp & 0x3F)) as u8;
                        dst = dst.add(4);
                    }
                    pos = after + 10;
                }
            } else {
                return Err(error_at_static(bytes, pos, "Invalid escape sequence"));
            }

            chunk_start = pos;
            // SAFETY: `bs_positions` is terminated by `u32::MAX` (`> bytes.len()`).
            unsafe {
                bp = bp.add(1);
                nb = *bp as usize;
                if nb < pos {
                    while nb < pos {
                        bp = bp.add(1);
                        nb = *bp as usize;
                    }
                }
            }
            if nb >= close {
                break;
            }
            pos = nb;
        }

        let rem = close - chunk_start;
        if rem > 0 {
            // SAFETY: `chunk_start < close <= bytes.len()` and `dst` stays within reserved capacity.
            unsafe {
                copy_small_or_memcpy(bytes.as_ptr().add(chunk_start), dst, rem);
                dst = dst.add(rem);
            }
        }
        // SAFETY: `dst` points within `[buf_base .. buf_base + string_buf.capacity()]`, all written
        // bytes form valid UTF-8.
        unsafe {
            string_buf.set_len(dst.offset_from(buf_base) as usize);
        }
        Ok((bp, nb))
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline(never)]
    unsafe fn unescape_with_bs_cursor_avx512(
        bytes: &[u8],
        content_start: usize,
        close: usize,
        string_buf: &mut Vec<u8>,
        bs_ptr: *const u32,
        next_bs: usize,
    ) -> Result<(*const u32, usize), JsonParseError> {
        use core::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_storeu_si512};

        let mut bp = bs_ptr;
        let mut nb = next_bs;
        let buf_start = string_buf.len();
        string_buf.reserve((close - content_start) + 64);
        let buf_base = string_buf.as_mut_ptr();
        // SAFETY: `string_buf` has reserved at least `(close - content_start) + 64` additional bytes,
        // and unescaping never increases byte length.
        let mut dst = unsafe { buf_base.add(buf_start) };
        let mut chunk_start = content_start;
        let mut pos = nb;

        macro_rules! copy_avx512_chunk {
            ($off:expr, $len:expr) => {{
                let off: usize = $off;
                let clen: usize = $len;
                let src = unsafe { bytes.as_ptr().add(off) };
                if off + 64 <= bytes.len() {
                    unsafe {
                        let v0 = _mm512_loadu_si512(src as *const __m512i);
                        _mm512_storeu_si512(dst as *mut __m512i, v0);
                        if clen > 64 {
                            let mut k = 64usize;
                            while k + 64 <= clen {
                                let vk = _mm512_loadu_si512(src.add(k) as *const __m512i);
                                _mm512_storeu_si512(dst.add(k) as *mut __m512i, vk);
                                k += 64;
                            }
                            if k < clen {
                                let vt = _mm512_loadu_si512(src.add(clen - 64) as *const __m512i);
                                _mm512_storeu_si512(dst.add(clen - 64) as *mut __m512i, vt);
                            }
                        }
                        dst = dst.add(clen);
                    }
                } else {
                    unsafe {
                        copy_small_or_memcpy(src, dst, clen);
                        dst = dst.add(clen);
                    }
                }
            }};
        }

        loop {
            let clean_len = pos - chunk_start;
            if clean_len > 0 {
                copy_avx512_chunk!(chunk_start, clean_len);
            }
            if pos + 1 >= close {
                return Err(error_at_static(bytes, pos, "Unterminated escape"));
            }
            // SAFETY: `pos + 1 < close <= bytes.len()`.
            let esc = unsafe { *bytes.get_unchecked(pos + 1) };
            let mapped = UNESCAPE_TABLE[esc as usize];
            if mapped != 0 {
                // SAFETY: `dst` stays within `buf_start + (close - content_start)`.
                unsafe {
                    *dst = mapped;
                    dst = dst.add(1);
                }
                pos += 2;
                while pos + 1 < close && unsafe { *bytes.get_unchecked(pos) } == b'\\' {
                    let next_esc = unsafe { *bytes.get_unchecked(pos + 1) };
                    let next_mapped = UNESCAPE_TABLE[next_esc as usize];
                    if next_mapped == 0 {
                        break;
                    }
                    unsafe {
                        *dst = next_mapped;
                        dst = dst.add(1);
                    }
                    pos += 2;
                }
            } else if esc == b'u' {
                let after = pos + 2;
                if after + 4 > close {
                    return Err(error_at_static(bytes, pos, "Incomplete unicode escape"));
                }
                // SAFETY: `after + 4 <= close <= bytes.len()`.
                let (d0, d1, d2, d3) = unsafe {
                    (
                        HEX_NIBBLE[*bytes.get_unchecked(after) as usize],
                        HEX_NIBBLE[*bytes.get_unchecked(after + 1) as usize],
                        HEX_NIBBLE[*bytes.get_unchecked(after + 2) as usize],
                        HEX_NIBBLE[*bytes.get_unchecked(after + 3) as usize],
                    )
                };
                if (d0 | d1 | d2 | d3) >= 16 {
                    return Err(error_at_static(bytes, after, "Invalid hex digit"));
                }
                let cp =
                    ((d0 as u32) << 12) | ((d1 as u32) << 8) | ((d2 as u32) << 4) | (d3 as u32);
                if !(0xD800..=0xDFFF).contains(&cp) {
                    // SAFETY: `dst` stays within reserved capacity; UTF-8 encoding of `cp` is 1..=3 bytes.
                    unsafe {
                        if cp < 0x80 {
                            *dst = cp as u8;
                            dst = dst.add(1);
                        } else if cp < 0x800 {
                            *dst = (0xC0 | (cp >> 6)) as u8;
                            *dst.add(1) = (0x80 | (cp & 0x3F)) as u8;
                            dst = dst.add(2);
                        } else {
                            *dst = (0xE0 | (cp >> 12)) as u8;
                            *dst.add(1) = (0x80 | ((cp >> 6) & 0x3F)) as u8;
                            *dst.add(2) = (0x80 | (cp & 0x3F)) as u8;
                            dst = dst.add(3);
                        }
                    }
                    pos = after + 4;
                } else {
                    if cp > 0xDBFF {
                        return Err(error_at_static(bytes, pos, "Invalid high surrogate"));
                    }
                    if after + 10 > close
                        || unsafe { *bytes.get_unchecked(after + 4) } != b'\\'
                        || unsafe { *bytes.get_unchecked(after + 5) } != b'u'
                    {
                        return Err(error_at_static(bytes, pos, "Expected low surrogate"));
                    }
                    let lo_off = after + 6;
                    // SAFETY: `lo_off + 4 <= close <= bytes.len()`.
                    let (l0, l1, l2, l3) = unsafe {
                        (
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off) as usize],
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off + 1) as usize],
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off + 2) as usize],
                            HEX_NIBBLE[*bytes.get_unchecked(lo_off + 3) as usize],
                        )
                    };
                    if (l0 | l1 | l2 | l3) >= 16 {
                        return Err(error_at_static(bytes, lo_off, "Invalid hex digit"));
                    }
                    let lo =
                        ((l0 as u32) << 12) | ((l1 as u32) << 8) | ((l2 as u32) << 4) | (l3 as u32);
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return Err(error_at_static(bytes, pos, "Invalid low surrogate"));
                    }
                    let full_cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    // SAFETY: `dst` has room for 4 bytes and `full_cp` is a valid Unicode scalar value.
                    unsafe {
                        *dst = (0xF0 | (full_cp >> 18)) as u8;
                        *dst.add(1) = (0x80 | ((full_cp >> 12) & 0x3F)) as u8;
                        *dst.add(2) = (0x80 | ((full_cp >> 6) & 0x3F)) as u8;
                        *dst.add(3) = (0x80 | (full_cp & 0x3F)) as u8;
                        dst = dst.add(4);
                    }
                    pos = after + 10;
                }
            } else {
                return Err(error_at_static(bytes, pos, "Invalid escape sequence"));
            }

            chunk_start = pos;
            // SAFETY: `bs_positions` is terminated by `u32::MAX` (`> bytes.len()`).
            unsafe {
                bp = bp.add(1);
                nb = *bp as usize;
                if nb < pos {
                    while nb < pos {
                        bp = bp.add(1);
                        nb = *bp as usize;
                    }
                }
            }
            if nb >= close {
                break;
            }
            pos = nb;
        }

        let rem = close - chunk_start;
        if rem > 0 {
            copy_avx512_chunk!(chunk_start, rem);
        }
        // SAFETY: `dst` points within `[buf_base .. buf_base + string_buf.capacity()]`, all written
        // bytes form valid UTF-8.
        unsafe {
            string_buf.set_len(dst.offset_from(buf_base) as usize);
        }
        Ok((bp, nb))
    }

    #[inline(always)]
    unsafe fn write_str_span<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
        bytes: &[u8],
        open: usize,
        close: usize,
        wp: *mut u64,
        string_buf: &mut Vec<u8>,
        bs_ptr: &mut *const u32,
        next_bs: &mut usize,
    ) -> Result<*mut u64, JsonParseError> {
        let content_start = open + 1;
        let raw_len = close - content_start;

        if CLEAN {
            return Ok(unsafe {
                write_str_words::<SHORT_DOC>(
                    wp,
                    TAG_STR_BORROWED,
                    TAG_STR_BORROWED_LONG,
                    content_start as u32,
                    raw_len as u32,
                )
            });
        }
        if HAS_CTRL && let Some(rel) = find_ctrl_in_slice(&bytes[content_start..close]) {
            return Err(error_at_static(
                bytes,
                content_start + rel,
                "Unescaped control character in string",
            ));
        }
        while *next_bs < content_start {
            // SAFETY: `bs_positions` is terminated by `u32::MAX` (`> bytes.len()`).
            unsafe {
                *bs_ptr = (*bs_ptr).add(1);
                *next_bs = *(*bs_ptr) as usize;
            }
        }
        if *next_bs >= close {
            return Ok(unsafe {
                write_str_words::<SHORT_DOC>(
                    wp,
                    TAG_STR_BORROWED,
                    TAG_STR_BORROWED_LONG,
                    content_start as u32,
                    raw_len as u32,
                )
            });
        }
        let buf_start = string_buf.len() as u32;
        // SAFETY: caller guarantees `bs_ptr` points inside `bs_positions` with sentinel and `*next_bs < close`.
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if json_scan::has_avx512_json() {
            (*bs_ptr, *next_bs) = unsafe {
                unescape_with_bs_cursor_avx512(
                    bytes,
                    content_start,
                    close,
                    string_buf,
                    *bs_ptr,
                    *next_bs,
                )?
            };
        } else {
            (*bs_ptr, *next_bs) = unsafe {
                unescape_with_bs_cursor(bytes, content_start, close, string_buf, *bs_ptr, *next_bs)?
            };
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        {
            (*bs_ptr, *next_bs) = unsafe {
                unescape_with_bs_cursor(bytes, content_start, close, string_buf, *bs_ptr, *next_bs)?
            };
        }
        let decoded_len = (string_buf.len() as u32) - buf_start;
        Ok(unsafe {
            write_str_words::<SHORT_DOC>(
                wp,
                TAG_STR_OWNED,
                TAG_STR_OWNED_LONG,
                buf_start,
                decoded_len,
            )
        })
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn parse_primitive<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
        b: u8,
        pos: usize,
        bytes: &[u8],
        tok_ptr: &mut *const u32,
        wp: &mut *mut u64,
        string_buf: &mut Vec<u8>,
        bs_ptr: &mut *const u32,
        next_bs: &mut usize,
    ) -> Result<(), JsonParseError> {
        if b == b'"' {
            // SAFETY: `*tok_ptr < tok_end` and sentinel slot follows `tok_end`.
            let next_pos = unsafe {
                *tok_ptr = (*tok_ptr).add(1);
                *(*tok_ptr) as usize
            };
            let close = closing_quote_from_next(bytes, pos, next_pos)?;
            *wp = unsafe {
                write_str_span::<CLEAN, HAS_CTRL, SHORT_DOC>(
                    bytes, pos, close, *wp, string_buf, bs_ptr, next_bs,
                )?
            };
        } else if (b.wrapping_sub(b'0') <= 9) | (b == b'-') {
            // SAFETY: `*tok_ptr < tok_end` and sentinel slot follows `tok_end`.
            let end_bound = unsafe {
                *tok_ptr = (*tok_ptr).add(1);
                *(*tok_ptr) as usize
            };
            *wp = unsafe { parse_number_into_tape_bounded(bytes, pos, end_bound, *wp) }
                .map_err(|e| error_at_static(bytes, pos, e))?;
        } else if b == b't' {
            let end_bound = unsafe {
                *tok_ptr = (*tok_ptr).add(1);
                *(*tok_ptr) as usize
            };
            if check_literal4(bytes, pos, end_bound, b"true")? {
                unsafe {
                    (*wp).write(TAG_TRUE << 60);
                    *wp = (*wp).add(1);
                }
            }
        } else if b == b'f' {
            let end_bound = unsafe {
                *tok_ptr = (*tok_ptr).add(1);
                *(*tok_ptr) as usize
            };
            if check_literal(bytes, pos, end_bound, b"false")? {
                unsafe {
                    (*wp).write(TAG_FALSE << 60);
                    *wp = (*wp).add(1);
                }
            }
        } else if b == b'n' {
            let end_bound = unsafe {
                *tok_ptr = (*tok_ptr).add(1);
                *(*tok_ptr) as usize
            };
            if check_literal4(bytes, pos, end_bound, b"null")? {
                unsafe {
                    (*wp).write(TAG_NULL << 60);
                    *wp = (*wp).add(1);
                }
            }
        } else {
            return Err(unexpected_char_error(bytes, pos, b));
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn parse_root_primitive<
        const CLEAN: bool,
        const HAS_CTRL: bool,
        const SHORT_DOC: bool,
    >(
        b: u8,
        pos: usize,
        bytes: &[u8],
        mut tok_ptr: *const u32,
        tok_end: *const u32,
        mut wp: *mut u64,
        words_base: *mut u64,
        tape: &mut Tape<'_>,
        mut bs_ptr: *const u32,
        mut next_bs: usize,
    ) -> Result<(), JsonParseError> {
        unsafe {
            parse_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                b,
                pos,
                bytes,
                &mut tok_ptr,
                &mut wp,
                &mut tape.string_buf,
                &mut bs_ptr,
                &mut next_bs,
            )?;
            if tok_ptr < tok_end {
                return Err(error_at_static(
                    bytes,
                    *tok_ptr as usize,
                    "Unexpected content after JSON value",
                ));
            }
            tape.words.set_len(wp.offset_from(words_base) as usize);
        }
        Ok(())
    }

    // Root value.
    // SAFETY: `tokens_len > 0`, so `tok_ptr < tok_end`.
    let root_pos = unsafe { *tok_ptr as usize };
    let root_b = unsafe { *bytes_ptr.add(root_pos) };
    let mut in_object: bool;
    let mut cur_node_idx: u32 = 0;
    let mut cur_count: u32 = 0;
    let mut depth: usize = 1;

    match root_b {
        b'{' => {
            tok_ptr = unsafe { tok_ptr.add(1) };
            if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b'}' {
                tok_ptr = unsafe { tok_ptr.add(1) };
                unsafe {
                    wp.write(encode_container_word(TAG_OBJECT, 1, 0));
                    wp = wp.add(1);
                }
                if tok_ptr < tok_end {
                    return Err(error_at_static(
                        bytes,
                        unsafe { *tok_ptr as usize },
                        "Unexpected content after JSON value",
                    ));
                }
                unsafe { tape.words.set_len(wp.offset_from(words_base) as usize) };
                return Ok(());
            }
            in_object = true;
            wp = unsafe { wp.add(1) };
        }
        b'[' => {
            tok_ptr = unsafe { tok_ptr.add(1) };
            if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b']' {
                tok_ptr = unsafe { tok_ptr.add(1) };
                unsafe {
                    wp.write(encode_container_word(TAG_ARRAY, 1, 0));
                    wp = wp.add(1);
                }
                if tok_ptr < tok_end {
                    return Err(error_at_static(
                        bytes,
                        unsafe { *tok_ptr as usize },
                        "Unexpected content after JSON value",
                    ));
                }
                unsafe { tape.words.set_len(wp.offset_from(words_base) as usize) };
                return Ok(());
            }
            in_object = false;
            wp = unsafe { wp.add(1) };
        }
        _ => {
            return unsafe {
                parse_root_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                    root_b, root_pos, bytes, tok_ptr, tok_end, wp, words_base, tape, bs_ptr,
                    next_bs,
                )
            };
        }
    }

    let mut stack: [MaybeUninit<u64>; MAX_DEPTH] = [const { MaybeUninit::uninit() }; MAX_DEPTH];

    'mode: loop {
        if in_object {
            loop {
                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unterminated object"));
                }
                let key_pos = unsafe { *tok_ptr as usize };
                if unsafe { *bytes_ptr.add(key_pos) } != b'"' {
                    return Err(error_at_static(bytes, key_pos, "Expected '\"'"));
                }
                let colon_pos = unsafe {
                    tok_ptr = tok_ptr.add(1);
                    *tok_ptr as usize
                };
                let close = closing_quote_from_next(bytes, key_pos, colon_pos)?;
                wp = unsafe {
                    write_str_span::<CLEAN, HAS_CTRL, SHORT_DOC>(
                        bytes,
                        key_pos,
                        close,
                        wp,
                        &mut tape.string_buf,
                        &mut bs_ptr,
                        &mut next_bs,
                    )?
                };
                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unterminated object"));
                }
                if unsafe { *bytes_ptr.add(colon_pos) } != b':' {
                    return Err(error_at_static(bytes, colon_pos, "Expected ',' or '}'"));
                }
                tok_ptr = unsafe { tok_ptr.add(1) };

                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unexpected end of input"));
                }
                let pos = unsafe { *tok_ptr as usize };
                let b = unsafe { *bytes_ptr.add(pos) };
                match b {
                    b'{' => {
                        if depth >= MAX_DEPTH {
                            return Err(error_at_static(bytes, pos, "Nesting too deep"));
                        }
                        tok_ptr = unsafe { tok_ptr.add(1) };
                        if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b'}'
                        {
                            tok_ptr = unsafe { tok_ptr.add(1) };
                            unsafe {
                                let end = (wp.offset_from(words_base) as u32) + 1;
                                wp.write(encode_container_word(TAG_OBJECT, end, 0));
                                wp = wp.add(1);
                            }
                        } else {
                            // SAFETY: `1 <= depth < MAX_DEPTH` guaranteed above.
                            unsafe {
                                stack.get_unchecked_mut(depth - 1).write(pack_frame(
                                    true,
                                    cur_node_idx,
                                    cur_count,
                                ));
                            }
                            cur_node_idx = unsafe { wp.offset_from(words_base) as u32 };
                            cur_count = 0;
                            depth += 1;
                            wp = unsafe { wp.add(1) };
                            continue;
                        }
                    }
                    b'[' => {
                        if depth >= MAX_DEPTH {
                            return Err(error_at_static(bytes, pos, "Nesting too deep"));
                        }
                        tok_ptr = unsafe { tok_ptr.add(1) };
                        if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b']'
                        {
                            tok_ptr = unsafe { tok_ptr.add(1) };
                            unsafe {
                                let end = (wp.offset_from(words_base) as u32) + 1;
                                wp.write(encode_container_word(TAG_ARRAY, end, 0));
                                wp = wp.add(1);
                            }
                        } else {
                            // SAFETY: `1 <= depth < MAX_DEPTH` guaranteed above.
                            unsafe {
                                stack.get_unchecked_mut(depth - 1).write(pack_frame(
                                    true,
                                    cur_node_idx,
                                    cur_count,
                                ));
                            }
                            cur_node_idx = unsafe { wp.offset_from(words_base) as u32 };
                            cur_count = 0;
                            depth += 1;
                            wp = unsafe { wp.add(1) };
                            in_object = false;
                            continue 'mode;
                        }
                    }
                    _ => unsafe {
                        parse_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                            b,
                            pos,
                            bytes,
                            &mut tok_ptr,
                            &mut wp,
                            &mut tape.string_buf,
                            &mut bs_ptr,
                            &mut next_bs,
                        )?;
                    },
                }

                cur_count += 1;
                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unterminated object"));
                }
                let sep_pos = unsafe { *tok_ptr as usize };
                let sep = unsafe { *bytes_ptr.add(sep_pos) };
                if sep == b',' {
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    continue;
                }
                if sep == b'}' {
                    if cur_count > LEN28_MASK as u32 {
                        return Err(error_at_static(
                            bytes,
                            sep_pos,
                            "Object exceeds maximum 2^28 entries",
                        ));
                    }
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    unsafe {
                        let end = wp.offset_from(words_base) as u32;
                        words_base
                            .add(cur_node_idx as usize)
                            .write(encode_container_word(TAG_OBJECT, end, cur_count));
                    }
                    break;
                }
                return Err(error_at_static(bytes, sep_pos, "Expected ',' or '}'"));
            }
        } else {
            loop {
                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unexpected end of input"));
                }
                let pos = unsafe { *tok_ptr as usize };
                let b = unsafe { *bytes_ptr.add(pos) };
                match b {
                    b'[' => {
                        if depth >= MAX_DEPTH {
                            return Err(error_at_static(bytes, pos, "Nesting too deep"));
                        }
                        tok_ptr = unsafe { tok_ptr.add(1) };
                        if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b']'
                        {
                            tok_ptr = unsafe { tok_ptr.add(1) };
                            unsafe {
                                let end = (wp.offset_from(words_base) as u32) + 1;
                                wp.write(encode_container_word(TAG_ARRAY, end, 0));
                                wp = wp.add(1);
                            }
                        } else {
                            // SAFETY: `1 <= depth < MAX_DEPTH` guaranteed above.
                            unsafe {
                                stack.get_unchecked_mut(depth - 1).write(pack_frame(
                                    false,
                                    cur_node_idx,
                                    cur_count,
                                ));
                            }
                            cur_node_idx = unsafe { wp.offset_from(words_base) as u32 };
                            cur_count = 0;
                            depth += 1;
                            wp = unsafe { wp.add(1) };
                            continue;
                        }
                    }
                    b'{' => {
                        if depth >= MAX_DEPTH {
                            return Err(error_at_static(bytes, pos, "Nesting too deep"));
                        }
                        tok_ptr = unsafe { tok_ptr.add(1) };
                        if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b'}'
                        {
                            tok_ptr = unsafe { tok_ptr.add(1) };
                            unsafe {
                                let end = (wp.offset_from(words_base) as u32) + 1;
                                wp.write(encode_container_word(TAG_OBJECT, end, 0));
                                wp = wp.add(1);
                            }
                        } else {
                            // SAFETY: `1 <= depth < MAX_DEPTH` guaranteed above.
                            unsafe {
                                stack.get_unchecked_mut(depth - 1).write(pack_frame(
                                    false,
                                    cur_node_idx,
                                    cur_count,
                                ));
                            }
                            cur_node_idx = unsafe { wp.offset_from(words_base) as u32 };
                            cur_count = 0;
                            depth += 1;
                            wp = unsafe { wp.add(1) };
                            in_object = true;
                            continue 'mode;
                        }
                    }
                    _ => unsafe {
                        parse_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                            b,
                            pos,
                            bytes,
                            &mut tok_ptr,
                            &mut wp,
                            &mut tape.string_buf,
                            &mut bs_ptr,
                            &mut next_bs,
                        )?;
                    },
                }

                cur_count += 1;
                if tok_ptr >= tok_end {
                    return Err(error_at_static(bytes, bytes_len, "Unterminated array"));
                }
                let sep_pos = unsafe { *tok_ptr as usize };
                let sep = unsafe { *bytes_ptr.add(sep_pos) };
                if sep == b',' {
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    continue;
                }
                if sep == b']' {
                    if cur_count > LEN28_MASK as u32 {
                        return Err(error_at_static(
                            bytes,
                            sep_pos,
                            "Array exceeds maximum 2^28 elements",
                        ));
                    }
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    unsafe {
                        let end = wp.offset_from(words_base) as u32;
                        words_base
                            .add(cur_node_idx as usize)
                            .write(encode_container_word(TAG_ARRAY, end, cur_count));
                    }
                    if depth > 1 {
                        // SAFETY: `depth >= 2`, so `stack[depth - 2]` holds the parent frame.
                        let packed = unsafe { stack.get_unchecked(depth - 2).assume_init() };
                        if (packed as i64) >= 0 && tok_ptr < tok_end {
                            let psep_pos = unsafe { *tok_ptr as usize };
                            if unsafe { *bytes_ptr.add(psep_pos) } == b',' {
                                depth -= 1;
                                cur_node_idx = packed as u32;
                                cur_count = (((packed >> 32) as u32) & 0x7FFF_FFFF) + 1;
                                tok_ptr = unsafe { tok_ptr.add(1) };
                                continue;
                            }
                        }
                    }
                    break;
                }
                return Err(error_at_static(bytes, sep_pos, "Expected ',' or ']'"));
            }
        }

        loop {
            depth -= 1;
            if depth == 0 {
                break 'mode;
            }
            // SAFETY: `depth >= 1` and `stack[depth - 1]` was initialized on entry to child.
            let packed = unsafe { stack.get_unchecked(depth - 1).assume_init() };
            cur_node_idx = packed as u32;
            cur_count = ((packed >> 32) as u32) & 0x7FFF_FFFF;
            in_object = (packed as i64) < 0;

            cur_count += 1;
            if tok_ptr >= tok_end {
                let msg = if in_object {
                    "Unterminated object"
                } else {
                    "Unterminated array"
                };
                return Err(error_at_static(bytes, bytes_len, msg));
            }
            let sep_pos = unsafe { *tok_ptr as usize };
            let sep = unsafe { *bytes_ptr.add(sep_pos) };
            if !in_object {
                if sep == b',' {
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    continue 'mode;
                }
                if sep == b']' {
                    if cur_count > LEN28_MASK as u32 {
                        return Err(error_at_static(
                            bytes,
                            sep_pos,
                            "Array exceeds maximum 2^28 elements",
                        ));
                    }
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    unsafe {
                        let end = wp.offset_from(words_base) as u32;
                        words_base
                            .add(cur_node_idx as usize)
                            .write(encode_container_word(TAG_ARRAY, end, cur_count));
                    }
                    continue;
                }
                return Err(error_at_static(bytes, sep_pos, "Expected ',' or ']'"));
            } else {
                if sep == b',' {
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    continue 'mode;
                }
                if sep == b'}' {
                    if cur_count > LEN28_MASK as u32 {
                        return Err(error_at_static(
                            bytes,
                            sep_pos,
                            "Object exceeds maximum 2^28 entries",
                        ));
                    }
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    unsafe {
                        let end = wp.offset_from(words_base) as u32;
                        words_base
                            .add(cur_node_idx as usize)
                            .write(encode_container_word(TAG_OBJECT, end, cur_count));
                    }
                    continue;
                }
                return Err(error_at_static(bytes, sep_pos, "Expected ',' or '}'"));
            }
        }
    }

    if tok_ptr < tok_end {
        return Err(error_at_static(
            bytes,
            unsafe { *tok_ptr as usize },
            "Unexpected content after JSON value",
        ));
    }

    // SAFETY: every word in `words_base..wp` has been initialized inside `tape.words.capacity()`.
    unsafe { tape.words.set_len(wp.offset_from(words_base) as usize) };
    Ok(())
}

#[inline(always)]
fn check_literal4(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    needle: &[u8; 4],
) -> Result<bool, JsonParseError> {
    if end_bound == pos + 4
        && unsafe {
            let p = bytes.as_ptr().add(pos) as *const [u8; 4];
            p.read() == *needle
        }
    {
        return Ok(true);
    }
    check_literal(bytes, pos, end_bound, needle)
}

#[cold]
#[inline(never)]
fn check_literal(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    needle: &[u8],
) -> Result<bool, JsonParseError> {
    let n = needle.len();
    if end_bound - pos >= n
        && &bytes[pos..pos + n] == needle
        && bytes[pos + n..end_bound]
            .iter()
            .all(|&b| json_scan::is_whitespace(b))
    {
        Ok(true)
    } else {
        Err(unexpected_char_error(bytes, pos, bytes[pos]))
    }
}

// ============================================================================
// 2. Owned FlatArena (SOA layout, zero per-container heap allocations)
// ============================================================================

/// A `Copy` value handle inside a [`FlatArena`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum FlatValue {
    /// JSON `null` literal.
    #[default]
    Null,
    /// JSON boolean (`true` / `false`).
    Bool(bool),
    /// Signed 64-bit integer.
    I64(i64),
    /// Unsigned 64-bit integer (`> i64::MAX`).
    U64(u64),
    /// IEEE-754 double-precision floating-point number.
    F64(f64),
    /// Interned string handle (`FlatArena::get_string`).
    String(u32),
    /// Array handle (`FlatArena::array_iter` / `get_index`).
    Array(u32),
    /// Object handle (`FlatArena::object_get` / `object_iter`).
    Object(u32),
}

#[derive(Clone, Copy, Debug)]
struct FlatObjectMeta {
    start: u32,
    len: u32,
    /// `u32::MAX` for linear-scan objects (`len <= 16`), else index into `large_tables`.
    large_table_idx: u32,
}

#[derive(Clone, Copy, Debug)]
struct LargeTableMeta {
    slot_start: u32,
    mask: u32,
}

#[derive(Clone, Copy, Debug)]
struct FlatStringSlot {
    hash: u64,
    index: u32,
}

impl FlatStringSlot {
    const FREE_INDEX: u32 = u32::MAX;
    const FREE: Self = Self {
        hash: 0,
        index: Self::FREE_INDEX,
    };
}

/// Owned, lifetime-free flat SOA JSON DOM.
///
/// Stores every string in one contiguous `string_bytes` buffer, every array in
/// one contiguous `array_elems` buffer, and every object in one contiguous
/// `entries` buffer — eliminating per-object `BTreeMap` and per-array `Vec`
/// heap allocations.
#[derive(Clone, Debug, Default)]
pub struct FlatArena {
    string_bytes: Vec<u8>,
    string_spans: Vec<(u32, u32)>,
    string_slots: Vec<FlatStringSlot>,
    string_count: usize,
    entries: Vec<(u32, FlatValue)>,
    objects: Vec<FlatObjectMeta>,
    large_tables: Vec<LargeTableMeta>,
    large_slots: Vec<(u32, u32)>, // (key_idx, entry_idx)
    array_elems: Vec<FlatValue>,
    arrays: Vec<(u32, u32)>,
    root: FlatValue,
    // Reusable scratch stacks for iterative parsing into `FlatArena`.
    tmp_entries: Vec<(u32, FlatValue)>,
    tmp_elems: Vec<FlatValue>,
    tmp_unescape: Vec<u8>,
}

const LINEAR_OBJ_LIMIT: usize = 16;

impl FlatArena {
    /// Create an empty `FlatArena`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all stored values while preserving heap capacities for reuse.
    pub fn clear(&mut self) {
        self.string_bytes.clear();
        self.string_spans.clear();
        self.string_slots.clear();
        self.string_count = 0;
        self.entries.clear();
        self.objects.clear();
        self.large_tables.clear();
        self.large_slots.clear();
        self.array_elems.clear();
        self.arrays.clear();
        self.root = FlatValue::Null;
        self.tmp_entries.clear();
        self.tmp_elems.clear();
        self.tmp_unescape.clear();
    }

    #[inline]
    fn prepare_for_tokens(&mut self, n_tokens: usize, bytes_len: usize) {
        self.clear();
        let est_strings = (n_tokens / 8).clamp(8, 2048);
        self.string_bytes.reserve(bytes_len / 2);
        self.string_spans.reserve(est_strings);
        let mut slots = 16usize;
        while slots < est_strings * 2 {
            slots *= 2;
        }
        self.string_slots.resize(slots, FlatStringSlot::FREE);
        self.entries.reserve(n_tokens / 3);
        self.array_elems.reserve(n_tokens / 4);
    }

    #[inline]
    #[must_use]
    pub fn root(&self) -> FlatValue {
        self.root
    }

    #[inline]
    #[must_use]
    pub fn string_count(&self) -> usize {
        self.string_count
    }

    #[inline]
    #[must_use]
    pub fn get_string(&self, idx: u32) -> &str {
        let (start, len) = self.string_spans[idx as usize];
        let s = start as usize;
        let e = s + len as usize;
        // SAFETY: only valid UTF-8 strings are pushed into `string_bytes`.
        unsafe { str::from_utf8_unchecked(&self.string_bytes[s..e]) }
    }

    #[inline]
    #[must_use]
    pub fn get_array(&self, idx: u32) -> &[FlatValue] {
        let (start, len) = self.arrays[idx as usize];
        let s = start as usize;
        &self.array_elems[s..s + len as usize]
    }

    /// Intern `s` without copying if already present.
    #[inline]
    pub fn intern_str(&mut self, s: &str) -> u32 {
        let hash = hash_bytes(s.as_bytes());
        if let Some(idx) = self.lookup_str_hashed(hash, s) {
            return idx;
        }
        if (self.string_count + 1) * 2 > self.string_slots.len() {
            let new_len = (self.string_slots.len().max(8)) * 2;
            self.rehash_strings(new_len);
        }
        let idx = self.string_spans.len() as u32;
        let start = self.string_bytes.len() as u32;
        self.string_bytes.extend_from_slice(s.as_bytes());
        self.string_spans.push((start, s.len() as u32));
        self.place_string_slot(hash, idx);
        idx
    }

    #[inline]
    fn lookup_str_hashed(&self, hash: u64, probe: &str) -> Option<u32> {
        if self.string_slots.is_empty() {
            return None;
        }
        let mask = self.string_slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let entry = self.string_slots[slot];
            if entry.index == FlatStringSlot::FREE_INDEX {
                return None;
            }
            if entry.hash == hash && self.get_string(entry.index) == probe {
                return Some(entry.index);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn rehash_strings(&mut self, slots: usize) {
        let old = core::mem::take(&mut self.string_slots);
        self.string_slots = alloc::vec![FlatStringSlot::FREE; slots];
        self.string_count = 0;
        for s in old {
            if s.index != FlatStringSlot::FREE_INDEX {
                self.place_string_slot(s.hash, s.index);
            }
        }
    }

    #[inline]
    fn place_string_slot(&mut self, hash: u64, index: u32) {
        let mask = self.string_slots.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            if self.string_slots[slot].index == FlatStringSlot::FREE_INDEX {
                self.string_slots[slot] = FlatStringSlot { hash, index };
                self.string_count += 1;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn object_get_by_idx(&self, obj_idx: u32, key_idx: u32) -> Option<FlatValue> {
        let meta = self.objects[obj_idx as usize];
        if meta.large_table_idx == u32::MAX {
            let s = meta.start as usize;
            let slice = &self.entries[s..s + meta.len as usize];
            for &(k, v) in slice {
                if k == key_idx {
                    return Some(v);
                }
            }
            None
        } else {
            let tbl = self.large_tables[meta.large_table_idx as usize];
            let mask = tbl.mask as usize;
            let mut slot = (key_idx as usize).wrapping_mul(0x9E37_79B9) & mask;
            loop {
                let (k, entry_idx) = self.large_slots[tbl.slot_start as usize + slot];
                if k == u32::MAX {
                    return None;
                }
                if k == key_idx {
                    return Some(self.entries[entry_idx as usize].1);
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    /// Look up an object field by key text.
    #[inline]
    #[must_use]
    pub fn object_get(&self, obj_idx: u32, key: &str) -> Option<FlatValue> {
        let hash = hash_bytes(key.as_bytes());
        let key_idx = self.lookup_str_hashed(hash, key)?;
        self.object_get_by_idx(obj_idx, key_idx)
    }

    /// Look up an object field using a pre-hashed [`KnownKey`].
    #[inline]
    #[must_use]
    pub fn object_get_known(&self, obj_idx: u32, key: &KnownKey<'_>) -> Option<FlatValue> {
        let key_idx = self.lookup_str_hashed(key.hash(), key.as_str())?;
        self.object_get_by_idx(obj_idx, key_idx)
    }

    /// Iterate `(key_str, value)` pairs of an object.
    #[inline]
    pub fn object_iter(&self, obj_idx: u32) -> impl Iterator<Item = (&str, FlatValue)> + '_ {
        let meta = self.objects[obj_idx as usize];
        let s = meta.start as usize;
        self.entries[s..s + meta.len as usize]
            .iter()
            .map(|&(k, v)| (self.get_string(k), v))
    }

    fn finalize_object(&mut self, tmp_base: usize) -> FlatValue {
        let raw_len = self.tmp_entries.len() - tmp_base;
        let obj_idx = self.objects.len() as u32;
        if raw_len <= LINEAR_OBJ_LIMIT {
            let start = self.entries.len() as u32;
            // Deduplicate small objects in place (last-wins).
            let write_start = self.entries.len();
            for i in tmp_base..self.tmp_entries.len() {
                let (k, v) = self.tmp_entries[i];
                if let Some(existing) = self.entries[write_start..].iter_mut().find(|e| e.0 == k) {
                    existing.1 = v;
                } else {
                    self.entries.push((k, v));
                }
            }
            let len = (self.entries.len() - write_start) as u32;
            self.tmp_entries.truncate(tmp_base);
            self.objects.push(FlatObjectMeta {
                start,
                len,
                large_table_idx: u32::MAX,
            });
            return FlatValue::Object(obj_idx);
        }

        // Large object: build open-addressed index (deduping duplicate keys, last-wins).
        let mut cap = 32usize;
        while cap < raw_len * 2 {
            cap *= 2;
        }
        let mask = (cap - 1) as u32;
        let slot_start = self.large_slots.len() as u32;
        self.large_slots
            .resize(slot_start as usize + cap, (u32::MAX, 0));
        let start = self.entries.len() as u32;
        for i in tmp_base..self.tmp_entries.len() {
            let (k, v) = self.tmp_entries[i];
            let mut slot = (k as usize).wrapping_mul(0x9E37_79B9) & (mask as usize);
            loop {
                let idx = slot_start as usize + slot;
                let existing = self.large_slots[idx];
                if existing.0 == u32::MAX {
                    let entry_idx = self.entries.len() as u32;
                    self.entries.push((k, v));
                    self.large_slots[idx] = (k, entry_idx);
                    break;
                } else if existing.0 == k {
                    self.entries[existing.1 as usize].1 = v;
                    break;
                }
                slot = (slot + 1) & (mask as usize);
            }
        }
        let len = (self.entries.len() - start as usize) as u32;
        self.tmp_entries.truncate(tmp_base);
        let tbl_idx = self.large_tables.len() as u32;
        self.large_tables.push(LargeTableMeta { slot_start, mask });
        self.objects.push(FlatObjectMeta {
            start,
            len,
            large_table_idx: tbl_idx,
        });
        FlatValue::Object(obj_idx)
    }

    fn finalize_array(&mut self, tmp_base: usize) -> FlatValue {
        let arr_idx = self.arrays.len() as u32;
        let start = self.array_elems.len() as u32;
        let len = (self.tmp_elems.len() - tmp_base) as u32;
        self.array_elems
            .extend_from_slice(&self.tmp_elems[tmp_base..]);
        self.tmp_elems.truncate(tmp_base);
        self.arrays.push((start, len));
        FlatValue::Array(arr_idx)
    }
}

impl FlatValue {
    #[inline]
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, FlatValue::Null)
    }

    #[inline]
    #[must_use]
    pub fn is_bool(&self) -> bool {
        matches!(self, FlatValue::Bool(_))
    }

    #[inline]
    #[must_use]
    pub fn is_number(&self) -> bool {
        matches!(
            self,
            FlatValue::I64(_) | FlatValue::U64(_) | FlatValue::F64(_)
        )
    }

    #[inline]
    #[must_use]
    pub fn is_string(&self) -> bool {
        matches!(self, FlatValue::String(_))
    }

    #[inline]
    #[must_use]
    pub fn is_array(&self) -> bool {
        matches!(self, FlatValue::Array(_))
    }

    #[inline]
    #[must_use]
    pub fn is_object(&self) -> bool {
        matches!(self, FlatValue::Object(_))
    }

    #[inline]
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            FlatValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_number(&self) -> Option<Number> {
        match *self {
            FlatValue::I64(n) => Some(Number::I64(n)),
            FlatValue::U64(n) => Some(Number::U64(n)),
            FlatValue::F64(n) => Some(Number::F64(n)),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        self.as_number().and_then(|n| n.as_i64())
    }

    #[inline]
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        self.as_number().and_then(|n| n.as_u64())
    }

    #[inline]
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        self.as_number().map(|n| n.as_f64())
    }

    #[inline]
    #[must_use]
    pub fn as_str<'a>(&self, arena: &'a FlatArena) -> Option<&'a str> {
        match *self {
            FlatValue::String(idx) => Some(arena.get_string(idx)),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn as_array<'a>(&self, arena: &'a FlatArena) -> Option<&'a [FlatValue]> {
        match *self {
            FlatValue::Array(idx) => Some(arena.get_array(idx)),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, arena: &FlatArena, key: &str) -> Option<FlatValue> {
        match *self {
            FlatValue::Object(idx) => arena.object_get(idx, key),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn get_known(&self, arena: &FlatArena, key: &KnownKey<'_>) -> Option<FlatValue> {
        match *self {
            FlatValue::Object(idx) => arena.object_get_known(idx, key),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub fn get_index(&self, arena: &FlatArena, index: usize) -> Option<FlatValue> {
        self.as_array(arena).and_then(|s| s.get(index).copied())
    }

    #[inline]
    #[must_use]
    pub fn len(&self, arena: &FlatArena) -> usize {
        match *self {
            FlatValue::Array(idx) => arena.arrays[idx as usize].1 as usize,
            FlatValue::Object(idx) => arena.objects[idx as usize].len as usize,
            _ => 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self, arena: &FlatArena) -> bool {
        self.len(arena) == 0
    }
}

impl fmt::Display for FlatArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_flat_value(self, self.root, f)
    }
}

fn write_flat_value(arena: &FlatArena, v: FlatValue, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match v {
        FlatValue::Null => f.write_str("null"),
        FlatValue::Bool(b) => f.write_str(if b { "true" } else { "false" }),
        FlatValue::I64(n) => write!(f, "{n}"),
        FlatValue::U64(n) => write!(f, "{n}"),
        FlatValue::F64(v) => write!(f, "{}", Number::F64(v)),
        FlatValue::String(idx) => {
            f.write_str("\"")?;
            write_escaped(f, arena.get_string(idx))?;
            f.write_str("\"")
        }
        FlatValue::Array(idx) => {
            f.write_str("[")?;
            for (i, item) in arena.get_array(idx).iter().enumerate() {
                if i > 0 {
                    f.write_str(",")?;
                }
                write_flat_value(arena, *item, f)?;
            }
            f.write_str("]")
        }
        FlatValue::Object(idx) => {
            f.write_str("{")?;
            for (i, (k, val)) in arena.object_iter(idx).enumerate() {
                if i > 0 {
                    f.write_str(",")?;
                }
                f.write_str("\"")?;
                write_escaped(f, k)?;
                f.write_str("\":")?;
                write_flat_value(arena, val, f)?;
            }
            f.write_str("}")
        }
    }
}

/// Parse `input` into a fresh owned [`FlatArena`].
pub fn parse_flat(input: &str) -> Result<FlatArena, JsonParseError> {
    let mut scratch = ParserScratch::with_capacity(input.len());
    let mut arena = FlatArena::new();
    parse_flat_into(input, &mut scratch, &mut arena)?;
    Ok(arena)
}

/// Parse `input` into an existing [`FlatArena`] using a reusable [`ParserScratch`].
pub fn parse_flat_into(
    input: &str,
    scratch: &mut ParserScratch,
    arena: &mut FlatArena,
) -> Result<(), JsonParseError> {
    let bytes = input.as_bytes();
    if bytes.len() >= u32::MAX as usize {
        return Err(error_at_static(
            &[],
            0,
            "Input exceeds maximum supported size (4 GiB - 1)",
        ));
    }
    json_scan::scan_tokens_only_into(bytes, &mut scratch.index);
    if scratch.index.end_in_string {
        return Err(error_at(bytes, 0, "Unterminated string"));
    }
    let tokens = &scratch.index.tokens;
    if tokens.is_empty() {
        return Err(error_at(bytes, bytes.len(), "Unexpected end of input"));
    }
    arena.prepare_for_tokens(tokens.len(), bytes.len());
    let has_bs = scratch.index.has_backslash;
    let has_ctrl = scratch.index.has_ctrl_error;

    #[derive(Clone, Copy)]
    enum Kind {
        Array,
        Object,
    }
    #[derive(Clone, Copy)]
    struct Frame {
        kind: Kind,
        tmp_base: usize,
        pending_key: u32,
        field_idx: u32,
    }
    #[derive(Clone, Copy)]
    enum State {
        ExpectValue,
        ObjectKey,
        AfterValue,
    }

    let index = &scratch.index;
    let tokens_ptr = tokens.as_ptr();
    let tokens_len = tokens.len();
    let mut stack = [Frame {
        kind: Kind::Array,
        tmp_base: 0,
        pending_key: 0,
        field_idx: 0,
    }; MAX_DEPTH];
    let mut depth: usize = 0;
    let mut tok_idx: usize = 0;
    let mut state = State::ExpectValue;
    let mut last_val = FlatValue::Null;
    let mut shape = ShapeCache::new();

    loop {
        match state {
            State::ExpectValue => {
                if tok_idx >= tokens_len {
                    return Err(error_at(bytes, bytes.len(), "Unexpected end of input"));
                }
                let pos = tokens[tok_idx] as usize;
                let b = bytes[pos];
                match b {
                    b'{' => {
                        if depth >= MAX_DEPTH {
                            return Err(error_at(bytes, pos, "Nesting too deep"));
                        }
                        tok_idx += 1;
                        if tok_idx < tokens_len && bytes[tokens[tok_idx] as usize] == b'}' {
                            tok_idx += 1;
                            let base = arena.tmp_entries.len();
                            last_val = arena.finalize_object(base);
                            state = State::AfterValue;
                        } else {
                            stack[depth] = Frame {
                                kind: Kind::Object,
                                tmp_base: arena.tmp_entries.len(),
                                pending_key: 0,
                                field_idx: 0,
                            };
                            depth += 1;
                            state = State::ObjectKey;
                        }
                    }
                    b'[' => {
                        if depth >= MAX_DEPTH {
                            return Err(error_at(bytes, pos, "Nesting too deep"));
                        }
                        tok_idx += 1;
                        if tok_idx < tokens_len && bytes[tokens[tok_idx] as usize] == b']' {
                            tok_idx += 1;
                            let base = arena.tmp_elems.len();
                            last_val = arena.finalize_array(base);
                            state = State::AfterValue;
                        } else {
                            stack[depth] = Frame {
                                kind: Kind::Array,
                                tmp_base: arena.tmp_elems.len(),
                                pending_key: 0,
                                field_idx: 0,
                            };
                            depth += 1;
                            state = State::ExpectValue;
                        }
                    }
                    b'"' => {
                        let s_idx = parse_flat_string(
                            bytes,
                            tokens_ptr,
                            has_bs,
                            has_ctrl,
                            &mut tok_idx,
                            pos,
                            arena,
                        )?;
                        last_val = FlatValue::String(s_idx);
                        state = State::AfterValue;
                    }
                    b't' => {
                        tok_idx += 1;
                        // SAFETY: sentinel at `tokens[tokens_len]`.
                        let end_bound = unsafe { *tokens_ptr.add(tok_idx) as usize };
                        if check_literal4(bytes, pos, end_bound, b"true")? {
                            last_val = FlatValue::Bool(true);
                            state = State::AfterValue;
                        }
                    }
                    b'f' => {
                        tok_idx += 1;
                        // SAFETY: sentinel at `tokens[tokens_len]`.
                        let end_bound = unsafe { *tokens_ptr.add(tok_idx) as usize };
                        if check_literal(bytes, pos, end_bound, b"false")? {
                            last_val = FlatValue::Bool(false);
                            state = State::AfterValue;
                        }
                    }
                    b'n' => {
                        tok_idx += 1;
                        // SAFETY: sentinel at `tokens[tokens_len]`.
                        let end_bound = unsafe { *tokens_ptr.add(tok_idx) as usize };
                        if check_literal4(bytes, pos, end_bound, b"null")? {
                            last_val = FlatValue::Null;
                            state = State::AfterValue;
                        }
                    }
                    b'-' | b'0'..=b'9' => {
                        tok_idx += 1;
                        let num =
                            parse_number_ptr(bytes, pos).map_err(|e| error_at(bytes, pos, e))?;
                        last_val = match num {
                            Number::I64(n) => FlatValue::I64(n),
                            Number::U64(n) => FlatValue::U64(n),
                            Number::F64(n) => FlatValue::F64(n),
                        };
                        state = State::AfterValue;
                    }
                    _ => {
                        return Err(error_at(
                            bytes,
                            pos,
                            format!("Unexpected character '{}'", b as char),
                        ));
                    }
                }
            }
            State::ObjectKey => {
                if tok_idx >= tokens_len {
                    return Err(error_at(bytes, bytes.len(), "Unterminated object"));
                }
                let key_pos = tokens[tok_idx] as usize;
                if bytes[key_pos] != b'"' {
                    return Err(error_at(bytes, key_pos, "Expected '\"'"));
                }
                let field_idx = stack[depth - 1].field_idx as usize;
                let key_idx = parse_flat_object_key(
                    bytes,
                    index,
                    &mut tok_idx,
                    key_pos,
                    arena,
                    &mut shape,
                    field_idx,
                )?;
                stack[depth - 1].pending_key = key_idx;
                stack[depth - 1].field_idx = stack[depth - 1].field_idx.saturating_add(1);

                if tok_idx >= tokens_len {
                    return Err(error_at(bytes, bytes.len(), "Unterminated object"));
                }
                let colon_pos = tokens[tok_idx] as usize;
                if bytes[colon_pos] != b':' {
                    return Err(error_at(bytes, colon_pos, "Expected ',' or '}'"));
                }
                tok_idx += 1;
                state = State::ExpectValue;
            }
            State::AfterValue => {
                if depth == 0 {
                    break;
                }
                let frame = stack[depth - 1];
                match frame.kind {
                    Kind::Object => arena.tmp_entries.push((frame.pending_key, last_val)),
                    Kind::Array => arena.tmp_elems.push(last_val),
                }
                if tok_idx >= tokens_len {
                    let msg = match frame.kind {
                        Kind::Object => "Unterminated object",
                        Kind::Array => "Unterminated array",
                    };
                    return Err(error_at(bytes, bytes.len(), msg));
                }
                let sep_pos = tokens[tok_idx] as usize;
                let sep = bytes[sep_pos];
                match (frame.kind, sep) {
                    (Kind::Object, b',') => {
                        tok_idx += 1;
                        state = State::ObjectKey;
                    }
                    (Kind::Object, b'}') => {
                        tok_idx += 1;
                        last_val = arena.finalize_object(frame.tmp_base);
                        depth -= 1;
                    }
                    (Kind::Object, _) => {
                        return Err(error_at(bytes, sep_pos, "Expected ',' or '}'"));
                    }
                    (Kind::Array, b',') => {
                        tok_idx += 1;
                        state = State::ExpectValue;
                    }
                    (Kind::Array, b']') => {
                        tok_idx += 1;
                        last_val = arena.finalize_array(frame.tmp_base);
                        depth -= 1;
                    }
                    (Kind::Array, _) => {
                        return Err(error_at(bytes, sep_pos, "Expected ',' or ']'"));
                    }
                }
            }
        }
    }

    if tok_idx < tokens_len {
        return Err(error_at(
            bytes,
            tokens[tok_idx] as usize,
            "Unexpected content after JSON value",
        ));
    }
    arena.root = last_val;
    Ok(())
}

#[inline]
fn decode_span_into_flat_arena(
    bytes: &[u8],
    open: usize,
    close: usize,
    has_bs: bool,
    has_ctrl: bool,
    arena: &mut FlatArena,
) -> Result<Option<u32>, JsonParseError> {
    let content_start = open + 1;
    if has_ctrl && let Some(rel) = find_ctrl_in_slice(&bytes[content_start..close]) {
        return Err(error_at(
            bytes,
            content_start + rel,
            "Unescaped control character in string",
        ));
    }
    if has_bs && let Some(rel_bs) = find_backslash_in_span_generic(bytes, content_start, close) {
        arena.tmp_unescape.clear();
        unescape_into_bytes(
            &bytes[content_start..close],
            content_start,
            bytes,
            rel_bs,
            false,
            &mut arena.tmp_unescape,
        )?;
        let decoded_len = arena.tmp_unescape.len() as u32;
        let hash = hash_bytes(&arena.tmp_unescape);
        // SAFETY: `unescape_into_bytes` produces valid UTF-8.
        let existing = {
            let decoded = unsafe { str::from_utf8_unchecked(&arena.tmp_unescape) };
            arena.lookup_str_hashed(hash, decoded)
        };
        if let Some(idx) = existing {
            return Ok(Some(idx));
        }
        if (arena.string_count + 1) * 2 > arena.string_slots.len() {
            let new_len = (arena.string_slots.len().max(8)) * 2;
            arena.rehash_strings(new_len);
        }
        let idx = arena.string_spans.len() as u32;
        let start = arena.string_bytes.len() as u32;
        arena.string_bytes.extend_from_slice(&arena.tmp_unescape);
        arena.string_spans.push((start, decoded_len));
        arena.place_string_slot(hash, idx);
        return Ok(Some(idx));
    }
    Ok(None)
}

#[inline]
fn parse_flat_object_key(
    bytes: &[u8],
    index: &CompactIndex,
    tok_idx: &mut usize,
    open: usize,
    arena: &mut FlatArena,
    shape: &mut ShapeCache,
    field_idx: usize,
) -> Result<u32, JsonParseError> {
    *tok_idx += 1;
    // SAFETY: `tok_idx <= index.tokens.len()` and `scan_tokens_only_into` wrote sentinel.
    let next_pos = unsafe { *index.tokens.as_ptr().add(*tok_idx) as usize };
    let close = closing_quote_from_next(bytes, open, next_pos)?;
    if let Some(id) = decode_span_into_flat_arena(
        bytes,
        open,
        close,
        index.has_backslash,
        index.has_ctrl_error,
        arena,
    )? {
        return Ok(id);
    }
    let content_start = open + 1;
    if let Some(cached) = shape.lookup(bytes, content_start, close, field_idx) {
        return Ok(cached as u32);
    }
    // SAFETY: `bytes` came from `&str` and delimiters are ASCII quotes.
    let s = unsafe { str::from_utf8_unchecked(&bytes[content_start..close]) };
    let id = arena.intern_str(s);
    shape.record(content_start, close - content_start, id as usize, field_idx);
    Ok(id)
}

#[inline]
fn parse_flat_string(
    bytes: &[u8],
    tokens_ptr: *const u32,
    has_bs: bool,
    has_ctrl: bool,
    tok_idx: &mut usize,
    open: usize,
    arena: &mut FlatArena,
) -> Result<u32, JsonParseError> {
    *tok_idx += 1;
    // SAFETY: `tok_idx <= tokens.len()` and sentinel is written past `len`.
    let next_pos = unsafe { *tokens_ptr.add(*tok_idx) as usize };
    let close = closing_quote_from_next(bytes, open, next_pos)?;
    if let Some(id) = decode_span_into_flat_arena(bytes, open, close, has_bs, has_ctrl, arena)? {
        return Ok(id);
    }
    let content_start = open + 1;
    // SAFETY: `bytes` came from `&str` and delimiters are ASCII quotes.
    let s = unsafe { str::from_utf8_unchecked(&bytes[content_start..close]) };
    Ok(arena.intern_str(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse, to_string};
    use alloc::string::ToString;

    #[test]
    fn tape_and_flat_arena_match_arena_on_documents() {
        let docs = [
            "null",
            "true",
            "false",
            "-9223372036854775808",
            "18446744073709551615",
            "3.141592653589793",
            "[]",
            "{}",
            r#"{"a":1,"b":[true,null,"hi\nthere"],"c":{"nested":42},"a":2}"#,
            r#"{"emoji":"\ud83d\ude00","utf8":"café"}"#,
        ];
        let mut scratch = ParserScratch::new();
        let mut tape = Tape::new();
        let mut flat = FlatArena::new();

        for doc in docs {
            let arena = parse(doc).unwrap();
            let want = to_string(arena.root(), &arena);

            parse_tape_into(doc, &mut scratch, &mut tape).unwrap();
            let t_json = tape.root().to_json_string();
            // Reparse both to compare semantic equality (Arena orders by intern rank, Tape by source order).
            let a_from_tape = parse(&t_json).unwrap();
            assert_eq!(
                to_string(a_from_tape.root(), &a_from_tape),
                want,
                "tape {doc}"
            );

            parse_flat_into(doc, &mut scratch, &mut flat).unwrap();
            let f_json = flat.to_string();
            let a_from_flat = parse(&f_json).unwrap();
            assert_eq!(
                to_string(a_from_flat.root(), &a_from_flat),
                want,
                "flat {doc}"
            );
        }
    }

    #[test]
    fn flat_arena_large_object_and_known_key() {
        let mut doc = String::from("{");
        for i in 0..40 {
            if i > 0 {
                doc.push(',');
            }
            doc.push_str(&format!("\"k{i}\":{i}"));
        }
        doc.push_str(",\"k0\":999}");
        let flat = parse_flat(&doc).unwrap();
        let kk = KnownKey::new("k0");
        assert_eq!(
            flat.root().get_known(&flat, &kk).and_then(|v| v.as_i64()),
            Some(999)
        );
        assert_eq!(
            flat.root().get(&flat, "k39").and_then(|v| v.as_i64()),
            Some(39)
        );
        assert_eq!(flat.root().get(&flat, "missing"), None);
    }

    #[test]
    fn tape_and_flat_reject_depth_129_and_malformed() {
        let deep128 = alloc::format!("{}1{}", "[".repeat(128), "]".repeat(128));
        let deep129 = alloc::format!("{}1{}", "[".repeat(129), "]".repeat(129));
        assert!(parse_tape(&deep128).is_ok());
        assert!(parse_tape(&deep129).is_err());
        assert!(parse_flat(&deep128).is_ok());
        assert!(parse_flat(&deep129).is_err());

        for bad in ["", "   ", "{", "[1,]", "{\"a\":1,}", "12 34", "01", "1."] {
            assert!(parse_tape(bad).is_err(), "tape accepted {bad:?}");
            assert!(parse_flat(bad).is_err(), "flat accepted {bad:?}");
        }
    }

    #[test]
    fn tape_get_and_array_iter() {
        let doc = r#"{"arr":[10,{"x":20},30],"dup":"first","dup":"second"}"#;
        let tape = parse_tape(doc).unwrap();
        let root = tape.root();
        assert_eq!(root.get("dup").and_then(|v| v.as_str()), Some("second"));
        assert_eq!(
            root.get_first("dup").and_then(|v| v.as_str()),
            Some("first")
        );
        let arr = root.get("arr").unwrap();
        assert_eq!(arr.len(), 3);
        assert_eq!(
            arr.get_index(1).unwrap().get("x").unwrap().as_i64(),
            Some(20)
        );
        assert_eq!(arr.get_index(2).unwrap().as_i64(), Some(30));
    }

    #[test]
    fn tape_serialization_escapes_long_strings_numbers_and_subtrees() {
        let long_a = "x".repeat(70);
        let long_b = "y".repeat(70);
        let doc = format!(
            concat!(
                r#"{{"empty":"","clean":"hello","ctrl":"a\nb\rc\td\"e\\f\b\f\u0001","#,
                r#""long_esc":"{}\"mid{}\nend","long_clean":"{}","#,
                r#""ints":[0,-1,42,-9223372036854775808,18446744073709551615],"#,
                r#""floats":[0.0,-0.0,1.25,-123.5,1e-5,1e20],"#,
                r#""pairs":[[1.5,2.5],[-3.5,4.5]],"empty_arr":[],"empty_obj":{{}}}}"#
            ),
            long_a, long_b, long_a
        );
        let tape = match parse_tape(&doc) {
            Ok(t) => t,
            Err(e) => panic!("parse_tape failed: {e:?}\ndoc={doc}"),
        };
        let root = tape.root();
        let s1 = root.to_json_string();
        let mut buf = Vec::new();
        root.to_json_into(&mut buf);
        assert_eq!(s1.as_bytes(), buf.as_slice());

        // Semantic parity against Arena `parse` + `to_string`.
        let arena_orig = crate::parse(&doc).unwrap();
        let arena_ser = crate::parse(&s1).unwrap();
        assert_eq!(
            crate::to_string(arena_ser.root(), &arena_ser),
            crate::to_string(arena_orig.root(), &arena_orig)
        );

        // Subtree serialization via `get` and `get_index`.
        let sub_json = root
            .get("pairs")
            .unwrap()
            .get_index(1)
            .unwrap()
            .to_json_string();
        assert_eq!(sub_json, "[-3.5,4.5]");
        assert_eq!(root.get("empty_arr").unwrap().to_json_string(), "[]");
        assert_eq!(root.get("empty_obj").unwrap().to_json_string(), "{}");
        assert_eq!(
            root.get("ints").unwrap().get_index(0).unwrap().as_i64(),
            Some(0)
        );
        assert_eq!(
            root.get("ints").unwrap().get_index(4).unwrap().as_u64(),
            Some(u64::MAX)
        );

        // Long (>64B) strings with first escape inside and past the first 64B chunk.
        for esc_off in [0usize, 5, 63, 64, 65, 129] {
            let mut s = String::new();
            s.push_str(&"a".repeat(esc_off));
            s.push('\n');
            s.push_str(&"b".repeat(140usize.saturating_sub(esc_off)));
            let wrapped = format!(
                r#"{{"s":{}}}"#,
                crate::to_string(
                    crate::parse(&format!(r#""{}""#, s.replace('\n', "\\n")))
                        .unwrap()
                        .root(),
                    &crate::parse(&format!(r#""{}""#, s.replace('\n', "\\n"))).unwrap(),
                )
            );
            let t = parse_tape(&wrapped).unwrap();
            let serialized = t.root().to_json_string();
            let mut v = Vec::new();
            t.root().to_json_into(&mut v);
            assert_eq!(serialized.as_bytes(), v.as_slice(), "esc_off={esc_off}");
            let reparsed = parse_tape(&serialized).unwrap();
            assert_eq!(
                reparsed.root().get("s").and_then(|x| x.as_str()),
                Some(s.as_str()),
                "esc_off={esc_off}"
            );
            let arena_r = crate::parse(&wrapped).unwrap();
            assert_eq!(
                crate::to_string(arena_r.root(), &arena_r),
                wrapped,
                "arena esc_off={esc_off}"
            );
        }
    }

    #[test]
    fn tape_pointer_uses_last_wins_on_duplicate_keys() {
        let doc = r#"{"dup":"first","other":1,"dup":"second"}"#;
        let t = parse_tape(doc).unwrap();
        assert_eq!(
            t.root().get_first("dup").and_then(|v| v.as_str()),
            Some("first")
        );
        assert_eq!(t.root().get("dup").and_then(|v| v.as_str()), Some("second"));
        assert_eq!(t.at_pointer("/dup").unwrap().as_str(), Some("second"));
        assert_eq!(
            t.root().at_pointer("/dup").unwrap().as_str(),
            Some("second")
        );
    }
}
