// SPDX-License-Identifier: Apache-2.0

//! Flat [`Tape`] (borrowed zero-copy, 8-byte words) and [`FlatArena`] (owned SOA DOM) parsers (`#![no_std]` + `alloc`).
//!
//! ```rust
//! use jtanukison::{parse_tape, parse_tape_into, JsonParseError, ParserScratch, Tape};
//!
//! let tape = parse_tape(r#"{"a":1,"b":"ok"}"#)?;
//! assert_eq!(tape.root().get("a").and_then(|v| v.as_i64()), Some(1));
//! assert_eq!(tape.root().to_json_string(), r#"{"a":1,"b":"ok"}"#);
//!
//! let mut scratch = ParserScratch::with_capacity(64);
//! let mut tape = Tape::new();
//! parse_tape_into(r#"[10,20]"#, &mut scratch, &mut tape)?;
//! assert_eq!(tape.root().get_index(1).and_then(|v| v.as_i64()), Some(20));
//! # Ok::<(), JsonParseError>(())
//! ```
use crate::index_parser::{
    ParserScratch, decode_simple_escape, decode_unicode_escape, error_at, error_at_static,
    find_ctrl_swar, stage1_scan_tokens,
};
use crate::intern::{KnownKey, StringIndex, hash_bytes};
use crate::json_scan::{self, CompactIndex};
use crate::numparse::parse_number_into_tape_bounded;
use crate::parser::JsonParseError;
use crate::value::{Number, write_escaped};
use alloc::{format, string::String, vec::Vec};
use core::{fmt, mem::MaybeUninit, str};
const MAX_DEPTH: usize = 128;
#[inline(never)]
unsafe fn unescape_span(
    bytes: &[u8],
    cs: usize,
    close: usize,
    out: &mut Vec<u8>,
    bs_ptr: &mut *const u32,
    next_bs: &mut usize,
) -> Result<(), JsonParseError> {
    let (mut bp, mut nb, mut chunk_start) = (*bs_ptr, *next_bs, cs);
    let mut pos = nb;
    out.reserve(close - cs);
    loop {
        if pos > chunk_start {
            out.extend_from_slice(unsafe { bytes.get_unchecked(chunk_start..pos) });
        }
        if pos + 1 >= close {
            return Err(error_at_static(bytes, pos, "Unterminated escape"));
        }
        let esc = unsafe { *bytes.get_unchecked(pos + 1) };
        if let Some(mapped) = decode_simple_escape(esc) {
            out.push(mapped);
            pos += 2;
        } else if esc == b'u' {
            let (ch, next_pos) = decode_unicode_escape(bytes, pos + 2, close)
                .map_err(|(off, m)| error_at_static(bytes, off, m))?;
            out.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
            pos = next_pos;
        } else {
            return Err(error_at_static(bytes, pos, "Invalid escape sequence"));
        }
        chunk_start = pos;
        unsafe {
            loop {
                bp = bp.add(1);
                nb = *bp as usize;
                if nb >= pos {
                    break;
                }
            }
        }
        if nb >= close {
            break;
        }
        pos = nb;
    }
    if close > chunk_start {
        out.extend_from_slice(unsafe { bytes.get_unchecked(chunk_start..close) });
    }
    (*bs_ptr, *next_bs) = (bp, nb);
    Ok(())
}
#[inline(always)]
unsafe fn decode_span_into<const CLEAN: bool, const HAS_CTRL: bool>(
    bytes: &[u8],
    open: usize,
    close: usize,
    out: &mut Vec<u8>,
    bs_ptr: &mut *const u32,
    next_bs: &mut usize,
) -> Result<Option<(u32, u32)>, JsonParseError> {
    let cs = open + 1;
    if HAS_CTRL && let Some(rel) = find_ctrl_swar(&bytes[cs..close]) {
        return Err(error_at_static(
            bytes,
            cs + rel,
            "Unescaped control character in string",
        ));
    }
    if !CLEAN {
        while *next_bs < cs {
            unsafe {
                *bs_ptr = (*bs_ptr).add(1);
                *next_bs = *(*bs_ptr) as usize;
            }
        }
        if *next_bs < close {
            let start = out.len() as u32;
            unsafe { unescape_span(bytes, cs, close, out, bs_ptr, next_bs)? };
            return Ok(Some((start, (out.len() as u32) - start)));
        }
    }
    Ok(None)
}
#[inline(always)]
pub(crate) fn closing_quote_from_next(
    bytes: &[u8],
    open: usize,
    next_pos: usize,
) -> Result<usize, JsonParseError> {
    let mut k = next_pos;
    if k < bytes.len() && unsafe { *bytes.get_unchecked(k) } == b'"' {
        return Ok(k);
    }
    while k > open + 1 {
        k -= 1;
        if unsafe { *bytes.get_unchecked(k) } == b'"' {
            return Ok(k);
        }
    }
    Err(error_at_static(bytes, open, "Unterminated string"))
}
#[inline(always)]
fn check_literal(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    expected: &[u8],
) -> Result<(), JsonParseError> {
    let n = expected.len();
    if end_bound - pos >= n
        && unsafe { bytes.get_unchecked(pos..pos + n) == expected }
        && (end_bound - pos == n
            || bytes[pos + n..end_bound]
                .iter()
                .all(|&b| json_scan::is_whitespace(b)))
    {
        return Ok(());
    }
    Err(error_at(
        bytes,
        pos,
        format!(
            "Expected '{}'",
            core::str::from_utf8(expected).unwrap_or("?")
        ),
    ))
}
#[cold]
#[inline(never)]
fn unexpected_char_error(bytes: &[u8], pos: usize, b: u8) -> JsonParseError {
    error_at(bytes, pos, format!("Unexpected character '{}'", b as char))
}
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
const fn container_spec(is_obj: bool) -> (u8, u64) {
    if is_obj {
        (b'}', TAG_OBJECT)
    } else {
        (b']', TAG_ARRAY)
    }
}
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
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TapeNode {
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    StrBorrowed { start: u32, len: u32 },
    StrOwned { start: u32, len: u32 },
    Object { end: u32, count: u32 },
    Array { end: u32, count: u32 },
}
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
    crate::impl_methods!(
        pub fn new() -> Self => Self::with_capacity(0, 0);
        pub fn len(&self) -> usize => self.words.len();
        pub fn is_empty(&self) -> bool => self.words.is_empty();
        pub fn raw_words(&self) -> &[u64] => &self.words;
        pub fn try_root(&self) -> Option<TapeValue<'_, 'a>> => (!self.words.is_empty()).then_some(TapeValue { tape: self, idx: 0 });
    );
    pub fn with_capacity(words: usize, string_bytes: usize) -> Self {
        Self {
            input: "",
            words: Vec::with_capacity(words),
            string_buf: Vec::with_capacity(string_bytes),
        }
    }
    pub fn clear(&mut self) {
        self.input = "";
        self.words.clear();
        self.string_buf.clear();
    }
    pub fn reset<'b>(mut self) -> Tape<'b> {
        self.clear();
        unsafe { core::mem::transmute::<Tape<'a>, Tape<'b>>(self) }
    }
    pub fn root(&self) -> TapeValue<'_, 'a> {
        debug_assert!(!self.words.is_empty());
        TapeValue { tape: self, idx: 0 }
    }
    #[inline(always)]
    fn unpack_str_span(&self, idx: usize, w: u64, is_long: bool) -> (u32, u32) {
        if is_long {
            let w2 = self.words[idx + 1];
            (w2 as u32, (w2 >> 32) as u32)
        } else {
            (w as u32, ((w >> 32) & LEN28_MASK) as u32)
        }
    }
    #[inline(always)]
    fn decode_node(&self, idx: usize) -> TapeNode {
        let (w, w2) = (
            self.words[idx],
            self.words.get(idx + 1).copied().unwrap_or(0),
        );
        let (hi, lo) = (((w >> 32) & LEN28_MASK) as u32, w as u32);
        let (ls, ll) = (w2 as u32, (w2 >> 32) as u32);
        match w >> 60 {
            TAG_FALSE => TapeNode::Bool(false),
            TAG_TRUE => TapeNode::Bool(true),
            TAG_I64_INLINE => TapeNode::I64(((w as i64) << 4) >> 4),
            TAG_STR_BORROWED => TapeNode::StrBorrowed { start: lo, len: hi },
            TAG_STR_OWNED => TapeNode::StrOwned { start: lo, len: hi },
            TAG_OBJECT => TapeNode::Object { end: lo, count: hi },
            TAG_ARRAY => TapeNode::Array { end: lo, count: hi },
            TAG_I64_EXT => TapeNode::I64(w2 as i64),
            TAG_U64_EXT => TapeNode::U64(w2),
            TAG_F64 => TapeNode::F64(f64::from_bits(w2)),
            TAG_STR_BORROWED_LONG => TapeNode::StrBorrowed { start: ls, len: ll },
            TAG_STR_OWNED_LONG => TapeNode::StrOwned { start: ls, len: ll },
            _ => TapeNode::Null,
        }
    }
    #[inline(always)]
    fn next_idx_at(&self, idx: usize) -> usize {
        unsafe { self.next_idx_at_unchecked(idx) }
    }
    #[inline(always)]
    pub(crate) unsafe fn next_idx_at_unchecked(&self, idx: usize) -> usize {
        let w = unsafe { *self.words.get_unchecked(idx) };
        if (w >> 61) == 3 {
            (w as u32) as usize
        } else {
            idx + 1 + ((w >> 63) as usize)
        }
    }
    #[inline(always)]
    pub(crate) fn resolve_str_at(&self, idx: usize) -> Option<(&str, usize)> {
        let w = self.words[idx];
        let (borrowed, is_long) = match w >> 60 {
            TAG_STR_BORROWED => (true, false),
            TAG_STR_OWNED => (false, false),
            TAG_STR_BORROWED_LONG => (true, true),
            TAG_STR_OWNED_LONG => (false, true),
            _ => return None,
        };
        let (s, n) = self.unpack_str_span(idx, w, is_long);
        let buf = if borrowed {
            self.input.as_bytes()
        } else {
            &self.string_buf[..]
        };
        Some((
            unsafe { str::from_utf8_unchecked(&buf[s as usize..s as usize + n as usize]) },
            idx + 1 + usize::from(is_long),
        ))
    }
}
#[derive(Clone, Copy)]
pub struct TapeValue<'t, 'a> {
    pub(crate) tape: &'t Tape<'a>,
    pub(crate) idx: usize,
}
macro_rules! tape_is_fn {
    ($($fn_name:ident => $($tag:ident)|+),* $(,)?) => {$(
        #[inline(always)] pub fn $fn_name(&self) -> bool { matches!(self.tape.words[self.idx] >> 60, $($tag)|+) }
    )*};
}
macro_rules! impl_num_accessors {
    ($($args:tt)*) => {
        crate::impl_methods!(
            pub fn as_i64(&self) -> Option<i64> => self.as_number().and_then(|n| n.as_i64());
            pub fn as_u64(&self) -> Option<u64> => self.as_number().and_then(|n| n.as_u64());
            pub fn as_f64(&self) -> Option<f64> => self.as_number().map(|n| n.as_f64());
        );
    };
}
impl<'t, 'a> TapeValue<'t, 'a> {
    crate::impl_methods!(
        #[inline(always)] pub fn node(&self) -> TapeNode => self.tape.decode_node(self.idx);
        #[inline(always)] pub fn next_idx(&self) -> usize => self.tape.next_idx_at(self.idx);
        #[inline(always)] pub fn as_str(&self) -> Option<&'t str> => self.tape.resolve_str_at(self.idx).map(|(s, _)| s);
        #[inline(always)] pub fn is_empty(&self) -> bool => self.len() == 0;
        pub fn get(&self, key: &str) -> Option<TapeValue<'t, 'a>> => self.find_key::<false>(key);
        pub fn get_first(&self, key: &str) -> Option<TapeValue<'t, 'a>> => self.find_key::<true>(key);
        pub fn to_json_string(&self) -> String => crate::serialize::serialize_tape_string(self.tape, self.idx);
        pub fn to_json_into(&self, out: &mut Vec<u8>) => crate::serialize::serialize_tape_into(self.tape, self.idx, out);
    );
    tape_is_fn!(
        is_null => TAG_NULL, is_bool => TAG_FALSE | TAG_TRUE,
        is_number => TAG_I64_INLINE | TAG_I64_EXT | TAG_U64_EXT | TAG_F64,
        is_string => TAG_STR_BORROWED | TAG_STR_OWNED | TAG_STR_BORROWED_LONG | TAG_STR_OWNED_LONG,
        is_array => TAG_ARRAY, is_object => TAG_OBJECT,
    );
    #[inline(always)]
    pub fn as_bool(&self) -> Option<bool> {
        match self.tape.words[self.idx] >> 60 {
            TAG_FALSE => Some(false),
            TAG_TRUE => Some(true),
            _ => None,
        }
    }
    #[inline(always)]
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
    impl_num_accessors!();
    #[inline(always)]
    pub fn len(&self) -> usize {
        let w = self.tape.words[self.idx];
        if matches!(w >> 60, TAG_OBJECT | TAG_ARRAY) {
            ((w >> 32) & LEN28_MASK) as usize
        } else {
            0
        }
    }
    fn find_key<const FIRST: bool>(&self, key: &str) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_OBJECT {
            return None;
        }
        let (end, words, input_bytes, target) = (
            (w & 0xFFFF_FFFF) as usize,
            self.tape.words.as_slice(),
            self.tape.input.as_bytes(),
            key.as_bytes(),
        );
        let expected_hi = if target.len() <= LEN28_MASK as usize {
            (TAG_STR_BORROWED << 28) | (target.len() as u64)
        } else {
            u64::MAX
        };
        let (mut cur, mut found) = (self.idx + 1, None);
        while cur < end {
            let kw = unsafe { *words.get_unchecked(cur) };
            let hi = kw >> 32;
            let (matched, val_idx) = if hi == expected_hi {
                let s = (kw as u32) as usize;
                (
                    unsafe { input_bytes.get_unchecked(s..s + target.len()) } == target,
                    cur + 1,
                )
            } else if (hi >> 28) == TAG_STR_BORROWED {
                (false, cur + 1)
            } else {
                let (k, vi) = self.tape.resolve_str_at(cur)?;
                (k == key, vi)
            };
            if matched {
                if FIRST {
                    return Some(TapeValue {
                        tape: self.tape,
                        idx: val_idx,
                    });
                }
                found = Some(val_idx);
            }
            cur = unsafe { self.tape.next_idx_at_unchecked(val_idx) };
        }
        found.map(|idx| TapeValue {
            tape: self.tape,
            idx,
        })
    }
    pub fn get_index(&self, index: usize) -> Option<TapeValue<'t, 'a>> {
        let w = self.tape.words[self.idx];
        if (w >> 60) != TAG_ARRAY || index >= ((w >> 32) & LEN28_MASK) as usize {
            return None;
        }
        let (mut cur, mut rem) = (self.idx + 1, index);
        while rem > 0 {
            cur = unsafe { self.tape.next_idx_at_unchecked(cur) };
            rem -= 1;
        }
        Some(TapeValue {
            tape: self.tape,
            idx: cur,
        })
    }
    fn container_range(&self, tag: u64) -> (usize, usize) {
        let w = self.tape.words[self.idx];
        if (w >> 60) == tag {
            (self.idx + 1, (w & 0xFFFF_FFFF) as usize)
        } else {
            (0, 0)
        }
    }
    pub fn array_iter(&self) -> TapeArrayIter<'t, 'a> {
        let (cur, end) = self.container_range(TAG_ARRAY);
        TapeArrayIter {
            tape: self.tape,
            cur,
            end,
        }
    }
    pub fn object_iter(&self) -> TapeObjectIter<'t, 'a> {
        let (cur, end) = self.container_range(TAG_OBJECT);
        TapeObjectIter {
            tape: self.tape,
            cur,
            end,
        }
    }
}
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
        self.cur = self.tape.next_idx_at(val_idx);
        Some((
            key,
            TapeValue {
                tape: self.tape,
                idx: val_idx,
            },
        ))
    }
}
pub fn parse_tape<'a>(input: &'a str) -> Result<Tape<'a>, JsonParseError> {
    let (mut scratch, mut tape) = (
        ParserScratch::with_capacity(input.len()),
        Tape::with_capacity(input.len() / 6, 64),
    );
    parse_tape_into(input, &mut scratch, &mut tape)?;
    Ok(tape)
}
macro_rules! dispatch_tape_fn {
    ($fn_name:ident, $bytes:expr, $index:expr, $tape:expr) => {{
        let clean = !$index.has_ctrl_error && !$index.has_backslash;
        let short_doc = $bytes.len() <= LEN28_MASK as usize;
        match (clean, $index.has_ctrl_error, short_doc) {
            (true, _, true) => unsafe { $fn_name::<true, false, true>($bytes, $index, $tape) },
            (false, false, true) => unsafe {
                $fn_name::<false, false, true>($bytes, $index, $tape)
            },
            (false, true, true) => unsafe { $fn_name::<false, true, true>($bytes, $index, $tape) },
            (true, _, false) => unsafe { $fn_name::<true, false, false>($bytes, $index, $tape) },
            (false, false, false) => unsafe {
                $fn_name::<false, false, false>($bytes, $index, $tape)
            },
            (false, true, false) => unsafe {
                $fn_name::<false, true, false>($bytes, $index, $tape)
            },
        }
    }};
}
pub fn parse_tape_into<'a>(
    input: &'a str,
    scratch: &mut ParserScratch,
    tape: &mut Tape<'a>,
) -> Result<(), JsonParseError> {
    let bytes = stage1_scan_tokens(input, scratch)?;
    tape.clear();
    tape.input = input;
    tape.words
        .reserve(scratch.index.tokens.len().saturating_add(32));
    #[cfg(target_arch = "x86_64")]
    let res = if crate::detect::bmi2_popcnt() {
        dispatch_tape_fn!(parse_tape_bmi2, bytes, &scratch.index, tape)
    } else {
        dispatch_tape_fn!(parse_tape_generic, bytes, &scratch.index, tape)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let res = dispatch_tape_fn!(parse_tape_generic, bytes, &scratch.index, tape);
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
unsafe fn write_str_span<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    open: usize,
    close: usize,
    wp: *mut u64,
    string_buf: &mut Vec<u8>,
    bs_ptr: &mut *const u32,
    next_bs: &mut usize,
) -> Result<*mut u64, JsonParseError> {
    if let Some((start, len)) = unsafe {
        decode_span_into::<CLEAN, HAS_CTRL>(bytes, open, close, string_buf, bs_ptr, next_bs)?
    } {
        Ok(unsafe {
            write_str_words::<SHORT_DOC>(wp, TAG_STR_OWNED, TAG_STR_OWNED_LONG, start, len)
        })
    } else {
        Ok(unsafe {
            write_str_words::<SHORT_DOC>(
                wp,
                TAG_STR_BORROWED,
                TAG_STR_BORROWED_LONG,
                (open + 1) as u32,
                (close - (open + 1)) as u32,
            )
        })
    }
}
#[inline(always)]
unsafe fn finish_tape_root(
    bytes: &[u8],
    tok_ptr: *const u32,
    tok_end: *const u32,
    wp: *mut u64,
    words_base: *mut u64,
    words: &mut Vec<u64>,
) -> Result<(), JsonParseError> {
    if tok_ptr < tok_end {
        return Err(error_at_static(
            bytes,
            unsafe { *tok_ptr as usize },
            "Unexpected content after JSON value",
        ));
    }
    unsafe { words.set_len(wp.offset_from(words_base) as usize) };
    Ok(())
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn parse_tape_primitive<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    b: u8,
    pos: usize,
    bytes: &[u8],
    tok_ptr: &mut *const u32,
    wp: &mut *mut u64,
    string_buf: &mut Vec<u8>,
    bs_ptr: &mut *const u32,
    next_bs: &mut usize,
) -> Result<(), JsonParseError> {
    let next_tok = unsafe {
        *tok_ptr = (*tok_ptr).add(1);
        *(*tok_ptr) as usize
    };
    if b == b'"' {
        let close = closing_quote_from_next(bytes, pos, next_tok)?;
        *wp = unsafe {
            write_str_span::<CLEAN, HAS_CTRL, SHORT_DOC>(
                bytes, pos, close, *wp, string_buf, bs_ptr, next_bs,
            )?
        };
    } else if (b.wrapping_sub(b'0') <= 9) | (b == b'-') {
        *wp = unsafe { parse_number_into_tape_bounded(bytes, pos, next_tok, *wp) }
            .map_err(|e| error_at_static(bytes, pos, e))?;
    } else if let Some((lit, tag)) = match b {
        b't' => Some((&b"true"[..], TAG_TRUE)),
        b'n' => Some((&b"null"[..], TAG_NULL)),
        b'f' => Some((&b"false"[..], TAG_FALSE)),
        _ => None,
    } {
        check_literal(bytes, pos, next_tok, lit)?;
        unsafe {
            (*wp).write(tag << 60);
            *wp = (*wp).add(1);
        }
    } else {
        return Err(unexpected_char_error(bytes, pos, b));
    }
    Ok(())
}
#[inline(always)]
unsafe fn parse_tape_core<const CLEAN: bool, const HAS_CTRL: bool, const SHORT_DOC: bool>(
    bytes: &[u8],
    index: &CompactIndex,
    tape: &mut Tape<'_>,
) -> Result<(), JsonParseError> {
    let tokens = index.tokens.as_slice();
    let (bytes_len, mut tok_ptr, tok_end, bytes_ptr, words_base) = (
        bytes.len(),
        tokens.as_ptr(),
        unsafe { tokens.as_ptr().add(tokens.len()) },
        bytes.as_ptr(),
        tape.words.as_mut_ptr(),
    );
    let mut wp = words_base;
    let mut bs_ptr = if !CLEAN {
        index.bs_positions.as_ptr()
    } else {
        core::ptr::null()
    };
    let mut next_bs = if !CLEAN && !index.bs_positions.is_empty() {
        unsafe { *bs_ptr as usize }
    } else {
        usize::MAX
    };
    let (root_pos, root_b) = (unsafe { *tok_ptr as usize }, unsafe {
        *bytes_ptr.add(*tok_ptr as usize)
    });
    let (mut in_object, mut cur_node_idx, mut cur_count, mut depth) =
        (root_b == b'{', 0u32, 0u32, 1usize);
    if matches!(root_b, b'{' | b'[') {
        let (close_ch, tag) = container_spec(in_object);
        tok_ptr = unsafe { tok_ptr.add(1) };
        if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == close_ch {
            tok_ptr = unsafe { tok_ptr.add(1) };
            unsafe {
                wp.write(encode_container_word(tag, 1, 0));
                wp = wp.add(1);
                return finish_tape_root(bytes, tok_ptr, tok_end, wp, words_base, &mut tape.words);
            }
        }
        wp = unsafe { wp.add(1) };
    } else {
        unsafe {
            parse_tape_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                root_b,
                root_pos,
                bytes,
                &mut tok_ptr,
                &mut wp,
                &mut tape.string_buf,
                &mut bs_ptr,
                &mut next_bs,
            )?;
            return finish_tape_root(bytes, tok_ptr, tok_end, wp, words_base, &mut tape.words);
        }
    }
    let container_msgs = |is_obj| {
        if is_obj {
            (
                "Unterminated object",
                "Object exceeds maximum 2^28 entries",
                "Expected ',' or '}'",
            )
        } else {
            (
                "Unterminated array",
                "Array exceeds maximum 2^28 elements",
                "Expected ',' or ']'",
            )
        }
    };
    let mut stack: [MaybeUninit<u64>; MAX_DEPTH] = [const { MaybeUninit::uninit() }; MAX_DEPTH];
    macro_rules! close_container_or_err {
        ($is_obj:expr, $on_comma:expr, $on_close:expr) => {{
            let (close_ch, tag) = container_spec($is_obj);
            let (unterm, limit_msg, exp_msg) = container_msgs($is_obj);
            if tok_ptr >= tok_end {
                return Err(error_at_static(bytes, bytes_len, unterm));
            }
            let sep_pos = unsafe { *tok_ptr as usize };
            let sep = unsafe { *bytes_ptr.add(sep_pos) };
            if sep == b',' {
                tok_ptr = unsafe { tok_ptr.add(1) };
                $on_comma
            } else if sep == close_ch {
                if cur_count > LEN28_MASK as u32 {
                    return Err(error_at_static(bytes, sep_pos, limit_msg));
                }
                tok_ptr = unsafe { tok_ptr.add(1) };
                unsafe {
                    words_base
                        .add(cur_node_idx as usize)
                        .write(encode_container_word(
                            tag,
                            wp.offset_from(words_base) as u32,
                            cur_count,
                        ))
                };
                $on_close
            } else {
                return Err(error_at_static(bytes, sep_pos, exp_msg));
            }
        }};
    }
    'mode: loop {
        loop {
            if in_object {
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
            }
            if tok_ptr >= tok_end {
                return Err(error_at_static(bytes, bytes_len, "Unexpected end of input"));
            }
            let pos = unsafe { *tok_ptr as usize };
            let b = unsafe { *bytes_ptr.add(pos) };
            if matches!(b, b'{' | b'[') {
                if depth >= MAX_DEPTH {
                    return Err(error_at_static(bytes, pos, "Nesting too deep"));
                }
                let child_obj = b == b'{';
                let (close_ch, tag) = container_spec(child_obj);
                tok_ptr = unsafe { tok_ptr.add(1) };
                if tok_ptr < tok_end && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == close_ch {
                    tok_ptr = unsafe { tok_ptr.add(1) };
                    unsafe {
                        wp.write(encode_container_word(
                            tag,
                            (wp.offset_from(words_base) as u32) + 1,
                            0,
                        ));
                        wp = wp.add(1);
                    }
                } else {
                    unsafe {
                        stack.get_unchecked_mut(depth - 1).write(
                            ((in_object as u64) << 63)
                                | ((cur_count as u64) << 32)
                                | (cur_node_idx as u64),
                        )
                    };
                    (cur_node_idx, cur_count, depth, wp, in_object) = (
                        unsafe { wp.offset_from(words_base) as u32 },
                        0,
                        depth + 1,
                        unsafe { wp.add(1) },
                        child_obj,
                    );
                    continue;
                }
            } else {
                unsafe {
                    parse_tape_primitive::<CLEAN, HAS_CTRL, SHORT_DOC>(
                        b,
                        pos,
                        bytes,
                        &mut tok_ptr,
                        &mut wp,
                        &mut tape.string_buf,
                        &mut bs_ptr,
                        &mut next_bs,
                    )?
                };
            }
            cur_count += 1;
            let act = close_container_or_err!(in_object, 0u8, {
                if !in_object && depth > 1 {
                    let packed = unsafe { stack.get_unchecked(depth - 2).assume_init() };
                    if (packed as i64) >= 0
                        && tok_ptr < tok_end
                        && unsafe { *bytes_ptr.add(*tok_ptr as usize) } == b','
                    {
                        depth -= 1;
                        cur_node_idx = packed as u32;
                        cur_count = (((packed >> 32) as u32) & 0x7FFF_FFFF) + 1;
                        tok_ptr = unsafe { tok_ptr.add(1) };
                        0u8
                    } else {
                        1u8
                    }
                } else {
                    1u8
                }
            });
            if act == 1 {
                break;
            }
        }
        loop {
            depth -= 1;
            if depth == 0 {
                break 'mode;
            }
            let packed = unsafe { stack.get_unchecked(depth - 1).assume_init() };
            (cur_node_idx, cur_count, in_object) = (
                packed as u32,
                (((packed >> 32) as u32) & 0x7FFF_FFFF) + 1,
                (packed as i64) < 0,
            );
            close_container_or_err!(in_object, continue 'mode, continue);
        }
    }
    unsafe { finish_tape_root(bytes, tok_ptr, tok_end, wp, words_base, &mut tape.words) }
}
/// A `Copy` value handle inside a [`FlatArena`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum FlatValue {
    #[default]
    Null,
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    String(u32),
    Array(u32),
    Object(u32),
}
/// Owned, lifetime-free flat SOA JSON DOM.
#[derive(Clone, Debug, Default)]
pub struct FlatArena {
    string_bytes: Vec<u8>,
    string_spans: Vec<(u32, u32)>,
    key_index: StringIndex,
    entry_keys: Vec<u32>,
    entry_vals: Vec<FlatValue>,
    objects: Vec<(u32, u32)>,
    array_elems: Vec<FlatValue>,
    arrays: Vec<(u32, u32)>,
    root: FlatValue,
    tmp_keys: Vec<u32>,
    tmp_vals: Vec<FlatValue>,
    tmp_elems: Vec<FlatValue>,
    tmp_dedup: Vec<u32>,
}
impl FlatArena {
    crate::impl_methods!(
        pub fn new() -> Self => Self::default();
        pub fn clear(&mut self) => self.clear_vecs(8);
        #[inline] pub fn root(&self) -> FlatValue => self.root;
        #[inline] pub fn string_count(&self) -> usize => self.string_spans.len();
        #[inline] pub fn intern_str(&mut self, s: &str) -> u32 => self.intern_key_bytes(s.as_bytes());
        #[inline] pub fn object_get(&self, obj_idx: u32, key: &str) -> Option<FlatValue> => self.object_get_hash(obj_idx, hash_bytes(key.as_bytes()), key.as_bytes());
        #[inline] pub fn object_get_known(&self, obj_idx: u32, key: &KnownKey<'_>) -> Option<FlatValue> => self.object_get_hash(obj_idx, key.hash(), key.as_str().as_bytes());
    );
    fn clear_vecs(&mut self, key_cap: usize) {
        self.string_bytes.clear();
        self.string_spans.clear();
        self.key_index.reset_with_cap(key_cap);
        self.entry_keys.clear();
        self.entry_vals.clear();
        self.objects.clear();
        self.array_elems.clear();
        self.arrays.clear();
        self.root = FlatValue::Null;
        self.tmp_keys.clear();
        self.tmp_vals.clear();
        self.tmp_elems.clear();
        self.tmp_dedup.clear();
    }
    #[inline]
    fn prepare_for_tokens(&mut self, n_tokens: usize, bytes_len: usize) {
        self.clear_vecs((n_tokens / 10).clamp(8, 2048));
        self.string_bytes.reserve(bytes_len / 2);
        self.string_spans.reserve(n_tokens / 4);
        self.entry_keys.reserve(n_tokens / 3);
        self.entry_vals.reserve(n_tokens / 3);
        self.array_elems.reserve(n_tokens / 4);
    }
    #[inline(always)]
    pub fn get_string(&self, idx: u32) -> &str {
        let (s, l) = self.string_spans[idx as usize];
        unsafe { str::from_utf8_unchecked(&self.string_bytes[s as usize..s as usize + l as usize]) }
    }
    #[inline(always)]
    pub fn get_array(&self, idx: u32) -> &[FlatValue] {
        let (s, l) = self.arrays[idx as usize];
        &self.array_elems[s as usize..s as usize + l as usize]
    }
    #[inline(always)]
    fn push_raw_str(&mut self, raw: &[u8]) -> u32 {
        let (idx, start) = (
            self.string_spans.len() as u32,
            self.string_bytes.len() as u32,
        );
        self.string_bytes.extend_from_slice(raw);
        self.string_spans.push((start, raw.len() as u32));
        idx
    }
    #[inline(always)]
    fn lookup_key_hash(&self, hash: u64, key: &[u8]) -> Option<usize> {
        let (spans, sb) = (&self.string_spans, &self.string_bytes);
        self.key_index.lookup_with(hash, key, |i| {
            let (s, l) = spans[i];
            &sb[s as usize..s as usize + l as usize]
        })
    }
    #[inline(always)]
    fn intern_key_bytes(&mut self, key: &[u8]) -> u32 {
        let hash = hash_bytes(key);
        if let Some(idx) = self.lookup_key_hash(hash, key) {
            return idx as u32;
        }
        let idx = self.push_raw_str(key);
        self.key_index.insert(hash, idx as usize);
        idx
    }
    #[inline]
    fn object_get_hash(&self, obj_idx: u32, hash: u64, key: &[u8]) -> Option<FlatValue> {
        let key_idx = self.lookup_key_hash(hash, key)? as u32;
        let (s, l) = self.objects[obj_idx as usize];
        self.entry_keys[s as usize..s as usize + l as usize]
            .iter()
            .position(|&k| k == key_idx)
            .map(|p| self.entry_vals[s as usize + p])
    }
    #[inline]
    pub fn object_iter(&self, obj_idx: u32) -> impl Iterator<Item = (&str, FlatValue)> + '_ {
        let (s, l) = self.objects[obj_idx as usize];
        let (s, e) = (s as usize, s as usize + l as usize);
        self.entry_keys[s..e]
            .iter()
            .zip(&self.entry_vals[s..e])
            .map(|(&k, &v)| (self.get_string(k), v))
    }
    fn finalize_object(&mut self, tmp_base: usize) -> FlatValue {
        let (raw_len, obj_idx, start) = (
            self.tmp_keys.len() - tmp_base,
            self.objects.len() as u32,
            self.entry_keys.len(),
        );
        let (mut bloom, mut out_n) = (0u64, 0usize);
        self.entry_keys.reserve(raw_len);
        self.entry_vals.reserve(raw_len);
        if raw_len > 64 {
            let cap = (raw_len * 2).next_power_of_two();
            self.tmp_dedup.clear();
            self.tmp_dedup.resize(cap, 0);
            let mask = cap - 1;
            for i in tmp_base..self.tmp_keys.len() {
                let (k, v) = (self.tmp_keys[i], self.tmp_vals[i]);
                let mut slot = ((k.wrapping_mul(0x9E37_79B9)) as usize) & mask;
                loop {
                    let cur = self.tmp_dedup[slot];
                    if cur == 0 {
                        self.tmp_dedup[slot] = (out_n + 1) as u32;
                        self.entry_keys.push(k);
                        self.entry_vals.push(v);
                        out_n += 1;
                        break;
                    }
                    let pos = (cur - 1) as usize;
                    if self.entry_keys[start + pos] == k {
                        self.entry_vals[start + pos] = v;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        } else {
            for i in tmp_base..self.tmp_keys.len() {
                let (k, v, bit) = (
                    self.tmp_keys[i],
                    self.tmp_vals[i],
                    1u64 << (self.tmp_keys[i] & 63),
                );
                if (bloom & bit) != 0
                    && let Some(pos) = self.entry_keys[start..start + out_n]
                        .iter()
                        .position(|&ek| ek == k)
                {
                    self.entry_vals[start + pos] = v;
                    continue;
                }
                bloom |= bit;
                self.entry_keys.push(k);
                self.entry_vals.push(v);
                out_n += 1;
            }
        }
        self.tmp_keys.truncate(tmp_base);
        self.tmp_vals.truncate(tmp_base);
        self.objects.push((start as u32, out_n as u32));
        FlatValue::Object(obj_idx)
    }
    fn finalize_array(&mut self, tmp_base: usize) -> FlatValue {
        let (arr_idx, start, len) = (
            self.arrays.len() as u32,
            self.array_elems.len() as u32,
            (self.tmp_elems.len() - tmp_base) as u32,
        );
        self.array_elems
            .extend_from_slice(&self.tmp_elems[tmp_base..]);
        self.tmp_elems.truncate(tmp_base);
        self.arrays.push((start, len));
        FlatValue::Array(arr_idx)
    }
}
macro_rules! flat_is_fn {
    ($($fn_name:ident => $pat:pat),* $(,)?) => {$(pub fn $fn_name(&self) -> bool { matches!(self, $pat) })*};
}
macro_rules! flat_match_fn {
    ($($fn_name:ident $(<$lt:lifetime>)? ($($arg:ident: $aty:ty),*) -> $ret:ty => $pat:pat => $out:expr),* $(,)?) => {$(
        pub fn $fn_name $(<$lt>)? (&self, $($arg: $aty),*) -> $ret { match *self { $pat => Some($out), _ => None } }
    )*};
}
impl FlatValue {
    flat_is_fn!(
        is_null => FlatValue::Null, is_bool => FlatValue::Bool(_),
        is_number => FlatValue::I64(_) | FlatValue::U64(_) | FlatValue::F64(_),
        is_string => FlatValue::String(_), is_array => FlatValue::Array(_), is_object => FlatValue::Object(_),
    );
    flat_match_fn!(
        as_bool() -> Option<bool> => FlatValue::Bool(b) => b,
        as_str<'a>(arena: &'a FlatArena) -> Option<&'a str> => FlatValue::String(i) => arena.get_string(i),
        as_array<'a>(arena: &'a FlatArena) -> Option<&'a [FlatValue]> => FlatValue::Array(i) => arena.get_array(i),
        get(arena: &FlatArena, key: &str) -> Option<FlatValue> => FlatValue::Object(i) => arena.object_get(i, key)?,
        get_known(arena: &FlatArena, key: &KnownKey<'_>) -> Option<FlatValue> => FlatValue::Object(i) => arena.object_get_known(i, key)?,
    );
    pub fn as_number(&self) -> Option<Number> {
        match *self {
            FlatValue::I64(n) => Some(Number::I64(n)),
            FlatValue::U64(n) => Some(Number::U64(n)),
            FlatValue::F64(n) => Some(Number::F64(n)),
            _ => None,
        }
    }
    impl_num_accessors!();
    crate::impl_methods!(
        pub fn get_index(&self, arena: &FlatArena, index: usize) -> Option<FlatValue> => self.as_array(arena).and_then(|s| s.get(index).copied());
        pub fn is_empty(&self, arena: &FlatArena) -> bool => self.len(arena) == 0;
    );
    pub fn len(&self, arena: &FlatArena) -> usize {
        match *self {
            FlatValue::Array(i) => arena.arrays[i as usize].1 as usize,
            FlatValue::Object(i) => arena.objects[i as usize].1 as usize,
            _ => 0,
        }
    }
}
impl fmt::Display for FlatArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_flat_value(self, self.root, f)
    }
}
fn write_flat_value(arena: &FlatArena, v: FlatValue, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let wq = |s: &str, f: &mut fmt::Formatter<'_>| {
        f.write_str("\"")?;
        write_escaped(f, s)?;
        f.write_str("\"")
    };
    match v {
        FlatValue::Null => f.write_str("null"),
        FlatValue::Bool(b) => f.write_str(if b { "true" } else { "false" }),
        FlatValue::I64(n) => write!(f, "{n}"),
        FlatValue::U64(n) => write!(f, "{n}"),
        FlatValue::F64(v) => write!(f, "{}", Number::F64(v)),
        FlatValue::String(idx) => wq(arena.get_string(idx), f),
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
                wq(k, f)?;
                f.write_str(":")?;
                write_flat_value(arena, val, f)?;
            }
            f.write_str("}")
        }
    }
}
pub(crate) fn with_scratch_tape<R>(
    input: &str,
    scratch: &mut ParserScratch,
    f: impl FnOnce(&Tape<'_>) -> R,
) -> Result<R, JsonParseError> {
    let mut tape = core::mem::take(&mut scratch.tape).reset();
    let res = parse_tape_into(input, scratch, &mut tape);
    let out = match res {
        Ok(()) => Ok(f(&tape)),
        Err(err) => Err(err),
    };
    scratch.tape = tape.reset();
    out
}
macro_rules! def_tape_walker {
    ($fn_name:ident, $Arena:ty, $Val:ty, $null:expr, $bool:expr, $i64:expr, $u64:expr, $f64:expr, $str:expr, $arr:expr, $obj:expr) => {
        #[inline]
        fn $fn_name(tape: &Tape<'_>, idx: usize, arena: &mut $Arena) -> ($Val, usize) {
            let w = unsafe { *tape.words.get_unchecked(idx) };
            match w >> 60 {
                $crate::tape::TAG_NULL => ($null, idx + 1),
                $crate::tape::TAG_FALSE => ($bool(false), idx + 1),
                $crate::tape::TAG_TRUE => ($bool(true), idx + 1),
                $crate::tape::TAG_I64_INLINE => ($i64(((w as i64) << 4) >> 4), idx + 1),
                $crate::tape::TAG_I64_EXT => ($i64(tape.words[idx + 1] as i64), idx + 2),
                $crate::tape::TAG_U64_EXT => ($u64(tape.words[idx + 1]), idx + 2),
                $crate::tape::TAG_F64 => ($f64(f64::from_bits(tape.words[idx + 1])), idx + 2),
                $crate::tape::TAG_ARRAY => {
                    let (end, len) = ((w as u32) as usize, ((w >> 32) & LEN28_MASK) as usize);
                    ($arr(arena, tape, idx + 1, end, len), end)
                }
                $crate::tape::TAG_OBJECT => {
                    let end = (w as u32) as usize;
                    ($obj(arena, tape, idx + 1, end), end)
                }
                _ => {
                    let (s, nxt) = tape.resolve_str_at(idx).unwrap_or(("", idx + 1));
                    ($str(arena, s), nxt)
                }
            }
        }
    };
}
pub(crate) use def_tape_walker;
def_tape_walker!(
    tape_to_flat,
    FlatArena,
    FlatValue,
    FlatValue::Null,
    FlatValue::Bool,
    FlatValue::I64,
    FlatValue::U64,
    FlatValue::F64,
    |a: &mut FlatArena, s: &str| FlatValue::String(a.push_raw_str(s.as_bytes())),
    |a: &mut FlatArena, t: &Tape<'_>, mut c: usize, end: usize, _len: usize| {
        let base = a.tmp_elems.len();
        while c < end {
            let (v, nxt) = tape_to_flat(t, c, a);
            a.tmp_elems.push(v);
            c = nxt;
        }
        a.finalize_array(base)
    },
    |a: &mut FlatArena, t: &Tape<'_>, mut c: usize, end: usize| {
        let base = a.tmp_keys.len();
        while c < end {
            let Some((k, vi)) = t.resolve_str_at(c) else {
                break;
            };
            let kid = a.intern_key_bytes(k.as_bytes());
            let (v, nxt) = tape_to_flat(t, vi, a);
            a.tmp_keys.push(kid);
            a.tmp_vals.push(v);
            c = nxt;
        }
        a.finalize_object(base)
    }
);
pub fn parse_flat(input: &str) -> Result<FlatArena, JsonParseError> {
    let (mut scratch, mut arena) = (ParserScratch::with_capacity(input.len()), FlatArena::new());
    parse_flat_into(input, &mut scratch, &mut arena)?;
    Ok(arena)
}
pub fn parse_flat_into(
    input: &str,
    scratch: &mut ParserScratch,
    arena: &mut FlatArena,
) -> Result<(), JsonParseError> {
    with_scratch_tape(input, scratch, |tape| {
        arena.prepare_for_tokens(tape.words.len(), input.len());
        arena.root = tape_to_flat(tape, 0, arena).0;
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse, to_string};
    use alloc::string::ToString;
    #[test]
    fn tape_and_flat_arena_match_arena_on_documents() {
        let (mut scratch, mut tape, mut flat) =
            (ParserScratch::new(), Tape::new(), FlatArena::new());
        #[rustfmt::skip]
        const DOCS: &[&str] = &[
            "null", "true", "false", "-9223372036854775808", "18446744073709551615", "3.141592653589793",
            "[]", "{}", r#"{"a":1,"b":[true,null,"hi\nthere"],"c":{"nested":42},"a":2}"#, r#"{"emoji":"\ud83d\ude00","utf8":"café"}"#,
        ];
        for doc in DOCS {
            let arena = parse(doc).unwrap();
            let want = to_string(arena.root(), &arena);
            parse_tape_into(doc, &mut scratch, &mut tape).unwrap();
            let a_t = parse(&tape.root().to_json_string()).unwrap();
            assert_eq!(to_string(a_t.root(), &a_t), want, "tape {doc}");
            parse_flat_into(doc, &mut scratch, &mut flat).unwrap();
            let a_f = parse(&flat.to_string()).unwrap();
            assert_eq!(to_string(a_f.root(), &a_f), want, "flat {doc}");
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
        let r = flat.root();
        assert_eq!(
            r.get_known(&flat, &KnownKey::new("k0"))
                .and_then(|v| v.as_i64()),
            Some(999)
        );
        assert_eq!(
            (
                r.get(&flat, "k39").and_then(|v| v.as_i64()),
                r.get(&flat, "missing")
            ),
            (Some(39), None)
        );
    }
    #[test]
    fn tape_and_flat_reject_depth_129_and_malformed() {
        let deep = |n: usize| format!("{}1{}", "[".repeat(n), "]".repeat(n));
        assert!(parse_tape(&deep(128)).is_ok() && parse_tape(&deep(129)).is_err());
        assert!(parse_flat(&deep(128)).is_ok() && parse_flat(&deep(129)).is_err());
        for bad in ["", "   ", "{", "[1,]", "{\"a\":1,}", "12 34", "01", "1."] {
            assert!(
                parse_tape(bad).is_err() && parse_flat(bad).is_err(),
                "{bad:?}"
            );
        }
    }
    #[test]
    fn tape_get_and_array_iter() {
        let tape = parse_tape(r#"{"arr":[10,{"x":20},30],"dup":"first","dup":"second"}"#).unwrap();
        let r = tape.root();
        assert_eq!(
            (
                r.get("dup").and_then(|v| v.as_str()),
                r.get_first("dup").and_then(|v| v.as_str())
            ),
            (Some("second"), Some("first"))
        );
        let arr = r.get("arr").unwrap();
        assert_eq!(
            (
                arr.len(),
                arr.get_index(1).unwrap().get("x").unwrap().as_i64(),
                arr.get_index(2).unwrap().as_i64()
            ),
            (3, Some(20), Some(30))
        );
    }
    #[test]
    fn tape_serialization_escapes_long_strings_numbers_and_subtrees() {
        let (long_a, long_b) = ("x".repeat(70), "y".repeat(70));
        let doc = format!(
            concat!(
                r#"{{"empty":"","clean":"hello","ctrl":"a\nb\rc\td\"e\\f\b\f\u0001","long_esc":"{}\"mid{}\nend","long_clean":"{}","#,
                r#""ints":[0,-1,42,-9223372036854775808,18446744073709551615],"floats":[0.0,-0.0,1.25,-123.5,1e-5,1e20],"pairs":[[1.5,2.5],[-3.5,4.5]],"empty_arr":[],"empty_obj":{{}}}}"#
            ),
            long_a, long_b, long_a
        );
        let (rt, mut buf) = (parse_tape(&doc).unwrap(), Vec::new());
        let rv = rt.root();
        let s1 = rv.to_json_string();
        rv.to_json_into(&mut buf);
        assert_eq!(s1.as_bytes(), buf.as_slice());
        let (a0, a1) = (parse(&doc).unwrap(), parse(&s1).unwrap());
        assert_eq!(to_string(a1.root(), &a1), to_string(a0.root(), &a0));
        let g = |k| rv.get(k).unwrap();
        assert_eq!(
            g("pairs").get_index(1).unwrap().to_json_string(),
            "[-3.5,4.5]"
        );
        assert_eq!(
            (
                g("empty_arr").to_json_string().as_str(),
                g("empty_obj").to_json_string().as_str()
            ),
            ("[]", "{}")
        );
        assert_eq!(
            (
                g("ints").get_index(0).unwrap().as_i64(),
                g("ints").get_index(4).unwrap().as_u64()
            ),
            (Some(0), Some(u64::MAX))
        );
        for esc_off in [0usize, 5, 63, 64, 65, 129] {
            let s = format!(
                "{}\n{}",
                "a".repeat(esc_off),
                "b".repeat(140usize.saturating_sub(esc_off))
            );
            let inner = parse(&format!(r#""{}""#, s.replace('\n', "\\n"))).unwrap();
            let wrapped = format!(r#"{{"s":{}}}"#, to_string(inner.root(), &inner));
            let rt = parse_tape(&wrapped).unwrap();
            let (serialized, mut v) = (rt.root().to_json_string(), Vec::new());
            rt.root().to_json_into(&mut v);
            assert_eq!(serialized.as_bytes(), v.as_slice());
            assert_eq!(
                parse_tape(&serialized)
                    .unwrap()
                    .root()
                    .get("s")
                    .and_then(|x| x.as_str()),
                Some(s.as_str())
            );
            let ar = parse(&wrapped).unwrap();
            assert_eq!(to_string(ar.root(), &ar), wrapped);
        }
    }
    #[test]
    fn tape_pointer_uses_last_wins_on_duplicate_keys() {
        let t = parse_tape(r#"{"dup":"first","other":1,"dup":"second"}"#).unwrap();
        assert_eq!(
            (
                t.root().get_first("dup").and_then(|v| v.as_str()),
                t.root().get("dup").and_then(|v| v.as_str())
            ),
            (Some("first"), Some("second"))
        );
        assert_eq!(
            (
                t.at_pointer("/dup").unwrap().as_str(),
                t.root().at_pointer("/dup").unwrap().as_str()
            ),
            (Some("second"), Some("second"))
        );
    }
}
