// SPDX-License-Identifier: Apache-2.0

//! Lazy (On-Demand) JSON views (`#![no_std]` + `alloc`).
//!
//! Provides two Stage-2 On-Demand engines so callers only parse and decode the
//! fields they actually read:
//! - [`LazyOndemand`] / [`LazyValue`] over [`SlimBitmasks`]: true
//!   zero-upfront-validation On-Demand reader; untouched objects and arrays are
//!   skipped in `O(words)` using Stage-1 brace bitmasks.
//! - [`Ondemand`] / [`Value`] over [`CompactIndex`]: index-backed On-Demand
//!   reader supporting both full upfront validation ([`Ondemand::root`]) and
//!   lazy traversal ([`Ondemand::root_lazy`]).
//!
//! Also provides [`KeyChoker`], a register-width diodic key filter that rejects
//! non-matching object keys in 2–4 cycles via length-bitmask and `u64` prefix
//! comparisons before decoding string escapes or dispatching callbacks.
//!
//! ```rust
//! use jtanukison::{LazyOndemand, QueryError};
//!
//! let mut doc = LazyOndemand::new(r#"{"skip":{"nested":[1,2,3]},"target":42}"#)?;
//! assert_eq!(doc.root()?.at_pointer("/target")?.as_i64()?, Some(42));
//! # Ok::<(), QueryError>(())
//! ```

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::str;

use crate::index_parser::{
    ParserScratch, decode_string, error_at, error_at_static, find_backslash_swar,
    find_ctrl_in_slice, parse_number_text,
};
use crate::json_scan::{self, CompactIndex, SlimBitmasks};
use crate::numparse::parse_number_ptr_bounded;
use crate::parser::JsonParseError;
use crate::tape::closing_quote_from_next;
use crate::value::{Number, write_escaped};

const MAX_DEPTH: u32 = 128;

// ---------------------------------------------------------------------------
// KeyChoker: register-width diodic key filter
// ---------------------------------------------------------------------------

/// Diodic key filter for On-Demand object traversal.
///
/// Rejects non-matching keys in 2–4 cycles via a 64-bit length bitmask and
/// packed `u64` prefix register compare, avoiding decoding or callback dispatch
/// on unwanted fields.
#[derive(Clone, Debug)]
pub struct KeyChoker {
    len_mask: u64,
    has_long: bool,
    keys: Vec<String>,
    prefixes: Vec<u64>,
    prefix_masks: Vec<u64>,
}

impl KeyChoker {
    /// Build a choker matching any key in `keys`.
    #[must_use]
    pub fn new(keys: &[&str]) -> Self {
        let mut len_mask = 0u64;
        let mut has_long = false;
        let mut owned_keys = Vec::with_capacity(keys.len());
        let mut prefixes = Vec::with_capacity(keys.len());
        let mut prefix_masks = Vec::with_capacity(keys.len());

        for &k in keys {
            let b = k.as_bytes();
            if b.len() < 64 {
                len_mask |= 1u64 << b.len();
            } else {
                has_long = true;
            }
            let (p, m) = pack_prefix_and_mask(b);
            owned_keys.push(String::from(k));
            prefixes.push(p);
            prefix_masks.push(m);
        }

        Self {
            len_mask,
            has_long,
            keys: owned_keys,
            prefixes,
            prefix_masks,
        }
    }

    /// Return the index of `candidate` in `keys`, or `None` if quenched.
    #[inline(always)]
    #[must_use]
    pub fn match_bytes(&self, candidate: &[u8]) -> Option<usize> {
        if self.keys.len() == 1 {
            // SAFETY: `self.keys.len() == 1`.
            let target = unsafe { self.keys.get_unchecked(0).as_bytes() };
            return (candidate == target).then_some(0);
        }
        let len = candidate.len();
        if len < 64 {
            if (self.len_mask & (1u64 << len)) == 0 {
                return None;
            }
        } else if !self.has_long {
            return None;
        }

        let cand_u64 = load_prefix_u64(candidate);
        for i in 0..self.keys.len() {
            let target = self.keys[i].as_bytes();
            if target.len() != len {
                continue;
            }
            if (cand_u64 & self.prefix_masks[i]) == self.prefixes[i]
                && (len <= 8 || candidate[8..] == target[8..])
            {
                return Some(i);
            }
        }
        None
    }
}

#[inline]
fn load_prefix_u64(b: &[u8]) -> u64 {
    if b.len() >= 8 {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    } else {
        let mut buf = [0u8; 8];
        buf[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(buf)
    }
}

#[inline]
fn pack_prefix_and_mask(b: &[u8]) -> (u64, u64) {
    let n = b.len().min(8);
    let mask = if n == 8 {
        u64::MAX
    } else {
        (1u64 << (8 * n)) - 1
    };
    (load_prefix_u64(b) & mask, mask)
}

// ---------------------------------------------------------------------------
// Ondemand cursor
// ---------------------------------------------------------------------------

trait QuoteMaskSource {
    fn total_len(&self) -> usize;
    fn first_quote_is_zero(&self) -> bool;
    fn next_quote_after(&self, pos: usize) -> Option<usize>;
    fn has_non_ascii(&self) -> bool;
    fn has_ctrl_error(&self) -> bool;
    fn span_first_ctrl(&self, start: usize, end: usize) -> Option<usize>;
    fn span_has_backslash(&self, start: usize, end: usize) -> bool;
}

impl QuoteMaskSource for CompactIndex {
    #[inline(always)]
    fn total_len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    fn first_quote_is_zero(&self) -> bool {
        !self.quote_words.is_empty() && (self.quote_words[0] & 1) != 0
    }
    #[inline(always)]
    fn next_quote_after(&self, pos: usize) -> Option<usize> {
        CompactIndex::next_quote_after(self, pos)
    }
    #[inline(always)]
    fn has_non_ascii(&self) -> bool {
        self.has_non_ascii
    }
    #[inline(always)]
    fn has_ctrl_error(&self) -> bool {
        self.has_ctrl_error
    }
    #[inline(always)]
    fn span_first_ctrl(&self, start: usize, end: usize) -> Option<usize> {
        CompactIndex::span_first_ctrl(self, start, end)
    }
    #[inline(always)]
    fn span_has_backslash(&self, start: usize, end: usize) -> bool {
        CompactIndex::span_has_backslash(self, start, end)
    }
}

#[inline]
fn decode_slice_with<'a, S: QuoteMaskSource>(
    doc: &'a [u8],
    src: &S,
    content: &'a [u8],
    content_start: usize,
) -> Result<Cow<'a, str>, JsonParseError> {
    let close = content_start + content.len();
    if src.has_ctrl_error()
        && let Some(ctrl_pos) = src.span_first_ctrl(content_start, close)
    {
        return Err(error_at(
            doc,
            ctrl_pos,
            "Unescaped control character in string",
        ));
    }
    if !src.span_has_backslash(content_start, close) {
        if !src.has_non_ascii() {
            // SAFETY: `doc` was certified pure ASCII in this document, and ctrl bytes were checked.
            return Ok(Cow::Borrowed(unsafe { str::from_utf8_unchecked(content) }));
        }
        return str::from_utf8(content)
            .map(Cow::Borrowed)
            .map_err(|_| error_at(doc, content_start, "Invalid UTF-8 in string"));
    }
    decode_string(content, content_start, doc).map(Cow::Owned)
}

fn first_string_positions_with<S: QuoteMaskSource>(
    doc: &[u8],
    src: &S,
    keys: &[&str],
) -> Vec<usize> {
    let mut best: BTreeMap<&str, usize> = BTreeMap::new();
    for &k in keys {
        best.entry(k).or_insert(usize::MAX);
    }
    let total = best.len();
    let mut found = 0usize;

    let mut pos = 0usize;
    while pos < src.total_len() {
        let open = if pos == 0 && src.first_quote_is_zero() {
            0
        } else {
            let Some(q) = src.next_quote_after(pos.saturating_sub(1)) else {
                break;
            };
            q
        };
        let Some(close) = src.next_quote_after(open) else {
            break;
        };
        pos = close + 1;
        let content_start = open + 1;
        let content = &doc[content_start..close];
        let Ok(text) = decode_slice_with(doc, src, content, content_start) else {
            continue;
        };
        if let Some(slot) = best.get_mut(text.as_ref())
            && *slot == usize::MAX
        {
            *slot = open;
            found += 1;
            if found == total {
                break;
            }
        }
    }
    keys.iter()
        .map(|k| best.get(*k).copied().unwrap_or(usize::MAX))
        .collect()
}

/// A lazy cursor over one JSON document.
pub struct Ondemand<'a> {
    doc: &'a [u8],
    index: CompactIndex,
    /// Current token index into `self.index.tokens`.
    tok_idx: usize,
    /// Current container nesting depth (for `root` validation walk).
    depth: u32,
    /// Token index immediately after the root value (`root()` sets this).
    root_end_tok: usize,
    /// True when opened via `root_lazy()`.
    lazy_mode: bool,
}

impl<'a> Ondemand<'a> {
    /// Scan `input` and prepare the cursor.
    pub fn new(input: &'a str) -> Result<Self, JsonParseError> {
        let mut scratch = ParserScratch::with_capacity(input.len());
        Self::from_scratch(input, &mut scratch)
    }

    /// Scan `input` using a reusable [`ParserScratch`] (moves its internal buffer).
    ///
    /// Call [`Ondemand::into_scratch`] when finished to return the buffer.
    pub fn from_scratch(
        input: &'a str,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = input.as_bytes();
        if doc.len() >= u32::MAX as usize {
            return Err(crate::index_parser::error_at_static(
                &[],
                0,
                "Input exceeds maximum supported size (4 GiB - 1)",
            ));
        }
        json_scan::scan_compact_into(doc, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        let index = core::mem::take(&mut scratch.index);
        Ok(Self {
            doc,
            index,
            tok_idx: 0,
            depth: 0,
            root_end_tok: 0,
            lazy_mode: false,
        })
    }

    /// Return the internal [`CompactIndex`] buffer back to `scratch` for reuse.
    pub fn into_scratch(mut self, scratch: &mut ParserScratch) {
        self.index.clear();
        scratch.index = self.index;
    }

    /// Validate the whole document once and return a view at its root value.
    pub fn root(&mut self) -> Result<Value<'_, 'a>, JsonParseError> {
        if self.index.tokens.is_empty() {
            return Err(error_at(
                self.doc,
                self.doc.len(),
                "Unexpected end of input",
            ));
        }
        self.tok_idx = 0;
        self.depth = 0;
        self.lazy_mode = false;
        self.skip_value()?;
        self.root_end_tok = self.tok_idx;
        self.tok_idx = 0;
        Ok(Value { cur: self })
    }

    /// True On-Demand root view: skips upfront full-document validation.
    ///
    /// Unvisited subtrees are jumped via Stage-1 bitmasks and never validated.
    pub fn root_lazy(&mut self) -> Result<Value<'_, 'a>, JsonParseError> {
        if self.index.tokens.is_empty() {
            return Err(error_at(
                self.doc,
                self.doc.len(),
                "Unexpected end of input",
            ));
        }
        self.tok_idx = 0;
        self.depth = 0;
        self.root_end_tok = 0;
        self.lazy_mode = true;
        Ok(Value { cur: self })
    }

    /// Verify that no tokens remain after the root value.
    pub fn finish(&mut self) -> Result<(), JsonParseError> {
        let end_tok = if self.lazy_mode {
            self.tok_idx
        } else {
            self.root_end_tok
        };
        if end_tok < self.index.tokens.len() {
            let pos = self.index.tokens[end_tok] as usize;
            return Err(error_at(
                self.doc,
                pos,
                "Unexpected content after JSON value",
            ));
        }
        Ok(())
    }

    /// Byte position of the **first string token** whose decoded content equals
    /// each `key`, in the order the keys were given.
    pub fn first_string_positions(&self, keys: &[&str]) -> Vec<usize> {
        first_string_positions_with(self.doc, &self.index, keys)
    }

    // ---------------- cursor & decoding primitives ----------------

    #[inline]
    fn cur_pos(&self) -> usize {
        self.index
            .tokens
            .get(self.tok_idx)
            .copied()
            .map(|p| p as usize)
            .unwrap_or(self.doc.len())
    }

    #[inline]
    fn error_at_pos(&self, pos: usize, msg: impl Into<String>) -> JsonParseError {
        error_at(self.doc, pos, msg)
    }

    #[inline]
    fn decode_slice_cow(
        &self,
        content: &'a [u8],
        content_start: usize,
    ) -> Result<Cow<'a, str>, JsonParseError> {
        decode_slice_with(self.doc, &self.index, content, content_start)
    }

    #[inline]
    fn validate_string_span(&self, open: usize, close: usize) -> Result<(), JsonParseError> {
        let content_start = open + 1;
        if self.index.has_ctrl_error
            && let Some(ctrl_pos) = self.index.span_first_ctrl(content_start, close)
        {
            return Err(error_at(
                self.doc,
                ctrl_pos,
                "Unescaped control character in string",
            ));
        }
        if !self.index.span_has_backslash(content_start, close) {
            if !self.index.has_non_ascii {
                return Ok(());
            }
            str::from_utf8(&self.doc[content_start..close])
                .map(|_| ())
                .map_err(|_| error_at(self.doc, content_start, "Invalid UTF-8 in string"))
        } else {
            decode_string(&self.doc[content_start..close], content_start, self.doc).map(|_| ())
        }
    }

    /// Validate and consume one value starting at `self.tok_idx`.
    fn skip_value(&mut self) -> Result<(), JsonParseError> {
        if self.tok_idx >= self.index.tokens.len() {
            return Err(self.error_at_pos(self.doc.len(), "Unexpected end of input"));
        }
        let pos = self.index.tokens[self.tok_idx] as usize;
        let b = self.doc[pos];
        if (b == b'[' || b == b'{') && self.depth >= MAX_DEPTH {
            return Err(self.error_at_pos(pos, "Nesting too deep"));
        }
        match b {
            b'{' => {
                self.tok_idx += 1;
                self.depth += 1;
                if self.tok_idx < self.index.tokens.len()
                    && self.doc[self.index.tokens[self.tok_idx] as usize] == b'}'
                {
                    self.tok_idx += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    if self.tok_idx >= self.index.tokens.len() {
                        return Err(self.error_at_pos(self.doc.len(), "Unterminated object"));
                    }
                    let key_pos = self.index.tokens[self.tok_idx] as usize;
                    if self.doc[key_pos] != b'"' {
                        return Err(self.error_at_pos(key_pos, "Expected '\"'"));
                    }
                    self.skip_string(key_pos)?;

                    if self.tok_idx >= self.index.tokens.len() {
                        return Err(self.error_at_pos(self.doc.len(), "Unterminated object"));
                    }
                    let colon_pos = self.index.tokens[self.tok_idx] as usize;
                    if self.doc[colon_pos] != b':' {
                        return Err(self.error_at_pos(colon_pos, "Expected ',' or '}'"));
                    }
                    self.tok_idx += 1;
                    self.skip_value()?;

                    if self.tok_idx >= self.index.tokens.len() {
                        return Err(self.error_at_pos(self.doc.len(), "Unterminated object"));
                    }
                    let sep_pos = self.index.tokens[self.tok_idx] as usize;
                    match self.doc[sep_pos] {
                        b',' => self.tok_idx += 1,
                        b'}' => {
                            self.tok_idx += 1;
                            self.depth -= 1;
                            return Ok(());
                        }
                        _ => return Err(self.error_at_pos(sep_pos, "Expected ',' or '}'")),
                    }
                }
            }
            b'[' => {
                self.tok_idx += 1;
                self.depth += 1;
                if self.tok_idx < self.index.tokens.len()
                    && self.doc[self.index.tokens[self.tok_idx] as usize] == b']'
                {
                    self.tok_idx += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    if self.tok_idx >= self.index.tokens.len() {
                        return Err(self.error_at_pos(self.doc.len(), "Unterminated array"));
                    }
                    let sep_pos = self.index.tokens[self.tok_idx] as usize;
                    match self.doc[sep_pos] {
                        b',' => self.tok_idx += 1,
                        b']' => {
                            self.tok_idx += 1;
                            self.depth -= 1;
                            return Ok(());
                        }
                        _ => return Err(self.error_at_pos(sep_pos, "Expected ',' or ']'")),
                    }
                }
            }
            b'"' => self.skip_string(pos),
            b't' | b'T' => self.skip_literal(pos, b"true"),
            b'f' | b'F' => self.skip_literal(pos, b"false"),
            b'n' | b'N' => self.skip_literal(pos, b"null"),
            b'-' | b'0'..=b'9' => self.skip_number(pos),
            _ => Err(self.error_at_pos(pos, format!("Unexpected character '{}'", b as char))),
        }
    }

    /// Skip one value without validating its interior, advancing `tok_idx`
    /// past it and returning the byte offset immediately after the value.
    #[inline]
    fn nav_value(&mut self) -> usize {
        if self.tok_idx >= self.index.tokens.len() {
            return self.doc.len();
        }
        let pos = self.index.tokens[self.tok_idx] as usize;
        match self.doc[pos] {
            b'"' => {
                self.tok_idx += 1;
                if let Some(close) = self.index.next_quote_after(pos) {
                    close + 1
                } else {
                    self.doc.len()
                }
            }
            b'{' | b'[' => {
                if let Some((close_pos, next_tok)) = self.index.skip_container_span(self.tok_idx) {
                    self.tok_idx = next_tok;
                    close_pos + 1
                } else {
                    self.tok_idx = self.index.tokens.len();
                    self.doc.len()
                }
            }
            _ => {
                self.tok_idx += 1;
                let mut end = self.cur_pos();
                while end > pos && json_scan::is_whitespace(self.doc[end - 1]) {
                    end -= 1;
                }
                end
            }
        }
    }

    #[inline]
    fn skip_literal(&mut self, pos: usize, needle: &[u8]) -> Result<(), JsonParseError> {
        self.tok_idx += 1;
        let end_bound = self.cur_pos();
        let n = needle.len();
        if end_bound - pos >= n
            && &self.doc[pos..pos + n] == needle
            && self.doc[pos + n..end_bound]
                .iter()
                .all(|&b| json_scan::is_whitespace(b))
        {
            Ok(())
        } else {
            Err(self.error_at_pos(
                pos,
                format!("Unexpected character '{}'", self.doc[pos] as char),
            ))
        }
    }

    #[inline]
    fn skip_number(&mut self, pos: usize) -> Result<(), JsonParseError> {
        self.tok_idx += 1;
        let mut end = self.cur_pos();
        while end > pos && json_scan::is_whitespace(self.doc[end - 1]) {
            end -= 1;
        }
        parse_number_text(&self.doc[pos..end]).map_err(|e| error_at(self.doc, pos, e))?;
        Ok(())
    }

    #[inline]
    fn skip_string(&mut self, open: usize) -> Result<(), JsonParseError> {
        self.tok_idx += 1;
        let close = self
            .index
            .next_quote_after(open)
            .ok_or_else(|| self.error_at_pos(open, "Unterminated string"))?;
        self.validate_string_span(open, close)
    }
}

/// A view of one JSON value at the cursor.
pub struct Value<'c, 'a> {
    cur: &'c mut Ondemand<'a>,
}

impl<'c, 'a> Value<'c, 'a> {
    #[inline]
    fn at(&self) -> Result<(usize, u8), JsonParseError> {
        if self.cur.tok_idx >= self.cur.index.tokens.len() {
            return Err(self
                .cur
                .error_at_pos(self.cur.doc.len(), "Unexpected end of input"));
        }
        let pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
        Ok((pos, self.cur.doc[pos]))
    }

    /// Is the value an object? Peeks; does not consume.
    #[inline]
    pub fn is_object(&mut self) -> Result<bool, JsonParseError> {
        Ok(self.at()?.1 == b'{')
    }

    /// Is the value an array? Peeks; does not consume.
    #[inline]
    pub fn is_array(&mut self) -> Result<bool, JsonParseError> {
        Ok(self.at()?.1 == b'[')
    }

    /// Is the value a string? Peeks; does not consume.
    #[inline]
    pub fn is_string(&mut self) -> Result<bool, JsonParseError> {
        Ok(self.at()?.1 == b'"')
    }

    /// Consume the value without materialising anything.
    #[inline]
    pub fn skip(self) -> Result<(), JsonParseError> {
        self.cur.nav_value();
        Ok(())
    }

    /// The value's exact source bytes, quotes included for strings.
    #[inline]
    pub fn raw(self) -> Result<&'a str, JsonParseError> {
        let (start, _) = self.at()?;
        let end = self.cur.nav_value();
        let doc: &'a [u8] = self.cur.doc;
        if !self.cur.index.has_non_ascii {
            // SAFETY: input was validated ASCII / valid UTF-8.
            return Ok(unsafe { str::from_utf8_unchecked(&doc[start..end]) });
        }
        str::from_utf8(&doc[start..end])
            .map_err(|_| error_at(doc, start, "Invalid UTF-8 in string"))
    }

    #[inline]
    fn consume_string(&mut self, open: usize) -> Result<Cow<'a, str>, JsonParseError> {
        self.cur.tok_idx += 1;
        let doc: &'a [u8] = self.cur.doc;
        let close = self
            .cur
            .index
            .next_quote_after(open)
            .ok_or_else(|| self.cur.error_at_pos(open, "Unterminated string"))?;
        let content_start = open + 1;
        self.cur
            .decode_slice_cow(&doc[content_start..close], content_start)
    }

    /// The decoded string content, borrowed when the source needs no decoding.
    #[inline]
    pub fn as_str(self) -> Result<Option<Cow<'a, str>>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b != b'"' {
            self.cur.nav_value();
            return Ok(None);
        }
        let mut s = self;
        s.consume_string(pos).map(Some)
    }

    /// `Ok(None)` for a non-bool value.
    #[inline]
    pub fn as_bool(self) -> Result<Option<bool>, JsonParseError> {
        let (pos, b) = self.at()?;
        match b {
            b't' | b'T' => {
                self.cur.skip_literal(pos, b"true")?;
                Ok(Some(true))
            }
            b'f' | b'F' => {
                self.cur.skip_literal(pos, b"false")?;
                Ok(Some(false))
            }
            _ => {
                self.cur.nav_value();
                Ok(None)
            }
        }
    }

    /// The parsed number, `Ok(None)` for a non-number value.
    #[inline]
    pub fn as_number(self) -> Result<Option<Number>, JsonParseError> {
        let (pos, b) = self.at()?;
        match b {
            b'-' | b'0'..=b'9' => {
                self.cur.tok_idx += 1;
                let mut end = self.cur.cur_pos();
                while end > pos && json_scan::is_whitespace(self.cur.doc[end - 1]) {
                    end -= 1;
                }
                let text = &self.cur.doc[pos..end];
                let num = crate::numparse::parse_number_fast(text)
                    .map_err(|e| error_at(self.cur.doc, pos, e))?;
                Ok(Some(num))
            }
            _ => {
                self.cur.nav_value();
                Ok(None)
            }
        }
    }

    /// The number as `u64`, with `Arena`'s `Value::as_u64` semantics.
    #[inline]
    pub fn as_u64(self) -> Result<Option<u64>, JsonParseError> {
        match self.as_number()? {
            Some(n) => Ok(n.as_u64()),
            None => Ok(None),
        }
    }

    /// Iterate every entry of an object in source order.
    pub fn object_entries<F>(self, mut f: F) -> Result<(), JsonParseError>
    where
        F: FnMut(Cow<'a, str>, Value<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (pos, b) = self.at()?;
        if b != b'{' {
            return Err(self.cur.error_at_pos(pos, "Expected object"));
        }
        let open_tok = self.cur.tok_idx;
        self.cur.tok_idx += 1;
        if self.cur.tok_idx < self.cur.index.tokens.len()
            && self.cur.doc[self.cur.index.tokens[self.cur.tok_idx] as usize] == b'}'
        {
            self.cur.tok_idx += 1;
            return Ok(());
        }
        let mut live = true;
        loop {
            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let key_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            if self.cur.doc[key_pos] != b'"' {
                return Err(self.cur.error_at_pos(key_pos, "Expected '\"'"));
            }
            let key = {
                let mut v = Value {
                    cur: &mut *self.cur,
                };
                v.consume_string(key_pos)?
            };

            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let colon_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            if self.cur.doc[colon_pos] != b':' {
                return Err(self.cur.error_at_pos(colon_pos, "Expected ',' or '}'"));
            }
            self.cur.tok_idx += 1;

            if live {
                let vstart_tok = self.cur.tok_idx;
                live = f(
                    key,
                    Value {
                        cur: &mut *self.cur,
                    },
                )?;
                if !live
                    && let Some((close_pos, next_tok)) =
                        self.cur.index.skip_container_span(open_tok)
                    && self.cur.doc[close_pos] == b'}'
                {
                    self.cur.tok_idx = next_tok;
                    return Ok(());
                }
                if self.cur.tok_idx == vstart_tok {
                    self.cur.nav_value();
                }
            } else {
                self.cur.nav_value();
            }

            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let sep_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            match self.cur.doc[sep_pos] {
                b',' => self.cur.tok_idx += 1,
                b'}' => {
                    self.cur.tok_idx += 1;
                    return Ok(());
                }
                _ => return Err(self.cur.error_at_pos(sep_pos, "Expected ',' or '}'")),
            }
        }
    }

    /// Tesla diodic object traversal: tests every key against [`KeyChoker`]
    /// BEFORE decoding or invoking `f`. Non-matching values are jumped via
    /// Stage-1 brace bitmasks without touching their tokens.
    pub fn object_entries_choked<F>(
        self,
        choker: &KeyChoker,
        mut f: F,
    ) -> Result<(), JsonParseError>
    where
        F: FnMut(usize, Cow<'a, str>, Value<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (pos, b) = self.at()?;
        if b != b'{' {
            return Err(self.cur.error_at_pos(pos, "Expected object"));
        }
        let open_tok = self.cur.tok_idx;
        self.cur.tok_idx += 1;
        if self.cur.tok_idx < self.cur.index.tokens.len()
            && self.cur.doc[self.cur.index.tokens[self.cur.tok_idx] as usize] == b'}'
        {
            self.cur.tok_idx += 1;
            return Ok(());
        }
        let mut live = true;
        loop {
            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let key_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            if self.cur.doc[key_pos] != b'"' {
                return Err(self.cur.error_at_pos(key_pos, "Expected '\"'"));
            }
            self.cur.tok_idx += 1;
            let close = self
                .cur
                .index
                .next_quote_after(key_pos)
                .ok_or_else(|| self.cur.error_at_pos(key_pos, "Unterminated string"))?;

            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let colon_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            if self.cur.doc[colon_pos] != b':' {
                return Err(self.cur.error_at_pos(colon_pos, "Expected ',' or '}'"));
            }
            self.cur.tok_idx += 1;

            if live {
                let content_start = key_pos + 1;
                let matched = if !self.cur.index.span_has_backslash(content_start, close) {
                    let raw = &self.cur.doc[content_start..close];
                    if let Some(slot) = choker.match_bytes(raw) {
                        let cow = self.cur.decode_slice_cow(raw, content_start)?;
                        Some((slot, cow))
                    } else {
                        None
                    }
                } else {
                    let cow = self
                        .cur
                        .decode_slice_cow(&self.cur.doc[content_start..close], content_start)?;
                    choker.match_bytes(cow.as_bytes()).map(|slot| (slot, cow))
                };

                if let Some((slot, key_cow)) = matched {
                    let vstart_tok = self.cur.tok_idx;
                    live = f(
                        slot,
                        key_cow,
                        Value {
                            cur: &mut *self.cur,
                        },
                    )?;
                    if !live
                        && let Some((close_pos, next_tok)) =
                            self.cur.index.skip_container_span(open_tok)
                        && self.cur.doc[close_pos] == b'}'
                    {
                        self.cur.tok_idx = next_tok;
                        return Ok(());
                    }
                    if self.cur.tok_idx == vstart_tok {
                        self.cur.nav_value();
                    }
                } else {
                    self.cur.nav_value();
                }
            } else {
                self.cur.nav_value();
            }

            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let sep_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            match self.cur.doc[sep_pos] {
                b',' => self.cur.tok_idx += 1,
                b'}' => {
                    self.cur.tok_idx += 1;
                    return Ok(());
                }
                _ => return Err(self.cur.error_at_pos(sep_pos, "Expected ',' or '}'")),
            }
        }
    }

    /// Scan an object and call `f` on the last entry matching `key` (`Arena` semantics).
    pub fn find_key<F>(self, key: &str, f: F) -> Result<bool, JsonParseError>
    where
        F: FnOnce(Value<'_, 'a>) -> Result<(), JsonParseError>,
    {
        let (_, b) = self.at()?;
        if b != b'{' {
            self.cur.nav_value();
            return Ok(false);
        }
        let cur = self.cur;
        let mut found_tok: Option<usize> = None;
        let choker = KeyChoker::new(&[key]);
        Value { cur: &mut *cur }.object_entries_choked(&choker, |_, _, v| {
            found_tok = Some(v.cur.tok_idx);
            v.cur.nav_value();
            Ok(true)
        })?;
        let end_tok = cur.tok_idx;
        if let Some(vtok) = found_tok {
            cur.tok_idx = vtok;
            f(Value { cur: &mut *cur })?;
            cur.tok_idx = end_tok;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Iterate every element of an array.
    pub fn array_items<F>(self, mut f: F) -> Result<(), JsonParseError>
    where
        F: FnMut(usize, Value<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (pos, b) = self.at()?;
        if b != b'[' {
            return Err(self.cur.error_at_pos(pos, "Expected array"));
        }
        let open_tok = self.cur.tok_idx;
        self.cur.tok_idx += 1;
        if self.cur.tok_idx < self.cur.index.tokens.len()
            && self.cur.doc[self.cur.index.tokens[self.cur.tok_idx] as usize] == b']'
        {
            self.cur.tok_idx += 1;
            return Ok(());
        }
        let mut live = true;
        let mut i = 0usize;
        loop {
            if live {
                let vstart_tok = self.cur.tok_idx;
                live = f(
                    i,
                    Value {
                        cur: &mut *self.cur,
                    },
                )?;
                if !live
                    && let Some((close_pos, next_tok)) =
                        self.cur.index.skip_container_span(open_tok)
                    && self.cur.doc[close_pos] == b']'
                {
                    self.cur.tok_idx = next_tok;
                    return Ok(());
                }
                if self.cur.tok_idx == vstart_tok {
                    self.cur.nav_value();
                }
            } else {
                self.cur.nav_value();
            }
            i += 1;

            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated array"));
            }
            let sep_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            match self.cur.doc[sep_pos] {
                b',' => self.cur.tok_idx += 1,
                b']' => {
                    self.cur.tok_idx += 1;
                    return Ok(());
                }
                _ => return Err(self.cur.error_at_pos(sep_pos, "Expected ',' or ']'")),
            }
        }
    }

    /// Serialise the value as compact JSON, byte-identical to `Arena` `to_string`.
    pub fn to_compact_string(self) -> Result<String, JsonParseError> {
        let cur = self.cur;
        let mini = Mini::parse(cur, 0)?;
        let mut keys: Vec<&str> = Vec::new();
        mini.collect_keys(&mut keys);
        let ranks = cur.first_string_positions(&keys);
        let mut rank_of: BTreeMap<&str, usize> = BTreeMap::new();
        for (k, r) in keys.iter().zip(ranks) {
            rank_of.entry(*k).or_insert(r);
        }
        let mut out = String::new();
        mini.write_ordered(&rank_of, &mut out);
        Ok(out)
    }

    #[inline(always)]
    pub(crate) fn into_inner(self) -> &'c mut Ondemand<'a> {
        self.cur
    }

    #[inline(always)]
    pub(crate) fn from_cur(cur: &'c mut Ondemand<'a>) -> Self {
        Self { cur }
    }

    #[inline]
    pub(crate) fn peek_byte(&self) -> Result<(usize, u8), JsonParseError> {
        self.at()
    }

    /// Forward-seek inside an object to the first matching field `key`, leaving
    /// `self.cur` positioned directly on that field's value (or at EOF/`}` if absent).
    pub(crate) fn seek_object_key_forward(&mut self, key: &str) -> Result<bool, JsonParseError> {
        let (open_pos, b) = self.at()?;
        if b != b'{' {
            return Err(self.cur.error_at_pos(open_pos, "Expected object"));
        }
        self.cur.tok_idx += 1;
        if self.cur.tok_idx < self.cur.index.tokens.len()
            && self.cur.doc[self.cur.index.tokens[self.cur.tok_idx] as usize] == b'}'
        {
            self.cur.tok_idx += 1;
            return Ok(false);
        }
        let target = key.as_bytes();
        loop {
            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let key_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            if self.cur.doc[key_pos] != b'"' {
                return Err(self.cur.error_at_pos(key_pos, "Expected '\"'"));
            }
            let decoded_key = {
                let mut v = Value {
                    cur: &mut *self.cur,
                };
                v.consume_string(key_pos)?
            };
            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let colon_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            if self.cur.doc[colon_pos] != b':' {
                return Err(self.cur.error_at_pos(colon_pos, "Expected ',' or '}'"));
            }
            self.cur.tok_idx += 1;
            if decoded_key.as_bytes() == target {
                return Ok(true);
            }
            self.cur.nav_value();
            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated object"));
            }
            let sep_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            match self.cur.doc[sep_pos] {
                b',' => self.cur.tok_idx += 1,
                b'}' => {
                    self.cur.tok_idx += 1;
                    return Ok(false);
                }
                _ => return Err(self.cur.error_at_pos(sep_pos, "Expected ',' or '}'")),
            }
        }
    }

    /// Forward-seek inside an array to element `target_idx`, leaving `self.cur`
    /// positioned on that element (or returning `(false, count)` if out of bounds).
    pub(crate) fn seek_array_index_forward(
        &mut self,
        target_idx: usize,
    ) -> Result<(bool, usize), JsonParseError> {
        let (open_pos, b) = self.at()?;
        if b != b'[' {
            return Err(self.cur.error_at_pos(open_pos, "Expected array"));
        }
        self.cur.tok_idx += 1;
        if self.cur.tok_idx < self.cur.index.tokens.len()
            && self.cur.doc[self.cur.index.tokens[self.cur.tok_idx] as usize] == b']'
        {
            self.cur.tok_idx += 1;
            return Ok((false, 0));
        }
        let mut i = 0usize;
        loop {
            if i == target_idx {
                return Ok((true, i));
            }
            self.cur.nav_value();
            i += 1;
            if self.cur.tok_idx >= self.cur.index.tokens.len() {
                return Err(self
                    .cur
                    .error_at_pos(self.cur.doc.len(), "Unterminated array"));
            }
            let sep_pos = self.cur.index.tokens[self.cur.tok_idx] as usize;
            match self.cur.doc[sep_pos] {
                b',' => self.cur.tok_idx += 1,
                b']' => {
                    self.cur.tok_idx += 1;
                    return Ok((false, i));
                }
                _ => return Err(self.cur.error_at_pos(sep_pos, "Expected ',' or ']'")),
            }
        }
    }
}

// ---------------------------------------------------------------------
// Mini: a subtree materialised for serialisation
// ---------------------------------------------------------------------

enum Mini<'a> {
    Null,
    Bool(bool),
    Num(Number),
    Str(Cow<'a, str>),
    Arr(Vec<Mini<'a>>),
    Obj(Vec<(Cow<'a, str>, Mini<'a>)>),
}

impl<'a> Mini<'a> {
    fn parse(cur: &mut Ondemand<'a>, depth: u32) -> Result<Self, JsonParseError> {
        let (pos, b) = Value { cur: &mut *cur }.at()?;
        if (b == b'{' || b == b'[') && depth >= MAX_DEPTH {
            return Err(cur.error_at_pos(pos, "Nesting too deep"));
        }
        match b {
            b'{' => {
                let mut entries = Vec::new();
                Value { cur }.object_entries(|k, child| {
                    entries.push((k, Mini::parse(child.cur, depth + 1)?));
                    Ok(true)
                })?;
                Ok(Mini::Obj(entries))
            }
            b'[' => {
                let mut items = Vec::new();
                Value { cur }.array_items(|_, child| {
                    items.push(Mini::parse(child.cur, depth + 1)?);
                    Ok(true)
                })?;
                Ok(Mini::Arr(items))
            }
            b'"' => {
                let s = Value { cur }
                    .as_str()?
                    .ok_or_else(|| error_at_static(cur.doc, pos, "Expected string"))?;
                Ok(Mini::Str(s))
            }
            b't' | b'f' => {
                let v = Value { cur }
                    .as_bool()?
                    .ok_or_else(|| error_at_static(cur.doc, pos, "Expected boolean"))?;
                Ok(Mini::Bool(v))
            }
            b'n' => {
                cur.skip_literal(pos, b"null")?;
                Ok(Mini::Null)
            }
            b'-' | b'0'..=b'9' => {
                let n = Value { cur }
                    .as_number()?
                    .ok_or_else(|| error_at_static(cur.doc, pos, "Expected number"))?;
                Ok(Mini::Num(n))
            }
            _ => Err(cur.error_at_pos(pos, format!("Unexpected character '{}'", b as char))),
        }
    }

    fn collect_keys<'k>(&'k self, out: &mut Vec<&'k str>) {
        match self {
            Mini::Obj(entries) => {
                for (k, v) in entries {
                    out.push(k.as_ref());
                    v.collect_keys(out);
                }
            }
            Mini::Arr(items) => {
                for v in items {
                    v.collect_keys(out);
                }
            }
            _ => {}
        }
    }

    fn write_ordered(&self, ranks: &BTreeMap<&str, usize>, out: &mut String) {
        match self {
            Mini::Null => out.push_str("null"),
            Mini::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Mini::Num(n) => {
                let _ = core::fmt::write(out, format_args!("{n}"));
            }
            Mini::Str(s) => {
                out.push('"');
                let _ = write_escaped(out, s);
                out.push('"');
            }
            Mini::Arr(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_ordered(ranks, out);
                }
                out.push(']');
            }
            Mini::Obj(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                let mut collapsed: Vec<(&str, &Mini<'a>)> = Vec::new();
                for (k, v) in entries {
                    match collapsed.iter_mut().find(|(ek, _)| *ek == k.as_ref()) {
                        Some(slot) => slot.1 = v,
                        None => collapsed.push((k.as_ref(), v)),
                    }
                }
                collapsed.sort_by_key(|(k, _)| ranks.get(k).copied().unwrap_or(usize::MAX));
                out.push('{');
                for (i, (k, v)) in collapsed.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    let _ = write_escaped(out, k);
                    out.push_str("\":");
                    v.write_ordered(ranks, out);
                }
                out.push('}');
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LazyOndemand: SlimBitmasks cursor with zero `u32` token compression
// ---------------------------------------------------------------------------

#[inline(always)]
fn decode_lazy_slice<'a>(
    doc: &'a [u8],
    has_ctrl_error: bool,
    has_backslash: bool,
    open: usize,
    close: usize,
) -> Result<Cow<'a, str>, JsonParseError> {
    let content_start = open + 1;
    let content = &doc[content_start..close];
    if has_ctrl_error && let Some(rel) = find_ctrl_in_slice(content) {
        return Err(error_at(
            doc,
            content_start + rel,
            "Unescaped control character in string",
        ));
    }
    if has_backslash && find_backslash_swar(content).is_some() {
        return decode_string(content, content_start, doc).map(Cow::Owned);
    }
    // SAFETY: `doc` came from `&str` and delimiters `open`/`close` are ASCII quotes
    // without backslashes inside.
    Ok(Cow::Borrowed(unsafe { str::from_utf8_unchecked(content) }))
}

fn first_string_positions_slim(doc: &[u8], bm: &SlimBitmasks, keys: &[&str]) -> Vec<usize> {
    let mut best: BTreeMap<&str, usize> = BTreeMap::new();
    for &k in keys {
        best.entry(k).or_insert(usize::MAX);
    }
    let total = best.len();
    let mut found = 0usize;
    let mut pos = bm.first_token();
    while let Some(open) = pos {
        let next = bm.next_token_from(open + 1).unwrap_or(doc.len());
        if doc[open] == b'"'
            && let Ok(close) = closing_quote_from_next(doc, open, next)
            && let Ok(text) =
                decode_lazy_slice(doc, bm.has_ctrl_error, bm.has_backslash, open, close)
            && let Some(slot) = best.get_mut(text.as_ref())
            && *slot == usize::MAX
        {
            *slot = open;
            found += 1;
            if found == total {
                break;
            }
        }
        pos = if next < doc.len() { Some(next) } else { None };
    }
    keys.iter()
        .map(|k| best.get(*k).copied().unwrap_or(usize::MAX))
        .collect()
}

#[inline(always)]
fn finish_container_tail(
    cur: &mut LazyOndemand<'_>,
    open_pos: usize,
    close_ch: u8,
    unterminated_msg: &'static str,
    expected_msg: &'static str,
) -> Result<(), JsonParseError> {
    if cur.cur_pos >= cur.doc.len() {
        return Err(error_at(cur.doc, open_pos, unterminated_msg));
    }
    // SAFETY: `cur.cur_pos < cur.doc.len()`.
    let sep = unsafe { *cur.doc.get_unchecked(cur.cur_pos) };
    if sep == close_ch {
        cur.advance_next();
        return Ok(());
    }
    if sep != b',' {
        return Err(error_at(cur.doc, cur.cur_pos, expected_msg));
    }
    let close_pos = cur
        .bm
        .matching_close_byte(cur.cur_pos)
        .ok_or_else(|| error_at(cur.doc, open_pos, unterminated_msg))?;
    cur.seek_after(close_pos);
    Ok(())
}

/// Bitmask-backed On-Demand cursor using [`SlimBitmasks`].
///
/// Ideal with [`LazyValue::find_field_with`], [`LazyValue::object_entries_choked`],
/// and [`LazyValue::for_each_at_path`] on documents where large subtrees are skipped:
/// Stage 1 produces interleaved 24B/64B bitmasks without `quote_words` or `u32` token indices.
pub struct LazyOndemand<'a> {
    doc: &'a [u8],
    bm: SlimBitmasks,
    cur_pos: usize,
    cur_word_idx: usize,
    cur_word: u64,
}

impl<'a> LazyOndemand<'a> {
    /// Scan `input` into a fresh [`LazyOndemand`].
    pub fn new(input: &'a str) -> Result<Self, JsonParseError> {
        let mut scratch = ParserScratch::with_capacity(input.len());
        Self::from_scratch(input, &mut scratch)
    }

    /// Scan `input` via slim interleaved bitmasks using a reusable [`ParserScratch`].
    pub fn from_scratch(
        input: &'a str,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = input.as_bytes();
        json_scan::scan_slim_bitmasks_into(doc, &mut scratch.slim_bitmasks);
        if scratch.slim_bitmasks.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        let bm = core::mem::take(&mut scratch.slim_bitmasks);
        let mut cur_pos = doc.len();
        let mut cur_word_idx = 0usize;
        let mut cur_word = 0u64;
        for (wi, blk) in bm.blocks.iter().enumerate() {
            let w = blk.tokens;
            if w != 0 {
                cur_pos = (wi << 6) + w.trailing_zeros() as usize;
                cur_word_idx = wi;
                cur_word = w & w.wrapping_sub(1);
                break;
            }
        }
        Ok(Self {
            doc,
            bm,
            cur_pos,
            cur_word_idx,
            cur_word,
        })
    }

    /// Save current cursor position/word state for deterministic re-walk in queries.
    #[inline]
    pub(crate) fn save_cursor(&self) -> (usize, usize, u64) {
        (self.cur_pos, self.cur_word_idx, self.cur_word)
    }

    /// Restore cursor position/word state saved by [`Self::save_cursor`].
    #[inline]
    pub(crate) fn restore_cursor(&mut self, state: (usize, usize, u64)) {
        (self.cur_pos, self.cur_word_idx, self.cur_word) = state;
    }

    /// Return the internal [`SlimBitmasks`] buffer to `scratch` for reuse.
    pub fn into_scratch(mut self, scratch: &mut ParserScratch) {
        self.bm.clear();
        scratch.slim_bitmasks = self.bm;
    }

    /// Root value view (lazy, zero upfront full-document validation).
    pub fn root(&mut self) -> Result<LazyValue<'_, 'a>, JsonParseError> {
        if self.cur_pos >= self.doc.len() {
            return Err(error_at(
                self.doc,
                self.doc.len(),
                "Unexpected end of input",
            ));
        }
        Ok(LazyValue { cur: self })
    }

    /// Verify that no tokens remain after the root value.
    pub fn finish(&mut self) -> Result<(), JsonParseError> {
        if self.cur_pos < self.doc.len() {
            return Err(error_at(
                self.doc,
                self.cur_pos,
                "Unexpected content after JSON value",
            ));
        }
        Ok(())
    }

    #[inline(always)]
    fn advance_next(&mut self) {
        if self.cur_word != 0 {
            let tz = self.cur_word.trailing_zeros() as usize;
            self.cur_word &= self.cur_word.wrapping_sub(1);
            self.cur_pos = (self.cur_word_idx << 6) + tz;
            return;
        }
        self.advance_next_slow();
    }

    #[cold]
    #[inline(never)]
    fn advance_next_slow(&mut self) {
        let mut wi = self.cur_word_idx + 1;
        let blocks = &self.bm.blocks;
        while wi < blocks.len() {
            // SAFETY: `wi < blocks.len()`.
            let w = unsafe { blocks.get_unchecked(wi).tokens };
            if w != 0 {
                let tz = w.trailing_zeros() as usize;
                self.cur_word_idx = wi;
                self.cur_word = w & w.wrapping_sub(1);
                self.cur_pos = (wi << 6) + tz;
                return;
            }
            wi += 1;
        }
        self.cur_word = 0;
        self.cur_pos = self.doc.len();
    }

    #[inline(always)]
    fn seek_after(&mut self, byte_pos: usize) {
        let target = byte_pos + 1;
        if target >= self.doc.len() {
            self.cur_word = 0;
            self.cur_pos = self.doc.len();
            return;
        }
        let w_idx = target >> 6;
        if w_idx == self.cur_word_idx {
            self.cur_word &= !0u64 << (target & 63);
            self.advance_next();
            return;
        }
        if w_idx < self.bm.blocks.len() {
            self.cur_word_idx = w_idx;
            // SAFETY: `w_idx < self.bm.blocks.len()`.
            self.cur_word =
                unsafe { self.bm.blocks.get_unchecked(w_idx).tokens } & (!0u64 << (target & 63));
            self.advance_next();
        } else {
            self.cur_word = 0;
            self.cur_pos = self.doc.len();
        }
    }

    /// Skip the current JSON value without materializing anything and return nothing.
    #[inline(always)]
    fn skip_value(&mut self) {
        if self.cur_pos >= self.doc.len() {
            return;
        }
        let pos = self.cur_pos;
        // SAFETY: `pos < self.doc.len()`.
        match unsafe { *self.doc.get_unchecked(pos) } {
            b'{' | b'[' => {
                if let Some(close_pos) = self.bm.matching_close_byte(pos) {
                    self.seek_after(close_pos);
                } else {
                    self.cur_word = 0;
                    self.cur_pos = self.doc.len();
                }
            }
            _ => self.advance_next(),
        }
    }

    /// Skip one value and return the byte offset immediately after it.
    #[inline]
    fn nav_value(&mut self) -> usize {
        if self.cur_pos >= self.doc.len() {
            return self.doc.len();
        }
        let pos = self.cur_pos;
        match self.doc[pos] {
            b'"' => {
                self.advance_next();
                match closing_quote_from_next(self.doc, pos, self.cur_pos) {
                    Ok(close) => close + 1,
                    Err(_) => {
                        self.cur_word = 0;
                        self.cur_pos = self.doc.len();
                        self.doc.len()
                    }
                }
            }
            b'{' | b'[' => {
                if let Some(close_pos) = self.bm.matching_close_byte(pos) {
                    self.seek_after(close_pos);
                    close_pos + 1
                } else {
                    self.cur_word = 0;
                    self.cur_pos = self.doc.len();
                    self.doc.len()
                }
            }
            _ => {
                self.advance_next();
                let mut end = self.cur_pos;
                if end > pos && self.doc[end - 1] <= b' ' {
                    while end > pos && json_scan::is_whitespace(self.doc[end - 1]) {
                        end -= 1;
                    }
                }
                end
            }
        }
    }

    #[inline]
    fn skip_literal(&mut self, pos: usize, needle: &[u8]) -> Result<(), JsonParseError> {
        self.advance_next();
        let end_bound = self.cur_pos;
        let n = needle.len();
        if end_bound - pos >= n
            && &self.doc[pos..pos + n] == needle
            && self.doc[pos + n..end_bound]
                .iter()
                .all(|&b| json_scan::is_whitespace(b))
        {
            Ok(())
        } else {
            Err(error_at(
                self.doc,
                pos,
                format!("Unexpected character '{}'", self.doc[pos] as char),
            ))
        }
    }
}

/// A view of one JSON value at a [`LazyOndemand`] cursor.
pub struct LazyValue<'c, 'a> {
    cur: &'c mut LazyOndemand<'a>,
}

impl<'c, 'a> LazyValue<'c, 'a> {
    #[inline(always)]
    fn at(&self) -> Result<(usize, u8), JsonParseError> {
        if self.cur.cur_pos >= self.cur.doc.len() {
            return Err(error_at_static(
                self.cur.doc,
                self.cur.doc.len(),
                "Unexpected end of input",
            ));
        }
        let pos = self.cur.cur_pos;
        // SAFETY: `pos < self.cur.doc.len()`.
        Ok((pos, unsafe { *self.cur.doc.get_unchecked(pos) }))
    }

    /// Consume the cursor borrow, returning the underlying [`LazyOndemand`].
    #[inline(always)]
    pub(crate) fn into_inner(self) -> &'c mut LazyOndemand<'a> {
        self.cur
    }

    #[inline(always)]
    pub(crate) fn from_cur(cur: &'c mut LazyOndemand<'a>) -> Self {
        Self { cur }
    }

    #[inline(always)]
    pub(crate) fn peek_byte(&self) -> Result<(usize, u8), JsonParseError> {
        self.at()
    }

    #[inline(always)]
    fn key_matches_lazy(
        doc: &[u8],
        raw: &[u8],
        content_start: usize,
        target: &[u8],
        target_has_bs: bool,
        has_bs: bool,
        has_ctrl: bool,
    ) -> Result<bool, JsonParseError> {
        if !has_bs && !has_ctrl {
            return Ok(raw == target);
        }
        if has_ctrl && let Some(rel) = find_ctrl_in_slice(raw) {
            return Err(error_at_static(
                doc,
                content_start + rel,
                "Unescaped control character in string",
            ));
        }
        // Unescaping strictly shrinks a JSON string, so `raw.len() == target.len()`
        // can only match literally (with no backslash in `raw`), and `raw.len() <
        // target.len()` can never match.
        if raw.len() == target.len() {
            Ok(raw == target && (!has_bs || !target_has_bs || find_backslash_swar(raw).is_none()))
        } else if raw.len() > target.len() && has_bs && find_backslash_swar(raw).is_some() {
            let cow = decode_string(raw, content_start, doc)?;
            Ok(cow.as_bytes() == target)
        } else {
            Ok(false)
        }
    }

    /// Forward-seek inside an object to the first matching field `key`, leaving
    /// `self.cur` positioned directly on that field's value (or past `}` if absent).
    #[inline]
    pub(crate) fn seek_object_key_forward(&mut self, key: &str) -> Result<bool, JsonParseError> {
        let (open_pos, b) = self.at()?;
        if b != b'{' {
            return Err(error_at_static(self.cur.doc, open_pos, "Expected object"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b'}' {
            self.cur.advance_next();
            return Ok(false);
        }
        let has_bs = self.cur.bm.has_backslash;
        let has_ctrl = self.cur.bm.has_ctrl_error;
        let target = key.as_bytes();
        let target_has_bs = target.contains(&b'\\');
        loop {
            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let key_pos = self.cur.cur_pos;
            if unsafe { *self.cur.doc.get_unchecked(key_pos) } != b'"' {
                return Err(error_at_static(self.cur.doc, key_pos, "Expected '\"'"));
            }
            self.cur.advance_next();
            let colon_pos = self.cur.cur_pos;
            let close = closing_quote_from_next(self.cur.doc, key_pos, colon_pos)?;
            if colon_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            if unsafe { *self.cur.doc.get_unchecked(colon_pos) } != b':' {
                return Err(error_at_static(
                    self.cur.doc,
                    colon_pos,
                    "Expected ',' or '}'",
                ));
            }
            self.cur.advance_next();

            let content_start = key_pos + 1;
            let doc = self.cur.doc;
            // SAFETY: `content_start <= close <= doc.len()`.
            let raw = unsafe { doc.get_unchecked(content_start..close) };
            if Self::key_matches_lazy(
                doc,
                raw,
                content_start,
                target,
                target_has_bs,
                has_bs,
                has_ctrl,
            )? {
                return Ok(true);
            }
            self.cur.skip_value();
            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let sep_pos = self.cur.cur_pos;
            match unsafe { *self.cur.doc.get_unchecked(sep_pos) } {
                b',' => self.cur.advance_next(),
                b'}' => {
                    self.cur.advance_next();
                    return Ok(false);
                }
                _ => {
                    return Err(error_at_static(
                        self.cur.doc,
                        sep_pos,
                        "Expected ',' or '}'",
                    ));
                }
            }
        }
    }

    /// Forward-seek inside an array to element `target_idx`, leaving `self.cur`
    /// positioned on that element (or returning `(false, count)` if out of bounds).
    #[inline]
    pub(crate) fn seek_array_index_forward(
        &mut self,
        target_idx: usize,
    ) -> Result<(bool, usize), JsonParseError> {
        let (open_pos, b) = self.at()?;
        if b != b'[' {
            return Err(error_at_static(self.cur.doc, open_pos, "Expected array"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b']' {
            self.cur.advance_next();
            return Ok((false, 0));
        }
        let mut i = 0usize;
        loop {
            if i == target_idx {
                return Ok((true, i));
            }
            self.cur.skip_value();
            i += 1;
            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated array",
                ));
            }
            let sep_pos = self.cur.cur_pos;
            match unsafe { *self.cur.doc.get_unchecked(sep_pos) } {
                b',' => self.cur.advance_next(),
                b']' => {
                    self.cur.advance_next();
                    return Ok((false, i));
                }
                _ => {
                    return Err(error_at_static(
                        self.cur.doc,
                        sep_pos,
                        "Expected ',' or ']'",
                    ));
                }
            }
        }
    }

    /// Is the value an object? Peeks; does not consume.
    #[inline(always)]
    pub fn is_object(&mut self) -> Result<bool, JsonParseError> {
        Ok(self.at()?.1 == b'{')
    }

    /// Is the value an array? Peeks; does not consume.
    #[inline(always)]
    pub fn is_array(&mut self) -> Result<bool, JsonParseError> {
        Ok(self.at()?.1 == b'[')
    }

    /// Is the value a string? Peeks; does not consume.
    #[inline(always)]
    pub fn is_string(&mut self) -> Result<bool, JsonParseError> {
        Ok(self.at()?.1 == b'"')
    }

    /// Consume the value without materialising anything.
    #[inline(always)]
    pub fn skip(self) -> Result<(), JsonParseError> {
        self.cur.skip_value();
        Ok(())
    }

    /// The value's exact source bytes, quotes included for strings.
    #[inline]
    pub fn raw(self) -> Result<&'a str, JsonParseError> {
        let (start, _) = self.at()?;
        let end = self.cur.nav_value();
        // SAFETY: `start..end` was sliced from `&'a str` at ASCII structural/token boundaries.
        Ok(unsafe { str::from_utf8_unchecked(&self.cur.doc[start..end]) })
    }

    /// Decoded string content, borrowed when the source needs no unescaping.
    #[inline(always)]
    pub fn as_str(self) -> Result<Option<Cow<'a, str>>, JsonParseError> {
        let (pos, b) = self.at()?;
        if b != b'"' {
            self.cur.skip_value();
            return Ok(None);
        }
        self.cur.advance_next();
        let close = closing_quote_from_next(self.cur.doc, pos, self.cur.cur_pos)?;
        decode_lazy_slice(
            self.cur.doc,
            self.cur.bm.has_ctrl_error,
            self.cur.bm.has_backslash,
            pos,
            close,
        )
        .map(Some)
    }

    /// `Ok(None)` for a non-bool value.
    #[inline]
    pub fn as_bool(self) -> Result<Option<bool>, JsonParseError> {
        let (pos, b) = self.at()?;
        match b {
            b't' | b'T' => {
                self.cur.skip_literal(pos, b"true")?;
                Ok(Some(true))
            }
            b'f' | b'F' => {
                self.cur.skip_literal(pos, b"false")?;
                Ok(Some(false))
            }
            _ => {
                self.cur.skip_value();
                Ok(None)
            }
        }
    }

    /// Parsed number, `Ok(None)` for a non-number value.
    #[inline(always)]
    pub fn as_number(self) -> Result<Option<Number>, JsonParseError> {
        let (pos, b) = self.at()?;
        match b {
            b'-' | b'0'..=b'9' => {
                self.cur.advance_next();
                let end_bound = self.cur.cur_pos;
                let num = parse_number_ptr_bounded(self.cur.doc, pos, end_bound)
                    .map_err(|e| error_at_static(self.cur.doc, pos, e))?;
                Ok(Some(num))
            }
            _ => {
                self.cur.skip_value();
                Ok(None)
            }
        }
    }

    /// The number as `i64`, with `Arena`'s `Value::as_i64` semantics.
    #[inline(always)]
    pub fn as_i64(self) -> Result<Option<i64>, JsonParseError> {
        match self.as_number()? {
            Some(n) => Ok(n.as_i64()),
            None => Ok(None),
        }
    }

    /// The number as `u64`, with `Arena`'s `Value::as_u64` semantics.
    #[inline(always)]
    pub fn as_u64(self) -> Result<Option<u64>, JsonParseError> {
        match self.as_number()? {
            Some(n) => Ok(n.as_u64()),
            None => Ok(None),
        }
    }

    /// The number as `f64`, with `Arena`'s `Value::as_f64` semantics.
    #[inline(always)]
    pub fn as_f64(self) -> Result<Option<f64>, JsonParseError> {
        match self.as_number()? {
            Some(n) => Ok(Some(n.as_f64())),
            None => Ok(None),
        }
    }

    /// Look up a single field key in an object in one zero-allocation pass.
    ///
    /// Runs `f` on the first matching field's value and immediately jumps over
    /// the remaining fields to the closing `}` so parent iteration remains in sync.
    #[inline]
    pub fn find_field_with<R, F>(self, key: &str, f: F) -> Result<Option<R>, JsonParseError>
    where
        F: FnOnce(LazyValue<'_, 'a>) -> Result<R, JsonParseError>,
    {
        let (open_pos, b) = self.at()?;
        if b != b'{' {
            return Err(error_at_static(self.cur.doc, open_pos, "Expected object"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b'}' {
            self.cur.advance_next();
            return Ok(None);
        }
        let has_bs = self.cur.bm.has_backslash;
        let has_ctrl = self.cur.bm.has_ctrl_error;
        let target = key.as_bytes();
        let target_has_bs = target.contains(&b'\\');
        loop {
            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let key_pos = self.cur.cur_pos;
            // SAFETY: `key_pos < self.cur.doc.len()`.
            if unsafe { *self.cur.doc.get_unchecked(key_pos) } != b'"' {
                return Err(error_at_static(self.cur.doc, key_pos, "Expected '\"'"));
            }
            self.cur.advance_next();
            let colon_pos = self.cur.cur_pos;
            let close = closing_quote_from_next(self.cur.doc, key_pos, colon_pos)?;
            if colon_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            if unsafe { *self.cur.doc.get_unchecked(colon_pos) } != b':' {
                return Err(error_at_static(
                    self.cur.doc,
                    colon_pos,
                    "Expected ',' or '}'",
                ));
            }
            self.cur.advance_next();

            let content_start = key_pos + 1;
            let doc = self.cur.doc;
            // SAFETY: `content_start <= close <= doc.len()`.
            let raw = unsafe { doc.get_unchecked(content_start..close) };

            let is_match = Self::key_matches_lazy(
                doc,
                raw,
                content_start,
                target,
                target_has_bs,
                has_bs,
                has_ctrl,
            )?;

            if is_match {
                let vstart_pos = self.cur.cur_pos;
                let res = f(LazyValue {
                    cur: &mut *self.cur,
                })?;
                if self.cur.cur_pos == vstart_pos {
                    self.cur.skip_value();
                }
                finish_container_tail(
                    self.cur,
                    open_pos,
                    b'}',
                    "Unterminated object",
                    "Expected ',' or '}'",
                )?;
                return Ok(Some(res));
            }

            self.cur.skip_value();

            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let sep_pos = self.cur.cur_pos;
            match unsafe { *self.cur.doc.get_unchecked(sep_pos) } {
                b',' => self.cur.advance_next(),
                b'}' => {
                    self.cur.advance_next();
                    return Ok(None);
                }
                _ => {
                    return Err(error_at_static(
                        self.cur.doc,
                        sep_pos,
                        "Expected ',' or '}'",
                    ));
                }
            }
        }
    }

    /// Iterate every element of an array.
    pub fn array_items<F>(self, mut f: F) -> Result<(), JsonParseError>
    where
        F: FnMut(usize, LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (open_pos, b) = self.at()?;
        if b != b'[' {
            return Err(error_at_static(self.cur.doc, open_pos, "Expected array"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b']' {
            self.cur.advance_next();
            return Ok(());
        }
        let mut i = 0usize;
        loop {
            let vstart_pos = self.cur.cur_pos;
            let keep_going = f(
                i,
                LazyValue {
                    cur: &mut *self.cur,
                },
            )?;
            if !keep_going {
                if self.cur.cur_pos == vstart_pos {
                    self.cur.skip_value();
                }
                return finish_container_tail(
                    self.cur,
                    open_pos,
                    b']',
                    "Unterminated array",
                    "Expected ',' or ']'",
                );
            }
            if self.cur.cur_pos == vstart_pos {
                self.cur.skip_value();
            }
            i += 1;

            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated array",
                ));
            }
            let sep_pos = self.cur.cur_pos;
            match unsafe { *self.cur.doc.get_unchecked(sep_pos) } {
                b',' => self.cur.advance_next(),
                b']' => {
                    self.cur.advance_next();
                    return Ok(());
                }
                _ => {
                    return Err(error_at_static(
                        self.cur.doc,
                        sep_pos,
                        "Expected ',' or ']'",
                    ));
                }
            }
        }
    }

    /// Iterate every entry of an object in source order.
    pub fn object_entries<F>(self, mut f: F) -> Result<(), JsonParseError>
    where
        F: FnMut(Cow<'a, str>, LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (open_pos, b) = self.at()?;
        if b != b'{' {
            return Err(error_at_static(self.cur.doc, open_pos, "Expected object"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b'}' {
            self.cur.advance_next();
            return Ok(());
        }
        let has_ctrl = self.cur.bm.has_ctrl_error;
        let has_bs = self.cur.bm.has_backslash;
        loop {
            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let key_pos = self.cur.cur_pos;
            if self.cur.doc[key_pos] != b'"' {
                return Err(error_at_static(self.cur.doc, key_pos, "Expected '\"'"));
            }
            self.cur.advance_next();
            let colon_pos = self.cur.cur_pos;
            let close = closing_quote_from_next(self.cur.doc, key_pos, colon_pos)?;
            if colon_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            if self.cur.doc[colon_pos] != b':' {
                return Err(error_at_static(
                    self.cur.doc,
                    colon_pos,
                    "Expected ',' or '}'",
                ));
            }
            let key = decode_lazy_slice(self.cur.doc, has_ctrl, has_bs, key_pos, close)?;
            self.cur.advance_next();

            let vstart_pos = self.cur.cur_pos;
            let keep_going = f(
                key,
                LazyValue {
                    cur: &mut *self.cur,
                },
            )?;
            if !keep_going {
                if self.cur.cur_pos == vstart_pos {
                    self.cur.skip_value();
                }
                return finish_container_tail(
                    self.cur,
                    open_pos,
                    b'}',
                    "Unterminated object",
                    "Expected ',' or '}'",
                );
            }
            if self.cur.cur_pos == vstart_pos {
                self.cur.skip_value();
            }

            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at_static(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let sep_pos = self.cur.cur_pos;
            match self.cur.doc[sep_pos] {
                b',' => self.cur.advance_next(),
                b'}' => {
                    self.cur.advance_next();
                    return Ok(());
                }
                _ => {
                    return Err(error_at_static(
                        self.cur.doc,
                        sep_pos,
                        "Expected ',' or '}'",
                    ));
                }
            }
        }
    }

    /// Iterate every value of an object in source order without decoding keys.
    pub fn object_values<F>(self, mut f: F) -> Result<(), JsonParseError>
    where
        F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (open_pos, b) = self.at()?;
        if b != b'{' {
            return Err(error_at(self.cur.doc, open_pos, "Expected object"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b'}' {
            self.cur.advance_next();
            return Ok(());
        }
        let has_ctrl = self.cur.bm.has_ctrl_error;
        let doc = self.cur.doc;
        loop {
            if self.cur.cur_pos >= doc.len() {
                return Err(error_at(doc, doc.len(), "Unterminated object"));
            }
            let key_pos = self.cur.cur_pos;
            // SAFETY: `key_pos < doc.len()`.
            if unsafe { *doc.get_unchecked(key_pos) } != b'"' {
                return Err(error_at(doc, key_pos, "Expected '\"'"));
            }
            self.cur.advance_next();
            let colon_pos = self.cur.cur_pos;
            if has_ctrl {
                let close = closing_quote_from_next(doc, key_pos, colon_pos)?;
                let content_start = key_pos + 1;
                if let Some(rel) = find_ctrl_in_slice(&doc[content_start..close]) {
                    return Err(error_at(
                        doc,
                        content_start + rel,
                        "Unescaped control character in string",
                    ));
                }
            }
            if colon_pos >= doc.len() {
                return Err(error_at(doc, doc.len(), "Unterminated object"));
            }
            // SAFETY: `colon_pos < doc.len()`.
            if unsafe { *doc.get_unchecked(colon_pos) } != b':' {
                return Err(error_at(doc, colon_pos, "Expected ',' or '}'"));
            }
            self.cur.advance_next();

            let vstart_pos = self.cur.cur_pos;
            let keep_going = f(LazyValue {
                cur: &mut *self.cur,
            })?;
            if !keep_going {
                if self.cur.cur_pos == vstart_pos {
                    self.cur.skip_value();
                }
                return finish_container_tail(
                    self.cur,
                    open_pos,
                    b'}',
                    "Unterminated object",
                    "Expected ',' or '}'",
                );
            }
            if self.cur.cur_pos == vstart_pos {
                self.cur.skip_value();
            }

            if self.cur.cur_pos >= doc.len() {
                return Err(error_at(doc, doc.len(), "Unterminated object"));
            }
            let sep_pos = self.cur.cur_pos;
            // SAFETY: `sep_pos < doc.len()`.
            match unsafe { *doc.get_unchecked(sep_pos) } {
                b',' => self.cur.advance_next(),
                b'}' => {
                    self.cur.advance_next();
                    return Ok(());
                }
                _ => return Err(error_at(doc, sep_pos, "Expected ',' or '}'")),
            }
        }
    }

    /// Diodic choked traversal using [`SlimBitmasks`]: skips non-matching
    /// values without decompressing a single `u32` token index, and jumps out
    /// immediately on `Ok(false)`.
    pub fn object_entries_choked<F>(
        self,
        choker: &KeyChoker,
        mut f: F,
    ) -> Result<(), JsonParseError>
    where
        F: FnMut(usize, Cow<'a, str>, LazyValue<'_, 'a>) -> Result<bool, JsonParseError>,
    {
        let (open_pos, b) = self.at()?;
        if b != b'{' {
            return Err(error_at(self.cur.doc, open_pos, "Expected object"));
        }
        self.cur.advance_next();
        if self.cur.cur_pos < self.cur.doc.len() && self.cur.doc[self.cur.cur_pos] == b'}' {
            self.cur.advance_next();
            return Ok(());
        }
        let has_bs = self.cur.bm.has_backslash;
        let has_ctrl = self.cur.bm.has_ctrl_error;
        let clean_doc = !has_bs && !has_ctrl;
        loop {
            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let key_pos = self.cur.cur_pos;
            // SAFETY: `key_pos < self.cur.doc.len()`.
            if unsafe { *self.cur.doc.get_unchecked(key_pos) } != b'"' {
                return Err(error_at(self.cur.doc, key_pos, "Expected '\"'"));
            }
            self.cur.advance_next();
            let colon_pos = self.cur.cur_pos;
            let close = closing_quote_from_next(self.cur.doc, key_pos, colon_pos)?;
            if colon_pos >= self.cur.doc.len() {
                return Err(error_at(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            if unsafe { *self.cur.doc.get_unchecked(colon_pos) } != b':' {
                return Err(error_at(self.cur.doc, colon_pos, "Expected ',' or '}'"));
            }
            self.cur.advance_next();

            let content_start = key_pos + 1;
            let doc: &'a [u8] = self.cur.doc;
            // SAFETY: `content_start <= close <= doc.len()`.
            let raw = unsafe { doc.get_unchecked(content_start..close) };
            let matched = if clean_doc {
                choker.match_bytes(raw).map(|slot| {
                    // SAFETY: `clean_doc` + `&'a str` input means no escapes or invalid UTF-8.
                    let cow = Cow::Borrowed(unsafe { str::from_utf8_unchecked(raw) });
                    (slot, cow)
                })
            } else {
                if has_ctrl && let Some(rel) = find_ctrl_in_slice(raw) {
                    return Err(error_at(
                        doc,
                        content_start + rel,
                        "Unescaped control character in string",
                    ));
                }
                if !has_bs || find_backslash_swar(raw).is_none() {
                    choker.match_bytes(raw).map(|slot| {
                        // SAFETY: no escapes inside `&doc[content_start..close]`.
                        let cow = Cow::Borrowed(unsafe { str::from_utf8_unchecked(raw) });
                        (slot, cow)
                    })
                } else {
                    let cow: Cow<'_, str> =
                        decode_string(raw, content_start, doc).map(Cow::Owned)?;
                    choker.match_bytes(cow.as_bytes()).map(|slot| (slot, cow))
                }
            };

            if let Some((slot, key_cow)) = matched {
                let vstart_pos = self.cur.cur_pos;
                let keep_going = f(
                    slot,
                    key_cow,
                    LazyValue {
                        cur: &mut *self.cur,
                    },
                )?;
                if !keep_going {
                    if self.cur.cur_pos == vstart_pos {
                        self.cur.skip_value();
                    }
                    return finish_container_tail(
                        self.cur,
                        open_pos,
                        b'}',
                        "Unterminated object",
                        "Expected ',' or '}'",
                    );
                }
                if self.cur.cur_pos == vstart_pos {
                    self.cur.skip_value();
                }
            } else {
                self.cur.skip_value();
            }

            if self.cur.cur_pos >= self.cur.doc.len() {
                return Err(error_at(
                    self.cur.doc,
                    self.cur.doc.len(),
                    "Unterminated object",
                ));
            }
            let sep_pos = self.cur.cur_pos;
            match unsafe { *self.cur.doc.get_unchecked(sep_pos) } {
                b',' => self.cur.advance_next(),
                b'}' => {
                    self.cur.advance_next();
                    return Ok(());
                }
                _ => return Err(error_at(self.cur.doc, sep_pos, "Expected ',' or '}'")),
            }
        }
    }

    /// Serialise the value as compact JSON, byte-identical to `Arena` `to_string`.
    pub fn to_compact_string(self) -> Result<String, JsonParseError> {
        let cur = self.cur;
        let mini = Mini::parse_lazy(cur, 0)?;
        let mut keys: Vec<&str> = Vec::new();
        mini.collect_keys(&mut keys);
        let ranks = first_string_positions_slim(cur.doc, &cur.bm, &keys);
        let mut rank_of: BTreeMap<&str, usize> = BTreeMap::new();
        for (k, r) in keys.iter().zip(ranks) {
            rank_of.entry(*k).or_insert(r);
        }
        let mut out = String::new();
        mini.write_ordered(&rank_of, &mut out);
        Ok(out)
    }
}

impl<'a> Mini<'a> {
    fn parse_lazy(cur: &mut LazyOndemand<'a>, depth: u32) -> Result<Self, JsonParseError> {
        let (pos, b) = LazyValue { cur: &mut *cur }.at()?;
        if (b == b'{' || b == b'[') && depth >= MAX_DEPTH {
            return Err(error_at_static(cur.doc, pos, "Nesting too deep"));
        }
        match b {
            b'{' => {
                let mut entries = Vec::new();
                LazyValue { cur }.object_entries(|k, child| {
                    entries.push((k, Mini::parse_lazy(child.cur, depth + 1)?));
                    Ok(true)
                })?;
                Ok(Mini::Obj(entries))
            }
            b'[' => {
                let mut items = Vec::new();
                LazyValue { cur }.array_items(|_, child| {
                    items.push(Mini::parse_lazy(child.cur, depth + 1)?);
                    Ok(true)
                })?;
                Ok(Mini::Arr(items))
            }
            b'"' => {
                let s = LazyValue { cur }
                    .as_str()?
                    .ok_or_else(|| error_at_static(cur.doc, pos, "Expected string"))?;
                Ok(Mini::Str(s))
            }
            b't' | b'f' => {
                let v = LazyValue { cur }
                    .as_bool()?
                    .ok_or_else(|| error_at_static(cur.doc, pos, "Expected boolean"))?;
                Ok(Mini::Bool(v))
            }
            b'n' => {
                cur.skip_literal(pos, b"null")?;
                Ok(Mini::Null)
            }
            b'-' | b'0'..=b'9' => {
                let n = LazyValue { cur }
                    .as_number()?
                    .ok_or_else(|| error_at_static(cur.doc, pos, "Expected number"))?;
                Ok(Mini::Num(n))
            }
            _ => Err(error_at(
                cur.doc,
                pos,
                format!("Unexpected character '{}'", b as char),
            )),
        }
    }
}

#[cfg(test)]
mod tests;
