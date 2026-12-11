// SPDX-License-Identifier: Apache-2.0

//! Stage 2 of the jtanukison two-stage parser: walks the [`CompactIndex`] and
//! populates an [`Arena`].

use alloc::format;
use alloc::string::String;
use core::str;

use super::json_scan::{self, CompactIndex, SlimBitmasks};
use super::numparse::parse_number_fast;
use super::parser::JsonParseError;
use super::value::{Arena, Value};

/// Nesting limit: a document deeper than this is rejected.
const MAX_DEPTH: u32 = 128;

const MAX_SHAPE_KEYS: usize = 16;

/// Last-object schema key cache for homogeneous object arrays and NDJSON.
///
/// Maps field position `0..MAX_SHAPE_KEYS` to `(prev_start, prev_len, str_id)`.
/// Every hit verifies exact slice equality against `bytes` before returning the
/// cached string index, guaranteeing 0 false positives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShapeCache {
    entries: [(u32, u32, usize); MAX_SHAPE_KEYS],
    len: usize,
}

impl Default for ShapeCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeCache {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            entries: [(0, 0, 0); MAX_SHAPE_KEYS],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn lookup(
        &self,
        bytes: &[u8],
        start: usize,
        close: usize,
        field_idx: usize,
    ) -> Option<usize> {
        if field_idx >= self.len {
            return None;
        }
        let (prev_start, prev_len, id) = self.entries[field_idx];
        let key_len = close - start;
        if key_len != prev_len as usize {
            return None;
        }
        let ps = prev_start as usize;
        // SAFETY: `ps + key_len <= bytes.len()` from an earlier valid string slice,
        // and `start + key_len == close <= bytes.len()`.
        let prev = unsafe { bytes.get_unchecked(ps..ps + key_len) };
        let cur = unsafe { bytes.get_unchecked(start..close) };
        if prev == cur { Some(id) } else { None }
    }

    #[inline(always)]
    pub(crate) fn record(&mut self, start: usize, len: usize, id: usize, field_idx: usize) {
        if field_idx < MAX_SHAPE_KEYS {
            self.entries[field_idx] = (start as u32, len as u32, id);
            if field_idx >= self.len {
                self.len = field_idx + 1;
            }
        }
    }
}

/// Reusable Stage-1 scratch buffer for zero-overhead repeated parses.
#[derive(Clone, Debug, Default)]
pub struct ParserScratch {
    pub(crate) index: CompactIndex,
    pub(crate) slim_bitmasks: SlimBitmasks,
}

impl ParserScratch {
    /// Create an empty scratch buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a scratch buffer sized for documents up to `bytes_len` bytes.
    #[must_use]
    pub fn with_capacity(bytes_len: usize) -> Self {
        Self {
            index: CompactIndex::with_capacity(bytes_len),
            slim_bitmasks: SlimBitmasks::with_capacity(bytes_len),
        }
    }
}

/// Parse `input` into a fresh [`Arena`] using a reusable [`ParserScratch`].
pub fn parse_with_scratch(
    input: &str,
    scratch: &mut ParserScratch,
) -> Result<Arena, JsonParseError> {
    let bytes = input.as_bytes();
    if bytes.len() >= u32::MAX as usize {
        return Err(error_at_static(
            &[],
            0,
            "Input exceeds maximum supported size (4 GiB - 1)",
        ));
    }
    json_scan::scan_compact_light_into(bytes, &mut scratch.index);
    if scratch.index.end_in_string {
        return Err(error_at(bytes, 0, "Unterminated string"));
    }
    let tokens = &scratch.index.tokens;
    if tokens.is_empty() {
        return Err(error_at(bytes, bytes.len(), "Unexpected end of input"));
    }
    let n_est = tokens.len() / 2;
    let est_strings = (tokens.len() / 8).clamp(8, 2048);
    let mut arena = Arena::with_capacity(n_est, est_strings, tokens.len() / 8);
    arena.set_source_hint(bytes.len());
    {
        let mut parser = Parser {
            bytes,
            index: &scratch.index,
            tokens,
            tok_idx: 0,
            depth: 0,
            arena: &mut arena,
            shape: ShapeCache::new(),
        };
        let v = parser.parse_value()?;
        if parser.tok_idx < parser.tokens.len() {
            let pos = parser.tokens[parser.tok_idx] as usize;
            return Err(error_at(bytes, pos, "Unexpected content after JSON value"));
        }
        arena.set_root(v);
    }
    Ok(arena)
}

/// Parse `input` by walking the compact structural index into a fresh arena.
pub(super) fn parse_indexed(input: &str) -> Result<Arena, JsonParseError> {
    let mut scratch = ParserScratch::with_capacity(input.len());
    parse_with_scratch(input, &mut scratch)
}

struct Parser<'a, 'b> {
    bytes: &'a [u8],
    index: &'a CompactIndex,
    tokens: &'a [u32],
    tok_idx: usize,
    depth: u32,
    arena: &'b mut Arena,
    shape: ShapeCache,
}

impl<'a, 'b> Parser<'a, 'b> {
    #[inline]
    fn cur_pos(&self) -> usize {
        self.tokens
            .get(self.tok_idx)
            .copied()
            .map(|p| p as usize)
            .unwrap_or(self.bytes.len())
    }

    #[inline]
    fn error_at_pos(&self, pos: usize, msg: impl Into<String>) -> JsonParseError {
        error_at(self.bytes, pos, msg)
    }

    fn parse_value(&mut self) -> Result<Value, JsonParseError> {
        if self.tok_idx >= self.tokens.len() {
            return Err(self.error_at_pos(self.bytes.len(), "Unexpected end of input"));
        }
        let pos = self.tokens[self.tok_idx] as usize;
        let b = self.bytes[pos];

        if (b == b'[' || b == b'{') && self.depth >= MAX_DEPTH {
            return Err(self.error_at_pos(pos, "Nesting too deep"));
        }

        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string(pos).map(Value::String),
            b't' | b'T' => self.parse_literal(pos, b"true", Value::Bool(true)),
            b'f' | b'F' => self.parse_literal(pos, b"false", Value::Bool(false)),
            b'n' | b'N' => self.parse_literal(pos, b"null", Value::Null),
            b'-' | b'0'..=b'9' => self.parse_number(pos),
            _ => Err(self.error_at_pos(pos, format!("Unexpected character '{}'", b as char))),
        }
    }

    fn parse_array(&mut self) -> Result<Value, JsonParseError> {
        self.tok_idx += 1;
        self.depth += 1;
        let arr_idx = self.arena.push_array();

        if self.tok_idx < self.tokens.len()
            && self.bytes[self.tokens[self.tok_idx] as usize] == b']'
        {
            self.tok_idx += 1;
            self.depth -= 1;
            return Ok(Value::Array(arr_idx));
        }

        loop {
            let v = self.parse_value()?;
            self.arena.push_array_value(arr_idx, v);
            if self.tok_idx >= self.tokens.len() {
                return Err(self.error_at_pos(self.bytes.len(), "Unterminated array"));
            }
            let pos = self.tokens[self.tok_idx] as usize;
            match self.bytes[pos] {
                b',' => self.tok_idx += 1,
                b']' => {
                    self.tok_idx += 1;
                    self.depth -= 1;
                    return Ok(Value::Array(arr_idx));
                }
                _ => return Err(self.error_at_pos(pos, "Expected ',' or ']'")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, JsonParseError> {
        self.tok_idx += 1;
        self.depth += 1;
        let obj_idx = self.arena.push_object();

        if self.tok_idx < self.tokens.len()
            && self.bytes[self.tokens[self.tok_idx] as usize] == b'}'
        {
            self.tok_idx += 1;
            self.depth -= 1;
            return Ok(Value::Object(obj_idx));
        }

        let mut field_idx = 0usize;
        loop {
            if self.tok_idx >= self.tokens.len() {
                return Err(self.error_at_pos(self.bytes.len(), "Unterminated object"));
            }
            let key_pos = self.tokens[self.tok_idx] as usize;
            if self.bytes[key_pos] != b'"' {
                return Err(self.error_at_pos(key_pos, "Expected '\"'"));
            }
            let key_idx = self.parse_object_key(key_pos, field_idx)?;
            field_idx += 1;

            if self.tok_idx >= self.tokens.len() {
                return Err(self.error_at_pos(self.bytes.len(), "Unterminated object"));
            }
            let colon_pos = self.tokens[self.tok_idx] as usize;
            if self.bytes[colon_pos] != b':' {
                return Err(self.error_at_pos(colon_pos, "Expected ',' or '}'"));
            }
            self.tok_idx += 1;

            let value = self.parse_value()?;
            self.arena.insert_object(obj_idx, key_idx, value);

            if self.tok_idx >= self.tokens.len() {
                return Err(self.error_at_pos(self.bytes.len(), "Unterminated object"));
            }
            let sep_pos = self.tokens[self.tok_idx] as usize;
            match self.bytes[sep_pos] {
                b',' => self.tok_idx += 1,
                b'}' => {
                    self.tok_idx += 1;
                    self.depth -= 1;
                    return Ok(Value::Object(obj_idx));
                }
                _ => return Err(self.error_at_pos(sep_pos, "Expected ',' or '}'")),
            }
        }
    }

    #[inline]
    fn parse_object_key(&mut self, open: usize, field_idx: usize) -> Result<usize, JsonParseError> {
        debug_assert_eq!(self.bytes[open], b'"');
        self.tok_idx += 1;
        let close = self
            .index
            .next_quote_after(open)
            .ok_or_else(|| self.error_at_pos(open, "Unterminated string"))?;
        let content_start = open + 1;
        if self.index.has_ctrl_error
            && let Some(ctrl_pos) = self.index.span_first_ctrl(content_start, close)
        {
            return Err(self.error_at_pos(ctrl_pos, "Unescaped control character in string"));
        }
        if !self.index.span_has_backslash(content_start, close) {
            if let Some(cached) = self
                .shape
                .lookup(self.bytes, content_start, close, field_idx)
            {
                return Ok(cached);
            }
            let content = &self.bytes[content_start..close];
            // SAFETY: `self.bytes` came from `&str` (valid UTF-8) and both
            // delimiters are ASCII `"` bytes, so `content` is valid UTF-8.
            let s = unsafe { str::from_utf8_unchecked(content) };
            let id = self.arena.intern_str(s);
            self.shape
                .record(content_start, content.len(), id, field_idx);
            return Ok(id);
        }
        let decoded = decode_string_trusted_utf8(
            &self.bytes[content_start..close],
            content_start,
            self.bytes,
        )?;
        Ok(self.arena.intern(decoded))
    }

    #[inline]
    fn parse_string(&mut self, open: usize) -> Result<usize, JsonParseError> {
        debug_assert_eq!(self.bytes[open], b'"');
        self.tok_idx += 1;
        let close = self
            .index
            .next_quote_after(open)
            .ok_or_else(|| self.error_at_pos(open, "Unterminated string"))?;
        let content_start = open + 1;
        if self.index.has_ctrl_error
            && let Some(ctrl_pos) = self.index.span_first_ctrl(content_start, close)
        {
            return Err(self.error_at_pos(ctrl_pos, "Unescaped control character in string"));
        }
        let content = &self.bytes[content_start..close];
        if !self.index.span_has_backslash(content_start, close) {
            // SAFETY: `self.bytes` came from `&str` (valid UTF-8) and both
            // delimiters are ASCII `"` bytes, so `content` is valid UTF-8.
            let s = unsafe { str::from_utf8_unchecked(content) };
            return Ok(self.arena.intern_str(s));
        }
        let decoded = decode_string_trusted_utf8(content, content_start, self.bytes)?;
        Ok(self.arena.intern(decoded))
    }

    #[inline]
    fn parse_literal(
        &mut self,
        pos: usize,
        needle: &[u8],
        value: Value,
    ) -> Result<Value, JsonParseError> {
        self.tok_idx += 1;
        let end_bound = self.cur_pos();
        let n = needle.len();
        if end_bound - pos >= n
            && &self.bytes[pos..pos + n] == needle
            && self.bytes[pos + n..end_bound]
                .iter()
                .all(|&b| json_scan::is_whitespace(b))
        {
            Ok(value)
        } else {
            Err(self.error_at_pos(
                pos,
                format!("Unexpected character '{}'", self.bytes[pos] as char),
            ))
        }
    }

    #[inline]
    fn parse_number(&mut self, pos: usize) -> Result<Value, JsonParseError> {
        self.tok_idx += 1;
        let mut end = self.cur_pos();
        while end > pos && json_scan::is_whitespace(self.bytes[end - 1]) {
            end -= 1;
        }
        let text = &self.bytes[pos..end];
        let num = parse_number_fast(text).map_err(|e| JsonParseError {
            message: String::from(e),
            line: line_of(self.bytes, pos),
            col: col_of(self.bytes, pos),
        })?;
        Ok(Value::Number(num))
    }
}

/// SWAR scan for the first `b'\\'` or byte `< 0x20` inside `slice`, returning its relative offset.
#[inline(always)]
pub(crate) fn find_backslash_or_ctrl_swar(slice: &[u8]) -> Option<usize> {
    let len = slice.len();
    if len == 0 {
        return None;
    }
    let ptr = slice.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let word = u64::from_le(unsafe { (ptr.add(i) as *const u64).read_unaligned() });
        let eq_bs = word ^ 0x5C5C_5C5C_5C5C_5C5C;
        let has_bs = eq_bs.wrapping_sub(0x0101_0101_0101_0101) & !eq_bs;
        // Bytes >= 0x20 never borrow on `- 0x20`, so the lowest lane `< 0x20` is exact.
        let has_ctrl = word.wrapping_sub(0x2020_2020_2020_2020) & !word;
        let zero = (has_bs | has_ctrl) & 0x8080_8080_8080_8080;
        if zero != 0 {
            return Some(i + ((zero.trailing_zeros() >> 3) as usize));
        }
        i += 8;
    }
    while i < len {
        if slice[i] == b'\\' || slice[i] < 0x20 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// SWAR scan for the first `b'\\'` inside `slice`, returning its relative offset.
#[inline(always)]
pub(crate) fn find_backslash_swar(slice: &[u8]) -> Option<usize> {
    let len = slice.len();
    if len == 0 {
        return None;
    }
    let ptr = slice.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let word = u64::from_le(unsafe { (ptr.add(i) as *const u64).read_unaligned() });
        let eq = word ^ 0x5C5C_5C5C_5C5C_5C5C;
        let zero = eq.wrapping_sub(0x0101_0101_0101_0101) & !eq & 0x8080_8080_8080_8080;
        if zero != 0 {
            return Some(i + ((zero.trailing_zeros() >> 3) as usize));
        }
        i += 8;
    }
    while i < len {
        if slice[i] == b'\\' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Find the first byte `<= 0x1F` inside `slice`, returning its relative offset.
#[cold]
pub(crate) fn find_ctrl_in_slice(slice: &[u8]) -> Option<usize> {
    slice.iter().position(|&b| b < 0x20)
}

/// Core escape decoder writing valid UTF-8 bytes directly into `out`.
///
/// When `validate_utf8` is false, caller guarantees clean non-escaped chunks of
/// `content` are already valid UTF-8 (e.g., when sliced from `&str` delimited by
/// ASCII quotes/backslashes).
const HEX_NIBBLE: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = b - b'0';
        b += 1;
    }
    let mut b = b'a';
    while b <= b'f' {
        t[b as usize] = b - b'a' + 10;
        b += 1;
    }
    let mut b = b'A';
    while b <= b'F' {
        t[b as usize] = b - b'A' + 10;
        b += 1;
    }
    t
};

#[inline(always)]
pub(crate) fn parse_hex4(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 {
        return None;
    }
    let d0 = HEX_NIBBLE[bytes[0] as usize];
    let d1 = HEX_NIBBLE[bytes[1] as usize];
    let d2 = HEX_NIBBLE[bytes[2] as usize];
    let d3 = HEX_NIBBLE[bytes[3] as usize];
    if (d0 | d1 | d2 | d3) & 0x80 != 0 {
        return None;
    }
    Some((u32::from(d0) << 12) | (u32::from(d1) << 8) | (u32::from(d2) << 4) | u32::from(d3))
}

#[inline]
pub(crate) fn unescape_into_bytes(
    content: &[u8],
    content_start: usize,
    full: &[u8],
    first_interesting: usize,
    validate_utf8: bool,
    out: &mut alloc::vec::Vec<u8>,
) -> Result<(), JsonParseError> {
    out.reserve(content.len());
    let mut i = first_interesting;
    let mut chunk_start = 0usize;
    let push_clean =
        |slice: &[u8], dst: &mut alloc::vec::Vec<u8>, cs: usize| -> Result<(), JsonParseError> {
            if validate_utf8 && str::from_utf8(slice).is_err() {
                return Err(error_at(
                    full,
                    content_start + cs,
                    "Invalid UTF-8 in string",
                ));
            }
            dst.extend_from_slice(slice);
            Ok(())
        };

    while i < content.len() {
        let b = content[i];
        if b == b'\\' {
            if chunk_start < i {
                push_clean(&content[chunk_start..i], out, chunk_start)?;
            }
            if i + 1 >= content.len() {
                return Err(error_at(full, content_start + i, "Unterminated escape"));
            }
            let esc = content[i + 1];
            if esc == b'u' {
                let after_escape = i + 2;
                if content.len() < after_escape + 4 {
                    return Err(error_at(
                        full,
                        content_start + i,
                        "Incomplete unicode escape",
                    ));
                }
                let cp = parse_hex4(&content[after_escape..after_escape + 4]).ok_or_else(|| {
                    error_at(full, content_start + after_escape, "Invalid hex digit")
                })?;
                let mut utf8_buf = [0u8; 4];
                if let Some(c) = char::from_u32(cp) {
                    out.extend_from_slice(c.encode_utf8(&mut utf8_buf).as_bytes());
                    i = after_escape + 4;
                    chunk_start = i;
                } else if (0xD800..=0xDFFF).contains(&cp) {
                    if !(0xD800..=0xDBFF).contains(&cp) {
                        return Err(error_at(full, content_start + i, "Invalid high surrogate"));
                    }
                    if content.len() < after_escape + 4 + 6
                        || content[after_escape + 4] != b'\\'
                        || content[after_escape + 5] != b'u'
                    {
                        return Err(error_at(full, content_start + i, "Expected low surrogate"));
                    }
                    let lo = parse_hex4(&content[after_escape + 6..after_escape + 10]).ok_or_else(
                        || error_at(full, content_start + after_escape + 6, "Invalid hex digit"),
                    )?;
                    if !(0xDC00..=0xDFFF).contains(&lo) {
                        return Err(error_at(full, content_start + i, "Invalid low surrogate"));
                    }
                    let full_cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    match char::from_u32(full_cp) {
                        Some(c) => out.extend_from_slice(c.encode_utf8(&mut utf8_buf).as_bytes()),
                        None => {
                            return Err(error_at(
                                full,
                                content_start + i,
                                "Invalid surrogate pair",
                            ));
                        }
                    }
                    i = after_escape + 10;
                    chunk_start = i;
                } else {
                    return Err(error_at(
                        full,
                        content_start + i,
                        "Invalid unicode codepoint",
                    ));
                }
                if let Some(rel) = find_backslash_or_ctrl_swar(&content[i..]) {
                    i += rel;
                } else {
                    i = content.len();
                }
                continue;
            }
            let decoded_byte = match esc {
                b'"' => b'"',
                b'\\' => b'\\',
                b'/' => b'/',
                b'b' => 0x08,
                b'f' => 0x0C,
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                other => {
                    return Err(error_at(
                        full,
                        content_start + i,
                        format!("Invalid escape \\{}", other as char),
                    ));
                }
            };
            out.push(decoded_byte);
            i += 2;
            chunk_start = i;
            if let Some(rel) = find_backslash_or_ctrl_swar(&content[i..]) {
                i += rel;
            } else {
                i = content.len();
            }
        } else if b < 0x20 {
            return Err(error_at(
                full,
                content_start + i,
                "Unescaped control character in string",
            ));
        } else {
            i += 1;
        }
    }
    if chunk_start < content.len() {
        push_clean(&content[chunk_start..], out, chunk_start)?;
    }
    Ok(())
}

/// Decode the bytes between two quote positions into a `String`, validating UTF-8.
pub(super) fn decode_string(
    content: &[u8],
    content_start: usize,
    full: &[u8],
) -> Result<String, JsonParseError> {
    let first_interesting = find_backslash_or_ctrl_swar(content);
    let Some(escapes_from) = first_interesting else {
        let s = str::from_utf8(content)
            .map_err(|_| error_at(full, content_start, "Invalid UTF-8 in string"))?;
        return Ok(String::from(s));
    };

    let mut out = alloc::vec::Vec::with_capacity(content.len());
    unescape_into_bytes(content, content_start, full, escapes_from, true, &mut out)?;
    // SAFETY: `unescape_into_bytes(..., validate_utf8 = true, ...)` validates every non-escape
    // chunk via `str::from_utf8` and pushes only valid UTF-8 sequences.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// Decode string bytes already sliced from a validated `&str` (skips redundant UTF-8 check).
pub(super) fn decode_string_trusted_utf8(
    content: &[u8],
    content_start: usize,
    full: &[u8],
) -> Result<String, JsonParseError> {
    let first_interesting = find_backslash_or_ctrl_swar(content);
    let Some(escapes_from) = first_interesting else {
        // SAFETY: `full` is valid UTF-8 and delimiters are ASCII `"` bytes.
        let s = unsafe { str::from_utf8_unchecked(content) };
        return Ok(String::from(s));
    };

    let mut out = alloc::vec::Vec::with_capacity(content.len());
    unescape_into_bytes(content, content_start, full, escapes_from, false, &mut out)?;
    // SAFETY: clean slices come from valid UTF-8 and escapes push valid UTF-8.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// Parse a number from a single number token byte slice.
pub(super) fn parse_number_text(text: &[u8]) -> Result<Value, String> {
    parse_number_fast(text)
        .map(Value::Number)
        .map_err(String::from)
}

/// Build a `JsonParseError` anchored at `pos`.
#[cold]
#[inline(never)]
pub(crate) fn error_at(bytes: &[u8], pos: usize, msg: impl Into<String>) -> JsonParseError {
    JsonParseError {
        message: msg.into(),
        line: line_of(bytes, pos),
        col: col_of(bytes, pos),
    }
}

/// Build a `JsonParseError` from a static message slice without inline string construction.
#[cold]
#[inline(never)]
pub(crate) fn error_at_static(bytes: &[u8], pos: usize, msg: &'static str) -> JsonParseError {
    JsonParseError {
        message: String::from(msg),
        line: line_of(bytes, pos),
        col: col_of(bytes, pos),
    }
}

fn line_of(bytes: &[u8], pos: usize) -> usize {
    let end = pos.min(bytes.len());
    let mut line = 1;
    for &b in &bytes[..end] {
        if b == b'\n' {
            line += 1;
        }
    }
    line
}

fn col_of(bytes: &[u8], pos: usize) -> usize {
    let end = pos.min(bytes.len());
    let mut col = 1;
    for &b in &bytes[..end] {
        if b == b'\n' {
            col = 1;
        } else {
            col += 1;
        }
    }
    col
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;
    use crate::parse;
    use crate::value::Number;

    #[test]
    fn number_text_parses_integers() {
        assert_eq!(
            parse_number_text(b"0").unwrap(),
            Value::Number(Number::I64(0))
        );
        assert_eq!(
            parse_number_text(b"42").unwrap(),
            Value::Number(Number::I64(42))
        );
        assert_eq!(
            parse_number_text(b"9007199254740993").unwrap(),
            Value::Number(Number::I64(9007199254740993))
        );
        assert_eq!(
            parse_number_text(b"-9223372036854775808").unwrap(),
            Value::Number(Number::I64(i64::MIN))
        );
        assert_eq!(
            parse_number_text(b"18446744073709551615").unwrap(),
            Value::Number(Number::U64(u64::MAX))
        );
    }

    #[test]
    fn number_text_rejects_leading_zero() {
        assert!(parse_number_text(b"01").is_err());
        assert!(parse_number_text(b"-01").is_err());
    }

    #[test]
    fn number_text_rejects_overflow() {
        assert!(parse_number_text(b"1e400").is_err());
    }

    #[test]
    fn decode_string_plain_ascii() {
        let bytes = b"hello world";
        let s = decode_string(bytes, 0, bytes).unwrap();
        assert_eq!(s, "hello world");
    }

    #[test]
    fn decode_string_with_escapes() {
        let bytes = b"hello\\nworld";
        let s = decode_string(bytes, 0, bytes).unwrap();
        assert_eq!(s, "hello\nworld");
    }

    #[test]
    fn decode_string_surrogate_pair() {
        let bytes = b"\\uD83D\\uDE00";
        let s = decode_string(bytes, 0, bytes).unwrap();
        assert_eq!(s, "\u{1F600}");
    }

    #[test]
    fn plain_string_literal_is_interned() {
        let arena = parse(r#"{"abc":1}"#).unwrap();
        assert_eq!(arena.strings(), &["abc".to_string()]);
    }

    #[test]
    fn escaped_key_is_interned_without_leak() {
        let arena = parse(r#"{"a\"b":1}"#).unwrap();
        assert_eq!(arena.strings(), &[r#"a"b"#.to_string()]);
    }

    #[test]
    fn unicode_escape_rejects_plus_sign() {
        assert!(parse(r#""\u+041""#).is_err());
        assert!(parse(r#""\uD83D\u+C00""#).is_err());
    }
}
