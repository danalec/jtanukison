// SPDX-License-Identifier: Apache-2.0

//! RFC 6901 JSON Pointer and RFC 9535 JSONPath query support across all `jtanukison` models (`#![no_std]` + `alloc`).
//!
//! Supported models:
//! - [`Tape`] and [`TapeValue`] (`at_pointer`, `at_path`, `query_path`, `query_compiled`)
//! - [`FlatArena`] and [`FlatValue`] (`at_pointer`, `at_pointer_root`, `at_path`, `query_path`, `query_compiled`)
//! - [`Arena`] and [`Value`] (`at_pointer`, `at_pointer_root`, `at_path`, `query_path`, `query_compiled`)
//! - [`LazyValue`] over [`SlimBitmasks`](crate::json_scan::SlimBitmasks) (`at_pointer`, `at_path`, `for_each_at_path`, `for_each_at_compiled`)
//! - [`ondemand::Value`](crate::ondemand::Value) (`at_pointer`, `at_path`)
//!
//! ```rust
//! use jtanukison::{parse_tape, CompiledJsonPath, QueryError};
//!
//! let tape = parse_tape(r#"{"users":[{"name":"ada"},{"name":"lin"}]}"#)?;
//! assert_eq!(tape.at_pointer("/users/0/name")?.as_str(), Some("ada"));
//! assert_eq!(tape.at_path("$.users[1].name")?.as_str(), Some("lin"));
//!
//! let compiled = CompiledJsonPath::parse("$.users[*].name")?;
//! let hits = tape.query_compiled(&compiled);
//! assert_eq!(hits.len(), 2);
//! assert_eq!(hits[0].as_str(), Some("ada"));
//! assert_eq!(hits[1].as_str(), Some("lin"));
//! # Ok::<(), QueryError>(())
//! ```

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::ondemand::{LazyOndemand, LazyValue, Ondemand, Value as OndemandValue};
use crate::parser::JsonParseError;
use crate::tape::{FlatArena, FlatValue, LEN28_MASK, TAG_ARRAY, TAG_OBJECT, Tape, TapeValue};
use crate::value::{Arena, Value};

/// Errors produced when parsing or evaluating a JSON Pointer or JSONPath query.
#[derive(Clone, Debug)]
pub enum QueryError {
    /// Malformed RFC 6901 JSON Pointer syntax (e.g. missing leading `'/'` or invalid `'~'` escape).
    InvalidPointer(String),
    /// Malformed JSONPath expression or unsupported single-value path.
    InvalidPath(String),
    /// Referenced object key does not exist.
    NoSuchField(String),
    /// Referenced array index is out of bounds.
    IndexOutOfBounds { index: usize, len: usize },
    /// Expected an object or array at this step, found a different JSON type.
    IncorrectType { expected: &'static str },
    /// Underlying JSON parse error encountered during lazy/streaming traversal.
    ParseError(JsonParseError),
}

impl From<JsonParseError> for QueryError {
    #[inline]
    fn from(err: JsonParseError) -> Self {
        Self::ParseError(err)
    }
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPointer(msg) => write!(f, "Invalid JSON Pointer: {msg}"),
            Self::InvalidPath(msg) => write!(f, "Invalid JSONPath: {msg}"),
            Self::NoSuchField(field) => write!(f, "No such field: '{field}'"),
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "Index {index} out of bounds for array of length {len}")
            }
            Self::IncorrectType { expected } => write!(f, "Incorrect type: expected {expected}"),
            Self::ParseError(err) => write!(f, "JSON parse error: {err}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for QueryError {}

impl QueryError {
    #[inline]
    fn is_match_miss(&self) -> bool {
        matches!(
            self,
            Self::NoSuchField(_) | Self::IndexOutOfBounds { .. } | Self::IncorrectType { .. }
        )
    }
}

// ============================================================================
// RFC 6901 JSON Pointer parser
// ============================================================================

/// Iterator yielding decoded reference tokens from an RFC 6901 JSON Pointer.
struct PointerIter<'a> {
    rest: &'a str,
}

impl<'a> PointerIter<'a> {
    #[inline]
    fn new(pointer: &'a str) -> Result<Self, QueryError> {
        if pointer.is_empty() {
            return Ok(Self { rest: "" });
        }
        if !pointer.starts_with('/') {
            return Err(QueryError::InvalidPointer(String::from(
                "non-empty JSON Pointer must start with '/'",
            )));
        }
        Ok(Self { rest: pointer })
    }
}

impl<'a> Iterator for PointerIter<'a> {
    type Item = Result<Cow<'a, str>, QueryError>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let after_slash = &self.rest[1..];
        let (raw, remaining) = match after_slash.find('/') {
            Some(idx) => (&after_slash[..idx], &after_slash[idx..]),
            None => (after_slash, ""),
        };
        self.rest = remaining;
        Some(decode_pointer_token(raw))
    }
}

#[inline]
fn decode_pointer_token(raw: &str) -> Result<Cow<'_, str>, QueryError> {
    if !raw.contains('~') {
        return Ok(Cow::Borrowed(raw));
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    let mut chunk_start = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'~' {
            out.push_str(&raw[chunk_start..i]);
            if i + 1 >= bytes.len() {
                return Err(QueryError::InvalidPointer(String::from(
                    "trailing '~' in reference token",
                )));
            }
            match bytes[i + 1] {
                b'0' => out.push('~'),
                b'1' => out.push('/'),
                other => {
                    return Err(QueryError::InvalidPointer(format!(
                        "invalid escape '~{}' in reference token",
                        other as char
                    )));
                }
            }
            i += 2;
            chunk_start = i;
        } else {
            i += 1;
        }
    }
    if chunk_start < raw.len() {
        out.push_str(&raw[chunk_start..]);
    }
    Ok(Cow::Owned(out))
}

#[inline]
fn parse_pointer_array_index(token: &str, len_hint: Option<usize>) -> Result<usize, QueryError> {
    if token == "-" {
        let len = len_hint.unwrap_or(0);
        return Err(QueryError::IndexOutOfBounds { index: len, len });
    }
    if token.is_empty() {
        return Err(QueryError::IncorrectType {
            expected: "non-negative integer array index",
        });
    }
    let bytes = token.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err(QueryError::IncorrectType {
            expected: "canonical array index without leading zero",
        });
    }
    let mut idx = 0usize;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return Err(QueryError::IncorrectType {
                expected: "non-negative integer array index",
            });
        }
        idx = idx
            .checked_mul(10)
            .and_then(|v| v.checked_add(usize::from(d)))
            .ok_or_else(|| QueryError::IndexOutOfBounds {
                index: usize::MAX,
                len: len_hint.unwrap_or(0),
            })?;
    }
    Ok(idx)
}

#[inline]
fn append_pointer_token(out: &mut String, key: &str) {
    out.push('/');
    if !key.contains(['~', '/']) {
        out.push_str(key);
        return;
    }
    for ch in key.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            _ => out.push(ch),
        }
    }
}

// ============================================================================
// RFC 9535 JSONPath parser & compiled representation
// ============================================================================

/// A single selector inside a JSONPath bracket expression `[...]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSelector {
    /// Object member key (`'foo'` or `"foo"`).
    Field(String),
    /// Non-negative or negative array index (`0`, `-1`).
    Index(isize),
    /// Array slice (`[start:end:step]`).
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    },
    /// Wildcard selector (`*`).
    Wildcard,
}

/// One navigation segment of a [`CompiledJsonPath`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSegment {
    /// Child object field (`.foo`, `['foo']`, `["foo"]`).
    Field(String),
    /// Child array index (`[0]`, `[-1]`).
    Index(isize),
    /// Array slice (`[start:end(:step)]`).
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    },
    /// Child wildcard (`.*` or `[*]`).
    Wildcard,
    /// Bracket union (`[sel1, sel2, ...]`).
    Union(Vec<PathSelector>),
    /// Recursive descent object field (`..foo` or `..['foo']`).
    RecursiveField(String),
    /// Recursive descent wildcard (`..*`).
    RecursiveWildcard,
    /// Recursive descent selector list (`..[sel1, ...]`).
    RecursiveUnion(Vec<PathSelector>),
}

/// Parsed, allocation-light representation of a JSONPath query string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledJsonPath {
    segments: Vec<PathSegment>,
    has_non_deterministic: bool,
}

impl CompiledJsonPath {
    /// Parse a JSONPath query string (e.g. `"$.statuses[*].user.id_str"`, `".a[0].b"`, `"$"`).
    pub fn parse(path: &str) -> Result<Self, QueryError> {
        let mut s = path.trim();
        if s.is_empty() {
            return Err(QueryError::InvalidPath(String::from("empty JSONPath")));
        }
        if let Some(rest) = s.strip_prefix('$') {
            s = rest;
        }
        if s.is_empty() {
            return Ok(Self {
                segments: Vec::new(),
                has_non_deterministic: false,
            });
        }
        if !s.starts_with('.') && !s.starts_with('[') {
            return Err(QueryError::InvalidPath(format!(
                "expected '.' or '[' after root identifier in '{path}'"
            )));
        }

        let bytes = s.as_bytes();
        let mut i = 0usize;
        let mut segments = Vec::new();
        let mut has_non_deterministic = false;

        while i < bytes.len() {
            if bytes[i] == b'.' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                    has_non_deterministic = true;
                    i += 2;
                    if i >= bytes.len() {
                        return Err(QueryError::InvalidPath(String::from(
                            "trailing '..' in JSONPath",
                        )));
                    }
                    if bytes[i] == b'*' {
                        i += 1;
                        segments.push(PathSegment::RecursiveWildcard);
                    } else if bytes[i] == b'[' {
                        let (sels, next_i) = parse_bracket_selectors(s, i)?;
                        i = next_i;
                        if sels.len() == 1 {
                            match &sels[0] {
                                PathSelector::Field(k) => {
                                    segments.push(PathSegment::RecursiveField(k.clone()));
                                }
                                PathSelector::Wildcard => {
                                    segments.push(PathSegment::RecursiveWildcard);
                                }
                                _ => segments.push(PathSegment::RecursiveUnion(sels)),
                            }
                        } else {
                            segments.push(PathSegment::RecursiveUnion(sels));
                        }
                    } else {
                        let (ident, next_i) = parse_dot_ident(s, i)?;
                        i = next_i;
                        segments.push(PathSegment::RecursiveField(String::from(ident)));
                    }
                } else {
                    i += 1;
                    if i >= bytes.len() {
                        return Err(QueryError::InvalidPath(String::from(
                            "trailing '.' in JSONPath",
                        )));
                    }
                    if bytes[i] == b'*' {
                        i += 1;
                        has_non_deterministic = true;
                        segments.push(PathSegment::Wildcard);
                    } else {
                        let (ident, next_i) = parse_dot_ident(s, i)?;
                        i = next_i;
                        segments.push(PathSegment::Field(String::from(ident)));
                    }
                }
            } else if bytes[i] == b'[' {
                let (mut sels, next_i) = parse_bracket_selectors(s, i)?;
                i = next_i;
                if sels.len() == 1 {
                    match sels.pop().expect("len == 1") {
                        PathSelector::Field(k) => segments.push(PathSegment::Field(k)),
                        PathSelector::Index(idx) => {
                            if idx < 0 {
                                has_non_deterministic = true;
                            }
                            segments.push(PathSegment::Index(idx));
                        }
                        PathSelector::Slice { start, end, step } => {
                            has_non_deterministic = true;
                            segments.push(PathSegment::Slice { start, end, step });
                        }
                        PathSelector::Wildcard => {
                            has_non_deterministic = true;
                            segments.push(PathSegment::Wildcard);
                        }
                    }
                } else {
                    has_non_deterministic = true;
                    segments.push(PathSegment::Union(sels));
                }
            } else {
                return Err(QueryError::InvalidPath(format!(
                    "unexpected character '{}' in JSONPath '{path}'",
                    bytes[i] as char
                )));
            }
        }

        Ok(Self {
            segments,
            has_non_deterministic,
        })
    }

    /// Parsed segments in order.
    #[must_use]
    pub fn segments(&self) -> &[PathSegment] {
        &self.segments
    }

    /// True if every segment is deterministic (`Field` or non-negative `Index`).
    #[must_use]
    pub fn is_deterministic(&self) -> bool {
        !self.has_non_deterministic
    }
}

fn parse_dot_ident(s: &str, start: usize) -> Result<(&str, usize), QueryError> {
    let bytes = s.as_bytes();
    let mut i = start;
    while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'[' {
        if bytes[i].is_ascii_whitespace() {
            return Err(QueryError::InvalidPath(format!(
                "whitespace in dot member identifier '{s}'"
            )));
        }
        i += 1;
    }
    if i == start {
        return Err(QueryError::InvalidPath(format!(
            "empty member identifier at byte {start} in '{s}'"
        )));
    }
    Ok((&s[start..i], i))
}

fn parse_bracket_selectors(
    s: &str,
    open_idx: usize,
) -> Result<(Vec<PathSelector>, usize), QueryError> {
    let bytes = s.as_bytes();
    debug_assert_eq!(bytes[open_idx], b'[');
    let mut i = open_idx + 1;
    let mut out = Vec::new();
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(QueryError::InvalidPath(String::from(
                "unclosed '[' in JSONPath",
            )));
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let mut key = String::new();
            let mut chunk_start = i;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    key.push_str(&s[chunk_start..i]);
                    if i + 1 >= bytes.len() {
                        return Err(QueryError::InvalidPath(String::from(
                            "unterminated escape in bracket key",
                        )));
                    }
                    let esc = bytes[i + 1];
                    match esc {
                        b'\'' => key.push('\''),
                        b'"' => key.push('"'),
                        b'\\' => key.push('\\'),
                        b'/' => key.push('/'),
                        b'b' => key.push('\u{0008}'),
                        b'f' => key.push('\u{000C}'),
                        b'n' => key.push('\n'),
                        b'r' => key.push('\r'),
                        b't' => key.push('\t'),
                        b'u' => {
                            let after = i + 2;
                            if bytes.len() < after + 4 {
                                return Err(QueryError::InvalidPath(String::from(
                                    "incomplete \\uXXXX escape in bracket key",
                                )));
                            }
                            let cp = crate::index_parser::parse_hex4(&bytes[after..after + 4])
                                .ok_or_else(|| {
                                    QueryError::InvalidPath(String::from(
                                        "invalid hex digit in \\uXXXX escape",
                                    ))
                                })?;
                            if let Some(c) = char::from_u32(cp) {
                                key.push(c);
                                i = after + 4;
                                chunk_start = i;
                                continue;
                            } else if (0xD800..=0xDBFF).contains(&cp) {
                                if bytes.len() < after + 10
                                    || bytes[after + 4] != b'\\'
                                    || bytes[after + 5] != b'u'
                                {
                                    return Err(QueryError::InvalidPath(String::from(
                                        "expected low surrogate after high surrogate in bracket key",
                                    )));
                                }
                                let lo =
                                    crate::index_parser::parse_hex4(&bytes[after + 6..after + 10])
                                        .ok_or_else(|| {
                                            QueryError::InvalidPath(String::from(
                                                "invalid hex digit in low surrogate escape",
                                            ))
                                        })?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(QueryError::InvalidPath(String::from(
                                        "invalid low surrogate in bracket key",
                                    )));
                                }
                                let full_cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                let c = char::from_u32(full_cp).ok_or_else(|| {
                                    QueryError::InvalidPath(String::from(
                                        "invalid surrogate pair in bracket key",
                                    ))
                                })?;
                                key.push(c);
                                i = after + 10;
                                chunk_start = i;
                                continue;
                            } else {
                                return Err(QueryError::InvalidPath(String::from(
                                    "invalid unicode surrogate in bracket key",
                                )));
                            }
                        }
                        _ => {
                            return Err(QueryError::InvalidPath(format!(
                                "invalid escape sequence '\\{}' in bracket key",
                                s[i + 1..].chars().next().unwrap_or('?')
                            )));
                        }
                    }
                    i += 2;
                    chunk_start = i;
                } else if bytes[i] == quote {
                    key.push_str(&s[chunk_start..i]);
                    i += 1;
                    closed = true;
                    break;
                } else {
                    i += 1;
                }
            }
            if !closed {
                return Err(QueryError::InvalidPath(String::from(
                    "unclosed quoted key inside '[...]'",
                )));
            }
            out.push(PathSelector::Field(key));
        } else if bytes[i] == b'*' {
            i += 1;
            out.push(PathSelector::Wildcard);
        } else {
            // Integer index or slice start:end(:step), allowing whitespace around ':'.
            let sel_start = i;
            while i < bytes.len() && bytes[i] != b',' && bytes[i] != b']' {
                i += 1;
            }
            let raw = s[sel_start..i].trim();
            if raw.is_empty() {
                return Err(QueryError::InvalidPath(String::from(
                    "empty selector inside '[...]'",
                )));
            }
            if raw.contains(':') {
                let parts: Vec<&str> = raw.split(':').collect();
                if parts.len() > 3 {
                    return Err(QueryError::InvalidPath(format!("invalid slice '{raw}'")));
                }
                let start = parse_opt_isize(parts[0], raw)?;
                let end = parse_opt_isize(parts[1], raw)?;
                let step = if parts.len() == 3 && !parts[2].trim().is_empty() {
                    parse_isize(parts[2].trim(), raw)?
                } else {
                    1
                };
                out.push(PathSelector::Slice { start, end, step });
            } else {
                let idx = parse_isize(raw, raw)?;
                out.push(PathSelector::Index(idx));
            }
        }

        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return Err(QueryError::InvalidPath(String::from(
                "unclosed '[' in JSONPath",
            )));
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        if bytes[i] == b']' {
            return Ok((out, i + 1));
        }
        return Err(QueryError::InvalidPath(format!(
            "expected ',' or ']' in bracket selector, found '{}'",
            bytes[i] as char
        )));
    }
}

fn parse_opt_isize(part: &str, raw: &str) -> Result<Option<isize>, QueryError> {
    let p = part.trim();
    if p.is_empty() {
        Ok(None)
    } else {
        parse_isize(p, raw).map(Some)
    }
}

fn parse_isize(part: &str, raw: &str) -> Result<isize, QueryError> {
    part.parse::<isize>()
        .map_err(|_| QueryError::InvalidPath(format!("invalid integer '{part}' in '{raw}'")))
}

/// Convert a deterministic JSONPath (e.g. `"$.a.b[0]['c/d']"`) into an RFC 6901 JSON Pointer (`"/a/b/0/c~1d"`).
///
/// Rejects wildcards, slices, unions, negative indices, and recursive descent.
pub fn json_path_to_pointer(path: &str) -> Result<String, QueryError> {
    let compiled = CompiledJsonPath::parse(path)?;
    if !compiled.is_deterministic() {
        return Err(QueryError::InvalidPath(String::from(
            "non-deterministic JSONPath cannot be converted to a JSON Pointer",
        )));
    }
    let mut ptr = String::with_capacity(path.len());
    for seg in &compiled.segments {
        match seg {
            PathSegment::Field(k) => append_pointer_token(&mut ptr, k),
            PathSegment::Index(idx) if *idx >= 0 => {
                ptr.push('/');
                let _ = fmt::write(&mut ptr, format_args!("{idx}"));
            }
            _ => {
                return Err(QueryError::InvalidPath(String::from(
                    "non-deterministic JSONPath segment",
                )));
            }
        }
    }
    Ok(ptr)
}

// ============================================================================
// Shared DOM Query Engine (TapeValue, FlatArena+FlatValue, Arena+Value)
// ============================================================================

trait QueryNode<'a>: Copy {
    fn is_object(self) -> bool;
    fn is_array(self) -> bool;
    fn container_len(self) -> usize;
    fn object_get(self, key: &str) -> Option<Self>;
    fn array_get(self, index: usize) -> Option<Self>;
    fn push_object_values(self, out: &mut Vec<Self>);
    fn push_array_values(self, out: &mut Vec<Self>);
}

#[inline]
fn resolve_array_index(idx: isize, len: usize) -> Option<usize> {
    if idx >= 0 {
        let u = idx as usize;
        (u < len).then_some(u)
    } else {
        let abs = idx.unsigned_abs();
        (abs <= len).then(|| len - abs)
    }
}

#[derive(Clone, Copy)]
struct SliceIndexIter {
    cur: isize,
    end: isize,
    step: isize,
}

impl Iterator for SliceIndexIter {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.step > 0 {
            if self.cur >= self.end {
                return None;
            }
            let out = self.cur as usize;
            self.cur = self.cur.checked_add(self.step).unwrap_or(self.end);
            Some(out)
        } else {
            if self.cur <= self.end {
                return None;
            }
            let out = self.cur as usize;
            self.cur = self.cur.checked_add(self.step).unwrap_or(self.end);
            Some(out)
        }
    }
}

#[inline]
fn eval_slice_indices(
    len: usize,
    start: Option<isize>,
    end: Option<isize>,
    step: isize,
) -> SliceIndexIter {
    if step == 0 || len == 0 {
        return SliceIndexIter {
            cur: 0,
            end: 0,
            step: 1,
        };
    }
    let len_i = len as isize;
    let norm = |bound: Option<isize>, default: isize| -> isize {
        match bound {
            None => default,
            Some(v) => {
                if v >= 0 {
                    v
                } else {
                    len_i + v
                }
            }
        }
    };
    if step > 0 {
        SliceIndexIter {
            cur: norm(start, 0).clamp(0, len_i),
            end: norm(end, len_i).clamp(0, len_i),
            step,
        }
    } else {
        SliceIndexIter {
            cur: norm(start, len_i - 1).clamp(-1, len_i - 1),
            end: norm(end, -len_i - 1).clamp(-1, len_i - 1),
            step,
        }
    }
}

fn eval_pointer<'a, N: QueryNode<'a>>(mut cur: N, pointer: &str) -> Result<N, QueryError> {
    for tok_res in PointerIter::new(pointer)? {
        let tok = tok_res?;
        if cur.is_object() {
            cur = cur
                .object_get(tok.as_ref())
                .ok_or_else(|| QueryError::NoSuchField(String::from(tok.as_ref())))?;
        } else if cur.is_array() {
            let len = cur.container_len();
            let idx = parse_pointer_array_index(tok.as_ref(), Some(len))?;
            cur = cur
                .array_get(idx)
                .ok_or(QueryError::IndexOutOfBounds { index: idx, len })?;
        } else {
            return Err(QueryError::IncorrectType {
                expected: "object or array",
            });
        }
    }
    Ok(cur)
}

fn eval_single_path<'a, N: QueryNode<'a>>(
    mut cur: N,
    path: &CompiledJsonPath,
) -> Result<N, QueryError> {
    if !path.is_deterministic() {
        return Err(QueryError::InvalidPath(String::from(
            "non-deterministic JSONPath cannot select a single value; use query_path()",
        )));
    }
    for seg in path.segments() {
        match seg {
            PathSegment::Field(key) => {
                if !cur.is_object() {
                    return Err(QueryError::IncorrectType { expected: "object" });
                }
                cur = cur
                    .object_get(key)
                    .ok_or_else(|| QueryError::NoSuchField(key.clone()))?;
            }
            PathSegment::Index(idx) => {
                if !cur.is_array() {
                    return Err(QueryError::IncorrectType { expected: "array" });
                }
                let len = cur.container_len();
                let u = usize::try_from(*idx)
                    .map_err(|_| QueryError::IndexOutOfBounds { index: 0, len })?;
                cur = cur
                    .array_get(u)
                    .ok_or(QueryError::IndexOutOfBounds { index: u, len })?;
            }
            _ => {
                return Err(QueryError::InvalidPath(String::from(
                    "non-deterministic JSONPath",
                )));
            }
        }
    }
    Ok(cur)
}

fn eval_selector<'a, N: QueryNode<'a>>(node: N, sel: &PathSelector, out: &mut Vec<N>) {
    match sel {
        PathSelector::Field(key) => {
            if node.is_object()
                && let Some(child) = node.object_get(key)
            {
                out.push(child);
            }
        }
        PathSelector::Index(idx) => {
            if node.is_array()
                && let Some(u) = resolve_array_index(*idx, node.container_len())
                && let Some(child) = node.array_get(u)
            {
                out.push(child);
            }
        }
        PathSelector::Slice { start, end, step } => {
            if node.is_array() {
                for u in eval_slice_indices(node.container_len(), *start, *end, *step) {
                    if let Some(child) = node.array_get(u) {
                        out.push(child);
                    }
                }
            }
        }
        PathSelector::Wildcard => {
            if node.is_object() {
                node.push_object_values(out);
            } else if node.is_array() {
                node.push_array_values(out);
            }
        }
    }
}

fn collect_descendants<'a, N: QueryNode<'a>>(root: N, stack: &mut Vec<N>, out: &mut Vec<N>) {
    stack.clear();
    stack.push(root);
    while let Some(node) = stack.pop() {
        out.push(node);
        let base = stack.len();
        if node.is_object() {
            node.push_object_values(stack);
        } else if node.is_array() {
            node.push_array_values(stack);
        }
        stack[base..].reverse();
    }
}

fn eval_compiled_query<'a, N: QueryNode<'a>>(root: N, path: &CompiledJsonPath) -> Vec<N> {
    let mut cur = alloc::vec![root];
    let mut next = Vec::new();
    let mut desc = Vec::new();
    let mut stack = Vec::new();

    for seg in path.segments() {
        next.clear();
        match seg {
            PathSegment::Field(key) => {
                for &node in &cur {
                    if node.is_object()
                        && let Some(child) = node.object_get(key)
                    {
                        next.push(child);
                    }
                }
            }
            PathSegment::Index(idx) => {
                for &node in &cur {
                    if node.is_array()
                        && let Some(u) = resolve_array_index(*idx, node.container_len())
                        && let Some(child) = node.array_get(u)
                    {
                        next.push(child);
                    }
                }
            }
            PathSegment::Slice { start, end, step } => {
                for &node in &cur {
                    if node.is_array() {
                        for u in eval_slice_indices(node.container_len(), *start, *end, *step) {
                            if let Some(child) = node.array_get(u) {
                                next.push(child);
                            }
                        }
                    }
                }
            }
            PathSegment::Wildcard => {
                for &node in &cur {
                    if node.is_object() {
                        node.push_object_values(&mut next);
                    } else if node.is_array() {
                        node.push_array_values(&mut next);
                    }
                }
            }
            PathSegment::Union(sels) => {
                for &node in &cur {
                    for sel in sels {
                        eval_selector(node, sel, &mut next);
                    }
                }
            }
            PathSegment::RecursiveField(key) => {
                desc.clear();
                for &node in &cur {
                    collect_descendants(node, &mut stack, &mut desc);
                }
                for &node in &desc {
                    if node.is_object()
                        && let Some(child) = node.object_get(key)
                    {
                        next.push(child);
                    }
                }
            }
            PathSegment::RecursiveWildcard => {
                desc.clear();
                for &node in &cur {
                    collect_descendants(node, &mut stack, &mut desc);
                }
                for &node in &desc {
                    if node.is_object() {
                        node.push_object_values(&mut next);
                    } else if node.is_array() {
                        node.push_array_values(&mut next);
                    }
                }
            }
            PathSegment::RecursiveUnion(sels) => {
                desc.clear();
                for &node in &cur {
                    collect_descendants(node, &mut stack, &mut desc);
                }
                for &node in &desc {
                    for sel in sels {
                        eval_selector(node, sel, &mut next);
                    }
                }
            }
        }
        core::mem::swap(&mut cur, &mut next);
        if cur.is_empty() {
            break;
        }
    }
    cur
}

// ============================================================================
// Implementations for Tape, FlatArena, and Arena
// ============================================================================

impl<'t, 'a> QueryNode<'t> for TapeValue<'t, 'a> {
    #[inline(always)]
    fn is_object(self) -> bool {
        TapeValue::is_object(&self)
    }
    #[inline(always)]
    fn is_array(self) -> bool {
        TapeValue::is_array(&self)
    }
    #[inline(always)]
    fn container_len(self) -> usize {
        TapeValue::len(&self)
    }
    #[inline(always)]
    fn object_get(self, key: &str) -> Option<Self> {
        TapeValue::get(&self, key)
    }
    #[inline(always)]
    fn array_get(self, index: usize) -> Option<Self> {
        TapeValue::get_index(&self, index)
    }
    #[inline]
    fn push_object_values(self, out: &mut Vec<Self>) {
        out.extend(self.object_iter().map(|(_, v)| v));
    }
    #[inline]
    fn push_array_values(self, out: &mut Vec<Self>) {
        out.extend(self.array_iter());
    }
}

#[inline(always)]
fn step_tape_pointer<'t, 'a>(
    cur: TapeValue<'t, 'a>,
    tok: &str,
) -> Result<TapeValue<'t, 'a>, QueryError> {
    let w = cur.tape.words[cur.idx];
    let tag = w >> 60;
    if tag == TAG_OBJECT {
        cur.get(tok)
            .ok_or_else(|| QueryError::NoSuchField(String::from(tok)))
    } else if tag == TAG_ARRAY {
        let len = ((w >> 32) & LEN28_MASK) as usize;
        let idx = parse_pointer_array_index(tok, Some(len))?;
        cur.get_index(idx)
            .ok_or(QueryError::IndexOutOfBounds { index: idx, len })
    } else {
        Err(QueryError::IncorrectType {
            expected: "object or array",
        })
    }
}

#[cold]
#[inline(never)]
fn step_tape_pointer_escaped<'t, 'a>(
    cur: TapeValue<'t, 'a>,
    raw: &str,
) -> Result<TapeValue<'t, 'a>, QueryError> {
    let tok = decode_pointer_token(raw)?;
    step_tape_pointer(cur, tok.as_ref())
}

impl<'t, 'a> TapeValue<'t, 'a> {
    /// Navigate by RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer(&self, pointer: &str) -> Result<TapeValue<'t, 'a>, QueryError> {
        if pointer.is_empty() {
            return Ok(*self);
        }
        let pbytes = pointer.as_bytes();
        if pbytes[0] != b'/' {
            return Err(QueryError::InvalidPointer(String::from(
                "JSON Pointer must be empty or start with '/'",
            )));
        }
        let mut cur = *self;
        let mut i = 1usize;
        let plen = pbytes.len();
        loop {
            let start = i;
            let mut has_tilde = false;
            while i < plen {
                // SAFETY: `i < plen`.
                let b = unsafe { *pbytes.get_unchecked(i) };
                if b == b'/' {
                    break;
                }
                if b == b'~' {
                    has_tilde = true;
                }
                i += 1;
            }
            let raw = &pointer[start..i];
            cur = if !has_tilde {
                step_tape_pointer(cur, raw)?
            } else {
                step_tape_pointer_escaped(cur, raw)?
            };
            if i >= plen {
                return Ok(cur);
            }
            i += 1;
        }
    }

    /// Navigate by a deterministic JSONPath (e.g. `"$.user.id_str"` or `".items[0].name"`).
    #[inline]
    pub fn at_path(&self, path: &str) -> Result<TapeValue<'t, 'a>, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        eval_single_path(*self, &compiled)
    }

    /// Collect all values matching a JSONPath expression (including wildcards, slices, unions, `..`).
    #[inline]
    pub fn query_path(&self, path: &str) -> Result<Vec<TapeValue<'t, 'a>>, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        Ok(self.query_compiled(&compiled))
    }

    /// Collect all values matching a pre-compiled [`CompiledJsonPath`].
    #[inline]
    #[must_use]
    pub fn query_compiled(&self, path: &CompiledJsonPath) -> Vec<TapeValue<'t, 'a>> {
        eval_compiled_query(*self, path)
    }
}

impl<'a> Tape<'a> {
    /// Navigate from the root by RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer(&self, pointer: &str) -> Result<TapeValue<'_, 'a>, QueryError> {
        let root = self.try_root().ok_or(QueryError::IncorrectType {
            expected: "parsed root value",
        })?;
        root.at_pointer(pointer)
    }

    /// Navigate from the root by a deterministic JSONPath.
    #[inline]
    pub fn at_path(&self, path: &str) -> Result<TapeValue<'_, 'a>, QueryError> {
        let root = self.try_root().ok_or(QueryError::IncorrectType {
            expected: "parsed root value",
        })?;
        root.at_path(path)
    }

    /// Collect all values from the root matching a JSONPath expression.
    #[inline]
    pub fn query_path(&self, path: &str) -> Result<Vec<TapeValue<'_, 'a>>, QueryError> {
        let root = self.try_root().ok_or(QueryError::IncorrectType {
            expected: "parsed root value",
        })?;
        root.query_path(path)
    }

    /// Collect all values from the root matching a pre-compiled [`CompiledJsonPath`].
    #[inline]
    #[must_use]
    pub fn query_compiled(&self, path: &CompiledJsonPath) -> Vec<TapeValue<'_, 'a>> {
        match self.try_root() {
            Some(root) => root.query_compiled(path),
            None => Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct FlatCursor<'a> {
    arena: &'a FlatArena,
    val: FlatValue,
}

impl<'a> QueryNode<'a> for FlatCursor<'a> {
    #[inline(always)]
    fn is_object(self) -> bool {
        self.val.is_object()
    }
    #[inline(always)]
    fn is_array(self) -> bool {
        self.val.is_array()
    }
    #[inline(always)]
    fn container_len(self) -> usize {
        self.val.len(self.arena)
    }
    #[inline(always)]
    fn object_get(self, key: &str) -> Option<Self> {
        self.val.get(self.arena, key).map(|val| Self {
            arena: self.arena,
            val,
        })
    }
    #[inline(always)]
    fn array_get(self, index: usize) -> Option<Self> {
        self.val.get_index(self.arena, index).map(|val| Self {
            arena: self.arena,
            val,
        })
    }
    #[inline]
    fn push_object_values(self, out: &mut Vec<Self>) {
        if let FlatValue::Object(idx) = self.val {
            out.extend(self.arena.object_iter(idx).map(|(_, val)| Self {
                arena: self.arena,
                val,
            }));
        }
    }
    #[inline]
    fn push_array_values(self, out: &mut Vec<Self>) {
        if let Some(elems) = self.val.as_array(self.arena) {
            out.extend(elems.iter().map(|&val| Self {
                arena: self.arena,
                val,
            }));
        }
    }
}

impl FlatArena {
    /// Navigate from `val` by RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer(&self, val: FlatValue, pointer: &str) -> Result<FlatValue, QueryError> {
        eval_pointer(FlatCursor { arena: self, val }, pointer).map(|c| c.val)
    }

    /// Navigate from `self.root()` by RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer_root(&self, pointer: &str) -> Result<FlatValue, QueryError> {
        self.at_pointer(self.root(), pointer)
    }

    /// Navigate from `val` by a deterministic JSONPath.
    #[inline]
    pub fn at_path(&self, val: FlatValue, path: &str) -> Result<FlatValue, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        eval_single_path(FlatCursor { arena: self, val }, &compiled).map(|c| c.val)
    }

    /// Collect all values under `val` matching a JSONPath expression.
    #[inline]
    pub fn query_path(&self, val: FlatValue, path: &str) -> Result<Vec<FlatValue>, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        Ok(self.query_compiled(val, &compiled))
    }

    /// Collect all values under `val` matching a pre-compiled [`CompiledJsonPath`].
    #[inline]
    #[must_use]
    pub fn query_compiled(&self, val: FlatValue, path: &CompiledJsonPath) -> Vec<FlatValue> {
        eval_compiled_query(FlatCursor { arena: self, val }, path)
            .into_iter()
            .map(|c| c.val)
            .collect()
    }
}

#[derive(Clone, Copy)]
struct ArenaCursor<'a> {
    arena: &'a Arena,
    val: Value,
}

impl<'a> QueryNode<'a> for ArenaCursor<'a> {
    #[inline(always)]
    fn is_object(self) -> bool {
        self.val.is_object()
    }
    #[inline(always)]
    fn is_array(self) -> bool {
        self.val.is_array()
    }
    #[inline(always)]
    fn container_len(self) -> usize {
        self.val.len(self.arena)
    }
    #[inline(always)]
    fn object_get(self, key: &str) -> Option<Self> {
        self.val.get(self.arena, key).map(|val| Self {
            arena: self.arena,
            val,
        })
    }
    #[inline(always)]
    fn array_get(self, index: usize) -> Option<Self> {
        self.val.get_index(self.arena, index).map(|val| Self {
            arena: self.arena,
            val,
        })
    }
    #[inline]
    fn push_object_values(self, out: &mut Vec<Self>) {
        if let Value::Object(idx) = self.val {
            out.extend(self.arena.object_iter(idx).map(|(_, val)| Self {
                arena: self.arena,
                val,
            }));
        }
    }
    #[inline]
    fn push_array_values(self, out: &mut Vec<Self>) {
        if let Some(elems) = self.val.as_array(self.arena) {
            out.extend(elems.iter().map(|&val| Self {
                arena: self.arena,
                val,
            }));
        }
    }
}

impl Arena {
    /// Navigate from `val` by RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer(&self, val: Value, pointer: &str) -> Result<Value, QueryError> {
        eval_pointer(ArenaCursor { arena: self, val }, pointer).map(|c| c.val)
    }

    /// Navigate from `self.root()` by RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer_root(&self, pointer: &str) -> Result<Value, QueryError> {
        self.at_pointer(self.root(), pointer)
    }

    /// Navigate from `val` by a deterministic JSONPath.
    #[inline]
    pub fn at_path(&self, val: Value, path: &str) -> Result<Value, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        eval_single_path(ArenaCursor { arena: self, val }, &compiled).map(|c| c.val)
    }

    /// Collect all values under `val` matching a JSONPath expression.
    #[inline]
    pub fn query_path(&self, val: Value, path: &str) -> Result<Vec<Value>, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        Ok(self.query_compiled(val, &compiled))
    }

    /// Collect all values under `val` matching a pre-compiled [`CompiledJsonPath`].
    #[inline]
    #[must_use]
    pub fn query_compiled(&self, val: Value, path: &CompiledJsonPath) -> Vec<Value> {
        eval_compiled_query(ArenaCursor { arena: self, val }, path)
            .into_iter()
            .map(|c| c.val)
            .collect()
    }
}

// ============================================================================
// Streaming On-Demand Queries (`LazyValue` and `ondemand::Value`)
// ============================================================================

impl<'c, 'a> OndemandValue<'c, 'a> {
    /// Forward-seek to the single value addressed by an RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer(self, pointer: &str) -> Result<OndemandValue<'c, 'a>, QueryError> {
        let cur: &mut Ondemand<'a> = self.into_inner();
        for tok_res in PointerIter::new(pointer)? {
            let tok = tok_res?;
            let mut v = OndemandValue::from_cur(&mut *cur);
            let (_, b) = v.peek_byte()?;
            if b == b'{' {
                if !v.seek_object_key_forward(tok.as_ref())? {
                    return Err(QueryError::NoSuchField(String::from(tok.as_ref())));
                }
            } else if b == b'[' {
                let target_idx = parse_pointer_array_index(tok.as_ref(), None)?;
                let (found, count) = v.seek_array_index_forward(target_idx)?;
                if !found {
                    return Err(QueryError::IndexOutOfBounds {
                        index: target_idx,
                        len: count,
                    });
                }
            } else {
                return Err(QueryError::IncorrectType {
                    expected: "object or array",
                });
            }
        }
        Ok(OndemandValue::from_cur(cur))
    }

    /// Forward-seek to the single value addressed by a deterministic JSONPath.
    #[inline]
    pub fn at_path(self, path: &str) -> Result<OndemandValue<'c, 'a>, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        let cur: &mut Ondemand<'a> = self.into_inner();
        for seg in compiled.segments() {
            let mut v = OndemandValue::from_cur(&mut *cur);
            let (_, b) = v.peek_byte()?;
            match seg {
                PathSegment::Field(key) => {
                    if b != b'{' {
                        return Err(QueryError::IncorrectType { expected: "object" });
                    }
                    if !v.seek_object_key_forward(key)? {
                        return Err(QueryError::NoSuchField(key.clone()));
                    }
                }
                PathSegment::Index(idx) => {
                    if b != b'[' {
                        return Err(QueryError::IncorrectType { expected: "array" });
                    }
                    let u = usize::try_from(*idx).map_err(|_| {
                        QueryError::InvalidPath(String::from(
                            "negative index not supported on forward-only Ondemand::at_path",
                        ))
                    })?;
                    let (found, count) = v.seek_array_index_forward(u)?;
                    if !found {
                        return Err(QueryError::IndexOutOfBounds {
                            index: u,
                            len: count,
                        });
                    }
                }
                _ => {
                    return Err(QueryError::InvalidPath(String::from(
                        "non-deterministic JSONPath requires query_path()",
                    )));
                }
            }
        }
        Ok(OndemandValue::from_cur(cur))
    }
}

impl<'c, 'a> LazyValue<'c, 'a> {
    /// Forward-seek inside an object to `key` without skipping trailing siblings.
    ///
    /// Returns the child [`LazyValue`] positioned directly on `key`'s value.
    #[inline]
    pub fn at_field(mut self, key: &str) -> Result<LazyValue<'c, 'a>, QueryError> {
        let (_, b) = self.peek_byte()?;
        if b != b'{' {
            return Err(QueryError::IncorrectType { expected: "object" });
        }
        if !self.seek_object_key_forward(key)? {
            return Err(QueryError::NoSuchField(String::from(key)));
        }
        Ok(self)
    }

    /// Forward-seek using [`SlimBitmasks`](crate::json_scan::SlimBitmasks) to
    /// the single value addressed by an RFC 6901 JSON Pointer.
    #[inline]
    pub fn at_pointer(self, pointer: &str) -> Result<LazyValue<'c, 'a>, QueryError> {
        let cur: &mut LazyOndemand<'a> = self.into_inner();
        for tok_res in PointerIter::new(pointer)? {
            let tok = tok_res?;
            let mut v = LazyValue::from_cur(&mut *cur);
            let (_, b) = v.peek_byte()?;
            if b == b'{' {
                if !v.seek_object_key_forward(tok.as_ref())? {
                    return Err(QueryError::NoSuchField(String::from(tok.as_ref())));
                }
            } else if b == b'[' {
                let target_idx = parse_pointer_array_index(tok.as_ref(), None)?;
                let (found, count) = v.seek_array_index_forward(target_idx)?;
                if !found {
                    return Err(QueryError::IndexOutOfBounds {
                        index: target_idx,
                        len: count,
                    });
                }
            } else {
                return Err(QueryError::IncorrectType {
                    expected: "object or array",
                });
            }
        }
        Ok(LazyValue::from_cur(cur))
    }

    /// Forward-seek to the single value addressed by a deterministic JSONPath.
    #[inline]
    pub fn at_path(self, path: &str) -> Result<LazyValue<'c, 'a>, QueryError> {
        let compiled = CompiledJsonPath::parse(path)?;
        self.at_compiled(&compiled)
    }

    /// Forward-seek to the single value addressed by a pre-compiled deterministic [`CompiledJsonPath`].
    #[inline]
    pub fn at_compiled(self, path: &CompiledJsonPath) -> Result<LazyValue<'c, 'a>, QueryError> {
        let cur: &mut LazyOndemand<'a> = self.into_inner();
        for seg in path.segments() {
            let mut v = LazyValue::from_cur(&mut *cur);
            let (_, b) = v.peek_byte()?;
            match seg {
                PathSegment::Field(key) => {
                    if b != b'{' {
                        return Err(QueryError::IncorrectType { expected: "object" });
                    }
                    if !v.seek_object_key_forward(key)? {
                        return Err(QueryError::NoSuchField(key.clone()));
                    }
                }
                PathSegment::Index(idx) => {
                    if b != b'[' {
                        return Err(QueryError::IncorrectType { expected: "array" });
                    }
                    let u = usize::try_from(*idx).map_err(|_| {
                        QueryError::InvalidPath(String::from(
                            "negative index not supported on forward-only LazyValue::at_path",
                        ))
                    })?;
                    let (found, count) = v.seek_array_index_forward(u)?;
                    if !found {
                        return Err(QueryError::IndexOutOfBounds {
                            index: u,
                            len: count,
                        });
                    }
                }
                _ => {
                    return Err(QueryError::InvalidPath(String::from(
                        "non-deterministic JSONPath cannot select a single value; use for_each_at_path()",
                    )));
                }
            }
        }
        Ok(LazyValue::from_cur(cur))
    }

    /// Stream every value matching `path` (including `[*]`, `.*`, indices, nested fields),
    /// skipping untouched subtrees via [`SlimBitmasks`](crate::json_scan::SlimBitmasks).
    #[inline]
    pub fn for_each_at_path<F>(self, path: &str, f: F) -> Result<(), QueryError>
    where
        F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>,
    {
        let compiled = CompiledJsonPath::parse(path)?;
        self.for_each_at_compiled(&compiled, f)
    }

    /// Stream every value matching a pre-compiled [`CompiledJsonPath`].
    #[inline]
    pub fn for_each_at_compiled<F>(
        self,
        path: &CompiledJsonPath,
        mut f: F,
    ) -> Result<(), QueryError>
    where
        F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>,
    {
        let cur = self.into_inner();
        let segs = path.segments();
        lazy_walk_compiled(cur, segs, path.has_non_deterministic, &mut f)
    }
}

fn lazy_walk_compiled<'a, F>(
    cur: &mut LazyOndemand<'a>,
    segs: &[PathSegment],
    allow_miss: bool,
    f: &mut F,
) -> Result<(), QueryError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>,
{
    if segs.is_empty() {
        f(LazyValue::from_cur(cur))?;
        return Ok(());
    }
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    match &segs[0] {
        PathSegment::Field(key) => {
            if b != b'{' {
                if allow_miss {
                    v.skip()?;
                    return Ok(());
                }
                return Err(QueryError::IncorrectType { expected: "object" });
            }
            let rest = &segs[1..];
            let mut matched = false;
            let mut inner_err: Option<QueryError> = None;
            let found = v.find_field_with(key, |child| {
                matched = true;
                if let Err(err) = lazy_walk_compiled(child.into_inner(), rest, allow_miss, f) {
                    inner_err = Some(err);
                }
                Ok(())
            })?;
            if let Some(err) = inner_err
                && !(allow_miss && err.is_match_miss())
            {
                return Err(err);
            }
            if found.is_none() && !allow_miss {
                return Err(QueryError::NoSuchField(key.clone()));
            }
            Ok(())
        }
        PathSegment::Index(idx) => {
            if b != b'[' {
                if allow_miss {
                    v.skip()?;
                    return Ok(());
                }
                return Err(QueryError::IncorrectType { expected: "array" });
            }
            let Ok(target) = usize::try_from(*idx) else {
                if allow_miss {
                    v.skip()?;
                    return Ok(());
                }
                return Err(QueryError::InvalidPath(String::from(
                    "negative index not supported in streaming LazyValue::for_each_at_path",
                )));
            };
            let rest = &segs[1..];
            let mut hit = false;
            let mut seen = 0usize;
            let mut inner_err: Option<QueryError> = None;
            v.array_items(|idx_cur, child| {
                seen = idx_cur + 1;
                if idx_cur == target {
                    hit = true;
                    if let Err(err) = lazy_walk_compiled(child.into_inner(), rest, allow_miss, f) {
                        inner_err = Some(err);
                    }
                    return Ok(false);
                }
                Ok(true)
            })?;
            if let Some(err) = inner_err
                && !(allow_miss && err.is_match_miss())
            {
                return Err(err);
            }
            if !hit && !allow_miss {
                return Err(QueryError::IndexOutOfBounds {
                    index: target,
                    len: seen,
                });
            }
            Ok(())
        }
        PathSegment::Wildcard => {
            let rest = &segs[1..];
            let mut inner_err: Option<QueryError> = None;
            if b == b'[' {
                v.array_items(|_, child| {
                    if let Err(err) = lazy_walk_compiled(child.into_inner(), rest, true, f)
                        && !err.is_match_miss()
                    {
                        inner_err = Some(err);
                        return Ok(false);
                    }
                    Ok(true)
                })?;
            } else if b == b'{' {
                v.object_values(|child| {
                    if let Err(err) = lazy_walk_compiled(child.into_inner(), rest, true, f)
                        && !err.is_match_miss()
                    {
                        inner_err = Some(err);
                        return Ok(false);
                    }
                    Ok(true)
                })?;
            } else {
                v.skip()?;
            }
            if let Some(err) = inner_err {
                return Err(err);
            }
            Ok(())
        }
        PathSegment::Slice { start, end, step } => {
            if b != b'[' {
                v.skip()?;
                return Ok(());
            }
            if *step <= 0 || start.is_some_and(|x| x < 0) || end.is_some_and(|x| x < 0) {
                return Err(QueryError::InvalidPath(String::from(
                    "negative slice bounds or non-positive step not supported in streaming LazyValue::for_each_at_path",
                )));
            }
            let s_min = start.unwrap_or(0).max(0) as usize;
            let e_max = end.map(|x| x.max(0) as usize);
            let step_u = *step as usize;
            let rest = &segs[1..];
            let mut inner_err: Option<QueryError> = None;
            v.array_items(|i, child| {
                if let Some(e) = e_max
                    && i >= e
                {
                    return Ok(false);
                }
                if i >= s_min
                    && (i - s_min).is_multiple_of(step_u)
                    && let Err(err) = lazy_walk_compiled(child.into_inner(), rest, true, f)
                    && !err.is_match_miss()
                {
                    inner_err = Some(err);
                    return Ok(false);
                }
                Ok(true)
            })?;
            if let Some(err) = inner_err {
                return Err(err);
            }
            Ok(())
        }
        PathSegment::RecursiveField(target_key) => {
            let rest = &segs[1..];
            lazy_walk_recursive_field(v.into_inner(), target_key, rest, f)
        }
        PathSegment::RecursiveWildcard => {
            let rest = &segs[1..];
            lazy_walk_recursive_all(v.into_inner(), rest, f)
        }
        PathSegment::Union(_) | PathSegment::RecursiveUnion(_) => {
            Err(QueryError::InvalidPath(String::from(
                "union selectors in JSONPath are supported via Tape::query_path / Arena::query_path / FlatArena::query_path",
            )))
        }
    }
}

fn lazy_walk_recursive_field<'a, F>(
    cur: &mut LazyOndemand<'a>,
    target_key: &str,
    rest: &[PathSegment],
    f: &mut F,
) -> Result<(), QueryError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>,
{
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    let mut inner_err: Option<QueryError> = None;
    if b == b'{' {
        v.object_entries(|k, child| {
            let c_cur = child.into_inner();
            let saved = c_cur.save_cursor();
            let (_, cb) = LazyValue::from_cur(&mut *c_cur).peek_byte()?;
            let is_container = cb == b'{' || cb == b'[';
            if k.as_ref() == target_key {
                if rest.is_empty() {
                    if let Err(err) = f(LazyValue::from_cur(&mut *c_cur)) {
                        inner_err = Some(QueryError::ParseError(err));
                        return Ok(false);
                    }
                } else if let Err(err) = lazy_walk_compiled(c_cur, rest, true, f)
                    && !err.is_match_miss()
                {
                    inner_err = Some(err);
                    return Ok(false);
                }
                if is_container {
                    c_cur.restore_cursor(saved);
                    if let Err(err) = lazy_walk_recursive_field(c_cur, target_key, rest, f) {
                        inner_err = Some(err);
                        return Ok(false);
                    }
                }
            } else if is_container
                && let Err(err) = lazy_walk_recursive_field(c_cur, target_key, rest, f)
            {
                inner_err = Some(err);
                return Ok(false);
            }
            Ok(true)
        })?;
    } else if b == b'[' {
        v.array_items(|_, child| {
            if let Err(err) = lazy_walk_recursive_field(child.into_inner(), target_key, rest, f) {
                inner_err = Some(err);
                return Ok(false);
            }
            Ok(true)
        })?;
    } else {
        v.skip()?;
    }
    if let Some(err) = inner_err {
        return Err(err);
    }
    Ok(())
}

fn lazy_walk_recursive_all<'a, F>(
    cur: &mut LazyOndemand<'a>,
    rest: &[PathSegment],
    f: &mut F,
) -> Result<(), QueryError>
where
    F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>,
{
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    let mut inner_err: Option<QueryError> = None;
    if b == b'{' {
        v.object_entries(|_, child| {
            let c_cur = child.into_inner();
            let saved = c_cur.save_cursor();
            let (_, cb) = LazyValue::from_cur(&mut *c_cur).peek_byte()?;
            let is_container = cb == b'{' || cb == b'[';
            if rest.is_empty() {
                if let Err(err) = f(LazyValue::from_cur(&mut *c_cur)) {
                    inner_err = Some(QueryError::ParseError(err));
                    return Ok(false);
                }
            } else if let Err(err) = lazy_walk_compiled(c_cur, rest, true, f)
                && !err.is_match_miss()
            {
                inner_err = Some(err);
                return Ok(false);
            }
            if is_container {
                c_cur.restore_cursor(saved);
                if let Err(err) = lazy_walk_recursive_all(c_cur, rest, f) {
                    inner_err = Some(err);
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
    } else if b == b'[' {
        v.array_items(|_, child| {
            let c_cur = child.into_inner();
            let saved = c_cur.save_cursor();
            let (_, cb) = LazyValue::from_cur(&mut *c_cur).peek_byte()?;
            let is_container = cb == b'{' || cb == b'[';
            if rest.is_empty() {
                if let Err(err) = f(LazyValue::from_cur(&mut *c_cur)) {
                    inner_err = Some(QueryError::ParseError(err));
                    return Ok(false);
                }
            } else if let Err(err) = lazy_walk_compiled(c_cur, rest, true, f)
                && !err.is_match_miss()
            {
                inner_err = Some(err);
                return Ok(false);
            }
            if is_container {
                c_cur.restore_cursor(saved);
                if let Err(err) = lazy_walk_recursive_all(c_cur, rest, f) {
                    inner_err = Some(err);
                    return Ok(false);
                }
            }
            Ok(true)
        })?;
    } else {
        v.skip()?;
    }
    if let Some(err) = inner_err {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParserScratch, parse, parse_flat, parse_tape};

    #[test]
    fn rfc6901_spec_examples_match_across_all_models() {
        let doc = r#"{
            "foo": ["bar", "baz"],
            "": 0,
            "a/b": 1,
            "c%d": 2,
            "e^f": 3,
            "g|h": 4,
            "i\\j": 5,
            "k\"l": 6,
            " ": 7,
            "m~n": 8,
            "~1": 9
        }"#;

        let cases = [
            ("/foo/0", Some("bar"), None),
            ("/", None, Some(0i64)),
            ("/a~1b", None, Some(1)),
            ("/c%d", None, Some(2)),
            ("/e^f", None, Some(3)),
            ("/g|h", None, Some(4)),
            ("/i\\j", None, Some(5)),
            ("/k\"l", None, Some(6)),
            ("/ ", None, Some(7)),
            ("/m~0n", None, Some(8)),
            // Single-pass decode: ~01 -> ~1, not /
            ("/~01", None, Some(9)),
        ];

        let tape = parse_tape(doc).unwrap();
        let flat = parse_flat(doc).unwrap();
        let arena = parse(doc).unwrap();
        let mut scratch = ParserScratch::new();

        // Empty pointer returns root.
        assert!(tape.at_pointer("").unwrap().is_object());
        assert!(flat.at_pointer_root("").unwrap().is_object());
        assert!(arena.at_pointer_root("").unwrap().is_object());

        for (ptr, want_str, want_i64) in cases {
            let tv = tape.at_pointer(ptr).unwrap();
            let fv = flat.at_pointer_root(ptr).unwrap();
            let av = arena.at_pointer_root(ptr).unwrap();

            let mut lazy = LazyOndemand::from_scratch(doc, &mut scratch).unwrap();
            let lv = lazy.root().unwrap().at_pointer(ptr).unwrap();

            let mut od = Ondemand::from_scratch(doc, &mut scratch).unwrap();
            let ov = od.root_lazy().unwrap().at_pointer(ptr).unwrap();

            if let Some(ws) = want_str {
                assert_eq!(tv.as_str(), Some(ws), "tape {ptr}");
                assert_eq!(fv.as_str(&flat), Some(ws), "flat {ptr}");
                assert_eq!(av.as_str(&arena), Some(ws), "arena {ptr}");
                assert_eq!(lv.as_str().unwrap().as_deref(), Some(ws), "lazy {ptr}");
                assert_eq!(ov.as_str().unwrap().as_deref(), Some(ws), "ondemand {ptr}");
            } else if let Some(wi) = want_i64 {
                assert_eq!(tv.as_i64(), Some(wi), "tape {ptr}");
                assert_eq!(fv.as_i64(), Some(wi), "flat {ptr}");
                assert_eq!(av.as_i64(), Some(wi), "arena {ptr}");
                assert_eq!(lv.as_i64().unwrap(), Some(wi), "lazy {ptr}");
                assert_eq!(
                    ov.as_number().unwrap().and_then(|n| n.as_i64()),
                    Some(wi),
                    "ondemand {ptr}"
                );
            }
            lazy.into_scratch(&mut scratch);
        }

        // Error cases
        assert!(matches!(
            tape.at_pointer("foo"),
            Err(QueryError::InvalidPointer(_))
        ));
        assert!(matches!(
            tape.at_pointer("/a~2b"),
            Err(QueryError::InvalidPointer(_))
        ));
        assert!(matches!(
            tape.at_pointer("/a~"),
            Err(QueryError::InvalidPointer(_))
        ));
        assert!(matches!(
            tape.at_pointer("/foo/01"),
            Err(QueryError::IncorrectType { .. })
        ));
        assert!(matches!(
            tape.at_pointer("/foo/-"),
            Err(QueryError::IndexOutOfBounds { .. })
        ));
        assert!(matches!(
            tape.at_pointer("/foo/99"),
            Err(QueryError::IndexOutOfBounds { .. })
        ));
        assert!(matches!(
            tape.at_pointer("/missing"),
            Err(QueryError::NoSuchField(_))
        ));
    }

    #[test]
    fn jsonpath_wildcards_slices_unions_and_streaming_match() {
        let doc = r#"{
            "statuses": [
                {"id": 10, "user": {"id_str": "u1", "name": "alice"}, "tags": ["a", "b", "c"]},
                {"id": 20, "user": {"name": "bob"}},
                {"id": 30, "user": {"id_str": "u3", "name": "carol"}, "tags": ["x", "y"]}
            ],
            "a.b": {"nested": [100, 200, 300]}
        }"#;

        let tape = parse_tape(doc).unwrap();
        let flat = parse_flat(doc).unwrap();
        let arena = parse(doc).unwrap();

        // Deterministic paths
        assert_eq!(
            tape.at_path("$.statuses[2].user.id_str").unwrap().as_str(),
            Some("u3")
        );
        assert_eq!(
            flat.at_path(flat.root(), "$['a.b'].nested[1]")
                .unwrap()
                .as_i64(),
            Some(200)
        );
        assert_eq!(
            arena
                .at_path(arena.root(), "$.statuses[0].id")
                .unwrap()
                .as_i64(),
            Some(10)
        );

        // Conversion to JSON Pointer
        assert_eq!(
            json_path_to_pointer("$.statuses[0]['a/b~c']").unwrap(),
            "/statuses/0/a~1b~0c"
        );
        assert!(json_path_to_pointer("$.statuses[*].id").is_err());

        // Wildcard query across Tape, FlatArena, Arena, and LazyOndemand
        let tape_ids: Vec<&str> = tape
            .query_path("$.statuses[*].user.id_str")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(tape_ids, ["u1", "u3"]);

        let flat_ids: Vec<&str> = flat
            .query_path(flat.root(), "$.statuses[*].user.id_str")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str(&flat))
            .collect();
        assert_eq!(flat_ids, ["u1", "u3"]);

        let arena_ids: Vec<&str> = arena
            .query_path(arena.root(), "$.statuses[*].user.id_str")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str(&arena))
            .collect();
        assert_eq!(arena_ids, ["u1", "u3"]);

        let mut scratch = ParserScratch::new();
        let mut lazy = LazyOndemand::from_scratch(doc, &mut scratch).unwrap();
        let mut lazy_ids = Vec::new();
        lazy.root()
            .unwrap()
            .for_each_at_path("$.statuses[*].user.id_str", |v| {
                if let Some(s) = v.as_str()? {
                    lazy_ids.push(s.into_owned());
                }
                Ok(())
            })
            .unwrap();
        lazy.finish().unwrap();
        assert_eq!(lazy_ids, ["u1", "u3"]);

        // Negative index, slice, union, and recursive descent on DOM models
        let neg: Vec<i64> = tape
            .query_path("$['a.b'].nested[-1]")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_i64())
            .collect();
        assert_eq!(neg, [300]);

        let sliced: Vec<i64> = tape
            .query_path("$.statuses[0:3:2].id")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_i64())
            .collect();
        assert_eq!(sliced, [10, 30]);

        let union: Vec<i64> = tape
            .query_path("$['a.b'].nested[2, 0]")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_i64())
            .collect();
        assert_eq!(union, [300, 100]);

        let rec: Vec<&str> = tape
            .query_path("$..name")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(rec, ["alice", "bob", "carol"]);
    }

    #[test]
    fn jsonpath_escapes_slice_whitespace_step_overflow_and_lazy_recursive() {
        // Non-ASCII unknown escape returns InvalidPath instead of panicking on UTF-8 boundary.
        assert!(CompiledJsonPath::parse("$['\\\u{00e9}']").is_err());

        // Unicode escapes + surrogate pair + slice whitespace around ':'.
        let doc = r#"{"arr":[10,20,30],"\u0061":1,"\uD83D\uDE00":"smile"}"#;
        let t = parse_tape(doc).unwrap();
        assert_eq!(t.at_path(r#"$['\u0061']"#).unwrap().as_i64(), Some(1));
        let hits: Vec<i64> = t
            .query_path("$.arr[ 0 : 3 : 2 ]")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_i64())
            .collect();
        assert_eq!(hits, [10, 30]);
        assert_eq!(
            t.at_path(r#"$['\uD83D\uDE00']"#).unwrap().as_str(),
            Some("smile")
        );

        // Extreme slice steps do not overflow.
        let extreme: Vec<i64> = t
            .query_path("$.arr[0:3:9223372036854775807]")
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_i64())
            .collect();
        assert_eq!(extreme, [10]);

        // LazyValue $..a.b and $..* must recurse into matching subtrees and nested containers.
        let nested = r#"{"a":{"a":{"b":1},"c":{"a":{"b":2}}},"x":[3,{"y":4}]}"#;
        let mut lazy1 = LazyOndemand::new(nested).unwrap();
        let mut ab_hits = Vec::new();
        lazy1
            .root()
            .unwrap()
            .for_each_at_path("$..a.b", |v| {
                if let Some(n) = v.as_i64()? {
                    ab_hits.push(n);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(ab_hits, [1, 2]);

        let mut lazy2 = LazyOndemand::new(nested).unwrap();
        let mut star_nums = Vec::new();
        lazy2
            .root()
            .unwrap()
            .for_each_at_path("$..*", |v| {
                if let Some(n) = v.as_i64()? {
                    star_nums.push(n);
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(star_nums, [1, 2, 3, 4]);
    }
}
