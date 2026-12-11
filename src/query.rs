// SPDX-License-Identifier: Apache-2.0

//! RFC 6901 JSON Pointer and RFC 9535 JSONPath query support across all `jtanukison` models (`#![no_std]` + `alloc`).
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
use crate::index_parser::{decode_simple_escape, decode_unicode_escape};
use crate::ondemand::{LazyOndemand, LazyValue, Ondemand, Value as OndemandValue};
use crate::parser::JsonParseError;
use crate::tape::{FlatArena, FlatValue, Tape, TapeValue};
use crate::value::{Arena, Value};
use alloc::{format, string::String, vec::Vec};
use core::fmt;
/// Errors produced when parsing or evaluating a JSON Pointer or JSONPath query.
#[derive(Clone, Debug)]
pub enum QueryError {
    /// Malformed RFC 6901 JSON Pointer syntax.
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
    fn from(err: JsonParseError) -> Self {
        Self::ParseError(err)
    }
}
impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPointer(m) => write!(f, "Invalid JSON Pointer: {m}"),
            Self::InvalidPath(m) => write!(f, "Invalid JSONPath: {m}"),
            Self::NoSuchField(k) => write!(f, "No such field: '{k}'"),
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
macro_rules! err_ctor {
    ($fn_name:ident, $var:ident) => {
        fn $fn_name(msg: &str) -> QueryError {
            QueryError::$var(String::from(msg))
        }
    };
}
err_ctor!(inv_ptr, InvalidPointer);
err_ctor!(inv_path, InvalidPath);
fn inv_fmt(args: fmt::Arguments<'_>) -> QueryError {
    QueryError::InvalidPath(format!("{args}"))
}
fn decode_pointer_into(raw: &str, out: &mut String) -> Result<(), QueryError> {
    out.clear();
    out.reserve(raw.len());
    let (bytes, mut i, mut cs) = (raw.as_bytes(), 0usize, 0usize);
    while i < bytes.len() {
        if bytes[i] == b'~' {
            out.push_str(&raw[cs..i]);
            let esc = *bytes
                .get(i + 1)
                .ok_or_else(|| inv_ptr("trailing '~' in reference token"))?;
            match esc {
                b'0' => out.push('~'),
                b'1' => out.push('/'),
                other => {
                    return Err(QueryError::InvalidPointer(format!(
                        "invalid escape '~{}'",
                        other as char
                    )));
                }
            }
            i += 2;
            cs = i;
        } else {
            i += 1;
        }
    }
    if cs < raw.len() {
        out.push_str(&raw[cs..]);
    }
    Ok(())
}
#[inline(always)]
fn walk_pointer_tokens(
    pointer: &str,
    mut step: impl FnMut(&str) -> Result<(), QueryError>,
) -> Result<(), QueryError> {
    if pointer.is_empty() {
        return Ok(());
    }
    let pbytes = pointer.as_bytes();
    if pbytes[0] != b'/' {
        return Err(inv_ptr("non-empty JSON Pointer must start with '/'"));
    }
    let (mut i, plen, mut scratch) = (1usize, pbytes.len(), String::new());
    loop {
        let (start, mut has_tilde) = (i, false);
        while i < plen {
            let b = unsafe { *pbytes.get_unchecked(i) };
            if b == b'/' {
                break;
            }
            has_tilde |= b == b'~';
            i += 1;
        }
        let raw = &pointer[start..i];
        if !has_tilde {
            step(raw)?;
        } else {
            decode_pointer_into(raw, &mut scratch)?;
            step(&scratch)?;
        }
        if i >= plen {
            return Ok(());
        }
        i += 1;
    }
}
fn parse_pointer_array_index(token: &str, len_hint: Option<usize>) -> Result<usize, QueryError> {
    let oob = |index| QueryError::IndexOutOfBounds {
        index,
        len: len_hint.unwrap_or(0),
    };
    if token == "-" {
        return Err(oob(len_hint.unwrap_or(0)));
    }
    let bytes = token.as_bytes();
    let bad = |expected| QueryError::IncorrectType { expected };
    if token.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return Err(bad(if token.is_empty() {
            "non-negative integer array index"
        } else {
            "canonical array index without leading zero"
        }));
    }
    let mut idx = 0usize;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return Err(bad("non-negative integer array index"));
        }
        idx = idx
            .checked_mul(10)
            .and_then(|v| v.checked_add(usize::from(d)))
            .ok_or_else(|| oob(usize::MAX))?;
    }
    Ok(idx)
}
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
/// Selector inside a JSONPath bracket expression `[...]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSelector {
    Field(String),
    Index(isize),
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    },
    Wildcard,
}
/// Compiled JSONPath step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSegment {
    Field(String),
    Index(isize),
    Slice {
        start: Option<isize>,
        end: Option<isize>,
        step: isize,
    },
    Wildcard,
    Union(Vec<PathSelector>),
    RecursiveField(String),
    RecursiveWildcard,
    RecursiveUnion(Vec<PathSelector>),
}
/// Pre-compiled JSONPath query for repeated evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledJsonPath {
    segments: Vec<PathSegment>,
    has_non_deterministic: bool,
}
impl CompiledJsonPath {
    /// Parse a JSONPath query string (e.g. `"$.statuses[*].user.id_str"`, `".a[0].b"`, `"$"`).
    pub fn parse(path: &str) -> Result<Self, QueryError> {
        let s = path.trim();
        if s.is_empty() {
            return Err(inv_path("empty JSONPath"));
        }
        let s = s.strip_prefix('$').unwrap_or(s);
        let (bytes, mut i, mut segments, mut non_det) = (s.as_bytes(), 0usize, Vec::new(), false);
        if !s.is_empty() && !matches!(bytes[0], b'.' | b'[') {
            return Err(inv_fmt(format_args!("expected '.' or '[' in '{path}'")));
        }
        while i < bytes.len() {
            if bytes[i] == b'.' {
                let rec = bytes.get(i + 1) == Some(&b'.');
                i += 1 + usize::from(rec);
                non_det |= rec;
                if i >= bytes.len() {
                    return Err(inv_path("trailing '.' in JSONPath"));
                }
                if bytes[i] == b'*' {
                    i += 1;
                    non_det = true;
                    segments.push(if rec {
                        PathSegment::RecursiveWildcard
                    } else {
                        PathSegment::Wildcard
                    });
                } else if rec && bytes[i] == b'[' {
                    let (sels, ni) = parse_bracket_selectors(s, i)?;
                    i = ni;
                    segments.push(match sels.as_slice() {
                        [PathSelector::Field(k)] => PathSegment::RecursiveField(k.clone()),
                        [PathSelector::Wildcard] => PathSegment::RecursiveWildcard,
                        _ => PathSegment::RecursiveUnion(sels),
                    });
                } else {
                    let (ident, ni) = parse_dot_ident(s, i)?;
                    i = ni;
                    let k = String::from(ident);
                    segments.push(if rec {
                        PathSegment::RecursiveField(k)
                    } else {
                        PathSegment::Field(k)
                    });
                }
            } else if bytes[i] == b'[' {
                let (mut sels, ni) = parse_bracket_selectors(s, i)?;
                i = ni;
                if sels.len() == 1 {
                    match sels.pop().expect("len == 1") {
                        PathSelector::Field(k) => segments.push(PathSegment::Field(k)),
                        PathSelector::Index(idx) => {
                            non_det |= idx < 0;
                            segments.push(PathSegment::Index(idx));
                        }
                        PathSelector::Slice { start, end, step } => {
                            non_det = true;
                            segments.push(PathSegment::Slice { start, end, step });
                        }
                        PathSelector::Wildcard => {
                            non_det = true;
                            segments.push(PathSegment::Wildcard);
                        }
                    }
                } else {
                    non_det = true;
                    segments.push(PathSegment::Union(sels));
                }
            } else {
                return Err(inv_fmt(format_args!(
                    "unexpected '{}' in '{path}'",
                    bytes[i] as char
                )));
            }
        }
        Ok(Self {
            segments,
            has_non_deterministic: non_det,
        })
    }
    crate::impl_methods!(
        pub fn segments(&self) -> &[PathSegment] => &self.segments;
        pub fn is_deterministic(&self) -> bool => !self.has_non_deterministic;
    );
}
fn parse_dot_ident(s: &str, start: usize) -> Result<(&str, usize), QueryError> {
    let (bytes, mut i) = (s.as_bytes(), start);
    while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'[' {
        if bytes[i].is_ascii_whitespace() {
            return Err(inv_fmt(format_args!("whitespace in identifier '{s}'")));
        }
        i += 1;
    }
    if i == start {
        return Err(inv_fmt(format_args!(
            "empty identifier at {start} in '{s}'"
        )));
    }
    Ok((&s[start..i], i))
}
fn decode_bracket_quoted(
    s: &str,
    bytes: &[u8],
    start_quote: usize,
) -> Result<(String, usize), QueryError> {
    let (quote, mut i, mut key, mut cs) = (
        bytes[start_quote],
        start_quote + 1,
        String::new(),
        start_quote + 1,
    );
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            key.push_str(&s[cs..i]);
            let esc = *bytes
                .get(i + 1)
                .ok_or_else(|| inv_path("unterminated escape"))?;
            if let Some(ch) = (esc == b'\'')
                .then_some('\'')
                .or_else(|| decode_simple_escape(esc).map(char::from))
            {
                key.push(ch);
                i += 2;
            } else if esc == b'u' {
                let (c, ni) = decode_unicode_escape(bytes, i + 2, bytes.len())
                    .map_err(|(_, m)| inv_path(m))?;
                key.push(c);
                i = ni;
            } else {
                return Err(inv_fmt(format_args!(
                    "invalid escape '\\{}'",
                    s[i + 1..].chars().next().unwrap_or('?')
                )));
            }
            cs = i;
        } else if bytes[i] == quote {
            key.push_str(&s[cs..i]);
            return Ok((key, i + 1));
        } else {
            i += 1;
        }
    }
    Err(inv_path("unclosed quoted key inside '[...]'"))
}
fn parse_bracket_selectors(
    s: &str,
    open_idx: usize,
) -> Result<(Vec<PathSelector>, usize), QueryError> {
    let parse_int = |p: &str, raw: &str| {
        p.parse::<isize>()
            .map_err(|_| inv_fmt(format_args!("invalid integer '{p}' in '{raw}'")))
    };
    let parse_opt = |p: &str, raw: &str| {
        (!p.trim().is_empty())
            .then(|| parse_int(p.trim(), raw))
            .transpose()
    };
    let (bytes, mut i, mut out) = (s.as_bytes(), open_idx + 1, Vec::new());
    loop {
        i += bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        let &b = bytes.get(i).ok_or_else(|| inv_path("unclosed '['"))?;
        if b == b'\'' || b == b'"' {
            let (key, ni) = decode_bracket_quoted(s, bytes, i)?;
            i = ni;
            out.push(PathSelector::Field(key));
        } else if b == b'*' {
            i += 1;
            out.push(PathSelector::Wildcard);
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b',' && bytes[i] != b']' {
                i += 1;
            }
            let raw = s[start..i].trim();
            if raw.is_empty() {
                return Err(inv_path("empty selector inside '[...]'"));
            }
            if raw.contains(':') {
                let parts: Vec<&str> = raw.split(':').collect();
                if parts.len() > 3 {
                    return Err(inv_fmt(format_args!("invalid slice '{raw}'")));
                }
                let step = parts
                    .get(2)
                    .map(|p| p.trim())
                    .filter(|p| !p.is_empty())
                    .map_or(Ok(1), |p| parse_int(p, raw))?;
                out.push(PathSelector::Slice {
                    start: parse_opt(parts[0], raw)?,
                    end: parse_opt(parts[1], raw)?,
                    step,
                });
            } else {
                out.push(PathSelector::Index(parse_int(raw, raw)?));
            }
        }
        i += bytes[i..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        match bytes.get(i).copied() {
            Some(b',') => i += 1,
            Some(b']') => return Ok((out, i + 1)),
            Some(o) => {
                return Err(inv_fmt(format_args!(
                    "expected ',' or ']', found '{}'",
                    o as char
                )));
            }
            None => return Err(inv_path("unclosed '['")),
        }
    }
}
/// Convert a deterministic JSONPath into an RFC 6901 JSON Pointer.
pub fn json_path_to_pointer(path: &str) -> Result<String, QueryError> {
    let compiled = CompiledJsonPath::parse(path)?;
    if !compiled.is_deterministic() {
        return Err(inv_path(
            "non-deterministic JSONPath cannot be converted to a JSON Pointer",
        ));
    }
    let mut ptr = String::with_capacity(path.len());
    for seg in &compiled.segments {
        match seg {
            PathSegment::Field(k) => append_pointer_token(&mut ptr, k),
            PathSegment::Index(idx) if *idx >= 0 => {
                let _ = fmt::write(&mut ptr, format_args!("/{idx}"));
            }
            _ => return Err(inv_path("non-deterministic JSONPath segment")),
        }
    }
    Ok(ptr)
}
trait QueryNode<'a>: Copy {
    fn is_object(self) -> bool;
    fn is_array(self) -> bool;
    fn container_len(self) -> usize;
    fn object_get(self, key: &str) -> Option<Self>;
    fn array_get(self, index: usize) -> Option<Self>;
    fn push_object_values(self, out: &mut Vec<Self>);
    fn push_array_values(self, out: &mut Vec<Self>);
}
fn resolve_array_index(idx: isize, len: usize) -> Option<usize> {
    if idx >= 0 {
        usize::try_from(idx).ok().filter(|&u| u < len)
    } else {
        len.checked_sub(idx.unsigned_abs())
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
    fn next(&mut self) -> Option<usize> {
        let active = if self.step > 0 {
            self.cur < self.end
        } else {
            self.cur > self.end
        };
        if !active {
            return None;
        }
        let out = self.cur as usize;
        self.cur = self.cur.checked_add(self.step).unwrap_or(self.end);
        Some(out)
    }
}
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
    let norm = |b: Option<isize>, def: isize| b.map_or(def, |v| if v >= 0 { v } else { len_i + v });
    let (cur, end) = if step > 0 {
        (
            norm(start, 0).clamp(0, len_i),
            norm(end, len_i).clamp(0, len_i),
        )
    } else {
        (
            norm(start, len_i - 1).clamp(-1, len_i - 1),
            norm(end, -len_i - 1).clamp(-1, len_i - 1),
        )
    };
    SliceIndexIter { cur, end, step }
}
fn step_node_field<'a, N: QueryNode<'a>>(cur: N, key: &str) -> Result<N, QueryError> {
    if !cur.is_object() {
        return Err(QueryError::IncorrectType { expected: "object" });
    }
    cur.object_get(key)
        .ok_or_else(|| QueryError::NoSuchField(String::from(key)))
}
fn step_node_index<'a, N: QueryNode<'a>>(cur: N, idx: usize) -> Result<N, QueryError> {
    if !cur.is_array() {
        return Err(QueryError::IncorrectType { expected: "array" });
    }
    let len = cur.container_len();
    cur.array_get(idx)
        .ok_or(QueryError::IndexOutOfBounds { index: idx, len })
}
fn eval_pointer<'a, N: QueryNode<'a>>(mut cur: N, pointer: &str) -> Result<N, QueryError> {
    walk_pointer_tokens(pointer, |tok| {
        cur = if cur.is_object() {
            step_node_field(cur, tok)?
        } else if cur.is_array() {
            step_node_index(
                cur,
                parse_pointer_array_index(tok, Some(cur.container_len()))?,
            )?
        } else {
            return Err(QueryError::IncorrectType {
                expected: "object or array",
            });
        };
        Ok(())
    })?;
    Ok(cur)
}
fn eval_at_path<'a, N: QueryNode<'a>>(mut cur: N, path: &str) -> Result<N, QueryError> {
    let compiled = CompiledJsonPath::parse(path)?;
    if !compiled.is_deterministic() {
        return Err(inv_path("non-deterministic JSONPath; use query_path()"));
    }
    for seg in compiled.segments() {
        cur = match seg {
            PathSegment::Field(key) => step_node_field(cur, key)?,
            PathSegment::Index(idx) => {
                let len = if cur.is_array() {
                    cur.container_len()
                } else {
                    0
                };
                let u = usize::try_from(*idx)
                    .map_err(|_| QueryError::IndexOutOfBounds { index: 0, len })?;
                step_node_index(cur, u)?
            }
            _ => return Err(inv_path("non-deterministic JSONPath")),
        };
    }
    Ok(cur)
}
#[derive(Clone, Copy)]
enum SelRef<'a> {
    Field(&'a str),
    Index(isize),
    Slice(Option<isize>, Option<isize>, isize),
    Wildcard,
}
impl<'a> From<&'a PathSelector> for SelRef<'a> {
    fn from(s: &'a PathSelector) -> Self {
        match s {
            PathSelector::Field(k) => Self::Field(k),
            PathSelector::Index(i) => Self::Index(*i),
            PathSelector::Slice { start, end, step } => Self::Slice(*start, *end, *step),
            PathSelector::Wildcard => Self::Wildcard,
        }
    }
}
fn eval_sel<'a, N: QueryNode<'a>>(node: N, sel: SelRef<'_>, out: &mut Vec<N>) {
    match sel {
        SelRef::Field(key) if node.is_object() => out.extend(node.object_get(key)),
        SelRef::Index(idx) if node.is_array() => out
            .extend(resolve_array_index(idx, node.container_len()).and_then(|u| node.array_get(u))),
        SelRef::Slice(start, end, step) if node.is_array() => {
            out.extend(
                eval_slice_indices(node.container_len(), start, end, step)
                    .filter_map(|u| node.array_get(u)),
            );
        }
        SelRef::Wildcard if node.is_object() => node.push_object_values(out),
        SelRef::Wildcard if node.is_array() => node.push_array_values(out),
        _ => {}
    }
}
fn walk_descendants<'a, N: QueryNode<'a>>(root: N, stack: &mut Vec<N>, mut visit: impl FnMut(N)) {
    stack.clear();
    stack.push(root);
    while let Some(node) = stack.pop() {
        visit(node);
        let base = stack.len();
        if node.is_object() {
            node.push_object_values(stack);
        } else if node.is_array() {
            node.push_array_values(stack);
        }
        stack[base..].reverse();
    }
}
fn eval_node_segment<'a, N: QueryNode<'a>>(
    node: N,
    seg: &PathSegment,
    next: &mut Vec<N>,
    stack: &mut Vec<N>,
) {
    match seg {
        PathSegment::Field(k) => eval_sel(node, SelRef::Field(k), next),
        PathSegment::Index(i) => eval_sel(node, SelRef::Index(*i), next),
        PathSegment::Slice { start, end, step } => {
            eval_sel(node, SelRef::Slice(*start, *end, *step), next)
        }
        PathSegment::Wildcard => eval_sel(node, SelRef::Wildcard, next),
        PathSegment::Union(sels) => sels.iter().for_each(|s| eval_sel(node, s.into(), next)),
        PathSegment::RecursiveField(k) => {
            walk_descendants(node, stack, |d| eval_sel(d, SelRef::Field(k), next))
        }
        PathSegment::RecursiveWildcard => {
            walk_descendants(node, stack, |d| eval_sel(d, SelRef::Wildcard, next))
        }
        PathSegment::RecursiveUnion(sels) => walk_descendants(node, stack, |d| {
            sels.iter().for_each(|s| eval_sel(d, s.into(), next))
        }),
    }
}
fn eval_compiled_query<'a, N: QueryNode<'a>>(root: N, path: &CompiledJsonPath) -> Vec<N> {
    let (mut cur, mut next, mut stack) = (alloc::vec![root], Vec::new(), Vec::new());
    for seg in path.segments() {
        next.clear();
        for &node in &cur {
            eval_node_segment(node, seg, &mut next, &mut stack);
        }
        core::mem::swap(&mut cur, &mut next);
        if cur.is_empty() {
            break;
        }
    }
    cur
}
impl<'t, 'a> QueryNode<'t> for TapeValue<'t, 'a> {
    fn is_object(self) -> bool {
        TapeValue::is_object(&self)
    }
    fn is_array(self) -> bool {
        TapeValue::is_array(&self)
    }
    fn container_len(self) -> usize {
        TapeValue::len(&self)
    }
    fn object_get(self, key: &str) -> Option<Self> {
        TapeValue::get(&self, key)
    }
    fn array_get(self, index: usize) -> Option<Self> {
        TapeValue::get_index(&self, index)
    }
    fn push_object_values(self, out: &mut Vec<Self>) {
        out.extend(self.object_iter().map(|(_, v)| v));
    }
    fn push_array_values(self, out: &mut Vec<Self>) {
        out.extend(self.array_iter());
    }
}
impl<'t, 'a> TapeValue<'t, 'a> {
    crate::impl_methods!(
        pub fn at_pointer(&self, pointer: &str) -> Result<TapeValue<'t, 'a>, QueryError> => eval_pointer(*self, pointer);
        pub fn at_path(&self, path: &str) -> Result<TapeValue<'t, 'a>, QueryError> => eval_at_path(*self, path);
        pub fn query_path(&self, path: &str) -> Result<Vec<TapeValue<'t, 'a>>, QueryError> => Ok(self.query_compiled(&CompiledJsonPath::parse(path)?));
        pub fn query_compiled(&self, path: &CompiledJsonPath) -> Vec<TapeValue<'t, 'a>> => eval_compiled_query(*self, path);
    );
}
impl<'a> Tape<'a> {
    crate::impl_methods!(
        pub fn at_pointer(&self, pointer: &str) -> Result<TapeValue<'_, 'a>, QueryError> => self.root_or_err()?.at_pointer(pointer);
        pub fn at_path(&self, path: &str) -> Result<TapeValue<'_, 'a>, QueryError> => self.root_or_err()?.at_path(path);
        pub fn query_path(&self, path: &str) -> Result<Vec<TapeValue<'_, 'a>>, QueryError> => self.root_or_err()?.query_path(path);
    );
    fn root_or_err(&self) -> Result<TapeValue<'_, 'a>, QueryError> {
        self.try_root().ok_or(QueryError::IncorrectType {
            expected: "parsed root value",
        })
    }
    pub fn query_compiled(&self, path: &CompiledJsonPath) -> Vec<TapeValue<'_, 'a>> {
        self.try_root()
            .map_or_else(Vec::new, |r| r.query_compiled(path))
    }
}
macro_rules! impl_arena_query {
    ($ArenaTy:ident, $ValTy:ident, $CursorTy:ident, $obj_variant:path) => {
        #[derive(Clone, Copy)]
        struct $CursorTy<'a> {
            arena: &'a $ArenaTy,
            val: $ValTy,
        }
        impl<'a> QueryNode<'a> for $CursorTy<'a> {
            fn is_object(self) -> bool {
                self.val.is_object()
            }
            fn is_array(self) -> bool {
                self.val.is_array()
            }
            fn container_len(self) -> usize {
                self.val.len(self.arena)
            }
            fn object_get(self, key: &str) -> Option<Self> {
                self.val.get(self.arena, key).map(|val| Self {
                    arena: self.arena,
                    val,
                })
            }
            fn array_get(self, index: usize) -> Option<Self> {
                self.val.get_index(self.arena, index).map(|val| Self {
                    arena: self.arena,
                    val,
                })
            }
            fn push_object_values(self, out: &mut Vec<Self>) {
                if let $obj_variant(idx) = self.val {
                    out.extend(self.arena.object_iter(idx).map(|(_, val)| Self {
                        arena: self.arena,
                        val,
                    }));
                }
            }
            fn push_array_values(self, out: &mut Vec<Self>) {
                if let Some(elems) = self.val.as_array(self.arena) {
                    out.extend(elems.iter().map(|&val| Self {
                        arena: self.arena,
                        val,
                    }));
                }
            }
        }
        impl $ArenaTy {
            crate::impl_methods!(
                pub fn at_pointer(&self, val: $ValTy, pointer: &str) -> Result<$ValTy, QueryError> => eval_pointer($CursorTy { arena: self, val }, pointer).map(|c| c.val);
                pub fn at_pointer_root(&self, pointer: &str) -> Result<$ValTy, QueryError> => self.at_pointer(self.root(), pointer);
                pub fn at_path(&self, val: $ValTy, path: &str) -> Result<$ValTy, QueryError> => eval_at_path($CursorTy { arena: self, val }, path).map(|c| c.val);
                pub fn query_path(&self, val: $ValTy, path: &str) -> Result<Vec<$ValTy>, QueryError> => Ok(self.query_compiled(val, &CompiledJsonPath::parse(path)?));
            );
            pub fn query_compiled(&self, val: $ValTy, path: &CompiledJsonPath) -> Vec<$ValTy> {
                eval_compiled_query($CursorTy { arena: self, val }, path)
                    .into_iter()
                    .map(|c| c.val)
                    .collect()
            }
        }
    };
}
impl_arena_query!(FlatArena, FlatValue, FlatCursor, FlatValue::Object);
impl_arena_query!(Arena, Value, ArenaCursor, Value::Object);
trait ForwardCursor<'a> {
    fn peek_byte(&mut self) -> Result<u8, JsonParseError>;
    fn seek_key(&mut self, key: &str) -> Result<bool, JsonParseError>;
    fn seek_index(&mut self, idx: usize) -> Result<(bool, usize), JsonParseError>;
}
macro_rules! impl_forward_cursor {
    ($Cur:ty, $Val:ident) => {
        impl<'a> ForwardCursor<'a> for $Cur {
            #[inline(always)]
            fn peek_byte(&mut self) -> Result<u8, JsonParseError> {
                $Val::from_cur(self).peek_byte().map(|(_, b)| b)
            }
            #[inline(always)]
            fn seek_key(&mut self, key: &str) -> Result<bool, JsonParseError> {
                $Val::from_cur(self).seek_object_key_forward(key)
            }
            #[inline(always)]
            fn seek_index(&mut self, idx: usize) -> Result<(bool, usize), JsonParseError> {
                $Val::from_cur(self).seek_array_index_forward(idx)
            }
        }
    };
}
impl_forward_cursor!(Ondemand<'a>, OndemandValue);
impl_forward_cursor!(LazyOndemand<'a>, LazyValue);
fn forward_step_field<'a>(cur: &mut impl ForwardCursor<'a>, key: &str) -> Result<(), QueryError> {
    if cur.peek_byte()? != b'{' {
        return Err(QueryError::IncorrectType { expected: "object" });
    }
    cur.seek_key(key)?
        .then_some(())
        .ok_or_else(|| QueryError::NoSuchField(String::from(key)))
}
fn forward_step_index<'a>(cur: &mut impl ForwardCursor<'a>, idx: usize) -> Result<(), QueryError> {
    if cur.peek_byte()? != b'[' {
        return Err(QueryError::IncorrectType { expected: "array" });
    }
    let (found, len) = cur.seek_index(idx)?;
    found
        .then_some(())
        .ok_or(QueryError::IndexOutOfBounds { index: idx, len })
}
fn forward_eval_pointer<'a>(
    cur: &mut impl ForwardCursor<'a>,
    pointer: &str,
) -> Result<(), QueryError> {
    walk_pointer_tokens(pointer, |tok| match cur.peek_byte()? {
        b'{' => forward_step_field(cur, tok),
        b'[' => forward_step_index(cur, parse_pointer_array_index(tok, None)?),
        _ => Err(QueryError::IncorrectType {
            expected: "object or array",
        }),
    })
}
fn forward_eval_compiled<'a>(
    cur: &mut impl ForwardCursor<'a>,
    path: &CompiledJsonPath,
    neg_msg: &'static str,
    non_det_msg: &'static str,
) -> Result<(), QueryError> {
    for seg in path.segments() {
        match seg {
            PathSegment::Field(key) => forward_step_field(cur, key)?,
            PathSegment::Index(idx) => {
                forward_step_index(cur, usize::try_from(*idx).map_err(|_| inv_path(neg_msg))?)?
            }
            _ => return Err(inv_path(non_det_msg)),
        }
    }
    Ok(())
}
macro_rules! impl_forward_query_entry {
    ($Val:ident, $neg_msg:expr, $nondet_msg:expr) => {
        impl<'c, 'a> $Val<'c, 'a> {
            pub fn at_pointer(self, pointer: &str) -> Result<$Val<'c, 'a>, QueryError> {
                let cur = self.into_inner();
                forward_eval_pointer(cur, pointer)?;
                Ok($Val::from_cur(cur))
            }
            pub fn at_path(self, path: &str) -> Result<$Val<'c, 'a>, QueryError> {
                self.at_compiled(&CompiledJsonPath::parse(path)?)
            }
            pub fn at_compiled(self, path: &CompiledJsonPath) -> Result<$Val<'c, 'a>, QueryError> {
                let cur = self.into_inner();
                forward_eval_compiled(cur, path, $neg_msg, $nondet_msg)?;
                Ok($Val::from_cur(cur))
            }
        }
    };
}
impl_forward_query_entry!(
    OndemandValue,
    "negative index unsupported on Ondemand::at_path",
    "non-deterministic JSONPath requires query_path()"
);
impl_forward_query_entry!(
    LazyValue,
    "negative index unsupported on LazyValue::at_path",
    "non-deterministic JSONPath requires for_each_at_path()"
);
impl<'c, 'a> LazyValue<'c, 'a> {
    pub fn at_field(self, key: &str) -> Result<LazyValue<'c, 'a>, QueryError> {
        let cur = self.into_inner();
        forward_step_field(cur, key)?;
        Ok(LazyValue::from_cur(cur))
    }
    pub fn for_each_at_path<F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
        self,
        path: &str,
        f: F,
    ) -> Result<(), QueryError> {
        self.for_each_at_compiled(&CompiledJsonPath::parse(path)?, f)
    }
    pub fn for_each_at_compiled<F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
        self,
        path: &CompiledJsonPath,
        mut f: F,
    ) -> Result<(), QueryError> {
        lazy_walk_compiled(
            self.into_inner(),
            path.segments(),
            path.has_non_deterministic,
            &mut f,
        )
    }
}
fn is_match_miss(err: &QueryError) -> bool {
    matches!(
        err,
        QueryError::NoSuchField(_)
            | QueryError::IndexOutOfBounds { .. }
            | QueryError::IncorrectType { .. }
    )
}
fn propagate_lazy_err(inner_err: Option<QueryError>, allow_miss: bool) -> Result<(), QueryError> {
    match inner_err {
        Some(err) if !(allow_miss && is_match_miss(&err)) => Err(err),
        _ => Ok(()),
    }
}
fn record_lazy_err(slot: &mut Option<QueryError>, res: Result<(), QueryError>) -> bool {
    if let Err(err) = res
        && !is_match_miss(&err)
    {
        *slot = Some(err);
        return false;
    }
    true
}
fn lazy_walk_compiled<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
    cur: &mut LazyOndemand<'a>,
    segs: &[PathSegment],
    allow_miss: bool,
    f: &mut F,
) -> Result<(), QueryError> {
    if segs.is_empty() {
        f(LazyValue::from_cur(cur))?;
        return Ok(());
    }
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    let rest = &segs[1..];
    let wrong = |val: LazyValue<'_, 'a>, expected| {
        if allow_miss {
            val.skip()?;
            Ok(())
        } else {
            Err(QueryError::IncorrectType { expected })
        }
    };
    match &segs[0] {
        PathSegment::Field(key) => {
            if b != b'{' {
                return wrong(v, "object");
            }
            let mut inner_err = None;
            let found = v.find_field_with(key, |child| {
                inner_err = lazy_walk_compiled(child.into_inner(), rest, allow_miss, f).err();
                Ok(())
            })?;
            propagate_lazy_err(inner_err, allow_miss)?;
            if found.is_none() && !allow_miss {
                return Err(QueryError::NoSuchField(key.clone()));
            }
            Ok(())
        }
        PathSegment::Index(idx) => {
            if b != b'[' {
                return wrong(v, "array");
            }
            let Ok(target) = usize::try_from(*idx) else {
                return if allow_miss {
                    v.skip()?;
                    Ok(())
                } else {
                    Err(inv_path(
                        "negative index unsupported in LazyValue::for_each_at_path",
                    ))
                };
            };
            let (mut hit, mut seen, mut inner_err) = (false, 0usize, None);
            v.array_items(|idx_cur, child| {
                seen = idx_cur + 1;
                if idx_cur == target {
                    hit = true;
                    inner_err = lazy_walk_compiled(child.into_inner(), rest, allow_miss, f).err();
                    return Ok(false);
                }
                Ok(true)
            })?;
            propagate_lazy_err(inner_err, allow_miss)?;
            if !hit && !allow_miss {
                return Err(QueryError::IndexOutOfBounds {
                    index: target,
                    len: seen,
                });
            }
            Ok(())
        }
        PathSegment::Wildcard => {
            let mut inner_err = None;
            let mut step = |child: LazyValue<'_, 'a>| {
                Ok(record_lazy_err(
                    &mut inner_err,
                    lazy_walk_compiled(child.into_inner(), rest, true, f),
                ))
            };
            match b {
                b'[' => v.array_items(|_, child| step(child))?,
                b'{' => v.object_values(step)?,
                _ => v.skip()?,
            }
            propagate_lazy_err(inner_err, false)
        }
        PathSegment::Slice { start, end, step } => {
            if b != b'[' {
                v.skip()?;
                return Ok(());
            }
            if *step <= 0 || start.is_some_and(|x| x < 0) || end.is_some_and(|x| x < 0) {
                return Err(inv_path(
                    "negative slice bounds or non-positive step unsupported in streaming",
                ));
            }
            let (s_min, e_max, step_u) = (
                start.unwrap_or(0).max(0) as usize,
                end.map(|x| x.max(0) as usize),
                *step as usize,
            );
            let mut inner_err = None;
            v.array_items(|i, child| {
                if e_max.is_some_and(|e| i >= e) {
                    return Ok(false);
                }
                if i >= s_min
                    && (i - s_min).is_multiple_of(step_u)
                    && !record_lazy_err(
                        &mut inner_err,
                        lazy_walk_compiled(child.into_inner(), rest, true, f),
                    )
                {
                    return Ok(false);
                }
                Ok(true)
            })?;
            propagate_lazy_err(inner_err, false)
        }
        PathSegment::RecursiveField(k) => lazy_walk_recursive(cur, Some(k), rest, f),
        PathSegment::RecursiveWildcard => lazy_walk_recursive(cur, None, rest, f),
        PathSegment::Union(_) | PathSegment::RecursiveUnion(_) => Err(inv_path(
            "union selectors require Tape/Arena/FlatArena::query_path",
        )),
    }
}
fn lazy_walk_recursive<'a, F: FnMut(LazyValue<'_, 'a>) -> Result<(), JsonParseError>>(
    cur: &mut LazyOndemand<'a>,
    target_key: Option<&str>,
    rest: &[PathSegment],
    f: &mut F,
) -> Result<(), QueryError> {
    let v = LazyValue::from_cur(&mut *cur);
    let (_, b) = v.peek_byte()?;
    let mut inner_err: Option<QueryError> = None;
    let mut visit_child =
        |c_cur: &mut LazyOndemand<'a>, hit: bool| -> Result<bool, JsonParseError> {
            let (_, cb) = LazyValue::from_cur(&mut *c_cur).peek_byte()?;
            let is_cont = cb == b'{' || cb == b'[';
            if hit {
                let saved = is_cont.then(|| c_cur.save_cursor());
                let ok = if rest.is_empty() {
                    record_lazy_err(
                        &mut inner_err,
                        f(LazyValue::from_cur(&mut *c_cur)).map_err(QueryError::ParseError),
                    )
                } else {
                    record_lazy_err(&mut inner_err, lazy_walk_compiled(c_cur, rest, true, f))
                };
                if !ok {
                    return Ok(false);
                }
                if let Some(s) = saved {
                    c_cur.restore_cursor(s);
                }
            }
            if is_cont {
                return Ok(record_lazy_err(
                    &mut inner_err,
                    lazy_walk_recursive(c_cur, target_key, rest, f),
                ));
            }
            Ok(true)
        };
    match b {
        b'{' => v.object_entries(|k, child| {
            visit_child(
                child.into_inner(),
                target_key.is_none_or(|t| k.as_ref() == t),
            )
        })?,
        b'[' => v.array_items(|_, child| visit_child(child.into_inner(), target_key.is_none()))?,
        _ => v.skip()?,
    }
    propagate_lazy_err(inner_err, false)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ParserScratch, parse, parse_flat, parse_tape};
    #[test]
    fn rfc6901_spec_examples_match_across_all_models() {
        let doc = r#"{"foo":["bar","baz"],"":0,"a/b":1,"c%d":2,"e^f":3,"g|h":4,"i\\j":5,"k\"l":6," ":7,"m~n":8,"~1":9}"#;
        let (t, f, a) = (
            parse_tape(doc).unwrap(),
            parse_flat(doc).unwrap(),
            parse(doc).unwrap(),
        );
        let mut sc = ParserScratch::new();
        assert!(
            t.at_pointer("").unwrap().is_object() && f.at_pointer_root("").unwrap().is_object()
        );
        assert!(a.at_pointer_root("").unwrap().is_object());
        #[rustfmt::skip]
        const CASES: &[(&str, Option<&str>, Option<i64>)] = &[
            ("/foo/0", Some("bar"), None), ("/", None, Some(0)), ("/a~1b", None, Some(1)), ("/c%d", None, Some(2)),
            ("/e^f", None, Some(3)), ("/g|h", None, Some(4)), ("/i\\j", None, Some(5)), ("/k\"l", None, Some(6)),
            ("/ ", None, Some(7)), ("/m~0n", None, Some(8)), ("/~01", None, Some(9)),
        ];
        for &(ptr, want_str, want_i64) in CASES {
            let (tv, fv, av) = (
                t.at_pointer(ptr).unwrap(),
                f.at_pointer_root(ptr).unwrap(),
                a.at_pointer_root(ptr).unwrap(),
            );
            let mut lazy = LazyOndemand::from_scratch(doc, &mut sc).unwrap();
            let lv = lazy.root().unwrap().at_pointer(ptr).unwrap();
            let mut od = Ondemand::from_scratch(doc, &mut sc).unwrap();
            let ov = od.root_lazy().unwrap().at_pointer(ptr).unwrap();
            if let Some(ws) = want_str {
                assert_eq!(
                    [
                        tv.as_str(),
                        fv.as_str(&f),
                        av.as_str(&a),
                        lv.as_str().unwrap().as_deref(),
                        ov.as_str().unwrap().as_deref()
                    ],
                    [Some(ws); 5],
                    "{ptr}"
                );
            } else if let Some(wi) = want_i64 {
                assert_eq!(
                    [
                        tv.as_i64(),
                        fv.as_i64(),
                        av.as_i64(),
                        lv.as_i64().unwrap(),
                        ov.as_number().unwrap().and_then(|n| n.as_i64())
                    ],
                    [Some(wi); 5],
                    "{ptr}"
                );
            }
            lazy.into_scratch(&mut sc);
        }
        for p in ["foo", "/a~2b", "/a~"] {
            assert!(
                matches!(t.at_pointer(p), Err(QueryError::InvalidPointer(_))),
                "{p}"
            );
        }
        assert!(matches!(
            t.at_pointer("/foo/01"),
            Err(QueryError::IncorrectType { .. })
        ));
        for p in ["/foo/-", "/foo/99"] {
            assert!(
                matches!(t.at_pointer(p), Err(QueryError::IndexOutOfBounds { .. })),
                "{p}"
            );
        }
        assert!(matches!(
            t.at_pointer("/missing"),
            Err(QueryError::NoSuchField(_))
        ));
    }
    #[test]
    fn jsonpath_wildcards_slices_unions_and_streaming_match() {
        let doc = r#"{"statuses":[{"id":10,"user":{"id_str":"u1","name":"alice"},"tags":["a","b","c"]},{"id":20,"user":{"name":"bob"}},{"id":30,"user":{"id_str":"u3","name":"carol"},"tags":["x","y"]}],"a.b":{"nested":[100,200,300]}}"#;
        let (t, f, a) = (
            parse_tape(doc).unwrap(),
            parse_flat(doc).unwrap(),
            parse(doc).unwrap(),
        );
        assert_eq!(
            t.at_path("$.statuses[2].user.id_str").unwrap().as_str(),
            Some("u3")
        );
        assert_eq!(
            f.at_path(f.root(), "$['a.b'].nested[1]").unwrap().as_i64(),
            Some(200)
        );
        assert_eq!(
            a.at_path(a.root(), "$.statuses[0].id").unwrap().as_i64(),
            Some(10)
        );
        assert_eq!(
            json_path_to_pointer("$.statuses[0]['a/b~c']").unwrap(),
            "/statuses/0/a~1b~0c"
        );
        assert!(json_path_to_pointer("$.statuses[*].id").is_err());
        let p = "$.statuses[*].user.id_str";
        let ts = |path| {
            t.query_path(path)
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
        };
        let fi: Vec<_> = f
            .query_path(f.root(), p)
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str(&f))
            .collect();
        let ai: Vec<_> = a
            .query_path(a.root(), p)
            .unwrap()
            .into_iter()
            .filter_map(|v| v.as_str(&a))
            .collect();
        assert_eq!(
            (ts(p), fi, ai),
            (
                alloc::vec!["u1", "u3"],
                alloc::vec!["u1", "u3"],
                alloc::vec!["u1", "u3"]
            )
        );
        let mut sc = ParserScratch::new();
        let (mut lazy, mut lazy_ids) = (
            LazyOndemand::from_scratch(doc, &mut sc).unwrap(),
            Vec::new(),
        );
        lazy.root()
            .unwrap()
            .for_each_at_path(p, |v| {
                if let Some(s) = v.as_str()? {
                    lazy_ids.push(s.into_owned());
                }
                Ok(())
            })
            .unwrap();
        lazy.finish().unwrap();
        assert_eq!(lazy_ids, ["u1", "u3"]);
        let ti = |path| {
            t.query_path(path)
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_i64())
                .collect::<Vec<_>>()
        };
        assert_eq!(ti("$['a.b'].nested[-1]"), [300]);
        assert_eq!(ti("$.statuses[0:3:2].id"), [10, 30]);
        assert_eq!(ti("$['a.b'].nested[2, 0]"), [300, 100]);
        assert_eq!(ts("$..name"), ["alice", "bob", "carol"]);
    }
    #[test]
    fn jsonpath_escapes_slice_whitespace_step_overflow_and_lazy_recursive() {
        assert!(CompiledJsonPath::parse("$['\\\u{00e9}']").is_err());
        let t = parse_tape(r#"{"arr":[10,20,30],"\u0061":1,"\uD83D\uDE00":"smile"}"#).unwrap();
        let qa = |p| {
            t.query_path(p)
                .unwrap()
                .into_iter()
                .filter_map(|v| v.as_i64())
                .collect::<Vec<_>>()
        };
        assert_eq!(t.at_path(r#"$['\u0061']"#).unwrap().as_i64(), Some(1));
        assert_eq!(qa("$.arr[ 0 : 3 : 2 ]"), [10, 30]);
        assert_eq!(
            t.at_path(r#"$['\uD83D\uDE00']"#).unwrap().as_str(),
            Some("smile")
        );
        assert_eq!(qa("$.arr[0:3:9223372036854775807]"), [10]);
        let nested = r#"{"a":{"a":{"b":1},"c":{"a":{"b":2}}},"x":[3,{"y":4}]}"#;
        let run_i64 = |path: &str| {
            let (mut out, mut lazy) = (Vec::new(), LazyOndemand::new(nested).unwrap());
            lazy.root()
                .unwrap()
                .for_each_at_path(path, |v| {
                    if let Some(n) = v.as_i64()? {
                        out.push(n);
                    }
                    Ok(())
                })
                .unwrap();
            out
        };
        assert_eq!(
            (run_i64("$..a.b"), run_i64("$..*")),
            (alloc::vec![1, 2], alloc::vec![1, 2, 3, 4])
        );
    }
}
