// SPDX-License-Identifier: Apache-2.0

//! Lazily navigated Stage-1 On-Demand cursors (`Ondemand` and `LazyOndemand`) (`#![no_std]` + `alloc`).
use crate::index_parser::{
    ParserScratch, check_doc_len, decode_string, error_at, error_at_static, find_backslash_swar,
    find_ctrl_swar, scan_escapes,
};
use crate::json_scan::{self, CompactIndex, SlimBitmasks};
use crate::numparse::parse_number_ptr_bounded;
use crate::parser::JsonParseError;
use crate::tape::closing_quote_from_next;
use crate::value::Number;
use alloc::{borrow::Cow, format, string::String, vec::Vec};
use core::str;
const MAX_DEPTH: u32 = 128;
#[inline(always)]
fn trim_scalar_end(doc: &[u8], start: usize, mut end: usize) -> usize {
    while end > start && json_scan::is_whitespace(doc[end - 1]) {
        end -= 1;
    }
    end
}
#[derive(Clone, Debug)]
struct ChokeEntry {
    prefix: u64,
    mask: u64,
    key: String,
}
/// Diodic key filter for On-Demand object traversal.
#[derive(Clone, Debug)]
pub struct KeyChoker {
    len_mask: u64,
    has_long: bool,
    entries: Vec<ChokeEntry>,
}
impl KeyChoker {
    /// Build a diodic filter matching any key in `keys`.
    pub fn new(keys: &[&str]) -> Self {
        let (mut len_mask, mut has_long, mut entries) =
            (0u64, false, Vec::with_capacity(keys.len()));
        for &k in keys {
            let b = k.as_bytes();
            if b.len() < 64 {
                len_mask |= 1u64 << b.len();
            } else {
                has_long = true;
            }
            let n = b.len().min(8);
            let mask = if n == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * n)) - 1
            };
            entries.push(ChokeEntry {
                prefix: load_prefix_u64(b) & mask,
                mask,
                key: String::from(k),
            });
        }
        Self {
            len_mask,
            has_long,
            entries,
        }
    }
    /// Return the matched slot index in `keys` if `candidate` matches an entry.
    #[inline(always)]
    pub fn match_bytes(&self, candidate: &[u8]) -> Option<usize> {
        if self.entries.len() == 1 {
            return (candidate == self.entries[0].key.as_bytes()).then_some(0);
        }
        let len = candidate.len();
        if (len < 64 && (self.len_mask & (1u64 << len)) == 0) || (len >= 64 && !self.has_long) {
            return None;
        }
        let cand_u64 = load_prefix_u64(candidate);
        self.entries.iter().position(|e| {
            let t = e.key.as_bytes();
            t.len() == len
                && (cand_u64 & e.mask) == e.prefix
                && (len <= 8 || candidate[8..] == t[8..])
        })
    }
}
#[inline(always)]
fn load_prefix_u64(b: &[u8]) -> u64 {
    if b.len() >= 8 {
        return u64::from_le(unsafe { (b.as_ptr() as *const u64).read_unaligned() });
    }
    b.iter()
        .enumerate()
        .fold(0u64, |v, (i, &byte)| v | (u64::from(byte) << (i * 8)))
}
fn validate_escapes_zero_alloc(
    content: &[u8],
    cs: usize,
    doc: &[u8],
) -> Result<(), JsonParseError> {
    scan_escapes(content, cs, doc, false, |_| {})
}
#[inline(always)]
fn key_matches_bytes(
    doc: &[u8],
    raw: &[u8],
    cs: usize,
    target: &[u8],
    target_has_bs: bool,
    has_bs: bool,
    has_ctrl: bool,
) -> Result<bool, JsonParseError> {
    if !has_bs && !has_ctrl {
        return Ok(raw == target);
    }
    if has_ctrl && let Some(rel) = find_ctrl_swar(raw) {
        return Err(error_at_static(
            doc,
            cs + rel,
            "Unescaped control character in string",
        ));
    }
    if raw.len() == target.len() {
        Ok(raw == target && (!has_bs || !target_has_bs || find_backslash_swar(raw).is_none()))
    } else if raw.len() > target.len() && has_bs && find_backslash_swar(raw).is_some() {
        Ok(decode_string(raw, cs, doc)?.as_bytes() == target)
    } else {
        Ok(false)
    }
}
#[inline(always)]
fn decode_span<'a>(
    doc: &'a [u8],
    has_ctrl_error: bool,
    has_backslash: bool,
    has_non_ascii: bool,
    open: usize,
    close: usize,
) -> Result<Cow<'a, str>, JsonParseError> {
    let (cs, raw) = (open + 1, &doc[open + 1..close]);
    if has_ctrl_error && let Some(rel) = find_ctrl_swar(raw) {
        return Err(error_at_static(
            doc,
            cs + rel,
            "Unescaped control character in string",
        ));
    }
    if !has_backslash || find_backslash_swar(raw).is_none() {
        if !has_non_ascii {
            return Ok(Cow::Borrowed(unsafe { str::from_utf8_unchecked(raw) }));
        }
        return str::from_utf8(raw)
            .map(Cow::Borrowed)
            .map_err(|_| error_at_static(doc, cs, "Invalid UTF-8 in string"));
    }
    decode_string(raw, cs, doc).map(Cow::Owned)
}
trait OndemandCursor<'a> {
    fn doc(&self) -> &'a [u8];
    fn cur_pos(&self) -> usize;
    fn advance_token(&mut self);
    fn next_quote_close(&mut self, open: usize) -> Result<usize, JsonParseError>;
    fn skip_container_end(&mut self, pos: usize) -> Option<usize>;
    fn container_mark(&self) -> usize;
    fn bail_container(
        &mut self,
        mark: usize,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<(), JsonParseError>;
    fn has_ctrl_error(&self) -> bool;
    fn has_backslash(&self) -> bool;
    fn has_non_ascii(&self) -> bool;
    #[inline(always)]
    fn err_s(&self, pos: usize, msg: &'static str) -> JsonParseError {
        error_at_static(self.doc(), pos, msg)
    }
    #[inline(always)]
    fn err_eof(&self, msg: &'static str) -> JsonParseError {
        error_at_static(self.doc(), self.doc().len(), msg)
    }
    #[inline(always)]
    fn skip_value_fast(&mut self) {
        let _ = self.nav_value();
    }
    #[inline(always)]
    fn nav_value(&mut self) -> usize {
        let len = self.doc().len();
        let pos = self.cur_pos();
        if pos >= len {
            return len;
        }
        match self.doc()[pos] {
            b'"' => {
                self.advance_token();
                closing_quote_from_next(self.doc(), pos, self.cur_pos()).map_or(len, |c| c + 1)
            }
            b'{' | b'[' => self.skip_container_end(pos).unwrap_or(len),
            _ => {
                self.advance_token();
                trim_scalar_end(self.doc(), pos, self.cur_pos())
            }
        }
    }
    #[inline(always)]
    fn at(&self) -> Result<(usize, u8), JsonParseError> {
        let (pos, doc) = (self.cur_pos(), self.doc());
        if pos >= doc.len() {
            return Err(self.err_eof("Unexpected end of input"));
        }
        Ok((pos, unsafe { *doc.get_unchecked(pos) }))
    }
    #[inline(always)]
    fn skip_literal(&mut self, pos: usize, needle: &[u8]) -> Result<(), JsonParseError> {
        self.advance_token();
        let (doc, end_bound, n) = (self.doc(), self.cur_pos(), needle.len());
        if end_bound - pos >= n
            && &doc[pos..pos + n] == needle
            && doc[pos + n..end_bound]
                .iter()
                .all(|&b| json_scan::is_whitespace(b))
        {
            Ok(())
        } else {
            Err(error_at(
                doc,
                pos,
                format!("Unexpected character '{}'", doc[pos] as char),
            ))
        }
    }
    #[inline(always)]
    fn decode_open_close(&self, open: usize, close: usize) -> Result<Cow<'a, str>, JsonParseError> {
        decode_span(
            self.doc(),
            self.has_ctrl_error(),
            self.has_backslash(),
            self.has_non_ascii(),
            open,
            close,
        )
    }
    #[inline(always)]
    fn expect_key_span(&mut self) -> Result<(usize, usize), JsonParseError> {
        let (kp, kb) = self.at()?;
        if kb != b'"' {
            return Err(self.err_s(kp, "Expected '\"'"));
        }
        Ok((kp, self.next_quote_close(kp)?))
    }
    #[inline(always)]
    fn expect_colon_after_key(&mut self) -> Result<usize, JsonParseError> {
        let (pos, doc) = (self.cur_pos(), self.doc());
        if pos >= doc.len() {
            return Err(self.err_eof("Unterminated object"));
        }
        if unsafe { *doc.get_unchecked(pos) } != b':' {
            return Err(self.err_s(pos, "Expected ',' or '}'"));
        }
        self.advance_token();
        Ok(pos)
    }
    #[inline(always)]
    fn expect_sep(
        &mut self,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<bool, JsonParseError> {
        let (pos, doc) = (self.cur_pos(), self.doc());
        if pos >= doc.len() {
            return Err(self.err_eof(unterminated));
        }
        match unsafe { *doc.get_unchecked(pos) } {
            b',' => {
                self.advance_token();
                Ok(true)
            }
            b if b == close_ch => {
                self.advance_token();
                Ok(false)
            }
            _ => Err(self.err_s(pos, expected)),
        }
    }
    #[inline(always)]
    fn consume_if_unmoved<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, JsonParseError>,
    ) -> Result<R, JsonParseError> {
        let vstart = self.container_mark();
        let res = f(self)?;
        if self.container_mark() == vstart {
            self.skip_value_fast();
        }
        Ok(res)
    }
}
fn raw_cur<'a, C: OndemandCursor<'a>>(c: &mut C) -> Result<&'a str, JsonParseError> {
    let (start, _) = c.at()?;
    let (end, doc) = (c.nav_value(), c.doc());
    if !c.has_non_ascii() {
        return Ok(unsafe { str::from_utf8_unchecked(&doc[start..end]) });
    }
    str::from_utf8(&doc[start..end]).map_err(|_| c.err_s(start, "Invalid UTF-8 in string"))
}
#[inline(always)]
fn as_str_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
) -> Result<Option<Cow<'a, str>>, JsonParseError> {
    let (pos, b) = c.at()?;
    if b != b'"' {
        c.skip_value_fast();
        return Ok(None);
    }
    let close = c.next_quote_close(pos)?;
    c.decode_open_close(pos, close).map(Some)
}
fn as_bool_cur<'a, C: OndemandCursor<'a>>(c: &mut C) -> Result<Option<bool>, JsonParseError> {
    let (pos, b) = c.at()?;
    match b {
        b't' | b'T' => c.skip_literal(pos, b"true").map(|()| Some(true)),
        b'f' | b'F' => c.skip_literal(pos, b"false").map(|()| Some(false)),
        _ => {
            c.skip_value_fast();
            Ok(None)
        }
    }
}
#[inline(always)]
fn as_number_cur<'a, C: OndemandCursor<'a>>(c: &mut C) -> Result<Option<Number>, JsonParseError> {
    let (pos, b) = c.at()?;
    if b == b'-' || b.is_ascii_digit() {
        c.advance_token();
        parse_number_ptr_bounded(c.doc(), pos, c.cur_pos())
            .map(Some)
            .map_err(|e| c.err_s(pos, e))
    } else {
        c.skip_value_fast();
        Ok(None)
    }
}
#[inline(always)]
fn open_container<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    open: u8,
    close: u8,
    err: &'static str,
) -> Result<Option<usize>, JsonParseError> {
    let (pos, b) = c.at()?;
    if b != open {
        return Err(c.err_s(pos, err));
    }
    let mark = c.container_mark();
    c.advance_token();
    if c.cur_pos() < c.doc().len() && unsafe { *c.doc().get_unchecked(c.cur_pos()) } == close {
        c.advance_token();
        return Ok(None);
    }
    Ok(Some(mark))
}
#[inline(always)]
fn object_open<'a, C: OndemandCursor<'a>>(c: &mut C) -> Result<Option<usize>, JsonParseError> {
    open_container(c, b'{', b'}', "Expected object")
}
#[inline(always)]
fn array_open<'a, C: OndemandCursor<'a>>(c: &mut C) -> Result<Option<usize>, JsonParseError> {
    open_container(c, b'[', b']', "Expected array")
}
#[inline(always)]
fn seek_next_matching_key_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    target: &[u8],
    target_has_bs: bool,
) -> Result<bool, JsonParseError> {
    let (has_bs, has_ctrl) = (c.has_backslash(), c.has_ctrl_error());
    loop {
        let (kp, close) = c.expect_key_span()?;
        c.expect_colon_after_key()?;
        let (doc, cs) = (c.doc(), kp + 1);
        if key_matches_bytes(
            doc,
            unsafe { doc.get_unchecked(cs..close) },
            cs,
            target,
            target_has_bs,
            has_bs,
            has_ctrl,
        )? {
            return Ok(true);
        }
        c.skip_value_fast();
        if !c.expect_sep(b'}', "Unterminated object", "Expected ',' or '}'")? {
            return Ok(false);
        }
    }
}
fn seek_object_key_forward_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    key: &str,
) -> Result<bool, JsonParseError> {
    if object_open(c)?.is_none() {
        return Ok(false);
    }
    let target = key.as_bytes();
    seek_next_matching_key_cur(c, target, target.contains(&b'\\'))
}
fn seek_array_index_forward_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    target_idx: usize,
) -> Result<(bool, usize), JsonParseError> {
    if array_open(c)?.is_none() {
        return Ok((false, 0));
    }
    let mut i = 0usize;
    loop {
        if i == target_idx {
            return Ok((true, i));
        }
        c.skip_value_fast();
        i += 1;
        if !c.expect_sep(b']', "Unterminated array", "Expected ',' or ']'")? {
            return Ok((false, i));
        }
    }
}
#[inline(always)]
fn array_items_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    mut f: impl FnMut(usize, &mut C) -> Result<bool, JsonParseError>,
) -> Result<(), JsonParseError> {
    let Some(mark) = array_open(c)? else {
        return Ok(());
    };
    let mut i = 0usize;
    loop {
        if !c.consume_if_unmoved(|cur| f(i, cur))? {
            return c.bail_container(mark, b']', "Unterminated array", "Expected ',' or ']'");
        }
        i += 1;
        if !c.expect_sep(b']', "Unterminated array", "Expected ',' or ']'")? {
            return Ok(());
        }
    }
}
#[inline(always)]
fn object_entries_step_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    mut f: impl FnMut(usize, usize, &mut C) -> Result<bool, JsonParseError>,
) -> Result<(), JsonParseError> {
    let Some(mark) = object_open(c)? else {
        return Ok(());
    };
    loop {
        let (kp, close) = c.expect_key_span()?;
        if !f(kp, close, c)? {
            return c.bail_container(mark, b'}', "Unterminated object", "Expected ',' or '}'");
        }
        if !c.expect_sep(b'}', "Unterminated object", "Expected ',' or '}'")? {
            return Ok(());
        }
    }
}
#[inline(always)]
fn object_entries_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    mut f: impl FnMut(Cow<'a, str>, &mut C) -> Result<bool, JsonParseError>,
) -> Result<(), JsonParseError> {
    object_entries_step_cur(c, |kp, close, cur| {
        let key = cur.decode_open_close(kp, close)?;
        cur.expect_colon_after_key()?;
        cur.consume_if_unmoved(|c2| f(key, c2))
    })
}
#[inline(always)]
fn object_entries_choked_cur<'a, C: OndemandCursor<'a>>(
    c: &mut C,
    choker: &KeyChoker,
    mut f: impl FnMut(usize, Cow<'a, str>, &mut C) -> Result<bool, JsonParseError>,
) -> Result<(), JsonParseError> {
    let (has_bs, has_ctrl) = (c.has_backslash(), c.has_ctrl_error());
    object_entries_step_cur(c, |kp, close, cur| {
        cur.expect_colon_after_key()?;
        let cs = kp + 1;
        let raw = unsafe { cur.doc().get_unchecked(cs..close) };
        let matched = if !has_bs || find_backslash_swar(raw).is_none() {
            if has_ctrl && let Some(rel) = find_ctrl_swar(raw) {
                return Err(cur.err_s(cs + rel, "Unescaped control character in string"));
            }
            choker.match_bytes(raw).map(|slot| {
                (
                    slot,
                    Cow::Borrowed(unsafe { str::from_utf8_unchecked(raw) }),
                )
            })
        } else {
            let cow = cur.decode_open_close(kp, close)?;
            choker.match_bytes(cow.as_bytes()).map(|slot| (slot, cow))
        };
        if let Some((slot, k)) = matched {
            cur.consume_if_unmoved(|c2| f(slot, k, c2))
        } else {
            cur.skip_value_fast();
            Ok(true)
        }
    })
}
fn to_compact_string_cur<'a, C: OndemandCursor<'a>>(c: &mut C) -> Result<String, JsonParseError> {
    let arena = crate::parse(raw_cur(c)?)?;
    Ok(crate::to_string(arena.root(), &arena))
}
// ---------------------------------------------------------------------------
// Ondemand: CompactIndex-backed lazy cursor
// ---------------------------------------------------------------------------
/// Compact Stage-1 On-Demand cursor backed by token offsets and bitmasks.
pub struct Ondemand<'a> {
    doc: &'a [u8],
    index: CompactIndex,
    tok_idx: usize,
    depth: u32,
    root_end_tok: usize,
    lazy_mode: bool,
}
macro_rules! impl_od_init {
    ($sf:ident, $scf:ident) => {
        /// Scan `input` with Stage 1 using a fresh scratch buffer.
        pub fn new(input: &'a str) -> Result<Self, JsonParseError> {
            Self::from_scratch(input, &mut ParserScratch::with_capacity(input.len()))
        }
        /// Return internal Stage-1 buffers to `scratch` for reuse.
        pub fn into_scratch(mut self, scratch: &mut ParserScratch) {
            self.$sf.clear();
            scratch.$scf = self.$sf;
        }
    };
}
impl<'a> Ondemand<'a> {
    impl_od_init!(index, index);
    /// Scan `input` with Stage 1 reusing `scratch`.
    pub fn from_scratch(
        input: &'a str,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = check_doc_len(input)?;
        json_scan::scan_compact_into(doc, &mut scratch.index);
        if scratch.index.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        Ok(Self {
            doc,
            index: core::mem::take(&mut scratch.index),
            tok_idx: 0,
            depth: 0,
            root_end_tok: 0,
            lazy_mode: false,
        })
    }
    fn init_root(&mut self, lazy: bool) -> Result<(), JsonParseError> {
        if self.index.tokens.is_empty() {
            return Err(self.err_eof("Unexpected end of input"));
        }
        (self.tok_idx, self.depth, self.root_end_tok, self.lazy_mode) = (0, 0, 0, lazy);
        Ok(())
    }
    pub fn root(&mut self) -> Result<Value<'_, 'a>, JsonParseError> {
        self.init_root(false)?;
        self.skip_validate()?;
        (self.root_end_tok, self.tok_idx) = (self.tok_idx, 0);
        Ok(Value { cur: self })
    }
    pub fn root_lazy(&mut self) -> Result<Value<'_, 'a>, JsonParseError> {
        self.init_root(true)?;
        Ok(Value { cur: self })
    }
    pub fn finish(&mut self) -> Result<(), JsonParseError> {
        let end_tok = if self.lazy_mode {
            self.tok_idx
        } else {
            self.root_end_tok
        };
        if end_tok < self.index.tokens.len() {
            return Err(self.err_s(
                self.index.tokens[end_tok] as usize,
                "Unexpected content after JSON value",
            ));
        }
        Ok(())
    }
    /// Return the byte offset of the first string literal equal to each key in `keys`.
    pub fn first_string_positions(&self, keys: &[&str]) -> Vec<usize> {
        let mut best: alloc::collections::BTreeMap<&str, usize> =
            keys.iter().map(|&k| (k, usize::MAX)).collect();
        let (total, mut found, mut scan_from) = (best.len(), 0usize, 0usize);
        while found < total {
            let open = if scan_from == 0
                && !self.index.quote_words.is_empty()
                && (self.index.quote_words[0] & 1) != 0
            {
                0
            } else if let Some(q) = self.index.next_quote_after(scan_from.saturating_sub(1)) {
                q
            } else {
                break;
            };
            let Some(close) = self.index.next_quote_after(open) else {
                break;
            };
            scan_from = close + 1;
            if let Ok(text) = self.decode_open_close(open, close)
                && let Some(slot) = best.get_mut(text.as_ref())
                && *slot == usize::MAX
            {
                *slot = open;
                found += 1;
            }
        }
        keys.iter()
            .map(|k| best.get(*k).copied().unwrap_or(usize::MAX))
            .collect()
    }
    fn validate_string_span(&self, open: usize, close: usize) -> Result<(), JsonParseError> {
        let cs = open + 1;
        if self.index.has_ctrl_error
            && let Some(p) = self.index.span_first_ctrl(cs, close)
        {
            return Err(self.err_s(p, "Unescaped control character in string"));
        }
        if !self.index.span_has_backslash(cs, close) {
            if !self.index.has_non_ascii || str::from_utf8(&self.doc[cs..close]).is_ok() {
                Ok(())
            } else {
                Err(self.err_s(cs, "Invalid UTF-8 in string"))
            }
        } else {
            validate_escapes_zero_alloc(&self.doc[cs..close], cs, self.doc)
        }
    }
    fn skip_validate(&mut self) -> Result<(), JsonParseError> {
        let (pos, b) = self.at()?;
        if (b == b'[' || b == b'{') && self.depth >= MAX_DEPTH {
            return Err(self.err_s(pos, "Nesting too deep"));
        }
        match b {
            b'{' | b'[' => {
                self.depth += 1;
                if b == b'{' {
                    if object_open(self)?.is_some() {
                        loop {
                            let (kp, close) = self.expect_key_span()?;
                            self.validate_string_span(kp, close)?;
                            self.expect_colon_after_key()?;
                            self.skip_validate()?;
                            if !self.expect_sep(
                                b'}',
                                "Unterminated object",
                                "Expected ',' or '}'",
                            )? {
                                break;
                            }
                        }
                    }
                } else if array_open(self)?.is_some() {
                    loop {
                        self.skip_validate()?;
                        if !self.expect_sep(b']', "Unterminated array", "Expected ',' or ']'")? {
                            break;
                        }
                    }
                }
                self.depth -= 1;
                Ok(())
            }
            b'"' => {
                let close = self.next_quote_close(pos)?;
                self.validate_string_span(pos, close)
            }
            b't' | b'T' => self.skip_literal(pos, b"true"),
            b'f' | b'F' => self.skip_literal(pos, b"false"),
            b'n' | b'N' => self.skip_literal(pos, b"null"),
            b'-' | b'0'..=b'9' => as_number_cur(self).map(|_| ()),
            _ => Err(error_at(
                self.doc,
                pos,
                format!("Unexpected character '{}'", b as char),
            )),
        }
    }
}
macro_rules! impl_cursor_common_getters {
    ($doc:expr, $pos:expr, $adv:expr, $ctrl:expr, $bs:expr, $na:expr) => {
        #[inline(always)]
        fn doc(&self) -> &'a [u8] {
            ($doc)(self)
        }
        #[inline(always)]
        fn cur_pos(&self) -> usize {
            ($pos)(self)
        }
        #[inline(always)]
        fn advance_token(&mut self) {
            ($adv)(self);
        }
        #[inline(always)]
        fn has_ctrl_error(&self) -> bool {
            ($ctrl)(self)
        }
        #[inline(always)]
        fn has_backslash(&self) -> bool {
            ($bs)(self)
        }
        #[inline(always)]
        fn has_non_ascii(&self) -> bool {
            ($na)(self)
        }
    };
}
impl<'a> OndemandCursor<'a> for Ondemand<'a> {
    impl_cursor_common_getters!(
        |s: &Self| s.doc,
        |s: &Self| s
            .index
            .tokens
            .get(s.tok_idx)
            .copied()
            .map_or(s.doc.len(), |p| p as usize),
        |s: &mut Self| s.tok_idx += 1,
        |s: &Self| s.index.has_ctrl_error,
        |s: &Self| s.index.has_backslash,
        |s: &Self| s.index.has_non_ascii
    );
    #[inline(always)]
    fn next_quote_close(&mut self, open: usize) -> Result<usize, JsonParseError> {
        self.tok_idx += 1;
        self.index
            .next_quote_after(open)
            .ok_or_else(|| self.err_s(open, "Unterminated string"))
    }
    #[inline(always)]
    fn skip_container_end(&mut self, _pos: usize) -> Option<usize> {
        if let Some((close_pos, next_tok)) = self.index.skip_container_span(self.tok_idx) {
            self.tok_idx = next_tok;
            Some(close_pos + 1)
        } else {
            self.tok_idx = self.index.tokens.len();
            None
        }
    }
    #[inline(always)]
    fn container_mark(&self) -> usize {
        self.tok_idx
    }
    fn bail_container(
        &mut self,
        mark: usize,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<(), JsonParseError> {
        if let Some((close_pos, next_tok)) = self.index.skip_container_span(mark)
            && self.doc[close_pos] == close_ch
        {
            self.tok_idx = next_tok;
            return Ok(());
        }
        while self.expect_sep(close_ch, unterminated, expected)? {
            self.skip_value_fast();
        }
        Ok(())
    }
}
macro_rules! impl_value_common {
    ($ty:ident, $cur_ty:ident) => {
        impl<'c, 'a> $ty<'c, 'a> {
            crate::impl_methods!(
                #[inline(always)] pub(crate) fn into_inner(self) -> &'c mut $cur_ty<'a> => self.cur;
                #[inline(always)] pub(crate) fn from_cur(cur: &'c mut $cur_ty<'a>) -> Self => Self { cur };
                #[inline(always)] pub(crate) fn peek_byte(&self) -> Result<(usize, u8), JsonParseError> => self.cur.at();
                pub(crate) fn seek_object_key_forward(&mut self, key: &str) -> Result<bool, JsonParseError> => seek_object_key_forward_cur(self.cur, key);
                pub(crate) fn seek_array_index_forward(&mut self, idx: usize) -> Result<(bool, usize), JsonParseError> => seek_array_index_forward_cur(self.cur, idx);
                #[inline(always)] pub fn is_object(&mut self) -> Result<bool, JsonParseError> => Ok(self.cur.at()?.1 == b'{');
                #[inline(always)] pub fn is_array(&mut self) -> Result<bool, JsonParseError> => Ok(self.cur.at()?.1 == b'[');
                #[inline(always)] pub fn is_string(&mut self) -> Result<bool, JsonParseError> => Ok(self.cur.at()?.1 == b'"');
                pub fn raw(self) -> Result<&'a str, JsonParseError> => raw_cur(self.cur);
                #[inline(always)] pub fn as_str(self) -> Result<Option<Cow<'a, str>>, JsonParseError> => as_str_cur(self.cur);
                pub fn as_bool(self) -> Result<Option<bool>, JsonParseError> => as_bool_cur(self.cur);
                #[inline(always)] pub fn as_number(self) -> Result<Option<Number>, JsonParseError> => as_number_cur(self.cur);
                #[inline(always)] pub fn as_u64(self) -> Result<Option<u64>, JsonParseError> => Ok(self.as_number()?.and_then(|n| n.as_u64()));
                /// Serialize the current subtree into compact JSON matching arena key order.
                pub fn to_compact_string(self) -> Result<String, JsonParseError> => to_compact_string_cur(self.cur);
            );
            #[inline(always)]
            pub fn skip(self) -> Result<(), JsonParseError> {
                self.cur.skip_value_fast();
                Ok(())
            }
            /// Iterate over array items, passing `(index, value)` until the callback returns `false`.
            #[inline(always)]
            pub fn array_items<F: FnMut(usize, $ty<'_, 'a>) -> Result<bool, JsonParseError>>(
                self,
                mut f: F,
            ) -> Result<(), JsonParseError> {
                array_items_cur(self.cur, |i, cur| f(i, $ty { cur }))
            }
            /// Iterate over decoded object `(key, value)` pairs until the callback returns `false`.
            #[inline(always)]
            pub fn object_entries<
                F: FnMut(Cow<'a, str>, $ty<'_, 'a>) -> Result<bool, JsonParseError>,
            >(
                self,
                mut f: F,
            ) -> Result<(), JsonParseError> {
                object_entries_cur(self.cur, |k, cur| f(k, $ty { cur }))
            }
            /// Iterate over object entries matching `choker`, passing `(slot, key, value)`.
            #[inline(always)]
            pub fn object_entries_choked<
                F: FnMut(usize, Cow<'a, str>, $ty<'_, 'a>) -> Result<bool, JsonParseError>,
            >(
                self,
                choker: &KeyChoker,
                mut f: F,
            ) -> Result<(), JsonParseError> {
                object_entries_choked_cur(self.cur, choker, |s, k, cur| f(s, k, $ty { cur }))
            }
        }
    };
}
/// View of one JSON value at an [`Ondemand`] cursor.
pub struct Value<'c, 'a> {
    cur: &'c mut Ondemand<'a>,
}
impl_value_common!(Value, Ondemand);
impl<'c, 'a> Value<'c, 'a> {
    /// Find the last entry matching `key` in the current object and invoke `f` on its value.
    pub fn find_key<F: FnOnce(Value<'_, 'a>) -> Result<(), JsonParseError>>(
        self,
        key: &str,
        f: F,
    ) -> Result<bool, JsonParseError> {
        if self.cur.at()?.1 != b'{' {
            self.cur.skip_value_fast();
            return Ok(false);
        }
        if object_open(self.cur)?.is_none() {
            return Ok(false);
        }
        let target = key.as_bytes();
        let target_has_bs = target.contains(&b'\\');
        let mut found_tok = None;
        while seek_next_matching_key_cur(self.cur, target, target_has_bs)? {
            found_tok = Some(self.cur.tok_idx);
            self.cur.skip_value_fast();
            if !self
                .cur
                .expect_sep(b'}', "Unterminated object", "Expected ',' or '}'")?
            {
                break;
            }
        }
        let end_tok = self.cur.tok_idx;
        if let Some(vtok) = found_tok {
            self.cur.tok_idx = vtok;
            f(Value {
                cur: &mut *self.cur,
            })?;
            self.cur.tok_idx = end_tok;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
/// Streaming Stage-1 On-Demand cursor backed by compact 64-byte structural bitmasks.
pub struct LazyOndemand<'a> {
    doc: &'a [u8],
    bm: SlimBitmasks,
    cur_pos: usize,
    cur_word_idx: usize,
    cur_word: u64,
}
impl<'a> LazyOndemand<'a> {
    impl_od_init!(bm, slim_bitmasks);
    /// Scan `input` into [`SlimBitmasks`] reusing `scratch`.
    pub fn from_scratch(
        input: &'a str,
        scratch: &mut ParserScratch,
    ) -> Result<Self, JsonParseError> {
        let doc = check_doc_len(input)?;
        json_scan::scan_slim_bitmasks_into(doc, &mut scratch.slim_bitmasks);
        if scratch.slim_bitmasks.end_in_string {
            return Err(error_at(doc, 0, "Unterminated string"));
        }
        let mut me = Self {
            doc,
            bm: core::mem::take(&mut scratch.slim_bitmasks),
            cur_pos: doc.len(),
            cur_word_idx: 0,
            cur_word: 0,
        };
        me.scan_tokens_from(0);
        Ok(me)
    }
    #[inline]
    fn scan_tokens_from(&mut self, start_wi: usize) {
        for wi in start_wi..self.bm.blocks.len() {
            let w = unsafe { self.bm.blocks.get_unchecked(wi).tokens };
            if w != 0 {
                (self.cur_word_idx, self.cur_word, self.cur_pos) = (
                    wi,
                    w & w.wrapping_sub(1),
                    (wi << 6) + w.trailing_zeros() as usize,
                );
                return;
            }
        }
        (self.cur_word, self.cur_pos) = (0, self.doc.len());
    }
    crate::impl_methods!(
        #[inline] pub(crate) fn save_cursor(&self) -> (usize, usize, u64) => (self.cur_pos, self.cur_word_idx, self.cur_word);
        #[inline] pub(crate) fn restore_cursor(&mut self, s: (usize, usize, u64)) => (self.cur_pos, self.cur_word_idx, self.cur_word) = s;
    );
    /// Return a [`LazyValue`] positioned at the root JSON value.
    pub fn root(&mut self) -> Result<LazyValue<'_, 'a>, JsonParseError> {
        if self.cur_pos >= self.doc.len() {
            return Err(error_at_static(
                self.doc,
                self.doc.len(),
                "Unexpected end of input",
            ));
        }
        Ok(LazyValue { cur: self })
    }
    /// Verify no structural token remains after the root value.
    pub fn finish(&mut self) -> Result<(), JsonParseError> {
        if self.cur_pos < self.doc.len() {
            return Err(self.err_s(self.cur_pos, "Unexpected content after JSON value"));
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
        self.scan_tokens_from(self.cur_word_idx + 1);
    }
    #[inline(always)]
    fn seek_after(&mut self, byte_pos: usize) {
        let target = byte_pos + 1;
        if target >= self.doc.len() {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
            return;
        }
        let w_idx = target >> 6;
        if w_idx == self.cur_word_idx {
            self.cur_word &= !0u64 << (target & 63);
            self.advance_next();
        } else if w_idx < self.bm.blocks.len() {
            self.cur_word_idx = w_idx;
            self.cur_word =
                unsafe { self.bm.blocks.get_unchecked(w_idx).tokens } & (!0u64 << (target & 63));
            self.advance_next();
        } else {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
        }
    }
}
impl<'a> OndemandCursor<'a> for LazyOndemand<'a> {
    impl_cursor_common_getters!(
        |s: &Self| s.doc,
        |s: &Self| s.cur_pos,
        |s: &mut Self| s.advance_next(),
        |s: &Self| s.bm.has_ctrl_error,
        |s: &Self| s.bm.has_backslash,
        |_: &Self| false
    );
    #[inline(always)]
    fn next_quote_close(&mut self, open: usize) -> Result<usize, JsonParseError> {
        self.advance_next();
        closing_quote_from_next(self.doc, open, self.cur_pos)
    }
    #[inline(always)]
    fn skip_value_fast(&mut self) {
        if self.cur_pos >= self.doc.len() {
            return;
        }
        let pos = self.cur_pos;
        match unsafe { *self.doc.get_unchecked(pos) } {
            b'{' | b'[' => {
                self.skip_container_end(pos);
            }
            _ => self.advance_next(),
        }
    }
    #[inline(always)]
    fn skip_container_end(&mut self, pos: usize) -> Option<usize> {
        if let Some(c) = self.bm.matching_close_byte(pos) {
            self.seek_after(c);
            Some(c + 1)
        } else {
            (self.cur_word, self.cur_pos) = (0, self.doc.len());
            None
        }
    }
    #[inline(always)]
    fn container_mark(&self) -> usize {
        self.cur_pos
    }
    fn bail_container(
        &mut self,
        open_pos: usize,
        close_ch: u8,
        unterminated: &'static str,
        expected: &'static str,
    ) -> Result<(), JsonParseError> {
        if self.cur_pos >= self.doc.len() {
            return Err(self.err_s(open_pos, unterminated));
        }
        let sep = unsafe { *self.doc.get_unchecked(self.cur_pos) };
        if sep == close_ch {
            self.advance_next();
            return Ok(());
        }
        if sep != b',' {
            return Err(self.err_s(self.cur_pos, expected));
        }
        let close_pos = self
            .bm
            .matching_close_byte(self.cur_pos)
            .ok_or_else(|| self.err_s(open_pos, unterminated))?;
        self.seek_after(close_pos);
        Ok(())
    }
}
/// View of one JSON value at a [`LazyOndemand`] cursor.
pub struct LazyValue<'c, 'a> {
    cur: &'c mut LazyOndemand<'a>,
}
impl_value_common!(LazyValue, LazyOndemand);
impl<'c, 'a> LazyValue<'c, 'a> {
    crate::impl_methods!(
        #[inline(always)] pub fn as_i64(self) -> Result<Option<i64>, JsonParseError> => Ok(self.as_number()?.and_then(|n| n.as_i64()));
        #[inline(always)] pub fn as_f64(self) -> Result<Option<f64>, JsonParseError> => Ok(self.as_number()?.map(|n| n.as_f64()));
    );
    pub fn find_field_with<R, F: FnOnce(LazyValue<'_, 'a>) -> Result<R, JsonParseError>>(
        self,
        key: &str,
        f: F,
    ) -> Result<Option<R>, JsonParseError> {
        let Some(open_pos) = object_open(self.cur)? else {
            return Ok(None);
        };
        let target = key.as_bytes();
        if !seek_next_matching_key_cur(self.cur, target, target.contains(&b'\\'))? {
            return Ok(None);
        }
        let res = self.cur.consume_if_unmoved(|cur| f(LazyValue { cur }))?;
        self.cur
            .bail_container(open_pos, b'}', "Unterminated object", "Expected ',' or '}'")?;
        Ok(Some(res))
    }
    pub fn object_values<F: FnMut(LazyValue<'_, 'a>) -> Result<bool, JsonParseError>>(
        self,
        mut f: F,
    ) -> Result<(), JsonParseError> {
        let has_ctrl = self.cur.has_ctrl_error();
        object_entries_step_cur(self.cur, |kp, close, cur| {
            if has_ctrl && let Some(rel) = find_ctrl_swar(&cur.doc[kp + 1..close]) {
                return Err(cur.err_s(kp + 1 + rel, "Unescaped control character in string"));
            }
            cur.expect_colon_after_key()?;
            cur.consume_if_unmoved(|c2| f(LazyValue { cur: c2 }))
        })
    }
}
#[cfg(test)]
mod tests;
