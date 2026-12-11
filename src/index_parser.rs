// SPDX-License-Identifier: Apache-2.0

//! Stage 2 of the jtanukison two-stage parser: populates [`Arena`] via [`Tape`].
use super::json_scan::{self, CompactIndex, SlimBitmasks};
use super::parser::JsonParseError;
use super::tape::{LEN28_MASK, Tape, def_tape_walker, with_scratch_tape};
use super::value::{Arena, Number, Value};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::str;
/// Reusable Stage-1 scratch buffer for zero-overhead repeated parses.
#[derive(Clone, Debug, Default)]
pub struct ParserScratch {
    pub(crate) index: CompactIndex,
    pub(crate) slim_bitmasks: SlimBitmasks,
    pub(crate) tape: Tape<'static>,
}
impl ParserScratch {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(bytes_len: usize) -> Self {
        Self {
            index: CompactIndex::with_capacity(bytes_len),
            slim_bitmasks: SlimBitmasks::with_capacity(bytes_len),
            tape: Tape::new(),
        }
    }
}
#[inline]
pub(crate) fn check_doc_len(input: &str) -> Result<&[u8], JsonParseError> {
    let bytes = input.as_bytes();
    if bytes.len() >= u32::MAX as usize {
        return Err(error_at_static(
            &[],
            0,
            "Input exceeds maximum supported size (4 GiB - 1)",
        ));
    }
    Ok(bytes)
}
/// Shared Stage-1 length guard + token-only scan used by Tape, FlatArena, and Arena parsers.
#[inline]
pub(crate) fn stage1_scan_tokens<'a>(
    input: &'a str,
    scratch: &mut ParserScratch,
) -> Result<&'a [u8], JsonParseError> {
    let bytes = check_doc_len(input)?;
    json_scan::scan_tokens_only_into(bytes, &mut scratch.index);
    if scratch.index.end_in_string {
        return Err(error_at_static(bytes, 0, "Unterminated string"));
    }
    if scratch.index.tokens.is_empty() {
        return Err(error_at_static(
            bytes,
            bytes.len(),
            "Unexpected end of input",
        ));
    }
    Ok(bytes)
}
def_tape_walker!(
    tape_to_arena,
    Arena,
    Value,
    Value::Null,
    Value::Bool,
    |n| Value::Number(Number::I64(n)),
    |n| Value::Number(Number::U64(n)),
    |v| Value::Number(Number::F64(v)),
    |a: &mut Arena, s: &str| Value::String(a.intern_str(s)),
    |a: &mut Arena, t: &Tape<'_>, mut c: usize, end: usize, len: usize| {
        let mut vec = Vec::with_capacity(len);
        while c < end {
            let (v, nxt) = tape_to_arena(t, c, a);
            vec.push(v);
            c = nxt;
        }
        Value::Array(a.push_array_vec(vec))
    },
    |a: &mut Arena, t: &Tape<'_>, mut c: usize, end: usize| {
        let mut map = BTreeMap::new();
        while c < end {
            let Some((k, vi)) = t.resolve_str_at(c) else {
                break;
            };
            let kid = a.intern_str(k);
            let (v, nxt) = tape_to_arena(t, vi, a);
            map.insert(kid, v);
            c = nxt;
        }
        Value::Object(a.push_object_map(map))
    }
);
/// Parse `input` into a fresh [`Arena`] using a reusable [`ParserScratch`].
pub fn parse_with_scratch(
    input: &str,
    scratch: &mut ParserScratch,
) -> Result<Arena, JsonParseError> {
    with_scratch_tape(input, scratch, |tape| {
        let wl = tape.words.len();
        let mut arena = Arena::with_capacity(wl / 2, (wl / 8).clamp(8, 2048), wl / 8);
        arena.set_source_hint(input.len());
        let root = tape_to_arena(tape, 0, &mut arena).0;
        arena.set_root(root);
        arena
    })
}
pub(super) fn parse_indexed(input: &str) -> Result<Arena, JsonParseError> {
    let mut scratch = ParserScratch::with_capacity(input.len());
    parse_with_scratch(input, &mut scratch)
}
macro_rules! swar_find_byte {
    ($fn_name:ident, $doc:literal, |$word:ident| $zero_expr:expr, $scalar_pred:expr) => {
        #[doc = $doc]
        #[inline(always)]
        pub(crate) fn $fn_name(slice: &[u8]) -> Option<usize> {
            let (len, ptr, mut i) = (slice.len(), slice.as_ptr(), 0usize);
            while i + 8 <= len {
                let $word = u64::from_le(unsafe { (ptr.add(i) as *const u64).read_unaligned() });
                let z = $zero_expr;
                if z != 0 {
                    return Some(i + ((z.trailing_zeros() >> 3) as usize));
                }
                i += 8;
            }
            while i < len {
                if $scalar_pred(slice[i]) {
                    return Some(i);
                }
                i += 1;
            }
            None
        }
    };
}
swar_find_byte!(
    find_ctrl_swar,
    "SWAR scan for the first byte `< 0x20` inside `slice`.",
    |word| word.wrapping_sub(0x2020_2020_2020_2020) & !word & 0x8080_8080_8080_8080,
    |b: u8| b < 0x20
);
swar_find_byte!(
    find_backslash_swar,
    "SWAR scan for the first `b'\\\\'` inside `slice`.",
    |word| {
        let eq = word ^ 0x5C5C_5C5C_5C5C_5C5C;
        eq.wrapping_sub(0x0101_0101_0101_0101) & !eq & 0x8080_8080_8080_8080
    },
    |b: u8| b == b'\\'
);
#[inline(always)]
pub(crate) fn parse_hex4(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 4 {
        return None;
    }
    let hex = |b: u8| match b {
        b'0'..=b'9' => Some(u32::from(b - b'0')),
        b'a'..=b'f' => Some(u32::from(b - b'a' + 10)),
        b'A'..=b'F' => Some(u32::from(b - b'A' + 10)),
        _ => None,
    };
    Some((hex(bytes[0])? << 12) | (hex(bytes[1])? << 8) | (hex(bytes[2])? << 4) | hex(bytes[3])?)
}
/// Decode `\uXXXX` (and UTF-16 surrogate pair) starting at `after_u` within `bytes[..end]`.
/// Returns `Ok((decoded_char, next_pos))` or `Err((err_byte_offset, message))`.
#[inline]
pub(crate) fn decode_unicode_escape(
    bytes: &[u8],
    after_u: usize,
    end: usize,
) -> Result<(char, usize), (usize, &'static str)> {
    let slash_pos = after_u.saturating_sub(2);
    if after_u + 4 > end {
        return Err((slash_pos, "Incomplete unicode escape"));
    }
    let cp = parse_hex4(&bytes[after_u..end]).ok_or((after_u, "Invalid hex digit"))?;
    if let Some(c) = char::from_u32(cp) {
        return Ok((c, after_u + 4));
    }
    if !(0xD800..=0xDBFF).contains(&cp) {
        return Err((slash_pos, "Invalid high surrogate"));
    }
    if after_u + 10 > end || bytes[after_u + 4] != b'\\' || bytes[after_u + 5] != b'u' {
        return Err((slash_pos, "Expected low surrogate"));
    }
    let lo =
        parse_hex4(&bytes[after_u + 6..after_u + 10]).ok_or((after_u + 6, "Invalid hex digit"))?;
    if !(0xDC00..=0xDFFF).contains(&lo) {
        return Err((slash_pos, "Invalid low surrogate"));
    }
    let ch = char::from_u32(0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00))
        .ok_or((slash_pos, "Invalid surrogate pair"))?;
    Ok((ch, after_u + 10))
}
#[inline(always)]
pub(crate) const fn decode_simple_escape(esc: u8) -> Option<u8> {
    Some(match esc {
        b'"' => b'"',
        b'\\' => b'\\',
        b'/' => b'/',
        b'b' => 0x08,
        b'f' => 0x0C,
        b'n' => b'\n',
        b'r' => b'\r',
        b't' => b'\t',
        _ => return None,
    })
}
#[inline(always)]
pub(crate) fn scan_escapes(
    content: &[u8],
    content_start: usize,
    full: &[u8],
    check_ctrl: bool,
    mut emit: impl FnMut(&[u8]),
) -> Result<(), JsonParseError> {
    let mut chunk_start = 0usize;
    let mut i = find_backslash_swar(content).unwrap_or(content.len());
    while i < content.len() {
        if check_ctrl && let Some(c) = find_ctrl_swar(&content[chunk_start..i]) {
            return Err(error_at_static(
                full,
                content_start + chunk_start + c,
                "Unescaped control character in string",
            ));
        }
        if chunk_start < i {
            let valid = str::from_utf8(&content[chunk_start..i]).map_err(|_| {
                error_at_static(full, content_start + chunk_start, "Invalid UTF-8 in string")
            })?;
            emit(valid.as_bytes());
        }
        let esc = *content
            .get(i + 1)
            .ok_or_else(|| error_at_static(full, content_start + i, "Unterminated escape"))?;
        if esc == b'u' {
            let (ch, next_i) = decode_unicode_escape(content, i + 2, content.len())
                .map_err(|(off, msg)| error_at_static(full, content_start + off, msg))?;
            emit(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
            i = next_i;
        } else if let Some(mapped) = decode_simple_escape(esc) {
            emit(&[mapped]);
            i += 2;
        } else {
            return Err(error_at(
                full,
                content_start + i,
                alloc::format!("Invalid escape \\{}", esc as char),
            ));
        }
        chunk_start = i;
        i = find_backslash_swar(&content[chunk_start..]).map_or(content.len(), |r| chunk_start + r);
    }
    if check_ctrl && let Some(c) = find_ctrl_swar(&content[chunk_start..]) {
        return Err(error_at_static(
            full,
            content_start + chunk_start + c,
            "Unescaped control character in string",
        ));
    }
    if chunk_start < content.len() {
        let valid = str::from_utf8(&content[chunk_start..]).map_err(|_| {
            error_at_static(full, content_start + chunk_start, "Invalid UTF-8 in string")
        })?;
        emit(valid.as_bytes());
    }
    Ok(())
}
pub(crate) fn decode_string(
    content: &[u8],
    content_start: usize,
    full: &[u8],
) -> Result<String, JsonParseError> {
    let (first_ctrl, first_bs) = (find_ctrl_swar(content), find_backslash_swar(content));
    if let (None, None) = (first_ctrl, first_bs) {
        return str::from_utf8(content)
            .map(String::from)
            .map_err(|_| error_at_static(full, content_start, "Invalid UTF-8 in string"));
    }
    if let Some(c) = first_ctrl
        && first_bs.is_none_or(|b| c < b)
    {
        return Err(error_at_static(
            full,
            content_start + c,
            "Unescaped control character in string",
        ));
    }
    let mut out = Vec::with_capacity(content.len());
    scan_escapes(content, content_start, full, true, |b| {
        out.extend_from_slice(b)
    })?;
    Ok(unsafe { String::from_utf8_unchecked(out) })
}
#[cold]
#[inline(never)]
pub(crate) fn error_at(bytes: &[u8], pos: usize, msg: impl Into<String>) -> JsonParseError {
    let (line, col) = line_col(bytes, pos);
    JsonParseError {
        message: msg.into(),
        line,
        col,
    }
}
#[cold]
#[inline(never)]
pub(crate) fn error_at_static(bytes: &[u8], pos: usize, msg: &'static str) -> JsonParseError {
    error_at(bytes, pos, msg)
}
fn line_col(bytes: &[u8], pos: usize) -> (usize, usize) {
    bytes[..pos.min(bytes.len())]
        .iter()
        .fold((1usize, 1usize), |(l, c), &b| {
            if b == b'\n' { (l + 1, 1) } else { (l, c + 1) }
        })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::numparse::tests::parse_number_fast;
    use crate::parse;
    use crate::value::Number;
    use alloc::string::ToString;
    fn p_num(text: &[u8]) -> Result<Value, String> {
        parse_number_fast(text)
            .map(Value::Number)
            .map_err(String::from)
    }
    #[test]
    fn number_text_parses_integers() {
        for (s, w) in [
            (&b"0"[..], Number::I64(0)),
            (b"42", Number::I64(42)),
            (b"9007199254740993", Number::I64(9007199254740993)),
            (b"-9223372036854775808", Number::I64(i64::MIN)),
            (b"18446744073709551615", Number::U64(u64::MAX)),
        ] {
            assert_eq!(p_num(s).unwrap(), Value::Number(w));
        }
    }
    #[test]
    fn number_text_rejects_leading_zero() {
        assert!(p_num(b"01").is_err() && p_num(b"-01").is_err());
    }
    #[test]
    fn number_text_rejects_overflow() {
        assert!(p_num(b"1e400").is_err());
    }
    #[test]
    fn decode_string_plain_ascii() {
        assert_eq!(
            decode_string(b"hello world", 0, b"hello world").unwrap(),
            "hello world"
        );
    }
    #[test]
    fn decode_string_with_escapes() {
        assert_eq!(
            decode_string(b"hello\\nworld", 0, b"hello\\nworld").unwrap(),
            "hello\nworld"
        );
    }
    #[test]
    fn decode_string_surrogate_pair() {
        assert_eq!(
            decode_string(b"\\uD83D\\uDE00", 0, b"\\uD83D\\uDE00").unwrap(),
            "\u{1F600}"
        );
    }
    #[test]
    fn plain_string_literal_is_interned() {
        assert_eq!(
            parse(r#"{"abc":1}"#).unwrap().strings(),
            &["abc".to_string()]
        );
    }
    #[test]
    fn escaped_key_is_interned_without_leak() {
        assert_eq!(
            parse(r#"{"a\"b":1}"#).unwrap().strings(),
            &[r#"a"b"#.to_string()]
        );
    }
    #[test]
    fn unicode_escape_rejects_plus_sign() {
        assert!(parse(r#""\u+041""#).is_err() && parse(r#""\uD83D\u+C00""#).is_err());
    }
}
