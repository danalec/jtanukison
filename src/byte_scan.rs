// SPDX-License-Identifier: Apache-2.0

//! Byte-walking helpers shared by stream parsing and `RawValue` extraction.
#[inline]
pub(super) fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}
#[inline]
fn skip_string(bytes: &[u8], mut i: usize) -> Option<usize> {
    // Advance past opening '"' and find unescaped closing '"'.
    i += 1;
    while i + 8 <= bytes.len() {
        let w = u64::from_ne_bytes(bytes[i..i + 8].try_into().ok()?);
        let q = w ^ 0x2222_2222_2222_2222;
        let b = w ^ 0x5C5C_5C5C_5C5C_5C5C;
        let hit = (q.wrapping_sub(0x0101_0101_0101_0101) & !q & 0x8080_8080_8080_8080)
            | (b.wrapping_sub(0x0101_0101_0101_0101) & !b & 0x8080_8080_8080_8080);
        if hit == 0 {
            i += 8;
        } else {
            break;
        }
    }
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}
/// Skip the value starting at `i` in `bytes` and return the position just past it.
pub(super) fn skip_one_value(bytes: &[u8], i: usize) -> Option<usize> {
    skip_one_value_inner(bytes, i, false)
}
fn skip_one_value_inner(bytes: &[u8], mut i: usize, require_num_delimiter: bool) -> Option<usize> {
    if i >= bytes.len() {
        return None;
    }
    match bytes[i] {
        b'{' | b'[' => {
            i += 1;
            let mut depth: usize = 1;
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'"' => i = skip_string(bytes, i)?,
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            (depth == 0).then_some(i)
        }
        b'"' => skip_string(bytes, i),
        b'-' | b'0'..=b'9' => {
            i += 1;
            while i < bytes.len()
                && matches!(bytes[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            {
                i += 1;
            }
            (!(require_num_delimiter && i == bytes.len())).then_some(i)
        }
        b't' => (bytes.get(i..i + 4) == Some(b"true")).then_some(i + 4),
        b'f' => (bytes.get(i..i + 5) == Some(b"false")).then_some(i + 5),
        b'n' => (bytes.get(i..i + 4) == Some(b"null")).then_some(i + 4),
        _ => None,
    }
}
/// Find the end position of the first complete JSON value, skipping leading/trailing whitespace.
/// For streaming chunks, a trailing number without delimiter returns `None`.
pub(super) fn find_document_end(bytes: &[u8]) -> Option<usize> {
    find_document_end_inner(bytes, true)
}
/// EOF variant of [`find_document_end`] allowing trailing top-level numbers without delimiter.
pub(super) fn find_document_end_finish(bytes: &[u8]) -> Option<usize> {
    find_document_end_inner(bytes, false)
}
fn find_document_end_inner(bytes: &[u8], require_num_delimiter: bool) -> Option<usize> {
    let i = skip_ws(bytes, 0);
    if i >= bytes.len() {
        return None;
    }
    let end = skip_one_value_inner(bytes, i, require_num_delimiter)?;
    Some(skip_ws(bytes, end))
}
