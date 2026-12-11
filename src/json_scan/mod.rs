// SPDX-License-Identifier: Apache-2.0

//! Structural JSON scanner: stage 1 of a two-stage parser (`#![no_std]` + `alloc`).
//!
//! Classifies 64-byte blocks with runtime-dispatched AVX-512, AVX2, SSE4.2/SSSE3,
//! ARM64 `NEON`, WebAssembly `simd128`, or portable scalar kernels.
use alloc::vec::Vec;
crate::x86_sse2! {
    pub(crate) mod avx2;
    mod sse42;
    pub use {avx2::scan_avx2, sse42::scan_sse42};
    macro_rules! def_scan_tables {
        ($name:ident, $vec:ty, $feat:literal, $load_tbl:expr, $splat:ident) => {
            struct $name {
                ws: $vec, op: $vec, ctrl_limit: $vec, bit20: $vec,
                quote_ch: $vec, bs_ch: $vec, open_ch: $vec, close_ch: $vec,
            }
            impl $name {
                #[target_feature(enable = $feat)]
                unsafe fn new() -> Self {
                    unsafe {
                        Self {
                            ws: $load_tbl(WS_SHUFTI.as_ptr() as _),
                            op: $load_tbl(OP_SHUFTI.as_ptr() as _),
                            ctrl_limit: $splat(0x1F),
                            bit20: $splat(0x20),
                            quote_ch: $splat(b'"' as i8),
                            bs_ch: $splat(b'\\' as i8),
                            open_ch: $splat(b'{' as i8),
                            close_ch: $splat(b'}' as i8),
                        }
                    }
                }
            }
        };
    }
    use def_scan_tables;
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx512;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use avx512::scan_avx512;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use neon::scan_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use wasm::scan_wasm;
#[cfg(test)]
mod tests;
pub const CLASS_OTHER: u8 = 0;
pub const CLASS_STRUCTURAL: u8 = 1;
pub const CLASS_QUOTE: u8 = 2;
pub const CLASS_BACKSLASH: u8 = 3;
pub const CLASS_TABLE: [u8; 256] = {
    let (mut t, mut i) = ([0u8; 256], 0usize);
    while i < 256 {
        t[i] = class_of(i as u8);
        i += 1;
    }
    t
};
#[inline]
pub const fn class_of(b: u8) -> u8 {
    match b {
        b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'}' | b'[' | b']' | b':' | b',' => CLASS_STRUCTURAL,
        b'"' => CLASS_QUOTE,
        b'\\' => CLASS_BACKSLASH,
        _ => CLASS_OTHER,
    }
}
#[inline]
pub const fn is_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}
#[allow(dead_code)]
pub(crate) const WS_SHUFTI: [u8; 16] = [
    b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
];
#[allow(dead_code)]
pub(crate) const OP_SHUFTI: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0];
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Classified16 {
    pub code: u32,
    pub whitespace: u16,
    pub backslash: u16,
}
pub fn classify16(bytes: &[u8; 16]) -> Classified16 {
    let mut out = Classified16::default();
    for (i, &b) in bytes.iter().enumerate() {
        out.code |= u32::from(CLASS_TABLE[b as usize]) << (2 * i);
        out.whitespace |= u16::from(is_whitespace(b)) << i;
        out.backslash |= u16::from(b == b'\\') << i;
    }
    out
}
macro_rules! x86_or_test {
    ($($it:item)*) => { $(#[cfg(any(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"), test))] $it)* };
}
x86_or_test! {
    mod rects {
        pub(crate) const fn rect(lo_set: u16, hi_set: u16) -> ([u8; 16], [u8; 16]) {
            let (mut lo, mut hi, mut i) = ([0u8; 16], [0u8; 16], 0usize);
            while i < 16 {
                lo[i] = if (lo_set >> i) & 1 == 1 { 0xFF } else { 0x00 };
                hi[i] = if (hi_set >> i) & 1 == 1 { 0xFF } else { 0x00 };
                i += 1;
            }
            (lo, hi)
        }
        pub(crate) const RECT_SPACE: ([u8; 16], [u8; 16]) = rect(1 << 0x0, 1 << 0x2);
        pub(crate) const RECT_CTRL_WS: ([u8; 16], [u8; 16]) = rect((1 << 0x9) | (1 << 0xA) | (1 << 0xD), 1 << 0x0);
        pub(crate) const RECT_COMMA: ([u8; 16], [u8; 16]) = rect(1 << 0xC, 1 << 0x2);
        pub(crate) const RECT_COLON: ([u8; 16], [u8; 16]) = rect(1 << 0xA, 1 << 0x3);
        pub(crate) const RECT_BRACKET: ([u8; 16], [u8; 16]) = rect((1 << 0xB) | (1 << 0xD), (1 << 0x5) | (1 << 0x7));
        pub(crate) const RECT_QUOTE: ([u8; 16], [u8; 16]) = rect(1 << 0x2, 1 << 0x2);
    }
    pub(crate) use rects::*;
}
pub const fn rect_bytes((lo, hi): ([u8; 16], [u8; 16])) -> [u8; 256] {
    let (mut out, mut b) = ([0u8; 256], 0usize);
    while b < 256 {
        out[b] = lo[b & 0x0F] & hi[b >> 4];
        b += 1;
    }
    out
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
    any: bool,
}
impl BitSet {
    pub fn with_len(len: usize) -> Self {
        Self {
            words: alloc::vec![0u64; len.div_ceil(64)],
            len,
            any: false,
        }
    }
    crate::impl_methods!(
        pub fn len(&self) -> usize => self.len;
        pub fn is_empty(&self) -> bool => !self.any;
        pub fn contains(&self, i: usize) -> bool => i < self.len && (self.words[i / 64] & (1u64 << (i % 64)) != 0);
        pub fn count_ones(&self) -> usize => self.words.iter().map(|w| w.count_ones() as usize).sum();
        pub fn words(&self) -> &[u64] => &self.words;
    );
    pub fn iter_set(&self) -> BitSetIter<'_> {
        BitSetIter {
            words: &self.words,
            word_idx: 0,
            current: self.words.first().copied().unwrap_or(0),
        }
    }
    fn set_word(&mut self, word: usize, w: u64) {
        self.words[word] = w;
        self.any |= w != 0;
    }
}
pub struct BitSetIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}
impl Iterator for BitSetIter<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current = self.words[self.word_idx];
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current.wrapping_sub(1);
        Some(self.word_idx * 64 + tz)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralIndex {
    pub structural: BitSet,
    pub quote: BitSet,
    pub len: usize,
    pub end_in_string: bool,
}
impl StructuralIndex {
    crate::impl_methods!(
        pub fn structural_positions(&self) -> impl Iterator<Item = usize> + '_ => self.structural.iter_set();
        pub fn quote_positions(&self) -> impl Iterator<Item = usize> + '_ => self.quote.iter_set();
    );
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Carry {
    pub in_string: bool,
    pub run: bool,
    pub parity: bool,
}
const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;
#[inline(always)]
pub(crate) fn esc_parity_step(bs: u64, prev_escaped: &mut u64) -> u64 {
    let first = *prev_escaped;
    let pot = bs & !first;
    let term = ((pot << 1) | ODD_BITS).wrapping_sub(pot) ^ ODD_BITS;
    *prev_escaped = (term & bs) >> 63;
    term ^ (bs | first)
}
#[inline(always)]
pub(crate) fn compact_string_masks<F: Fn(u64) -> u64>(
    quote: u64,
    backslash: u64,
    carry: &mut Carry,
    prefix: F,
) -> (u64, u64, u64) {
    let first = u64::from(carry.run && carry.parity);
    let escaped = if backslash == 0 {
        carry.run = false;
        carry.parity = false;
        first & quote
    } else {
        let mut prev_esc = first;
        let esc_all = esc_parity_step(backslash, &mut prev_esc);
        carry.run = (backslash >> 63) == 1;
        carry.parity = prev_esc == 1;
        esc_all & quote
    };
    let toggle = quote & !escaped;
    let in_string = prefix(toggle) ^ 0u64.wrapping_sub(u64::from(carry.in_string));
    carry.in_string = (in_string >> 63) == 1;
    (toggle, in_string, in_string & !toggle)
}
pub fn prefix_xor(mut x: u64) -> u64 {
    for s in [1, 2, 4, 8, 16, 32] {
        x ^= x << s;
    }
    x
}
macro_rules! has_feat_fn {
    ($($name:ident => $body:expr),* $(,)?) => {$( pub fn $name() -> bool { $body } )*};
}
has_feat_fn!(
    has_avx2 => crate::detect::avx2(),
    has_avx2_pclmulqdq => crate::detect::avx2() && crate::detect::pclmulqdq(),
    has_avx512_json => crate::detect::avx512_json(),
    has_sse42 => crate::detect::sse42_json(),
);
fn next_set_with(
    total_len: usize,
    n_words: usize,
    pos: usize,
    word_at: impl Fn(usize) -> u64,
) -> Option<usize> {
    if pos >= total_len || (pos >> 6) >= n_words {
        return None;
    }
    let (mut w_idx, mut w) = (pos >> 6, word_at(pos >> 6) & (!0u64 << (pos & 63)));
    loop {
        if w != 0 {
            return Some((w_idx << 6) + w.trailing_zeros() as usize);
        }
        w_idx += 1;
        if w_idx >= n_words {
            return None;
        }
        w = word_at(w_idx);
    }
}
fn first_set_in_range(words: &[u64], start: usize, end: usize) -> Option<usize> {
    let end = end.min(words.len().saturating_mul(64));
    if start >= end || words.is_empty() {
        return None;
    }
    let (fw, lw, lo, hi) = (
        start / 64,
        (end - 1) / 64,
        !0u64 << (start % 64),
        !0u64 >> (63 - ((end - 1) % 64)),
    );
    let nz = |wi: usize, m: u64| (m != 0).then(|| wi * 64 + m.trailing_zeros() as usize);
    if fw == lw {
        return nz(fw, words[fw] & lo & hi);
    }
    if let r @ Some(_) = nz(fw, words[fw] & lo) {
        return r;
    }
    for (wi, &w) in words[fw + 1..lw].iter().enumerate() {
        if let r @ Some(_) = nz(fw + 1 + wi, w) {
            return r;
        }
    }
    nz(lw, words[lw] & hi)
}
fn matching_close_vecs(len: usize, open: &[u64], close: &[u64], open_pos: usize) -> Option<usize> {
    matching_close_dispatch(len, open.len().min(close.len()), open_pos, |w| unsafe {
        (*open.get_unchecked(w), *close.get_unchecked(w))
    })
}
#[inline(always)]
fn find_matching_close_with(
    total_len: usize,
    n_words: usize,
    open_pos: usize,
    get_oc: impl Fn(usize) -> (u64, u64),
) -> Option<usize> {
    let start = open_pos.saturating_add(1);
    let mut w_idx = start >> 6;
    if start >= total_len || n_words == 0 || w_idx >= n_words {
        return None;
    }
    let lo_mask = !0u64 << (start & 63);
    let (raw_o, raw_c) = get_oc(w_idx);
    let (mut o, mut c) = (raw_o & lo_mask, raw_c & lo_mask);
    if c != 0 && c.trailing_zeros() < o.trailing_zeros() {
        return Some((w_idx << 6) + c.trailing_zeros() as usize);
    }
    let mut depth = 1usize;
    loop {
        let c_cnt = c.count_ones() as usize;
        if depth > c_cnt {
            depth = depth + o.count_ones() as usize - c_cnt;
        } else {
            let mut merged = o | c;
            while merged != 0 {
                let b = merged.trailing_zeros();
                merged &= merged.wrapping_sub(1);
                if (o & (1u64 << b)) != 0 {
                    depth += 1;
                } else {
                    depth -= 1;
                    if depth == 0 {
                        return Some((w_idx << 6) + b as usize);
                    }
                }
            }
        }
        w_idx += 1;
        if w_idx >= n_words {
            return None;
        }
        (o, c) = get_oc(w_idx);
    }
}
fn matching_close_dispatch(
    total_len: usize,
    n_words: usize,
    open_pos: usize,
    get_oc: impl Fn(usize) -> (u64, u64),
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if crate::detect::bmi2_popcnt() {
        #[target_feature(enable = "popcnt,bmi1")]
        unsafe fn bmi(
            t: usize,
            n: usize,
            o: usize,
            f: impl Fn(usize) -> (u64, u64),
        ) -> Option<usize> {
            find_matching_close_with(t, n, o, f)
        }
        return unsafe { bmi(total_len, n_words, open_pos, get_oc) };
    }
    find_matching_close_with(total_len, n_words, open_pos, get_oc)
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactIndex {
    pub tokens: Vec<u32>,
    pub bs_positions: Vec<u32>,
    pub quote_words: Vec<u64>,
    pub string_backslashes: Vec<u64>,
    pub ctrl_words: Vec<u64>,
    pub open_braces: Vec<u64>,
    pub close_braces: Vec<u64>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub has_non_ascii: bool,
    pub end_in_string: bool,
    pub len: usize,
}
macro_rules! impl_word_queries {
    () => {
        crate::impl_methods!(
            pub fn new() -> Self => Self::default();
            pub fn span_has_backslash(&self, start: usize, end: usize) -> bool => self.has_backslash && first_set_in_range(&self.string_backslashes, start, end).is_some();
        );
        pub fn next_quote_after(&self, open: usize) -> Option<usize> {
            next_set_with(
                self.len,
                self.quote_words.len(),
                open.saturating_add(1),
                |w| self.quote_words[w],
            )
        }
        pub fn span_first_ctrl(&self, start: usize, end: usize) -> Option<usize> {
            self.has_ctrl_error
                .then(|| first_set_in_range(&self.ctrl_words, start, end))
                .flatten()
        }
    };
}
macro_rules! clear_flags {
    ($self:ident $(, $extra:ident)*) => {
        ($self.has_ctrl_error, $self.has_backslash, $self.end_in_string, $self.len) = (false, false, false, 0);
        $($self.$extra = false;)*
    };
}
impl CompactIndex {
    impl_word_queries!();
    fn word_vecs_mut(&mut self) -> [&mut Vec<u64>; 5] {
        [
            &mut self.quote_words,
            &mut self.string_backslashes,
            &mut self.ctrl_words,
            &mut self.open_braces,
            &mut self.close_braces,
        ]
    }
    pub fn with_capacity(bytes_len: usize) -> Self {
        let mut s = Self {
            tokens: Vec::with_capacity(bytes_len.saturating_add(66)),
            ..Self::default()
        };
        s.word_vecs_mut()
            .into_iter()
            .for_each(|v| v.reserve(bytes_len.div_ceil(64)));
        s
    }
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.bs_positions.clear();
        self.word_vecs_mut().into_iter().for_each(Vec::clear);
        clear_flags!(self, has_non_ascii);
    }
    pub(crate) fn reset_tokens_only_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        self.tokens.reserve(len.saturating_add(66));
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn push_bs_positions(&mut self, base: u32, mut mask: u64) {
        while mask != 0 {
            self.bs_positions.push(base + mask.trailing_zeros());
            mask &= mask.wrapping_sub(1);
        }
    }
    crate::impl_methods!(
        #[inline(always)] pub(crate) fn finish_bs_sentinel(&mut self) => self.bs_positions.push(u32::MAX);
        pub fn skip_container_from(&self, open_tok_idx: usize, _bytes: &[u8]) -> Option<usize> => self.skip_container_span(open_tok_idx).map(|(_, next)| next);
    );
    pub(crate) fn write_token_sentinel(&mut self, sentinel: u32) {
        if self.tokens.capacity().saturating_sub(self.tokens.len()) < 2 {
            self.tokens.reserve(2);
        }
        unsafe {
            let p = self.tokens.as_mut_ptr().add(self.tokens.len());
            p.write(sentinel);
            p.add(1).write(sentinel);
        }
    }
    pub fn skip_container_span(&self, open_tok_idx: usize) -> Option<(usize, usize)> {
        let open_pos = *self.tokens.get(open_tok_idx)? as usize;
        let cpos = matching_close_vecs(self.len, &self.open_braces, &self.close_braces, open_pos)?;
        let (target, rest, mut step, mut lo) = (
            cpos as u32,
            &self.tokens[open_tok_idx + 1..],
            1usize,
            0usize,
        );
        while step < rest.len() && rest[step] <= target {
            lo = step;
            step = step.saturating_mul(2);
        }
        let rel = lo + rest[lo..step.min(rest.len())].partition_point(|&t| t <= target);
        Some((cpos, open_tok_idx + 1 + rel))
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactBitmasks {
    pub tokens_words: Vec<u64>,
    pub quote_words: Vec<u64>,
    pub string_backslashes: Vec<u64>,
    pub ctrl_words: Vec<u64>,
    pub open_braces: Vec<u64>,
    pub close_braces: Vec<u64>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub has_non_ascii: bool,
    pub end_in_string: bool,
    pub len: usize,
}
impl CompactBitmasks {
    impl_word_queries!();
    fn word_vecs_mut(&mut self) -> [&mut Vec<u64>; 6] {
        [
            &mut self.tokens_words,
            &mut self.quote_words,
            &mut self.string_backslashes,
            &mut self.ctrl_words,
            &mut self.open_braces,
            &mut self.close_braces,
        ]
    }
    pub fn with_capacity(bytes_len: usize) -> Self {
        let mut s = Self::default();
        s.word_vecs_mut()
            .into_iter()
            .for_each(|v| v.reserve(bytes_len.div_ceil(64)));
        s
    }
    pub fn clear(&mut self) {
        self.word_vecs_mut().into_iter().for_each(Vec::clear);
        clear_flags!(self, has_non_ascii);
    }
    pub fn first_token(&self) -> Option<usize> {
        next_set_with(self.len, self.tokens_words.len(), 0, |w| {
            self.tokens_words[w]
        })
    }
    pub fn next_token_after(&self, pos: usize) -> Option<usize> {
        next_set_with(
            self.len,
            self.tokens_words.len(),
            pos.saturating_add(1),
            |w| self.tokens_words[w],
        )
    }
    crate::impl_methods!(
        pub fn matching_close_byte(&self, open_pos: usize) -> Option<usize> => matching_close_vecs(self.len, &self.open_braces, &self.close_braces, open_pos);
    );
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitBlock {
    pub tokens: u64,
    pub open: u64,
    pub close: u64,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlimBitmasks {
    pub blocks: Vec<BitBlock>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub end_in_string: bool,
    pub len: usize,
}
impl SlimBitmasks {
    crate::impl_methods!(
        pub fn new() -> Self => Self::default();
        pub fn first_token(&self) -> Option<usize> => self.next_token_from(0);
        pub fn next_token_from(&self, pos: usize) -> Option<usize> => next_set_with(self.len, self.blocks.len(), pos, |w| self.blocks[w].tokens);
    );
    pub fn with_capacity(bytes_len: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(bytes_len.div_ceil(64)),
            ..Self::default()
        }
    }
    pub fn clear(&mut self) {
        self.blocks.clear();
        clear_flags!(self);
    }
    pub fn matching_close_byte(&self, open_pos: usize) -> Option<usize> {
        matching_close_dispatch(self.len, self.blocks.len(), open_pos, |w| {
            let b = unsafe { *self.blocks.get_unchecked(w) };
            (b.open, b.close)
        })
    }
}
#[inline(always)]
pub(crate) unsafe fn write_indices_scalar_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    unsafe {
        let (mut ptr, next_tail) = (*tail, tail.add(cnt));
        while bits != 0 {
            for k in 0..4 {
                ptr.add(k).write(idx + bits.trailing_zeros());
                bits &= bits.wrapping_sub(1);
            }
            ptr = ptr.add(4);
        }
        *tail = next_tail;
    }
}
pub(crate) type RawBlock = ([u64; 7], bool);
pub(crate) type EmitBlock = ([u64; 6], bool);
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn fold4(w0: u16, w1: u16, w2: u16, w3: u16) -> u64 {
    u64::from(w0) | (u64::from(w1) << 16) | (u64::from(w2) << 32) | (u64::from(w3) << 48)
}
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn fold4_block(p: [[u16; 7]; 4], na: bool) -> RawBlock {
    (
        core::array::from_fn(|k| fold4(p[0][k], p[1][k], p[2][k], p[3][k])),
        na,
    )
}
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn join2_block(lo: [u32; 7], hi: [u32; 7], na: bool) -> RawBlock {
    (
        core::array::from_fn(|k| lo[k] as u64 | ((hi[k] as u64) << 32)),
        na,
    )
}
pub(crate) trait ScanSink {
    const IS_STRUCTURAL: bool;
    const NEEDS_BRACES: bool;
    const NEEDS_NON_ASCII: bool;
    const CHECK_U32: bool;
    fn push_block(&mut self, at: u32, blk: EmitBlock);
    #[inline(always)]
    unsafe fn push_block_with(
        &mut self,
        at: u32,
        blk: EmitBlock,
        _emit_tok: impl FnOnce(&mut *mut u32, u32, u64),
    ) {
        self.push_block(at, blk);
    }
    fn finish(self, len: usize, end_in_string: bool);
}
#[inline(always)]
unsafe fn write_word_ptr(ptr: &mut *mut u64, w: u64) {
    unsafe {
        ptr.write(w);
        *ptr = ptr.add(1);
    }
}
pub(crate) struct StructuralSink<'a> {
    dst: &'a mut Option<StructuralIndex>,
    structural: BitSet,
    quote: BitSet,
    next_word: usize,
}
impl<'a> StructuralSink<'a> {
    pub(crate) fn new(dst: &'a mut Option<StructuralIndex>, len: usize) -> Self {
        Self {
            dst,
            structural: BitSet::with_len(len),
            quote: BitSet::with_len(len),
            next_word: 0,
        }
    }
}
impl ScanSink for StructuralSink<'_> {
    const IS_STRUCTURAL: bool = true;
    const NEEDS_BRACES: bool = false;
    const NEEDS_NON_ASCII: bool = false;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, _at: u32, blk: EmitBlock) {
        self.structural.set_word(self.next_word, blk.0[0]);
        self.quote.set_word(self.next_word, blk.0[1]);
        self.next_word += 1;
    }
    fn finish(self, len: usize, end_in_string: bool) {
        *self.dst = Some(StructuralIndex {
            structural: self.structural,
            quote: self.quote,
            len,
            end_in_string,
        });
    }
}
pub(crate) struct CompactSink<'a, const WITH_WORDS: bool, const WITH_BRACES: bool> {
    out: &'a mut CompactIndex,
    tok_base: *mut u32,
    tok_tail: *mut u32,
    q_base: *mut u64,
    ptrs: [*mut u64; 5],
    bs_acc: u64,
    ctrl_acc: u64,
    non_ascii: bool,
}
impl<'a, const WITH_WORDS: bool, const WITH_BRACES: bool> CompactSink<'a, WITH_WORDS, WITH_BRACES> {
    pub(crate) fn new(out: &'a mut CompactIndex, len: usize) -> Self {
        if WITH_WORDS {
            out.clear();
            out.len = len;
            let words = len.div_ceil(64);
            out.tokens.reserve(len.saturating_add(64));
            let n = if WITH_BRACES { 5 } else { 3 };
            out.word_vecs_mut()[..n]
                .iter_mut()
                .for_each(|v| v.reserve(words));
        } else {
            out.reset_tokens_only_for_len(len);
        }
        let (tok_base, q_base) = (out.tokens.as_mut_ptr(), out.quote_words.as_mut_ptr());
        Self {
            tok_base,
            tok_tail: tok_base,
            q_base,
            ptrs: [
                q_base,
                out.string_backslashes.as_mut_ptr(),
                out.ctrl_words.as_mut_ptr(),
                out.open_braces.as_mut_ptr(),
                out.close_braces.as_mut_ptr(),
            ],
            bs_acc: 0,
            ctrl_acc: 0,
            non_ascii: false,
            out,
        }
    }
}
impl<const WITH_WORDS: bool, const WITH_BRACES: bool> ScanSink
    for CompactSink<'_, WITH_WORDS, WITH_BRACES>
{
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = WITH_BRACES;
    const NEEDS_NON_ASCII: bool = WITH_WORDS;
    const CHECK_U32: bool = true;
    #[inline(always)]
    fn push_block(&mut self, at: u32, blk: EmitBlock) {
        unsafe {
            self.push_block_with(at, blk, |tp, i, b| write_indices_scalar_ptr(tp, i, b));
        }
    }
    #[inline(always)]
    unsafe fn push_block_with(
        &mut self,
        at: u32,
        blk: EmitBlock,
        emit_tok: impl FnOnce(&mut *mut u32, u32, u64),
    ) {
        let ([t, q, sb, c, o, cl], na) = blk;
        self.ctrl_acc |= c;
        if WITH_WORDS {
            self.bs_acc |= sb;
            self.non_ascii |= na;
            let words = [q, sb, c, o, cl];
            let n = if WITH_BRACES { 5 } else { 3 };
            for (p, &w) in self.ptrs[..n].iter_mut().zip(&words[..n]) {
                unsafe { write_word_ptr(p, w) };
            }
        } else if sb != 0 {
            self.bs_acc |= sb;
            self.out.push_bs_positions(at, sb);
        }
        emit_tok(&mut self.tok_tail, at, t);
    }
    fn finish(self, len: usize, end_in_string: bool) {
        unsafe {
            self.out
                .tokens
                .set_len(self.tok_tail.offset_from(self.tok_base) as usize)
        };
        (
            self.out.has_backslash,
            self.out.has_ctrl_error,
            self.out.end_in_string,
        ) = (self.bs_acc != 0, self.ctrl_acc != 0, end_in_string);
        if WITH_WORDS {
            let n_w = unsafe { self.ptrs[0].offset_from(self.q_base) as usize };
            let n = if WITH_BRACES { 5 } else { 3 };
            for v in &mut self.out.word_vecs_mut()[..n] {
                unsafe { v.set_len(n_w) };
            }
            self.out.has_non_ascii = self.non_ascii;
        } else {
            self.out.finish_bs_sentinel();
            self.out.write_token_sentinel(len as u32);
        }
    }
}
pub(crate) struct BitmasksSink<'a> {
    out: &'a mut CompactBitmasks,
    tok_base: *mut u64,
    ptrs: [*mut u64; 6],
    bs_acc: u64,
    ctrl_acc: u64,
    non_ascii: bool,
}
impl<'a> BitmasksSink<'a> {
    pub(crate) fn new(out: &'a mut CompactBitmasks, len: usize) -> Self {
        out.clear();
        out.len = len;
        let words = len.div_ceil(64);
        out.word_vecs_mut()
            .into_iter()
            .for_each(|v| v.reserve(words));
        let tok_base = out.tokens_words.as_mut_ptr();
        Self {
            tok_base,
            ptrs: [
                tok_base,
                out.quote_words.as_mut_ptr(),
                out.string_backslashes.as_mut_ptr(),
                out.ctrl_words.as_mut_ptr(),
                out.open_braces.as_mut_ptr(),
                out.close_braces.as_mut_ptr(),
            ],
            bs_acc: 0,
            ctrl_acc: 0,
            non_ascii: false,
            out,
        }
    }
}
impl ScanSink for BitmasksSink<'_> {
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = true;
    const NEEDS_NON_ASCII: bool = true;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, _at: u32, blk: EmitBlock) {
        self.bs_acc |= blk.0[2];
        self.ctrl_acc |= blk.0[3];
        self.non_ascii |= blk.1;
        for (p, w) in self.ptrs.iter_mut().zip(blk.0) {
            unsafe { write_word_ptr(p, w) };
        }
    }
    fn finish(self, _len: usize, end_in_string: bool) {
        let n_w = unsafe { self.ptrs[0].offset_from(self.tok_base) as usize };
        self.out
            .word_vecs_mut()
            .into_iter()
            .for_each(|v| unsafe { v.set_len(n_w) });
        (
            self.out.has_backslash,
            self.out.has_ctrl_error,
            self.out.has_non_ascii,
            self.out.end_in_string,
        ) = (
            self.bs_acc != 0,
            self.ctrl_acc != 0,
            self.non_ascii,
            end_in_string,
        );
    }
}
pub(crate) struct SlimSink<'a> {
    out: &'a mut SlimBitmasks,
    blk_base: *mut BitBlock,
    blk_ptr: *mut BitBlock,
    bs_acc: u64,
    ctrl_acc: u64,
}
impl<'a> SlimSink<'a> {
    pub(crate) fn new(out: &'a mut SlimBitmasks, len: usize) -> Self {
        out.clear();
        out.len = len;
        out.blocks.reserve(len.div_ceil(64));
        let blk_base = out.blocks.as_mut_ptr();
        Self {
            out,
            blk_base,
            blk_ptr: blk_base,
            bs_acc: 0,
            ctrl_acc: 0,
        }
    }
}
impl ScanSink for SlimSink<'_> {
    const IS_STRUCTURAL: bool = false;
    const NEEDS_BRACES: bool = true;
    const NEEDS_NON_ASCII: bool = false;
    const CHECK_U32: bool = false;
    #[inline(always)]
    fn push_block(&mut self, _at: u32, blk: EmitBlock) {
        self.bs_acc |= blk.0[2];
        self.ctrl_acc |= blk.0[3];
        unsafe {
            self.blk_ptr.write(BitBlock {
                tokens: blk.0[0],
                open: blk.0[4],
                close: blk.0[5],
            });
            self.blk_ptr = self.blk_ptr.add(1);
        }
    }
    fn finish(self, _len: usize, end_in_string: bool) {
        unsafe {
            self.out
                .blocks
                .set_len(self.blk_ptr.offset_from(self.blk_base) as usize)
        };
        (
            self.out.has_backslash,
            self.out.has_ctrl_error,
            self.out.end_in_string,
        ) = (self.bs_acc != 0, self.ctrl_acc != 0, end_in_string);
    }
}
#[inline(always)]
#[allow(clippy::absurd_extreme_comparisons, dead_code)]
pub(crate) const fn len_fits_u32(len: usize) -> bool {
    len < u32::MAX as usize
}
#[inline]
fn classify_block_scalar(chunk: &[u8]) -> RawBlock {
    let (mut ws, mut op, mut quote, mut bs, mut ctrl, mut ob, mut cb, mut na) =
        (0u64, 0, 0, 0, 0, 0, 0, false);
    for (i, &b) in chunk.iter().enumerate() {
        let bit = 1u64 << i;
        ctrl |= u64::from(b < 0x20) * bit;
        na |= b >= 0x80;
        match b {
            b' ' | b'\t' | b'\n' | b'\r' => ws |= bit,
            b'{' | b'[' => {
                op |= bit;
                ob |= bit;
            }
            b'}' | b']' => {
                op |= bit;
                cb |= bit;
            }
            b':' | b',' => op |= bit,
            b'"' => quote |= bit,
            b'\\' => bs |= bit,
            _ => {}
        }
    }
    ([ws, op, quote, bs, ctrl, ob, cb], na)
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_and_emit<S: ScanSink>(
    sink: &mut S,
    at: usize,
    raw: RawBlock,
    valid_mask: u64,
    carry: &mut Carry,
    prev_scalar: &mut u64,
    prefix: impl Fn(u64) -> u64,
    emit_tok: impl FnOnce(&mut *mut u32, u32, u64),
) {
    let ([ws, op, quote, backslash, lteq_1f, open_raw, close_raw], non_ascii) = raw;
    let (toggle, in_string, str_body) = compact_string_masks(quote, backslash, carry, prefix);
    if S::IS_STRUCTURAL {
        let sw = (((ws | op) & !in_string) | toggle) & valid_mask;
        sink.push_block(at as u32, ([sw, toggle & valid_mask, 0, 0, 0, 0], false));
        return;
    }
    let scalar = !(ws | op) & valid_mask;
    let nonquote_scalar = scalar & !toggle;
    let follows = (nonquote_scalar << 1) | *prev_scalar;
    *prev_scalar = nonquote_scalar >> 63;
    let tokens_mask = (op | (scalar & !follows)) & !(in_string ^ toggle) & valid_mask;
    let (open_b, close_b) = if S::NEEDS_BRACES {
        (open_raw & !in_string, close_raw & !in_string)
    } else {
        (0, 0)
    };
    unsafe {
        sink.push_block_with(
            at as u32,
            (
                [
                    tokens_mask,
                    toggle,
                    backslash & str_body,
                    lteq_1f & str_body,
                    open_b,
                    close_b,
                ],
                S::NEEDS_NON_ASCII && non_ascii,
            ),
            emit_tok,
        );
    }
}
#[inline(always)]
fn emit_scalar_chunk<S: ScanSink>(
    sink: &mut S,
    at: usize,
    chunk: &[u8],
    valid_mask: u64,
    carry: &mut Carry,
    prev_scalar: &mut u64,
) {
    compute_and_emit(
        sink,
        at,
        classify_block_scalar(chunk),
        valid_mask,
        carry,
        prev_scalar,
        prefix_xor,
        |t, i, b| unsafe { write_indices_scalar_ptr(t, i, b) },
    );
}
pub(crate) fn finish_tail<S: ScanSink>(
    mut sink: S,
    bytes: &[u8],
    at: usize,
    mut carry: Carry,
    mut prev_scalar: u64,
) {
    if at < bytes.len() {
        emit_scalar_chunk(
            &mut sink,
            at,
            &bytes[at..],
            (1u64 << (bytes.len() - at)) - 1,
            &mut carry,
            &mut prev_scalar,
        );
    }
    sink.finish(bytes.len(), carry.in_string);
}
fn scan_scalar_sink<S: ScanSink>(mut sink: S, bytes: &[u8]) {
    if S::CHECK_U32 {
        assert!(
            len_fits_u32(bytes.len()),
            "input length must be < u32::MAX for u32 token offsets"
        );
    }
    let (mut carry, mut prev_scalar, mut at) = (Carry::default(), 0u64, 0usize);
    while at + 64 <= bytes.len() {
        emit_scalar_chunk(
            &mut sink,
            at,
            &bytes[at..at + 64],
            !0u64,
            &mut carry,
            &mut prev_scalar,
        );
        at += 64;
    }
    finish_tail(sink, bytes, at, carry, prev_scalar);
}
fn dispatch_scan_sink<S: ScanSink>(bytes: &[u8], sink: S) {
    if S::CHECK_U32 {
        assert!(
            len_fits_u32(bytes.len()),
            "input length must be < u32::MAX for u32 token offsets"
        );
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if has_avx512_json() {
        unsafe { avx512::scan_sink(bytes, sink) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if has_avx2_pclmulqdq() {
            unsafe { avx2::scan_sink(bytes, sink) };
            return;
        }
        if has_sse42() {
            unsafe { sse42::scan_sink(bytes, sink) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::scan_sink(bytes, sink);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::scan_sink(bytes, sink);
        return;
    }
    #[allow(unreachable_code)]
    scan_scalar_sink(sink, bytes);
}
macro_rules! scan_mode_apis {
    ($(($fn_into:ident, $fn_scalar:ident, $out_ty:ty, $sink:expr)),* $(,)?) => {$(
        pub fn $fn_into(bytes: &[u8], out: &mut $out_ty) { dispatch_scan_sink(bytes, $sink(out, bytes.len())); }
        pub fn $fn_scalar(bytes: &[u8], out: &mut $out_ty) { scan_scalar_sink($sink(out, bytes.len()), bytes); }
    )*};
}
scan_mode_apis!(
    (
        scan_compact_into,
        scan_compact_scalar_into,
        CompactIndex,
        CompactSink::<true, true>::new
    ),
    (
        scan_compact_light_into,
        scan_compact_light_scalar_into,
        CompactIndex,
        CompactSink::<true, false>::new
    ),
    (
        scan_bitmasks_into,
        scan_bitmasks_scalar_into,
        CompactBitmasks,
        BitmasksSink::new
    ),
    (
        scan_tokens_only_into,
        scan_tokens_only_scalar_into,
        CompactIndex,
        CompactSink::<false, false>::new
    ),
    (
        scan_slim_bitmasks_into,
        scan_slim_bitmasks_scalar_into,
        SlimBitmasks,
        SlimSink::new
    ),
);
pub fn scan(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    dispatch_scan_sink(bytes, StructuralSink::new(&mut out, bytes.len()));
    out.unwrap()
}
pub fn scan_scalar(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    scan_scalar_sink(StructuralSink::new(&mut out, bytes.len()), bytes);
    out.unwrap()
}
pub fn scan_swar(bytes: &[u8]) -> StructuralIndex {
    scan_scalar(bytes)
}
crate::x86_sse2! {
    pub fn classify16_avx2(bytes: &[u8; 16]) -> Classified16 {
        if has_avx2() { unsafe { avx2::classify16_avx2_inner(bytes) } } else { classify16(bytes) }
    }
}
