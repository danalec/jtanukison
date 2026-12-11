// SPDX-License-Identifier: Apache-2.0

//! The SSE4.2 / SSSE3 vector path: four 16-byte loads folded into 64-byte blocks.
//!
//! Covers x86 / x86_64 CPUs without AVX2 (including Westmere-class hardware
//! with or without `pclmulqdq`). Uses the same `curlify` classifier as `avx2`.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::avx2::{OP_SHUFTI, WS_SHUFTI, prefix_xor_clmul};
use super::{BitBlock, Builder, CompactIndex, SlimBitmasks, block_with};

const BLOCK: usize = 64;

struct Tables128 {
    ws: __m128i,
    op: __m128i,
    ctrl_limit: __m128i,
    bit20: __m128i,
    quote_ch: __m128i,
    bs_ch: __m128i,
    open_ch: __m128i,
    close_ch: __m128i,
}

impl Tables128 {
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    unsafe fn new() -> Self {
        // SAFETY: called from an `ssse3,sse4.1,sse4.2`-enabled function and tables are 16 bytes.
        unsafe {
            Self {
                ws: _mm_loadu_si128(WS_SHUFTI.as_ptr() as *const __m128i),
                op: _mm_loadu_si128(OP_SHUFTI.as_ptr() as *const __m128i),
                ctrl_limit: _mm_set1_epi8(0x1F),
                bit20: _mm_set1_epi8(0x20),
                quote_ch: _mm_set1_epi8(b'"' as i8),
                bs_ch: _mm_set1_epi8(b'\\' as i8),
                open_ch: _mm_set1_epi8(b'{' as i8),
                close_ch: _mm_set1_epi8(b'}' as i8),
            }
        }
    }

    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    #[inline]
    unsafe fn planes16(&self, ptr: *const u8) -> (u16, u16, u16) {
        // SAFETY: caller guarantees 16 readable bytes at `ptr` and SSE4.2 enabled.
        unsafe {
            let v = _mm_loadu_si128(ptr as *const __m128i);
            let ws = _mm_cmpeq_epi8(v, _mm_shuffle_epi8(self.ws, v));
            let curlified = _mm_or_si128(v, self.bit20);
            let lteq_1f = _mm_cmpeq_epi8(_mm_max_epu8(v, self.ctrl_limit), self.ctrl_limit);
            let op_curl = _mm_cmpeq_epi8(curlified, _mm_shuffle_epi8(self.op, v));
            let op = _mm_andnot_si128(lteq_1f, op_curl);
            let structural = _mm_or_si128(ws, op);
            let quote = _mm_cmpeq_epi8(v, self.quote_ch);
            let backslash = _mm_cmpeq_epi8(v, self.bs_ch);
            (
                _mm_movemask_epi8(structural) as u16,
                _mm_movemask_epi8(quote) as u16,
                _mm_movemask_epi8(backslash) as u16,
            )
        }
    }

    /// `(ws, op, quote, backslash, lteq_1f, open_raw, close_raw, raw_vec)`.
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    #[inline]
    unsafe fn full16(&self, ptr: *const u8) -> (u16, u16, u16, u16, u16, u16, u16, __m128i) {
        // SAFETY: caller guarantees 16 readable bytes at `ptr` and SSE4.2 enabled.
        unsafe {
            let v = _mm_loadu_si128(ptr as *const __m128i);
            let ws = _mm_cmpeq_epi8(v, _mm_shuffle_epi8(self.ws, v));
            let curlified = _mm_or_si128(v, self.bit20);
            let lteq_1f = _mm_cmpeq_epi8(_mm_max_epu8(v, self.ctrl_limit), self.ctrl_limit);
            let op_curl = _mm_cmpeq_epi8(curlified, _mm_shuffle_epi8(self.op, v));
            let op = _mm_andnot_si128(lteq_1f, op_curl);
            let quote = _mm_cmpeq_epi8(v, self.quote_ch);
            let backslash = _mm_cmpeq_epi8(v, self.bs_ch);
            let open_raw = _mm_cmpeq_epi8(curlified, self.open_ch);
            let close_raw = _mm_cmpeq_epi8(curlified, self.close_ch);
            (
                _mm_movemask_epi8(ws) as u16,
                _mm_movemask_epi8(op) as u16,
                _mm_movemask_epi8(quote) as u16,
                _mm_movemask_epi8(backslash) as u16,
                _mm_movemask_epi8(lteq_1f) as u16,
                _mm_movemask_epi8(open_raw) as u16,
                _mm_movemask_epi8(close_raw) as u16,
                v,
            )
        }
    }
}

#[inline(always)]
fn fold4(w0: u16, w1: u16, w2: u16, w3: u16) -> u64 {
    u64::from(w0) | (u64::from(w1) << 16) | (u64::from(w2) << 32) | (u64::from(w3) << 48)
}

#[inline(always)]
unsafe fn write_indices_sse42_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    // SAFETY: caller guarantees >= 64 writable `u32` slots starting at `*tail`.
    unsafe {
        let base_v = _mm_set1_epi32(idx as i32);
        let mut ptr = *tail;
        let next_tail = ptr.add(cnt);
        while bits != 0 {
            let v0 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);
            let v1 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);
            let v2 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);
            let v3 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);

            let v = _mm_add_epi32(base_v, _mm_set_epi32(v3, v2, v1, v0));
            _mm_storeu_si128(ptr as *mut __m128i, v);
            ptr = ptr.add(4);
        }
        *tail = next_tail;
    }
}

/// Scan `bytes` with the SSE4.2 path into [`super::StructuralIndex`].
///
/// # Safety
///
/// Caller must ensure `crate::detect::sse42_json()` is true.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_sse42(bytes: &[u8]) -> super::StructuralIndex {
    if crate::detect::pclmulqdq() {
        // SAFETY: `pclmulqdq` verified by runtime probe.
        unsafe { scan_sse42_clmul(bytes) }
    } else {
        // SAFETY: SSE4.2 established by caller.
        unsafe { scan_sse42_inner::<false>(bytes) }
    }
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
unsafe fn scan_sse42_clmul(bytes: &[u8]) -> super::StructuralIndex {
    // SAFETY: `pclmulqdq` + SSE4.2 enabled by wrapper contract.
    unsafe { scan_sse42_impl::<true>(bytes) }
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_sse42_inner<const USE_CLMUL: bool>(
    bytes: &[u8],
) -> super::StructuralIndex {
    if USE_CLMUL && crate::detect::pclmulqdq() {
        unsafe { scan_sse42_clmul(bytes) }
    } else {
        unsafe { scan_sse42_impl::<false>(bytes) }
    }
}

#[inline(always)]
unsafe fn scan_sse42_impl<const USE_CLMUL: bool>(bytes: &[u8]) -> super::StructuralIndex {
    // SAFETY: SSE4.2 established by caller.
    let tables = unsafe { Tables128::new() };
    let mut builder = Builder::new(bytes.len());
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        let base = unsafe { bytes.as_ptr().add(at) };
        let p0 = unsafe { tables.planes16(base) };
        let p1 = unsafe { tables.planes16(base.add(16)) };
        let p2 = unsafe { tables.planes16(base.add(32)) };
        let p3 = unsafe { tables.planes16(base.add(48)) };

        let structural_raw = fold4(p0.0, p1.0, p2.0, p3.0);
        let quote = fold4(p0.1, p1.1, p2.1, p3.1);
        let backslash = fold4(p0.2, p1.2, p2.2, p3.2);

        let (structural, quote_mask) =
            block_with(structural_raw, quote, backslash, &mut builder.carry, |v| {
                if USE_CLMUL {
                    // SAFETY: `USE_CLMUL` implies runtime `pclmulqdq`.
                    unsafe { prefix_xor_clmul(v) }
                } else {
                    super::prefix_xor(v)
                }
            });
        builder.push_word(structural, quote_mask);
        at += BLOCK;
    }

    while at < bytes.len() {
        builder.step(at, bytes[at]);
        at += 1;
    }
    builder.finish()
}

/// Scan `bytes` with SSE4.2 directly into a reusable [`CompactIndex`].
///
/// # Safety
///
/// Caller must ensure `crate::detect::sse42_json()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_compact_sse42_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_compact_scalar_into(bytes, out);
        return;
    }
    if crate::detect::pclmulqdq() {
        // SAFETY: features verified by caller + probe.
        unsafe { scan_compact_sse42_clmul::<true>(bytes, out) };
    } else {
        // SAFETY: features verified by caller.
        unsafe { scan_compact_sse42_mode::<true, false>(bytes, out) };
    }
}

/// Profile-specialized SSE4.2 Stage-1 scan omitting `open_braces` and `close_braces`.
///
/// # Safety
///
/// Caller must ensure `crate::detect::sse42_json()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_compact_light_sse42_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_compact_light_scalar_into(bytes, out);
        return;
    }
    if crate::detect::pclmulqdq() {
        // SAFETY: features verified by caller + probe.
        unsafe { scan_compact_sse42_clmul::<false>(bytes, out) };
    } else {
        // SAFETY: features verified by caller.
        unsafe { scan_compact_sse42_mode::<false, false>(bytes, out) };
    }
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
unsafe fn scan_compact_sse42_clmul<const WITH_BRACES: bool>(bytes: &[u8], out: &mut CompactIndex) {
    // SAFETY: `pclmulqdq` + SSE4.2 enabled by wrapper contract.
    unsafe { scan_compact_sse42_impl::<WITH_BRACES, true>(bytes, out) };
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_compact_sse42_mode<const WITH_BRACES: bool, const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut CompactIndex,
) {
    if USE_CLMUL && crate::detect::pclmulqdq() {
        unsafe { scan_compact_sse42_clmul::<WITH_BRACES>(bytes, out) };
    } else {
        unsafe { scan_compact_sse42_impl::<WITH_BRACES, false>(bytes, out) };
    }
}

#[inline(always)]
unsafe fn scan_compact_sse42_impl<const WITH_BRACES: bool, const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut CompactIndex,
) {
    if bytes.len() < 64 {
        if WITH_BRACES {
            super::scan_compact_scalar_into(bytes, out);
        } else {
            super::scan_compact_light_scalar_into(bytes, out);
        }
        return;
    }
    if WITH_BRACES {
        out.reset_for_len(bytes.len());
    } else {
        out.reset_light_for_len(bytes.len());
    }
    out.tokens.reserve(bytes.len() + 64);
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    // SAFETY: SSE4.2 established by caller.
    let tables = unsafe { Tables128::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    #[allow(unused_unsafe)]
    let mut non_ascii_acc = unsafe { _mm_setzero_si128() };
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        let base = unsafe { bytes.as_ptr().add(at) };
        let q0 = unsafe { tables.full16(base) };
        let q1 = unsafe { tables.full16(base.add(16)) };
        let q2 = unsafe { tables.full16(base.add(32)) };
        let q3 = unsafe { tables.full16(base.add(48)) };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);
        #[allow(unused_unsafe)]
        {
            non_ascii_acc = unsafe {
                _mm_or_si128(
                    non_ascii_acc,
                    _mm_or_si128(_mm_or_si128(q0.7, q1.7), _mm_or_si128(q2.7, q3.7)),
                )
            };
        }

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, |v| {
                if USE_CLMUL {
                    // SAFETY: `USE_CLMUL` implies runtime `pclmulqdq`.
                    unsafe { prefix_xor_clmul(v) }
                } else {
                    super::prefix_xor(v)
                }
            });

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        if WITH_BRACES {
            let open_raw = fold4(q0.5, q1.5, q2.5, q3.5);
            let close_raw = fold4(q0.6, q1.6, q2.6, q3.6);
            let open_b = open_raw & !in_string;
            let close_b = close_raw & !in_string;
            out.push_word_masks(toggle, str_bs, ctrl, open_b, close_b);
        } else {
            out.push_light_word_masks(toggle, str_bs, ctrl);
        }

        // SAFETY: SSE4.2 established by caller and `tokens` pre-reserved `bytes.len() + 64`.
        unsafe { write_indices_sse42_ptr(&mut tok_tail, at as u32, tokens_mask) };
        at += BLOCK;
    }

    // SAFETY: `tok_tail` wrote within pre-reserved capacity.
    unsafe { out.tokens.set_len(tok_tail.offset_from(tok_base) as usize) };

    #[allow(unused_unsafe)]
    if unsafe { _mm_movemask_epi8(non_ascii_acc) } != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_compact_tail_mode(bytes, at, &mut carry, &mut prev_scalar, out, WITH_BRACES);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Bitmask-only SSE4.2 Stage-1 scan into [`super::CompactBitmasks`] with zero `u32`
/// token index extraction.
///
/// # Safety
///
/// Caller must ensure `crate::detect::sse42_json()` is true.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_bitmasks_sse42_into(bytes: &[u8], out: &mut super::CompactBitmasks) {
    if bytes.len() < 64 {
        super::scan_bitmasks_scalar_into(bytes, out);
        return;
    }
    if crate::detect::pclmulqdq() {
        // SAFETY: features verified by caller + probe.
        unsafe { scan_bitmasks_sse42_clmul(bytes, out) };
    } else {
        // SAFETY: features verified by caller.
        unsafe { scan_bitmasks_sse42_mode::<false>(bytes, out) };
    }
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
unsafe fn scan_bitmasks_sse42_clmul(bytes: &[u8], out: &mut super::CompactBitmasks) {
    unsafe { scan_bitmasks_sse42_impl::<true>(bytes, out) };
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_bitmasks_sse42_mode<const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut super::CompactBitmasks,
) {
    if USE_CLMUL && crate::detect::pclmulqdq() {
        unsafe { scan_bitmasks_sse42_clmul(bytes, out) };
    } else {
        unsafe { scan_bitmasks_sse42_impl::<false>(bytes, out) };
    }
}

#[inline(always)]
unsafe fn scan_bitmasks_sse42_impl<const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut super::CompactBitmasks,
) {
    if bytes.len() < 64 {
        super::scan_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    // SAFETY: SSE4.2 established by caller.
    let tables = unsafe { Tables128::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    #[allow(unused_unsafe)]
    let mut non_ascii_acc = unsafe { _mm_setzero_si128() };
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        let base = unsafe { bytes.as_ptr().add(at) };
        let q0 = unsafe { tables.full16(base) };
        let q1 = unsafe { tables.full16(base.add(16)) };
        let q2 = unsafe { tables.full16(base.add(32)) };
        let q3 = unsafe { tables.full16(base.add(48)) };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);
        let open_raw = fold4(q0.5, q1.5, q2.5, q3.5);
        let close_raw = fold4(q0.6, q1.6, q2.6, q3.6);
        #[allow(unused_unsafe)]
        {
            non_ascii_acc = unsafe {
                _mm_or_si128(
                    non_ascii_acc,
                    _mm_or_si128(_mm_or_si128(q0.7, q1.7), _mm_or_si128(q2.7, q3.7)),
                )
            };
        }

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, |v| {
                if USE_CLMUL {
                    // SAFETY: `USE_CLMUL` implies runtime `pclmulqdq`.
                    unsafe { prefix_xor_clmul(v) }
                } else {
                    super::prefix_xor(v)
                }
            });

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        let open_b = open_raw & !in_string;
        let close_b = close_raw & !in_string;

        out.push_word_masks(tokens_mask, toggle, str_bs, ctrl, open_b, close_b);
        at += BLOCK;
    }

    #[allow(unused_unsafe)]
    if unsafe { _mm_movemask_epi8(non_ascii_acc) } != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Token-only SSE4.2 Stage-1 scan into `out.tokens` without bitmask vector stores.
///
/// # Safety
///
/// Caller must ensure `crate::detect::sse42_json()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_tokens_only_sse42_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_tokens_only_scalar_into(bytes, out);
        return;
    }
    if crate::detect::pclmulqdq() {
        // SAFETY: features verified by caller + probe.
        unsafe { scan_tokens_only_sse42_clmul(bytes, out) };
    } else {
        // SAFETY: features verified by caller.
        unsafe { scan_tokens_only_sse42_mode::<false>(bytes, out) };
    }
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
unsafe fn scan_tokens_only_sse42_clmul(bytes: &[u8], out: &mut CompactIndex) {
    unsafe { scan_tokens_only_sse42_impl::<true>(bytes, out) };
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_tokens_only_sse42_mode<const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut CompactIndex,
) {
    if USE_CLMUL && crate::detect::pclmulqdq() {
        unsafe { scan_tokens_only_sse42_clmul(bytes, out) };
    } else {
        unsafe { scan_tokens_only_sse42_impl::<false>(bytes, out) };
    }
}

#[inline(always)]
unsafe fn scan_tokens_only_sse42_impl<const USE_CLMUL: bool>(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_tokens_only_scalar_into(bytes, out);
        return;
    }
    out.reset_tokens_only_for_len(bytes.len());
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    // SAFETY: SSE4.2 established by caller.
    let tables = unsafe { Tables128::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        let base = unsafe { bytes.as_ptr().add(at) };
        let q0 = unsafe { tables.full16(base) };
        let q1 = unsafe { tables.full16(base.add(16)) };
        let q2 = unsafe { tables.full16(base.add(32)) };
        let q3 = unsafe { tables.full16(base.add(48)) };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, |v| {
                if USE_CLMUL {
                    // SAFETY: `USE_CLMUL` implies runtime `pclmulqdq`.
                    unsafe { prefix_xor_clmul(v) }
                } else {
                    super::prefix_xor(v)
                }
            });

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        ctrl_acc |= lteq_1f & str_body;
        let str_bs = backslash & str_body;
        if str_bs != 0 {
            bs_acc |= str_bs;
            out.push_bs_positions(at as u32, str_bs);
        }
        // SAFETY: SSE4.2 established by caller and `tokens` pre-reserved `bytes.len() + 66`.
        unsafe { write_indices_sse42_ptr(&mut tok_tail, at as u32, tokens_mask) };
        at += BLOCK;
    }

    // SAFETY: `tok_tail` wrote within pre-reserved capacity.
    unsafe { out.tokens.set_len(tok_tail.offset_from(tok_base) as usize) };

    out.has_backslash = bs_acc != 0;
    out.has_ctrl_error = ctrl_acc != 0;

    if at < bytes.len() {
        super::finish_tokens_only_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
        out.finish_bs_sentinel();
        out.write_token_sentinel(bytes.len() as u32);
    }
}

/// Slim interleaved bitmask SSE4.2 Stage-1 scan into [`SlimBitmasks`].
///
/// # Safety
///
/// Caller must ensure `crate::detect::sse42_json()` is true.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_slim_bitmasks_sse42_into(bytes: &[u8], out: &mut SlimBitmasks) {
    if bytes.len() < 64 {
        super::scan_slim_bitmasks_scalar_into(bytes, out);
        return;
    }
    if crate::detect::pclmulqdq() {
        // SAFETY: features verified by caller + probe.
        unsafe { scan_slim_bitmasks_sse42_clmul(bytes, out) };
    } else {
        // SAFETY: features verified by caller.
        unsafe { scan_slim_bitmasks_sse42_mode::<false>(bytes, out) };
    }
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
unsafe fn scan_slim_bitmasks_sse42_clmul(bytes: &[u8], out: &mut SlimBitmasks) {
    unsafe { scan_slim_bitmasks_sse42_impl::<true>(bytes, out) };
}

#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_slim_bitmasks_sse42_mode<const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut SlimBitmasks,
) {
    if USE_CLMUL && crate::detect::pclmulqdq() {
        unsafe { scan_slim_bitmasks_sse42_clmul(bytes, out) };
    } else {
        unsafe { scan_slim_bitmasks_sse42_impl::<false>(bytes, out) };
    }
}

#[inline(always)]
unsafe fn scan_slim_bitmasks_sse42_impl<const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut SlimBitmasks,
) {
    if bytes.len() < 64 {
        super::scan_slim_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    // SAFETY: SSE4.2 established by caller.
    let tables = unsafe { Tables128::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        let base = unsafe { bytes.as_ptr().add(at) };
        let q0 = unsafe { tables.full16(base) };
        let q1 = unsafe { tables.full16(base.add(16)) };
        let q2 = unsafe { tables.full16(base.add(32)) };
        let q3 = unsafe { tables.full16(base.add(48)) };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);
        let open_raw = fold4(q0.5, q1.5, q2.5, q3.5);
        let close_raw = fold4(q0.6, q1.6, q2.6, q3.6);

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, |v| {
                if USE_CLMUL {
                    // SAFETY: `USE_CLMUL` implies runtime `pclmulqdq`.
                    unsafe { prefix_xor_clmul(v) }
                } else {
                    super::prefix_xor(v)
                }
            });

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens = (op | (scalar & !follows)) & !string_tail;

        ctrl_acc |= lteq_1f & str_body;
        bs_acc |= backslash & str_body;
        out.blocks.push(BitBlock {
            tokens,
            open: open_raw & !in_string,
            close: close_raw & !in_string,
        });
        at += BLOCK;
    }

    out.has_backslash = bs_acc != 0;
    out.has_ctrl_error = ctrl_acc != 0;

    if at < bytes.len() {
        super::finish_slim_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}
