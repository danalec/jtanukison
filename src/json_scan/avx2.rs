// SPDX-License-Identifier: Apache-2.0

//! The AVX2 vector path: 64 bytes of input per iteration, one `u64` of output.
//!
//! Uses the 2-`vpshufb` `curlify` classifier (`v | 0x20` + `lteq_0x1f` guard)
//! and `pclmulqdq` for O(1) inclusive prefix-XOR across 64-byte blocks.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{
    BitBlock, Builder, Classified16, CompactIndex, RECT_BRACKET, RECT_COLON, RECT_COMMA,
    RECT_CTRL_WS, RECT_QUOTE, RECT_SPACE, SlimBitmasks, block_with,
};

/// Bytes consumed per iteration: two 32-byte vectors folded into one 64-bit
/// output word.
const BLOCK: usize = 64;

/// Broadcast a 16-entry `pshufb` table into both 128-bit lanes.
#[target_feature(enable = "avx2")]
unsafe fn broadcast(table: &[u8; 16]) -> __m256i {
    // SAFETY: `table` is a `&[u8; 16]`, so the 16-byte load is in bounds by
    // the type; the target feature is this function's contract.
    unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr() as *const __m128i)) }
}

pub(crate) const WS_SHUFTI: [u8; 16] = [
    b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
];

pub(super) const OP_SHUFTI: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0];

/// Broadcast classification tables, built once per scan.
struct Tables {
    ws: __m256i,
    op: __m256i,
    ctrl_limit: __m256i,
    bit20: __m256i,
    quote_ch: __m256i,
    bs_ch: __m256i,
    open_ch: __m256i,
    close_ch: __m256i,
}

impl Tables {
    #[target_feature(enable = "avx2")]
    unsafe fn new() -> Self {
        // SAFETY: called from an `avx2`-enabled function.
        unsafe {
            Self {
                ws: broadcast(&WS_SHUFTI),
                op: broadcast(&OP_SHUFTI),
                ctrl_limit: _mm256_set1_epi8(0x1F),
                bit20: _mm256_set1_epi8(0x20),
                quote_ch: _mm256_set1_epi8(b'"' as i8),
                bs_ch: _mm256_set1_epi8(b'\\' as i8),
                open_ch: _mm256_set1_epi8(b'{' as i8),
                close_ch: _mm256_set1_epi8(b'}' as i8),
            }
        }
    }

    /// The three planes (`structural_raw`, `quote`, `backslash`) for 32 bytes.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for a 32-byte read and AVX2 must be available.
    #[target_feature(enable = "avx2")]
    unsafe fn planes(&self, ptr: *const u8) -> (u32, u32, u32) {
        // SAFETY: caller guarantees 32 bytes readable at `ptr` and AVX2 enabled.
        unsafe {
            let v = _mm256_loadu_si256(ptr as *const __m256i);
            let ws = _mm256_cmpeq_epi8(v, _mm256_shuffle_epi8(self.ws, v));
            let curlified = _mm256_or_si256(v, self.bit20);
            let lteq_1f = _mm256_cmpeq_epi8(_mm256_max_epu8(v, self.ctrl_limit), self.ctrl_limit);
            let op_curl = _mm256_cmpeq_epi8(curlified, _mm256_shuffle_epi8(self.op, v));
            let op = _mm256_andnot_si256(lteq_1f, op_curl);
            let structural = _mm256_or_si256(ws, op);
            let quote = _mm256_cmpeq_epi8(v, self.quote_ch);
            let backslash = _mm256_cmpeq_epi8(v, self.bs_ch);
            (
                _mm256_movemask_epi8(structural) as u32,
                _mm256_movemask_epi8(quote) as u32,
                _mm256_movemask_epi8(backslash) as u32,
            )
        }
    }

    /// Full 32-byte masks for compact Stage-1 indexing:
    /// `(ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii)`.
    #[target_feature(enable = "avx2")]
    unsafe fn full32(&self, ptr: *const u8) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
        // SAFETY: caller guarantees 32 bytes readable at `ptr` and AVX2 enabled.
        unsafe {
            let v = _mm256_loadu_si256(ptr as *const __m256i);
            let ws = _mm256_cmpeq_epi8(v, _mm256_shuffle_epi8(self.ws, v));
            let curlified = _mm256_or_si256(v, self.bit20);
            let lteq_1f = _mm256_cmpeq_epi8(_mm256_max_epu8(v, self.ctrl_limit), self.ctrl_limit);
            let op_curl = _mm256_cmpeq_epi8(curlified, _mm256_shuffle_epi8(self.op, v));
            let op = _mm256_andnot_si256(lteq_1f, op_curl);
            let quote = _mm256_cmpeq_epi8(v, self.quote_ch);
            let backslash = _mm256_cmpeq_epi8(v, self.bs_ch);
            let open_raw = _mm256_cmpeq_epi8(curlified, self.open_ch);
            let close_raw = _mm256_cmpeq_epi8(curlified, self.close_ch);
            (
                _mm256_movemask_epi8(ws) as u32,
                _mm256_movemask_epi8(op) as u32,
                _mm256_movemask_epi8(quote) as u32,
                _mm256_movemask_epi8(backslash) as u32,
                _mm256_movemask_epi8(lteq_1f) as u32,
                _mm256_movemask_epi8(open_raw) as u32,
                _mm256_movemask_epi8(close_raw) as u32,
                _mm256_movemask_epi8(v) as u32,
            )
        }
    }
}

/// The 64-byte block, given the three planes of its first and second halves.
#[target_feature(enable = "avx2,pclmulqdq")]
unsafe fn block(lo: (u32, u32, u32), hi: (u32, u32, u32), carry: &mut super::Carry) -> (u64, u64) {
    let structural_raw = lo.0 as u64 | (hi.0 as u64) << 32;
    let quote = lo.1 as u64 | (hi.1 as u64) << 32;
    let backslash = lo.2 as u64 | (hi.2 as u64) << 32;
    // SAFETY: target features established by this function's contract.
    unsafe {
        block_with(structural_raw, quote, backslash, carry, |v| {
            prefix_xor_clmul(v)
        })
    }
}

/// Inclusive prefix-XOR of a 64-bit word via `pclmulqdq`.
#[target_feature(enable = "pclmulqdq")]
#[inline]
pub(crate) unsafe fn prefix_xor_clmul(x: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `pclmulqdq` and `sse2` enabled by `#[target_feature]`.
        #[allow(unused_unsafe)]
        unsafe {
            let a = _mm_cvtsi64_si128(x as i64);
            let ones = _mm_set1_epi64x(-1);
            let r = _mm_clmulepi64_si128(a, ones, 0x00);
            _mm_cvtsi128_si64(r) as u64
        }
    }
    #[cfg(target_arch = "x86")]
    {
        // SAFETY: `pclmulqdq` and `sse2` enabled by `#[target_feature]`.
        #[allow(unused_unsafe)]
        let r = unsafe {
            let a = _mm_set_epi32(0, 0, (x >> 32) as i32, x as i32);
            let ones = _mm_set1_epi32(-1);
            _mm_clmulepi64_si128(a, ones, 0x00)
        };
        let mut out = [0u64; 2];
        // SAFETY: `out` is 16 bytes on the stack.
        unsafe { _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, r) };
        u64::from_le(out[0])
    }
}

#[target_feature(enable = "avx2,pclmulqdq")]
#[inline]
unsafe fn string_masks_avx2(
    quote: u64,
    backslash: u64,
    carry: &mut super::Carry,
) -> (u64, u64, u64) {
    // SAFETY: PCLMULQDQ established by caller.
    super::compact_string_masks(quote, backslash, carry, |v| unsafe { prefix_xor_clmul(v) })
}

#[inline(always)]
unsafe fn write_indices_avx2_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    // SAFETY: caller guarantees >= 64 writable `u32` slots starting at `*tail`.
    unsafe {
        let base_v = _mm256_set1_epi32(idx as i32);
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
            let v4 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);
            let v5 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);
            let v6 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);
            let v7 = bits.trailing_zeros() as i32;
            bits &= bits.wrapping_sub(1);

            let v = _mm256_set_epi32(v7, v6, v5, v4, v3, v2, v1, v0);
            let v = _mm256_add_epi32(base_v, v);
            _mm256_storeu_si256(ptr as *mut __m256i, v);
            ptr = ptr.add(8);
        }
        *tail = next_tail;
    }
}

/// Scan `bytes` with the AVX2 path into [`super::StructuralIndex`].
///
/// # Safety
///
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_avx2(bytes: &[u8]) -> super::StructuralIndex {
    // SAFETY: AVX2 established by caller.
    let tables = unsafe { Tables::new() };
    let mut builder = Builder::new(bytes.len());
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let lo = unsafe { tables.planes(bytes.as_ptr().add(at)) };
        let hi = unsafe { tables.planes(bytes.as_ptr().add(at + 32)) };
        let (structural, quote) = unsafe { block(lo, hi, &mut builder.carry) };
        builder.push_word(structural, quote);
        at += BLOCK;
    }

    while at < bytes.len() {
        builder.step(at, bytes[at]);
        at += 1;
    }
    builder.finish()
}

/// Scan `bytes` with AVX2 + PCLMULQDQ directly into a reusable [`CompactIndex`].
///
/// # Safety
///
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_compact_avx2_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_compact_scalar_into(bytes, out);
        return;
    }
    if crate::detect::bmi2_popcnt() {
        // SAFETY: AVX2 + PCLMULQDQ + BMI1 + POPCNT verified by runtime probes.
        unsafe { scan_compact_avx2_bmi::<true>(bytes, out) };
    } else {
        // SAFETY: AVX2 + PCLMULQDQ established by caller.
        unsafe { scan_compact_avx2_impl::<true>(bytes, out) };
    }
}

/// Profile-specialized AVX2 Stage-1 scan omitting `open_braces` and `close_braces`.
///
/// # Safety
///
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_compact_light_avx2_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_compact_light_scalar_into(bytes, out);
        return;
    }
    if crate::detect::bmi2_popcnt() {
        // SAFETY: AVX2 + PCLMULQDQ + BMI1 + POPCNT verified by runtime probes.
        unsafe { scan_compact_avx2_bmi::<false>(bytes, out) };
    } else {
        // SAFETY: AVX2 + PCLMULQDQ established by caller.
        unsafe { scan_compact_avx2_impl::<false>(bytes, out) };
    }
}

#[target_feature(enable = "avx2,pclmulqdq,bmi1,popcnt")]
unsafe fn scan_compact_avx2_bmi<const WITH_BRACES: bool>(bytes: &[u8], out: &mut CompactIndex) {
    // SAFETY: target features established by wrapper contract.
    unsafe { scan_compact_avx2_impl::<WITH_BRACES>(bytes, out) };
}

#[inline(always)]
unsafe fn scan_compact_avx2_impl<const WITH_BRACES: bool>(bytes: &[u8], out: &mut CompactIndex) {
    if WITH_BRACES {
        out.reset_for_len(bytes.len());
    } else {
        out.reset_light_for_len(bytes.len());
    }
    out.tokens.reserve(bytes.len() + 64);
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    // SAFETY: AVX2 established by caller.
    let tables = unsafe { Tables::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let lo = unsafe { tables.full32(bytes.as_ptr().add(at)) };
        let hi = unsafe { tables.full32(bytes.as_ptr().add(at + 32)) };

        let ws = lo.0 as u64 | (hi.0 as u64) << 32;
        let op = lo.1 as u64 | (hi.1 as u64) << 32;
        let quote = lo.2 as u64 | (hi.2 as u64) << 32;
        let backslash = lo.3 as u64 | (hi.3 as u64) << 32;
        let lteq_1f = lo.4 as u64 | (hi.4 as u64) << 32;
        non_ascii_acc |= lo.7 as u64 | (hi.7 as u64) << 32;

        // SAFETY: PCLMULQDQ established by caller.
        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, |v| unsafe {
                prefix_xor_clmul(v)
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
            let open_raw = lo.5 as u64 | (hi.5 as u64) << 32;
            let close_raw = lo.6 as u64 | (hi.6 as u64) << 32;
            let open_b = open_raw & !in_string;
            let close_b = close_raw & !in_string;
            out.push_word_masks(toggle, str_bs, ctrl, open_b, close_b);
        } else {
            out.push_light_word_masks(toggle, str_bs, ctrl);
        }
        // SAFETY: AVX2 established by caller and `tokens` pre-reserved `bytes.len() + 64`.
        unsafe {
            write_indices_avx2_ptr(&mut tok_tail, at as u32, tokens_mask);
        }

        at += BLOCK;
    }

    // SAFETY: `tok_tail` wrote within pre-reserved capacity.
    unsafe { out.tokens.set_len(tok_tail.offset_from(tok_base) as usize) };

    if non_ascii_acc != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_compact_tail_mode(bytes, at, &mut carry, &mut prev_scalar, out, WITH_BRACES);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Bitmask-only AVX2 Stage-1 scan into [`super::CompactBitmasks`] with zero `u32`
/// token index extraction.
///
/// # Safety
///
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_bitmasks_avx2_into(bytes: &[u8], out: &mut super::CompactBitmasks) {
    if bytes.len() < 64 {
        super::scan_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    // SAFETY: AVX2 established by caller.
    let tables = unsafe { Tables::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let lo = unsafe { tables.full32(bytes.as_ptr().add(at)) };
        let hi = unsafe { tables.full32(bytes.as_ptr().add(at + 32)) };

        let ws = lo.0 as u64 | (hi.0 as u64) << 32;
        let op = lo.1 as u64 | (hi.1 as u64) << 32;
        let quote = lo.2 as u64 | (hi.2 as u64) << 32;
        let backslash = lo.3 as u64 | (hi.3 as u64) << 32;
        let lteq_1f = lo.4 as u64 | (hi.4 as u64) << 32;
        let open_raw = lo.5 as u64 | (hi.5 as u64) << 32;
        let close_raw = lo.6 as u64 | (hi.6 as u64) << 32;
        non_ascii_acc |= lo.7 as u64 | (hi.7 as u64) << 32;

        // SAFETY: PCLMULQDQ established by caller.
        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, |v| unsafe {
                prefix_xor_clmul(v)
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

    if non_ascii_acc != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Token-only AVX2 + PCLMULQDQ Stage-1 scan into `out.tokens` without bitmask stores.
///
/// # Safety
///
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_tokens_only_avx2_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_tokens_only_scalar_into(bytes, out);
        return;
    }
    if crate::detect::bmi2_popcnt() {
        // SAFETY: AVX2 + PCLMULQDQ + BMI1 + POPCNT verified by runtime probes.
        unsafe { scan_tokens_only_avx2_bmi(bytes, out) };
    } else {
        // SAFETY: AVX2 + PCLMULQDQ established by caller.
        unsafe { scan_tokens_only_avx2_impl(bytes, out) };
    }
}

#[target_feature(enable = "avx2,pclmulqdq,bmi1,popcnt")]
unsafe fn scan_tokens_only_avx2_bmi(bytes: &[u8], out: &mut CompactIndex) {
    unsafe { scan_tokens_only_avx2_impl(bytes, out) };
}

#[inline(always)]
unsafe fn scan_tokens_only_avx2_impl(bytes: &[u8], out: &mut CompactIndex) {
    out.reset_tokens_only_for_len(bytes.len());
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    // SAFETY: AVX2 established by caller.
    let tables = unsafe { Tables::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let lo = unsafe { tables.full32(bytes.as_ptr().add(at)) };
        let hi = unsafe { tables.full32(bytes.as_ptr().add(at + 32)) };

        let ws = lo.0 as u64 | (hi.0 as u64) << 32;
        let op = lo.1 as u64 | (hi.1 as u64) << 32;
        let quote = lo.2 as u64 | (hi.2 as u64) << 32;
        let backslash = lo.3 as u64 | (hi.3 as u64) << 32;
        let lteq_1f = lo.4 as u64 | (hi.4 as u64) << 32;

        // SAFETY: AVX2 + PCLMULQDQ established by caller.
        let (toggle, in_string, str_body) =
            unsafe { string_masks_avx2(quote, backslash, &mut carry) };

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
        // SAFETY: AVX2 established by caller and `tokens` pre-reserved `bytes.len() + 66`.
        unsafe { write_indices_avx2_ptr(&mut tok_tail, at as u32, tokens_mask) };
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

/// Slim interleaved bitmask AVX2 + PCLMULQDQ Stage-1 scan into [`SlimBitmasks`].
///
/// # Safety
///
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_slim_bitmasks_avx2_into(bytes: &[u8], out: &mut SlimBitmasks) {
    if bytes.len() < 64 {
        super::scan_slim_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    // SAFETY: AVX2 established by caller.
    let tables = unsafe { Tables::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let lo = unsafe { tables.full32(bytes.as_ptr().add(at)) };
        let hi = unsafe { tables.full32(bytes.as_ptr().add(at + 32)) };

        let ws = lo.0 as u64 | (hi.0 as u64) << 32;
        let op = lo.1 as u64 | (hi.1 as u64) << 32;
        let quote = lo.2 as u64 | (hi.2 as u64) << 32;
        let backslash = lo.3 as u64 | (hi.3 as u64) << 32;
        let lteq_1f = lo.4 as u64 | (hi.4 as u64) << 32;
        let open_raw = lo.5 as u64 | (hi.5 as u64) << 32;
        let close_raw = lo.6 as u64 | (hi.6 as u64) << 32;

        // SAFETY: AVX2 + PCLMULQDQ established by caller.
        let (toggle, in_string, str_body) =
            unsafe { string_masks_avx2(quote, backslash, &mut carry) };

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens = (op | (scalar & !follows)) & !string_tail;

        ctrl_acc |= lteq_1f & str_body;
        bs_acc |= backslash & str_body;
        let open = open_raw & !in_string;
        let close = close_raw & !in_string;
        out.blocks.push(BitBlock {
            tokens,
            open,
            close,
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

/// The vector counterpart of [`super::classify16`].
///
/// # Safety
///
/// Requires AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn classify16_avx2_inner(bytes: &[u8; 16]) -> Classified16 {
    // SAFETY: `bytes` is `&[u8; 16]`, so the 16-byte load is in bounds by the
    // type. The target feature is this function's contract.
    unsafe {
        let v = _mm_loadu_si128(bytes.as_ptr() as *const __m128i);
        let lo = _mm_and_si128(v, _mm_set1_epi8(0x0F));
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(0x0F));

        let ws = _mm_or_si128(rect128(&RECT_SPACE, lo, hi), rect128(&RECT_CTRL_WS, lo, hi));
        let punct = _mm_or_si128(
            _mm_or_si128(rect128(&RECT_COMMA, lo, hi), rect128(&RECT_COLON, lo, hi)),
            rect128(&RECT_BRACKET, lo, hi),
        );
        let structural = _mm_or_si128(ws, punct);
        let quote = rect128(&RECT_QUOTE, lo, hi);
        let backslash = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8));

        let mb = _mm_movemask_epi8(backslash) as u32 & 0xFFFF;
        let mw = _mm_movemask_epi8(ws) as u32 & 0xFFFF;

        let code_bytes = _mm_or_si128(
            _mm_or_si128(
                _mm_and_si128(structural, _mm_set1_epi8(1)),
                _mm_and_si128(quote, _mm_set1_epi8(2)),
            ),
            _mm_and_si128(backslash, _mm_set1_epi8(3)),
        );
        let folded = _mm_maddubs_epi16(code_bytes, _mm_set1_epi32(0x0401_0401));
        let packed = _mm_madd_epi16(folded, _mm_set1_epi32(0x0010_0001));
        let compact = _mm_shuffle_epi8(
            packed,
            _mm_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        );

        Classified16 {
            code: _mm_cvtsi128_si32(compact) as u32,
            whitespace: mw as u16,
            backslash: mb as u16,
        }
    }
}

/// One 128-bit rectangle: the SSE2 half of [`rect`].
#[inline(always)]
unsafe fn rect128(table: &([u8; 16], [u8; 16]), lo: __m128i, hi: __m128i) -> __m128i {
    // SAFETY: `table` is a pair of 16-byte arrays, so both loads are in
    // bounds by their types, and `lo`/`hi` are masked to `0x0F`.
    unsafe {
        let a = _mm_loadu_si128(table.0.as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(table.1.as_ptr() as *const __m128i);
        _mm_and_si128(_mm_shuffle_epi8(a, lo), _mm_shuffle_epi8(b, hi))
    }
}
