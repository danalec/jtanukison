// SPDX-License-Identifier: Apache-2.0

//! AVX-512 (VBMI2 + BW + VL + PCLMULQDQ) Stage-1 JSON scanner.
//!
//! Processes 64 bytes per vector (`__m512i`), 128 bytes per unrolled step,
//! using the 2-`vpshufb` `curlify` classifier and hardware byte-compression
//! (`_mm512_maskz_compress_epi8`) to emit compact `u32` pseudo-structural
//! token offsets directly without a scalar bit-extraction loop.

use core::arch::x86_64::*;

use super::{BitBlock, Builder, CompactBitmasks, CompactIndex, SlimBitmasks, StructuralIndex};

const STEP: usize = 128;
const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;

#[inline(always)]
unsafe fn clmul_512(x: u64) -> u64 {
    // SAFETY: caller holds `pclmulqdq` and `sse2`/`avx512`.
    unsafe {
        let a = _mm_cvtsi64_si128(x as i64);
        let ones = _mm_set1_epi64x(-1);
        let r = _mm_clmulepi64_si128(a, ones, 0x00);
        _mm_cvtsi128_si64(r) as u64
    }
}

#[inline(always)]
unsafe fn string_masks_512(
    quote: u64,
    backslash: u64,
    carry: &mut super::Carry,
) -> (u64, u64, u64) {
    let first_is_escaped = u64::from(carry.run && carry.parity);
    let escaped = if backslash == 0 {
        carry.run = false;
        carry.parity = false;
        first_is_escaped & quote
    } else {
        let potential_escape = backslash & !first_is_escaped;
        let maybe_escaped_and_odd = (potential_escape << 1) | ODD_BITS;
        let escape_and_terminal = maybe_escaped_and_odd.wrapping_sub(potential_escape) ^ ODD_BITS;
        let escaped_all = escape_and_terminal ^ (backslash | first_is_escaped);
        let escape = escape_and_terminal & backslash;
        carry.run = (backslash >> 63) == 1;
        carry.parity = (escape >> 63) == 1;
        escaped_all & quote
    };
    let toggle = quote & !escaped;
    // SAFETY: target features established by caller.
    let in_string = unsafe { clmul_512(toggle) } ^ 0u64.wrapping_sub(u64::from(carry.in_string));
    carry.in_string = (in_string >> 63) == 1;
    let str_body = in_string & !toggle;
    (toggle, in_string, str_body)
}

#[inline(always)]
unsafe fn lane_offsets_512() -> __m512i {
    // SAFETY: caller holds `avx512f`.
    unsafe {
        _mm512_set_epi32(
            0x3f3e3d3c, 0x3b3a3938, 0x37363534, 0x33323130, 0x2f2e2d2c, 0x2b2a2928, 0x27262524,
            0x23222120, 0x1f1e1d1c, 0x1b1a1918, 0x17161514, 0x13121110, 0x0f0e0d0c, 0x0b0a0908,
            0x07060504, 0x03020100,
        )
    }
}

#[inline(always)]
unsafe fn broadcast128(v: __m128i) -> __m512i {
    // SAFETY: caller holds `avx512f`.
    unsafe { _mm512_broadcast_i32x4(v) }
}

struct Tables512 {
    ws: __m512i,
    op: __m512i,
    ctrl_limit: __m512i,
    bit20: __m512i,
    quote_ch: __m512i,
    bs_ch: __m512i,
    open_ch: __m512i,
    close_ch: __m512i,
}

impl Tables512 {
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn new() -> Self {
        // SAFETY: target features are established by this function's contract.
        unsafe {
            let ws128 = _mm_setr_epi8(
                b' ' as i8,
                100,
                100,
                100,
                17,
                100,
                113,
                2,
                100,
                b'\t' as i8,
                b'\n' as i8,
                112,
                100,
                b'\r' as i8,
                100,
                100,
            );
            let op128 = _mm_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':' as i8, b'{' as i8, b',' as i8, b'}' as i8, 0, 0,
            );
            Self {
                ws: broadcast128(ws128),
                op: broadcast128(op128),
                ctrl_limit: _mm512_set1_epi8(0x1F),
                bit20: _mm512_set1_epi8(0x20),
                quote_ch: _mm512_set1_epi8(b'"' as i8),
                bs_ch: _mm512_set1_epi8(b'\\' as i8),
                open_ch: _mm512_set1_epi8(b'{' as i8),
                close_ch: _mm512_set1_epi8(b'}' as i8),
            }
        }
    }

    /// Classify 64 bytes into `(structural_raw, quote, backslash)` masks for `scan_avx512`.
    #[inline(always)]
    unsafe fn classify64_planes(&self, ptr: *const u8) -> (u64, u64, u64) {
        // SAFETY: `ptr` is valid for a 64-byte unaligned load and AVX-512BW/F are enabled.
        unsafe {
            let v = _mm512_loadu_si512(ptr as *const __m512i);
            let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(self.ws, v));
            let curlified = _mm512_or_si512(v, self.bit20);
            let lteq_1f = _mm512_cmple_epu8_mask(v, self.ctrl_limit);
            let op_curl = _mm512_cmpeq_epi8_mask(curlified, _mm512_shuffle_epi8(self.op, v));
            let op = op_curl & !lteq_1f;
            let quote = _mm512_cmpeq_epi8_mask(v, self.quote_ch);
            let backslash = _mm512_cmpeq_epi8_mask(v, self.bs_ch);
            (ws | op, quote, backslash)
        }
    }

    /// Classify 64 bytes for light compact indexing (`scan_compact_light_avx512_into`):
    /// omits `open_raw` and `close_raw`.
    #[inline(always)]
    unsafe fn classify64_light(&self, ptr: *const u8) -> (u64, u64, u64, u64, u64, u64) {
        // SAFETY: `ptr` is valid for a 64-byte unaligned load and AVX-512BW/F are enabled.
        unsafe {
            let v = _mm512_loadu_si512(ptr as *const __m512i);
            let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(self.ws, v));
            let curlified = _mm512_or_si512(v, self.bit20);
            let lteq_1f = _mm512_cmple_epu8_mask(v, self.ctrl_limit);
            let op_curl = _mm512_cmpeq_epi8_mask(curlified, _mm512_shuffle_epi8(self.op, v));
            let op = op_curl & !lteq_1f;
            let quote = _mm512_cmpeq_epi8_mask(v, self.quote_ch);
            let backslash = _mm512_cmpeq_epi8_mask(v, self.bs_ch);
            let non_ascii = _mm512_movepi8_mask(v);
            (ws, op, quote, backslash, lteq_1f, non_ascii)
        }
    }
    /// returns `(ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii)`.
    #[inline(always)]
    unsafe fn classify64_full(&self, ptr: *const u8) -> (u64, u64, u64, u64, u64, u64, u64, u64) {
        // SAFETY: `ptr` is valid for a 64-byte unaligned load and AVX-512BW/F are enabled.
        unsafe {
            let v = _mm512_loadu_si512(ptr as *const __m512i);
            let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(self.ws, v));
            let curlified = _mm512_or_si512(v, self.bit20);
            let lteq_1f = _mm512_cmple_epu8_mask(v, self.ctrl_limit);
            let op_curl = _mm512_cmpeq_epi8_mask(curlified, _mm512_shuffle_epi8(self.op, v));
            let op = op_curl & !lteq_1f;
            let quote = _mm512_cmpeq_epi8_mask(v, self.quote_ch);
            let backslash = _mm512_cmpeq_epi8_mask(v, self.bs_ch);
            let open_raw = _mm512_cmpeq_epi8_mask(curlified, self.open_ch);
            let close_raw = _mm512_cmpeq_epi8_mask(curlified, self.close_ch);
            let non_ascii = _mm512_movepi8_mask(v);
            (
                ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii,
            )
        }
    }
}

#[inline(always)]
unsafe fn write_indices_avx512_ptr(
    tail: &mut *mut u32,
    idx: u32,
    bits: u64,
    lane_offsets: __m512i,
) {
    if bits == 0 {
        return;
    }
    let count = bits.count_ones() as usize;
    // SAFETY: caller guarantees at least 64 writable `u32` slots starting at `*tail`.
    unsafe {
        let dst = *tail;
        let compressed = _mm512_maskz_compress_epi8(bits, lane_offsets);
        let start_index = _mm512_set1_epi32(idx as i32);

        let t0 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(compressed));
        _mm512_storeu_si512(dst as *mut __m512i, _mm512_add_epi32(t0, start_index));

        if count > 16 {
            let t1 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(compressed, 1));
            _mm512_storeu_si512(
                dst.add(16) as *mut __m512i,
                _mm512_add_epi32(t1, start_index),
            );
            if count > 32 {
                let t2 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(compressed, 2));
                _mm512_storeu_si512(
                    dst.add(32) as *mut __m512i,
                    _mm512_add_epi32(t2, start_index),
                );
                if count > 48 {
                    let t3 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(compressed, 3));
                    _mm512_storeu_si512(
                        dst.add(48) as *mut __m512i,
                        _mm512_add_epi32(t3, start_index),
                    );
                }
            }
        }
        *tail = dst.add(count);
    }
}

/// Write all set bit positions `(idx + bit)` in `bits` into `out` using
/// `_mm512_maskz_compress_epi8` + `_mm512_cvtepu8_epi32`.
///
/// Caller must ensure `out.capacity() - out.len() >= 64`.
/// Avoids `_mm512_mask_compressstoreu_epi8`, which is slow on AMD Zen 4.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,popcnt,bmi1,bmi2,lzcnt")]
#[inline]
#[allow(dead_code)]
pub(crate) unsafe fn write_indices_avx512(out: &mut alloc::vec::Vec<u32>, idx: u32, bits: u64) {
    if bits == 0 {
        return;
    }
    debug_assert!(out.capacity() - out.len() >= 64);
    let len = out.len();
    // SAFETY: caller guarantees `out.capacity() - len >= 64`.
    unsafe {
        let mut tail = out.as_mut_ptr().add(len);
        write_indices_avx512_ptr(&mut tail, idx, bits, lane_offsets_512());
        out.set_len(tail.offset_from(out.as_ptr()) as usize);
    }
}

/// Scan `bytes` with AVX-512 + PCLMULQDQ into a [`StructuralIndex`].
///
/// # Safety
///
/// Caller must ensure `super::has_avx512_json()` is true.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq")]
pub unsafe fn scan_avx512(bytes: &[u8]) -> StructuralIndex {
    // SAFETY: target features are established by this function's contract.
    let tables = unsafe { Tables512::new() };
    let mut builder = Builder::new(bytes.len());
    let mut at = 0usize;

    while at + STEP <= bytes.len() {
        // SAFETY: `at + 128 <= bytes.len()`.
        unsafe {
            let (s0, q0, b0) = tables.classify64_planes(bytes.as_ptr().add(at));
            let (s1, q1, b1) = tables.classify64_planes(bytes.as_ptr().add(at + 64));
            let (t0, in0, _) = string_masks_512(q0, b0, &mut builder.carry);
            builder.push_word((s0 & !in0) | t0, t0);
            let (t1, in1, _) = string_masks_512(q1, b1, &mut builder.carry);
            builder.push_word((s1 & !in1) | t1, t1);
        }
        at += STEP;
    }

    if at + 64 <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let (s0, q0, b0) = tables.classify64_planes(bytes.as_ptr().add(at));
            let (t0, in0, _) = string_masks_512(q0, b0, &mut builder.carry);
            builder.push_word((s0 & !in0) | t0, t0);
        }
        at += 64;
    }

    while at < bytes.len() {
        builder.step(at, bytes[at]);
        at += 1;
    }
    builder.finish()
}

/// Scan `bytes` with AVX-512 + VBMI2 + PCLMULQDQ directly into a reusable [`CompactIndex`].
///
/// # Safety
///
/// Caller must ensure `super::has_avx512_json()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub unsafe fn scan_compact_avx512_into(bytes: &[u8], out: &mut CompactIndex) {
    // SAFETY: target features and bounds established by caller.
    unsafe { scan_compact_avx512_mode::<true>(bytes, out) };
}

/// Profile-specialized AVX-512 Stage-1 scan omitting `open_braces` and
/// `close_braces` for `Tape`, `FlatArena`, and `Arena`.
///
/// # Safety
///
/// Caller must ensure `super::has_avx512_json()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub unsafe fn scan_compact_light_avx512_into(bytes: &[u8], out: &mut CompactIndex) {
    // SAFETY: target features and bounds established by caller.
    unsafe { scan_compact_avx512_mode::<false>(bytes, out) };
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
unsafe fn scan_compact_avx512_mode<const WITH_BRACES: bool>(bytes: &[u8], out: &mut CompactIndex) {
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

    // SAFETY: target features established by caller.
    let tables = unsafe { Tables512::new() };
    let lane_offsets = unsafe { lane_offsets_512() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_acc: u64 = 0;
    let mut at = 0usize;

    struct RawMasks {
        ws: u64,
        op: u64,
        quote: u64,
        backslash: u64,
        lteq_1f: u64,
        open_raw: u64,
        close_raw: u64,
    }

    struct WordWriters {
        q: *mut u64,
        bs: *mut u64,
        ctrl: *mut u64,
        open: *mut u64,
        close: *mut u64,
        tok_base: *mut u32,
        tok_tail: *mut u32,
        lane_offsets: __m512i,
        word_idx: usize,
        bs_acc: u64,
        ctrl_acc: u64,
    }

    #[inline(always)]
    unsafe fn emit_block<const BRACES: bool>(
        writers: &mut WordWriters,
        at: usize,
        m: RawMasks,
        carry: &mut super::Carry,
        prev_scalar: &mut u64,
    ) {
        let (toggle, in_string, str_body) =
            // SAFETY: target features established by caller.
            unsafe { string_masks_512(m.quote, m.backslash, carry) };

        let scalar = !(m.ws | m.op);
        let nonquote_scalar = scalar & !toggle;
        let follows = nonquote_scalar_shl1(nonquote_scalar, *prev_scalar);
        *prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (m.op | (scalar & !follows)) & !string_tail;

        let ctrl = m.lteq_1f & str_body;
        let str_bs = m.backslash & str_body;

        let wi = writers.word_idx;
        // SAFETY: `reset_for_len` / `reset_light_for_len` reserved `bytes.len().div_ceil(64) > wi`,
        // and `tokens.reserve(bytes.len() + 64)` guarantees room for all token indices.
        unsafe {
            writers.q.add(wi).write(toggle);
            writers.bs.add(wi).write(str_bs);
            writers.ctrl.add(wi).write(ctrl);
            if BRACES {
                let open_b = m.open_raw & !in_string;
                let close_b = m.close_raw & !in_string;
                writers.open.add(wi).write(open_b);
                writers.close.add(wi).write(close_b);
            }
            write_indices_avx512_ptr(
                &mut writers.tok_tail,
                at as u32,
                tokens_mask,
                writers.lane_offsets,
            );
        }
        writers.bs_acc |= str_bs;
        writers.ctrl_acc |= ctrl;
        writers.word_idx = wi + 1;
    }

    #[inline(always)]
    fn nonquote_scalar_shl1(nonquote_scalar: u64, prev: u64) -> u64 {
        (nonquote_scalar << 1) | prev
    }

    let tok_base = out.tokens.as_mut_ptr();
    let mut writers = WordWriters {
        q: out.quote_words.as_mut_ptr(),
        bs: out.string_backslashes.as_mut_ptr(),
        ctrl: out.ctrl_words.as_mut_ptr(),
        open: if WITH_BRACES {
            out.open_braces.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        },
        close: if WITH_BRACES {
            out.close_braces.as_mut_ptr()
        } else {
            core::ptr::null_mut()
        },
        tok_base,
        tok_tail: tok_base,
        lane_offsets,
        word_idx: 0,
        bs_acc: 0,
        ctrl_acc: 0,
    };

    #[inline(always)]
    unsafe fn load_raw<const BRACES: bool>(tables: &Tables512, ptr: *const u8) -> (RawMasks, u64) {
        if BRACES {
            let (ws, op, q, b, l, o, c, na) = unsafe { tables.classify64_full(ptr) };
            (
                RawMasks {
                    ws,
                    op,
                    quote: q,
                    backslash: b,
                    lteq_1f: l,
                    open_raw: o,
                    close_raw: c,
                },
                na,
            )
        } else {
            let (ws, op, q, b, l, na) = unsafe { tables.classify64_light(ptr) };
            (
                RawMasks {
                    ws,
                    op,
                    quote: q,
                    backslash: b,
                    lteq_1f: l,
                    open_raw: 0,
                    close_raw: 0,
                },
                na,
            )
        }
    }

    while at + STEP <= bytes.len() {
        // SAFETY: `at + 128 <= bytes.len()`.
        unsafe {
            let (m0, na0) = load_raw::<WITH_BRACES>(&tables, bytes.as_ptr().add(at));
            let (m1, na1) = load_raw::<WITH_BRACES>(&tables, bytes.as_ptr().add(at + 64));
            non_ascii_acc |= na0 | na1;
            emit_block::<WITH_BRACES>(&mut writers, at, m0, &mut carry, &mut prev_scalar);
            emit_block::<WITH_BRACES>(&mut writers, at + 64, m1, &mut carry, &mut prev_scalar);
        }
        at += STEP;
    }

    if at + 64 <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let (m0, na0) = load_raw::<WITH_BRACES>(&tables, bytes.as_ptr().add(at));
            non_ascii_acc |= na0;
            emit_block::<WITH_BRACES>(&mut writers, at, m0, &mut carry, &mut prev_scalar);
        }
        at += 64;
    }

    let word_idx = writers.word_idx;
    // SAFETY: `word_idx <= bytes.len() / 64 <= reserved capacity`; `tok_tail` is within `out.tokens` capacity.
    unsafe {
        out.tokens
            .set_len(writers.tok_tail.offset_from(writers.tok_base) as usize);
        out.quote_words.set_len(word_idx);
        out.string_backslashes.set_len(word_idx);
        out.ctrl_words.set_len(word_idx);
        if WITH_BRACES {
            out.open_braces.set_len(word_idx);
            out.close_braces.set_len(word_idx);
        }
    }
    out.has_backslash |= writers.bs_acc != 0;
    out.has_ctrl_error |= writers.ctrl_acc != 0;

    if non_ascii_acc != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_compact_tail_mode(bytes, at, &mut carry, &mut prev_scalar, out, WITH_BRACES);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Bitmask-only AVX-512 Stage-1 scan into [`CompactBitmasks`] with zero `u32`
/// index extraction.
///
/// # Safety
///
/// Caller must ensure `super::has_avx512_json()` is true.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq")]
pub unsafe fn scan_bitmasks_avx512_into(bytes: &[u8], out: &mut CompactBitmasks) {
    if bytes.len() < 64 {
        super::scan_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());
    // SAFETY: target features established by caller.
    let tables = unsafe { Tables512::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_acc: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut word_idx = 0usize;
    let mut at = 0usize;

    let tok_ptr = out.tokens_words.as_mut_ptr();
    let q_ptr = out.quote_words.as_mut_ptr();
    let bs_ptr = out.string_backslashes.as_mut_ptr();
    let ctrl_ptr = out.ctrl_words.as_mut_ptr();
    let open_ptr = out.open_braces.as_mut_ptr();
    let close_ptr = out.close_braces.as_mut_ptr();

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn store_bm(
        ptr_off: usize,
        tok_ptr: *mut u64,
        q_ptr: *mut u64,
        bs_ptr: *mut u64,
        ctrl_ptr: *mut u64,
        open_ptr: *mut u64,
        close_ptr: *mut u64,
        raw: (u64, u64, u64, u64, u64, u64, u64),
        carry: &mut super::Carry,
        prev_scalar: &mut u64,
        bs_acc: &mut u64,
        ctrl_acc: &mut u64,
    ) {
        let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw) = raw;
        let (toggle, in_string, str_body) =
            // SAFETY: target features established by caller.
            unsafe { string_masks_512(quote, backslash, carry) };
        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | *prev_scalar;
        *prev_scalar = nonquote_scalar >> 63;
        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;
        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        let open_b = open_raw & !in_string;
        let close_b = close_raw & !in_string;
        *bs_acc |= str_bs;
        *ctrl_acc |= ctrl;
        // SAFETY: `reset_for_len` reserved `bytes.len().div_ceil(64) > ptr_off`.
        unsafe {
            tok_ptr.add(ptr_off).write(tokens_mask);
            q_ptr.add(ptr_off).write(toggle);
            bs_ptr.add(ptr_off).write(str_bs);
            ctrl_ptr.add(ptr_off).write(ctrl);
            open_ptr.add(ptr_off).write(open_b);
            close_ptr.add(ptr_off).write(close_b);
        }
    }

    while at + STEP <= bytes.len() {
        // SAFETY: `at + 128 <= bytes.len()`.
        unsafe {
            let (ws0, op0, q0, b0, l0, o0, c0, na0) =
                tables.classify64_full(bytes.as_ptr().add(at));
            let (ws1, op1, q1, b1, l1, o1, c1, na1) =
                tables.classify64_full(bytes.as_ptr().add(at + 64));
            non_ascii_acc |= na0 | na1;
            store_bm(
                word_idx,
                tok_ptr,
                q_ptr,
                bs_ptr,
                ctrl_ptr,
                open_ptr,
                close_ptr,
                (ws0, op0, q0, b0, l0, o0, c0),
                &mut carry,
                &mut prev_scalar,
                &mut bs_acc,
                &mut ctrl_acc,
            );
            store_bm(
                word_idx + 1,
                tok_ptr,
                q_ptr,
                bs_ptr,
                ctrl_ptr,
                open_ptr,
                close_ptr,
                (ws1, op1, q1, b1, l1, o1, c1),
                &mut carry,
                &mut prev_scalar,
                &mut bs_acc,
                &mut ctrl_acc,
            );
        }
        word_idx += 2;
        at += STEP;
    }

    if at + 64 <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let (ws0, op0, q0, b0, l0, o0, c0, na0) =
                tables.classify64_full(bytes.as_ptr().add(at));
            non_ascii_acc |= na0;
            store_bm(
                word_idx,
                tok_ptr,
                q_ptr,
                bs_ptr,
                ctrl_ptr,
                open_ptr,
                close_ptr,
                (ws0, op0, q0, b0, l0, o0, c0),
                &mut carry,
                &mut prev_scalar,
                &mut bs_acc,
                &mut ctrl_acc,
            );
        }
        word_idx += 1;
        at += 64;
    }

    // SAFETY: `word_idx <= reserved capacity` and all `0..word_idx` written.
    unsafe {
        out.tokens_words.set_len(word_idx);
        out.quote_words.set_len(word_idx);
        out.string_backslashes.set_len(word_idx);
        out.ctrl_words.set_len(word_idx);
        out.open_braces.set_len(word_idx);
        out.close_braces.set_len(word_idx);
    }
    out.has_backslash |= bs_acc != 0;
    out.has_ctrl_error |= ctrl_acc != 0;
    if non_ascii_acc != 0 {
        out.has_non_ascii = true;
    }
    if at < bytes.len() {
        super::finish_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

#[inline(always)]
unsafe fn esc_parity_512(bs: u64, prev_escaped: &mut u64) -> u64 {
    let first_is_escaped = *prev_escaped;
    let potential_escape = bs & !first_is_escaped;
    let maybe_escaped_and_odd = (potential_escape << 1) | ODD_BITS;
    let escape_and_terminal = maybe_escaped_and_odd.wrapping_sub(potential_escape) ^ ODD_BITS;
    let escaped_all = escape_and_terminal ^ (bs | first_is_escaped);
    let escape = escape_and_terminal & bs;
    *prev_escaped = escape >> 63;
    escaped_all
}

#[inline(always)]
unsafe fn clmul_ones_512(x: u64, ones: __m128i) -> u64 {
    // SAFETY: caller holds `pclmulqdq` and `sse2`/`avx512`.
    unsafe {
        let a = _mm_cvtsi64_si128(x as i64);
        let r = _mm_clmulepi64_si128(a, ones, 0x00);
        _mm_cvtsi128_si64(r) as u64
    }
}

/// Token-only AVX-512 Stage-1 scan into `out.tokens` with 1-block pipelining and zero
/// bitmask stores.
///
/// # Safety
///
/// Caller must ensure `super::has_avx512_json()` is true and `bytes.len() <= u32::MAX as usize`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub unsafe fn scan_tokens_only_avx512_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_tokens_only_scalar_into(bytes, out);
        return;
    }
    out.reset_tokens_only_for_len(bytes.len());
    let len = bytes.len();
    let base_ptr = out.tokens.as_mut_ptr();
    let mut tok_tail = base_ptr;
    let mut prev_in_string: u64 = 0;
    let mut prev_escaped: u64 = 0;
    let mut prev_scalar: u64 = 0;
    let mut prev_tokens: u64 = 0;
    let mut prev_idx: u32 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;

    // SAFETY: target features established by caller; bounds checked per loop.
    unsafe {
        let ws_tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(
            b' ' as i8,
            100,
            100,
            100,
            17,
            100,
            113,
            2,
            100,
            b'\t' as i8,
            b'\n' as i8,
            112,
            100,
            b'\r' as i8,
            100,
            100,
        ));
        let op_tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':' as i8, b'{' as i8, b',' as i8, b'}' as i8, 0, 0,
        ));
        let ctrl_limit = _mm512_set1_epi8(0x1F);
        let bit20 = _mm512_set1_epi8(0x20);
        let quote_v = _mm512_set1_epi8(b'"' as i8);
        let bs_v = _mm512_set1_epi8(b'\\' as i8);
        let ones = _mm_set1_epi64x(-1);
        let lane_offsets = lane_offsets_512();

        let src_start = bytes.as_ptr();
        let mut p = src_start;
        let end128 = src_start.add(len & !127);
        let bs_cap = out.bs_positions.capacity();
        let mut bs_base = out.bs_positions.as_mut_ptr();
        let mut bs_tail = bs_base;
        let mut bs_cap_end = if bs_cap >= 128 {
            bs_base.add(bs_cap - 128)
        } else {
            bs_base
        };

        while p < end128 {
            let v0 = _mm512_loadu_si512(p as *const __m512i);
            let v1 = _mm512_loadu_si512(p.add(64) as *const __m512i);

            let ws0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_tbl, v0));
            let c0 = _mm512_or_si512(v0, bit20);
            let l0 = _mm512_cmple_epu8_mask(v0, ctrl_limit);
            let op0 = _mm512_cmpeq_epi8_mask(c0, _mm512_shuffle_epi8(op_tbl, v0)) & !l0;
            let q0 = _mm512_cmpeq_epi8_mask(v0, quote_v);
            let b0 = _mm512_cmpeq_epi8_mask(v0, bs_v);

            let ws1 = _mm512_cmpeq_epi8_mask(v1, _mm512_shuffle_epi8(ws_tbl, v1));
            let c1 = _mm512_or_si512(v1, bit20);
            let l1 = _mm512_cmple_epu8_mask(v1, ctrl_limit);
            let op1 = _mm512_cmpeq_epi8_mask(c1, _mm512_shuffle_epi8(op_tbl, v1)) & !l1;
            let q1 = _mm512_cmpeq_epi8_mask(v1, quote_v);
            let b1 = _mm512_cmpeq_epi8_mask(v1, bs_v);

            let at_cur = p.offset_from(src_start) as u32;
            write_indices_avx512_ptr(&mut tok_tail, prev_idx, prev_tokens, lane_offsets);

            let (t0, in0, t1, in1) = if (b0 | b1 | prev_escaped) == 0 {
                if (q0 | q1) == 0 {
                    (0u64, prev_in_string, 0u64, prev_in_string)
                } else {
                    let s0 = clmul_ones_512(q0, ones) ^ prev_in_string;
                    let p0_end = ((s0 as i64) >> 63) as u64;
                    let s1 = clmul_ones_512(q1, ones) ^ p0_end;
                    prev_in_string = ((s1 as i64) >> 63) as u64;
                    (q0, s0, q1, s1)
                }
            } else {
                let esc0 = esc_parity_512(b0, &mut prev_escaped);
                let tg0 = q0 & !esc0;
                let s0 = clmul_ones_512(tg0, ones) ^ prev_in_string;
                let p0_end = ((s0 as i64) >> 63) as u64;

                let esc1 = esc_parity_512(b1, &mut prev_escaped);
                let tg1 = q1 & !esc1;
                let s1 = clmul_ones_512(tg1, ones) ^ p0_end;
                prev_in_string = ((s1 as i64) >> 63) as u64;
                let sb0 = b0 & (s0 & !tg0);
                let sb1 = b1 & (s1 & !tg1);
                let sb_any = sb0 | sb1;
                if sb_any != 0 {
                    bs_acc |= sb_any;
                    if bs_tail >= bs_cap_end {
                        let cur_len = bs_tail.offset_from(bs_base) as usize;
                        out.bs_positions.set_len(cur_len);
                        out.reserve_bs_positions(1024);
                        bs_base = out.bs_positions.as_mut_ptr();
                        bs_tail = bs_base.add(cur_len);
                        bs_cap_end = bs_base.add(out.bs_positions.capacity() - 128);
                    }
                    write_indices_avx512_ptr(&mut bs_tail, at_cur, sb0, lane_offsets);
                    write_indices_avx512_ptr(&mut bs_tail, at_cur + 64, sb1, lane_offsets);
                }
                (tg0, s0, tg1, s1)
            };

            ctrl_acc |= (l0 & (in0 & !t0)) | (l1 & (in1 & !t1));

            let sc0 = !(ws0 | op0);
            let nqs0 = sc0 & !t0;
            let f0 = (nqs0 << 1) | prev_scalar;
            let ps0 = nqs0 >> 63;
            let tok0 = (op0 | (sc0 & !f0)) & !(in0 ^ t0);

            let sc1 = !(ws1 | op1);
            let nqs1 = sc1 & !t1;
            let f1 = (nqs1 << 1) | ps0;
            prev_scalar = nqs1 >> 63;
            let tok1 = (op1 | (sc1 & !f1)) & !(in1 ^ t1);

            write_indices_avx512_ptr(&mut tok_tail, at_cur, tok0, lane_offsets);
            prev_tokens = tok1;
            prev_idx = at_cur + 64;
            p = p.add(128);
        }

        if bs_tail != bs_base {
            out.bs_positions
                .set_len(bs_tail.offset_from(bs_base) as usize);
        }

        let end64 = src_start.add(len & !63);
        if p < end64 {
            let v = _mm512_loadu_si512(p as *const __m512i);
            let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(ws_tbl, v));
            let c = _mm512_or_si512(v, bit20);
            let l = _mm512_cmple_epu8_mask(v, ctrl_limit);
            let op = _mm512_cmpeq_epi8_mask(c, _mm512_shuffle_epi8(op_tbl, v)) & !l;
            let q = _mm512_cmpeq_epi8_mask(v, quote_v);
            let b = _mm512_cmpeq_epi8_mask(v, bs_v);

            let at_cur = p.offset_from(src_start) as u32;
            write_indices_avx512_ptr(&mut tok_tail, prev_idx, prev_tokens, lane_offsets);

            let esc = esc_parity_512(b, &mut prev_escaped);
            let t = q & !esc;
            let in_str = clmul_ones_512(t, ones) ^ prev_in_string;
            prev_in_string = ((in_str as i64) >> 63) as u64;
            let sb = b & (in_str & !t);
            if sb != 0 {
                bs_acc |= sb;
                out.push_bs_positions(at_cur, sb);
            }
            ctrl_acc |= l & (in_str & !t);

            let sc = !(ws | op);
            let nqs = sc & !t;
            let f = (nqs << 1) | prev_scalar;
            prev_scalar = nqs >> 63;
            prev_tokens = (op | (sc & !f)) & !(in_str ^ t);
            prev_idx = at_cur;
        }

        write_indices_avx512_ptr(&mut tok_tail, prev_idx, prev_tokens, lane_offsets);
        let n = tok_tail.offset_from(base_ptr) as usize;
        out.tokens.set_len(n);
    }

    let at = len & !63;
    let mut carry = super::Carry {
        in_string: prev_in_string != 0,
        run: prev_escaped != 0,
        parity: prev_escaped != 0,
    };
    out.has_backslash = bs_acc != 0;
    out.has_ctrl_error = ctrl_acc != 0;

    if at < len {
        super::finish_tokens_only_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
        out.finish_bs_sentinel();
        out.write_token_sentinel(len as u32);
    }
}

/// Slim interleaved bitmask AVX-512 Stage-1 scan into [`SlimBitmasks`].
///
/// # Safety
///
/// Caller must ensure `super::has_avx512_json()` is true.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub unsafe fn scan_slim_bitmasks_avx512_into(bytes: &[u8], out: &mut SlimBitmasks) {
    if bytes.len() < 64 {
        super::scan_slim_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());
    let len = bytes.len();
    let mut prev_in_string: u64 = 0;
    let mut prev_escaped: u64 = 0;
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let blk_ptr = out.blocks.as_mut_ptr();
    let mut dst_blk = blk_ptr;

    // SAFETY: target features established by caller; bounds checked per loop.
    unsafe {
        let ws_tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(
            b' ' as i8,
            100,
            100,
            100,
            17,
            100,
            113,
            2,
            100,
            b'\t' as i8,
            b'\n' as i8,
            112,
            100,
            b'\r' as i8,
            100,
            100,
        ));
        let op_tbl = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':' as i8, b'{' as i8, b',' as i8, b'}' as i8, 0, 0,
        ));
        let ctrl_limit = _mm512_set1_epi8(0x1F);
        let bit20 = _mm512_set1_epi8(0x20);
        let quote_v = _mm512_set1_epi8(b'"' as i8);
        let bs_v = _mm512_set1_epi8(b'\\' as i8);
        let open_v = _mm512_set1_epi8(b'{' as i8);
        let close_v = _mm512_set1_epi8(b'}' as i8);
        let ones = _mm_set1_epi64x(-1);

        let src_start = bytes.as_ptr();
        let mut p = src_start;
        let end128 = src_start.add(len & !127);

        while p < end128 {
            let v0 = _mm512_loadu_si512(p as *const __m512i);
            let v1 = _mm512_loadu_si512(p.add(64) as *const __m512i);

            let ws0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_tbl, v0));
            let c0 = _mm512_or_si512(v0, bit20);
            let l0 = _mm512_cmple_epu8_mask(v0, ctrl_limit);
            let op0 = _mm512_cmpeq_epi8_mask(c0, _mm512_shuffle_epi8(op_tbl, v0)) & !l0;
            let q0 = _mm512_cmpeq_epi8_mask(v0, quote_v);
            let b0 = _mm512_cmpeq_epi8_mask(v0, bs_v);
            let o0 = _mm512_cmpeq_epi8_mask(c0, open_v);
            let cl0 = _mm512_cmpeq_epi8_mask(c0, close_v);

            let ws1 = _mm512_cmpeq_epi8_mask(v1, _mm512_shuffle_epi8(ws_tbl, v1));
            let c1 = _mm512_or_si512(v1, bit20);
            let l1 = _mm512_cmple_epu8_mask(v1, ctrl_limit);
            let op1 = _mm512_cmpeq_epi8_mask(c1, _mm512_shuffle_epi8(op_tbl, v1)) & !l1;
            let q1 = _mm512_cmpeq_epi8_mask(v1, quote_v);
            let b1 = _mm512_cmpeq_epi8_mask(v1, bs_v);
            let o1 = _mm512_cmpeq_epi8_mask(c1, open_v);
            let cl1 = _mm512_cmpeq_epi8_mask(c1, close_v);

            let (t0, in0, t1, in1) = if (b0 | b1 | prev_escaped) == 0 {
                if (q0 | q1) == 0 {
                    (0u64, prev_in_string, 0u64, prev_in_string)
                } else {
                    let s0 = clmul_ones_512(q0, ones) ^ prev_in_string;
                    let p0_end = ((s0 as i64) >> 63) as u64;
                    let s1 = clmul_ones_512(q1, ones) ^ p0_end;
                    prev_in_string = ((s1 as i64) >> 63) as u64;
                    (q0, s0, q1, s1)
                }
            } else {
                let esc0 = esc_parity_512(b0, &mut prev_escaped);
                let tg0 = q0 & !esc0;
                let s0 = clmul_ones_512(tg0, ones) ^ prev_in_string;
                let p0_end = ((s0 as i64) >> 63) as u64;

                let esc1 = esc_parity_512(b1, &mut prev_escaped);
                let tg1 = q1 & !esc1;
                let s1 = clmul_ones_512(tg1, ones) ^ p0_end;
                prev_in_string = ((s1 as i64) >> 63) as u64;
                bs_acc |= (b0 & (s0 & !tg0)) | (b1 & (s1 & !tg1));
                (tg0, s0, tg1, s1)
            };

            ctrl_acc |= (l0 & (in0 & !t0)) | (l1 & (in1 & !t1));

            let sc0 = !(ws0 | op0);
            let nqs0 = sc0 & !t0;
            let f0 = (nqs0 << 1) | prev_scalar;
            let ps0 = nqs0 >> 63;
            let tok0 = (op0 | (sc0 & !f0)) & !(in0 ^ t0);

            let sc1 = !(ws1 | op1);
            let nqs1 = sc1 & !t1;
            let f1 = (nqs1 << 1) | ps0;
            prev_scalar = nqs1 >> 63;
            let tok1 = (op1 | (sc1 & !f1)) & !(in1 ^ t1);

            dst_blk.write(BitBlock {
                tokens: tok0,
                open: o0 & !in0,
                close: cl0 & !in0,
            });
            dst_blk.add(1).write(BitBlock {
                tokens: tok1,
                open: o1 & !in1,
                close: cl1 & !in1,
            });
            dst_blk = dst_blk.add(2);
            p = p.add(128);
        }

        let end64 = src_start.add(len & !63);
        if p < end64 {
            let v0 = _mm512_loadu_si512(p as *const __m512i);
            let ws0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_tbl, v0));
            let c0 = _mm512_or_si512(v0, bit20);
            let l0 = _mm512_cmple_epu8_mask(v0, ctrl_limit);
            let op0 = _mm512_cmpeq_epi8_mask(c0, _mm512_shuffle_epi8(op_tbl, v0)) & !l0;
            let q0 = _mm512_cmpeq_epi8_mask(v0, quote_v);
            let b0 = _mm512_cmpeq_epi8_mask(v0, bs_v);
            let o0 = _mm512_cmpeq_epi8_mask(c0, open_v);
            let cl0 = _mm512_cmpeq_epi8_mask(c0, close_v);

            let esc0 = esc_parity_512(b0, &mut prev_escaped);
            let t0 = q0 & !esc0;
            let in0 = clmul_ones_512(t0, ones) ^ prev_in_string;
            prev_in_string = ((in0 as i64) >> 63) as u64;
            let sb0 = in0 & !t0;
            bs_acc |= b0 & sb0;
            ctrl_acc |= l0 & sb0;

            let sc0 = !(ws0 | op0);
            let nqs0 = sc0 & !t0;
            let f0 = (nqs0 << 1) | prev_scalar;
            prev_scalar = nqs0 >> 63;
            let tok0 = (op0 | (sc0 & !f0)) & !(in0 ^ t0);

            dst_blk.write(BitBlock {
                tokens: tok0,
                open: o0 & !in0,
                close: cl0 & !in0,
            });
            dst_blk = dst_blk.add(1);
        }

        out.blocks.set_len(dst_blk.offset_from(blk_ptr) as usize);
    }

    let at = len & !63;
    let mut carry = super::Carry {
        in_string: prev_in_string != 0,
        run: prev_escaped != 0,
        parity: prev_escaped != 0,
    };
    out.has_backslash = bs_acc != 0;
    out.has_ctrl_error = ctrl_acc != 0;

    if at < len {
        super::finish_slim_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}
