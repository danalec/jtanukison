// SPDX-License-Identifier: Apache-2.0

//! AVX2 + PCLMULQDQ Stage-1 JSON scanner (64 bytes per iteration).
use super::{
    Classified16, OP_SHUFTI, RECT_BRACKET, RECT_COLON, RECT_COMMA, RECT_CTRL_WS, RECT_QUOTE,
    RECT_SPACE, ScanSink, StructuralIndex, StructuralSink, WS_SHUFTI, compute_and_emit,
    finish_tail, join2_block,
};
use crate::x86_arch::*;
#[target_feature(enable = "avx2")]
unsafe fn broadcast(p: *const i8) -> __m256i {
    unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(p as _)) }
}
super::def_scan_tables!(Tables, __m256i, "avx2", broadcast, _mm256_set1_epi8);
impl Tables {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn classify32(&self, ptr: *const u8, braces: bool, non_ascii: bool) -> ([u32; 7], u32) {
        unsafe {
            let v = _mm256_loadu_si256(ptr as _);
            let ws = _mm256_cmpeq_epi8(v, _mm256_shuffle_epi8(self.ws, v));
            let curl = _mm256_or_si256(v, self.bit20);
            let lteq_1f = _mm256_cmpeq_epi8(_mm256_max_epu8(v, self.ctrl_limit), self.ctrl_limit);
            let op = _mm256_andnot_si256(
                lteq_1f,
                _mm256_cmpeq_epi8(curl, _mm256_shuffle_epi8(self.op, v)),
            );
            let (q, bs) = (
                _mm256_cmpeq_epi8(v, self.quote_ch),
                _mm256_cmpeq_epi8(v, self.bs_ch),
            );
            let (open_raw, close_raw) = if braces {
                (
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(curl, self.open_ch)) as u32,
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(curl, self.close_ch)) as u32,
                )
            } else {
                (0, 0)
            };
            (
                [
                    _mm256_movemask_epi8(ws) as u32,
                    _mm256_movemask_epi8(op) as u32,
                    _mm256_movemask_epi8(q) as u32,
                    _mm256_movemask_epi8(bs) as u32,
                    _mm256_movemask_epi8(lteq_1f) as u32,
                    open_raw,
                    close_raw,
                ],
                if non_ascii {
                    _mm256_movemask_epi8(v) as u32
                } else {
                    0
                },
            )
        }
    }
}
/// Inclusive prefix-XOR of a 64-bit word via `pclmulqdq`.
#[target_feature(enable = "pclmulqdq")]
#[inline]
pub(crate) unsafe fn prefix_xor_clmul(x: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        _mm_cvtsi128_si64(_mm_clmulepi64_si128(
            _mm_cvtsi64_si128(x as i64),
            _mm_set1_epi64x(-1),
            0,
        )) as u64
    }
    #[cfg(target_arch = "x86")]
    unsafe {
        let mut out = [0u64; 2];
        _mm_storeu_si128(
            out.as_mut_ptr() as _,
            _mm_clmulepi64_si128(
                _mm_set_epi32(0, 0, (x >> 32) as i32, x as i32),
                _mm_set1_epi32(-1),
                0,
            ),
        );
        u64::from_le(out[0])
    }
}
#[inline(always)]
unsafe fn write_indices_avx2_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    unsafe {
        let (base_v, mut ptr, next_tail) = (_mm256_set1_epi32(idx as i32), *tail, tail.add(cnt));
        while bits != 0 {
            let mut lanes = [0i32; 8];
            for slot in &mut lanes {
                *slot = bits.trailing_zeros() as i32;
                bits &= bits.wrapping_sub(1);
            }
            let v = _mm256_set_epi32(
                lanes[7], lanes[6], lanes[5], lanes[4], lanes[3], lanes[2], lanes[1], lanes[0],
            );
            _mm256_storeu_si256(ptr as _, _mm256_add_epi32(base_v, v));
            ptr = ptr.add(8);
        }
        *tail = next_tail;
    }
}
/// Scan `bytes` with AVX2 + PCLMULQDQ into [`StructuralIndex`].
/// # Safety
/// Caller must ensure `super::has_avx2_pclmulqdq()` is true.
#[target_feature(enable = "avx2,pclmulqdq")]
pub unsafe fn scan_avx2(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    unsafe { scan_sink(bytes, StructuralSink::new(&mut out, bytes.len())) };
    out.unwrap()
}
#[inline(always)]
unsafe fn scan_avx2_blocks<S: ScanSink>(bytes: &[u8], mut sink: S) {
    let (tables, mut carry, mut prev_scalar, mut at) = (
        unsafe { Tables::new() },
        super::Carry::default(),
        0u64,
        0usize,
    );
    while at + 64 <= bytes.len() {
        let (lo, hi) = unsafe {
            let p = bytes.as_ptr().add(at);
            (
                tables.classify32(p, S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                tables.classify32(p.add(32), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
            )
        };
        compute_and_emit(
            &mut sink,
            at,
            join2_block(lo.0, hi.0, (lo.1 | hi.1) != 0),
            !0u64,
            &mut carry,
            &mut prev_scalar,
            |v| unsafe { prefix_xor_clmul(v) },
            |t, i, b| unsafe { write_indices_avx2_ptr(t, i, b) },
        );
        at += 64;
    }
    finish_tail(sink, bytes, at, carry, prev_scalar);
}
#[target_feature(enable = "avx2,pclmulqdq")]
pub(crate) unsafe fn scan_sink<S: ScanSink>(bytes: &[u8], sink: S) {
    #[target_feature(enable = "avx2,pclmulqdq,bmi1,popcnt")]
    unsafe fn scan_bmi<S: ScanSink>(bytes: &[u8], sink: S) {
        unsafe { scan_avx2_blocks(bytes, sink) };
    }
    if bytes.len() < 64 {
        finish_tail(sink, bytes, 0, super::Carry::default(), 0);
    } else if crate::detect::bmi2_popcnt() {
        unsafe { scan_bmi(bytes, sink) };
    } else {
        unsafe { scan_avx2_blocks(bytes, sink) };
    }
}
#[target_feature(enable = "avx2")]
pub unsafe fn classify16_avx2_inner(bytes: &[u8; 16]) -> Classified16 {
    unsafe {
        let v = _mm_loadu_si128(bytes.as_ptr() as _);
        let lo = _mm_and_si128(v, _mm_set1_epi8(0x0F));
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(0x0F));
        let ws = _mm_or_si128(rect128(&RECT_SPACE, lo, hi), rect128(&RECT_CTRL_WS, lo, hi));
        let punct = _mm_or_si128(
            _mm_or_si128(rect128(&RECT_COMMA, lo, hi), rect128(&RECT_COLON, lo, hi)),
            rect128(&RECT_BRACKET, lo, hi),
        );
        let quote = rect128(&RECT_QUOTE, lo, hi);
        let backslash = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8));
        let code_bytes = _mm_or_si128(
            _mm_or_si128(
                _mm_and_si128(_mm_or_si128(ws, punct), _mm_set1_epi8(1)),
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
            whitespace: (_mm_movemask_epi8(ws) as u32 & 0xFFFF) as u16,
            backslash: (_mm_movemask_epi8(backslash) as u32 & 0xFFFF) as u16,
        }
    }
}
#[inline(always)]
unsafe fn rect128(table: &([u8; 16], [u8; 16]), lo: __m128i, hi: __m128i) -> __m128i {
    unsafe {
        let (a, b) = (
            _mm_loadu_si128(table.0.as_ptr() as _),
            _mm_loadu_si128(table.1.as_ptr() as _),
        );
        _mm_and_si128(_mm_shuffle_epi8(a, lo), _mm_shuffle_epi8(b, hi))
    }
}
