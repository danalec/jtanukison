// SPDX-License-Identifier: Apache-2.0

//! SSE4.2 / SSSE3 Stage-1 JSON scanner (four 16-byte loads folded into 64-byte blocks).
use super::avx2::prefix_xor_clmul;
use super::{
    OP_SHUFTI, ScanSink, StructuralIndex, StructuralSink, WS_SHUFTI, compute_and_emit, finish_tail,
    fold4_block,
};
use crate::x86_arch::*;
super::def_scan_tables!(Tables128, __m128i, "ssse3,sse4.1,sse4.2", _mm_loadu_si128, _mm_set1_epi8);
impl Tables128 {
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    #[inline]
    unsafe fn classify16(
        &self,
        ptr: *const u8,
        braces: bool,
        non_ascii: bool,
    ) -> ([u16; 7], __m128i) {
        unsafe {
            let v = _mm_loadu_si128(ptr as _);
            let ws = _mm_cmpeq_epi8(v, _mm_shuffle_epi8(self.ws, v));
            let curl = _mm_or_si128(v, self.bit20);
            let lteq_1f = _mm_cmpeq_epi8(_mm_max_epu8(v, self.ctrl_limit), self.ctrl_limit);
            let op = _mm_andnot_si128(lteq_1f, _mm_cmpeq_epi8(curl, _mm_shuffle_epi8(self.op, v)));
            let (q, bs) = (
                _mm_cmpeq_epi8(v, self.quote_ch),
                _mm_cmpeq_epi8(v, self.bs_ch),
            );
            let (open_raw, close_raw) = if braces {
                (
                    _mm_movemask_epi8(_mm_cmpeq_epi8(curl, self.open_ch)) as u16,
                    _mm_movemask_epi8(_mm_cmpeq_epi8(curl, self.close_ch)) as u16,
                )
            } else {
                (0, 0)
            };
            (
                [
                    _mm_movemask_epi8(ws) as u16,
                    _mm_movemask_epi8(op) as u16,
                    _mm_movemask_epi8(q) as u16,
                    _mm_movemask_epi8(bs) as u16,
                    _mm_movemask_epi8(lteq_1f) as u16,
                    open_raw,
                    close_raw,
                ],
                if non_ascii { v } else { _mm_setzero_si128() },
            )
        }
    }
}
#[inline(always)]
unsafe fn write_indices_sse42_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    unsafe {
        let (base_v, mut ptr, next_tail) = (_mm_set1_epi32(idx as i32), *tail, tail.add(cnt));
        while bits != 0 {
            let mut lanes = [0i32; 4];
            for slot in &mut lanes {
                *slot = bits.trailing_zeros() as i32;
                bits &= bits.wrapping_sub(1);
            }
            _mm_storeu_si128(
                ptr as _,
                _mm_add_epi32(
                    base_v,
                    _mm_set_epi32(lanes[3], lanes[2], lanes[1], lanes[0]),
                ),
            );
            ptr = ptr.add(4);
        }
        *tail = next_tail;
    }
}
/// Scan `bytes` with SSE4.2 + SSSE3 into [`StructuralIndex`].
/// # Safety
/// Caller must ensure `super::has_sse42()` is true.
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub unsafe fn scan_sse42(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    unsafe { scan_sink(bytes, StructuralSink::new(&mut out, bytes.len())) };
    out.unwrap()
}
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_sink<S: ScanSink>(bytes: &[u8], sink: S) {
    unsafe { scan_sink_mode::<true, S>(bytes, sink) };
}
#[inline(always)]
unsafe fn scan_sse42_blocks<const USE_CLMUL: bool, S: ScanSink>(bytes: &[u8], mut sink: S) {
    let (tables, mut carry, mut prev_scalar, mut at) = (
        unsafe { Tables128::new() },
        super::Carry::default(),
        0u64,
        0usize,
    );
    while at + 64 <= bytes.len() {
        let (p0, p1, p2, p3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                tables.classify16(base, S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                tables.classify16(base.add(16), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                tables.classify16(base.add(32), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                tables.classify16(base.add(48), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
            )
        };
        let na = S::NEEDS_NON_ASCII
            && unsafe {
                _mm_movemask_epi8(_mm_or_si128(
                    _mm_or_si128(p0.1, p1.1),
                    _mm_or_si128(p2.1, p3.1),
                )) != 0
            };
        compute_and_emit(
            &mut sink,
            at,
            fold4_block([p0.0, p1.0, p2.0, p3.0], na),
            !0u64,
            &mut carry,
            &mut prev_scalar,
            |v| {
                if USE_CLMUL {
                    unsafe { prefix_xor_clmul(v) }
                } else {
                    super::prefix_xor(v)
                }
            },
            |t, i, b| unsafe { write_indices_sse42_ptr(t, i, b) },
        );
        at += 64;
    }
    finish_tail(sink, bytes, at, carry, prev_scalar);
}
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn scan_sink_mode<const USE_CLMUL: bool, S: ScanSink>(bytes: &[u8], sink: S) {
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
    unsafe fn with_clmul<S: ScanSink>(bytes: &[u8], sink: S) {
        unsafe { scan_sse42_blocks::<true, S>(bytes, sink) };
    }
    #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
    unsafe fn no_clmul<S: ScanSink>(bytes: &[u8], sink: S) {
        unsafe { scan_sse42_blocks::<false, S>(bytes, sink) };
    }
    if bytes.len() < 64 {
        finish_tail(sink, bytes, 0, super::Carry::default(), 0);
    } else if USE_CLMUL && crate::detect::pclmulqdq() {
        unsafe { with_clmul(bytes, sink) };
    } else {
        unsafe { no_clmul(bytes, sink) };
    }
}
