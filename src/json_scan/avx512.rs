// SPDX-License-Identifier: Apache-2.0

//! AVX-512 (VBMI2 + BW + VL + PCLMULQDQ) Stage-1 JSON scanner.
use super::{
    OP_SHUFTI, RawBlock, ScanSink, StructuralIndex, StructuralSink, WS_SHUFTI, esc_parity_step,
    finish_tail,
};
use core::arch::x86_64::*;
#[inline(always)]
unsafe fn clmul_ones_512(x: u64, ones: __m128i) -> u64 {
    unsafe { _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(x as i64), ones, 0)) as u64 }
}
#[inline(always)]
unsafe fn lane_offsets_512() -> __m512i {
    unsafe {
        _mm512_set_epi32(
            0x3f3e3d3c, 0x3b3a3938, 0x37363534, 0x33323130, 0x2f2e2d2c, 0x2b2a2928, 0x27262524,
            0x23222120, 0x1f1e1d1c, 0x1b1a1918, 0x17161514, 0x13121110, 0x0f0e0d0c, 0x0b0a0908,
            0x07060504, 0x03020100,
        )
    }
}
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn broadcast512(p: *const i8) -> __m512i {
    unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(p as _)) }
}
super::def_scan_tables!(
    Tables512,
    __m512i,
    "avx512f,avx512bw",
    broadcast512,
    _mm512_set1_epi8
);
impl Tables512 {
    #[inline(always)]
    unsafe fn classify64(&self, ptr: *const u8, braces: bool, non_ascii: bool) -> RawBlock {
        unsafe {
            let v = _mm512_loadu_si512(ptr as _);
            let ws = _mm512_cmpeq_epi8_mask(v, _mm512_shuffle_epi8(self.ws, v));
            let curl = _mm512_or_si512(v, self.bit20);
            let lteq_1f = _mm512_cmple_epu8_mask(v, self.ctrl_limit);
            let op = _mm512_cmpeq_epi8_mask(curl, _mm512_shuffle_epi8(self.op, v)) & !lteq_1f;
            let (q, bs) = (
                _mm512_cmpeq_epi8_mask(v, self.quote_ch),
                _mm512_cmpeq_epi8_mask(v, self.bs_ch),
            );
            let (open_raw, close_raw) = if braces {
                (
                    _mm512_cmpeq_epi8_mask(curl, self.open_ch),
                    _mm512_cmpeq_epi8_mask(curl, self.close_ch),
                )
            } else {
                (0, 0)
            };
            (
                [ws, op, q, bs, lteq_1f, open_raw, close_raw],
                non_ascii && _mm512_movepi8_mask(v) != 0,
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
    unsafe {
        let (dst, comp, start) = (
            *tail,
            _mm512_maskz_compress_epi8(bits, lane_offsets),
            _mm512_set1_epi32(idx as i32),
        );
        macro_rules! store16 {
            ($off:expr, $part:expr) => {
                _mm512_storeu_si512(
                    dst.add($off) as _,
                    _mm512_add_epi32(_mm512_cvtepu8_epi32($part), start),
                )
            };
        }
        store16!(0, _mm512_castsi512_si128(comp));
        if count > 16 {
            store16!(16, _mm512_extracti32x4_epi32(comp, 1));
            if count > 32 {
                store16!(32, _mm512_extracti32x4_epi32(comp, 2));
                if count > 48 {
                    store16!(48, _mm512_extracti32x4_epi32(comp, 3));
                }
            }
        }
        *tail = dst.add(count);
    }
}
/// Scan `bytes` with AVX-512 + PCLMULQDQ into a [`StructuralIndex`].
/// # Safety
/// Caller must ensure `super::has_avx512_json()` is true.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub unsafe fn scan_avx512(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    unsafe { scan_sink(bytes, StructuralSink::new(&mut out, bytes.len())) };
    out.unwrap()
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub(crate) unsafe fn scan_sink<S: ScanSink>(bytes: &[u8], mut sink: S) {
    if bytes.len() < 64 {
        finish_tail(sink, bytes, 0, super::Carry::default(), 0);
        return;
    }
    let (len, mut prev_in_string, mut prev_escaped, mut prev_scalar) =
        (bytes.len(), 0u64, 0u64, 0u64);
    unsafe {
        let (tables, ones, lane_offsets) =
            (Tables512::new(), _mm_set1_epi64x(-1), lane_offsets_512());
        let src_start = bytes.as_ptr();
        let (mut p, end128) = (src_start, src_start.add(len & !127));
        let emit = |sink: &mut S, at: u32, raw: RawBlock, t: u64, in_s: u64, ps: &mut u64| {
            let ([ws, op, _, b, l, o, c], na) = raw;
            if S::IS_STRUCTURAL {
                sink.push_block(at, ([((ws | op) & !in_s) | t, t, 0, 0, 0, 0], false));
                return;
            }
            let sc = !(ws | op);
            let nqs = sc & !t;
            let f = (nqs << 1) | *ps;
            *ps = nqs >> 63;
            let tok = (op | (sc & !f)) & !(in_s ^ t);
            let sb = in_s & !t;
            sink.push_block_with(
                at,
                (
                    [
                        tok,
                        t,
                        b & sb,
                        l & sb,
                        if S::NEEDS_BRACES { o & !in_s } else { 0 },
                        if S::NEEDS_BRACES { c & !in_s } else { 0 },
                    ],
                    na,
                ),
                |tail, i, bits| write_indices_avx512_ptr(tail, i, bits, lane_offsets),
            );
        };
        while p < end128 {
            let at_cur = p.offset_from(src_start) as u32;
            let r0 = tables.classify64(p, S::NEEDS_BRACES, S::NEEDS_NON_ASCII);
            let r1 = tables.classify64(p.add(64), S::NEEDS_BRACES, S::NEEDS_NON_ASCII);
            let (([_, _, q0, b0, ..], _), ([_, _, q1, b1, ..], _)) = (r0, r1);
            let (t0, in0, t1, in1) = if (b0 | b1 | prev_escaped) == 0 {
                if (q0 | q1) == 0 {
                    (0u64, prev_in_string, 0u64, prev_in_string)
                } else {
                    let s0 = clmul_ones_512(q0, ones) ^ prev_in_string;
                    let s1 = clmul_ones_512(q1, ones) ^ ((s0 as i64) >> 63) as u64;
                    prev_in_string = ((s1 as i64) >> 63) as u64;
                    (q0, s0, q1, s1)
                }
            } else {
                let tg0 = q0 & !esc_parity_step(b0, &mut prev_escaped);
                let s0 = clmul_ones_512(tg0, ones) ^ prev_in_string;
                let tg1 = q1 & !esc_parity_step(b1, &mut prev_escaped);
                let s1 = clmul_ones_512(tg1, ones) ^ ((s0 as i64) >> 63) as u64;
                prev_in_string = ((s1 as i64) >> 63) as u64;
                (tg0, s0, tg1, s1)
            };
            emit(&mut sink, at_cur, r0, t0, in0, &mut prev_scalar);
            emit(&mut sink, at_cur + 64, r1, t1, in1, &mut prev_scalar);
            p = p.add(128);
        }
        if p < src_start.add(len & !63) {
            let at_cur = p.offset_from(src_start) as u32;
            let raw = tables.classify64(p, S::NEEDS_BRACES, S::NEEDS_NON_ASCII);
            let t = raw.0[2] & !esc_parity_step(raw.0[3], &mut prev_escaped);
            let in_str = clmul_ones_512(t, ones) ^ prev_in_string;
            prev_in_string = ((in_str as i64) >> 63) as u64;
            emit(&mut sink, at_cur, raw, t, in_str, &mut prev_scalar);
        }
    }
    let carry = super::Carry {
        in_string: prev_in_string != 0,
        run: prev_escaped != 0,
        parity: prev_escaped != 0,
    };
    finish_tail(sink, bytes, len & !63, carry, prev_scalar);
}
