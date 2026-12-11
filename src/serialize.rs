// SPDX-License-Identifier: Apache-2.0

//! Fast SIMD/SWAR JSON string escaping and `no_std` integer/float byte formatting (`#![no_std]` + `alloc`).
crate::x86_sse2! {
    use crate::detect;
    const MODE_AVX2: u8 = 1;
}
use crate::dtoa::{DIGITS2, F64_BUF_SLACK, to_bcd8, write_f64_raw};
use crate::tape::{
    LEN28_MASK, TAG_ARRAY, TAG_F64, TAG_FALSE, TAG_I64_EXT, TAG_I64_INLINE, TAG_NULL,
    TAG_STR_BORROWED, TAG_STR_BORROWED_LONG, TAG_STR_OWNED, TAG_STR_OWNED_LONG, TAG_TRUE,
    TAG_U64_EXT, Tape,
};
use crate::value::{Arena, Number, Value};
use alloc::{string::String, vec::Vec};
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
const MODE_GENERIC: u8 = 0;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const MODE_AVX512: u8 = 2;
#[inline(always)]
fn needs_escape_byte(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}
#[inline(always)]
fn swar_has_escape_le(w: u64) -> u64 {
    let lt20 = w.wrapping_sub(0x2020_2020_2020_2020) & !w;
    let xq = w ^ 0x2222_2222_2222_2222;
    let q = xq.wrapping_sub(0x0101_0101_0101_0101) & !xq;
    let xb = w ^ 0x5C5C_5C5C_5C5C_5C5C;
    let b = xb.wrapping_sub(0x0101_0101_0101_0101) & !xb;
    (lt20 | q | b) & 0x8080_8080_8080_8080
}
#[inline]
fn find_next_escape_swar(bytes: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        let w = u64::from_le(unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() });
        let m = swar_has_escape_le(w);
        if m != 0 {
            return Some(at + (m.trailing_zeros() >> 3) as usize);
        }
        at += 8;
    }
    bytes[at..]
        .iter()
        .position(|&b| needs_escape_byte(b))
        .map(|p| at + p)
}
crate::x86_sse2! {
mod x86_esc {
    use super::*;
    pub(super) use crate::x86_arch::*;
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn esc_mask_512(v: __m512i, ctrl: __m512i, q: __m512i, bs: __m512i) -> u64 {
        unsafe {
            _mm512_cmplt_epu8_mask(v, ctrl)
                | _mm512_cmpeq_epi8_mask(v, q)
                | _mm512_cmpeq_epi8_mask(v, bs)
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(super) unsafe fn find_avx512(bytes: &[u8]) -> Option<usize> {
        let (ctrl, q, bs, mut at) = (
            _mm512_set1_epi8(0x20),
            _mm512_set1_epi8(b'"' as i8),
            _mm512_set1_epi8(b'\\' as i8),
            0usize,
        );
        while at + 64 <= bytes.len() {
            let v = unsafe { _mm512_loadu_si512(bytes.as_ptr().add(at) as *const __m512i) };
            let m = unsafe { esc_mask_512(v, ctrl, q, bs) };
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        find_next_escape_swar(&bytes[at..]).map(|p| at + p)
    }
    macro_rules! def_x86_find {
        ($name:ident, $feat:literal, $w:expr, $ty:ty, $sp:ident, $ld:ident, $mx:ident, $eq:ident, $or:ident, $mk:ident) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(bytes: &[u8]) -> Option<usize> {
                let (c, q, b, mut at) = ($sp(0x1F), $sp(b'"' as i8), $sp(b'\\' as i8), 0usize);
                while at + $w <= bytes.len() {
                    let v = unsafe { $ld(bytes.as_ptr().add(at) as *const $ty) };
                    let m = $mk($or($eq($mx(v, c), c), $or($eq(v, q), $eq(v, b)))) as u32;
                    if m != 0 {
                        return Some(at + m.trailing_zeros() as usize);
                    }
                    at += $w;
                }
                find_next_escape_swar(&bytes[at..]).map(|p| at + p)
            }
        };
    }
    def_x86_find!(
        find_avx2,
        "avx2",
        32,
        __m256i,
        _mm256_set1_epi8,
        _mm256_loadu_si256,
        _mm256_max_epu8,
        _mm256_cmpeq_epi8,
        _mm256_or_si256,
        _mm256_movemask_epi8
    );
    def_x86_find!(
        find_sse2,
        "sse2",
        16,
        __m128i,
        _mm_set1_epi8,
        _mm_loadu_si128,
        _mm_max_epu8,
        _mm_cmpeq_epi8,
        _mm_or_si128,
        _mm_movemask_epi8
    );
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    pub(super) unsafe fn write_quoted_avx512<const COLON: bool>(
        out: &mut RawBuf<'_>,
        bytes: &[u8],
    ) {
        let len = bytes.len();
        out.ensure(len + 68);
        unsafe {
            let (mut p, mut src, mut rem) = (out.ptr, bytes.as_ptr(), len);
            *p = b'"';
            p = p.add(1);
            let (ctrl, q, bs) = (
                _mm512_set1_epi8(0x20),
                _mm512_set1_epi8(b'"' as i8),
                _mm512_set1_epi8(b'\\' as i8),
            );
            while rem >= 64 {
                let v = _mm512_loadu_si512(src as *const __m512i);
                let m = esc_mask_512(v, ctrl, q, bs);
                if m != 0 {
                    return bail_to_slow::<COLON>(out, p, src, rem, m.trailing_zeros() as usize);
                }
                _mm512_storeu_si512(p as *mut __m512i, v);
                src = src.add(64);
                p = p.add(64);
                rem -= 64;
            }
            if rem > 0 {
                let mask = u64::MAX >> (64 - rem);
                let v = _mm512_maskz_loadu_epi8(mask, src as *const i8);
                let m = esc_mask_512(v, ctrl, q, bs) & mask;
                if m != 0 {
                    return bail_to_slow::<COLON>(out, p, src, rem, m.trailing_zeros() as usize);
                }
                _mm512_storeu_si512(p as *mut __m512i, v);
                p = p.add(rem);
            }
            finish_quote::<COLON>(out, p);
        }
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_quoted_avx2<const COLON: bool>(out: &mut RawBuf<'_>, bytes: &[u8]) {
        let len = bytes.len();
        out.ensure(len + 4);
        unsafe {
            let mut p = out.ptr;
            *p = b'"';
            p = p.add(1);
            let (ctrl, q, bs, mut i) = (
                _mm256_set1_epi8(0x1F),
                _mm256_set1_epi8(b'"' as i8),
                _mm256_set1_epi8(b'\\' as i8),
                0usize,
            );
            while i + 32 <= len {
                let v = _mm256_loadu_si256(bytes.as_ptr().add(i) as *const __m256i);
                let m = _mm256_movemask_epi8(_mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_max_epu8(v, ctrl), ctrl),
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, q), _mm256_cmpeq_epi8(v, bs)),
                )) as u32;
                if m != 0 {
                    return bail_to_slow::<COLON>(
                        out,
                        p,
                        bytes.as_ptr().add(i),
                        len - i,
                        m.trailing_zeros() as usize,
                    );
                }
                _mm256_storeu_si256(p as *mut __m256i, v);
                p = p.add(32);
                i += 32;
            }
            finish_quoted_tail::<COLON>(out, p, &bytes[i..]);
        }
    }
}
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn find_next_escape_neon(bytes: &[u8]) -> Option<usize> {
    use core::arch::aarch64::*;
    unsafe {
        let (c, q, b, mut at) = (
            vdupq_n_u8(0x20),
            vdupq_n_u8(b'"'),
            vdupq_n_u8(b'\\'),
            0usize,
        );
        while at + 16 <= bytes.len() {
            let v = vld1q_u8(bytes.as_ptr().add(at));
            let m = vorrq_u8(vcltq_u8(v, c), vorrq_u8(vceqq_u8(v, q), vceqq_u8(v, b)));
            if vmaxvq_u8(m) != 0 {
                let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(m));
                return Some(
                    at + (vget_lane_u64::<0>(vreinterpret_u64_u8(nib)).trailing_zeros() >> 2)
                        as usize,
                );
            }
            at += 16;
        }
        find_next_escape_swar(&bytes[at..]).map(|p| at + p)
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn find_next_escape_wasm(bytes: &[u8]) -> Option<usize> {
    use core::arch::wasm32::*;
    let (c, q, b, mut at) = (
        u8x16_splat(0x20),
        u8x16_splat(b'"'),
        u8x16_splat(b'\\'),
        0usize,
    );
    while at + 16 <= bytes.len() {
        let v = unsafe { v128_load(bytes.as_ptr().add(at) as *const v128) };
        let m = u8x16_bitmask(v128_or(
            u8x16_lt(v, c),
            v128_or(u8x16_eq(v, q), u8x16_eq(v, b)),
        ));
        if m != 0 {
            return Some(at + m.trailing_zeros() as usize);
        }
        at += 16;
    }
    find_next_escape_swar(&bytes[at..]).map(|p| at + p)
}
#[inline]
pub(crate) fn find_next_escape(bytes: &[u8]) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if bytes.len() >= 64 && detect::avx512bw() {
        return unsafe { x86_esc::find_avx512(bytes) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if bytes.len() >= 32 && detect::avx2() {
            return unsafe { x86_esc::find_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            return unsafe { x86_esc::find_sse2(bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if bytes.len() >= 16 {
        return find_next_escape_neon(bytes);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if bytes.len() >= 16 {
        return find_next_escape_wasm(bytes);
    }
    find_next_escape_swar(bytes)
}
#[inline(always)]
const fn simple_esc_byte(b: u8) -> Option<u8> {
    Some(match b {
        b'"' => b'"',
        b'\\' => b'\\',
        b'\n' => b'n',
        b'\r' => b'r',
        b'\t' => b't',
        0x08 => b'b',
        0x0C => b'f',
        _ => return None,
    })
}
#[inline]
pub(crate) fn escape_seq(b: u8, buf: &mut [u8; 6]) -> &[u8] {
    if let Some(second) = simple_esc_byte(b) {
        buf[0] = b'\\';
        buf[1] = second;
        &buf[..2]
    } else {
        buf[..4].copy_from_slice(b"\\u00");
        buf[4] = HEX_UPPER[(b >> 4) as usize];
        buf[5] = HEX_UPPER[(b & 0xF) as usize];
        buf
    }
}
struct RawBuf<'a> {
    vec: &'a mut Vec<u8>,
    ptr: *mut u8,
    end: *mut u8,
}
macro_rules! rawbuf_num_writers {
    ($($fn_name:ident($ty:ty, $slack:expr, $ptr_fn:ident)),* $(,)?) => {$(
        #[inline(always)] fn $fn_name(&mut self, v: $ty) { self.ensure($slack); self.ptr = unsafe { $ptr_fn(self.ptr, v) }; }
    )*};
}
impl<'a> RawBuf<'a> {
    #[inline]
    fn new(vec: &'a mut Vec<u8>, extra_hint: usize) -> Self {
        let base_len = vec.len();
        vec.reserve(extra_hint.saturating_add(128));
        Self {
            ptr: unsafe { vec.as_mut_ptr().add(base_len) },
            end: unsafe { vec.as_mut_ptr().add(vec.capacity()) },
            vec,
        }
    }
    #[inline(always)]
    fn ensure(&mut self, need: usize) {
        if (self.end as usize).wrapping_sub(self.ptr as usize) < need {
            self.grow(need);
        }
    }
    #[cold]
    #[inline(never)]
    fn grow(&mut self, need: usize) {
        let written = (self.ptr as usize) - (self.vec.as_ptr() as usize);
        unsafe { self.vec.set_len(written) };
        self.vec.reserve(need.saturating_add(128));
        self.ptr = unsafe { self.vec.as_mut_ptr().add(written) };
        self.end = unsafe { self.vec.as_mut_ptr().add(self.vec.capacity()) };
    }
    #[inline(always)]
    fn write_byte(&mut self, b: u8) {
        self.ensure(1);
        unsafe {
            *self.ptr = b;
            self.ptr = self.ptr.add(1);
        }
    }
    #[inline(always)]
    fn write_bytes_short(&mut self, s: &[u8]) {
        self.ensure(s.len().max(4));
        unsafe {
            core::ptr::copy_nonoverlapping(s.as_ptr(), self.ptr, s.len());
            self.ptr = self.ptr.add(s.len());
        }
    }
    rawbuf_num_writers!(
        write_u64_raw(u64, 24, write_u64_ptr),
        write_i64_raw(i64, 24, write_i64_ptr),
        write_f64_raw(f64, F64_BUF_SLACK, write_f64_raw)
    );
    #[inline(always)]
    unsafe fn write_quoted_borrowed<const COLON: bool>(
        &mut self,
        input_bytes: &[u8],
        start: usize,
        len: usize,
    ) {
        let copy_len = len + 2;
        self.ensure(copy_len + 2);
        unsafe {
            core::ptr::copy_nonoverlapping(input_bytes.as_ptr().add(start - 1), self.ptr, copy_len);
            finish_quote_only_colon::<COLON>(self, self.ptr.add(copy_len));
        }
    }
    #[inline]
    fn finish(self) {
        unsafe {
            self.vec
                .set_len((self.ptr as usize) - (self.vec.as_ptr() as usize))
        };
    }
}
#[inline(always)]
unsafe fn finish_quote_only_colon<const COLON: bool>(out: &mut RawBuf<'_>, mut p: *mut u8) {
    unsafe {
        if COLON {
            *p = b':';
            p = p.add(1);
        }
        out.ptr = p;
    }
}
#[inline(always)]
unsafe fn finish_quote<const COLON: bool>(out: &mut RawBuf<'_>, mut p: *mut u8) {
    unsafe {
        *p = b'"';
        p = p.add(1);
        finish_quote_only_colon::<COLON>(out, p);
    }
}
#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn write_bcd8_full(dst: *mut u8, val: u64) -> *mut u8 {
    unsafe {
        (dst as *mut u64).write_unaligned(to_bcd8(val).wrapping_add(0x3030_3030_3030_3030).to_le());
        dst.add(8)
    }
}
#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn write_bcd8_trimmed(dst: *mut u8, val: u64) -> *mut u8 {
    let bcd = to_bcd8(val);
    let skip = (bcd.trailing_zeros() >> 3) as usize;
    unsafe {
        (dst as *mut u64)
            .write_unaligned((bcd.wrapping_add(0x3030_3030_3030_3030) >> (skip * 8)).to_le());
        dst.add(8 - skip)
    }
}
#[inline(always)]
unsafe fn write_i64_ptr(mut dst: *mut u8, n: i64) -> *mut u8 {
    unsafe {
        if n < 0 {
            *dst = b'-';
            dst = dst.add(1);
        }
        write_u64_ptr(dst, n.unsigned_abs())
    }
}
#[inline(always)]
unsafe fn write_u64_ptr(dst: *mut u8, n: u64) -> *mut u8 {
    unsafe {
        if n < 10 {
            *dst = b'0' + n as u8;
            return dst.add(1);
        }
        if n < 100 {
            let i = (n as usize) * 2;
            (dst as *mut u16)
                .write_unaligned((DIGITS2.as_ptr().add(i) as *const u16).read_unaligned());
            return dst.add(2);
        }
        #[cfg(target_endian = "little")]
        {
            if n < 100_000_000 {
                return write_bcd8_trimmed(dst, n);
            }
            if n < 10_000_000_000_000_000 {
                let hi = ((u128::from(n) * 0xabcc_7711_8461_cefdu128) >> 90) as u64;
                let p = write_bcd8_trimmed(dst, hi);
                return write_bcd8_full(p, n - hi * 100_000_000);
            }
            let hi = n / 100_000_000;
            let hi2 = ((u128::from(hi) * 0xabcc_7711_8461_cefdu128) >> 90) as u64;
            let p1 = write_bcd8_trimmed(dst, hi2);
            let p2 = write_bcd8_full(p1, hi - hi2 * 100_000_000);
            write_bcd8_full(p2, n - hi * 100_000_000)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let (mut n, mut buf, mut pos) = (n, [0u8; 20], 20usize);
            while n >= 100 {
                let rem = (n % 100) as usize * 2;
                n /= 100;
                pos -= 2;
                buf[pos..pos + 2].copy_from_slice(&DIGITS2[rem..rem + 2]);
            }
            if n >= 10 {
                let i = n as usize * 2;
                pos -= 2;
                buf[pos..pos + 2].copy_from_slice(&DIGITS2[i..i + 2]);
            } else {
                pos -= 1;
                buf[pos] = b'0' + n as u8;
            }
            core::ptr::copy_nonoverlapping(buf.as_ptr().add(pos), dst, 20 - pos);
            dst.add(20 - pos)
        }
    }
}
#[inline(always)]
unsafe fn write_escape_unchecked(p: *mut u8, b: u8) -> *mut u8 {
    unsafe {
        if let Some(second) = simple_esc_byte(b) {
            *p = b'\\';
            *p.add(1) = second;
            p.add(2)
        } else {
            (p as *mut u32).write_unaligned(u32::from_le_bytes(*b"\\u00"));
            *p.add(4) = HEX_UPPER[(b >> 4) as usize];
            *p.add(5) = HEX_UPPER[(b & 0xF) as usize];
            p.add(6)
        }
    }
}
#[cold]
#[inline(never)]
unsafe fn bail_to_slow<const COLON: bool>(
    out: &mut RawBuf<'_>,
    p: *mut u8,
    src: *const u8,
    rem: usize,
    first: usize,
) {
    unsafe {
        if first > 0 {
            core::ptr::copy_nonoverlapping(src, p, first);
        }
        out.ptr = p.add(first);
        write_quoted_escape_slow::<COLON, false>(
            out,
            core::slice::from_raw_parts(src.add(first), rem - first),
        );
    }
}
#[cold]
#[inline(never)]
fn write_quoted_escape_slow<const COLON: bool, const NEED_OPEN: bool>(
    out: &mut RawBuf<'_>,
    mut rest: &[u8],
) {
    out.ensure(rest.len().saturating_mul(6) + 4);
    unsafe {
        let mut p = out.ptr;
        if NEED_OPEN {
            *p = b'"';
            p = p.add(1);
        }
        while let Some(rel) = find_next_escape(rest) {
            if rel > 0 {
                core::ptr::copy_nonoverlapping(rest.as_ptr(), p, rel);
                p = p.add(rel);
            }
            p = write_escape_unchecked(p, rest[rel]);
            rest = &rest[rel + 1..];
        }
        if !rest.is_empty() {
            core::ptr::copy_nonoverlapping(rest.as_ptr(), p, rest.len());
            p = p.add(rest.len());
        }
        finish_quote::<COLON>(out, p);
    }
}
#[inline(always)]
unsafe fn finish_quoted_tail<const COLON: bool>(out: &mut RawBuf<'_>, mut p: *mut u8, tail: &[u8]) {
    unsafe {
        for (idx, &b) in tail.iter().enumerate() {
            if needs_escape_byte(b) {
                out.ptr = p;
                write_quoted_escape_slow::<COLON, false>(out, &tail[idx..]);
                return;
            }
            *p = b;
            p = p.add(1);
        }
        finish_quote::<COLON>(out, p);
    }
}
#[inline]
fn write_comma_nl_indent(out: &mut RawBuf<'_>, need_comma: bool, indent: usize) {
    let spaces = indent * 2;
    out.ensure(spaces + 4);
    unsafe {
        let mut p = out.ptr;
        if need_comma {
            *p = b',';
            p = p.add(1);
        }
        *p = b'\n';
        core::ptr::write_bytes(p.add(1), b' ', spaces);
        out.ptr = p.add(1 + spaces);
    }
}
#[inline(always)]
fn write_quoted_generic<const COLON: bool>(out: &mut RawBuf<'_>, bytes: &[u8]) {
    let len = bytes.len();
    out.ensure(len + 4);
    unsafe {
        let (mut p, mut i) = (out.ptr, 0usize);
        *p = b'"';
        p = p.add(1);
        while i + 8 <= len {
            let w = u64::from_le((bytes.as_ptr().add(i) as *const u64).read_unaligned());
            let m = swar_has_escape_le(w);
            if m != 0 {
                return bail_to_slow::<COLON>(
                    out,
                    p,
                    bytes.as_ptr().add(i),
                    len - i,
                    (m.trailing_zeros() >> 3) as usize,
                );
            }
            (p as *mut u64).write_unaligned(w.to_le());
            p = p.add(8);
            i += 8;
        }
        finish_quoted_tail::<COLON>(out, p, &bytes[i..]);
    }
}
#[inline(always)]
unsafe fn write_quoted_mode<const COLON: bool, const MODE: u8>(out: &mut RawBuf<'_>, s: &str) {
    let bytes = s.as_bytes();
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if MODE == MODE_AVX512 {
        unsafe { x86_esc::write_quoted_avx512::<COLON>(out, bytes) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if MODE == MODE_AVX2 && bytes.len() >= 32 {
        unsafe { x86_esc::write_quoted_avx2::<COLON>(out, bytes) };
        return;
    }
    if bytes.len() >= 16 && find_next_escape(bytes).is_some() {
        write_quoted_escape_slow::<COLON, true>(out, bytes);
        return;
    }
    write_quoted_generic::<COLON>(out, bytes);
}
#[inline(always)]
unsafe fn batch_step<const STRIDE: usize>(
    out: &mut RawBuf<'_>,
    mut p: *mut u8,
    n: usize,
) -> *mut u8 {
    unsafe {
        if (n & 63) == 0 && n > 0 {
            out.ptr = p;
            out.ensure(64 * STRIDE + 16);
            p = out.ptr;
        }
        if n > 0 {
            *p = b',';
            p = p.add(1);
        }
        p
    }
}
macro_rules! batch_num_loop {
    ($out:expr, $max_n:expr, $stride:expr, $guard:expr, |$p:ident, $n:ident| $step:stmt) => {{
        $out.ensure($max_n * $stride + 16);
        let (mut $p, mut $n) = ($out.ptr, 0usize);
        while $guard {
            $step
            $n += 1;
        }
        $out.ptr = $p;
        $n
    }};
}
#[inline(always)]
unsafe fn serialize_value_impl<const PRETTY: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    v: Value,
    arena: &Arena,
    strings: &[String],
    indent: usize,
) {
    match v {
        Value::Null => out.write_bytes_short(b"null"),
        Value::Bool(b) => out.write_bytes_short(if b { b"true" } else { b"false" }),
        Value::Number(Number::I64(i)) => out.write_i64_raw(i),
        Value::Number(Number::U64(u)) => out.write_u64_raw(u),
        Value::Number(Number::F64(f)) => out.write_f64_raw(f),
        Value::String(idx) => unsafe { write_quoted_mode::<false, MODE>(out, &strings[idx]) },
        Value::Array(idx) => {
            let items = arena.get_array(idx);
            if items.is_empty() {
                out.write_bytes_short(b"[]");
                return;
            }
            if !PRETTY {
                out.write_byte(b'[');
                let mut i = match items[0] {
                    Value::Number(Number::F64(_)) => {
                        batch_num_loop!(out, items.len().min(64), 41, n < items.len(), |p, n| {
                            let Value::Number(Number::F64(f)) = items[n] else {
                                break;
                            };
                            p = unsafe { write_f64_raw(batch_step::<41>(out, p, n), f) };
                        })
                    }
                    Value::Number(Number::I64(_) | Number::U64(_)) => {
                        batch_num_loop!(out, items.len().min(64), 24, n < items.len(), |p, n| {
                            p = match unsafe { *items.get_unchecked(n) } {
                                Value::Number(Number::I64(v)) => unsafe {
                                    write_i64_ptr(batch_step::<24>(out, p, n), v)
                                },
                                Value::Number(Number::U64(v)) => unsafe {
                                    write_u64_ptr(batch_step::<24>(out, p, n), v)
                                },
                                _ => break,
                            };
                        })
                    }
                    _ => 0,
                };
                while i < items.len() {
                    if i > 0 {
                        out.write_byte(b',');
                    }
                    unsafe {
                        serialize_value_impl::<false, MODE>(out, items[i], arena, strings, indent)
                    };
                    i += 1;
                }
                out.write_byte(b']');
            } else {
                out.write_bytes_short(b"[\n");
                for (i, &item) in items.iter().enumerate() {
                    write_comma_nl_indent(out, i > 0, indent + 1);
                    unsafe {
                        serialize_value_impl::<true, MODE>(out, item, arena, strings, indent + 1)
                    };
                }
                write_comma_nl_indent(out, false, indent);
                out.write_byte(b']');
            }
        }
        Value::Object(idx) => {
            let obj = arena.get_object(idx);
            if obj.is_empty() {
                out.write_bytes_short(b"{}");
                return;
            }
            out.write_bytes_short(if PRETTY { b"{\n" } else { b"{" });
            for (i, (&k_idx, &val)) in obj.iter().enumerate() {
                if PRETTY {
                    write_comma_nl_indent(out, i > 0, indent + 1);
                } else if i > 0 {
                    out.write_byte(b',');
                }
                unsafe { write_quoted_mode::<true, MODE>(out, &strings[k_idx]) };
                if PRETTY {
                    out.write_byte(b' ');
                }
                unsafe {
                    serialize_value_impl::<PRETTY, MODE>(
                        out,
                        val,
                        arena,
                        strings,
                        indent + usize::from(PRETTY),
                    )
                };
            }
            if PRETTY {
                write_comma_nl_indent(out, false, indent);
            }
            out.write_byte(b'}');
        }
    }
}
macro_rules! dispatch_ser {
    ($out:expr, $est:expr, ($($arg:ident : $ty:ty),+), |$raw:ident, $m:ident| $call:expr) => {{
        let mut $raw = RawBuf::new($out, $est);
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if detect::avx512bw() && detect::bmi2_popcnt() {
            #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
            unsafe fn run_512<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_AVX512; unsafe { $call }; }
            unsafe { run_512::<PRETTY>(&mut $raw, $($arg),+) };
            $raw.finish();
            return;
        }
        #[cfg(all(any(target_arch = "x86_64", target_arch = "x86"), target_feature = "sse2"))]
        if detect::avx2() {
            #[target_feature(enable = "avx2")]
            unsafe fn run_avx2<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_AVX2; unsafe { $call }; }
            unsafe { run_avx2::<PRETTY>(&mut $raw, $($arg),+) };
            $raw.finish();
            return;
        }
        unsafe fn run_gen<const P: bool>($raw: &mut RawBuf<'_>, $($arg: $ty),+) { const $m: u8 = MODE_GENERIC; unsafe { $call }; }
        unsafe { run_gen::<PRETTY>(&mut $raw, $($arg),+) };
        $raw.finish();
    }};
}
pub(crate) fn serialize_arena_into<const PRETTY: bool>(v: Value, arena: &Arena, out: &mut Vec<u8>) {
    let hint = arena.size_hint();
    let est = if PRETTY { hint.saturating_mul(2) } else { hint }.max(64);
    let strings = arena.strings();
    dispatch_ser!(out, est, (v: Value, arena: &Arena, strings: &[String]), |raw, M| serialize_value_impl::<P, M>(raw, v, arena, strings, 0));
}
#[inline(always)]
unsafe fn write_tape_str_word<const COLON: bool, const MODE: u8>(
    out: &mut RawBuf<'_>,
    words: &[u64],
    idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) -> usize {
    unsafe {
        let (w, tag) = (*words.get_unchecked(idx), *words.get_unchecked(idx) >> 60);
        let is_long = tag >= TAG_STR_BORROWED_LONG;
        let (s, len) = if is_long {
            let w2 = *words.get_unchecked(idx + 1);
            ((w2 as u32) as usize, (w2 >> 32) as usize)
        } else {
            ((w as u32) as usize, ((w >> 32) & LEN28_MASK) as usize)
        };
        if tag == TAG_STR_BORROWED || tag == TAG_STR_BORROWED_LONG {
            out.write_quoted_borrowed::<COLON>(input_bytes, s, len);
        } else {
            write_quoted_mode::<COLON, MODE>(
                out,
                core::str::from_utf8_unchecked(string_buf.get_unchecked(s..s + len)),
            );
        }
        idx + 1 + usize::from(is_long)
    }
}
#[inline(always)]
unsafe fn serialize_tape_node<const MODE: u8>(
    out: &mut RawBuf<'_>,
    words: &[u64],
    idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) -> usize {
    unsafe {
        let w = *words.get_unchecked(idx);
        match w >> 60 {
            TAG_NULL => {
                out.write_bytes_short(b"null");
                idx + 1
            }
            TAG_FALSE => {
                out.write_bytes_short(b"false");
                idx + 1
            }
            TAG_TRUE => {
                out.write_bytes_short(b"true");
                idx + 1
            }
            TAG_I64_INLINE => {
                out.write_i64_raw(((w as i64) << 4) >> 4);
                idx + 1
            }
            TAG_I64_EXT => {
                out.write_i64_raw(*words.get_unchecked(idx + 1) as i64);
                idx + 2
            }
            TAG_U64_EXT => {
                out.write_u64_raw(*words.get_unchecked(idx + 1));
                idx + 2
            }
            TAG_F64 => {
                out.write_f64_raw(f64::from_bits(*words.get_unchecked(idx + 1)));
                idx + 2
            }
            TAG_STR_BORROWED | TAG_STR_OWNED | TAG_STR_BORROWED_LONG | TAG_STR_OWNED_LONG => {
                write_tape_str_word::<false, MODE>(out, words, idx, input_bytes, string_buf)
            }
            TAG_ARRAY => {
                let (end, mut cur) = ((w as u32) as usize, idx + 1);
                if cur >= end {
                    out.write_bytes_short(b"[]");
                    return end;
                }
                out.write_byte(b'[');
                let first_tag = *words.get_unchecked(cur) >> 60;
                let mut need_comma = if first_tag == TAG_F64 {
                    batch_num_loop!(
                        out,
                        64,
                        41,
                        cur < end && (*words.get_unchecked(cur) >> 60) == TAG_F64,
                        |p, n| {
                            p = write_f64_raw(
                                batch_step::<41>(out, p, n),
                                f64::from_bits(*words.get_unchecked(cur + 1)),
                            );
                            cur += 2;
                        }
                    ) > 0
                } else if first_tag == TAG_I64_INLINE {
                    batch_num_loop!(out, 64, 24, cur < end, |p, n| {
                        let ew = *words.get_unchecked(cur);
                        if (ew >> 60) != TAG_I64_INLINE {
                            break;
                        }
                        p = write_i64_ptr(batch_step::<24>(out, p, n), ((ew as i64) << 4) >> 4);
                        cur += 1;
                    }) > 0
                } else {
                    false
                };
                while cur < end {
                    if need_comma {
                        out.write_byte(b',');
                    }
                    need_comma = true;
                    cur = serialize_tape_node::<MODE>(out, words, cur, input_bytes, string_buf);
                }
                out.write_byte(b']');
                end
            }
            _ => {
                let (end, mut cur) = ((w as u32) as usize, idx + 1);
                if cur >= end {
                    out.write_bytes_short(b"{}");
                    return end;
                }
                out.write_byte(b'{');
                let mut first = true;
                while cur < end {
                    if !first {
                        out.write_byte(b',');
                    }
                    first = false;
                    cur =
                        write_tape_str_word::<true, MODE>(out, words, cur, input_bytes, string_buf);
                    cur = serialize_tape_node::<MODE>(out, words, cur, input_bytes, string_buf);
                }
                out.write_byte(b'}');
                end
            }
        }
    }
}
fn tape_est(tape: &Tape<'_>, start_idx: usize) -> usize {
    let words = &tape.words;
    if start_idx == 0 {
        tape.input.len().saturating_add(16).max(64)
    } else if (words[start_idx] >> 61) == 3 {
        (words[start_idx] as u32 as usize)
            .saturating_sub(start_idx)
            .saturating_mul(8)
            .max(64)
    } else {
        64
    }
}
pub(crate) fn serialize_tape_into(tape: &Tape<'_>, start_idx: usize, out: &mut Vec<u8>) {
    let words = &tape.words;
    if start_idx >= words.len() {
        return;
    }
    let (est, input_bytes, string_buf) = (
        tape_est(tape, start_idx),
        tape.input.as_bytes(),
        &tape.string_buf,
    );
    const PRETTY: bool = false;
    dispatch_ser!(
        out, est, (words: &[u64], start_idx: usize, input_bytes: &[u8], string_buf: &[u8]),
        |raw, M| { let _ = serialize_tape_node::<M>(raw, words, start_idx, input_bytes, string_buf); }
    );
}
pub(crate) fn serialize_tape_string(tape: &Tape<'_>, start_idx: usize) -> String {
    if start_idx >= tape.words.len() {
        return String::new();
    }
    let mut out = Vec::with_capacity(tape_est(tape, start_idx).saturating_add(128));
    serialize_tape_into(tape, start_idx, &mut out);
    unsafe { String::from_utf8_unchecked(out) }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    fn push_int_bytes(out: &mut Vec<u8>, neg: bool, abs: u64) {
        let mut r = RawBuf::new(out, 24);
        if neg {
            r.write_byte(b'-');
        }
        r.write_u64_raw(abs);
        r.finish();
    }
    fn push_f64_bytes(out: &mut Vec<u8>, v: f64) {
        let mut r = RawBuf::new(out, F64_BUF_SLACK);
        r.write_f64_raw(v);
        r.finish();
    }
    #[test]
    fn find_next_escape_agrees_across_swar_simd_and_all_256_bytes() {
        for byte in 0..=255u8 {
            let want = needs_escape_byte(byte);
            for lane in 0..8usize {
                let mut w = *b"aaaaaaaa";
                w[lane] = byte;
                assert_eq!(find_next_escape_swar(&w), want.then_some(lane));
            }
        }
        for len in [0, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 131] {
            let mut buf = alloc::vec![b'x'; len];
            assert_eq!(find_next_escape(&buf), None);
            if len > 0 {
                for &(pos, byte) in &[(len - 1, 0x1F), (len / 2, b'"')] {
                    buf[pos] = byte;
                    assert_eq!(find_next_escape(&buf), Some(pos));
                    #[cfg(all(
                        any(target_arch = "x86_64", target_arch = "x86"),
                        target_feature = "sse2"
                    ))]
                    assert_eq!(unsafe { x86_esc::find_sse2(&buf) }, Some(pos));
                }
            }
        }
    }
    #[test]
    fn push_int_and_f64_bytes_match_std_debug() {
        let mut buf = Vec::new();
        for n in [0i64, 1, -1, 9, 10, -10, 99, 100, -999, i64::MIN, i64::MAX] {
            buf.clear();
            push_int_bytes(&mut buf, n < 0, n.unsigned_abs());
            assert_eq!(core::str::from_utf8(&buf).unwrap(), format!("{n}"));
        }
        #[rustfmt::skip]
        const U64S: &[u64] = &[0, 1, 9, 10, 99, 100, 99_999_999, 100_000_000, 342_742_596, 1_372_701_600_000, 9_999_999_999_999_999, 10_000_000_000_000_000, 505_874_924_095_815_681, u64::MAX];
        for &u in U64S {
            buf.clear();
            push_int_bytes(&mut buf, false, u);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), format!("{u}"));
        }
        #[rustfmt::skip]
        const F64S: &[f64] = &[0.0, -0.0, 1.0, -1.0, 0.1, 0.25, -2.5, 3.75, 0.0001, 0.00001, 123456.789, 1e10, 1e15, f64::MAX, f64::MIN, 5e-324, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for &v in F64S {
            buf.clear();
            push_f64_bytes(&mut buf, v);
            let want = if v.is_finite() {
                format!("{v:?}")
            } else {
                String::from("null")
            };
            assert_eq!(core::str::from_utf8(&buf).unwrap(), want, "v={v:?}");
        }
    }
    #[test]
    #[should_panic]
    fn serialize_value_out_of_bounds_string_index_panics_safely() {
        let mut a = Arena::new();
        a.set_root(Value::String(999_999));
        let mut out = Vec::new();
        serialize_arena_into::<false>(a.root(), &a, &mut out);
    }
}
