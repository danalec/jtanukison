// SPDX-License-Identifier: Apache-2.0

//! Fast SIMD/SWAR JSON string escaping and `no_std` integer/float byte
//! formatting for [`crate::to_string`] and [`crate::to_string_pretty`].

use alloc::string::String;
use alloc::vec::Vec;

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::detect;
use crate::dtoa::{F64_BUF_SLACK, to_bcd8, write_f64_raw};
use crate::tape::{
    LEN28_MASK, TAG_ARRAY, TAG_F64, TAG_FALSE, TAG_I64_EXT, TAG_I64_INLINE, TAG_NULL,
    TAG_STR_BORROWED, TAG_STR_BORROWED_LONG, TAG_STR_OWNED, TAG_STR_OWNED_LONG, TAG_TRUE,
    TAG_U64_EXT, Tape,
};
use crate::value::{Arena, Number, Value};

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

#[cfg(not(target_endian = "little"))]
#[rustfmt::skip]
const DIGIT_PAIRS: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

#[inline(always)]
fn needs_escape_byte(b: u8) -> bool {
    b < 0x20 || b == b'"' || b == b'\\'
}

#[inline]
fn swar_has_escape_le(w: u64) -> u64 {
    let has_lt_20 = w.wrapping_sub(0x2020_2020_2020_2020) & !w & 0x8080_8080_8080_8080;
    let xq = w ^ 0x2222_2222_2222_2222;
    let has_q = xq.wrapping_sub(0x0101_0101_0101_0101) & !xq & 0x8080_8080_8080_8080;
    let xb = w ^ 0x5C5C_5C5C_5C5C_5C5C;
    let has_b = xb.wrapping_sub(0x0101_0101_0101_0101) & !xb & 0x8080_8080_8080_8080;
    has_lt_20 | has_q | has_b
}

#[inline]
fn find_next_escape_swar(bytes: &[u8]) -> Option<usize> {
    let mut at = 0usize;
    while at + 8 <= bytes.len() {
        // SAFETY: `at + 8 <= bytes.len()`.
        let w = u64::from_le(unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() });
        let m = swar_has_escape_le(w);
        if m != 0 {
            return Some(at + (m.trailing_zeros() >> 3) as usize);
        }
        at += 8;
    }
    while at < bytes.len() {
        if needs_escape_byte(bytes[at]) {
            return Some(at);
        }
        at += 1;
    }
    None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn find_next_escape_avx512(bytes: &[u8]) -> Option<usize> {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512BW/F enabled; `at + 64 <= bytes.len()`.
    unsafe {
        let ctrl = _mm512_set1_epi8(0x20);
        let q = _mm512_set1_epi8(b'"' as i8);
        let bs = _mm512_set1_epi8(b'\\' as i8);
        let mut at = 0usize;
        while at + 64 <= bytes.len() {
            let v = _mm512_loadu_si512(bytes.as_ptr().add(at) as *const __m512i);
            let m = _mm512_cmplt_epu8_mask(v, ctrl)
                | _mm512_cmpeq_epi8_mask(v, q)
                | _mm512_cmpeq_epi8_mask(v, bs);
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        find_next_escape_swar(&bytes[at..]).map(|p| at + p)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn find_next_escape_avx2(bytes: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: AVX2 enabled; `at + 32 <= bytes.len()`.
    unsafe {
        let ctrl_limit = _mm256_set1_epi8(0x1F);
        let q = _mm256_set1_epi8(b'"' as i8);
        let bs = _mm256_set1_epi8(b'\\' as i8);
        let mut at = 0usize;
        while at + 32 <= bytes.len() {
            let v = _mm256_loadu_si256(bytes.as_ptr().add(at) as *const __m256i);
            let lteq_1f = _mm256_cmpeq_epi8(_mm256_max_epu8(v, ctrl_limit), ctrl_limit);
            let eq = _mm256_or_si256(
                lteq_1f,
                _mm256_or_si256(_mm256_cmpeq_epi8(v, q), _mm256_cmpeq_epi8(v, bs)),
            );
            let m = _mm256_movemask_epi8(eq) as u32;
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 32;
        }
        find_next_escape_swar(&bytes[at..]).map(|p| at + p)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "sse2")]
unsafe fn find_next_escape_sse2(bytes: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled; `at + 16 <= bytes.len()`.
    unsafe {
        let ctrl_limit = _mm_set1_epi8(0x1F);
        let q = _mm_set1_epi8(b'"' as i8);
        let bs = _mm_set1_epi8(b'\\' as i8);
        let mut at = 0usize;
        while at + 16 <= bytes.len() {
            let v = _mm_loadu_si128(bytes.as_ptr().add(at) as *const __m128i);
            let lteq_1f = _mm_cmpeq_epi8(_mm_max_epu8(v, ctrl_limit), ctrl_limit);
            let eq = _mm_or_si128(
                lteq_1f,
                _mm_or_si128(_mm_cmpeq_epi8(v, q), _mm_cmpeq_epi8(v, bs)),
            );
            let m = _mm_movemask_epi8(eq) as u32;
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 16;
        }
        find_next_escape_swar(&bytes[at..]).map(|p| at + p)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn find_next_escape_neon(bytes: &[u8]) -> Option<usize> {
    use core::arch::aarch64::*;
    // SAFETY: ARM64 `neon` enabled; `at + 16 <= bytes.len()`.
    unsafe {
        let ctrl = vdupq_n_u8(0x20);
        let q = vdupq_n_u8(b'"');
        let bs = vdupq_n_u8(b'\\');
        let mut at = 0usize;
        while at + 16 <= bytes.len() {
            let v = vld1q_u8(bytes.as_ptr().add(at));
            let m = vorrq_u8(vcltq_u8(v, ctrl), vorrq_u8(vceqq_u8(v, q), vceqq_u8(v, bs)));
            if vmaxvq_u8(m) != 0 {
                let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(m));
                let bits = vget_lane_u64::<0>(vreinterpret_u64_u8(nib));
                return Some(at + (bits.trailing_zeros() >> 2) as usize);
            }
            at += 16;
        }
        find_next_escape_swar(&bytes[at..]).map(|p| at + p)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn find_next_escape_wasm(bytes: &[u8]) -> Option<usize> {
    use core::arch::wasm32::*;
    let ctrl = u8x16_splat(0x20);
    let q = u8x16_splat(b'"');
    let bs = u8x16_splat(b'\\');
    let mut at = 0usize;
    while at + 16 <= bytes.len() {
        // SAFETY: `at + 16 <= bytes.len()`.
        let v = unsafe { v128_load(bytes.as_ptr().add(at) as *const v128) };
        let eq = v128_or(u8x16_lt(v, ctrl), v128_or(u8x16_eq(v, q), u8x16_eq(v, bs)));
        let m = u8x16_bitmask(eq);
        if m != 0 {
            return Some(at + m.trailing_zeros() as usize);
        }
        at += 16;
    }
    find_next_escape_swar(&bytes[at..]).map(|p| at + p)
}

/// Byte offset of the first byte in `bytes` that requires JSON string escaping
/// (`< 0x20`, `"`, or `\`), accelerated via AVX-512BW / AVX2 / SSE2 / NEON / WASM / SWAR.
#[inline]
#[must_use]
pub(crate) fn find_next_escape(bytes: &[u8]) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if bytes.len() >= 64 && detect::avx512bw() {
        // SAFETY: `avx512bw` verified by runtime probe.
        return unsafe { find_next_escape_avx512(bytes) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if bytes.len() >= 32 && detect::avx2() {
            // SAFETY: `avx2` verified by runtime probe.
            return unsafe { find_next_escape_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 baseline on x86_64 and `target_feature = "sse2"` on x86.
            return unsafe { find_next_escape_sse2(bytes) };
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

#[inline]
pub(crate) fn escape_seq(b: u8, buf: &mut [u8; 6]) -> &[u8] {
    match b {
        b'"' => b"\\\"",
        b'\\' => b"\\\\",
        b'\n' => b"\\n",
        b'\r' => b"\\r",
        b'\t' => b"\\t",
        0x08 => b"\\b",
        0x0C => b"\\f",
        _ => {
            buf[0] = b'\\';
            buf[1] = b'u';
            buf[2] = b'0';
            buf[3] = b'0';
            buf[4] = HEX_UPPER[(b >> 4) as usize];
            buf[5] = HEX_UPPER[(b & 0xF) as usize];
            buf
        }
    }
}

/// Raw cursor writer over a growable `Vec<u8>` avoiding per-byte bounds checks.
struct RawBuf<'a> {
    vec: &'a mut Vec<u8>,
    ptr: *mut u8,
    end: *mut u8,
}

impl<'a> RawBuf<'a> {
    #[inline]
    fn new(vec: &'a mut Vec<u8>, extra_hint: usize) -> Self {
        let base_len = vec.len();
        vec.reserve(extra_hint.saturating_add(128));
        // SAFETY: `vec.as_mut_ptr().add(base_len)` is within allocated capacity.
        let ptr = unsafe { vec.as_mut_ptr().add(base_len) };
        let end = unsafe { vec.as_mut_ptr().add(vec.capacity()) };
        Self { vec, ptr, end }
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
        // SAFETY: `written` bytes up to `self.ptr` have been initialized.
        unsafe { self.vec.set_len(written) };
        self.vec.reserve(need.saturating_add(128));
        self.ptr = unsafe { self.vec.as_mut_ptr().add(written) };
        self.end = unsafe { self.vec.as_mut_ptr().add(self.vec.capacity()) };
    }

    #[inline(always)]
    unsafe fn write_byte_unchecked(&mut self, b: u8) {
        // SAFETY: caller ensured at least 1 byte.
        unsafe {
            *self.ptr = b;
            self.ptr = self.ptr.add(1);
        }
    }

    #[inline(always)]
    fn write_byte(&mut self, b: u8) {
        self.ensure(1);
        // SAFETY: just ensured 1 byte.
        unsafe { self.write_byte_unchecked(b) };
    }

    #[inline(always)]
    fn write_bytes_short(&mut self, s: &[u8]) {
        self.ensure(s.len());
        // SAFETY: just ensured `s.len()` bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(s.as_ptr(), self.ptr, s.len());
            self.ptr = self.ptr.add(s.len());
        }
    }

    #[inline(always)]
    fn write_u64_raw(&mut self, n: u64) {
        self.ensure(24);
        // SAFETY: just ensured 24 writable bytes at `self.ptr`.
        unsafe {
            self.ptr = write_u64_ptr(self.ptr, n);
        }
    }

    #[inline(always)]
    fn write_i64_raw(&mut self, n: i64) {
        self.ensure(24);
        // SAFETY: just ensured 24 writable bytes at `self.ptr`.
        unsafe {
            if n < 0 {
                *self.ptr = b'-';
                self.ptr = self.ptr.add(1);
            }
            self.ptr = write_u64_ptr(self.ptr, n.unsigned_abs());
        }
    }

    #[inline]
    fn write_f64_raw(&mut self, v: f64) {
        self.ensure(F64_BUF_SLACK);
        // SAFETY: `ensure(F64_BUF_SLACK)` guarantees >= 40 writable bytes at `self.ptr`.
        unsafe {
            self.ptr = write_f64_raw(self.ptr, v);
        }
    }

    #[inline(always)]
    unsafe fn write_quoted_borrowed<const COLON: bool>(
        &mut self,
        input_bytes: &[u8],
        start: usize,
        len: usize,
    ) {
        let copy_len = len + 2;
        self.ensure(copy_len + 2);
        // SAFETY: `start >= 1` (`start - 1` is opening `"`), `start + len < input_bytes.len()`
        // (`start + len` is closing `"`), and `ensure` guarantees room for `"..."` + `:`.
        unsafe {
            core::ptr::copy_nonoverlapping(input_bytes.as_ptr().add(start - 1), self.ptr, copy_len);
            self.ptr = self.ptr.add(copy_len);
            if COLON {
                *self.ptr = b':';
                self.ptr = self.ptr.add(1);
            }
        }
    }

    #[inline]
    fn finish(self) {
        let written = (self.ptr as usize) - (self.vec.as_ptr() as usize);
        // SAFETY: all bytes up to `written` were initialized.
        unsafe { self.vec.set_len(written) };
    }
}

/// Write decimal `n` directly to `dst` (requires at least 20 writable bytes at `dst`).
#[inline(always)]
unsafe fn write_u64_ptr(dst: *mut u8, n: u64) -> *mut u8 {
    // SAFETY: caller guarantees >= 20 writable bytes at `dst`.
    unsafe {
        if n < 10 {
            *dst = b'0' + n as u8;
            return dst.add(1);
        }
        #[cfg(target_endian = "little")]
        {
            if n < 100_000_000 {
                let bcd = to_bcd8(n);
                let skip = (bcd.trailing_zeros() >> 3) as usize;
                let ascii = bcd.wrapping_add(0x3030_3030_3030_3030) >> (skip * 8);
                (dst as *mut u64).write_unaligned(ascii.to_le());
                return dst.add(8 - skip);
            }
            if n < 10_000_000_000_000_000 {
                let hi = ((u128::from(n) * 0xabcc_7711_8461_cefdu128) >> 90) as u64;
                let lo = n - hi * 100_000_000;
                let hi_bcd = to_bcd8(hi);
                let skip = (hi_bcd.trailing_zeros() >> 3) as usize;
                let hi_ascii = hi_bcd.wrapping_add(0x3030_3030_3030_3030) >> (skip * 8);
                (dst as *mut u64).write_unaligned(hi_ascii.to_le());
                let p = dst.add(8 - skip);
                let lo_ascii = to_bcd8(lo).wrapping_add(0x3030_3030_3030_3030);
                (p as *mut u64).write_unaligned(lo_ascii.to_le());
                return p.add(8);
            }
            // 17..=20 digits: split once at 10^8 so `hi` is 9..=12 digits.
            let hi = n / 100_000_000;
            let lo = n - hi * 100_000_000;
            let hi2 = ((u128::from(hi) * 0xabcc_7711_8461_cefdu128) >> 90) as u64;
            let lo2 = hi - hi2 * 100_000_000;
            let hi2_bcd = to_bcd8(hi2);
            let skip = (hi2_bcd.trailing_zeros() >> 3) as usize;
            let hi2_ascii = hi2_bcd.wrapping_add(0x3030_3030_3030_3030) >> (skip * 8);
            (dst as *mut u64).write_unaligned(hi2_ascii.to_le());
            let p1 = dst.add(8 - skip);
            let lo2_ascii = to_bcd8(lo2).wrapping_add(0x3030_3030_3030_3030);
            (p1 as *mut u64).write_unaligned(lo2_ascii.to_le());
            let p2 = p1.add(8);
            let lo_ascii = to_bcd8(lo).wrapping_add(0x3030_3030_3030_3030);
            (p2 as *mut u64).write_unaligned(lo_ascii.to_le());
            p2.add(8)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut n = n;
            let mut buf = [0u8; 20];
            let mut pos = 20usize;
            while n >= 100 {
                let rem = (n % 100) as usize;
                n /= 100;
                pos -= 2;
                let idx = rem * 2;
                buf[pos] = DIGIT_PAIRS[idx];
                buf[pos + 1] = DIGIT_PAIRS[idx + 1];
            }
            if n >= 10 {
                let idx = (n as usize) * 2;
                pos -= 2;
                buf[pos] = DIGIT_PAIRS[idx];
                buf[pos + 1] = DIGIT_PAIRS[idx + 1];
            } else {
                pos -= 1;
                buf[pos] = b'0' + n as u8;
            }
            let len = 20 - pos;
            core::ptr::copy_nonoverlapping(buf.as_ptr().add(pos), dst, len);
            dst.add(len)
        }
    }
}

/// Format an unsigned 64-bit integer directly into `out`.
#[cfg(test)]
#[inline]
pub(crate) fn push_u64_bytes(out: &mut Vec<u8>, n: u64) {
    out.reserve(24);
    let len = out.len();
    // SAFETY: `out.reserve(24)` guarantees >= 24 writable bytes past `len`.
    unsafe {
        let base = out.as_mut_ptr().add(len);
        let end = write_u64_ptr(base, n);
        out.set_len(len + (end as usize - base as usize));
    }
}

/// Format a signed 64-bit integer directly into `out`.
#[cfg(test)]
#[inline]
pub(crate) fn push_i64_bytes(out: &mut Vec<u8>, n: i64) {
    out.reserve(24);
    let len = out.len();
    // SAFETY: `out.reserve(24)` guarantees >= 24 writable bytes past `len`.
    unsafe {
        let base = out.as_mut_ptr().add(len);
        let mut p = base;
        if n < 0 {
            *p = b'-';
            p = p.add(1);
        }
        let end = write_u64_ptr(p, n.unsigned_abs());
        out.set_len(len + (end as usize - base as usize));
    }
}

/// Format an `f64` identically to shortest roundtrip JSON notation.
#[cfg(test)]
#[inline]
pub(crate) fn push_f64_bytes(out: &mut Vec<u8>, v: f64) {
    out.reserve(F64_BUF_SLACK);
    let len = out.len();
    // SAFETY: `out.reserve(F64_BUF_SLACK)` guarantees >= 40 writable bytes past `len`.
    unsafe {
        let base = out.as_mut_ptr().add(len);
        let end = write_f64_raw(base, v);
        out.set_len(len + (end as usize - base as usize));
    }
}

/// Write JSON escape sequence for `b` directly to `p` (requires >= 6 writable bytes).
#[inline(always)]
unsafe fn write_escape_unchecked(p: *mut u8, b: u8) -> *mut u8 {
    let second = match b {
        b'"' => b'"',
        b'\\' => b'\\',
        b'\n' => b'n',
        b'\r' => b'r',
        b'\t' => b't',
        0x08 => b'b',
        0x0C => b'f',
        _ => {
            // SAFETY: caller ensures >= 6 writable bytes at `p`.
            unsafe {
                *p = b'\\';
                *p.add(1) = b'u';
                *p.add(2) = b'0';
                *p.add(3) = b'0';
                *p.add(4) = *HEX_UPPER.get_unchecked((b >> 4) as usize);
                *p.add(5) = *HEX_UPPER.get_unchecked((b & 0xF) as usize);
                return p.add(6);
            }
        }
    };
    let pair = u16::from_ne_bytes([b'\\', second]);
    // SAFETY: caller ensures >= 6 writable bytes at `p`.
    unsafe {
        (p as *mut u16).write_unaligned(pair);
        p.add(2)
    }
}

#[cold]
#[inline(never)]
fn write_quoted_escape_slow<const COLON: bool>(
    out: &mut RawBuf<'_>,
    bytes: &[u8],
    first_esc: usize,
) {
    out.ensure(bytes.len().saturating_mul(6).saturating_add(8));
    // SAFETY: `out.ensure` reserved `bytes.len() * 6 + 8` bytes.
    unsafe {
        out.write_byte_unchecked(b'"');
        if first_esc > 0 {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), out.ptr, first_esc);
            out.ptr = out.ptr.add(first_esc);
        }
        out.ptr = write_escape_unchecked(out.ptr, *bytes.get_unchecked(first_esc));

        let mut start = first_esc + 1;
        while let Some(rel) = if bytes.len() - start < 16 {
            find_next_escape_swar(&bytes[start..])
        } else {
            find_next_escape(&bytes[start..])
        } {
            let i = start + rel;
            if i > start {
                let clean_len = i - start;
                core::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), out.ptr, clean_len);
                out.ptr = out.ptr.add(clean_len);
            }
            out.ptr = write_escape_unchecked(out.ptr, *bytes.get_unchecked(i));
            start = i + 1;
        }
        let tail_len = bytes.len() - start;
        if tail_len > 0 {
            core::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), out.ptr, tail_len);
            out.ptr = out.ptr.add(tail_len);
        }
        out.write_byte_unchecked(b'"');
        if COLON {
            out.write_byte_unchecked(b':');
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
#[cold]
#[inline(never)]
unsafe fn write_quoted_escape_avx512<const COLON: bool>(
    out: &mut RawBuf<'_>,
    bytes: &[u8],
    already_copied: usize,
    first_esc: usize,
) {
    use core::arch::x86_64::*;
    let len = bytes.len();
    out.ensure((len - already_copied).saturating_mul(6).saturating_add(8));
    // SAFETY: `already_copied <= first_esc < len`, caller (`write_quoted_avx512` `len > 64` path)
    // has already written opening `"` + `bytes[0..already_copied]`, and `ensure` covers expansion.
    unsafe {
        let clean0 = first_esc - already_copied;
        if clean0 > 0 {
            core::ptr::copy_nonoverlapping(bytes.as_ptr().add(already_copied), out.ptr, clean0);
            out.ptr = out.ptr.add(clean0);
        }
        out.ptr = write_escape_unchecked(out.ptr, *bytes.get_unchecked(first_esc));

        let mut start = first_esc + 1;
        if start + 64 <= len {
            let ctrl = _mm512_set1_epi8(0x20);
            let q = _mm512_set1_epi8(b'"' as i8);
            let bs = _mm512_set1_epi8(b'\\' as i8);
            while start + 64 <= len {
                let v = _mm512_loadu_si512(bytes.as_ptr().add(start) as *const __m512i);
                let m = _mm512_cmplt_epu8_mask(v, ctrl)
                    | _mm512_cmpeq_epi8_mask(v, q)
                    | _mm512_cmpeq_epi8_mask(v, bs);
                if m == 0 {
                    _mm512_storeu_si512(out.ptr as *mut __m512i, v);
                    out.ptr = out.ptr.add(64);
                    start += 64;
                } else {
                    let rel = m.trailing_zeros() as usize;
                    if rel > 0 {
                        core::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), out.ptr, rel);
                        out.ptr = out.ptr.add(rel);
                    }
                    let idx = start + rel;
                    out.ptr = write_escape_unchecked(out.ptr, *bytes.get_unchecked(idx));
                    start = idx + 1;
                }
            }
        }
        while let Some(rel) = find_next_escape_swar(&bytes[start..]) {
            if rel > 0 {
                core::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), out.ptr, rel);
                out.ptr = out.ptr.add(rel);
            }
            let idx = start + rel;
            out.ptr = write_escape_unchecked(out.ptr, *bytes.get_unchecked(idx));
            start = idx + 1;
        }
        let tail_len = len - start;
        if tail_len > 0 {
            core::ptr::copy_nonoverlapping(bytes.as_ptr().add(start), out.ptr, tail_len);
            out.ptr = out.ptr.add(tail_len);
        }
        out.write_byte_unchecked(b'"');
        if COLON {
            out.write_byte_unchecked(b':');
        }
    }
}

#[inline(always)]
fn push_indent_raw(out: &mut RawBuf<'_>, indent: usize) {
    const SPACES: [u8; 64] = [b' '; 64];
    let mut rem = indent * 2;
    while rem > 64 {
        out.write_bytes_short(&SPACES);
        rem -= 64;
    }
    if rem > 0 {
        out.write_bytes_short(&SPACES[..rem]);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
#[inline]
unsafe fn write_quoted_avx512<const COLON: bool>(out: &mut RawBuf<'_>, s: &str) {
    use core::arch::x86_64::*;
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 {
        if COLON {
            out.write_bytes_short(b"\"\":");
        } else {
            out.write_bytes_short(b"\"\"");
        }
        return;
    }
    // SAFETY: AVX-512BW/F + BMI1/2 + LZCNT + POPCNT enabled; `len > 0`.
    unsafe {
        let ctrl_20 = _mm512_set1_epi8(0x20);
        let quote_v = _mm512_set1_epi8(b'"' as i8);
        let bs_v = _mm512_set1_epi8(b'\\' as i8);

        if len <= 64 {
            out.ensure(68);
            let k = u64::MAX >> (64 - len);
            let v = _mm512_maskz_loadu_epi8(k, bytes.as_ptr() as *const i8);
            let esc = _mm512_mask_cmplt_epu8_mask(k, v, ctrl_20)
                | _mm512_mask_cmpeq_epi8_mask(k, v, quote_v)
                | _mm512_mask_cmpeq_epi8_mask(k, v, bs_v);
            if esc == 0 {
                let dst = out.ptr;
                *dst = b'"';
                _mm512_storeu_si512(dst.add(1) as *mut __m512i, v);
                *dst.add(1 + len) = b'"';
                if COLON {
                    *dst.add(2 + len) = b':';
                    out.ptr = dst.add(3 + len);
                } else {
                    out.ptr = dst.add(2 + len);
                }
                return;
            }
            write_quoted_escape_slow::<COLON>(out, bytes, esc.trailing_zeros() as usize);
            return;
        }

        // Long strings (> 64 bytes): single-pass check + copy 64B chunks, keeping
        // the already-copied clean prefix `0..at` on the rare escape fallback.
        out.ensure(len + 68);
        *out.ptr = b'"';
        out.ptr = out.ptr.add(1);
        let mut at = 0usize;
        while len - at > 64 {
            let v = _mm512_loadu_si512(bytes.as_ptr().add(at) as *const __m512i);
            let esc = _mm512_cmplt_epu8_mask(v, ctrl_20)
                | _mm512_cmpeq_epi8_mask(v, quote_v)
                | _mm512_cmpeq_epi8_mask(v, bs_v);
            if esc != 0 {
                write_quoted_escape_avx512::<COLON>(
                    out,
                    bytes,
                    at,
                    at + esc.trailing_zeros() as usize,
                );
                return;
            }
            _mm512_storeu_si512(out.ptr as *mut __m512i, v);
            out.ptr = out.ptr.add(64);
            at += 64;
        }
        let rem = len - at;
        let k = u64::MAX >> (64 - rem);
        let v = _mm512_maskz_loadu_epi8(k, bytes.as_ptr().add(at) as *const i8);
        let esc = _mm512_mask_cmplt_epu8_mask(k, v, ctrl_20)
            | _mm512_mask_cmpeq_epi8_mask(k, v, quote_v)
            | _mm512_mask_cmpeq_epi8_mask(k, v, bs_v);
        if esc != 0 {
            write_quoted_escape_avx512::<COLON>(out, bytes, at, at + esc.trailing_zeros() as usize);
            return;
        }
        _mm512_storeu_si512(out.ptr as *mut __m512i, v);
        out.ptr = out.ptr.add(rem);
        *out.ptr = b'"';
        out.ptr = out.ptr.add(1);
        if COLON {
            *out.ptr = b':';
            out.ptr = out.ptr.add(1);
        }
    }
}

#[inline(always)]
fn write_quoted_generic<const COLON: bool>(out: &mut RawBuf<'_>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if let Some(first_esc) = find_next_escape(bytes) {
        write_quoted_escape_slow::<COLON>(out, bytes, first_esc);
        return;
    }
    out.ensure(len + 4);
    // SAFETY: `ensure(len + 4)` guarantees room for `"..."` + `:`.
    unsafe {
        *out.ptr = b'"';
        if len > 0 {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), out.ptr.add(1), len);
        }
        *out.ptr.add(1 + len) = b'"';
        if COLON {
            *out.ptr.add(2 + len) = b':';
            out.ptr = out.ptr.add(len + 3);
        } else {
            out.ptr = out.ptr.add(len + 2);
        }
    }
}

#[inline(always)]
unsafe fn write_quoted_mode<const COLON: bool, const AVX512: bool>(out: &mut RawBuf<'_>, s: &str) {
    if AVX512 {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        // SAFETY: `AVX512` is only true inside `serialize_value_avx512`, which holds the AVX-512 contract.
        unsafe {
            write_quoted_avx512::<COLON>(out, s);
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        write_quoted_generic::<COLON>(out, s);
    } else {
        write_quoted_generic::<COLON>(out, s);
    }
}

#[inline(always)]
unsafe fn serialize_value_impl<const PRETTY: bool, const AVX512: bool>(
    out: &mut RawBuf<'_>,
    v: Value,
    arena: &Arena,
    strings: &[alloc::string::String],
    indent: usize,
) {
    match v {
        Value::Null => out.write_bytes_short(b"null"),
        Value::Bool(b) => out.write_bytes_short(if b { b"true" } else { b"false" }),
        Value::Number(Number::I64(i)) => out.write_i64_raw(i),
        Value::Number(Number::U64(u)) => out.write_u64_raw(u),
        Value::Number(Number::F64(f)) => out.write_f64_raw(f),
        Value::String(idx) => {
            // SAFETY: if `AVX512` is true, caller guarantees AVX-512BW + BMI2/POPCNT.
            unsafe { write_quoted_mode::<false, AVX512>(out, &strings[idx]) };
        }
        Value::Array(idx) => {
            let items = arena.get_array(idx);
            if items.is_empty() {
                out.write_bytes_short(b"[]");
                return;
            }
            if !PRETTY {
                // Tight homogeneous loops eliminate recursion & enum dispatch in hot arrays.
                if matches!(items[0], Value::Number(Number::F64(_))) {
                    if let Some(need) = items.len().checked_mul(41).and_then(|n| n.checked_add(64))
                    {
                        out.ensure(need);
                        // SAFETY: `ensure` reserved room for `[` + `items.len() * (',' + 40B)` + `]`.
                        unsafe {
                            let mut p = out.ptr;
                            *p = b'[';
                            p = p.add(1);
                            let mut i = 0usize;
                            while i < items.len() {
                                if let Value::Number(Number::F64(f)) = *items.get_unchecked(i) {
                                    if i > 0 {
                                        *p = b',';
                                        p = p.add(1);
                                    }
                                    p = write_f64_raw(p, f);
                                    i += 1;
                                } else {
                                    break;
                                }
                            }
                            out.ptr = p;
                            while i < items.len() {
                                if i > 0 {
                                    out.write_byte(b',');
                                }
                                serialize_value_impl::<false, AVX512>(
                                    out, items[i], arena, strings, indent,
                                );
                                i += 1;
                            }
                            out.write_byte(b']');
                        }
                    } else {
                        out.write_byte(b'[');
                        for (i, &item) in items.iter().enumerate() {
                            if i > 0 {
                                out.write_byte(b',');
                            }
                            // SAFETY: matches outer `AVX512` contract.
                            unsafe {
                                serialize_value_impl::<false, AVX512>(
                                    out, item, arena, strings, indent,
                                );
                            }
                        }
                        out.write_byte(b']');
                    }
                    return;
                }
                if matches!(items[0], Value::Array(_)) {
                    // Tight loop for arrays of 2D/3D coordinate pairs (`canada.json` / `marine_ik.json`).
                    out.ensure(items.len().min(4096).saturating_mul(64).saturating_add(64));
                    out.write_byte(b'[');
                    let mut i = 0usize;
                    while i < items.len() {
                        if let Value::Array(sub_idx) = items[i] {
                            let sub = arena.get_array(sub_idx);
                            if (1..=4).contains(&sub.len())
                                && sub
                                    .iter()
                                    .all(|v| matches!(v, Value::Number(Number::F64(_))))
                            {
                                out.ensure(sub.len() * 41 + 16);
                                // SAFETY: `ensure` reserved room for `,` + `[` + `sub` floats + `]`.
                                unsafe {
                                    let mut p = out.ptr;
                                    if i > 0 {
                                        *p = b',';
                                        p = p.add(1);
                                    }
                                    *p = b'[';
                                    p = p.add(1);
                                    for (j, &el) in sub.iter().enumerate() {
                                        if j > 0 {
                                            *p = b',';
                                            p = p.add(1);
                                        }
                                        if let Value::Number(Number::F64(f)) = el {
                                            p = write_f64_raw(p, f);
                                        }
                                    }
                                    *p = b']';
                                    out.ptr = p.add(1);
                                }
                                i += 1;
                                continue;
                            }
                        }
                        if i > 0 {
                            out.write_byte(b',');
                        }
                        // SAFETY: matches outer `AVX512` contract.
                        unsafe {
                            serialize_value_impl::<false, AVX512>(
                                out, items[i], arena, strings, indent,
                            )
                        };
                        i += 1;
                    }
                    out.write_byte(b']');
                    return;
                }
                if matches!(items[0], Value::Number(Number::I64(_) | Number::U64(_))) {
                    if let Some(need) = items.len().checked_mul(24).and_then(|n| n.checked_add(32))
                    {
                        out.ensure(need);
                        // SAFETY: `ensure` reserved room for `[` + `items.len() * 24` + `]`.
                        unsafe {
                            let mut p = out.ptr;
                            *p = b'[';
                            p = p.add(1);
                            let mut i = 0usize;
                            while i < items.len() {
                                match *items.get_unchecked(i) {
                                    Value::Number(Number::I64(n)) => {
                                        if i > 0 {
                                            *p = b',';
                                            p = p.add(1);
                                        }
                                        if n < 0 {
                                            *p = b'-';
                                            p = p.add(1);
                                        }
                                        p = write_u64_ptr(p, n.unsigned_abs());
                                        i += 1;
                                    }
                                    Value::Number(Number::U64(n)) => {
                                        if i > 0 {
                                            *p = b',';
                                            p = p.add(1);
                                        }
                                        p = write_u64_ptr(p, n);
                                        i += 1;
                                    }
                                    _ => break,
                                }
                            }
                            out.ptr = p;
                            while i < items.len() {
                                if i > 0 {
                                    out.write_byte(b',');
                                }
                                serialize_value_impl::<false, AVX512>(
                                    out, items[i], arena, strings, indent,
                                );
                                i += 1;
                            }
                            out.write_byte(b']');
                        }
                    } else {
                        out.write_byte(b'[');
                        for (i, &item) in items.iter().enumerate() {
                            if i > 0 {
                                out.write_byte(b',');
                            }
                            // SAFETY: matches outer `AVX512` contract.
                            unsafe {
                                serialize_value_impl::<false, AVX512>(
                                    out, item, arena, strings, indent,
                                );
                            }
                        }
                        out.write_byte(b']');
                    }
                    return;
                }
                if matches!(items[0], Value::String(_)) {
                    out.write_byte(b'[');
                    let mut i = 0usize;
                    while i < items.len() {
                        if let Value::String(s_idx) = items[i] {
                            if i > 0 {
                                out.write_byte(b',');
                            }
                            // SAFETY: matches outer `AVX512` contract.
                            unsafe { write_quoted_mode::<false, AVX512>(out, &strings[s_idx]) };
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    while i < items.len() {
                        if i > 0 {
                            out.write_byte(b',');
                        }
                        // SAFETY: matches outer `AVX512` contract.
                        unsafe {
                            serialize_value_impl::<false, AVX512>(
                                out, items[i], arena, strings, indent,
                            )
                        };
                        i += 1;
                    }
                    out.write_byte(b']');
                    return;
                }
                out.write_byte(b'[');
                for (i, &item) in items.iter().enumerate() {
                    if i > 0 {
                        out.write_byte(b',');
                    }
                    // SAFETY: matches outer `AVX512` contract.
                    unsafe {
                        serialize_value_impl::<false, AVX512>(out, item, arena, strings, indent)
                    };
                }
                out.write_byte(b']');
            } else {
                out.write_bytes_short(b"[\n");
                for (i, &item) in items.iter().enumerate() {
                    if i > 0 {
                        out.write_bytes_short(b",\n");
                    }
                    push_indent_raw(out, indent + 1);
                    // SAFETY: matches outer `AVX512` contract.
                    unsafe {
                        serialize_value_impl::<true, AVX512>(out, item, arena, strings, indent + 1)
                    };
                }
                out.write_byte(b'\n');
                push_indent_raw(out, indent);
                out.write_byte(b']');
            }
        }
        Value::Object(idx) => {
            let obj = arena.get_object(idx);
            if obj.is_empty() {
                out.write_bytes_short(b"{}");
                return;
            }
            if !PRETTY {
                out.write_byte(b'{');
                let mut first = true;
                for (&k_idx, &val) in obj {
                    if !first {
                        out.write_byte(b',');
                    }
                    first = false;
                    // SAFETY: matches outer `AVX512` contract.
                    unsafe { write_quoted_mode::<true, AVX512>(out, &strings[k_idx]) };
                    match val {
                        Value::Null => out.write_bytes_short(b"null"),
                        Value::Bool(b) => out.write_bytes_short(if b { b"true" } else { b"false" }),
                        Value::Number(Number::I64(n)) => out.write_i64_raw(n),
                        Value::Number(Number::U64(n)) => out.write_u64_raw(n),
                        Value::Number(Number::F64(f)) => out.write_f64_raw(f),
                        Value::String(s_idx) => {
                            // SAFETY: matches outer `AVX512` contract.
                            unsafe { write_quoted_mode::<false, AVX512>(out, &strings[s_idx]) };
                        }
                        Value::Array(sub_idx) => {
                            let sub = arena.get_array(sub_idx);
                            if sub.is_empty() {
                                out.write_bytes_short(b"[]");
                            } else {
                                // SAFETY: matches outer `AVX512` contract.
                                unsafe {
                                    serialize_value_impl::<false, AVX512>(
                                        out, val, arena, strings, indent,
                                    )
                                };
                            }
                        }
                        Value::Object(sub_idx) => {
                            let sub = arena.get_object(sub_idx);
                            if sub.is_empty() {
                                out.write_bytes_short(b"{}");
                            } else {
                                // SAFETY: matches outer `AVX512` contract.
                                unsafe {
                                    serialize_value_impl::<false, AVX512>(
                                        out, val, arena, strings, indent,
                                    )
                                };
                            }
                        }
                    }
                }
                out.write_byte(b'}');
            } else {
                out.write_bytes_short(b"{\n");
                for (i, (&k_idx, &val)) in obj.iter().enumerate() {
                    if i > 0 {
                        out.write_bytes_short(b",\n");
                    }
                    push_indent_raw(out, indent + 1);
                    // SAFETY: matches outer `AVX512` contract.
                    unsafe { write_quoted_mode::<true, AVX512>(out, &strings[k_idx]) };
                    out.write_byte(b' ');
                    // SAFETY: matches outer `AVX512` contract.
                    unsafe {
                        serialize_value_impl::<true, AVX512>(out, val, arena, strings, indent + 1)
                    };
                }
                out.write_byte(b'\n');
                push_indent_raw(out, indent);
                out.write_byte(b'}');
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn serialize_value_avx512<const PRETTY: bool>(
    out: &mut RawBuf<'_>,
    v: Value,
    arena: &Arena,
    strings: &[alloc::string::String],
    indent: usize,
) {
    // SAFETY: AVX-512BW + BMI1/2 + LZCNT + POPCNT established by outer contract.
    unsafe { serialize_value_impl::<PRETTY, true>(out, v, arena, strings, indent) };
}

fn serialize_value_generic<const PRETTY: bool>(
    out: &mut RawBuf<'_>,
    v: Value,
    arena: &Arena,
    strings: &[alloc::string::String],
    indent: usize,
) {
    // SAFETY: `AVX512 = false` requires no target features.
    unsafe { serialize_value_impl::<PRETTY, false>(out, v, arena, strings, indent) };
}

/// Serialize `v` inside `arena` directly into `out` (appending to `out`).
#[inline]
pub(crate) fn serialize_arena_into<const PRETTY: bool>(v: Value, arena: &Arena, out: &mut Vec<u8>) {
    let hint = arena.size_hint();
    let est = if PRETTY { hint.saturating_mul(2) } else { hint }.max(64);
    let strings = arena.strings();
    let mut raw = RawBuf::new(out, est);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if detect::avx512bw() && detect::bmi2_popcnt() {
        // SAFETY: `avx512bw` and `bmi2_popcnt` verified by runtime probe.
        unsafe { serialize_value_avx512::<PRETTY>(&mut raw, v, arena, strings, 0) };
        raw.finish();
        return;
    }
    serialize_value_generic::<PRETTY>(&mut raw, v, arena, strings, 0);
    raw.finish();
}

#[inline(always)]
unsafe fn write_tape_str_word<const COLON: bool, const AVX512: bool>(
    out: &mut RawBuf<'_>,
    words: &[u64],
    idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) -> usize {
    // SAFETY: caller ensures `idx < words.len()` and string word spans are valid.
    unsafe {
        let w = *words.get_unchecked(idx);
        match w >> 60 {
            TAG_STR_BORROWED => {
                let s = (w as u32) as usize;
                let len = ((w >> 32) & LEN28_MASK) as usize;
                out.write_quoted_borrowed::<COLON>(input_bytes, s, len);
                idx + 1
            }
            TAG_STR_OWNED => {
                let s = (w as u32) as usize;
                let len = ((w >> 32) & LEN28_MASK) as usize;
                let slice = core::str::from_utf8_unchecked(string_buf.get_unchecked(s..s + len));
                if AVX512 {
                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    write_quoted_avx512::<COLON>(out, slice);
                } else {
                    write_quoted_generic::<COLON>(out, slice);
                }
                idx + 1
            }
            TAG_STR_BORROWED_LONG => {
                let w2 = *words.get_unchecked(idx + 1);
                let s = (w2 as u32) as usize;
                let len = (w2 >> 32) as usize;
                out.write_quoted_borrowed::<COLON>(input_bytes, s, len);
                idx + 2
            }
            _ => {
                let w2 = *words.get_unchecked(idx + 1);
                let s = (w2 as u32) as usize;
                let len = (w2 >> 32) as usize;
                let slice = core::str::from_utf8_unchecked(string_buf.get_unchecked(s..s + len));
                if AVX512 {
                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    write_quoted_avx512::<COLON>(out, slice);
                } else {
                    write_quoted_generic::<COLON>(out, slice);
                }
                idx + 2
            }
        }
    }
}

#[inline(always)]
unsafe fn serialize_tape_node<const AVX512: bool>(
    out: &mut RawBuf<'_>,
    words: &[u64],
    idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) -> usize {
    // SAFETY: `idx < words.len()` and all tape words/spans originate from valid `Tape` construction.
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
            TAG_STR_BORROWED => {
                let s = (w as u32) as usize;
                let len = ((w >> 32) & LEN28_MASK) as usize;
                out.write_quoted_borrowed::<false>(input_bytes, s, len);
                idx + 1
            }
            TAG_STR_OWNED => {
                let s = (w as u32) as usize;
                let len = ((w >> 32) & LEN28_MASK) as usize;
                let slice = core::str::from_utf8_unchecked(string_buf.get_unchecked(s..s + len));
                if AVX512 {
                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    write_quoted_avx512::<false>(out, slice);
                } else {
                    write_quoted_generic::<false>(out, slice);
                }
                idx + 1
            }
            TAG_STR_BORROWED_LONG => {
                let w2 = *words.get_unchecked(idx + 1);
                let s = (w2 as u32) as usize;
                let len = (w2 >> 32) as usize;
                out.write_quoted_borrowed::<false>(input_bytes, s, len);
                idx + 2
            }
            TAG_STR_OWNED_LONG => {
                let w2 = *words.get_unchecked(idx + 1);
                let s = (w2 as u32) as usize;
                let len = (w2 >> 32) as usize;
                let slice = core::str::from_utf8_unchecked(string_buf.get_unchecked(s..s + len));
                if AVX512 {
                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    write_quoted_avx512::<false>(out, slice);
                } else {
                    write_quoted_generic::<false>(out, slice);
                }
                idx + 2
            }
            TAG_ARRAY => {
                let end = (w as u32) as usize;
                if idx + 1 >= end {
                    out.write_bytes_short(b"[]");
                    return end;
                }
                let mut cur = idx + 1;
                let first_tag = *words.get_unchecked(cur) >> 60;
                if first_tag == TAG_F64 {
                    let max_items = end.saturating_sub(cur) / 2;
                    if let Some(need) = max_items.checked_mul(41).and_then(|n| n.checked_add(64)) {
                        out.ensure(need);
                        let mut p = out.ptr;
                        *p = b'[';
                        p = p.add(1);
                        let mut first = true;
                        while cur < end && (*words.get_unchecked(cur) >> 60) == TAG_F64 {
                            if !first {
                                *p = b',';
                                p = p.add(1);
                            }
                            first = false;
                            p = write_f64_raw(p, f64::from_bits(*words.get_unchecked(cur + 1)));
                            cur += 2;
                        }
                        out.ptr = p;
                        while cur < end {
                            out.write_byte(b',');
                            cur = serialize_tape_node::<AVX512>(
                                out,
                                words,
                                cur,
                                input_bytes,
                                string_buf,
                            );
                        }
                        out.write_byte(b']');
                    } else {
                        out.write_byte(b'[');
                        let mut first = true;
                        while cur < end {
                            if !first {
                                out.write_byte(b',');
                            }
                            first = false;
                            cur = serialize_tape_node::<AVX512>(
                                out,
                                words,
                                cur,
                                input_bytes,
                                string_buf,
                            );
                        }
                        out.write_byte(b']');
                    }
                    return end;
                }
                if first_tag == TAG_ARRAY {
                    out.ensure(
                        end.saturating_sub(cur)
                            .min(4096)
                            .saturating_mul(64)
                            .saturating_add(64),
                    );
                    out.write_byte(b'[');
                    let mut first = true;
                    while cur < end {
                        let sw = *words.get_unchecked(cur);
                        if (sw >> 60) == TAG_ARRAY {
                            let sub_cnt = ((sw >> 32) & LEN28_MASK) as usize;
                            let sub_end = (sw as u32) as usize;
                            if (1..=4).contains(&sub_cnt)
                                && sub_end == cur + 1 + 2 * sub_cnt
                                && (0..sub_cnt).all(|j| {
                                    (*words.get_unchecked(cur + 1 + 2 * j) >> 60) == TAG_F64
                                })
                            {
                                out.ensure(sub_cnt * 41 + 16);
                                let mut p = out.ptr;
                                if !first {
                                    *p = b',';
                                    p = p.add(1);
                                }
                                first = false;
                                *p = b'[';
                                p = p.add(1);
                                for j in 0..sub_cnt {
                                    if j > 0 {
                                        *p = b',';
                                        p = p.add(1);
                                    }
                                    p = write_f64_raw(
                                        p,
                                        f64::from_bits(*words.get_unchecked(cur + 2 + 2 * j)),
                                    );
                                }
                                *p = b']';
                                out.ptr = p.add(1);
                                cur = sub_end;
                                continue;
                            }
                        }
                        if !first {
                            out.write_byte(b',');
                        }
                        first = false;
                        cur =
                            serialize_tape_node::<AVX512>(out, words, cur, input_bytes, string_buf);
                    }
                    out.write_byte(b']');
                    return end;
                }
                if first_tag == TAG_I64_INLINE {
                    let max_items = end.saturating_sub(cur);
                    if let Some(need) = max_items.checked_mul(24).and_then(|n| n.checked_add(32)) {
                        out.ensure(need);
                        let mut p = out.ptr;
                        *p = b'[';
                        p = p.add(1);
                        let mut first = true;
                        while cur < end {
                            let ew = *words.get_unchecked(cur);
                            if (ew >> 60) != TAG_I64_INLINE {
                                break;
                            }
                            if !first {
                                *p = b',';
                                p = p.add(1);
                            }
                            first = false;
                            let n = ((ew as i64) << 4) >> 4;
                            if n < 0 {
                                *p = b'-';
                                p = p.add(1);
                            }
                            p = write_u64_ptr(p, n.unsigned_abs());
                            cur += 1;
                        }
                        out.ptr = p;
                        while cur < end {
                            out.write_byte(b',');
                            cur = serialize_tape_node::<AVX512>(
                                out,
                                words,
                                cur,
                                input_bytes,
                                string_buf,
                            );
                        }
                        out.write_byte(b']');
                    } else {
                        out.write_byte(b'[');
                        let mut first = true;
                        while cur < end {
                            if !first {
                                out.write_byte(b',');
                            }
                            first = false;
                            cur = serialize_tape_node::<AVX512>(
                                out,
                                words,
                                cur,
                                input_bytes,
                                string_buf,
                            );
                        }
                        out.write_byte(b']');
                    }
                    return end;
                }
                out.write_byte(b'[');
                let mut first = true;
                while cur < end {
                    if !first {
                        out.write_byte(b',');
                    }
                    first = false;
                    cur = serialize_tape_node::<AVX512>(out, words, cur, input_bytes, string_buf);
                }
                out.write_byte(b']');
                end
            }
            _ => {
                // TAG_OBJECT
                let end = (w as u32) as usize;
                if idx + 1 >= end {
                    out.write_bytes_short(b"{}");
                    return end;
                }
                out.write_byte(b'{');
                let mut cur = idx + 1;
                let mut first = true;
                while cur < end {
                    if !first {
                        out.write_byte(b',');
                    }
                    first = false;
                    cur = write_tape_str_word::<true, AVX512>(
                        out,
                        words,
                        cur,
                        input_bytes,
                        string_buf,
                    );
                    let vw = *words.get_unchecked(cur);
                    match vw >> 60 {
                        TAG_NULL => {
                            out.write_bytes_short(b"null");
                            cur += 1;
                        }
                        TAG_FALSE => {
                            out.write_bytes_short(b"false");
                            cur += 1;
                        }
                        TAG_TRUE => {
                            out.write_bytes_short(b"true");
                            cur += 1;
                        }
                        TAG_I64_INLINE => {
                            out.write_i64_raw(((vw as i64) << 4) >> 4);
                            cur += 1;
                        }
                        TAG_I64_EXT => {
                            out.write_i64_raw(*words.get_unchecked(cur + 1) as i64);
                            cur += 2;
                        }
                        TAG_U64_EXT => {
                            out.write_u64_raw(*words.get_unchecked(cur + 1));
                            cur += 2;
                        }
                        TAG_F64 => {
                            out.write_f64_raw(f64::from_bits(*words.get_unchecked(cur + 1)));
                            cur += 2;
                        }
                        TAG_STR_BORROWED => {
                            let s = (vw as u32) as usize;
                            let len = ((vw >> 32) & LEN28_MASK) as usize;
                            out.write_quoted_borrowed::<false>(input_bytes, s, len);
                            cur += 1;
                        }
                        _ => {
                            cur = serialize_tape_node::<AVX512>(
                                out,
                                words,
                                cur,
                                input_bytes,
                                string_buf,
                            );
                        }
                    }
                }
                out.write_byte(b'}');
                end
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,lzcnt,popcnt")]
unsafe fn serialize_tape_avx512(
    out: &mut RawBuf<'_>,
    words: &[u64],
    start_idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) {
    // SAFETY: AVX-512BW + BMI1/2 + LZCNT + POPCNT verified by runtime probe; `start_idx < words.len()`.
    unsafe {
        let _ = serialize_tape_node::<true>(out, words, start_idx, input_bytes, string_buf);
    }
}

fn serialize_tape_generic(
    out: &mut RawBuf<'_>,
    words: &[u64],
    start_idx: usize,
    input_bytes: &[u8],
    string_buf: &[u8],
) {
    // SAFETY: `start_idx < words.len()`.
    unsafe {
        let _ = serialize_tape_node::<false>(out, words, start_idx, input_bytes, string_buf);
    }
}

/// Serialize the subtree at `start_idx` in `tape` as compact JSON, appending to `out`.
#[inline]
pub(crate) fn serialize_tape_into(tape: &Tape<'_>, start_idx: usize, out: &mut Vec<u8>) {
    let words = &tape.words;
    if start_idx >= words.len() {
        return;
    }
    let w = words[start_idx];
    let est = if start_idx == 0 {
        tape.input.len().max(64)
    } else if (w >> 61) == 3 {
        let end = (w as u32) as usize;
        end.saturating_sub(start_idx).saturating_mul(8).max(64)
    } else {
        64
    };
    let input_bytes = tape.input.as_bytes();
    let string_buf = &tape.string_buf;
    let mut raw = RawBuf::new(out, est);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if detect::avx512bw() && detect::bmi2_popcnt() {
        // SAFETY: `avx512bw` and `bmi2_popcnt` verified by runtime probe.
        unsafe { serialize_tape_avx512(&mut raw, words, start_idx, input_bytes, string_buf) };
        raw.finish();
        return;
    }
    serialize_tape_generic(&mut raw, words, start_idx, input_bytes, string_buf);
    raw.finish();
}

/// Serialize the subtree at `start_idx` in `tape` into a compact JSON `String`.
#[inline]
#[must_use]
pub(crate) fn serialize_tape_string(tape: &Tape<'_>, start_idx: usize) -> String {
    let words = &tape.words;
    if start_idx >= words.len() {
        return String::new();
    }
    let est = if start_idx == 0 {
        tape.input.len().saturating_add(16)
    } else {
        let w = words[start_idx];
        if (w >> 61) == 3 {
            ((w as u32) as usize)
                .saturating_sub(start_idx)
                .saturating_mul(8)
                .max(64)
        } else {
            64
        }
    };
    let mut out = Vec::with_capacity(est.saturating_add(128));
    serialize_tape_into(tape, start_idx, &mut out);
    // SAFETY: JSON serialization only emits valid UTF-8 sequences (borrowing validated UTF-8
    // from `tape.input` / `tape.string_buf` and emitting ASCII numbers/punctuation/escapes).
    unsafe { String::from_utf8_unchecked(out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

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
                let pos = len - 1;
                buf[pos] = 0x1F;
                assert_eq!(find_next_escape(&buf), Some(pos));
                #[cfg(all(
                    any(target_arch = "x86_64", target_arch = "x86"),
                    target_feature = "sse2"
                ))]
                assert_eq!(unsafe { find_next_escape_sse2(&buf) }, Some(pos));
                let mid = len / 2;
                buf[mid] = b'"';
                assert_eq!(find_next_escape(&buf), Some(mid));
                #[cfg(all(
                    any(target_arch = "x86_64", target_arch = "x86"),
                    target_feature = "sse2"
                ))]
                assert_eq!(unsafe { find_next_escape_sse2(&buf) }, Some(mid));
            }
        }
    }

    #[test]
    fn push_int_and_f64_bytes_match_std_debug() {
        for n in [0i64, 1, -1, 9, 10, -10, 99, 100, -999, i64::MIN, i64::MAX] {
            let mut buf = Vec::new();
            push_i64_bytes(&mut buf, n);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), format!("{n}"));
        }
        for u in [
            0u64,
            1,
            9,
            10,
            99,
            100,
            99_999_999,
            100_000_000,
            342_742_596,
            1_372_701_600_000,
            9_999_999_999_999_999,
            10_000_000_000_000_000,
            505_874_924_095_815_681,
            u64::MAX,
        ] {
            let mut buf = Vec::new();
            push_u64_bytes(&mut buf, u);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), format!("{u}"));
        }
        let floats = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.1,
            0.25,
            -2.5,
            3.75,
            0.0001,
            0.00001,
            123456.789,
            1e10,
            1e15,
            f64::MAX,
            f64::MIN,
            5e-324,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for v in floats {
            let mut buf = Vec::new();
            push_f64_bytes(&mut buf, v);
            let want = if v.is_finite() {
                format!("{v:?}")
            } else {
                alloc::string::String::from("null")
            };
            assert_eq!(core::str::from_utf8(&buf).unwrap(), want, "v={v:?}");
        }
    }

    #[test]
    #[should_panic]
    fn serialize_value_out_of_bounds_string_index_panics_safely() {
        let mut a = Arena::new();
        a.set_root(Value::String(999_999));
        let _ = crate::to_string(a.root(), &a);
    }
}
