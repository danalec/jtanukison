// SPDX-License-Identifier: Apache-2.0

//! SIMD prefilter and `memchr_newline` inspired by `rgx-core::scan` + `prefilter`.
//!
//! Selects the rarest byte pair of a literal needle via `RANK`, scans 64B (AVX-512)
//! or 32B (AVX2) per step, and confirms candidates in-register before admitting them.

use alloc::vec::Vec;

use super::ngram::RANK;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::detect;

/// Fast SIMD newline (`\n`) byte search.
#[inline]
#[must_use]
pub fn memchr_newline(hay: &[u8]) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if hay.len() >= 64 && detect::avx512bw() && detect::bmi2_popcnt() {
        // SAFETY: `avx512bw` and `bmi2_popcnt` verified by runtime probe.
        return unsafe { memchr_nl_avx512(hay) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if hay.len() >= 32 && detect::avx2() {
            // SAFETY: `avx2` verified by runtime probe.
            return unsafe { memchr_nl_avx2(hay) };
        }
        if hay.len() >= 16 {
            // SAFETY: SSE2 baseline on x86_64 and `target_feature = "sse2"` on x86.
            return unsafe { memchr_nl_sse2(hay) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if hay.len() >= 16 {
        return memchr_nl_neon(hay);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if hay.len() >= 16 {
        return memchr_nl_wasm(hay);
    }
    hay.iter().position(|&b| b == b'\n')
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
unsafe fn memchr_nl_avx512(hay: &[u8]) -> Option<usize> {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512BW/F + BMI1 + POPCNT enabled; block bounds checked per iteration.
    unsafe {
        let nl = _mm512_set1_epi8(b'\n' as i8);
        let mut at = 0usize;
        while at + 256 <= hay.len() {
            let p = hay.as_ptr().add(at);
            let m0 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p as *const __m512i), nl);
            let m1 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(64) as *const __m512i), nl);
            let m2 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(128) as *const __m512i), nl);
            let m3 = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(192) as *const __m512i), nl);
            if (m0 | m1 | m2 | m3) != 0 {
                if m0 != 0 {
                    return Some(at + m0.trailing_zeros() as usize);
                }
                if m1 != 0 {
                    return Some(at + 64 + m1.trailing_zeros() as usize);
                }
                if m2 != 0 {
                    return Some(at + 128 + m2.trailing_zeros() as usize);
                }
                return Some(at + 192 + m3.trailing_zeros() as usize);
            }
            at += 256;
        }
        while at + 64 <= hay.len() {
            let v = _mm512_loadu_si512(hay.as_ptr().add(at) as *const __m512i);
            let m = _mm512_cmpeq_epi8_mask(v, nl);
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn memchr_nl_avx2(hay: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: AVX2 enabled; block bounds checked per iteration.
    unsafe {
        let nl = _mm256_set1_epi8(b'\n' as i8);
        let mut at = 0usize;
        while at + 128 <= hay.len() {
            let p = hay.as_ptr().add(at);
            let c0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p as *const __m256i), nl);
            let c1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32) as *const __m256i), nl);
            let c2 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(64) as *const __m256i), nl);
            let c3 = _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(96) as *const __m256i), nl);
            let any = _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3));
            if (_mm256_movemask_epi8(any) as u32) != 0 {
                let m0 = _mm256_movemask_epi8(c0) as u32;
                if m0 != 0 {
                    return Some(at + m0.trailing_zeros() as usize);
                }
                let m1 = _mm256_movemask_epi8(c1) as u32;
                if m1 != 0 {
                    return Some(at + 32 + m1.trailing_zeros() as usize);
                }
                let m2 = _mm256_movemask_epi8(c2) as u32;
                if m2 != 0 {
                    return Some(at + 64 + m2.trailing_zeros() as usize);
                }
                let m3 = _mm256_movemask_epi8(c3) as u32;
                return Some(at + 96 + m3.trailing_zeros() as usize);
            }
            at += 128;
        }
        while at + 32 <= hay.len() {
            let v = _mm256_loadu_si256(hay.as_ptr().add(at) as *const __m256i);
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, nl)) as u32;
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 32;
        }
        hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "sse2")]
unsafe fn memchr_nl_sse2(hay: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled; `at + 16 <= hay.len()`.
    unsafe {
        let nl = _mm_set1_epi8(b'\n' as i8);
        let mut at = 0usize;
        while at + 16 <= hay.len() {
            let v = _mm_loadu_si128(hay.as_ptr().add(at) as *const __m128i);
            let m = _mm_movemask_epi8(_mm_cmpeq_epi8(v, nl)) as u32;
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 16;
        }
        hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn memchr_nl_neon(hay: &[u8]) -> Option<usize> {
    use core::arch::aarch64::*;
    // SAFETY: ARM64 `neon` enabled; `at + 16 <= hay.len()`.
    unsafe {
        let nl = vdupq_n_u8(b'\n');
        let mut at = 0usize;
        while at + 16 <= hay.len() {
            let v = vld1q_u8(hay.as_ptr().add(at));
            let eq = vceqq_u8(v, nl);
            if vmaxvq_u8(eq) != 0 {
                let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(eq));
                let bits = vget_lane_u64::<0>(vreinterpret_u64_u8(nib));
                return Some(at + (bits.trailing_zeros() >> 2) as usize);
            }
            at += 16;
        }
        hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn memchr_nl_wasm(hay: &[u8]) -> Option<usize> {
    use core::arch::wasm32::*;
    let nl = u8x16_splat(b'\n');
    let mut at = 0usize;
    while at + 16 <= hay.len() {
        // SAFETY: `at + 16 <= hay.len()`.
        let v = unsafe { v128_load(hay.as_ptr().add(at) as *const v128) };
        let m = u8x16_bitmask(u8x16_eq(v, nl));
        if m != 0 {
            return Some(at + m.trailing_zeros() as usize);
        }
        at += 16;
    }
    hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
}

/// Diodic SIMD rare-pair literal prefilter with register-width `u64` confirmation.
///
/// Matches raw UTF-8 bytes without whitespace normalization or JSON escape
/// decoding; pair with canonical compact JSON or follow-up `Ondemand` / `Tape`
/// validation when inputs may contain arbitrary formatting or escapes.
#[derive(Clone, Debug)]
pub struct NibblePrefilter {
    needle: Vec<u8>,
    idx0: usize,
    b0: u8,
    idx1: usize,
    b1: u8,
    confirm_key: u64,
    confirm_mask: u64,
}

impl NibblePrefilter {
    /// Build a prefilter for `needle`, or `None` if `needle` is empty.
    #[must_use]
    pub fn new(needle: &[u8]) -> Option<Self> {
        if needle.is_empty() {
            return None;
        }
        let (idx0, idx1) = if needle.len() == 1 {
            (0, 0)
        } else {
            // Pick the two rarest distinct positions by background frequency.
            let mut best0 = 0usize;
            let mut r0 = RANK[needle[0] as usize];
            for (i, &b) in needle.iter().enumerate().skip(1) {
                let r = RANK[b as usize];
                if r < r0 {
                    r0 = r;
                    best0 = i;
                }
            }
            let mut best1 = if best0 == 0 { 1 } else { 0 };
            let mut r1 = RANK[needle[best1] as usize];
            for (i, &b) in needle.iter().enumerate() {
                if i == best0 {
                    continue;
                }
                let r = RANK[b as usize];
                if r < r1 {
                    r1 = r;
                    best1 = i;
                }
            }
            (best0, best1)
        };

        let confirm_len = needle.len().min(8);
        let confirm_mask = if confirm_len == 8 {
            u64::MAX
        } else {
            (1u64 << (8 * confirm_len)) - 1
        };
        let confirm_key = load_u64_prefix(needle) & confirm_mask;

        Some(Self {
            needle: needle.to_vec(),
            idx0,
            b0: needle[idx0],
            idx1,
            b1: needle[idx1],
            confirm_key,
            confirm_mask,
        })
    }

    /// True if `hay` contains `needle`.
    #[inline]
    #[must_use]
    pub fn matches(&self, hay: &[u8]) -> bool {
        self.find_first(hay).is_some()
    }

    /// Byte offset of the first occurrence of `needle` in `hay`.
    #[inline]
    #[must_use]
    pub fn find_first(&self, hay: &[u8]) -> Option<usize> {
        let n = self.needle.len();
        if hay.len() < n {
            return None;
        }
        let max_off = self.idx0.max(self.idx1);
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if hay.len() >= 64 + max_off && detect::avx512bw() && detect::bmi2_popcnt() {
            // SAFETY: `avx512bw` and `bmi2_popcnt` verified and `hay.len() >= 64 + max_off`.
            return unsafe { self.find_avx512(hay) };
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if hay.len() >= 32 + max_off && detect::avx2() {
                // SAFETY: `avx2` verified and `hay.len() >= 32 + max_off`.
                return unsafe { self.find_avx2(hay) };
            }
            if hay.len() >= 16 + max_off {
                // SAFETY: SSE2 enabled and `hay.len() >= 16 + max_off`.
                return unsafe { self.find_sse2(hay) };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if hay.len() >= 16 + max_off {
            return self.find_neon(hay);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if hay.len() >= 16 + max_off {
            return self.find_wasm(hay);
        }
        let _ = max_off;
        self.find_scalar(hay, 0)
    }

    #[inline]
    fn confirm_at(&self, hay: &[u8], at: usize) -> bool {
        let n = self.needle.len();
        if at + n > hay.len() {
            return false;
        }
        if at + 8 <= hay.len() {
            let p = hay.as_ptr();
            // SAFETY: `at + 8 <= hay.len()`.
            let w = u64::from_le(unsafe { (p.add(at) as *const u64).read_unaligned() });
            if (w & self.confirm_mask) != self.confirm_key {
                return false;
            }
            if n <= 8 {
                return true;
            }
            return hay[at + 8..at + n] == self.needle[8..];
        }
        hay[at..at + n] == self.needle[..]
    }

    #[inline]
    fn find_scalar(&self, hay: &[u8], start: usize) -> Option<usize> {
        let n = self.needle.len();
        if hay.len() < n {
            return None;
        }
        let end = hay.len() - n + 1;
        let mut i = start;
        while i < end {
            if hay[i + self.idx0] == self.b0
                && hay[i + self.idx1] == self.b1
                && self.confirm_at(hay, i)
            {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    unsafe fn find_avx512(&self, hay: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let n = self.needle.len();
        let max_off = self.idx0.max(self.idx1);
        let limit = hay.len() - max_off;
        // SAFETY: AVX-512BW/F + BMI1 + POPCNT enabled; `at + width + max_off <= hay.len()`.
        unsafe {
            let k0 = _mm512_set1_epi8(self.b0 as i8);
            let k1 = _mm512_set1_epi8(self.b1 as i8);
            let p0 = hay.as_ptr().add(self.idx0);
            let p1 = hay.as_ptr().add(self.idx1);
            let mut at = 0usize;
            while at + 128 <= limit {
                let ma =
                    _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p0.add(at) as *const __m512i), k0)
                        & _mm512_cmpeq_epi8_mask(
                            _mm512_loadu_si512(p1.add(at) as *const __m512i),
                            k1,
                        );
                let mb = _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(p0.add(at + 64) as *const __m512i),
                    k0,
                ) & _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(p1.add(at + 64) as *const __m512i),
                    k1,
                );
                if (ma | mb) != 0 {
                    let mut m = ma;
                    while m != 0 {
                        let pos = at + m.trailing_zeros() as usize;
                        if self.confirm_at(hay, pos) {
                            return Some(pos);
                        }
                        m &= m.wrapping_sub(1);
                    }
                    let mut m = mb;
                    while m != 0 {
                        let pos = at + 64 + m.trailing_zeros() as usize;
                        if self.confirm_at(hay, pos) {
                            return Some(pos);
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                at += 128;
            }
            while at + 64 <= limit {
                let v0 = _mm512_loadu_si512(p0.add(at) as *const __m512i);
                let v1 = _mm512_loadu_si512(p1.add(at) as *const __m512i);
                let mut m = _mm512_cmpeq_epi8_mask(v0, k0) & _mm512_cmpeq_epi8_mask(v1, k1);
                while m != 0 {
                    let pos = at + m.trailing_zeros() as usize;
                    if self.confirm_at(hay, pos) {
                        return Some(pos);
                    }
                    m &= m.wrapping_sub(1);
                }
                at += 64;
            }
            if at + n <= hay.len() {
                self.find_scalar(hay, at)
            } else {
                None
            }
        }
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    unsafe fn find_avx2(&self, hay: &[u8]) -> Option<usize> {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        let n = self.needle.len();
        let max_off = self.idx0.max(self.idx1);
        let limit = hay.len() - max_off;
        // SAFETY: AVX2 enabled; `at + width + max_off <= hay.len()`.
        unsafe {
            let p0 = hay.as_ptr().add(self.idx0);
            let p1 = hay.as_ptr().add(self.idx1);
            let k0 = _mm256_set1_epi8(self.b0 as i8);
            let k1 = _mm256_set1_epi8(self.b1 as i8);
            let mut at = 0usize;
            while at + 64 <= limit {
                let eq0 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p0.add(at) as *const __m256i), k0),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p1.add(at) as *const __m256i), k1),
                );
                let eq1 = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p0.add(at + 32) as *const __m256i), k0),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p1.add(at + 32) as *const __m256i), k1),
                );
                let any = _mm256_or_si256(eq0, eq1);
                if (_mm256_movemask_epi8(any) as u32) != 0 {
                    let mut m0 = _mm256_movemask_epi8(eq0) as u32;
                    while m0 != 0 {
                        let pos = at + m0.trailing_zeros() as usize;
                        if self.confirm_at(hay, pos) {
                            return Some(pos);
                        }
                        m0 &= m0.wrapping_sub(1);
                    }
                    let mut m1 = _mm256_movemask_epi8(eq1) as u32;
                    while m1 != 0 {
                        let pos = at + 32 + m1.trailing_zeros() as usize;
                        if self.confirm_at(hay, pos) {
                            return Some(pos);
                        }
                        m1 &= m1.wrapping_sub(1);
                    }
                }
                at += 64;
            }
            while at + 32 <= limit {
                let v0 = _mm256_loadu_si256(p0.add(at) as *const __m256i);
                let v1 = _mm256_loadu_si256(p1.add(at) as *const __m256i);
                let eq = _mm256_and_si256(_mm256_cmpeq_epi8(v0, k0), _mm256_cmpeq_epi8(v1, k1));
                let mut m = _mm256_movemask_epi8(eq) as u32;
                while m != 0 {
                    let pos = at + m.trailing_zeros() as usize;
                    if self.confirm_at(hay, pos) {
                        return Some(pos);
                    }
                    m &= m.wrapping_sub(1);
                }
                at += 32;
            }
            if at + n <= hay.len() {
                self.find_scalar(hay, at)
            } else {
                None
            }
        }
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "sse2")]
    unsafe fn find_sse2(&self, hay: &[u8]) -> Option<usize> {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        let n = self.needle.len();
        let max_off = self.idx0.max(self.idx1);
        let limit = hay.len() - max_off;
        // SAFETY: SSE2 enabled; `at + 16 + max_off <= hay.len()`.
        unsafe {
            let k0 = _mm_set1_epi8(self.b0 as i8);
            let k1 = _mm_set1_epi8(self.b1 as i8);
            let mut at = 0usize;
            while at + 16 <= limit {
                let v0 = _mm_loadu_si128(hay.as_ptr().add(at + self.idx0) as *const __m128i);
                let v1 = _mm_loadu_si128(hay.as_ptr().add(at + self.idx1) as *const __m128i);
                let eq = _mm_and_si128(_mm_cmpeq_epi8(v0, k0), _mm_cmpeq_epi8(v1, k1));
                let mut m = _mm_movemask_epi8(eq) as u32;
                while m != 0 {
                    let pos = at + m.trailing_zeros() as usize;
                    if self.confirm_at(hay, pos) {
                        return Some(pos);
                    }
                    m &= m.wrapping_sub(1);
                }
                at += 16;
            }
            if at + n <= hay.len() {
                self.find_scalar(hay, at)
            } else {
                None
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn find_neon(&self, hay: &[u8]) -> Option<usize> {
        use core::arch::aarch64::*;
        let n = self.needle.len();
        let max_off = self.idx0.max(self.idx1);
        let limit = hay.len() - max_off;
        // SAFETY: ARM64 `neon` enabled; `at + 16 + max_off <= hay.len()`.
        unsafe {
            let k0 = vdupq_n_u8(self.b0);
            let k1 = vdupq_n_u8(self.b1);
            let mut at = 0usize;
            while at + 16 <= limit {
                let v0 = vld1q_u8(hay.as_ptr().add(at + self.idx0));
                let v1 = vld1q_u8(hay.as_ptr().add(at + self.idx1));
                let eq = vandq_u8(vceqq_u8(v0, k0), vceqq_u8(v1, k1));
                if vmaxvq_u8(eq) != 0 {
                    let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(eq));
                    let mut m = vget_lane_u64::<0>(vreinterpret_u64_u8(nib));
                    while m != 0 {
                        let lane = (m.trailing_zeros() >> 2) as usize;
                        let pos = at + lane;
                        if self.confirm_at(hay, pos) {
                            return Some(pos);
                        }
                        m &= !(0xFu64 << (lane * 4));
                    }
                }
                at += 16;
            }
            if at + n <= hay.len() {
                self.find_scalar(hay, at)
            } else {
                None
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn find_wasm(&self, hay: &[u8]) -> Option<usize> {
        use core::arch::wasm32::*;
        let n = self.needle.len();
        let max_off = self.idx0.max(self.idx1);
        let limit = hay.len() - max_off;
        let k0 = u8x16_splat(self.b0);
        let k1 = u8x16_splat(self.b1);
        let mut at = 0usize;
        while at + 16 <= limit {
            // SAFETY: `at + 16 + max_off <= hay.len()`.
            let (v0, v1) = unsafe {
                (
                    v128_load(hay.as_ptr().add(at + self.idx0) as *const v128),
                    v128_load(hay.as_ptr().add(at + self.idx1) as *const v128),
                )
            };
            let eq = v128_and(u8x16_eq(v0, k0), u8x16_eq(v1, k1));
            let mut m = u8x16_bitmask(eq);
            while m != 0 {
                let pos = at + m.trailing_zeros() as usize;
                if self.confirm_at(hay, pos) {
                    return Some(pos);
                }
                m &= m.wrapping_sub(1);
            }
            at += 16;
        }
        if at + n <= hay.len() {
            self.find_scalar(hay, at)
        } else {
            None
        }
    }
}

#[inline]
fn load_u64_prefix(b: &[u8]) -> u64 {
    if b.len() >= 8 {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    } else {
        let mut buf = [0u8; 8];
        buf[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(buf)
    }
}

/// Fast SIMD pure-ASCII check (`all bytes < 0x80`), used both at pack ingestion
/// (`DocLoc::FLAG_PURE_ASCII`) and to certify ASCII windows per Appendix B.
#[inline]
#[must_use]
pub fn is_pure_ascii_simd(bytes: &[u8]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if bytes.len() >= 64 && detect::avx512bw() {
        // SAFETY: `avx512bw` verified by runtime probe.
        return unsafe { is_ascii_avx512(bytes) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if bytes.len() >= 32 && detect::avx2() {
            // SAFETY: `avx2` verified by runtime probe.
            return unsafe { is_ascii_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 enabled.
            return unsafe { is_ascii_sse2(bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if bytes.len() >= 16 {
        return is_ascii_neon(bytes);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if bytes.len() >= 16 {
        return is_ascii_wasm(bytes);
    }
    is_ascii_scalar(bytes)
}

#[inline]
fn is_ascii_scalar(bytes: &[u8]) -> bool {
    let (chunks, rest) = bytes.as_chunks::<8>();
    let mut acc: u64 = 0;
    for &c in chunks {
        acc |= u64::from_ne_bytes(c);
    }
    if (acc & 0x8080_8080_8080_8080) != 0 {
        return false;
    }
    rest.iter().all(|&b| b < 0x80)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn is_ascii_avx512(bytes: &[u8]) -> bool {
    use core::arch::x86_64::*;
    // SAFETY: AVX-512BW/F enabled; loop checks `at + 64 <= bytes.len()`.
    unsafe {
        let mut acc = _mm512_setzero_si512();
        let mut at = 0usize;
        let ptr = bytes.as_ptr();
        while at + 256 <= bytes.len() {
            let p = ptr.add(at);
            let o0 = _mm512_or_si512(
                _mm512_loadu_si512(p as *const __m512i),
                _mm512_loadu_si512(p.add(64) as *const __m512i),
            );
            let o1 = _mm512_or_si512(
                _mm512_loadu_si512(p.add(128) as *const __m512i),
                _mm512_loadu_si512(p.add(192) as *const __m512i),
            );
            let chunk = _mm512_or_si512(o0, o1);
            if _mm512_movepi8_mask(chunk) != 0 {
                return false;
            }
            at += 256;
        }
        while at + 64 <= bytes.len() {
            let v = _mm512_loadu_si512(ptr.add(at) as *const __m512i);
            acc = _mm512_or_si512(acc, v);
            at += 64;
        }
        if _mm512_movepi8_mask(acc) != 0 {
            return false;
        }
        is_ascii_scalar(&bytes[at..])
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
unsafe fn is_ascii_avx2(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: AVX2 enabled; loop checks `at + 32 <= bytes.len()`.
    unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut at = 0usize;
        let ptr = bytes.as_ptr();
        while at + 128 <= bytes.len() {
            let p = ptr.add(at);
            let o0 = _mm256_or_si256(
                _mm256_loadu_si256(p as *const __m256i),
                _mm256_loadu_si256(p.add(32) as *const __m256i),
            );
            let o1 = _mm256_or_si256(
                _mm256_loadu_si256(p.add(64) as *const __m256i),
                _mm256_loadu_si256(p.add(96) as *const __m256i),
            );
            let chunk = _mm256_or_si256(o0, o1);
            if _mm256_movemask_epi8(chunk) != 0 {
                return false;
            }
            at += 128;
        }
        while at + 32 <= bytes.len() {
            let v = _mm256_loadu_si256(ptr.add(at) as *const __m256i);
            acc = _mm256_or_si256(acc, v);
            at += 32;
        }
        if _mm256_movemask_epi8(acc) != 0 {
            return false;
        }
        is_ascii_scalar(&bytes[at..])
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "sse2")]
unsafe fn is_ascii_sse2(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: SSE2 enabled; loop checks `at + 16 <= bytes.len()`.
    unsafe {
        let mut acc = _mm_setzero_si128();
        let mut at = 0usize;
        let ptr = bytes.as_ptr();
        while at + 64 <= bytes.len() {
            let p = ptr.add(at);
            let o0 = _mm_or_si128(
                _mm_loadu_si128(p as *const __m128i),
                _mm_loadu_si128(p.add(16) as *const __m128i),
            );
            let o1 = _mm_or_si128(
                _mm_loadu_si128(p.add(32) as *const __m128i),
                _mm_loadu_si128(p.add(48) as *const __m128i),
            );
            let chunk = _mm_or_si128(o0, o1);
            if _mm_movemask_epi8(chunk) != 0 {
                return false;
            }
            at += 64;
        }
        while at + 16 <= bytes.len() {
            let v = _mm_loadu_si128(ptr.add(at) as *const __m128i);
            acc = _mm_or_si128(acc, v);
            at += 16;
        }
        if _mm_movemask_epi8(acc) != 0 {
            return false;
        }
        is_ascii_scalar(&bytes[at..])
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
fn is_ascii_neon(bytes: &[u8]) -> bool {
    use core::arch::aarch64::*;
    // SAFETY: ARM64 `neon` enabled; loop checks `at + 16 <= bytes.len()`.
    unsafe {
        let mut acc = vdupq_n_u8(0);
        let mut at = 0usize;
        let ptr = bytes.as_ptr();
        while at + 64 <= bytes.len() {
            let p = ptr.add(at);
            let o0 = vorrq_u8(vld1q_u8(p), vld1q_u8(p.add(16)));
            let o1 = vorrq_u8(vld1q_u8(p.add(32)), vld1q_u8(p.add(48)));
            if vmaxvq_u8(vorrq_u8(o0, o1)) >= 0x80 {
                return false;
            }
            at += 64;
        }
        while at + 16 <= bytes.len() {
            let v = vld1q_u8(ptr.add(at));
            acc = vorrq_u8(acc, v);
            at += 16;
        }
        if vmaxvq_u8(acc) >= 0x80 {
            return false;
        }
        is_ascii_scalar(&bytes[at..])
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn is_ascii_wasm(bytes: &[u8]) -> bool {
    use core::arch::wasm32::*;
    let mut acc = u8x16_splat(0);
    let mut at = 0usize;
    let ptr = bytes.as_ptr();
    while at + 64 <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let chunk = unsafe {
            let p = ptr.add(at);
            let o0 = v128_or(
                v128_load(p as *const v128),
                v128_load(p.add(16) as *const v128),
            );
            let o1 = v128_or(
                v128_load(p.add(32) as *const v128),
                v128_load(p.add(48) as *const v128),
            );
            v128_or(o0, o1)
        };
        if u8x16_bitmask(chunk) != 0 {
            return false;
        }
        at += 64;
    }
    while at + 16 <= bytes.len() {
        // SAFETY: `at + 16 <= bytes.len()`.
        let v = unsafe { v128_load(ptr.add(at) as *const v128) };
        acc = v128_or(acc, v);
        at += 16;
    }
    if u8x16_bitmask(acc) != 0 {
        return false;
    }
    is_ascii_scalar(&bytes[at..])
}
