// SPDX-License-Identifier: Apache-2.0

//! SIMD prefilter and `memchr_newline` (`#![no_std]` + `alloc`).
use super::ngram::RANK;
crate::x86_sse2! { use crate::detect; }
use alloc::vec::Vec;
macro_rules! dispatch_simd {
    ($min512:expr => $f512:expr, $cond512:expr ; $min256:expr => $f256:expr, $min128:expr => $f128:expr ; $fneon:expr, $fwasm:expr, $fallback:expr) => {{
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if $min512 && $cond512 {
            return unsafe { $f512 };
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if $min256 && detect::avx2() {
                return unsafe { $f256 };
            }
            if $min128 {
                return unsafe { $f128 };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if $min128 {
            return $fneon;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if $min128 {
            return $fwasm;
        }
        $fallback
    }};
}
#[inline]
pub fn memchr_newline(hay: &[u8]) -> Option<usize> {
    dispatch_simd!(
        hay.len() >= 64 => x86::memchr_nl_avx512(hay), detect::avx512bw() && detect::bmi2_popcnt();
        hay.len() >= 32 => x86::memchr_nl_avx2(hay), hay.len() >= 16 => x86::memchr_nl_sse2(hay);
        neon_p::memchr_nl(hay), wasm_p::memchr_nl(hay), hay.iter().position(|&b| b == b'\n')
    )
}
#[allow(unused_macros)]
macro_rules! def_is_ascii {
    ($bytes:expr, $w:expr, $vec:ty, $zero:expr, $load:ident, $or:ident, $has_non_ascii:expr) => {
        unsafe {
            let (mut acc, mut at, ptr): ($vec, usize, *const u8) = ($zero, 0, $bytes.as_ptr());
            while at + ($w * 4) <= $bytes.len() {
                let p = ptr.add(at);
                let c = $or(
                    $or($load(p as _), $load(p.add($w) as _)),
                    $or($load(p.add($w * 2) as _), $load(p.add($w * 3) as _)),
                );
                if $has_non_ascii(c) {
                    return false;
                }
                at += $w * 4;
            }
            while at + $w <= $bytes.len() {
                acc = $or(acc, $load(ptr.add(at) as _));
                at += $w;
            }
            !$has_non_ascii(acc) && is_ascii_scalar(&$bytes[at..])
        }
    };
}
#[allow(unused_macros)]
macro_rules! def_find_simd {
    ($pf:expr, $hay:expr, $w:expr, $sp:ident, $ld:ident, $eq:ident, $and:ident, $mask:expr) => {
        unsafe {
            let (limit, mut at, ptr) = ($hay.len() - $pf.idx0.max($pf.idx1), 0usize, $hay.as_ptr());
            let (k0, k1, p0, p1) = (
                $sp($pf.b0 as _),
                $sp($pf.b1 as _),
                ptr.add($pf.idx0),
                ptr.add($pf.idx1),
            );
            while at + $w <= limit {
                let m = $mask($and(
                    $eq($ld(p0.add(at) as _), k0),
                    $eq($ld(p1.add(at) as _), k1),
                ));
                if let Some(hit) = $pf.confirm_mask($hay, at, u64::from(m)) {
                    return Some(hit);
                }
                at += $w;
            }
            $pf.find_scalar($hay, at)
        }
    };
}
crate::x86_sse2! {
mod x86 {
    use super::*;
    use crate::x86_arch::*;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    pub(super) unsafe fn memchr_nl_avx512(hay: &[u8]) -> Option<usize> {
        unsafe {
            let (nl, p0, mut at) = (_mm512_set1_epi8(b'\n' as i8), hay.as_ptr(), 0usize);
            while at + 256 <= hay.len() {
                let p = p0.add(at);
                for off in [0usize, 64, 128, 192] {
                    let m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(off) as _), nl);
                    if m != 0 {
                        return Some(at + off + m.trailing_zeros() as usize);
                    }
                }
                at += 256;
            }
            while at + 64 <= hay.len() {
                let m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p0.add(at) as _), nl);
                if m != 0 {
                    return Some(at + m.trailing_zeros() as usize);
                }
                at += 64;
            }
            hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
        }
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn memchr_nl_avx2(hay: &[u8]) -> Option<usize> {
        unsafe {
            let (nl, p0, mut at) = (_mm256_set1_epi8(b'\n' as i8), hay.as_ptr(), 0usize);
            while at + 128 <= hay.len() {
                let p = p0.add(at);
                let (c0, c1, c2, c3) = (
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p as _), nl),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32) as _), nl),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(64) as _), nl),
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(96) as _), nl),
                );
                if _mm256_movemask_epi8(_mm256_or_si256(
                    _mm256_or_si256(c0, c1),
                    _mm256_or_si256(c2, c3),
                )) != 0
                {
                    for (off, c) in [(0, c0), (32, c1), (64, c2), (96, c3)] {
                        let m = _mm256_movemask_epi8(c) as u32;
                        if m != 0 {
                            return Some(at + off + m.trailing_zeros() as usize);
                        }
                    }
                }
                at += 128;
            }
            while at + 32 <= hay.len() {
                let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_loadu_si256(p0.add(at) as _),
                    nl,
                )) as u32;
                if m != 0 {
                    return Some(at + m.trailing_zeros() as usize);
                }
                at += 32;
            }
            hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
        }
    }
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn memchr_nl_sse2(hay: &[u8]) -> Option<usize> {
        unsafe {
            let (nl, mut at) = (_mm_set1_epi8(b'\n' as i8), 0usize);
            while at + 16 <= hay.len() {
                let m = _mm_movemask_epi8(_mm_cmpeq_epi8(
                    _mm_loadu_si128(hay.as_ptr().add(at) as _),
                    nl,
                )) as u32;
                if m != 0 {
                    return Some(at + m.trailing_zeros() as usize);
                }
                at += 16;
            }
            hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    pub(super) unsafe fn find_avx512(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        unsafe {
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr());
            let (k0, k1, p0, p1) = (
                _mm512_set1_epi8(pf.b0 as i8),
                _mm512_set1_epi8(pf.b1 as i8),
                ptr.add(pf.idx0),
                ptr.add(pf.idx1),
            );
            while at + 64 <= limit {
                let m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p0.add(at) as _), k0)
                    & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p1.add(at) as _), k1);
                if let Some(hit) = pf.confirm_mask(hay, at, m) {
                    return Some(hit);
                }
                at += 64;
            }
            pf.find_scalar(hay, at)
        }
    }
    macro_rules! def_find_x86 {
        ($name:ident, $feat:literal, $w:expr, $sp:ident, $ld:ident, $eq:ident, $and:ident, $mm:ident) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
                def_find_simd!(pf, hay, $w, $sp, $ld, $eq, $and, |v| $mm(v) as u32)
            }
        };
    }
    def_find_x86!(
        find_avx2,
        "avx2",
        32,
        _mm256_set1_epi8,
        _mm256_loadu_si256,
        _mm256_cmpeq_epi8,
        _mm256_and_si256,
        _mm256_movemask_epi8
    );
    def_find_x86!(
        find_sse2,
        "sse2",
        16,
        _mm_set1_epi8,
        _mm_loadu_si128,
        _mm_cmpeq_epi8,
        _mm_and_si128,
        _mm_movemask_epi8
    );
    macro_rules! def_ascii_x86 {
        ($($(#[$m:meta])? $name:ident($feat:literal, $w:expr, $ty:ty, $z:expr, $ld:ident, $or:ident, $mv:ident)),* $(,)?) => {
            $(
                $(#[$m])?
                #[target_feature(enable = $feat)]
                pub(super) unsafe fn $name(bytes: &[u8]) -> bool {
                    def_is_ascii!(bytes, $w, $ty, $z, $ld, $or, |v| $mv(v) != 0)
                }
            )*
        };
    }
    def_ascii_x86!(
        #[cfg(target_arch = "x86_64")]
        is_ascii_avx512(
            "avx512f,avx512bw",
            64,
            __m512i,
            _mm512_setzero_si512(),
            _mm512_loadu_si512,
            _mm512_or_si512,
            _mm512_movepi8_mask
        ),
        is_ascii_avx2(
            "avx2",
            32,
            __m256i,
            _mm256_setzero_si256(),
            _mm256_loadu_si256,
            _mm256_or_si256,
            _mm256_movemask_epi8
        ),
        is_ascii_sse2(
            "sse2",
            16,
            __m128i,
            _mm_setzero_si128(),
            _mm_loadu_si128,
            _mm_or_si128,
            _mm_movemask_epi8
        ),
    );
}
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_p {
    use super::*;
    use core::arch::aarch64::*;
    pub(super) fn memchr_nl(hay: &[u8]) -> Option<usize> {
        unsafe {
            let (nl, mut at) = (vdupq_n_u8(b'\n'), 0usize);
            while at + 16 <= hay.len() {
                let eq = vceqq_u8(vld1q_u8(hay.as_ptr().add(at)), nl);
                if vmaxvq_u8(eq) != 0 {
                    let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(eq));
                    return Some(
                        at + (vget_lane_u64::<0>(vreinterpret_u64_u8(nib)).trailing_zeros() >> 2)
                            as usize,
                    );
                }
                at += 16;
            }
            hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
        }
    }
    pub(super) fn find(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        unsafe {
            let (limit, mut at, ptr) = (hay.len() - pf.idx0.max(pf.idx1), 0usize, hay.as_ptr());
            let (k0, k1) = (vdupq_n_u8(pf.b0), vdupq_n_u8(pf.b1));
            while at + 16 <= limit {
                let eq = vandq_u8(
                    vceqq_u8(vld1q_u8(ptr.add(at + pf.idx0)), k0),
                    vceqq_u8(vld1q_u8(ptr.add(at + pf.idx1)), k1),
                );
                if vmaxvq_u8(eq) != 0 {
                    let nib = vshrn_n_u16::<4>(vreinterpretq_u16_u8(eq));
                    let mut m = vget_lane_u64::<0>(vreinterpret_u64_u8(nib));
                    while m != 0 {
                        let lane = (m.trailing_zeros() >> 2) as usize;
                        if pf.confirm_at(hay, at + lane) {
                            return Some(at + lane);
                        }
                        m &= !(0xFu64 << (lane * 4));
                    }
                }
                at += 16;
            }
            pf.find_scalar(hay, at)
        }
    }
    pub(super) fn is_ascii(bytes: &[u8]) -> bool {
        def_is_ascii!(
            bytes,
            16,
            uint8x16_t,
            vdupq_n_u8(0),
            vld1q_u8,
            vorrq_u8,
            |v| vmaxvq_u8(v) >= 0x80
        )
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_p {
    use super::*;
    use core::arch::wasm32::*;
    pub(super) fn memchr_nl(hay: &[u8]) -> Option<usize> {
        let (nl, mut at) = (u8x16_splat(b'\n'), 0usize);
        while at + 16 <= hay.len() {
            let m = u8x16_bitmask(u8x16_eq(
                unsafe { v128_load(hay.as_ptr().add(at) as _) },
                nl,
            ));
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 16;
        }
        hay[at..].iter().position(|&b| b == b'\n').map(|p| at + p)
    }
    pub(super) fn find(pf: &NibblePrefilter, hay: &[u8]) -> Option<usize> {
        def_find_simd!(
            pf,
            hay,
            16,
            u8x16_splat,
            v128_load,
            u8x16_eq,
            v128_and,
            u8x16_bitmask
        )
    }
    pub(super) fn is_ascii(bytes: &[u8]) -> bool {
        def_is_ascii!(
            bytes,
            16,
            v128,
            u8x16_splat(0),
            v128_load,
            v128_or,
            |v| u8x16_bitmask(v) != 0
        )
    }
}
/// Diodic SIMD rare-pair literal prefilter with register-width `u64` confirmation.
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
    pub fn new(needle: &[u8]) -> Option<Self> {
        if needle.is_empty() {
            return None;
        }
        let best = |skip: Option<usize>| {
            needle
                .iter()
                .enumerate()
                .filter(|&(i, _)| Some(i) != skip)
                .min_by_key(|&(i, &b)| (RANK[b as usize], i))
                .map_or(0, |(i, _)| i)
        };
        let b0 = best(None);
        let (idx0, idx1) = if needle.len() == 1 {
            (0, 0)
        } else {
            (b0, best(Some(b0)))
        };
        let clen = needle.len().min(8);
        let confirm_mask = if clen == 8 {
            u64::MAX
        } else {
            (1u64 << (8 * clen)) - 1
        };
        let mut buf = [0u8; 8];
        buf[..clen].copy_from_slice(&needle[..clen]);
        Some(Self {
            needle: needle.to_vec(),
            idx0,
            b0: needle[idx0],
            idx1,
            b1: needle[idx1],
            confirm_key: u64::from_le_bytes(buf) & confirm_mask,
            confirm_mask,
        })
    }
    #[inline]
    pub fn matches(&self, hay: &[u8]) -> bool {
        self.find_first(hay).is_some()
    }
    #[inline]
    pub fn find_first(&self, hay: &[u8]) -> Option<usize> {
        if hay.len() < self.needle.len() {
            return None;
        }
        let max_off = self.idx0.max(self.idx1);
        dispatch_simd!(
            hay.len() >= 64 + max_off => x86::find_avx512(self, hay), detect::avx512bw() && detect::bmi2_popcnt();
            hay.len() >= 32 + max_off => x86::find_avx2(self, hay), hay.len() >= 16 + max_off => x86::find_sse2(self, hay);
            neon_p::find(self, hay), wasm_p::find(self, hay), { let _ = max_off; self.find_scalar(hay, 0) }
        )
    }
    #[inline(always)]
    fn confirm_at(&self, hay: &[u8], at: usize) -> bool {
        let n = self.needle.len();
        at + n <= hay.len()
            && if at + 8 <= hay.len() {
                let w =
                    u64::from_le(unsafe { (hay.as_ptr().add(at) as *const u64).read_unaligned() });
                (w & self.confirm_mask) == self.confirm_key
                    && (n <= 8 || hay[at + 8..at + n] == self.needle[8..])
            } else {
                hay[at..at + n] == self.needle[..]
            }
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn confirm_mask(&self, hay: &[u8], base: usize, mut m: u64) -> Option<usize> {
        while m != 0 {
            let pos = base + m.trailing_zeros() as usize;
            if self.confirm_at(hay, pos) {
                return Some(pos);
            }
            m &= m.wrapping_sub(1);
        }
        None
    }
    #[inline]
    fn find_scalar(&self, hay: &[u8], mut i: usize) -> Option<usize> {
        let end = hay.len().checked_sub(self.needle.len()).map(|v| v + 1)?;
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
}
#[inline]
pub fn is_pure_ascii_simd(bytes: &[u8]) -> bool {
    dispatch_simd!(
        bytes.len() >= 64 => x86::is_ascii_avx512(bytes), detect::avx512bw();
        bytes.len() >= 32 => x86::is_ascii_avx2(bytes), bytes.len() >= 16 => x86::is_ascii_sse2(bytes);
        neon_p::is_ascii(bytes), wasm_p::is_ascii(bytes), is_ascii_scalar(bytes)
    )
}
#[inline]
fn is_ascii_scalar(bytes: &[u8]) -> bool {
    let (chunks, rest) = bytes.as_chunks::<8>();
    let acc = chunks.iter().fold(0u64, |a, &c| a | u64::from_ne_bytes(c));
    (acc & 0x8080_8080_8080_8080) == 0 && rest.iter().all(|&b| b < 0x80)
}
