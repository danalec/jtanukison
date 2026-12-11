// SPDX-License-Identifier: Apache-2.0

//! High-speed raw-to-raw JSON whitespace minifier (`#![no_std]` + `alloc`).
//!
//! Runtime-dispatched across `AVX-512VBMI2` (`VPCOMPRESSB`), `AVX2`, `SSE4.2`,
//! ARM64 `NEON`, WebAssembly `simd128`, and portable scalar kernels. Strips
//! ASCII whitespace outside strings while keeping string contents (and UTF-8
//! sequences) verbatim, and rejects unterminated string literals at EOF.
//!
//! ```rust
//! use jtanukison::{minify, minify_into, JsonParseError};
//!
//! let input = "{\n  \"k\": \"v with spaces\",\n  \"n\": [1, 2]\n}";
//! assert_eq!(minify(input)?, r#"{"k":"v with spaces","n":[1,2]}"#);
//!
//! let mut buf = Vec::new();
//! minify_into(input, &mut buf)?;
//! assert_eq!(buf, br#"{"k":"v with spaces","n":[1,2]}"#);
//! # Ok::<(), JsonParseError>(())
//! ```

use alloc::string::String;
use alloc::vec::Vec;

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::detect;
use crate::json_scan::{self, Carry};
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::json_scan::{compact_string_masks, prefix_xor};
use crate::parser::JsonParseError;

/// Minify `input` into a new compact `String`, removing whitespace outside strings.
pub fn minify(input: &str) -> Result<String, JsonParseError> {
    let mut out = Vec::new();
    minify_into(input, &mut out)?;
    // SAFETY: `input` is valid UTF-8 and minification only drops ASCII whitespace outside strings.
    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// Minify `input` into `out` (cleared first), reusing its capacity.
pub fn minify_into(input: &str, out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    minify_bytes_into(input.as_bytes(), out)
}

/// Minify raw UTF-8 JSON bytes into `out` (cleared first), reusing its capacity.
pub fn minify_bytes_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    out.clear();
    if bytes.is_empty() {
        return Ok(());
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if json_scan::has_avx512_json() && detect::bmi2_popcnt() {
        // SAFETY: `has_avx512_json` and `bmi2_popcnt` verified AVX512F/BW/VL/VBMI2 + PCLMULQDQ + BMI1/2 + LZCNT + POPCNT.
        return unsafe { minify_avx512_into(bytes, out) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if json_scan::has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` verified AVX2 + PCLMULQDQ.
            return unsafe { minify_avx2_into(bytes, out) };
        }
        if json_scan::has_sse42() {
            // SAFETY: `has_sse42` verified SSSE3 + SSE4.1 + SSE4.2.
            return unsafe { minify_sse42_into(bytes, out) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return minify_neon_into(bytes, out);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return minify_wasm_into(bytes, out);
    }
    #[allow(unreachable_code)]
    minify_scalar_into(bytes, out)
}

#[cold]
#[inline(never)]
fn unterminated_string_err(bytes: &[u8]) -> JsonParseError {
    let mut line = 1usize;
    let mut col = 1usize;
    for &b in bytes {
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    JsonParseError {
        message: String::from("Unterminated string"),
        line,
        col,
    }
}

#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
static SHUFFLE_LUT_8: [[u8; 8]; 256] = {
    let mut lut = [[0x80u8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut out_idx = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (m & (1 << bit)) != 0 {
                lut[m][out_idx] = bit as u8;
                out_idx += 1;
            }
            bit += 1;
        }
        m += 1;
    }
    lut
};

/// Compress bytes of `[src..src+64)` selected by `keep` in 8-byte SIMD shuffle chunks.
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "ssse3")]
#[inline]
unsafe fn compress_tail_mask(src: *const u8, mut dst: *mut u8, mut keep: u64) -> *mut u8 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    // SAFETY: caller ensures 64 readable bytes at `src` and >= 64+8 writable bytes at `dst`.
    unsafe {
        let mut off = 0usize;
        while keep != 0 {
            let m = (keep & 0xFF) as usize;
            if m == 0xFF {
                let v = _mm_loadl_epi64(src.add(off) as *const __m128i);
                _mm_storel_epi64(dst as *mut __m128i, v);
                dst = dst.add(8);
            } else if m != 0 {
                let v = _mm_loadl_epi64(src.add(off) as *const __m128i);
                let shuf = _mm_loadl_epi64(SHUFFLE_LUT_8.as_ptr().add(m) as *const __m128i);
                let comp = _mm_shuffle_epi8(v, shuf);
                _mm_storel_epi64(dst as *mut __m128i, comp);
                dst = dst.add(m.count_ones() as usize);
            }
            keep >>= 8;
            off += 8;
        }
        dst
    }
}

/// Compress bytes of `[src..src+64)` selected by `keep` using NEON 8-byte `vtbl`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
unsafe fn compress_tail_mask(src: *const u8, mut dst: *mut u8, mut keep: u64) -> *mut u8 {
    use core::arch::aarch64::*;
    // SAFETY: caller ensures 64 readable bytes at `src` and >= 64+8 writable bytes at `dst`.
    unsafe {
        let mut off = 0usize;
        while keep != 0 {
            let m = (keep & 0xFF) as usize;
            if m == 0xFF {
                let v = vld1_u8(src.add(off));
                vst1_u8(dst, v);
                dst = dst.add(8);
            } else if m != 0 {
                let v = vcombine_u8(vld1_u8(src.add(off)), vdup_n_u8(0));
                let shuf = vld1_u8(SHUFFLE_LUT_8.as_ptr().add(m) as *const u8);
                let comp = vqtbl1_u8(v, shuf);
                vst1_u8(dst, comp);
                dst = dst.add(m.count_ones() as usize);
            }
            keep >>= 8;
            off += 8;
        }
        dst
    }
}

/// Compress bytes of `[src..src+64)` selected by `keep` using WASM `simd128` 8-byte swizzle.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn compress_tail_mask(src: *const u8, mut dst: *mut u8, mut keep: u64) -> *mut u8 {
    use core::arch::wasm32::*;
    // SAFETY: caller ensures 64 readable bytes at `src` and >= 64+8 writable bytes at `dst`.
    unsafe {
        let mut off = 0usize;
        while keep != 0 {
            let m = (keep & 0xFF) as usize;
            if m == 0xFF {
                let v = v128_load64_zero(src.add(off) as *const u64);
                v128_store64_lane::<0>(v, dst as *mut u64);
                dst = dst.add(8);
            } else if m != 0 {
                let v = v128_load64_zero(src.add(off) as *const u64);
                let shuf = v128_load64_zero(SHUFFLE_LUT_8.as_ptr().add(m) as *const u64);
                let comp = u8x16_swizzle(v, shuf);
                v128_store64_lane::<0>(comp, dst as *mut u64);
                dst = dst.add(m.count_ones() as usize);
            }
            keep >>= 8;
            off += 8;
        }
        dst
    }
}

/// Finish `< 64` tail bytes after SIMD block loop cleanly using carried quote/backslash state.
#[inline]
unsafe fn finish_minify_tail(
    bytes: &[u8],
    at: usize,
    mut carry: Carry,
    dst_base: *mut u8,
    mut dst: *mut u8,
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    let mut esc = carry.run && carry.parity;
    let mut in_str = carry.in_string;
    for &b in &bytes[at..] {
        let boundary = b == b'"' && !esc;
        esc = b == b'\\' && !esc;
        if in_str {
            // SAFETY: caller reserved `bytes.len() + 128` bytes.
            unsafe {
                *dst = b;
                dst = dst.add(1);
            }
            if boundary {
                in_str = false;
            }
        } else {
            if boundary {
                in_str = true;
            }
            if !json_scan::is_whitespace(b) {
                // SAFETY: caller reserved `bytes.len() + 128` bytes.
                unsafe {
                    *dst = b;
                    dst = dst.add(1);
                }
            }
        }
    }
    let written = (dst as usize) - (dst_base as usize);
    // SAFETY: all bytes `[0..written)` were initialized.
    unsafe { out.set_len(written) };
    carry.in_string = in_str;
    if carry.in_string {
        return Err(unterminated_string_err(bytes));
    }
    Ok(())
}

pub(crate) fn minify_scalar_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    out.clear();
    out.reserve(bytes.len());
    let dst_base = out.as_mut_ptr();
    // SAFETY: `bytes.len()` reserved above; tail writes at most 1 byte per input byte.
    unsafe { finish_minify_tail(bytes, 0, Carry::default(), dst_base, dst_base, out) }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt")]
pub(crate) unsafe fn minify_avx512_into(
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    use core::arch::x86_64::*;

    if bytes.len() < 64 {
        return minify_scalar_into(bytes, out);
    }

    const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;

    #[inline(always)]
    unsafe fn clmul_ones(x: u64, ones: __m128i) -> u64 {
        // SAFETY: `pclmulqdq` enabled by outer function contract.
        unsafe {
            let a = _mm_cvtsi64_si128(x as i64);
            _mm_cvtsi128_si64(_mm_clmulepi64_si128(a, ones, 0x00)) as u64
        }
    }

    #[inline(always)]
    fn esc_parity(bs: u64, prev_escaped: &mut u64) -> u64 {
        let first_is_escaped = *prev_escaped;
        let potential_escape = bs & !first_is_escaped;
        let maybe_escaped_and_odd = (potential_escape << 1) | ODD_BITS;
        let escape_and_terminal = maybe_escaped_and_odd.wrapping_sub(potential_escape) ^ ODD_BITS;
        let escaped_all = escape_and_terminal ^ (bs | first_is_escaped);
        let escape = escape_and_terminal & bs;
        *prev_escaped = escape >> 63;
        escaped_all
    }

    out.clear();
    out.reserve(bytes.len() + 128);
    let dst_base = out.as_mut_ptr();
    let mut dst = dst_base;
    let mut prev_in_string: u64 = 0;
    let mut prev_escaped: u64 = 0;
    let len = bytes.len();

    // SAFETY: target features established by function contract; bounds checked via `end128` / `end64`.
    unsafe {
        let ws_tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(
            json_scan::avx2::WS_SHUFTI.as_ptr() as *const __m128i
        ));
        let quote_v = _mm512_set1_epi8(b'"' as i8);
        let bs_v = _mm512_set1_epi8(b'\\' as i8);
        let ones = _mm_set1_epi64x(-1);

        let mut p = bytes.as_ptr();
        let end128 = p.add(len & !127);

        while p < end128 {
            let v0 = _mm512_loadu_si512(p as *const __m512i);
            let v1 = _mm512_loadu_si512(p.add(64) as *const __m512i);

            let ws0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_tbl, v0));
            let q0 = _mm512_cmpeq_epi8_mask(v0, quote_v);
            let bs0 = _mm512_cmpeq_epi8_mask(v0, bs_v);

            let ws1 = _mm512_cmpeq_epi8_mask(v1, _mm512_shuffle_epi8(ws_tbl, v1));
            let q1 = _mm512_cmpeq_epi8_mask(v1, quote_v);
            let bs1 = _mm512_cmpeq_epi8_mask(v1, bs_v);

            let (in_str0, in_str1) = if (bs0 | bs1 | prev_escaped) == 0 {
                if (q0 | q1) == 0 {
                    (prev_in_string, prev_in_string)
                } else {
                    let s0 = clmul_ones(q0, ones) ^ prev_in_string;
                    let p0_end = ((s0 as i64) >> 63) as u64;
                    let s1 = clmul_ones(q1, ones) ^ p0_end;
                    prev_in_string = ((s1 as i64) >> 63) as u64;
                    (s0, s1)
                }
            } else {
                let esc0 = esc_parity(bs0, &mut prev_escaped);
                let t0 = q0 & !esc0;
                let s0 = clmul_ones(t0, ones) ^ prev_in_string;
                let p0_end = ((s0 as i64) >> 63) as u64;

                let esc1 = esc_parity(bs1, &mut prev_escaped);
                let t1 = q1 & !esc1;
                let s1 = clmul_ones(t1, ones) ^ p0_end;
                prev_in_string = ((s1 as i64) >> 63) as u64;
                (s0, s1)
            };

            let drop0 = ws0 & !in_str0;
            let drop1 = ws1 & !in_str1;
            if (drop0 | drop1) == 0 {
                _mm512_storeu_si512(dst as *mut __m512i, v0);
                _mm512_storeu_si512(dst.add(64) as *mut __m512i, v1);
                dst = dst.add(128);
            } else {
                let keep0 = !drop0;
                let c0 = _mm512_maskz_compress_epi8(keep0, v0);
                _mm512_storeu_si512(dst as *mut __m512i, c0);
                dst = dst.add(keep0.count_ones() as usize);

                let keep1 = !drop1;
                let c1 = _mm512_maskz_compress_epi8(keep1, v1);
                _mm512_storeu_si512(dst as *mut __m512i, c1);
                dst = dst.add(keep1.count_ones() as usize);
            }

            p = p.add(128);
        }

        let end64 = bytes.as_ptr().add(len & !63);
        if p < end64 {
            let v0 = _mm512_loadu_si512(p as *const __m512i);
            let ws0 = _mm512_cmpeq_epi8_mask(v0, _mm512_shuffle_epi8(ws_tbl, v0));
            let q0 = _mm512_cmpeq_epi8_mask(v0, quote_v);
            let bs0 = _mm512_cmpeq_epi8_mask(v0, bs_v);

            let esc0 = esc_parity(bs0, &mut prev_escaped);
            let t0 = q0 & !esc0;
            let in_str0 = clmul_ones(t0, ones) ^ prev_in_string;
            prev_in_string = ((in_str0 as i64) >> 63) as u64;

            let drop0 = ws0 & !in_str0;
            if drop0 == 0 {
                _mm512_storeu_si512(dst as *mut __m512i, v0);
                dst = dst.add(64);
            } else {
                let keep0 = !drop0;
                let c0 = _mm512_maskz_compress_epi8(keep0, v0);
                _mm512_storeu_si512(dst as *mut __m512i, c0);
                dst = dst.add(keep0.count_ones() as usize);
            }
            p = p.add(64);
        }

        let at = (p as usize) - (bytes.as_ptr() as usize);
        let carry = Carry {
            in_string: prev_in_string != 0,
            run: prev_escaped != 0,
            parity: prev_escaped != 0,
        };
        finish_minify_tail(bytes, at, carry, dst_base, dst, out)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2,pclmulqdq")]
pub(crate) unsafe fn minify_avx2_into(
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    if bytes.len() < 64 {
        return minify_scalar_into(bytes, out);
    }

    out.clear();
    out.reserve(bytes.len() + 128);
    let dst_base = out.as_mut_ptr();
    let mut dst = dst_base;
    let mut carry = Carry::default();
    let mut at = 0usize;

    // SAFETY: AVX2 + PCLMULQDQ enabled by contract; bounds checked per loop.
    unsafe {
        let ws_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            json_scan::avx2::WS_SHUFTI.as_ptr() as *const __m128i,
        ));
        let quote_ch = _mm256_set1_epi8(b'"' as i8);
        let bs_ch = _mm256_set1_epi8(b'\\' as i8);

        while at + 64 <= bytes.len() {
            let p0 = bytes.as_ptr().add(at);
            let p1 = p0.add(32);
            let v0 = _mm256_loadu_si256(p0 as *const __m256i);
            let v1 = _mm256_loadu_si256(p1 as *const __m256i);

            let ws0 =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, _mm256_shuffle_epi8(ws_tbl, v0))) as u32;
            let ws1 =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, _mm256_shuffle_epi8(ws_tbl, v1))) as u32;
            let ws = u64::from(ws0) | (u64::from(ws1) << 32);

            let q0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, quote_ch)) as u32;
            let q1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, quote_ch)) as u32;
            let q = u64::from(q0) | (u64::from(q1) << 32);

            let drop = if q == 0 {
                if *p0.add(63) == b'\\' {
                    let b0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, bs_ch)) as u32;
                    let b1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, bs_ch)) as u32;
                    let bs = u64::from(b0) | (u64::from(b1) << 32);
                    let _ = compact_string_masks(0, bs, &mut carry, |_| 0);
                } else {
                    carry.run = false;
                    carry.parity = false;
                }
                if !carry.in_string { ws } else { 0 }
            } else {
                let b0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, bs_ch)) as u32;
                let b1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, bs_ch)) as u32;
                let bs = u64::from(b0) | (u64::from(b1) << 32);
                let (_toggle, in_string, _) = compact_string_masks(q, bs, &mut carry, |x| {
                    json_scan::avx2::prefix_xor_clmul(x)
                });
                ws & !in_string
            };

            if drop == 0 {
                _mm256_storeu_si256(dst as *mut __m256i, v0);
                _mm256_storeu_si256(dst.add(32) as *mut __m256i, v1);
                dst = dst.add(64);
            } else {
                dst = compress_tail_mask(p0, dst, !drop);
            }
            at += 64;
        }

        finish_minify_tail(bytes, at, carry, dst_base, dst, out)
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "ssse3,sse4.1,sse4.2")]
pub(crate) unsafe fn minify_sse42_into(
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    if bytes.len() < 64 {
        return minify_scalar_into(bytes, out);
    }
    if detect::pclmulqdq() {
        // SAFETY: `pclmulqdq` verified by runtime probe.
        unsafe { minify_sse42_clmul(bytes, out) }
    } else {
        // SAFETY: SSSE3 + SSE4.1 + SSE4.2 established by caller.
        unsafe { minify_sse42_impl::<false>(bytes, out) }
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
unsafe fn minify_sse42_clmul(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    // SAFETY: `pclmulqdq` + SSE4.2 enabled by wrapper contract.
    unsafe { minify_sse42_impl::<true>(bytes, out) }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[inline(always)]
unsafe fn minify_sse42_impl<const USE_CLMUL: bool>(
    bytes: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    out.clear();
    out.reserve(bytes.len() + 128);
    let dst_base = out.as_mut_ptr();
    let mut dst = dst_base;
    let mut carry = Carry::default();
    let mut at = 0usize;

    // SAFETY: SSE4.2 enabled by contract; bounds checked per loop.
    unsafe {
        let ws_tbl = _mm_loadu_si128(json_scan::avx2::WS_SHUFTI.as_ptr() as *const __m128i);
        let quote_ch = _mm_set1_epi8(b'"' as i8);
        let bs_ch = _mm_set1_epi8(b'\\' as i8);

        while at + 64 <= bytes.len() {
            let p = bytes.as_ptr().add(at);
            let v0 = _mm_loadu_si128(p as *const __m128i);
            let v1 = _mm_loadu_si128(p.add(16) as *const __m128i);
            let v2 = _mm_loadu_si128(p.add(32) as *const __m128i);
            let v3 = _mm_loadu_si128(p.add(48) as *const __m128i);

            let ws0 =
                (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, _mm_shuffle_epi8(ws_tbl, v0))) as u16) as u64;
            let ws1 =
                (_mm_movemask_epi8(_mm_cmpeq_epi8(v1, _mm_shuffle_epi8(ws_tbl, v1))) as u16) as u64;
            let ws2 =
                (_mm_movemask_epi8(_mm_cmpeq_epi8(v2, _mm_shuffle_epi8(ws_tbl, v2))) as u16) as u64;
            let ws3 =
                (_mm_movemask_epi8(_mm_cmpeq_epi8(v3, _mm_shuffle_epi8(ws_tbl, v3))) as u16) as u64;
            let ws = ws0 | (ws1 << 16) | (ws2 << 32) | (ws3 << 48);

            let q0 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, quote_ch)) as u16) as u64;
            let q1 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v1, quote_ch)) as u16) as u64;
            let q2 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v2, quote_ch)) as u16) as u64;
            let q3 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v3, quote_ch)) as u16) as u64;
            let q = q0 | (q1 << 16) | (q2 << 32) | (q3 << 48);

            let b0 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v0, bs_ch)) as u16) as u64;
            let b1 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v1, bs_ch)) as u16) as u64;
            let b2 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v2, bs_ch)) as u16) as u64;
            let b3 = (_mm_movemask_epi8(_mm_cmpeq_epi8(v3, bs_ch)) as u16) as u64;
            let bs = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);

            let (_toggle, in_string, _) = compact_string_masks(q, bs, &mut carry, |x| {
                if USE_CLMUL {
                    json_scan::avx2::prefix_xor_clmul(x)
                } else {
                    prefix_xor(x)
                }
            });
            let drop = ws & !in_string;
            if drop == 0 {
                core::ptr::copy_nonoverlapping(p, dst, 64);
                dst = dst.add(64);
            } else {
                dst = compress_tail_mask(p, dst, !drop);
            }
            at += 64;
        }

        finish_minify_tail(bytes, at, carry, dst_base, dst, out)
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) fn minify_neon_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    use core::arch::aarch64::*;
    if bytes.len() < 64 {
        return minify_scalar_into(bytes, out);
    }
    const WS_SHUFTI: [u8; 16] = [
        b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
    ];

    out.clear();
    out.reserve(bytes.len() + 128);
    let dst_base = out.as_mut_ptr();
    let mut dst = dst_base;
    let mut carry = Carry::default();
    let mut at = 0usize;

    // SAFETY: ARM64 `neon` enabled; bounds checked per iteration.
    unsafe {
        let ws_tbl = vld1q_u8(WS_SHUFTI.as_ptr());
        let nib_mask = vdupq_n_u8(0x0F);
        let quote_ch = vdupq_n_u8(b'"');
        let bs_ch = vdupq_n_u8(b'\\');

        while at + 64 <= bytes.len() {
            let p = bytes.as_ptr().add(at);
            let x = vld4q_u8(p);
            let ws = json_scan::neon::neon_movemask_bulk(
                vceqq_u8(x.0, vqtbl1q_u8(ws_tbl, vandq_u8(x.0, nib_mask))),
                vceqq_u8(x.1, vqtbl1q_u8(ws_tbl, vandq_u8(x.1, nib_mask))),
                vceqq_u8(x.2, vqtbl1q_u8(ws_tbl, vandq_u8(x.2, nib_mask))),
                vceqq_u8(x.3, vqtbl1q_u8(ws_tbl, vandq_u8(x.3, nib_mask))),
            );
            let q = json_scan::neon::neon_movemask_bulk(
                vceqq_u8(x.0, quote_ch),
                vceqq_u8(x.1, quote_ch),
                vceqq_u8(x.2, quote_ch),
                vceqq_u8(x.3, quote_ch),
            );
            let bs = json_scan::neon::neon_movemask_bulk(
                vceqq_u8(x.0, bs_ch),
                vceqq_u8(x.1, bs_ch),
                vceqq_u8(x.2, bs_ch),
                vceqq_u8(x.3, bs_ch),
            );
            let (_toggle, in_string, _) = compact_string_masks(q, bs, &mut carry, prefix_xor);
            let drop = ws & !in_string;
            if drop == 0 {
                core::ptr::copy_nonoverlapping(p, dst, 64);
                dst = dst.add(64);
            } else {
                dst = compress_tail_mask(p, dst, !drop);
            }
            at += 64;
        }
        finish_minify_tail(bytes, at, carry, dst_base, dst, out)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) fn minify_wasm_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    use core::arch::wasm32::*;
    if bytes.len() < 64 {
        return minify_scalar_into(bytes, out);
    }
    const WS_TABLE: v128 = u8x16(
        b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
    );

    out.clear();
    out.reserve(bytes.len() + 128);
    let dst_base = out.as_mut_ptr();
    let mut dst = dst_base;
    let mut carry = Carry::default();
    let mut at = 0usize;
    let nib_mask = u8x16_splat(0x0F);
    let quote_ch = u8x16_splat(b'"');
    let bs_ch = u8x16_splat(b'\\');

    // SAFETY: bounds checked per loop; `bytes.len() + 128` reserved in `out`.
    unsafe {
        while at + 64 <= bytes.len() {
            let p = bytes.as_ptr().add(at);
            let v0 = v128_load(p as *const v128);
            let v1 = v128_load(p.add(16) as *const v128);
            let v2 = v128_load(p.add(32) as *const v128);
            let v3 = v128_load(p.add(48) as *const v128);

            let ws = u64::from(u8x16_bitmask(u8x16_eq(
                v0,
                u8x16_swizzle(WS_TABLE, v128_and(v0, nib_mask)),
            ))) | (u64::from(u8x16_bitmask(u8x16_eq(
                v1,
                u8x16_swizzle(WS_TABLE, v128_and(v1, nib_mask)),
            ))) << 16)
                | (u64::from(u8x16_bitmask(u8x16_eq(
                    v2,
                    u8x16_swizzle(WS_TABLE, v128_and(v2, nib_mask)),
                ))) << 32)
                | (u64::from(u8x16_bitmask(u8x16_eq(
                    v3,
                    u8x16_swizzle(WS_TABLE, v128_and(v3, nib_mask)),
                ))) << 48);

            let q = u64::from(u8x16_bitmask(u8x16_eq(v0, quote_ch)))
                | (u64::from(u8x16_bitmask(u8x16_eq(v1, quote_ch))) << 16)
                | (u64::from(u8x16_bitmask(u8x16_eq(v2, quote_ch))) << 32)
                | (u64::from(u8x16_bitmask(u8x16_eq(v3, quote_ch))) << 48);

            let bs = u64::from(u8x16_bitmask(u8x16_eq(v0, bs_ch)))
                | (u64::from(u8x16_bitmask(u8x16_eq(v1, bs_ch))) << 16)
                | (u64::from(u8x16_bitmask(u8x16_eq(v2, bs_ch))) << 32)
                | (u64::from(u8x16_bitmask(u8x16_eq(v3, bs_ch))) << 48);

            let (_toggle, in_string, _) = compact_string_masks(q, bs, &mut carry, prefix_xor);
            let drop = ws & !in_string;
            if drop == 0 {
                core::ptr::copy_nonoverlapping(p, dst, 64);
                dst = dst.add(64);
            } else {
                dst = compress_tail_mask(p, dst, !drop);
            }
            at += 64;
        }
        finish_minify_tail(bytes, at, carry, dst_base, dst, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn minify_simd_paths_agree_with_scalar_across_edges_and_escapes() {
        let mut corpus = alloc::string::String::new();
        for i in 0..8 {
            corpus.push_str(&format!(
                "  {{ \"id\" : {i} , \"s\" : \" keep  spaces \\t \\\" \\\\\\\\ end {i} \" , \"arr\" : [ 1 , 2 , 3 ] }} , \n"
            ));
        }
        corpus.push_str("  \"trailing café \\\"quote\\\"\"  ");
        let bytes = corpus.as_bytes();

        for len in [
            0,
            1,
            15,
            31,
            32,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            bytes.len(),
        ] {
            let slice = &bytes[..len];
            let mut want = Vec::new();
            let res_sc = minify_scalar_into(slice, &mut want);

            let mut got = Vec::new();
            let res_disp = minify_bytes_into(slice, &mut got);
            assert_eq!(res_sc.is_ok(), res_disp.is_ok(), "len={len}");
            if res_sc.is_ok() {
                assert_eq!(got, want, "dispatched len={len}");
            }

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if json_scan::has_avx512_json() && detect::bmi2_popcnt() {
                let mut g512 = Vec::new();
                let r512 = unsafe { minify_avx512_into(slice, &mut g512) };
                assert_eq!(r512.is_ok(), res_sc.is_ok(), "avx512 len={len}");
                if r512.is_ok() {
                    assert_eq!(g512, want, "avx512 bytes len={len}");
                }
            }

            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            {
                if json_scan::has_avx2_pclmulqdq() {
                    let mut g2 = Vec::new();
                    let r2 = unsafe { minify_avx2_into(slice, &mut g2) };
                    assert_eq!(r2.is_ok(), res_sc.is_ok(), "avx2 len={len}");
                    if r2.is_ok() {
                        assert_eq!(g2, want, "avx2 bytes len={len}");
                    }
                }
                if json_scan::has_sse42() {
                    let mut g4 = Vec::new();
                    let r4 = unsafe { minify_sse42_into(slice, &mut g4) };
                    assert_eq!(r4.is_ok(), res_sc.is_ok(), "sse42 len={len}");
                    if r4.is_ok() {
                        assert_eq!(g4, want, "sse42 bytes len={len}");
                    }
                }
            }
        }

        // Cross-64-byte boundary ending in an odd/even backslash run inside a string.
        let mut boundary_esc = alloc::vec![b' '; 60];
        boundary_esc.extend_from_slice(br#"""#); // byte 60 opens string
        boundary_esc.extend_from_slice(b"aa\\"); // bytes 61,62='a', byte 63='\'
        boundary_esc.extend_from_slice(br#""  ": [ 1 , 2 ] }"#);
        let mut out_sc = Vec::new();
        let mut out_disp = Vec::new();
        minify_scalar_into(&boundary_esc, &mut out_sc).unwrap();
        minify_bytes_into(&boundary_esc, &mut out_disp).unwrap();
        assert_eq!(out_disp, out_sc);
        assert!(out_disp.windows(6).any(|w| w == b":[1,2]"));

        // Trailing backslash at byte 63 outside string followed by `""` at tail.
        let mut outside_bs = alloc::vec![b' '; 63];
        outside_bs.extend_from_slice(br#"\"""#);
        out_sc.clear();
        out_disp.clear();
        let r_sc = minify_scalar_into(&outside_bs, &mut out_sc);
        let r_disp = minify_bytes_into(&outside_bs, &mut out_disp);
        assert_eq!(r_disp.is_ok(), r_sc.is_ok());
        assert_eq!(out_disp, out_sc);

        // Unterminated string returns Err.
        assert!(minify("{\"a\": \"unterminated").is_err());
    }
}
