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
crate::x86_sse2! { use crate::detect; }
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
use alloc::{string::String, vec::Vec};
/// Minify `input` into a new compact `String`, removing whitespace outside strings.
pub fn minify(input: &str) -> Result<String, JsonParseError> {
    let mut out = Vec::new();
    minify_into(input, &mut out)?;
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
    if json_scan::has_avx512_json() {
        return unsafe { minify_avx512_into(bytes, out) };
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if json_scan::has_avx2_pclmulqdq() {
            return unsafe { minify_avx2_into(bytes, out) };
        }
        if json_scan::has_sse42() {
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
#[inline]
unsafe fn finish_minify_tail(
    bytes: &[u8],
    at: usize,
    carry: Carry,
    dst_base: *mut u8,
    mut dst: *mut u8,
    out: &mut Vec<u8>,
) -> Result<(), JsonParseError> {
    let (mut esc, mut in_str) = (carry.run && carry.parity, carry.in_string);
    for &b in &bytes[at..] {
        let boundary = b == b'"' && !esc;
        esc = b == b'\\' && !esc;
        if in_str || !json_scan::is_whitespace(b) {
            unsafe {
                *dst = b;
                dst = dst.add(1);
            }
        }
        in_str ^= boundary;
    }
    unsafe { out.set_len((dst as usize) - (dst_base as usize)) };
    if in_str {
        return Err(crate::index_parser::error_at_static(
            bytes,
            bytes.len(),
            "Unterminated string",
        ));
    }
    Ok(())
}
pub(crate) fn minify_scalar_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
    out.clear();
    out.reserve(bytes.len());
    let dst_base = out.as_mut_ptr();
    unsafe { finish_minify_tail(bytes, 0, Carry::default(), dst_base, dst_base, out) }
}
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod simd_min {
    use super::*;
    static SHUFFLE_LUT_8: [[u8; 8]; 256] = {
        let mut lut = [[0x80u8; 8]; 256];
        let mut m = 0usize;
        while m < 256 {
            let (mut out_idx, mut bit) = (0usize, 0usize);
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
    macro_rules! def_compress_tail {
        ($($attr:meta)*; $body:expr) => {
            $(#[$attr])*
            unsafe fn compress_tail_mask_n(
                src: *const u8,
                mut dst: *mut u8,
                mut keep: u64,
                n_bytes: usize,
            ) -> *mut u8 {
                // SAFETY: caller ensures `n_bytes` readable at `src` and >= `n_bytes+8` writable at `dst`.
                unsafe {
                    let mut off = 0usize;
                    while off < n_bytes {
                        let m = (keep & 0xFF) as usize;
                        $body(src.add(off), dst, SHUFFLE_LUT_8.as_ptr().add(m));
                        dst = dst.add(m.count_ones() as usize);
                        keep >>= 8;
                        off += 8;
                    }
                    dst
                }
            }
        };
    }
    crate::x86_sse2! {
        def_compress_tail!(
            target_feature(enable = "ssse3")
            inline;
            |s: *const u8, d: *mut u8, lut: *const [u8; 8]| {
                use crate::x86_arch::*;
                let v = _mm_loadl_epi64(s as *const __m128i);
                let shuf = _mm_loadl_epi64(lut as *const __m128i);
                _mm_storel_epi64(d as *mut __m128i, _mm_shuffle_epi8(v, shuf));
            }
        );
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    def_compress_tail!(
        inline(always);
        |s: *const u8, d: *mut u8, lut: *const [u8; 8]| {
            use core::arch::aarch64::*;
            let v = vcombine_u8(vld1_u8(s), vdup_n_u8(0));
            vst1_u8(d, vqtbl1_u8(v, vld1_u8(lut as *const u8)));
        }
    );
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    def_compress_tail!(
        inline(always);
        |s: *const u8, d: *mut u8, lut: *const [u8; 8]| {
            use core::arch::wasm32::*;
            let v = v128_load64_zero(s as *const u64);
            let shuf = v128_load64_zero(lut as *const u64);
            v128_store64_lane::<0>(u8x16_swizzle(v, shuf), d as *mut u64);
        }
    );
    macro_rules! run_16x4_loop {
        ($bytes:expr, $out:expr, $prefix:expr, $pack:expr, $eq:expr, $q:expr, $bs:expr, $ws:expr, |$p:ident| $load:expr) => {
            minify_loop64(
                $bytes,
                $out,
                |$p| {
                    let (v0, v1, v2, v3) = $load;
                    (
                        $pack(
                            $eq(v0, $ws(v0)),
                            $eq(v1, $ws(v1)),
                            $eq(v2, $ws(v2)),
                            $eq(v3, $ws(v3)),
                        ),
                        $pack($eq(v0, $q), $eq(v1, $q), $eq(v2, $q), $eq(v3, $q)),
                        $pack($eq(v0, $bs), $eq(v1, $bs), $eq(v2, $bs), $eq(v3, $bs)),
                    )
                },
                $prefix,
            )
        };
    }
    #[inline(always)]
    unsafe fn minify_loop64<C: FnMut(*const u8) -> (u64, u64, u64), P: Fn(u64) -> u64 + Copy>(
        bytes: &[u8],
        out: &mut Vec<u8>,
        mut classify: C,
        prefix: P,
    ) -> Result<(), JsonParseError> {
        if bytes.len() < 64 {
            return minify_scalar_into(bytes, out);
        }
        out.clear();
        out.reserve(bytes.len() + 128);
        let dst_base = out.as_mut_ptr();
        let (mut dst, mut carry, mut at) = (dst_base, Carry::default(), 0usize);
        unsafe {
            while at + 64 <= bytes.len() {
                let p = bytes.as_ptr().add(at);
                let (ws, q, bs) = classify(p);
                let (_, in_string, _) = compact_string_masks(q, bs, &mut carry, prefix);
                let drop = ws & !in_string;
                if drop == 0 {
                    core::ptr::copy_nonoverlapping(p, dst, 64);
                    dst = dst.add(64);
                } else {
                    dst = compress_tail_mask_n(p, dst, !drop, 64);
                }
                at += 64;
            }
            finish_minify_tail(bytes, at, carry, dst_base, dst, out)
        }
    }
    crate::x86_sse2! {
        mod x86 {
        use super::*;
        use crate::x86_arch::*;
        #[cfg(target_arch = "x86_64")]
        #[target_feature(
            enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,pclmulqdq,popcnt,bmi1,bmi2,lzcnt"
        )]
        pub(crate) unsafe fn minify_avx512_into(
            bytes: &[u8],
            out: &mut Vec<u8>,
        ) -> Result<(), JsonParseError> {
            if bytes.len() < 64 {
                return minify_scalar_into(bytes, out);
            }
            #[inline(always)]
            unsafe fn emit_512(dst: *mut u8, v: __m512i, drop: u64) -> *mut u8 {
                unsafe {
                    if drop == 0 {
                        _mm512_storeu_si512(dst as *mut __m512i, v);
                        dst.add(64)
                    } else {
                        let keep = !drop;
                        _mm512_storeu_si512(
                            dst as *mut __m512i,
                            _mm512_maskz_compress_epi8(keep, v),
                        );
                        dst.add(keep.count_ones() as usize)
                    }
                }
            }
            out.clear();
            out.reserve(bytes.len() + 128);
            let (dst_base, len) = (out.as_mut_ptr(), bytes.len());
            let (mut dst, mut prev_in_str, mut prev_esc) = (dst_base, 0u64, 0u64);
            unsafe {
                let ws_tbl = _mm512_broadcast_i32x4(_mm_loadu_si128(
                    json_scan::WS_SHUFTI.as_ptr() as *const __m128i
                ));
                let (quote_v, bs_v, ones) = (
                    _mm512_set1_epi8(b'"' as i8),
                    _mm512_set1_epi8(b'\\' as i8),
                    _mm_set1_epi64x(-1),
                );
                let clmul = |x: u64| {
                    _mm_cvtsi128_si64(_mm_clmulepi64_si128(_mm_cvtsi64_si128(x as i64), ones, 0))
                        as u64
                };
                macro_rules! classify512 {
                    ($v:expr) => {
                        (
                            _mm512_cmpeq_epi8_mask($v, _mm512_shuffle_epi8(ws_tbl, $v)),
                            _mm512_cmpeq_epi8_mask($v, quote_v),
                            _mm512_cmpeq_epi8_mask($v, bs_v),
                        )
                    };
                }
                let (mut p, end128) = (bytes.as_ptr(), bytes.as_ptr().add(len & !127));
                while p < end128 {
                    let (v0, v1) = (
                        _mm512_loadu_si512(p as *const __m512i),
                        _mm512_loadu_si512(p.add(64) as *const __m512i),
                    );
                    let ((ws0, q0, bs0), (ws1, q1, bs1)) = (classify512!(v0), classify512!(v1));
                    let (in_s0, in_s1) = if (bs0 | bs1 | prev_esc | q0 | q1) == 0 {
                        (prev_in_str, prev_in_str)
                    } else {
                        let s0 = clmul(q0 & !json_scan::esc_parity_step(bs0, &mut prev_esc))
                            ^ prev_in_str;
                        let s1 = clmul(q1 & !json_scan::esc_parity_step(bs1, &mut prev_esc))
                            ^ (((s0 as i64) >> 63) as u64);
                        prev_in_str = ((s1 as i64) >> 63) as u64;
                        (s0, s1)
                    };
                    let (drop0, drop1) = (ws0 & !in_s0, ws1 & !in_s1);
                    if (drop0 | drop1) == 0 {
                        _mm512_storeu_si512(dst as *mut __m512i, v0);
                        _mm512_storeu_si512(dst.add(64) as *mut __m512i, v1);
                        dst = dst.add(128);
                    } else {
                        dst = emit_512(emit_512(dst, v0, drop0), v1, drop1);
                    }
                    p = p.add(128);
                }
                if p < bytes.as_ptr().add(len & !63) {
                    let v0 = _mm512_loadu_si512(p as *const __m512i);
                    let (ws0, q0, bs0) = classify512!(v0);
                    let in_s0 =
                        clmul(q0 & !json_scan::esc_parity_step(bs0, &mut prev_esc)) ^ prev_in_str;
                    prev_in_str = ((in_s0 as i64) >> 63) as u64;
                    dst = emit_512(dst, v0, ws0 & !in_s0);
                    p = p.add(64);
                }
                let carry = Carry {
                    in_string: prev_in_str != 0,
                    run: prev_esc != 0,
                    parity: prev_esc != 0,
                };
                finish_minify_tail(
                    bytes,
                    (p as usize) - (bytes.as_ptr() as usize),
                    carry,
                    dst_base,
                    dst,
                    out,
                )
            }
        }
        #[target_feature(enable = "avx2,pclmulqdq")]
        pub(crate) unsafe fn minify_avx2_into(
            bytes: &[u8],
            out: &mut Vec<u8>,
        ) -> Result<(), JsonParseError> {
            if bytes.len() < 64 {
                return minify_scalar_into(bytes, out);
            }
            out.clear();
            out.reserve(bytes.len() + 128);
            let dst_base = out.as_mut_ptr();
            let (mut dst, mut carry, mut at) = (dst_base, Carry::default(), 0usize);
            unsafe {
                let ws_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    json_scan::WS_SHUFTI.as_ptr() as *const __m128i,
                ));
                let (quote_ch, bs_ch) =
                    (_mm256_set1_epi8(b'"' as i8), _mm256_set1_epi8(b'\\' as i8));
                let mask64 = |a: __m256i, b: __m256i| -> u64 {
                    u64::from(_mm256_movemask_epi8(a) as u32)
                        | (u64::from(_mm256_movemask_epi8(b) as u32) << 32)
                };
                while at + 64 <= bytes.len() {
                    let p0 = bytes.as_ptr().add(at);
                    let (v0, v1) = (
                        _mm256_loadu_si256(p0 as *const __m256i),
                        _mm256_loadu_si256(p0.add(32) as *const __m256i),
                    );
                    let ws = mask64(
                        _mm256_cmpeq_epi8(v0, _mm256_shuffle_epi8(ws_tbl, v0)),
                        _mm256_cmpeq_epi8(v1, _mm256_shuffle_epi8(ws_tbl, v1)),
                    );
                    let q = mask64(
                        _mm256_cmpeq_epi8(v0, quote_ch),
                        _mm256_cmpeq_epi8(v1, quote_ch),
                    );
                    let drop = if q == 0 {
                        if *p0.add(63) == b'\\' {
                            let bs =
                                mask64(_mm256_cmpeq_epi8(v0, bs_ch), _mm256_cmpeq_epi8(v1, bs_ch));
                            let _ = compact_string_masks(0, bs, &mut carry, |_| 0);
                        } else {
                            (carry.run, carry.parity) = (false, false);
                        }
                        if !carry.in_string { ws } else { 0 }
                    } else {
                        let bs = mask64(_mm256_cmpeq_epi8(v0, bs_ch), _mm256_cmpeq_epi8(v1, bs_ch));
                        let (_, in_string, _) = compact_string_masks(q, bs, &mut carry, |x| {
                            json_scan::avx2::prefix_xor_clmul(x)
                        });
                        ws & !in_string
                    };
                    if drop == 0 {
                        _mm256_storeu_si256(dst as *mut __m256i, v0);
                        _mm256_storeu_si256(dst.add(32) as *mut __m256i, v1);
                        dst = dst.add(64);
                    } else if (drop as u32) == 0 {
                        _mm256_storeu_si256(dst as *mut __m256i, v0);
                        dst = compress_tail_mask_n(p0.add(32), dst.add(32), !(drop >> 32), 32);
                    } else if (drop >> 32) == 0 {
                        dst = compress_tail_mask_n(p0, dst, !drop, 32);
                        _mm256_storeu_si256(dst as *mut __m256i, v1);
                        dst = dst.add(32);
                    } else {
                        dst = compress_tail_mask_n(p0, dst, !drop, 64);
                    }
                    at += 64;
                }
                finish_minify_tail(bytes, at, carry, dst_base, dst, out)
            }
        }
        #[target_feature(enable = "ssse3,sse4.1,sse4.2")]
        pub(crate) unsafe fn minify_sse42_into(
            bytes: &[u8],
            out: &mut Vec<u8>,
        ) -> Result<(), JsonParseError> {
            #[target_feature(enable = "ssse3,sse4.1,sse4.2,pclmulqdq")]
            unsafe fn sse42_clmul(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
                unsafe { minify_sse42_impl::<true>(bytes, out) }
            }
            if detect::pclmulqdq() {
                unsafe { sse42_clmul(bytes, out) }
            } else {
                unsafe { minify_sse42_impl::<false>(bytes, out) }
            }
        }
        #[inline(always)]
        unsafe fn minify_sse42_impl<const USE_CLMUL: bool>(
            bytes: &[u8],
            out: &mut Vec<u8>,
        ) -> Result<(), JsonParseError> {
            unsafe {
                let ws_tbl = _mm_loadu_si128(json_scan::WS_SHUFTI.as_ptr() as *const __m128i);
                let (quote_ch, bs_ch) = (_mm_set1_epi8(b'"' as i8), _mm_set1_epi8(b'\\' as i8));
                let pack = |a: __m128i, b: __m128i, c: __m128i, d: __m128i| -> u64 {
                    json_scan::fold4(
                        _mm_movemask_epi8(a) as u16,
                        _mm_movemask_epi8(b) as u16,
                        _mm_movemask_epi8(c) as u16,
                        _mm_movemask_epi8(d) as u16,
                    )
                };
                run_16x4_loop!(
                    bytes,
                    out,
                    |x| if USE_CLMUL {
                        json_scan::avx2::prefix_xor_clmul(x)
                    } else {
                        prefix_xor(x)
                    },
                    pack,
                    |a, b| _mm_cmpeq_epi8(a, b),
                    quote_ch,
                    bs_ch,
                    |v| _mm_shuffle_epi8(ws_tbl, v),
                    |p| (
                        _mm_loadu_si128(p as *const __m128i),
                        _mm_loadu_si128(p.add(16) as *const __m128i),
                        _mm_loadu_si128(p.add(32) as *const __m128i),
                        _mm_loadu_si128(p.add(48) as *const __m128i)
                    )
                )
            }
        }
    }
    pub(crate) use x86::*;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub(crate) fn minify_neon_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
        use core::arch::aarch64::*;
        unsafe {
            let ws_tbl = vld1q_u8(json_scan::WS_SHUFTI.as_ptr());
            let (nib, quote_ch, bs_ch) = (vdupq_n_u8(0x0F), vdupq_n_u8(b'"'), vdupq_n_u8(b'\\'));
            run_16x4_loop!(
                bytes,
                out,
                prefix_xor,
                json_scan::neon::neon_movemask_bulk,
                |a, b| vceqq_u8(a, b),
                quote_ch,
                bs_ch,
                |v| vqtbl1q_u8(ws_tbl, vandq_u8(v, nib)),
                |p| {
                    let x = vld4q_u8(p);
                    (x.0, x.1, x.2, x.3)
                }
            )
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub(crate) fn minify_wasm_into(bytes: &[u8], out: &mut Vec<u8>) -> Result<(), JsonParseError> {
        use core::arch::wasm32::*;
        unsafe {
            let ws_tbl = v128_load(json_scan::WS_SHUFTI.as_ptr() as *const v128);
            let (nib, quote_ch, bs_ch) = (u8x16_splat(0x0F), u8x16_splat(b'"'), u8x16_splat(b'\\'));
            let pack = |a: v128, b: v128, c: v128, d: v128| -> u64 {
                json_scan::fold4(
                    u8x16_bitmask(a),
                    u8x16_bitmask(b),
                    u8x16_bitmask(c),
                    u8x16_bitmask(d),
                )
            };
            run_16x4_loop!(
                bytes,
                out,
                prefix_xor,
                pack,
                |a, b| u8x16_eq(a, b),
                quote_ch,
                bs_ch,
                |v| u8x16_swizzle(ws_tbl, v128_and(v, nib)),
                |p| (
                    v128_load(p as *const v128),
                    v128_load(p.add(16) as *const v128),
                    v128_load(p.add(32) as *const v128),
                    v128_load(p.add(48) as *const v128)
                )
            )
        }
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
use simd_min::*;
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    #[test]
    fn minify_simd_paths_agree_with_scalar_across_edges_and_escapes() {
        let mut corpus = alloc::string::String::new();
        for i in 0..8 {
            corpus.push_str(&format!("  {{ \"id\" : {i} , \"s\" : \" keep  spaces \\t \\\" \\\\\\\\ end {i} \" , \"arr\" : [ 1 , 2 , 3 ] }} , \n"));
        }
        corpus.push_str("  \"trailing café \\\"quote\\\"\"  ");
        let bytes = corpus.as_bytes();
        let check = |nm: &str,
                     sl: &[u8],
                     want: &[u8],
                     ok: bool,
                     res: Result<(), JsonParseError>,
                     got: &[u8]| {
            assert_eq!(res.is_ok(), ok, "{nm} len={}", sl.len());
            if ok {
                assert_eq!(got, want, "{nm} len={}", sl.len());
            }
        };
        #[rustfmt::skip]
        let lens = [0, 1, 15, 31, 32, 63, 64, 65, 127, 128, 129, 255, bytes.len()];
        for len in lens {
            let (sl, mut want, mut got) = (&bytes[..len], Vec::new(), Vec::new());
            let ok = minify_scalar_into(sl, &mut want).is_ok();
            check(
                "dispatched",
                sl,
                &want,
                ok,
                minify_bytes_into(sl, &mut got),
                &got,
            );
            #[cfg(all(
                any(target_arch = "x86_64", target_arch = "x86"),
                target_feature = "sse2"
            ))]
            {
                macro_rules! check_x86 {
                    ($cond:expr, $nm:literal, $f:ident) => {
                        if $cond {
                            got.clear();
                            check($nm, sl, &want, ok, unsafe { $f(sl, &mut got) }, &got);
                        }
                    };
                }
                #[cfg(target_arch = "x86_64")]
                check_x86!(json_scan::has_avx512_json(), "avx512", minify_avx512_into);
                check_x86!(json_scan::has_avx2_pclmulqdq(), "avx2", minify_avx2_into);
                check_x86!(json_scan::has_sse42(), "sse42", minify_sse42_into);
            }
        }
        let mut boundary_esc = alloc::vec![b' '; 60];
        boundary_esc.extend_from_slice(b"\"aa\\\"  \": [ 1 , 2 ] }");
        let (mut out_sc, mut out_disp) = (Vec::new(), Vec::new());
        minify_scalar_into(&boundary_esc, &mut out_sc).unwrap();
        minify_bytes_into(&boundary_esc, &mut out_disp).unwrap();
        assert!(out_disp == out_sc && out_disp.windows(6).any(|w| w == b":[1,2]"));
        let mut outside_bs = alloc::vec![b' '; 63];
        outside_bs.extend_from_slice(br#"\"""#);
        assert_eq!(
            minify_bytes_into(&outside_bs, &mut out_disp).is_ok(),
            minify_scalar_into(&outside_bs, &mut out_sc).is_ok()
        );
        assert_eq!(out_disp, out_sc);
        assert!(minify("{\"a\": \"unterminated").is_err());
    }
}
