// SPDX-License-Identifier: Apache-2.0

//! 512-bit Diodic N-Gram signatures for zero-parse JSON document pruning.
//!
//! Adapted from `rgx-core::ngram` with **entropy partitioning** for 64 KiB
//! NDJSON page blocks:
//! - Words `0..4` (256 bits): forward (`0..2`) and reverse (`2..4`) hashes of
//!   digit-free structural/string 4-grams.
//! - Words `4..8` (256 bits): forward (`4..6`) and reverse (`6..8`) hashes of
//!   digit-bearing 4-grams (IDs, timestamps, metrics).
//!
//! Isolating high-entropy numeric runs prevents them from saturating structural
//! and key-value 4-grams on multi-kilobyte blocks while preserving zero false negatives.

use alloc::vec::Vec;

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::detect;

/// Byte background frequency rank (lower = rarer), from `rgx-core::frequency`.
#[rustfmt::skip]
pub(crate) const RANK: [u8; 256] = [
    55, 52, 51, 50, 49, 48, 47, 46, 45, 103, 242, 66, 67, 229, 44, 43, 42, 41, 40, 39, 38, 37, 36,
    35, 34, 33, 56, 32, 31, 30, 29, 28, 255, 148, 164, 149, 136, 160, 155, 173, 221, 222, 134, 122,
    232, 202, 215, 224, 208, 220, 204, 187, 183, 179, 177, 168, 178, 200, 226, 195, 154, 184, 174,
    126, 120, 191, 157, 194, 170, 189, 162, 161, 150, 193, 142, 137, 171, 176, 185, 167, 186, 112,
    175, 192, 188, 156, 140, 143, 123, 133, 128, 147, 138, 146, 114, 223, 151, 249, 216, 238, 236,
    253, 227, 218, 230, 247, 135, 180, 241, 233, 246, 244, 231, 139, 245, 243, 251, 235, 201, 196,
    240, 214, 152, 182, 205, 181, 127, 27, 212, 211, 210, 213, 228, 197, 169, 159, 131, 172, 105,
    80, 98, 96, 97, 81, 207, 145, 116, 115, 144, 130, 153, 121, 107, 132, 109, 110, 124, 111, 82,
    108, 118, 141, 113, 129, 119, 125, 165, 117, 92, 106, 83, 72, 99, 93, 65, 79, 166, 237, 163,
    199, 190, 225, 209, 203, 198, 217, 219, 206, 234, 248, 158, 239, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255,
];

/// Noise 4-gram cost threshold (`255^4 = 4_228_250_625`).
pub const NOISE_THRESHOLD_COST: u64 = 3_800_000_000;

#[inline(always)]
fn gram_cost(g: &[u8]) -> u64 {
    u64::from(RANK[g[0] as usize])
        * u64::from(RANK[g[1] as usize])
        * u64::from(RANK[g[2] as usize])
        * u64::from(RANK[g[3] as usize])
}

/// 512-bit (64-byte cache-line-aligned) diodic n-gram signature.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JsonSig512 {
    w: [u64; 8],
}

impl JsonSig512 {
    /// Insert one 4-gram into its entropy partition if below [`NOISE_THRESHOLD_COST`].
    #[inline(always)]
    pub fn insert_ngram(&mut self, gram: &[u8]) {
        if gram.len() < 4 || gram_cost(gram) > NOISE_THRESHOLD_COST {
            return;
        }
        let h1 = hash_ngram_forward(gram);
        let h2 = hash_ngram_reverse(gram);
        let has_digit = gram[0].is_ascii_digit()
            || gram[1].is_ascii_digit()
            || gram[2].is_ascii_digit()
            || gram[3].is_ascii_digit();
        let base = if has_digit { 4 } else { 0 };
        let word_fwd = base + (((h1 >> 6) & 1) as usize);
        let word_rev = base + 2 + (((h2 >> 6) & 1) as usize);
        self.w[word_fwd] |= 1u64 << (h1 & 63);
        self.w[word_rev] |= 1u64 << (h2 & 63);
    }

    /// Construct from raw words read from disk.
    #[inline]
    #[must_use]
    pub const fn from_words(w: [u64; 8]) -> Self {
        Self { w }
    }

    /// Extract raw words for serialization.
    #[inline]
    #[must_use]
    pub const fn into_words(self) -> [u64; 8] {
        self.w
    }

    /// True if `self` is empty/unknown (all zeros).
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.w == [0; 8]
    }

    /// True when every query bit is present here (or when `self` is all-zero,
    /// which stands down to preserve zero false negatives).
    #[inline]
    #[must_use]
    pub fn contains_query(&self, q: &JsonSig512) -> bool {
        if self.w == [0; 8] {
            return true;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if detect::avx512bw() {
            // SAFETY: `avx512bw` implies `avx512f`.
            return unsafe { contains_avx512(&self.w, &q.w) };
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if detect::avx2() {
                // SAFETY: `avx2` verified by runtime probe.
                return unsafe { contains_avx2(&self.w, &q.w) };
            }
            if detect::sse4_1() {
                // SAFETY: `sse4_1` verified by runtime probe.
                return unsafe { contains_sse41(&self.w, &q.w) };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            return contains_neon(&self.w, &q.w);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return contains_wasm(&self.w, &q.w);
        }
        #[allow(unreachable_code)]
        {
            for i in 0..8 {
                if (self.w[i] & q.w[i]) != q.w[i] {
                    return false;
                }
            }
            true
        }
    }

    /// True when `self` is all-zero (stand down), `queries` is empty (no pruning),
    /// or at least one branch in `queries` matches `self` (zero false negatives).
    #[inline]
    #[must_use]
    pub fn contains_any_query(&self, queries: &[JsonSig512]) -> bool {
        if queries.is_empty() || self.is_zero() {
            return true;
        }
        queries.iter().any(|q| self.contains_query(q))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn contains_avx512(doc: &[u64; 8], query: &[u64; 8]) -> bool {
    use core::arch::x86_64::*;
    // SAFETY: 64-byte `[u64; 8]` loads are in bounds; AVX-512F enabled.
    unsafe {
        let a = _mm512_loadu_si512(doc.as_ptr() as *const __m512i);
        let b = _mm512_loadu_si512(query.as_ptr() as *const __m512i);
        let missing = _mm512_andnot_si512(a, b);
        _mm512_test_epi64_mask(missing, missing) == 0
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn contains_avx2(doc: &[u64; 8], query: &[u64; 8]) -> bool {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: `[u64; 8]` is 64 bytes; two 32-byte loads per slice are in bounds.
    unsafe {
        let a0 = _mm256_loadu_si256(doc.as_ptr() as *const __m256i);
        let b0 = _mm256_loadu_si256(query.as_ptr() as *const __m256i);
        let a1 = _mm256_loadu_si256(doc.as_ptr().add(4) as *const __m256i);
        let b1 = _mm256_loadu_si256(query.as_ptr().add(4) as *const __m256i);
        let missing = _mm256_or_si256(_mm256_andnot_si256(a0, b0), _mm256_andnot_si256(a1, b1));
        _mm256_testz_si256(missing, missing) == 1
    }
}

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn contains_sse41(doc: &[u64; 8], query: &[u64; 8]) -> bool {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    // SAFETY: `[u64; 8]` is 64 bytes; four 16-byte loads per slice are in bounds.
    unsafe {
        let dp = doc.as_ptr() as *const __m128i;
        let qp = query.as_ptr() as *const __m128i;
        let m0 = _mm_andnot_si128(_mm_loadu_si128(dp), _mm_loadu_si128(qp));
        let m1 = _mm_andnot_si128(_mm_loadu_si128(dp.add(1)), _mm_loadu_si128(qp.add(1)));
        let m2 = _mm_andnot_si128(_mm_loadu_si128(dp.add(2)), _mm_loadu_si128(qp.add(2)));
        let m3 = _mm_andnot_si128(_mm_loadu_si128(dp.add(3)), _mm_loadu_si128(qp.add(3)));
        let missing = _mm_or_si128(_mm_or_si128(m0, m1), _mm_or_si128(m2, m3));
        _mm_testz_si128(missing, missing) == 1
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
fn contains_neon(doc: &[u64; 8], query: &[u64; 8]) -> bool {
    use core::arch::aarch64::*;
    // SAFETY: `[u64; 8]` is 64 bytes; four 16-byte loads per slice are in bounds.
    unsafe {
        let dp = doc.as_ptr();
        let qp = query.as_ptr();
        let m0 = vbicq_u64(vld1q_u64(qp), vld1q_u64(dp));
        let m1 = vbicq_u64(vld1q_u64(qp.add(2)), vld1q_u64(dp.add(2)));
        let m2 = vbicq_u64(vld1q_u64(qp.add(4)), vld1q_u64(dp.add(4)));
        let m3 = vbicq_u64(vld1q_u64(qp.add(6)), vld1q_u64(dp.add(6)));
        let missing = vorrq_u64(vorrq_u64(m0, m1), vorrq_u64(m2, m3));
        vmaxvq_u32(vreinterpretq_u32_u64(missing)) == 0
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn contains_wasm(doc: &[u64; 8], query: &[u64; 8]) -> bool {
    use core::arch::wasm32::*;
    let dp = doc.as_ptr() as *const v128;
    let qp = query.as_ptr() as *const v128;
    // SAFETY: `[u64; 8]` is 64 bytes; four `v128` loads per slice are in bounds.
    unsafe {
        let m0 = v128_andnot(v128_load(qp), v128_load(dp));
        let m1 = v128_andnot(v128_load(qp.add(1)), v128_load(dp.add(1)));
        let m2 = v128_andnot(v128_load(qp.add(2)), v128_load(dp.add(2)));
        let m3 = v128_andnot(v128_load(qp.add(3)), v128_load(dp.add(3)));
        !v128_any_true(v128_or(v128_or(m0, m1), v128_or(m2, m3)))
    }
}

#[inline(always)]
fn hash_ngram_forward(gram: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in &gram[..4] {
        let r = u64::from(RANK[b as usize]);
        h ^= u64::from(b) ^ (r << 4);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline(always)]
fn hash_ngram_reverse(gram: &[u8]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for &b in gram[..4].iter().rev() {
        let r = u64::from(RANK[b as usize]);
        h ^= u64::from(b) ^ (r << 5);
        h = h.rotate_left(11).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h
}

/// Build a 512-bit signature over raw JSON document bytes.
///
/// Signatures hash raw UTF-8 4-byte windows without whitespace normalization or
/// JSON escape decoding; pair with canonical compact JSON (or `NibblePrefilter`
/// / `Ondemand` / `Tape` verification) when matching structured payloads.
#[must_use]
pub fn build_sig512(bytes: &[u8]) -> JsonSig512 {
    let mut sig = JsonSig512::default();
    if bytes.len() < 4 {
        return sig;
    }
    for w in bytes.windows(4) {
        sig.insert_ngram(w);
    }
    sig
}

/// Build a 512-bit query signature for a literal substring, or `None` if `< 4`
/// bytes or all 4-grams are filtered as noise.
///
/// Matches raw UTF-8 bytes as written; whitespace variations (e.g. `"k" : "v"`)
/// or `\uXXXX` escapes in input documents are not matched by a compact literal.
#[must_use]
pub fn build_query512(needle: &str) -> Option<JsonSig512> {
    let bytes = needle.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    let mut sig = JsonSig512::default();
    for w in bytes.windows(4) {
        sig.insert_ngram(w);
    }
    if sig.is_zero() { None } else { Some(sig) }
}

/// Build one 512-bit query signature per branch in `needles` for disjunction
/// (`OR`) pruning.
///
/// Returns `None` if `needles` is empty or **any** branch yields `None` from
/// [`build_query512`] (`< 4` bytes or pure-noise 4-grams), preserving zero false
/// negatives across the union.
#[must_use]
pub fn build_query512_any(needles: &[&str]) -> Option<Vec<JsonSig512>> {
    if needles.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(needles.len());
    for needle in needles {
        out.push(build_query512(needle)?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_contains_agrees_across_simd_paths() {
        let doc = br#"{"service":"payments-v2","status":"error","latency":4200}"#;
        let q_hit = build_query512(r#""status":"error""#).unwrap();
        let q_miss = build_query512(r#""status":"unknown""#).unwrap();
        let sig = build_sig512(doc);

        assert!(sig.contains_query(&q_hit));
        assert!(!sig.contains_query(&q_miss));

        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if detect::avx2() {
                assert!(unsafe { contains_avx2(&sig.w, &q_hit.w) });
                assert!(!unsafe { contains_avx2(&sig.w, &q_miss.w) });
            }
            if detect::sse4_1() {
                assert!(unsafe { contains_sse41(&sig.w, &q_hit.w) });
                assert!(!unsafe { contains_sse41(&sig.w, &q_miss.w) });
            }
        }
    }

    #[test]
    fn build_query512_any_and_contains_any_preserve_zero_false_negatives() {
        assert!(build_query512_any(&[]).is_none());
        assert!(build_query512_any(&[r#""status":"error""#, "err"]).is_none());

        let sigs = build_query512_any(&[r#""status":"error""#, r#""incident":"sev1""#]).unwrap();
        assert_eq!(sigs.len(), 2);

        let d0 = build_sig512(br#"{"id":1,"status":"error"}"#);
        let d1 = build_sig512(br#"{"id":2,"incident":"sev1"}"#);
        let d_miss = build_sig512(br#"{"id":3,"status":"ok","incident":"none"}"#);

        assert!(d0.contains_any_query(&sigs));
        assert!(d1.contains_any_query(&sigs));
        assert!(!d_miss.contains_any_query(&sigs));

        assert!(d_miss.contains_any_query(&[]));
        assert!(JsonSig512::default().contains_any_query(&sigs));
    }
}
