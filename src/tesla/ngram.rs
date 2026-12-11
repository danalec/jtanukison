// SPDX-License-Identifier: Apache-2.0

//! 512-bit Diodic N-Gram signatures for zero-parse JSON document pruning.
crate::x86_sse2! { use crate::detect; }
use alloc::vec::Vec;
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
const REV_MUL: u64 = 0x517c_c1b7_2722_0a95;
macro_rules! const_tbl {
    ($ty:ty; $i:ident => $e:expr) => {{
        let (mut t, mut $i) = ([0 as $ty; 256], 0usize);
        while $i < 256 {
            t[$i] = $e;
            $i += 1;
        }
        t
    }};
}
const FWD_M: [u8; 256] = const_tbl!(u8; i => ((i as u8) ^ RANK[i].wrapping_shl(4)) & 0x7F);
const FWD_S0: [u8; 256] = const_tbl!(u8; i => (0x25u8 ^ FWD_M[i]).wrapping_mul(0x33) & 0x7F);
const REV_M: [u16; 256] = const_tbl!(u16; i => (i as u16) ^ ((RANK[i] as u16) << 5));
const REV_S0: [u64; 256] = const_tbl!(u64; i => (0x9e37_79b9_7f4a_7c15u64 ^ (REV_M[i] as u64)).rotate_left(11).wrapping_mul(REV_MUL));
macro_rules! dispatch_ngram {
    ($x512:expr, $x256:expr, $x128:expr, $neon:expr, $wasm:expr, $scalar:expr) => {{
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if detect::avx512bw() {
            return unsafe { $x512 };
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if detect::avx2() {
                return unsafe { $x256 };
            }
            if detect::sse4_1() {
                return unsafe { $x128 };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            return $neon;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return $wasm;
        }
        #[allow(unreachable_code)]
        $scalar
    }};
}
fn fwd_bit4(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    let h = FWD_S0[b0 as usize] ^ FWD_M[b1 as usize];
    let h = (h.wrapping_mul(0x33) ^ FWD_M[b2 as usize]).wrapping_mul(0x33) ^ FWD_M[b3 as usize];
    u32::from(h.wrapping_mul(0x33) & 0x7F)
}
#[inline(always)]
fn rev_bit4(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    let step = |h: u64, b: u8| {
        (h ^ u64::from(REV_M[b as usize]))
            .rotate_left(11)
            .wrapping_mul(REV_MUL)
    };
    (step(step(step(REV_S0[b3 as usize], b2), b1), b0) & 0x7F) as u32
}
/// 512-bit (64-byte cache-line-aligned) diodic n-gram signature.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JsonSig512 {
    w: [u64; 8],
}
impl JsonSig512 {
    #[inline(always)]
    pub fn insert_ngram(&mut self, gram: &[u8]) {
        if gram.len() < 4
            || (0..4).fold(1u64, |acc, k| acc * u64::from(RANK[gram[k] as usize]))
                > NOISE_THRESHOLD_COST
        {
            return;
        }
        let h1 = fwd_bit4(gram[0], gram[1], gram[2], gram[3]);
        let h2 = rev_bit4(gram[0], gram[1], gram[2], gram[3]);
        let base = if gram[..4].iter().any(|b| b.is_ascii_digit()) {
            4
        } else {
            0
        };
        self.w[base + ((h1 >> 6) as usize)] |= 1u64 << (h1 & 63);
        self.w[base + 2 + ((h2 >> 6) as usize)] |= 1u64 << (h2 & 63);
    }
    pub const fn from_words(w: [u64; 8]) -> Self {
        Self { w }
    }
    pub const fn into_words(self) -> [u64; 8] {
        self.w
    }
    pub fn is_zero(&self) -> bool {
        self.w == [0; 8]
    }
    #[inline]
    pub fn contains_query(&self, q: &JsonSig512) -> bool {
        if self.w == [0; 8] {
            return true;
        }
        dispatch_ngram!(
            x86::contains_avx512(&self.w, &q.w),
            x86::contains_avx2(&self.w, &q.w),
            x86::contains_sse41(&self.w, &q.w),
            neon_n::contains(&self.w, &q.w),
            wasm_n::contains(&self.w, &q.w),
            (0..8).all(|i| (self.w[i] & q.w[i]) == q.w[i])
        )
    }
    pub fn contains_any_query(&self, queries: &[JsonSig512]) -> bool {
        queries.is_empty() || self.is_zero() || queries.iter().any(|q| self.contains_query(q))
    }
}
#[inline(always)]
fn filter_active<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    sig_at: &F,
    mut keep_fn: impl FnMut(&[u64; 8]) -> bool,
) -> (Vec<u32>, usize) {
    let (mut pruned, mut out) = (0usize, Vec::with_capacity(active.len()));
    for i in active {
        if keep_fn(sig_at(i)) {
            out.push(i);
        } else {
            pruned += 1;
        }
    }
    (out, pruned)
}
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
mod x86 {
    use super::*;
    use crate::x86_arch::*;
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    pub(super) unsafe fn contains_avx512(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let m = _mm512_andnot_si512(
                _mm512_loadu_si512(doc.as_ptr() as _),
                _mm512_loadu_si512(q.as_ptr() as _),
            );
            _mm512_test_epi64_mask(m, m) == 0
        }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn contains_avx2(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp) = (doc.as_ptr() as *const __m256i, q.as_ptr() as *const __m256i);
            let m = _mm256_or_si256(
                _mm256_andnot_si256(_mm256_loadu_si256(dp), _mm256_loadu_si256(qp)),
                _mm256_andnot_si256(_mm256_loadu_si256(dp.add(1)), _mm256_loadu_si256(qp.add(1))),
            );
            _mm256_testz_si256(m, m) == 1
        }
    }
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub(super) unsafe fn contains_sse41(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp, mut m) = (
                doc.as_ptr() as *const __m128i,
                q.as_ptr() as *const __m128i,
                _mm_setzero_si128(),
            );
            for k in 0..4 {
                m = _mm_or_si128(
                    m,
                    _mm_andnot_si128(_mm_loadu_si128(dp.add(k)), _mm_loadu_si128(qp.add(k))),
                );
            }
            _mm_testz_si128(m, m) == 1
        }
    }
    macro_rules! def_prune_x86 {
        ($fn_name:ident, $feat:literal, $contains:ident) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $fn_name<'a, F: Fn(u32) -> &'a [u64; 8]>(
                active: Vec<u32>,
                queries: &[JsonSig512],
                sig_at: F,
            ) -> (Vec<u32>, usize) {
                unsafe {
                    if queries.len() == 1 {
                        let q0 = queries[0].w;
                        return filter_active(active, &sig_at, |doc| {
                            *doc == [0; 8] || $contains(doc, &q0)
                        });
                    }
                    filter_active(active, &sig_at, |doc| {
                        *doc == [0; 8] || queries.iter().any(|q| $contains(doc, &q.w))
                    })
                }
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    def_prune_x86!(prune_avx512, "avx512f", contains_avx512);
    def_prune_x86!(prune_avx2, "avx2", contains_avx2);
    def_prune_x86!(prune_sse41, "sse4.1", contains_sse41);
}
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon_n {
    use core::arch::aarch64::*;
    #[inline]
    pub(super) fn contains(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp, mut m) = (doc.as_ptr(), q.as_ptr(), vdupq_n_u64(0));
            for k in 0..4 {
                m = vorrq_u64(
                    m,
                    vbicq_u64(vld1q_u64(qp.add(k * 2)), vld1q_u64(dp.add(k * 2))),
                );
            }
            vmaxvq_u32(vreinterpretq_u32_u64(m)) == 0
        }
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_n {
    use core::arch::wasm32::*;
    #[inline]
    pub(super) fn contains(doc: &[u64; 8], q: &[u64; 8]) -> bool {
        unsafe {
            let (dp, qp, mut m) = (
                doc.as_ptr() as *const v128,
                q.as_ptr() as *const v128,
                u64x2_splat(0),
            );
            for k in 0..4 {
                m = v128_or(m, v128_andnot(v128_load(qp.add(k)), v128_load(dp.add(k))));
            }
            !v128_any_true(m)
        }
    }
}
/// Filter `active` indices by 512-bit query disjunction with runtime SIMD dispatch.
#[inline]
pub(crate) fn prune_active_sigs<'a, F: Fn(u32) -> &'a [u64; 8]>(
    active: Vec<u32>,
    queries: &[JsonSig512],
    sig_at: F,
) -> (Vec<u32>, usize) {
    if queries.is_empty() {
        return (active, 0);
    }
    dispatch_ngram!(
        x86::prune_avx512(active, queries, sig_at),
        x86::prune_avx2(active, queries, sig_at),
        x86::prune_sse41(active, queries, sig_at),
        filter_active(active, &sig_at, |doc| *doc == [0; 8]
            || queries.iter().any(|q| neon_n::contains(doc, &q.w))),
        filter_active(active, &sig_at, |doc| *doc == [0; 8]
            || queries.iter().any(|q| wasm_n::contains(doc, &q.w))),
        filter_active(active, &sig_at, |doc| *doc == [0; 8]
            || queries
                .iter()
                .any(|q| (0..8).all(|k| (doc[k] & q.w[k]) == q.w[k])))
    )
}
/// Fused 512-bit signature and `(pure_ascii, no_escapes)` pass over raw JSON bytes.
#[inline]
pub(crate) fn build_sig512_with_flags(bytes: &[u8]) -> (JsonSig512, bool, bool) {
    let (mut non_ascii, mut has_bs) = (0u8, false);
    if bytes.len() < 4 {
        for &b in bytes {
            non_ascii |= b;
            has_bs |= b == b'\\';
        }
        return (JsonSig512::default(), non_ascii < 0x80, !has_bs);
    }
    const THRESH32: u32 = NOISE_THRESHOLD_COST as u32;
    let [mut b0, mut b1, mut b2] = [bytes[0], bytes[1], bytes[2]];
    non_ascii |= b0 | b1 | b2;
    has_bs |= b0 == b'\\' || b1 == b'\\' || b2 == b'\\';
    let mut r2 = u32::from(RANK[b2 as usize]);
    let (mut p01, mut p12) = (
        u32::from(RANK[b0 as usize]) * u32::from(RANK[b1 as usize]),
        u32::from(RANK[b1 as usize]) * r2,
    );
    let mut dmask = (u32::from(b0.is_ascii_digit()) << 2)
        | (u32::from(b1.is_ascii_digit()) << 1)
        | u32::from(b2.is_ascii_digit());
    let (mut nd_fwd, mut nd_rev, mut d_fwd, mut d_rev) = (0u128, 0u128, 0u128, 0u128);
    let mut step = |b3: u8| {
        non_ascii |= b3;
        has_bs |= b3 == b'\\';
        let (r3, p23) = (
            u32::from(RANK[b3 as usize]),
            r2 * u32::from(RANK[b3 as usize]),
        );
        dmask = ((dmask << 1) | u32::from(b3.is_ascii_digit())) & 0xF;
        if p01 * p23 <= THRESH32 {
            let (f, rv) = (
                1u128 << fwd_bit4(b0, b1, b2, b3),
                1u128 << rev_bit4(b0, b1, b2, b3),
            );
            if dmask != 0 {
                d_fwd |= f;
                d_rev |= rv;
            } else {
                nd_fwd |= f;
                nd_rev |= rv;
            }
        }
        (b0, b1, b2, r2, p01, p12) = (b1, b2, b3, r3, p12, p23);
    };
    let (quads, tail) = bytes[3..].as_chunks::<4>();
    for &[c0, c1, c2, c3] in quads {
        [c0, c1, c2, c3].into_iter().for_each(&mut step);
    }
    tail.iter().copied().for_each(step);
    let w = [
        nd_fwd as u64,
        (nd_fwd >> 64) as u64,
        nd_rev as u64,
        (nd_rev >> 64) as u64,
        d_fwd as u64,
        (d_fwd >> 64) as u64,
        d_rev as u64,
        (d_rev >> 64) as u64,
    ];
    (JsonSig512::from_words(w), non_ascii < 0x80, !has_bs)
}
pub fn build_sig512(bytes: &[u8]) -> JsonSig512 {
    build_sig512_with_flags(bytes).0
}
pub fn build_query512(needle: &str) -> Option<JsonSig512> {
    if needle.len() < 4 {
        return None;
    }
    let sig = build_sig512(needle.as_bytes());
    (!sig.is_zero()).then_some(sig)
}
pub fn build_query512_any(needles: &[&str]) -> Option<Vec<JsonSig512>> {
    (!needles.is_empty())
        .then(|| needles.iter().map(|n| build_query512(n)).collect())
        .flatten()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn build_sig512_sliding_matches_reference_windows() {
        let mut buf = Vec::with_capacity(260);
        for len in 0..=260usize {
            buf.clear();
            buf.extend((0..len).map(|i| {
                match i {
                    _ if i % 17 == 5 => b'\\',
                    _ if i % 29 == 3 => 0x80 | ((i as u8) & 0x3F),
                    _ => [b'"', b'0' + (i % 10) as u8, b':']
                        .get(i % 7)
                        .copied()
                        .unwrap_or(b'a' + (i % 26) as u8),
                }
            }));
            let mut want = JsonSig512::default();
            for w in buf.windows(4) {
                want.insert_ngram(w);
            }
            let exp = (want, buf.iter().all(|&b| b < 0x80), !buf.contains(&b'\\'));
            assert_eq!(build_sig512_with_flags(&buf), exp, "len={len}");
            assert_eq!(build_sig512(&buf), want);
        }
    }
    #[test]
    fn ngram_contains_agrees_across_simd_paths() {
        let (q_hit, q_miss) = (
            build_query512(r#""status":"error""#).unwrap(),
            build_query512(r#""status":"unknown""#).unwrap(),
        );
        let sig = build_sig512(br#"{"service":"payments-v2","status":"error","latency":4200}"#);
        assert!(sig.contains_query(&q_hit) && !sig.contains_query(&q_miss));
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if detect::avx2() {
                assert!(unsafe {
                    x86::contains_avx2(&sig.w, &q_hit.w) && !x86::contains_avx2(&sig.w, &q_miss.w)
                });
            }
            if detect::sse4_1() {
                assert!(unsafe {
                    x86::contains_sse41(&sig.w, &q_hit.w) && !x86::contains_sse41(&sig.w, &q_miss.w)
                });
            }
        }
    }
    #[test]
    fn build_query512_any_and_contains_any_preserve_zero_false_negatives() {
        assert!(
            build_query512_any(&[]).is_none()
                && build_query512_any(&[r#""status":"error""#, "err"]).is_none()
        );
        let sigs = build_query512_any(&[r#""status":"error""#, r#""incident":"sev1""#]).unwrap();
        let d0 = build_sig512(br#"{"id":1,"status":"error"}"#);
        let d1 = build_sig512(br#"{"id":2,"incident":"sev1"}"#);
        let miss = build_sig512(br#"{"id":3,"status":"ok","incident":"none"}"#);
        assert!(
            sigs.len() == 2
                && d0.contains_any_query(&sigs)
                && d1.contains_any_query(&sigs)
                && !miss.contains_any_query(&sigs)
        );
        assert!(miss.contains_any_query(&[]) && JsonSig512::default().contains_any_query(&sigs));
    }
}
