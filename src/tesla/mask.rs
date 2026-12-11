// SPDX-License-Identifier: Apache-2.0

//! `JsonMask`: row-pattern nibble-cover SIMD prefilter, OR-of-ANDs branch
//! evaluator, `decides` direct settlement, and post-mask `line_cut`.
//!
//! Directly implements the microarchitectural calculus of *The Diodic Search
//! Architecture* (§4.4, §4.5 Proposition 2, §6.1–§6.3, §12):
//! - Byte classes with `k <= 8` distinct row patterns on the `16 x 16` nibble
//!   grid compile to a pair of 16-byte `vpshufb` lookup tables (`lo[l] & hi[h] != 0`).
//! - Offset shifts are folded directly into the load address (`hay + base + shift`).
//! - Single-byte terms run first (sorted rarest-first by `RANK`); if all lanes
//!   in a 64-byte block are zero, class-table lookups are skipped entirely.
//! - On NDJSON buffers, the SIMD mask runs *before* newline cutting (`for_each_matching_line`),
//!   eliminating per-line `memchr_newline` overhead on rejected blocks.
//!
//! ## Raw-Byte Matching Contract
//!
//! `JsonMask` operates directly over raw UTF-8 bytes without parsing or
//! normalizing JSON whitespace or escapes. Compact canonical patterns such as
//! `"status":"error"` assume matching records omit spaces around `:` and do not
//! escape characters via `\uXXXX`; nested objects or string values containing
//! `"status":"error"` will also match. When records are not schema-unambiguous
//! or compact, treat `JsonMask` as a prefilter (`decides = false`) and validate
//! matching lines with `Ondemand`, `Tape`, or `query`.

use alloc::vec::Vec;

use super::ngram::{JsonSig512, RANK};
use super::prefilter::memchr_newline;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::detect;
#[cfg(all(target_arch = "x86", target_feature = "sse2"))]
use core::arch::x86::__m256i as Avx2M256i;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use core::arch::x86_64::__m256i as Avx2M256i;

/// 256-bit byte membership class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteClass(pub [u64; 4]);

impl ByteClass {
    /// Empty class (matches no byte).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self([0; 4])
    }

    /// Singleton class matching only byte `b`.
    #[inline]
    #[must_use]
    pub const fn byte(b: u8) -> Self {
        let mut words = [0u64; 4];
        words[(b >> 6) as usize] = 1u64 << (b & 63);
        Self(words)
    }

    /// Inclusive range class matching `lo..=hi`.
    #[inline]
    #[must_use]
    pub const fn range(lo: u8, hi: u8) -> Self {
        if lo > hi {
            return Self::empty();
        }
        let mut words = [0u64; 4];
        let mut b = lo as u16;
        while b <= hi as u16 {
            let u = b as u8;
            words[(u >> 6) as usize] |= 1u64 << (u & 63);
            b += 1;
        }
        Self(words)
    }

    /// Class matching any byte present in `bytes`.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: &[u8]) -> Self {
        let mut words = [0u64; 4];
        let mut i = 0;
        while i < bytes.len() {
            let u = bytes[i];
            words[(u >> 6) as usize] |= 1u64 << (u & 63);
            i += 1;
        }
        Self(words)
    }

    /// ASCII decimal digits `0..=9`.
    #[inline]
    #[must_use]
    pub const fn ascii_digit() -> Self {
        Self::range(b'0', b'9')
    }

    /// ASCII lowercase letters `a..=z`.
    #[inline]
    #[must_use]
    pub const fn ascii_lower() -> Self {
        Self::range(b'a', b'z')
    }

    /// ASCII uppercase letters `A..=Z`.
    #[inline]
    #[must_use]
    pub const fn ascii_upper() -> Self {
        Self::range(b'A', b'Z')
    }

    /// ASCII alphanumeric bytes `0..=9 | A..=Z | a..=z`.
    #[inline]
    #[must_use]
    pub const fn ascii_alnum() -> Self {
        Self::ascii_digit()
            .union(&Self::ascii_upper())
            .union(&Self::ascii_lower())
    }

    /// Union of two byte classes.
    #[inline]
    #[must_use]
    pub const fn union(&self, other: &Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    /// True if byte `b` belongs to this class.
    #[inline(always)]
    #[must_use]
    pub const fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    /// Number of bytes accepted by this class.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }

    /// If the class contains exactly one byte, return `Some(b)`.
    #[inline]
    #[must_use]
    pub const fn single_byte(&self) -> Option<u8> {
        if self.count() != 1 {
            return None;
        }
        let mut w = 0;
        while w < 4 {
            if self.0[w] != 0 {
                return Some((w * 64 + self.0[w].trailing_zeros() as usize) as u8);
            }
            w += 1;
        }
        None
    }
}

/// Compile `class` into a 16x16 nibble row-pattern cover `(lo, hi)` using up to
/// 8 bit-planes (Proposition 2, §4.5).
///
/// Returns `None` if `class` has more than 8 distinct non-empty high-nibble
/// rows, in which case callers keep the exact scalar predicate cleanly.
#[must_use]
pub fn compile_nibble_cover(class: &ByteClass) -> Option<([u8; 16], [u8; 16])> {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut unique_rows = [0u16; 8];
    let mut num_rows = 0usize;

    for (h, hi_slot) in hi.iter_mut().enumerate() {
        let mut row_mask = 0u16;
        for l in 0..16usize {
            let byte = ((h << 4) | l) as u8;
            if class.contains(byte) {
                row_mask |= 1u16 << l;
            }
        }
        if row_mask == 0 {
            continue;
        }
        let plane = if let Some(idx) = unique_rows[..num_rows].iter().position(|&r| r == row_mask) {
            idx
        } else {
            if num_rows == 8 {
                return None;
            }
            let idx = num_rows;
            unique_rows[idx] = row_mask;
            num_rows += 1;
            idx
        };
        let bit = 1u8 << plane;
        *hi_slot |= bit;
        for (l, slot) in lo.iter_mut().enumerate() {
            if (row_mask & (1u16 << l)) != 0 {
                *slot |= bit;
            }
        }
    }
    Some((lo, hi))
}

/// A single conjunctive branch (`AND` of position-shifted byte/class terms)
/// inside a [`JsonMask`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskBranch {
    /// Single-byte terms `(shift, expected_byte)`, ordered rarest first by `RANK`.
    pub singles: Vec<(u8, u8)>,
    /// Multi-byte classes compiled to `(shift, lo_nibble_tbl, hi_nibble_tbl)`.
    pub classes: Vec<(u8, [u8; 16], [u8; 16])>,
    /// Fallback classes with row-pattern count `k > 8` checked on surviving candidates.
    pub scalar_terms: Vec<(u8, ByteClass)>,
    /// Width of the fixed window (`max_shift + 1`).
    pub width: usize,
}

impl MaskBranch {
    /// Compile an exact byte literal of length `1..=256` into a `MaskBranch`.
    #[must_use]
    pub fn literal(bytes: &[u8]) -> Option<Self> {
        if bytes.is_empty() || bytes.len() > 256 {
            return None;
        }
        let mut singles: Vec<(u8, u8)> = bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| (i as u8, b))
            .collect();
        singles.sort_by_key(|&(_, b)| (RANK[b as usize], b));
        Some(Self {
            singles,
            classes: Vec::new(),
            scalar_terms: Vec::new(),
            width: bytes.len(),
        })
    }

    /// Compile a sequence of `ByteClass` constraints (`len in 1..=256`).
    #[must_use]
    pub fn from_classes(terms: &[ByteClass]) -> Option<Self> {
        if terms.is_empty() || terms.len() > 256 {
            return None;
        }
        let mut singles = Vec::new();
        let mut classes = Vec::new();
        let mut scalar_terms = Vec::new();

        for (i, cls) in terms.iter().enumerate() {
            let shift = i as u8;
            if let Some(b) = cls.single_byte() {
                singles.push((shift, b));
            } else if cls.count() == 0 {
                return None;
            } else if let Some((lo, hi)) = compile_nibble_cover(cls) {
                classes.push((shift, lo, hi));
            } else {
                scalar_terms.push((shift, *cls));
            }
        }
        // Rarest single-byte terms first (§12 Q3) to maximize early-out on block masks.
        singles.sort_by_key(|&(shift, b)| (RANK[b as usize], shift));
        Some(Self {
            singles,
            classes,
            scalar_terms,
            width: terms.len(),
        })
    }

    #[inline]
    fn is_valid(&self) -> bool {
        (1..=256).contains(&self.width)
            && self.singles.iter().all(|&(s, _)| (s as usize) < self.width)
            && self
                .classes
                .iter()
                .all(|&(s, _, _)| (s as usize) < self.width)
            && self
                .scalar_terms
                .iter()
                .all(|&(s, _)| (s as usize) < self.width)
    }

    #[inline]
    fn eval_scalar_at(&self, hay: &[u8], pos: usize) -> bool {
        if self.width == 0 || pos > hay.len() || hay.len() - pos < self.width {
            return false;
        }
        for &(shift, b) in &self.singles {
            // SAFETY: `shift < self.width` and `pos + self.width <= hay.len()`.
            if unsafe { *hay.get_unchecked(pos + shift as usize) } != b {
                return false;
            }
        }
        for &(shift, ref lo, ref hi) in &self.classes {
            let byte = unsafe { *hay.get_unchecked(pos + shift as usize) };
            if (lo[(byte & 0x0F) as usize] & hi[(byte >> 4) as usize]) == 0 {
                return false;
            }
        }
        for &(shift, ref cls) in &self.scalar_terms {
            let byte = unsafe { *hay.get_unchecked(pos + shift as usize) };
            if !cls.contains(byte) {
                return false;
            }
        }
        true
    }
}

/// OR-of-ANDs diodic SIMD prefilter with optional completeness (`decides`)
/// and post-mask NDJSON line cutting.
///
/// Matches raw UTF-8 bytes (no whitespace normalization or `\uXXXX` escape
/// decoding). Pair with `Ondemand` or `Tape` when structural nesting or
/// non-canonical formatting must be validated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonMask {
    branches: Vec<MaskBranch>,
    max_shift: usize,
    min_width: usize,
    decides: bool,
}

impl JsonMask {
    /// Construct a single-literal deciding mask.
    #[must_use]
    pub fn literal(needle: &[u8]) -> Option<Self> {
        let branch = MaskBranch::literal(needle)?;
        Self::from_branches(alloc::vec![branch], true)
    }

    /// Construct an alternation (`OR` of exact literals) deciding mask.
    #[must_use]
    pub fn any_literal(needles: &[&[u8]]) -> Option<Self> {
        let mut branches = Vec::with_capacity(needles.len());
        for n in needles {
            branches.push(MaskBranch::literal(n)?);
        }
        Self::from_branches(branches, true)
    }

    /// Construct from arbitrary compiled branches and a caller-supplied
    /// completeness flag (`decides = true` iff every branch is both necessary
    /// and sufficient for settlement).
    #[must_use]
    pub fn from_branches(branches: Vec<MaskBranch>, decides: bool) -> Option<Self> {
        if branches.is_empty() || branches.iter().any(|b| !b.is_valid()) {
            return None;
        }
        let mut max_shift = 0usize;
        let mut min_width = usize::MAX;
        for b in &branches {
            max_shift = max_shift.max(b.width - 1);
            min_width = min_width.min(b.width);
        }
        Some(Self {
            branches,
            max_shift,
            min_width,
            decides,
        })
    }

    /// Compiled branches (`OR` of `AND`s).
    #[inline]
    #[must_use]
    pub fn branches(&self) -> &[MaskBranch] {
        &self.branches
    }

    /// Whether passing the mask is sufficient to decide a document without a
    /// downstream parser/automaton (§4.4 `decides`).
    #[inline]
    #[must_use]
    pub fn decides(&self) -> bool {
        self.decides
    }

    /// Narrowest branch window width ("throat" $w$, §12 Q4).
    #[inline]
    #[must_use]
    pub fn min_width(&self) -> usize {
        self.min_width
    }

    /// Maximum byte offset beyond `base` loaded by any term.
    #[inline]
    #[must_use]
    pub fn max_shift(&self) -> usize {
        self.max_shift
    }

    /// Derive one 512-bit n-gram query signature per branch from contiguous
    /// fixed-byte runs of length `>= 4` in each [`MaskBranch::singles`].
    ///
    /// Works for both exact literal branches and mixed literal + [`ByteClass`]
    /// branches (for example, `"latency_us":89[0-9][0-9](,|})`). Returns `None`
    /// if any branch lacks a non-noise 4-gram run, preserving zero false
    /// negatives for `.tvj` pruning.
    #[must_use]
    pub fn to_query_sigs512(&self) -> Option<Vec<JsonSig512>> {
        if self.branches.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(self.branches.len());
        for b in &self.branches {
            if b.singles.len() < 4 {
                return None;
            }
            let mut singles = b.singles.clone();
            singles.sort_unstable_by_key(|&(shift, _)| shift);
            let mut sig = JsonSig512::default();
            let mut run = Vec::with_capacity(singles.len());
            let mut prev_shift: Option<u8> = None;
            for &(shift, byte) in &singles {
                if let Some(prev) = prev_shift
                    && shift != prev.wrapping_add(1)
                {
                    if run.len() >= 4 {
                        for w in run.windows(4) {
                            sig.insert_ngram(w);
                        }
                    }
                    run.clear();
                }
                run.push(byte);
                prev_shift = Some(shift);
            }
            if run.len() >= 4 {
                for w in run.windows(4) {
                    sig.insert_ngram(w);
                }
            }
            if sig.is_zero() {
                return None;
            }
            out.push(sig);
        }
        Some(out)
    }

    /// Scalar reference predicate at byte offset `pos`.
    #[inline]
    #[must_use]
    pub fn eval_scalar_at(&self, hay: &[u8], pos: usize) -> bool {
        for b in &self.branches {
            if b.eval_scalar_at(hay, pos) {
                return true;
            }
        }
        false
    }

    /// Byte offset of the first candidate position in `hay`, if any.
    #[must_use]
    pub fn find_first(&self, hay: &[u8]) -> Option<usize> {
        if hay.len() < self.min_width {
            return None;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if hay.len() >= 64 + self.max_shift && detect::avx512bw() && detect::bmi2_popcnt() {
            // SAFETY: `avx512bw` and `bmi2_popcnt` verified and `hay.len() >= 64 + max_shift`.
            return unsafe { self.find_first_avx512(hay) };
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if hay.len() >= 64 + self.max_shift && detect::avx2() {
                // SAFETY: `avx2` verified by runtime probe and `hay.len() >= 64 + max_shift`.
                return unsafe { self.find_first_avx2(hay) };
            }
            if hay.len() >= 64 + self.max_shift && detect::ssse3() && detect::sse4_1() {
                // SAFETY: SSSE3+SSE4.1 verified by runtime probe and `hay.len() >= 64 + max_shift`.
                return unsafe { self.find_first_sse42(hay) };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if hay.len() >= 64 + self.max_shift {
            return self.find_first_neon(hay);
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if hay.len() >= 64 + self.max_shift {
            return self.find_first_wasm(hay);
        }
        let end = hay.len() - self.min_width + 1;
        (0..end).find(|&pos| self.eval_scalar_at(hay, pos))
    }

    /// True if `hay` contains at least one candidate position.
    #[inline]
    #[must_use]
    pub fn matches(&self, hay: &[u8]) -> bool {
        self.find_first(hay).is_some()
    }

    /// Evaluate the 64-byte block at `ptr` using AVX-512BW/F, loading at `ptr + shift`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `avx512f` + `avx512bw` are available and `ptr` is valid
    /// for reads across `[0, 64 + self.max_shift)`.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn eval_block64_avx512(&self, ptr: *const u8) -> u64 {
        use core::arch::x86_64::*;
        let mut out = 0u64;
        // SAFETY: caller guarantees AVX-512BW/F and read bounds `[0, 64 + max_shift)`.
        unsafe {
            let nibble_mask = _mm512_set1_epi8(0x0F);
            'branch: for b in &self.branches {
                let mut acc = u64::MAX;
                for &(shift, byte) in &b.singles {
                    let v = _mm512_loadu_si512(ptr.add(shift as usize) as *const __m512i);
                    let k = _mm512_set1_epi8(byte as i8);
                    acc &= _mm512_cmpeq_epi8_mask(v, k);
                    if acc == 0 {
                        continue 'branch;
                    }
                }
                for &(shift, ref lo, ref hi) in &b.classes {
                    let v = _mm512_loadu_si512(ptr.add(shift as usize) as *const __m512i);
                    let lo_tbl =
                        _mm512_broadcast_i32x4(_mm_loadu_si128(lo.as_ptr() as *const __m128i));
                    let hi_tbl =
                        _mm512_broadcast_i32x4(_mm_loadu_si128(hi.as_ptr() as *const __m128i));
                    let lo_idx = _mm512_and_si512(v, nibble_mask);
                    let hi_idx = _mm512_and_si512(_mm512_srli_epi16(v, 4), nibble_mask);
                    let lo_m = _mm512_shuffle_epi8(lo_tbl, lo_idx);
                    let hi_m = _mm512_shuffle_epi8(hi_tbl, hi_idx);
                    acc &= _mm512_test_epi8_mask(lo_m, hi_m);
                    if acc == 0 {
                        continue 'branch;
                    }
                }
                if !b.scalar_terms.is_empty() && acc != 0 {
                    let mut m = acc;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        for &(shift, ref cls) in &b.scalar_terms {
                            if !cls.contains(*ptr.add(lane + shift as usize)) {
                                acc &= !(1u64 << lane);
                                break;
                            }
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                out |= acc;
            }
        }
        out
    }

    /// Evaluate the 64-byte block at `ptr` using AVX2 (two 32-byte halves per term),
    /// skipping class-table `vpshufb` lookups whenever `singles` zero all 64 lanes.
    ///
    /// # Safety
    ///
    /// Caller must ensure `avx2` is available and `ptr` is valid for reads
    /// across `[0, 64 + self.max_shift)`.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_block64_avx2(&self, ptr: *const u8) -> u64 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        let mut out = 0u64;
        // SAFETY: caller guarantees AVX2 and read bounds `[0, 64 + max_shift)`.
        unsafe {
            let nibble_mask = _mm256_set1_epi8(0x0F);
            let zero = _mm256_setzero_si256();
            'branch: for b in &self.branches {
                let mut acc_lo = _mm256_set1_epi8(-1);
                let mut acc_hi = _mm256_set1_epi8(-1);

                for (idx, &(shift, byte)) in b.singles.iter().enumerate() {
                    let p = ptr.add(shift as usize);
                    let v0 = _mm256_loadu_si256(p as *const __m256i);
                    let v1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                    let k = _mm256_set1_epi8(byte as i8);
                    acc_lo = _mm256_and_si256(acc_lo, _mm256_cmpeq_epi8(v0, k));
                    acc_hi = _mm256_and_si256(acc_hi, _mm256_cmpeq_epi8(v1, k));
                    if idx >= 1 {
                        let or_all = _mm256_or_si256(acc_lo, acc_hi);
                        if _mm256_testz_si256(or_all, or_all) == 1 {
                            continue 'branch;
                        }
                    }
                }

                if b.singles.len() == 1 && !b.classes.is_empty() {
                    let or_all = _mm256_or_si256(acc_lo, acc_hi);
                    if _mm256_testz_si256(or_all, or_all) == 1 {
                        continue 'branch;
                    }
                }
                if !b.classes.is_empty() {
                    for &(shift, ref lo, ref hi) in &b.classes {
                        let p = ptr.add(shift as usize);
                        let v0 = _mm256_loadu_si256(p as *const __m256i);
                        let v1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                        let lo_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            lo.as_ptr() as *const __m128i
                        ));
                        let hi_tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            hi.as_ptr() as *const __m128i
                        ));
                        let m0 = _mm256_and_si256(
                            _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v0, nibble_mask)),
                            _mm256_shuffle_epi8(
                                hi_tbl,
                                _mm256_and_si256(_mm256_srli_epi16(v0, 4), nibble_mask),
                            ),
                        );
                        let m1 = _mm256_and_si256(
                            _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v1, nibble_mask)),
                            _mm256_shuffle_epi8(
                                hi_tbl,
                                _mm256_and_si256(_mm256_srli_epi16(v1, 4), nibble_mask),
                            ),
                        );
                        acc_lo = _mm256_andnot_si256(_mm256_cmpeq_epi8(m0, zero), acc_lo);
                        acc_hi = _mm256_andnot_si256(_mm256_cmpeq_epi8(m1, zero), acc_hi);
                        let or_all = _mm256_or_si256(acc_lo, acc_hi);
                        if _mm256_testz_si256(or_all, or_all) == 1 {
                            continue 'branch;
                        }
                    }
                }

                let m_lo = _mm256_movemask_epi8(acc_lo) as u32 as u64;
                let m_hi = _mm256_movemask_epi8(acc_hi) as u32 as u64;
                let mut acc = m_lo | (m_hi << 32);
                if !b.scalar_terms.is_empty() && acc != 0 {
                    let mut m = acc;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        for &(shift, ref cls) in &b.scalar_terms {
                            if !cls.contains(*ptr.add(lane + shift as usize)) {
                                acc &= !(1u64 << lane);
                                break;
                            }
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                out |= acc;
            }
        }
        out
    }

    /// Evaluate the 64-byte block at `ptr` using SSSE3 + SSE4.1 (four 16-byte chunks).
    ///
    /// # Safety
    ///
    /// Caller must ensure `ssse3` + `sse4.1` are available and `ptr` is valid for reads
    /// across `[0, 64 + self.max_shift)`.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn eval_block64_sse42(&self, ptr: *const u8) -> u64 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        let mut out = 0u64;
        // SAFETY: caller guarantees SSSE3+SSE4.1 and read bounds `[0, 64 + max_shift)`.
        unsafe {
            let nibble_mask = _mm_set1_epi8(0x0F);
            let zero = _mm_setzero_si128();
            'branch: for b in &self.branches {
                let mut a0 = _mm_set1_epi8(-1);
                let mut a1 = _mm_set1_epi8(-1);
                let mut a2 = _mm_set1_epi8(-1);
                let mut a3 = _mm_set1_epi8(-1);

                for (idx, &(shift, byte)) in b.singles.iter().enumerate() {
                    let p = ptr.add(shift as usize);
                    let k = _mm_set1_epi8(byte as i8);
                    a0 = _mm_and_si128(a0, _mm_cmpeq_epi8(_mm_loadu_si128(p as *const __m128i), k));
                    a1 = _mm_and_si128(
                        a1,
                        _mm_cmpeq_epi8(_mm_loadu_si128(p.add(16) as *const __m128i), k),
                    );
                    a2 = _mm_and_si128(
                        a2,
                        _mm_cmpeq_epi8(_mm_loadu_si128(p.add(32) as *const __m128i), k),
                    );
                    a3 = _mm_and_si128(
                        a3,
                        _mm_cmpeq_epi8(_mm_loadu_si128(p.add(48) as *const __m128i), k),
                    );
                    if idx >= 1 {
                        let any = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
                        if _mm_testz_si128(any, any) == 1 {
                            continue 'branch;
                        }
                    }
                }

                if b.singles.len() == 1 && !b.classes.is_empty() {
                    let any = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
                    if _mm_testz_si128(any, any) == 1 {
                        continue 'branch;
                    }
                }
                if !b.classes.is_empty() {
                    for &(shift, ref lo, ref hi) in &b.classes {
                        let p = ptr.add(shift as usize);
                        let lo_tbl = _mm_loadu_si128(lo.as_ptr() as *const __m128i);
                        let hi_tbl = _mm_loadu_si128(hi.as_ptr() as *const __m128i);

                        let v0 = _mm_loadu_si128(p as *const __m128i);
                        let v1 = _mm_loadu_si128(p.add(16) as *const __m128i);
                        let v2 = _mm_loadu_si128(p.add(32) as *const __m128i);
                        let v3 = _mm_loadu_si128(p.add(48) as *const __m128i);

                        let m0 = _mm_and_si128(
                            _mm_shuffle_epi8(lo_tbl, _mm_and_si128(v0, nibble_mask)),
                            _mm_shuffle_epi8(
                                hi_tbl,
                                _mm_and_si128(_mm_srli_epi16(v0, 4), nibble_mask),
                            ),
                        );
                        let m1 = _mm_and_si128(
                            _mm_shuffle_epi8(lo_tbl, _mm_and_si128(v1, nibble_mask)),
                            _mm_shuffle_epi8(
                                hi_tbl,
                                _mm_and_si128(_mm_srli_epi16(v1, 4), nibble_mask),
                            ),
                        );
                        let m2 = _mm_and_si128(
                            _mm_shuffle_epi8(lo_tbl, _mm_and_si128(v2, nibble_mask)),
                            _mm_shuffle_epi8(
                                hi_tbl,
                                _mm_and_si128(_mm_srli_epi16(v2, 4), nibble_mask),
                            ),
                        );
                        let m3 = _mm_and_si128(
                            _mm_shuffle_epi8(lo_tbl, _mm_and_si128(v3, nibble_mask)),
                            _mm_shuffle_epi8(
                                hi_tbl,
                                _mm_and_si128(_mm_srli_epi16(v3, 4), nibble_mask),
                            ),
                        );

                        a0 = _mm_andnot_si128(_mm_cmpeq_epi8(m0, zero), a0);
                        a1 = _mm_andnot_si128(_mm_cmpeq_epi8(m1, zero), a1);
                        a2 = _mm_andnot_si128(_mm_cmpeq_epi8(m2, zero), a2);
                        a3 = _mm_andnot_si128(_mm_cmpeq_epi8(m3, zero), a3);

                        let any = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
                        if _mm_testz_si128(any, any) == 1 {
                            continue 'branch;
                        }
                    }
                }

                let w0 = (_mm_movemask_epi8(a0) as u16) as u64;
                let w1 = (_mm_movemask_epi8(a1) as u16) as u64;
                let w2 = (_mm_movemask_epi8(a2) as u16) as u64;
                let w3 = (_mm_movemask_epi8(a3) as u16) as u64;
                let mut acc = w0 | (w1 << 16) | (w2 << 32) | (w3 << 48);
                if !b.scalar_terms.is_empty() && acc != 0 {
                    let mut m = acc;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        for &(shift, ref cls) in &b.scalar_terms {
                            if !cls.contains(*ptr.add(lane + shift as usize)) {
                                acc &= !(1u64 << lane);
                                break;
                            }
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                out |= acc;
            }
        }
        out
    }

    /// Evaluate the 64-byte block at `ptr` using ARM64 NEON (`vld4q_u8` + `vqtbl1q_u8`).
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reads across `[0, 64 + self.max_shift)`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub unsafe fn eval_block64_neon(&self, ptr: *const u8) -> u64 {
        use core::arch::aarch64::*;
        let mut out = 0u64;
        // SAFETY: caller guarantees read bounds `[0, 64 + max_shift)` and NEON is enabled.
        unsafe {
            let nibble_mask = vdupq_n_u8(0x0F);
            'branch: for b in &self.branches {
                let mut a0 = vdupq_n_u8(0xFF);
                let mut a1 = vdupq_n_u8(0xFF);
                let mut a2 = vdupq_n_u8(0xFF);
                let mut a3 = vdupq_n_u8(0xFF);

                for (idx, &(shift, byte)) in b.singles.iter().enumerate() {
                    let x = vld4q_u8(ptr.add(shift as usize));
                    let k = vdupq_n_u8(byte);
                    a0 = vandq_u8(a0, vceqq_u8(x.0, k));
                    a1 = vandq_u8(a1, vceqq_u8(x.1, k));
                    a2 = vandq_u8(a2, vceqq_u8(x.2, k));
                    a3 = vandq_u8(a3, vceqq_u8(x.3, k));
                    if idx >= 1 && vmaxvq_u8(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) == 0 {
                        continue 'branch;
                    }
                }

                if b.singles.len() == 1
                    && !b.classes.is_empty()
                    && vmaxvq_u8(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) == 0
                {
                    continue 'branch;
                }
                if !b.classes.is_empty() {
                    for &(shift, ref lo, ref hi) in &b.classes {
                        let x = vld4q_u8(ptr.add(shift as usize));
                        let lo_tbl = vld1q_u8(lo.as_ptr());
                        let hi_tbl = vld1q_u8(hi.as_ptr());

                        let m0 = vtstq_u8(
                            vqtbl1q_u8(lo_tbl, vandq_u8(x.0, nibble_mask)),
                            vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(x.0)),
                        );
                        let m1 = vtstq_u8(
                            vqtbl1q_u8(lo_tbl, vandq_u8(x.1, nibble_mask)),
                            vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(x.1)),
                        );
                        let m2 = vtstq_u8(
                            vqtbl1q_u8(lo_tbl, vandq_u8(x.2, nibble_mask)),
                            vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(x.2)),
                        );
                        let m3 = vtstq_u8(
                            vqtbl1q_u8(lo_tbl, vandq_u8(x.3, nibble_mask)),
                            vqtbl1q_u8(hi_tbl, vshrq_n_u8::<4>(x.3)),
                        );

                        a0 = vandq_u8(a0, m0);
                        a1 = vandq_u8(a1, m1);
                        a2 = vandq_u8(a2, m2);
                        a3 = vandq_u8(a3, m3);

                        if vmaxvq_u8(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3))) == 0 {
                            continue 'branch;
                        }
                    }
                }

                let mut acc = crate::json_scan::neon::neon_movemask_bulk(a0, a1, a2, a3);
                if !b.scalar_terms.is_empty() && acc != 0 {
                    let mut m = acc;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        for &(shift, ref cls) in &b.scalar_terms {
                            if !cls.contains(*ptr.add(lane + shift as usize)) {
                                acc &= !(1u64 << lane);
                                break;
                            }
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                out |= acc;
            }
        }
        out
    }

    /// Evaluate the 64-byte block at `ptr` using WebAssembly `simd128`.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reads across `[0, 64 + self.max_shift)`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub unsafe fn eval_block64_wasm(&self, ptr: *const u8) -> u64 {
        use core::arch::wasm32::*;
        let mut out = 0u64;
        // SAFETY: caller guarantees read bounds `[0, 64 + max_shift)`.
        unsafe {
            let nibble_mask = u8x16_splat(0x0F);
            let zero = u8x16_splat(0);
            'branch: for b in &self.branches {
                let mut a0 = u8x16_splat(0xFF);
                let mut a1 = u8x16_splat(0xFF);
                let mut a2 = u8x16_splat(0xFF);
                let mut a3 = u8x16_splat(0xFF);

                for (idx, &(shift, byte)) in b.singles.iter().enumerate() {
                    let p = ptr.add(shift as usize);
                    let k = u8x16_splat(byte);
                    a0 = v128_and(a0, u8x16_eq(v128_load(p as *const v128), k));
                    a1 = v128_and(a1, u8x16_eq(v128_load(p.add(16) as *const v128), k));
                    a2 = v128_and(a2, u8x16_eq(v128_load(p.add(32) as *const v128), k));
                    a3 = v128_and(a3, u8x16_eq(v128_load(p.add(48) as *const v128), k));
                    if idx >= 1 && !v128_any_true(v128_or(v128_or(a0, a1), v128_or(a2, a3))) {
                        continue 'branch;
                    }
                }

                if b.singles.len() == 1
                    && !b.classes.is_empty()
                    && !v128_any_true(v128_or(v128_or(a0, a1), v128_or(a2, a3)))
                {
                    continue 'branch;
                }
                if !b.classes.is_empty() {
                    for &(shift, ref lo, ref hi) in &b.classes {
                        let p = ptr.add(shift as usize);
                        let lo_tbl = v128_load(lo.as_ptr() as *const v128);
                        let hi_tbl = v128_load(hi.as_ptr() as *const v128);

                        let v0 = v128_load(p as *const v128);
                        let v1 = v128_load(p.add(16) as *const v128);
                        let v2 = v128_load(p.add(32) as *const v128);
                        let v3 = v128_load(p.add(48) as *const v128);

                        let m0 = v128_and(
                            u8x16_swizzle(lo_tbl, v128_and(v0, nibble_mask)),
                            u8x16_swizzle(hi_tbl, u8x16_shr(v0, 4)),
                        );
                        let m1 = v128_and(
                            u8x16_swizzle(lo_tbl, v128_and(v1, nibble_mask)),
                            u8x16_swizzle(hi_tbl, u8x16_shr(v1, 4)),
                        );
                        let m2 = v128_and(
                            u8x16_swizzle(lo_tbl, v128_and(v2, nibble_mask)),
                            u8x16_swizzle(hi_tbl, u8x16_shr(v2, 4)),
                        );
                        let m3 = v128_and(
                            u8x16_swizzle(lo_tbl, v128_and(v3, nibble_mask)),
                            u8x16_swizzle(hi_tbl, u8x16_shr(v3, 4)),
                        );

                        a0 = v128_andnot(a0, u8x16_eq(m0, zero));
                        a1 = v128_andnot(a1, u8x16_eq(m1, zero));
                        a2 = v128_andnot(a2, u8x16_eq(m2, zero));
                        a3 = v128_andnot(a3, u8x16_eq(m3, zero));

                        if !v128_any_true(v128_or(v128_or(a0, a1), v128_or(a2, a3))) {
                            continue 'branch;
                        }
                    }
                }

                let w0 = u64::from(u8x16_bitmask(a0));
                let w1 = u64::from(u8x16_bitmask(a1));
                let w2 = u64::from(u8x16_bitmask(a2));
                let w3 = u64::from(u8x16_bitmask(a3));
                let mut acc = w0 | (w1 << 16) | (w2 << 32) | (w3 << 48);
                if !b.scalar_terms.is_empty() && acc != 0 {
                    let mut m = acc;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        for &(shift, ref cls) in &b.scalar_terms {
                            if !cls.contains(*ptr.add(lane + shift as usize)) {
                                acc &= !(1u64 << lane);
                                break;
                            }
                        }
                        m &= m.wrapping_sub(1);
                    }
                }
                out |= acc;
            }
        }
        out
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    #[inline]
    unsafe fn eval_branch_rest_avx512(
        b: &MaskBranch,
        ptr: *const u8,
        mut acc: u64,
        start_single: usize,
    ) -> u64 {
        use core::arch::x86_64::*;
        // SAFETY: caller guarantees AVX-512BW/F + BMI1 + POPCNT and read bounds `[0, 64 + max_shift)`.
        unsafe {
            for &(shift, byte) in b.singles.get_unchecked(start_single..) {
                let v = _mm512_loadu_si512(ptr.add(shift as usize) as *const __m512i);
                let k = _mm512_set1_epi8(byte as i8);
                acc &= _mm512_cmpeq_epi8_mask(v, k);
                if acc == 0 {
                    return 0;
                }
            }
            if !b.classes.is_empty() {
                let nibble_mask = _mm512_set1_epi8(0x0F);
                for &(shift, ref lo, ref hi) in &b.classes {
                    let v = _mm512_loadu_si512(ptr.add(shift as usize) as *const __m512i);
                    let lo_tbl =
                        _mm512_broadcast_i32x4(_mm_loadu_si128(lo.as_ptr() as *const __m128i));
                    let hi_tbl =
                        _mm512_broadcast_i32x4(_mm_loadu_si128(hi.as_ptr() as *const __m128i));
                    let lo_idx = _mm512_and_si512(v, nibble_mask);
                    let hi_idx = _mm512_and_si512(_mm512_srli_epi16(v, 4), nibble_mask);
                    let lo_m = _mm512_shuffle_epi8(lo_tbl, lo_idx);
                    let hi_m = _mm512_shuffle_epi8(hi_tbl, hi_idx);
                    acc &= _mm512_test_epi8_mask(lo_m, hi_m);
                    if acc == 0 {
                        return 0;
                    }
                }
            }
            if !b.scalar_terms.is_empty() && acc != 0 {
                let mut m = acc;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    for &(shift, ref cls) in &b.scalar_terms {
                        if !cls.contains(*ptr.add(lane + shift as usize)) {
                            acc &= !(1u64 << lane);
                            break;
                        }
                    }
                    m &= m.wrapping_sub(1);
                }
            }
            acc
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    unsafe fn find_first_avx512(&self, hay: &[u8]) -> Option<usize> {
        use core::arch::x86_64::*;
        let mut at = 0usize;
        let limit = hay.len() - self.max_shift;
        // SAFETY: AVX-512BW/F + BMI1 + POPCNT verified; `[0, limit + max_shift) <= hay.len()`.
        unsafe {
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let s0 = b.singles[0].0 as usize;
                let k0 = _mm512_set1_epi8(b.singles[0].1 as i8);
                let s1 = b.singles[1].0 as usize;
                let k1 = _mm512_set1_epi8(b.singles[1].1 as i8);
                let base = hay.as_ptr();
                while at + 128 <= limit {
                    let p = base.add(at);
                    let ma = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s1) as _), k1);
                    let mb = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(64 + s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(64 + s1) as _), k1);
                    if (ma | mb) != 0 {
                        if ma != 0 {
                            let m = Self::eval_branch_rest_avx512(b, p, ma, 2);
                            if m != 0 {
                                return Some(at + m.trailing_zeros() as usize);
                            }
                        }
                        if mb != 0 {
                            let m = Self::eval_branch_rest_avx512(b, p.add(64), mb, 2);
                            if m != 0 {
                                return Some(at + 64 + m.trailing_zeros() as usize);
                            }
                        }
                    }
                    at += 128;
                }
                while at + 64 <= limit {
                    let p = base.add(at);
                    let m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s1) as _), k1);
                    if m != 0 {
                        let m = Self::eval_branch_rest_avx512(b, p, m, 2);
                        if m != 0 {
                            return Some(at + m.trailing_zeros() as usize);
                        }
                    }
                    at += 64;
                }
            } else if (2..=4).contains(&self.branches.len())
                && self.branches.iter().all(|b| b.singles.len() >= 2)
            {
                let nb = self.branches.len();
                let zero_v = _mm512_setzero_si512();
                let mut s0 = [0usize; 4];
                let mut s1 = [0usize; 4];
                let mut k0 = [zero_v; 4];
                let mut k1 = [zero_v; 4];
                for j in 0..nb {
                    let b = &self.branches[j];
                    s0[j] = b.singles[0].0 as usize;
                    k0[j] = _mm512_set1_epi8(b.singles[0].1 as i8);
                    s1[j] = b.singles[1].0 as usize;
                    k1[j] = _mm512_set1_epi8(b.singles[1].1 as i8);
                }
                let base = hay.as_ptr();
                while at + 64 <= limit {
                    let p = base.add(at);
                    let mut out = 0u64;
                    for j in 0..nb {
                        let acc = _mm512_cmpeq_epi8_mask(
                            _mm512_loadu_si512(p.add(*s0.get_unchecked(j)) as _),
                            *k0.get_unchecked(j),
                        ) & _mm512_cmpeq_epi8_mask(
                            _mm512_loadu_si512(p.add(*s1.get_unchecked(j)) as _),
                            *k1.get_unchecked(j),
                        );
                        if acc != 0 {
                            out |= Self::eval_branch_rest_avx512(
                                self.branches.get_unchecked(j),
                                p,
                                acc,
                                2,
                            );
                        }
                    }
                    if out != 0 {
                        return Some(at + out.trailing_zeros() as usize);
                    }
                    at += 64;
                }
            } else {
                while at + 64 <= limit {
                    let m = self.eval_block64_avx512(hay.as_ptr().add(at));
                    if m != 0 {
                        return Some(at + m.trailing_zeros() as usize);
                    }
                    at += 64;
                }
            }
        }
        let end = hay.len() - self.min_width + 1;
        (at..end).find(|&pos| self.eval_scalar_at(hay, pos))
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_branch_rest_avx2(
        b: &MaskBranch,
        ptr: *const u8,
        mut acc_lo: Avx2M256i,
        mut acc_hi: Avx2M256i,
        start_single: usize,
    ) -> u64 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        // SAFETY: caller guarantees AVX2 and read bounds `[0, 64 + max_shift)`.
        unsafe {
            for &(shift, byte) in b.singles.get_unchecked(start_single..) {
                let p = ptr.add(shift as usize);
                let v0 = _mm256_loadu_si256(p as *const __m256i);
                let v1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                let k = _mm256_set1_epi8(byte as i8);
                acc_lo = _mm256_and_si256(acc_lo, _mm256_cmpeq_epi8(v0, k));
                acc_hi = _mm256_and_si256(acc_hi, _mm256_cmpeq_epi8(v1, k));
                let or_all = _mm256_or_si256(acc_lo, acc_hi);
                if _mm256_testz_si256(or_all, or_all) == 1 {
                    return 0;
                }
            }
            if !b.classes.is_empty() {
                let nibble_mask = _mm256_set1_epi8(0x0F);
                let zero = _mm256_setzero_si256();
                for &(shift, ref lo, ref hi) in &b.classes {
                    let p = ptr.add(shift as usize);
                    let v0 = _mm256_loadu_si256(p as *const __m256i);
                    let v1 = _mm256_loadu_si256(p.add(32) as *const __m256i);
                    let lo_tbl =
                        _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr() as *const __m128i));
                    let hi_tbl =
                        _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr() as *const __m128i));
                    let m0 = _mm256_and_si256(
                        _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v0, nibble_mask)),
                        _mm256_shuffle_epi8(
                            hi_tbl,
                            _mm256_and_si256(_mm256_srli_epi16(v0, 4), nibble_mask),
                        ),
                    );
                    let m1 = _mm256_and_si256(
                        _mm256_shuffle_epi8(lo_tbl, _mm256_and_si256(v1, nibble_mask)),
                        _mm256_shuffle_epi8(
                            hi_tbl,
                            _mm256_and_si256(_mm256_srli_epi16(v1, 4), nibble_mask),
                        ),
                    );
                    acc_lo = _mm256_andnot_si256(_mm256_cmpeq_epi8(m0, zero), acc_lo);
                    acc_hi = _mm256_andnot_si256(_mm256_cmpeq_epi8(m1, zero), acc_hi);
                    let or_all = _mm256_or_si256(acc_lo, acc_hi);
                    if _mm256_testz_si256(or_all, or_all) == 1 {
                        return 0;
                    }
                }
            }
            let m_lo = _mm256_movemask_epi8(acc_lo) as u32 as u64;
            let m_hi = _mm256_movemask_epi8(acc_hi) as u32 as u64;
            let mut acc = m_lo | (m_hi << 32);
            if !b.scalar_terms.is_empty() && acc != 0 {
                let mut m = acc;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    for &(shift, ref cls) in &b.scalar_terms {
                        if !cls.contains(*ptr.add(lane + shift as usize)) {
                            acc &= !(1u64 << lane);
                            break;
                        }
                    }
                    m &= m.wrapping_sub(1);
                }
            }
            acc
        }
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    unsafe fn find_first_avx2(&self, hay: &[u8]) -> Option<usize> {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        let mut at = 0usize;
        let limit = hay.len() - self.max_shift;
        // SAFETY: AVX2 verified; `[0, limit + max_shift) <= hay.len()`.
        unsafe {
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let s0 = b.singles[0].0 as usize;
                let k0 = _mm256_set1_epi8(b.singles[0].1 as i8);
                let s1 = b.singles[1].0 as usize;
                let k1 = _mm256_set1_epi8(b.singles[1].1 as i8);
                let base = hay.as_ptr();
                while at + 64 <= limit {
                    let p = base.add(at);
                    let acc_lo = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(s0) as _), k0),
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(s1) as _), k1),
                    );
                    let acc_hi = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32 + s0) as _), k0),
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32 + s1) as _), k1),
                    );
                    let or_all = _mm256_or_si256(acc_lo, acc_hi);
                    if _mm256_testz_si256(or_all, or_all) == 0 {
                        let m = Self::eval_branch_rest_avx2(b, p, acc_lo, acc_hi, 2);
                        if m != 0 {
                            return Some(at + m.trailing_zeros() as usize);
                        }
                    }
                    at += 64;
                }
            } else {
                while at + 64 <= limit {
                    let m = self.eval_block64_avx2(hay.as_ptr().add(at));
                    if m != 0 {
                        return Some(at + m.trailing_zeros() as usize);
                    }
                    at += 64;
                }
            }
        }
        let end = hay.len() - self.min_width + 1;
        (at..end).find(|&pos| self.eval_scalar_at(hay, pos))
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn find_first_sse42(&self, hay: &[u8]) -> Option<usize> {
        let mut at = 0usize;
        let limit = hay.len() - self.max_shift;
        while at + 64 <= limit {
            // SAFETY: `at + 64 + self.max_shift <= hay.len()`.
            let m = unsafe { self.eval_block64_sse42(hay.as_ptr().add(at)) };
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        let end = hay.len() - self.min_width + 1;
        (at..end).find(|&pos| self.eval_scalar_at(hay, pos))
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn find_first_neon(&self, hay: &[u8]) -> Option<usize> {
        let mut at = 0usize;
        let limit = hay.len() - self.max_shift;
        while at + 64 <= limit {
            // SAFETY: `at + 64 + self.max_shift <= hay.len()`.
            let m = unsafe { self.eval_block64_neon(hay.as_ptr().add(at)) };
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        let end = hay.len() - self.min_width + 1;
        (at..end).find(|&pos| self.eval_scalar_at(hay, pos))
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn find_first_wasm(&self, hay: &[u8]) -> Option<usize> {
        let mut at = 0usize;
        let limit = hay.len() - self.max_shift;
        while at + 64 <= limit {
            // SAFETY: `at + 64 + self.max_shift <= hay.len()`.
            let m = unsafe { self.eval_block64_wasm(hay.as_ptr().add(at)) };
            if m != 0 {
                return Some(at + m.trailing_zeros() as usize);
            }
            at += 64;
        }
        let end = hay.len() - self.min_width + 1;
        (at..end).find(|&pos| self.eval_scalar_at(hay, pos))
    }

    /// Run the compiled SIMD mask directly across `buf` *before* newline slicing,
    /// calling `on_line(trimmed_line, hit_offset_in_line)` once per matching line.
    ///
    /// Blocks where all 64 lanes are rejected incur **zero** `memchr_newline` calls.
    #[inline]
    pub fn for_each_matching_line<F>(&self, buf: &[u8], mut on_line: F)
    where
        F: FnMut(&[u8], usize),
    {
        self.visit_matching_lines(buf, |line, hit_off| {
            on_line(line, hit_off);
            true
        });
    }

    /// Direct settlement helper for [`JsonMask::decides`]: counts distinct
    /// lines with at least one valid (unescaped-quote-checked) match without
    /// running Stage 1 or Stage 2.
    ///
    /// Assumes lines follow the raw-byte layout encoded in this mask and that
    /// matches inside nested objects or escaped string payloads do not cause
    /// ambiguity; use [`JsonMask::for_each_matching_line`] + `Ondemand`/`Tape`
    /// otherwise.
    #[must_use]
    pub fn count_decided_lines(&self, buf: &[u8]) -> usize {
        let mut count = 0usize;
        self.visit_matching_lines(buf, |line, hit_off| {
            // If the hit begins on an ASCII double-quote inside the line, confirm
            // it is not escaped by an odd run of preceding backslashes.
            if hit_off > 0 && hit_off < line.len() && line[hit_off] == b'"' {
                let mut bs = 0usize;
                let mut k = hit_off;
                while k > 0 && line[k - 1] == b'\\' {
                    bs += 1;
                    k -= 1;
                }
                if (bs & 1) == 1 {
                    return false;
                }
            }
            count += 1;
            true
        });
        count
    }

    #[inline]
    fn visit_matching_lines<F>(&self, buf: &[u8], mut on_hit: F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        if buf.len() < self.min_width {
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if buf.len() >= 64 + self.max_shift && detect::avx512bw() && detect::bmi2_popcnt() {
            // SAFETY: `avx512bw` and `bmi2_popcnt` verified and `buf.len() >= 64 + max_shift`.
            unsafe { self.visit_lines_avx512(buf, &mut on_hit) };
            return;
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        {
            if buf.len() >= 64 + self.max_shift && detect::avx2() {
                // SAFETY: `avx2` verified and `buf.len() >= 64 + max_shift`.
                unsafe { self.visit_lines_avx2(buf, &mut on_hit) };
                return;
            }
            if buf.len() >= 64 + self.max_shift && detect::ssse3() && detect::sse4_1() {
                // SAFETY: SSSE3+SSE4.1 verified and `buf.len() >= 64 + max_shift`.
                unsafe { self.visit_lines_sse42(buf, &mut on_hit) };
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if buf.len() >= 64 + self.max_shift {
            self.visit_lines_neon(buf, &mut on_hit);
            return;
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if buf.len() >= 64 + self.max_shift {
            self.visit_lines_wasm(buf, &mut on_hit);
            return;
        }
        self.visit_lines_scalar(buf, 0, 0, &mut on_hit);
    }

    #[inline(always)]
    fn dispatch_hit<F>(buf: &[u8], hit: usize, next_min_pos: &mut usize, on_hit: &mut F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        let raw_start = match buf[*next_min_pos..hit].iter().rposition(|&b| b == b'\n') {
            Some(rel) => *next_min_pos + rel + 1,
            None => *next_min_pos,
        };
        let line_end = hit + memchr_newline(&buf[hit..]).unwrap_or(buf.len() - hit);
        let mut start = raw_start;
        let mut end = line_end;
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        while start < end && matches!(buf[start], b' ' | b'\t') {
            start += 1;
        }
        if hit >= start && hit < end {
            let line = &buf[start..end];
            let hit_off = hit - start;
            if on_hit(line, hit_off) {
                *next_min_pos = line_end.saturating_add(1).min(buf.len());
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    unsafe fn visit_lines_avx512<F>(&self, buf: &[u8], on_hit: &mut F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        use core::arch::x86_64::*;
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let limit = buf.len() - self.max_shift;
        // SAFETY: AVX-512BW/F + BMI1 + POPCNT verified; `[0, limit + max_shift) <= buf.len()`.
        unsafe {
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let s0 = b.singles[0].0 as usize;
                let k0 = _mm512_set1_epi8(b.singles[0].1 as i8);
                let s1 = b.singles[1].0 as usize;
                let k1 = _mm512_set1_epi8(b.singles[1].1 as i8);
                let base = buf.as_ptr();
                while at + 128 <= limit {
                    let p = base.add(at);
                    let ma = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s1) as _), k1);
                    let mb = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(64 + s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(64 + s1) as _), k1);
                    if (ma | mb) != 0 {
                        if ma != 0 {
                            let mut m = Self::eval_branch_rest_avx512(b, p, ma, 2);
                            while m != 0 {
                                let hit = at + m.trailing_zeros() as usize;
                                if hit >= next_min_pos {
                                    Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                                }
                                m &= m.wrapping_sub(1);
                            }
                        }
                        if mb != 0 {
                            let mut m = Self::eval_branch_rest_avx512(b, p.add(64), mb, 2);
                            while m != 0 {
                                let hit = at + 64 + m.trailing_zeros() as usize;
                                if hit >= next_min_pos {
                                    Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                                }
                                m &= m.wrapping_sub(1);
                            }
                        }
                    }
                    at += 128;
                    if next_min_pos > at {
                        at = next_min_pos;
                    }
                }
                while at + 64 <= limit {
                    let p = base.add(at);
                    let m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s1) as _), k1);
                    if m != 0 {
                        let mut m = Self::eval_branch_rest_avx512(b, p, m, 2);
                        while m != 0 {
                            let hit = at + m.trailing_zeros() as usize;
                            if hit >= next_min_pos {
                                Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                            }
                            m &= m.wrapping_sub(1);
                        }
                    }
                    at += 64;
                    if next_min_pos > at {
                        at = next_min_pos;
                    }
                }
            } else if (2..=4).contains(&self.branches.len())
                && self.branches.iter().all(|b| b.singles.len() >= 2)
            {
                let nb = self.branches.len();
                let zero_v = _mm512_setzero_si512();
                let mut s0 = [0usize; 4];
                let mut s1 = [0usize; 4];
                let mut k0 = [zero_v; 4];
                let mut k1 = [zero_v; 4];
                for j in 0..nb {
                    let b = &self.branches[j];
                    s0[j] = b.singles[0].0 as usize;
                    k0[j] = _mm512_set1_epi8(b.singles[0].1 as i8);
                    s1[j] = b.singles[1].0 as usize;
                    k1[j] = _mm512_set1_epi8(b.singles[1].1 as i8);
                }
                let base = buf.as_ptr();
                while at + 64 <= limit {
                    let p = base.add(at);
                    let mut m = 0u64;
                    for j in 0..nb {
                        let acc = _mm512_cmpeq_epi8_mask(
                            _mm512_loadu_si512(p.add(*s0.get_unchecked(j)) as _),
                            *k0.get_unchecked(j),
                        ) & _mm512_cmpeq_epi8_mask(
                            _mm512_loadu_si512(p.add(*s1.get_unchecked(j)) as _),
                            *k1.get_unchecked(j),
                        );
                        if acc != 0 {
                            m |= Self::eval_branch_rest_avx512(
                                self.branches.get_unchecked(j),
                                p,
                                acc,
                                2,
                            );
                        }
                    }
                    while m != 0 {
                        let hit = at + m.trailing_zeros() as usize;
                        if hit >= next_min_pos {
                            Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                        }
                        m &= m.wrapping_sub(1);
                    }
                    at += 64;
                    if next_min_pos > at {
                        at = next_min_pos;
                    }
                }
            } else {
                while at + 64 <= limit {
                    let mut m = self.eval_block64_avx512(buf.as_ptr().add(at));
                    while m != 0 {
                        let hit = at + m.trailing_zeros() as usize;
                        if hit >= next_min_pos {
                            Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                        }
                        m &= m.wrapping_sub(1);
                    }
                    at += 64;
                    if next_min_pos > at {
                        at = next_min_pos;
                    }
                }
            }
        }
        self.visit_lines_scalar(buf, at, next_min_pos, on_hit);
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    unsafe fn visit_lines_avx2<F>(&self, buf: &[u8], on_hit: &mut F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let limit = buf.len() - self.max_shift;
        // SAFETY: AVX2 verified; `[0, limit + max_shift) <= buf.len()`.
        unsafe {
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let s0 = b.singles[0].0 as usize;
                let k0 = _mm256_set1_epi8(b.singles[0].1 as i8);
                let s1 = b.singles[1].0 as usize;
                let k1 = _mm256_set1_epi8(b.singles[1].1 as i8);
                let base = buf.as_ptr();
                while at + 64 <= limit {
                    let p = base.add(at);
                    let acc_lo = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(s0) as _), k0),
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(s1) as _), k1),
                    );
                    let acc_hi = _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32 + s0) as _), k0),
                        _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32 + s1) as _), k1),
                    );
                    let or_all = _mm256_or_si256(acc_lo, acc_hi);
                    if _mm256_testz_si256(or_all, or_all) == 0 {
                        let mut m = Self::eval_branch_rest_avx2(b, p, acc_lo, acc_hi, 2);
                        while m != 0 {
                            let hit = at + m.trailing_zeros() as usize;
                            if hit >= next_min_pos {
                                Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                            }
                            m &= m.wrapping_sub(1);
                        }
                    }
                    at += 64;
                    if next_min_pos > at {
                        at = next_min_pos;
                    }
                }
            } else {
                while at + 64 <= limit {
                    let mut m = self.eval_block64_avx2(buf.as_ptr().add(at));
                    while m != 0 {
                        let hit = at + m.trailing_zeros() as usize;
                        if hit >= next_min_pos {
                            Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                        }
                        m &= m.wrapping_sub(1);
                    }
                    at += 64;
                    if next_min_pos > at {
                        at = next_min_pos;
                    }
                }
            }
        }
        self.visit_lines_scalar(buf, at, next_min_pos, on_hit);
    }

    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn visit_lines_sse42<F>(&self, buf: &[u8], on_hit: &mut F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let limit = buf.len() - self.max_shift;
        while at + 64 <= limit {
            // SAFETY: `at + 64 + self.max_shift <= buf.len()`.
            let mut m = unsafe { self.eval_block64_sse42(buf.as_ptr().add(at)) };
            while m != 0 {
                let hit = at + m.trailing_zeros() as usize;
                if hit >= next_min_pos {
                    Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                }
                m &= m.wrapping_sub(1);
            }
            at += 64;
            if next_min_pos > at {
                at = next_min_pos;
            }
        }
        self.visit_lines_scalar(buf, at, next_min_pos, on_hit);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn visit_lines_neon<F>(&self, buf: &[u8], on_hit: &mut F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let limit = buf.len() - self.max_shift;
        while at + 64 <= limit {
            // SAFETY: `at + 64 + self.max_shift <= buf.len()`.
            let mut m = unsafe { self.eval_block64_neon(buf.as_ptr().add(at)) };
            while m != 0 {
                let hit = at + m.trailing_zeros() as usize;
                if hit >= next_min_pos {
                    Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                }
                m &= m.wrapping_sub(1);
            }
            at += 64;
            if next_min_pos > at {
                at = next_min_pos;
            }
        }
        self.visit_lines_scalar(buf, at, next_min_pos, on_hit);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    fn visit_lines_wasm<F>(&self, buf: &[u8], on_hit: &mut F)
    where
        F: FnMut(&[u8], usize) -> bool,
    {
        let mut at = 0usize;
        let mut next_min_pos = 0usize;
        let limit = buf.len() - self.max_shift;
        while at + 64 <= limit {
            // SAFETY: `at + 64 + self.max_shift <= buf.len()`.
            let mut m = unsafe { self.eval_block64_wasm(buf.as_ptr().add(at)) };
            while m != 0 {
                let hit = at + m.trailing_zeros() as usize;
                if hit >= next_min_pos {
                    Self::dispatch_hit(buf, hit, &mut next_min_pos, on_hit);
                }
                m &= m.wrapping_sub(1);
            }
            at += 64;
            if next_min_pos > at {
                at = next_min_pos;
            }
        }
        self.visit_lines_scalar(buf, at, next_min_pos, on_hit);
    }

    fn visit_lines_scalar<F>(
        &self,
        buf: &[u8],
        start_at: usize,
        mut next_min_pos: usize,
        on_hit: &mut F,
    ) where
        F: FnMut(&[u8], usize) -> bool,
    {
        let end = buf.len().saturating_sub(self.min_width).saturating_add(1);
        let mut pos = start_at;
        while pos < end {
            if pos >= next_min_pos && self.eval_scalar_at(buf, pos) {
                Self::dispatch_hit(buf, pos, &mut next_min_pos, on_hit);
                if next_min_pos > pos {
                    pos = next_min_pos;
                    continue;
                }
            }
            pos += 1;
        }
    }
}

/// Anchored direct unsigned integer extractor for NDJSON hot paths: finds
/// `key_prefix` (e.g. `b"\"id\":"`), skips horizontal whitespace, and parses
/// ASCII decimal digits without invoking Stage 1 or Stage 2.
#[inline]
#[must_use]
pub fn extract_u64_after_key(line: &[u8], key_prefix: &[u8]) -> Option<u64> {
    let klen = key_prefix.len();
    if klen == 0 || line.len() <= klen {
        return None;
    }
    let first = key_prefix[0];
    let limit = line.len() - klen;
    let mut i = 0usize;
    while i < limit {
        if line[i] == first && &line[i..i + klen] == key_prefix {
            let mut j = i + klen;
            while j < line.len() && matches!(line[j], b' ' | b'\t') {
                j += 1;
            }
            if j >= line.len() || !line[j].is_ascii_digit() {
                i += 1;
                continue;
            }
            let num_start = j;
            let mut val: u64 = 0;
            let mut overflow = false;
            while j < line.len() && line[j].is_ascii_digit() {
                if let Some(next) = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u64::from(line[j] - b'0')))
                {
                    val = next;
                    j += 1;
                } else {
                    overflow = true;
                    break;
                }
            }
            if overflow {
                i += 1;
                continue;
            }
            let digits = j - num_start;
            if digits > 1 && line[num_start] == b'0' {
                i += 1;
                continue;
            }
            if j < line.len()
                && !matches!(line[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
                continue;
            }
            return Some(val);
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_cover_matches_every_byte_and_refuses_gt8_rows() {
        let classes = [
            ByteClass::ascii_digit(),
            ByteClass::ascii_lower(),
            ByteClass::ascii_alnum(),
            ByteClass::from_bytes(b"{}[]:,\"\\\t\n\r "),
        ];
        for cls in classes {
            let (lo, hi) = compile_nibble_cover(&cls).expect("fits in <= 8 rows");
            for b in 0..=255u8 {
                let got = (lo[(b & 0x0F) as usize] & hi[(b >> 4) as usize]) != 0;
                assert_eq!(got, cls.contains(b), "byte {b:#04x}");
            }
        }

        // Construct a class with 9 distinct non-empty high-nibble rows -> must refuse.
        let mut nine_rows = ByteClass::empty();
        for h in 0..9u8 {
            // Different bit position `h` in each row 0..9.
            nine_rows = nine_rows.union(&ByteClass::byte((h << 4) | h));
        }
        assert!(compile_nibble_cover(&nine_rows).is_none());
    }

    #[test]
    fn json_mask_simd_agrees_with_scalar_across_lengths_and_classes() {
        // Multi-branch alternation: `"status":"error"` OR `"code":5[0-9][0-9]`
        let lit = MaskBranch::literal(br#""status":"error""#).unwrap();
        let mut cls_terms: Vec<ByteClass> =
            br#""code":5"#.iter().map(|&b| ByteClass::byte(b)).collect();
        cls_terms.push(ByteClass::ascii_digit());
        cls_terms.push(ByteClass::ascii_digit());
        let cls_branch = MaskBranch::from_classes(&cls_terms).unwrap();
        let mask = JsonMask::from_branches(alloc::vec![lit, cls_branch], false).unwrap();

        for pad in [0, 1, 7, 31, 63, 64, 65, 128, 250] {
            let mut buf = alloc::vec![b'x'; pad];
            if pad > 10 {
                buf.extend_from_slice(br#"{"code":503,"msg":"fail"}"#);
            } else {
                buf.extend_from_slice(br#"{"status":"error"}"#);
            }
            buf.extend_from_slice(&alloc::vec![b'y'; 40]);

            let expected: Vec<usize> = (0..=buf.len().saturating_sub(mask.min_width()))
                .filter(|&pos| mask.eval_scalar_at(&buf, pos))
                .collect();
            assert_eq!(
                mask.find_first(&buf),
                expected.first().copied(),
                "pad={pad}"
            );
            assert_eq!(mask.matches(&buf), !expected.is_empty());

            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                if buf.len() >= 64 + mask.max_shift() && detect::avx512bw() {
                    let word = unsafe { mask.eval_block64_avx512(buf.as_ptr()) };
                    for lane in 0..64usize {
                        assert_eq!(
                            ((word >> lane) & 1) != 0,
                            mask.eval_scalar_at(&buf, lane),
                            "avx512 lane {lane} pad={pad}"
                        );
                    }
                }
                if buf.len() >= 64 + mask.max_shift() && detect::avx2() {
                    let word = unsafe { mask.eval_block64_avx2(buf.as_ptr()) };
                    for lane in 0..64usize {
                        assert_eq!(
                            ((word >> lane) & 1) != 0,
                            mask.eval_scalar_at(&buf, lane),
                            "avx2 lane {lane} pad={pad}"
                        );
                    }
                }
                if buf.len() >= 64 + mask.max_shift() && detect::ssse3() && detect::sse4_1() {
                    let word = unsafe { mask.eval_block64_sse42(buf.as_ptr()) };
                    for lane in 0..64usize {
                        assert_eq!(
                            ((word >> lane) & 1) != 0,
                            mask.eval_scalar_at(&buf, lane),
                            "sse42 lane {lane} pad={pad}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn post_mask_line_cut_and_decides_deduplicate_lines() {
        let mut ndjson = Vec::new();
        ndjson.extend_from_slice(br#"{"id":1,"status":"ok"}"#);
        ndjson.push(b'\n');
        // Double occurrence on one line must count once!
        ndjson.extend_from_slice(br#"{"id":2,"status":"error","alt":"\"status\":\"error\""}"#);
        ndjson.push(b'\n');
        // Escaped literal ONLY inside a string must NOT count under `count_decided_lines`!
        ndjson.extend_from_slice(br#"{"id":3,"msg":"\"status\":\"error\"","status":"ok"}"#);
        ndjson.push(b'\n');
        // Trailing match near buffer end (scalar tail after 64-byte blocks)
        ndjson.extend_from_slice(br#"{"id":4,"status":"error"}"#);

        let mask = JsonMask::literal(br#""status":"error""#).unwrap();
        assert!(mask.decides());

        let mut ids = Vec::new();
        mask.for_each_matching_line(&ndjson, |line, _| {
            if let Some(id) = extract_u64_after_key(line, br#""id":"#) {
                ids.push(id);
            }
        });
        assert_eq!(ids, alloc::vec![2, 4]);
        assert_eq!(mask.count_decided_lines(&ndjson), 2);

        // Now verify the odd-backslash guard directly on an escaped leading quote.
        let esc_sample = b"{\"id\":1,\"msg\":\"\\\"status\"}\n{\"id\":2,\"status\":\"ok\"}\n";
        let m_esc = JsonMask::literal(br#""status"#).unwrap();
        let mut esc_ids = Vec::new();
        m_esc.for_each_matching_line(esc_sample, |line, _| {
            if let Some(id) = extract_u64_after_key(line, br#""id":"#) {
                esc_ids.push(id);
            }
        });
        assert_eq!(esc_ids, alloc::vec![1, 2]);
        assert_eq!(m_esc.count_decided_lines(esc_sample), 1);
    }

    #[test]
    fn hoisted_mask_paths_agree_with_scalar_across_block_edges() {
        let single_mask = JsonMask::literal(br#""status":"error""#).unwrap();
        let b0 = MaskBranch::literal(br#""status":"error""#).unwrap();
        let b1 = MaskBranch::literal(br#""incident":"sev1""#).unwrap();
        let terms = alloc::vec![
            ByteClass::byte(b'"'),
            ByteClass::byte(b'l'),
            ByteClass::byte(b'a'),
            ByteClass::byte(b't'),
            ByteClass::byte(b'e'),
            ByteClass::byte(b'n'),
            ByteClass::byte(b'c'),
            ByteClass::byte(b'y'),
            ByteClass::byte(b'"'),
            ByteClass::byte(b':'),
            ByteClass::range(b'8', b'9'),
            ByteClass::ascii_digit(),
        ];
        let b2 = MaskBranch::from_classes(&terms).unwrap();
        let multi_mask = JsonMask::from_branches(alloc::vec![b0, b1, b2], true).unwrap();

        for off in [62usize, 63, 64, 65, 126, 127, 128, 129, 255, 256, 257] {
            for (kind, payload) in [
                (0, br#"{"id":1,"status":"error"}"#.as_slice()),
                (1, br#"{"id":2,"incident":"sev1"}"#.as_slice()),
                (2, br#"{"id":3,"latency":95}"#.as_slice()),
            ] {
                let mut buf = alloc::vec![b' '; off + payload.len() + 96];
                buf[off..off + payload.len()].copy_from_slice(payload);
                // Put newlines before and after payload so `for_each_matching_line` isolates it.
                if off > 0 {
                    buf[off - 1] = b'\n';
                }
                buf[off + payload.len()] = b'\n';

                let want_single = if kind == 0 { Some(off + 8) } else { None };
                assert_eq!(
                    single_mask.find_first(&buf),
                    want_single,
                    "single off={off} kind={kind}"
                );
                assert_eq!(
                    single_mask.count_decided_lines(&buf),
                    usize::from(want_single.is_some()),
                    "single decide off={off} kind={kind}"
                );

                let want_multi = Some(match kind {
                    0 => off + 8,
                    1 => off + 8,
                    _ => off + 8,
                });
                assert_eq!(
                    multi_mask.find_first(&buf),
                    want_multi,
                    "multi off={off} kind={kind}"
                );
                assert_eq!(
                    multi_mask.count_decided_lines(&buf),
                    1,
                    "multi decide off={off} kind={kind}"
                );
            }
        }
    }

    #[test]
    fn to_query_sigs512_supports_mixed_branches_and_bails_on_short_branch() {
        use super::super::ngram::build_sig512;

        let b_lit = MaskBranch::literal(br#""status":"error""#).unwrap();
        let mut mixed_terms: Vec<ByteClass> =
            br#""latency_us":89"#.iter().map(|&b| ByteClass::byte(b)).collect();
        mixed_terms.push(ByteClass::ascii_digit());
        mixed_terms.push(ByteClass::ascii_digit());
        mixed_terms.push(ByteClass::from_bytes(b",}"));
        let b_mixed = MaskBranch::from_classes(&mixed_terms).unwrap();

        let mask = JsonMask::from_branches(alloc::vec![b_lit.clone(), b_mixed], true).unwrap();
        let sigs = mask
            .to_query_sigs512()
            .expect("both branches >= 4 fixed bytes");
        assert_eq!(sigs.len(), 2);

        for sample in [
            br#"{"id":1,"status":"error","latency_us":12}"#.as_slice(),
            br#"{"id":2,"status":"ok","latency_us":8942}"#.as_slice(),
            br#"{"id":3,"status":"ok","latency_us":8900,"x":1}"#.as_slice(),
        ] {
            assert!(mask.matches(sample));
            assert!(build_sig512(sample).contains_any_query(&sigs));
        }

        let miss = br#"{"id":4,"status":"ok","latency_us":1200}"#;
        assert!(!mask.matches(miss));
        assert!(!build_sig512(miss).contains_any_query(&sigs));

        // Short branch (< 4 contiguous fixed bytes) must disable pruning cleanly.
        let b_short = MaskBranch::literal(b"err").unwrap();
        let unprunable = JsonMask::from_branches(alloc::vec![b_lit, b_short], true).unwrap();
        assert!(unprunable.to_query_sigs512().is_none());
    }

    #[test]
    fn from_branches_validates_width_and_shifts_and_scalar_eval_avoids_overflow() {
        let bad_zero = MaskBranch {
            singles: alloc::vec![(0, b'a')],
            classes: Vec::new(),
            scalar_terms: Vec::new(),
            width: 0,
        };
        assert!(JsonMask::from_branches(alloc::vec![bad_zero], true).is_none());

        let bad_wide = MaskBranch {
            singles: alloc::vec![(0, b'a')],
            classes: Vec::new(),
            scalar_terms: Vec::new(),
            width: 257,
        };
        assert!(JsonMask::from_branches(alloc::vec![bad_wide], true).is_none());

        let bad_shift = MaskBranch {
            singles: alloc::vec![(4, b'a')],
            classes: Vec::new(),
            scalar_terms: Vec::new(),
            width: 4,
        };
        assert!(JsonMask::from_branches(alloc::vec![bad_shift], true).is_none());

        let ok_branch = MaskBranch::literal(b"abcd").unwrap();
        assert!(!ok_branch.eval_scalar_at(b"abcd", usize::MAX));
    }

    #[test]
    fn dispatch_hit_and_extract_u64_edge_cases() {
        let mask = JsonMask::literal(b" ").unwrap();
        let mut hits = 0usize;
        mask.for_each_matching_line(b"  {\"a\":1}\r\n", |line, off| {
            hits += 1;
            assert!(off < line.len());
        });
        assert_eq!(hits, 0, "whitespace before line start must not dispatch");

        assert_eq!(extract_u64_after_key(br#"{"id":0123}"#, br#""id":"#), None);
        assert_eq!(
            extract_u64_after_key(br#"{"id":123abc}"#, br#""id":"#),
            None
        );
        assert_eq!(extract_u64_after_key(br#"{"id":0}"#, br#""id":"#), Some(0));
        assert_eq!(
            extract_u64_after_key(br#"{"msg":"\"id\":bad","id":42}"#, br#""id":"#),
            Some(42)
        );
    }
}
