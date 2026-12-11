// SPDX-License-Identifier: Apache-2.0

//! `JsonMask`: row-pattern nibble-cover SIMD prefilter, OR-of-ANDs branch
//! evaluator, `decides` direct settlement, and post-mask `line_cut`.
use super::ngram::{JsonSig512, RANK};
use super::prefilter::memchr_newline;
use alloc::vec::Vec;
crate::x86_sse2! { use {crate::detect, crate::x86_arch::__m256i as Avx2M256i}; }
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteClass(pub [u64; 4]);
macro_rules! bc_const {
    ($($name:ident => $body:expr),* $(,)?) => {$( pub const fn $name() -> Self { $body } )*};
}
impl ByteClass {
    bc_const!(
        empty => Self([0; 4]),
        ascii_digit => Self::range(b'0', b'9'),
        ascii_lower => Self::range(b'a', b'z'),
        ascii_upper => Self::range(b'A', b'Z'),
        ascii_alnum => Self::ascii_digit().union(&Self::ascii_upper()).union(&Self::ascii_lower()),
    );
    pub const fn byte(b: u8) -> Self {
        Self::from_bytes(&[b])
    }
    pub const fn range(lo: u8, hi: u8) -> Self {
        let (mut w, mut b) = ([0u64; 4], lo as u16);
        while lo <= hi && b <= hi as u16 {
            w[(b >> 6) as usize] |= 1u64 << (b & 63);
            b += 1;
        }
        Self(w)
    }
    pub const fn from_bytes(bytes: &[u8]) -> Self {
        let (mut w, mut i) = ([0u64; 4], 0);
        while i < bytes.len() {
            let u = bytes[i];
            w[(u >> 6) as usize] |= 1u64 << (u & 63);
            i += 1;
        }
        Self(w)
    }
    pub const fn union(&self, o: &Self) -> Self {
        Self([
            self.0[0] | o.0[0],
            self.0[1] | o.0[1],
            self.0[2] | o.0[2],
            self.0[3] | o.0[3],
        ])
    }
    #[inline(always)]
    pub const fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }
    pub const fn count(&self) -> u32 {
        self.0[0].count_ones()
            + self.0[1].count_ones()
            + self.0[2].count_ones()
            + self.0[3].count_ones()
    }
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
pub fn compile_nibble_cover(class: &ByteClass) -> Option<([u8; 16], [u8; 16])> {
    let (mut lo, mut hi, mut rows, mut n_rows) = ([0u8; 16], [0u8; 16], [0u16; 8], 0usize);
    for (h, hi_slot) in hi.iter_mut().enumerate() {
        let mut row_mask = 0u16;
        for l in 0..16usize {
            if class.contains(((h << 4) | l) as u8) {
                row_mask |= 1u16 << l;
            }
        }
        if row_mask == 0 {
            continue;
        }
        let plane = match rows[..n_rows].iter().position(|&r| r == row_mask) {
            Some(idx) => idx,
            None => {
                if n_rows == 8 {
                    return None;
                }
                rows[n_rows] = row_mask;
                n_rows += 1;
                n_rows - 1
            }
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskBranch {
    pub singles: Vec<(u8, u8)>,
    pub classes: Vec<(u8, [u8; 16], [u8; 16])>,
    pub scalar_terms: Vec<(u8, ByteClass)>,
    pub width: usize,
}
impl MaskBranch {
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
    pub fn from_classes(terms: &[ByteClass]) -> Option<Self> {
        if terms.is_empty() || terms.len() > 256 {
            return None;
        }
        let (mut singles, mut classes, mut scalar_terms) = (Vec::new(), Vec::new(), Vec::new());
        for (i, cls) in terms.iter().enumerate() {
            let s = i as u8;
            if let Some(b) = cls.single_byte() {
                singles.push((s, b));
            } else if cls.count() == 0 {
                return None;
            } else if let Some((lo, hi)) = compile_nibble_cover(cls) {
                classes.push((s, lo, hi));
            } else {
                scalar_terms.push((s, *cls));
            }
        }
        singles.sort_by_key(|&(shift, b)| (RANK[b as usize], shift));
        Some(Self {
            singles,
            classes,
            scalar_terms,
            width: terms.len(),
        })
    }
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
    fn eval_scalar_at(&self, hay: &[u8], pos: usize) -> bool {
        self.width > 0
            && hay.len().checked_sub(pos).is_some_and(|r| r >= self.width)
            && self
                .singles
                .iter()
                .all(|&(s, b)| hay[pos + s as usize] == b)
            && self.classes.iter().all(|&(s, ref lo, ref hi)| {
                let c = hay[pos + s as usize];
                (lo[(c & 0x0F) as usize] & hi[(c >> 4) as usize]) != 0
            })
            && self
                .scalar_terms
                .iter()
                .all(|&(s, ref cls)| cls.contains(hay[pos + s as usize]))
    }
}
#[allow(dead_code)]
#[inline(always)]
unsafe fn filter_scalar_terms(b: &MaskBranch, ptr: *const u8, mut acc: u64) -> u64 {
    if !b.scalar_terms.is_empty() && acc != 0 {
        let mut m = acc;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            if b.scalar_terms
                .iter()
                .any(|&(shift, ref cls)| !cls.contains(unsafe { *ptr.add(lane + shift as usize) }))
            {
                acc &= !(1u64 << lane);
            }
            m &= m.wrapping_sub(1);
        }
    }
    acc
}
#[allow(unused_macros)]
macro_rules! eval_branch_16x4 {
    ($self:expr, $ptr:expr, $ones:expr, $load4:expr, $eq:expr, $and:expr, $is_zero:expr, $chk_nib:expr, $movemask:expr) => {{
        let mut out = 0u64;
        unsafe {
            'branch: for b in &$self.branches {
                let mut a = [$ones; 4];
                for (idx, &(shift, byte)) in b.singles.iter().enumerate() {
                    let vs = $load4($ptr.add(shift as usize));
                    for c in 0..4 {
                        a[c] = $and(a[c], $eq(vs[c], byte));
                    }
                    if idx >= 1 && $is_zero(&a) {
                        continue 'branch;
                    }
                }
                if b.singles.len() == 1 && !b.classes.is_empty() && $is_zero(&a) {
                    continue 'branch;
                }
                for &(shift, ref lo, ref hi) in &b.classes {
                    $chk_nib($load4($ptr.add(shift as usize)), lo, hi, &mut a);
                    if $is_zero(&a) {
                        continue 'branch;
                    }
                }
                out |= filter_scalar_terms(b, $ptr, $movemask(a));
            }
        }
        out
    }};
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonMask {
    branches: Vec<MaskBranch>,
    decides: bool,
    min_width: usize,
    max_shift: usize,
}
#[allow(unused_macros)]
macro_rules! hoist_branch_2_to_4 {
    ($self:expr, $buf:expr, $on_hit:expr, $limit:expr, $next_min:expr, $zero:expr, $splat:expr, $eval_branch:expr) => {{
        let (nb, mut at) = ($self.branches.len(), 0usize);
        let (mut s0, mut s1, mut k0, mut k1) = ([0usize; 4], [0usize; 4], [$zero; 4], [$zero; 4]);
        for j in 0..nb {
            let b = &$self.branches[j];
            (s0[j], k0[j], s1[j], k1[j]) = (
                b.singles[0].0 as usize,
                $splat(b.singles[0].1 as i8),
                b.singles[1].0 as usize,
                $splat(b.singles[1].1 as i8),
            );
        }
        while at + 64 <= $limit {
            let (p, mut m) = ($buf.as_ptr().add(at), 0u64);
            for j in 0..nb {
                m |= $eval_branch(
                    p,
                    $self.branches.get_unchecked(j),
                    *s0.get_unchecked(j),
                    *k0.get_unchecked(j),
                    *s1.get_unchecked(j),
                    *k1.get_unchecked(j),
                );
            }
            if let Some(h) =
                Self::handle_mask::<FIND_FIRST, F>($buf, at, m, &mut $next_min, $on_hit)
            {
                return Some(h);
            }
            at = (at + 64).max($next_min);
        }
        at
    }};
}
macro_rules! jsonmask_getters {
    ($s:ident => $($fn_name:ident -> $ret:ty => $body:expr),* $(,)?) => {$( #[inline] pub fn $fn_name(&$s) -> $ret { $body } )*};
}
impl JsonMask {
    pub fn literal(needle: &[u8]) -> Option<Self> {
        Self::from_branches(alloc::vec![MaskBranch::literal(needle)?], true)
    }
    pub fn any_literal(needles: &[&[u8]]) -> Option<Self> {
        Self::from_branches(
            needles
                .iter()
                .map(|n| MaskBranch::literal(n))
                .collect::<Option<Vec<_>>>()?,
            true,
        )
    }
    pub fn from_branches(branches: Vec<MaskBranch>, decides: bool) -> Option<Self> {
        if branches.is_empty() || !branches.iter().all(MaskBranch::is_valid) {
            return None;
        }
        let min_width = branches.iter().map(|b| b.width).min().unwrap_or(0);
        let max_shift = branches
            .iter()
            .flat_map(|b| {
                b.singles
                    .iter()
                    .map(|&(s, _)| s as usize)
                    .chain(b.classes.iter().map(|&(s, _, _)| s as usize))
                    .chain(b.scalar_terms.iter().map(|&(s, _)| s as usize))
            })
            .max()
            .unwrap_or(0);
        Some(Self {
            branches,
            decides,
            min_width,
            max_shift,
        })
    }
    jsonmask_getters!(self =>
        branches -> &[MaskBranch] => &self.branches,
        decides -> bool => self.decides,
        min_width -> usize => self.min_width,
        max_shift -> usize => self.max_shift,
    );
    pub fn to_query_sigs512(&self) -> Option<Vec<JsonSig512>> {
        if self.branches.is_empty() {
            return None;
        }
        let (mut out, mut singles, mut run) = (
            Vec::with_capacity(self.branches.len()),
            [(0u8, 0u8); 256],
            [0u8; 256],
        );
        for b in &self.branches {
            let n = b.singles.len();
            if !(4..=256).contains(&n) {
                return None;
            }
            singles[..n].copy_from_slice(&b.singles);
            singles[..n].sort_unstable_by_key(|&(s, _)| s);
            let (mut sig, mut rlen, mut prev) = (JsonSig512::default(), 0usize, None::<u8>);
            for &(shift, byte) in &singles[..n] {
                if let Some(p) = prev
                    && shift != p.wrapping_add(1)
                {
                    run[..rlen].windows(4).for_each(|w| sig.insert_ngram(w));
                    rlen = 0;
                }
                run[rlen] = byte;
                rlen += 1;
                prev = Some(shift);
            }
            run[..rlen].windows(4).for_each(|w| sig.insert_ngram(w));
            if sig.is_zero() {
                return None;
            }
            out.push(sig);
        }
        Some(out)
    }
    pub fn eval_scalar_at(&self, hay: &[u8], pos: usize) -> bool {
        self.branches.iter().any(|b| b.eval_scalar_at(hay, pos))
    }
    pub fn find_first(&self, hay: &[u8]) -> Option<usize> {
        self.scan_buf::<true, _>(hay, &mut |_, _| false)
    }
    pub fn matches(&self, hay: &[u8]) -> bool {
        self.find_first(hay).is_some()
    }
    /// # Safety
    /// Caller must ensure `avx512bw`, `bmi1`, and `popcnt` are available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    pub unsafe fn eval_block64_avx512(&self, ptr: *const u8) -> u64 {
        let mut out = 0u64;
        for b in &self.branches {
            out |= unsafe { Self::eval_branch_rest_avx512(b, ptr, u64::MAX, 0) };
        }
        out
    }
    /// # Safety
    /// Caller must ensure `avx2` is available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "avx2")]
    pub unsafe fn eval_block64_avx2(&self, ptr: *const u8) -> u64 {
        let all = crate::x86_arch::_mm256_set1_epi8(-1);
        let mut out = 0u64;
        for b in &self.branches {
            out |= unsafe { Self::eval_branch_rest_avx2(b, ptr, all, all, 0) };
        }
        out
    }
    /// # Safety
    /// Caller must ensure `ssse3` + `sse4.1` are available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    #[target_feature(enable = "ssse3,sse4.1")]
    pub unsafe fn eval_block64_sse42(&self, ptr: *const u8) -> u64 {
        use crate::x86_arch::*;
        let (nib, zero) = (_mm_set1_epi8(0x0F), _mm_setzero_si128());
        eval_branch_16x4!(
            self,
            ptr,
            _mm_set1_epi8(-1),
            |p: *const u8| [
                _mm_loadu_si128(p as _),
                _mm_loadu_si128(p.add(16) as _),
                _mm_loadu_si128(p.add(32) as _),
                _mm_loadu_si128(p.add(48) as _)
            ],
            |v, byte| _mm_cmpeq_epi8(v, _mm_set1_epi8(byte as i8)),
            |acc, m| _mm_and_si128(acc, m),
            |a: &[__m128i; 4]| _mm_testz_si128(
                _mm_or_si128(_mm_or_si128(a[0], a[1]), _mm_or_si128(a[2], a[3])),
                _mm_set1_epi8(-1)
            ) == 1,
            |vs: [__m128i; 4], lo: &[u8; 16], hi: &[u8; 16], a: &mut [__m128i; 4]| {
                let (lt, ht) = (
                    _mm_loadu_si128(lo.as_ptr() as _),
                    _mm_loadu_si128(hi.as_ptr() as _),
                );
                for (ai, &v) in a.iter_mut().zip(&vs) {
                    let m = _mm_and_si128(
                        _mm_shuffle_epi8(lt, _mm_and_si128(v, nib)),
                        _mm_shuffle_epi8(ht, _mm_and_si128(_mm_srli_epi16(v, 4), nib)),
                    );
                    *ai = _mm_andnot_si128(_mm_cmpeq_epi8(m, zero), *ai);
                }
            },
            |a: [__m128i; 4]| {
                crate::json_scan::fold4(
                    _mm_movemask_epi8(a[0]) as u16,
                    _mm_movemask_epi8(a[1]) as u16,
                    _mm_movemask_epi8(a[2]) as u16,
                    _mm_movemask_epi8(a[3]) as u16,
                )
            }
        )
    }
    /// # Safety
    /// Caller must ensure `neon` is available and `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    pub unsafe fn eval_block64_neon(&self, ptr: *const u8) -> u64 {
        use core::arch::aarch64::*;
        let nib = unsafe { vdupq_n_u8(0x0F) };
        eval_branch_16x4!(
            self,
            ptr,
            vdupq_n_u8(0xFF),
            |p: *const u8| {
                let x = vld4q_u8(p);
                [x.0, x.1, x.2, x.3]
            },
            |v, byte| vceqq_u8(v, vdupq_n_u8(byte)),
            |acc, m| vandq_u8(acc, m),
            |a: &[uint8x16_t; 4]| vmaxvq_u8(vorrq_u8(vorrq_u8(a[0], a[1]), vorrq_u8(a[2], a[3])))
                == 0,
            |vs: [uint8x16_t; 4], lo: &[u8; 16], hi: &[u8; 16], a: &mut [uint8x16_t; 4]| {
                let (lt, ht) = (vld1q_u8(lo.as_ptr()), vld1q_u8(hi.as_ptr()));
                for (ai, &v) in a.iter_mut().zip(&vs) {
                    *ai = vandq_u8(
                        *ai,
                        vtstq_u8(
                            vqtbl1q_u8(lt, vandq_u8(v, nib)),
                            vqtbl1q_u8(ht, vshrq_n_u8::<4>(v)),
                        ),
                    );
                }
            },
            |a: [uint8x16_t; 4]| crate::json_scan::neon::neon_movemask_bulk(a[0], a[1], a[2], a[3])
        )
    }
    /// # Safety
    /// Caller must ensure `ptr` is readable for `[0, 64 + max_shift)`.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    pub unsafe fn eval_block64_wasm(&self, ptr: *const u8) -> u64 {
        use core::arch::wasm32::*;
        let (nib, zero) = (u8x16_splat(0x0F), u8x16_splat(0));
        eval_branch_16x4!(
            self,
            ptr,
            u8x16_splat(0xFF),
            |p: *const u8| [
                v128_load(p as _),
                v128_load(p.add(16) as _),
                v128_load(p.add(32) as _),
                v128_load(p.add(48) as _)
            ],
            |v, byte| u8x16_eq(v, u8x16_splat(byte)),
            |acc, m| v128_and(acc, m),
            |a: &[v128; 4]| !v128_any_true(v128_or(v128_or(a[0], a[1]), v128_or(a[2], a[3]))),
            |vs: [v128; 4], lo: &[u8; 16], hi: &[u8; 16], a: &mut [v128; 4]| {
                let (lt, ht) = (v128_load(lo.as_ptr() as _), v128_load(hi.as_ptr() as _));
                for (ai, &v) in a.iter_mut().zip(&vs) {
                    let m = v128_and(
                        u8x16_swizzle(lt, v128_and(v, nib)),
                        u8x16_swizzle(ht, u8x16_shr(v, 4)),
                    );
                    *ai = v128_andnot(*ai, u8x16_eq(m, zero));
                }
            },
            |a: [v128; 4]| {
                crate::json_scan::fold4(
                    u8x16_bitmask(a[0]),
                    u8x16_bitmask(a[1]),
                    u8x16_bitmask(a[2]),
                    u8x16_bitmask(a[3]),
                )
            }
        )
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
        use crate::x86_arch::*;
        unsafe {
            for &(shift, byte) in b.singles.get_unchecked(start_single..) {
                acc &= _mm512_cmpeq_epi8_mask(
                    _mm512_loadu_si512(ptr.add(shift as usize) as _),
                    _mm512_set1_epi8(byte as i8),
                );
                if acc == 0 {
                    return 0;
                }
            }
            if !b.classes.is_empty() {
                let nib = _mm512_set1_epi8(0x0F);
                for &(shift, ref lo, ref hi) in &b.classes {
                    let v = _mm512_loadu_si512(ptr.add(shift as usize) as _);
                    let lt = _mm512_broadcast_i32x4(_mm_loadu_si128(lo.as_ptr() as _));
                    let ht = _mm512_broadcast_i32x4(_mm_loadu_si128(hi.as_ptr() as _));
                    acc &= _mm512_test_epi8_mask(
                        _mm512_shuffle_epi8(lt, _mm512_and_si512(v, nib)),
                        _mm512_shuffle_epi8(ht, _mm512_and_si512(_mm512_srli_epi16(v, 4), nib)),
                    );
                    if acc == 0 {
                        return 0;
                    }
                }
            }
            filter_scalar_terms(b, ptr, acc)
        }
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn eval_branch_rest_avx2(
        b: &MaskBranch,
        ptr: *const u8,
        mut alo: Avx2M256i,
        mut ahi: Avx2M256i,
        start_single: usize,
    ) -> u64 {
        use crate::x86_arch::*;
        unsafe {
            for (idx, &(shift, byte)) in b.singles.get_unchecked(start_single..).iter().enumerate()
            {
                let (p, k) = (ptr.add(shift as usize), _mm256_set1_epi8(byte as i8));
                alo = _mm256_and_si256(alo, _mm256_cmpeq_epi8(_mm256_loadu_si256(p as _), k));
                ahi = _mm256_and_si256(
                    ahi,
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(32) as _), k),
                );
                if (start_single > 0 || idx >= 1)
                    && _mm256_testz_si256(_mm256_or_si256(alo, ahi), _mm256_set1_epi8(-1)) == 1
                {
                    return 0;
                }
            }
            if b.singles.len() == 1
                && !b.classes.is_empty()
                && _mm256_testz_si256(_mm256_or_si256(alo, ahi), _mm256_set1_epi8(-1)) == 1
            {
                return 0;
            }
            if !b.classes.is_empty() {
                let (nib, zero) = (_mm256_set1_epi8(0x0F), _mm256_setzero_si256());
                for &(shift, ref lo, ref hi) in &b.classes {
                    let p = ptr.add(shift as usize);
                    let lt = _mm256_broadcastsi128_si256(_mm_loadu_si128(lo.as_ptr() as _));
                    let ht = _mm256_broadcastsi128_si256(_mm_loadu_si128(hi.as_ptr() as _));
                    let chk = |v: Avx2M256i, a: Avx2M256i| {
                        let m = _mm256_and_si256(
                            _mm256_shuffle_epi8(lt, _mm256_and_si256(v, nib)),
                            _mm256_shuffle_epi8(ht, _mm256_and_si256(_mm256_srli_epi16(v, 4), nib)),
                        );
                        _mm256_andnot_si256(_mm256_cmpeq_epi8(m, zero), a)
                    };
                    alo = chk(_mm256_loadu_si256(p as _), alo);
                    ahi = chk(_mm256_loadu_si256(p.add(32) as _), ahi);
                    let o = _mm256_or_si256(alo, ahi);
                    if _mm256_testz_si256(o, o) == 1 {
                        return 0;
                    }
                }
            }
            filter_scalar_terms(
                b,
                ptr,
                (_mm256_movemask_epi8(alo) as u32 as u64)
                    | ((_mm256_movemask_epi8(ahi) as u32 as u64) << 32),
            )
        }
    }
    }
    #[inline]
    pub fn for_each_matching_line<F: FnMut(&[u8], usize)>(&self, buf: &[u8], mut on_line: F) {
        self.scan_buf::<false, _>(buf, &mut |line, hit| {
            on_line(line, hit);
            true
        });
    }
    #[inline]
    pub fn count_decided_lines(&self, buf: &[u8]) -> usize {
        let mut count = 0usize;
        self.scan_buf::<false, _>(buf, &mut |line, hit| {
            if hit > 0 && hit < line.len() && line[hit] == b'"' {
                let (mut bs, mut k) = (0usize, hit);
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
    #[inline(always)]
    fn dispatch_hit<F: FnMut(&[u8], usize) -> bool>(
        buf: &[u8],
        hit: usize,
        next_min_pos: &mut usize,
        on_hit: &mut F,
    ) {
        let raw_start = buf[*next_min_pos..hit]
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(*next_min_pos, |r| *next_min_pos + r + 1);
        let line_end = hit + memchr_newline(&buf[hit..]).unwrap_or(buf.len() - hit);
        let (mut start, mut end) = (raw_start, line_end);
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        while start < end && matches!(buf[start], b' ' | b'\t') {
            start += 1;
        }
        if hit >= start && hit < end && on_hit(&buf[start..end], hit - start) {
            *next_min_pos = line_end.saturating_add(1).min(buf.len());
        }
    }
    #[allow(dead_code)]
    #[inline(always)]
    fn handle_mask<const FIND_FIRST: bool, F: FnMut(&[u8], usize) -> bool>(
        buf: &[u8],
        base_pos: usize,
        mut m: u64,
        next_min_pos: &mut usize,
        on_hit: &mut F,
    ) -> Option<usize> {
        if m == 0 {
            return None;
        }
        if FIND_FIRST {
            return Some(base_pos + m.trailing_zeros() as usize);
        }
        while m != 0 {
            let hit = base_pos + m.trailing_zeros() as usize;
            if hit >= *next_min_pos {
                Self::dispatch_hit(buf, hit, next_min_pos, on_hit);
            }
            m &= m.wrapping_sub(1);
        }
        None
    }
    #[inline]
    fn scan_buf<const FIND_FIRST: bool, F: FnMut(&[u8], usize) -> bool>(
        &self,
        buf: &[u8],
        on_hit: &mut F,
    ) -> Option<usize> {
        if buf.len() < self.min_width {
            return None;
        }
        let _long = buf.len() >= 64 + self.max_shift;
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if _long && detect::avx512bw() && detect::bmi2_popcnt() {
            return unsafe { self.scan_blocks_avx512::<FIND_FIRST, F>(buf, on_hit) };
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ))]
        if _long {
            if detect::avx2() {
                return unsafe { self.scan_blocks_avx2::<FIND_FIRST, F>(buf, on_hit) };
            }
            if detect::ssse3() && detect::sse4_1() {
                return unsafe {
                    self.scan_blocks_64::<FIND_FIRST, _>(buf, on_hit, |m, p| {
                        m.eval_block64_sse42(p)
                    })
                };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if _long {
            return unsafe {
                self.scan_blocks_64::<FIND_FIRST, _>(buf, on_hit, |m, p| m.eval_block64_neon(p))
            };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if _long {
            return unsafe {
                self.scan_blocks_64::<FIND_FIRST, _>(buf, on_hit, |m, p| m.eval_block64_wasm(p))
            };
        }
        self.scan_tail_scalar::<FIND_FIRST, F>(buf, 0, 0, on_hit)
    }
    fn scan_tail_scalar<const FIND_FIRST: bool, F: FnMut(&[u8], usize) -> bool>(
        &self,
        buf: &[u8],
        mut pos: usize,
        mut next_min_pos: usize,
        on_hit: &mut F,
    ) -> Option<usize> {
        let end = buf.len().checked_sub(self.min_width).map(|v| v + 1)?;
        while pos < end {
            if self.eval_scalar_at(buf, pos) {
                if FIND_FIRST {
                    return Some(pos);
                }
                if pos >= next_min_pos {
                    Self::dispatch_hit(buf, pos, &mut next_min_pos, on_hit);
                    if next_min_pos > pos {
                        pos = next_min_pos;
                        continue;
                    }
                }
            }
            pos += 1;
        }
        None
    }
    #[cfg(any(
        all(
            any(target_arch = "x86_64", target_arch = "x86"),
            target_feature = "sse2"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    unsafe fn scan_blocks_64<const FIND_FIRST: bool, F: FnMut(&[u8], usize) -> bool>(
        &self,
        buf: &[u8],
        on_hit: &mut F,
        eval_block: impl Fn(&Self, *const u8) -> u64,
    ) -> Option<usize> {
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        while at + 64 <= limit {
            let m = eval_block(self, unsafe { buf.as_ptr().add(at) });
            if let Some(hit) =
                Self::handle_mask::<FIND_FIRST, F>(buf, at, m, &mut next_min_pos, on_hit)
            {
                return Some(hit);
            }
            at = (at + 64).max(next_min_pos);
        }
        self.scan_tail_scalar::<FIND_FIRST, F>(buf, at, next_min_pos, on_hit)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,popcnt")]
    unsafe fn scan_blocks_avx512<const FIND_FIRST: bool, F: FnMut(&[u8], usize) -> bool>(
        &self,
        buf: &[u8],
        on_hit: &mut F,
    ) -> Option<usize> {
        use crate::x86_arch::*;
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        unsafe {
            macro_rules! hoist_two {
                ($b:expr, $splat:expr) => {
                    (
                        $b.singles[0].0 as usize,
                        $splat($b.singles[0].1 as i8),
                        $b.singles[1].0 as usize,
                        $splat($b.singles[1].1 as i8),
                    )
                };
            }
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let (s0, k0, s1, k1) = hoist_two!(b, _mm512_set1_epi8);
                let hit2 = |p: *const u8| {
                    _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0)
                        & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s1) as _), k1)
                };
                while at + 256 <= limit {
                    let p = buf.as_ptr().add(at);
                    let (m0, m1, m2, m3) =
                        (hit2(p), hit2(p.add(64)), hit2(p.add(128)), hit2(p.add(192)));
                    if (m0 | m1 | m2 | m3) == 0 {
                        at += 256;
                        continue;
                    }
                    for (off, acc) in [(0, m0), (64, m1), (128, m2), (192, m3)] {
                        if acc != 0
                            && let Some(h) = Self::handle_mask::<FIND_FIRST, F>(
                                buf,
                                at + off,
                                Self::eval_branch_rest_avx512(b, p.add(off), acc, 2),
                                &mut next_min_pos,
                                on_hit,
                            )
                        {
                            return Some(h);
                        }
                    }
                    at = (at + 256).max(next_min_pos);
                }
                while at + 64 <= limit {
                    let (p, m) = (buf.as_ptr().add(at), hit2(buf.as_ptr().add(at)));
                    if m != 0
                        && let Some(h) = Self::handle_mask::<FIND_FIRST, F>(
                            buf,
                            at,
                            Self::eval_branch_rest_avx512(b, p, m, 2),
                            &mut next_min_pos,
                            on_hit,
                        )
                    {
                        return Some(h);
                    }
                    at = (at + 64).max(next_min_pos);
                }
            } else if (2..=4).contains(&self.branches.len())
                && self.branches.iter().all(|b| b.singles.len() >= 2)
            {
                at = hoist_branch_2_to_4!(
                    self,
                    buf,
                    on_hit,
                    limit,
                    next_min_pos,
                    _mm512_setzero_si512(),
                    _mm512_set1_epi8,
                    |p: *const u8, b, s0, k0, s1, k1| {
                        let acc = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s0) as _), k0)
                            & _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p.add(s1) as _), k1);
                        if acc != 0 {
                            Self::eval_branch_rest_avx512(b, p, acc, 2)
                        } else {
                            0
                        }
                    }
                );
            } else {
                return self
                    .scan_blocks_64::<FIND_FIRST, _>(buf, on_hit, |m, p| m.eval_block64_avx512(p));
            }
        }
        self.scan_tail_scalar::<FIND_FIRST, F>(buf, at, next_min_pos, on_hit)
    }
    crate::x86_sse2! {
    #[target_feature(enable = "avx2")]
    unsafe fn scan_blocks_avx2<const FIND_FIRST: bool, F: FnMut(&[u8], usize) -> bool>(
        &self,
        buf: &[u8],
        on_hit: &mut F,
    ) -> Option<usize> {
        use crate::x86_arch::*;
        let (mut at, mut next_min_pos, limit) = (0usize, 0usize, buf.len() - self.max_shift);
        unsafe {
            macro_rules! pair_eq256 {
                ($p:expr, $o0:expr, $v0:expr, $o1:expr, $v1:expr) => {{
                    let half = |off: usize| {
                        _mm256_and_si256(
                            _mm256_cmpeq_epi8(_mm256_loadu_si256($p.add(off + $o0) as _), $v0),
                            _mm256_cmpeq_epi8(_mm256_loadu_si256($p.add(off + $o1) as _), $v1),
                        )
                    };
                    (half(0), half(32))
                }};
            }
            if self.branches.len() == 1 && self.branches[0].singles.len() >= 2 {
                let b = &self.branches[0];
                let (s0, k0, s1, k1) = (
                    b.singles[0].0 as usize,
                    _mm256_set1_epi8(b.singles[0].1 as i8),
                    b.singles[1].0 as usize,
                    _mm256_set1_epi8(b.singles[1].1 as i8),
                );
                while at + 64 <= limit {
                    let p = buf.as_ptr().add(at);
                    let (alo, ahi) = pair_eq256!(p, s0, k0, s1, k1);
                    let o = _mm256_or_si256(alo, ahi);
                    if _mm256_testz_si256(o, o) == 0
                        && let Some(h) = Self::handle_mask::<FIND_FIRST, F>(
                            buf,
                            at,
                            Self::eval_branch_rest_avx2(b, p, alo, ahi, 2),
                            &mut next_min_pos,
                            on_hit,
                        )
                    {
                        return Some(h);
                    }
                    at = (at + 64).max(next_min_pos);
                }
            } else if (2..=4).contains(&self.branches.len())
                && self.branches.iter().all(|b| b.singles.len() >= 2)
            {
                at = hoist_branch_2_to_4!(
                    self,
                    buf,
                    on_hit,
                    limit,
                    next_min_pos,
                    _mm256_setzero_si256(),
                    _mm256_set1_epi8,
                    |p: *const u8, b, s0, k0, s1, k1| {
                        let (alo, ahi) = pair_eq256!(p, s0, k0, s1, k1);
                        let o = _mm256_or_si256(alo, ahi);
                        if _mm256_testz_si256(o, o) == 0 {
                            Self::eval_branch_rest_avx2(b, p, alo, ahi, 2)
                        } else {
                            0
                        }
                    }
                );
            } else {
                return self
                    .scan_blocks_64::<FIND_FIRST, _>(buf, on_hit, |m, p| m.eval_block64_avx2(p));
            }
        }
        self.scan_tail_scalar::<FIND_FIRST, F>(buf, at, next_min_pos, on_hit)
    }
    }
}
pub fn extract_u64_after_key(line: &[u8], key_prefix: &[u8]) -> Option<u64> {
    let klen = key_prefix.len();
    if klen == 0 || line.len() <= klen {
        return None;
    }
    for i in 0..line.len() - klen {
        if line[i] != key_prefix[0] || &line[i..i + klen] != key_prefix {
            continue;
        }
        let mut j = i + klen;
        while j < line.len() && matches!(line[j], b' ' | b'\t') {
            j += 1;
        }
        if j < line.len() && line[j].is_ascii_digit() {
            let (num_start, mut val, mut overflow) = (j, 0u64, false);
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
            if !overflow
                && !(j - num_start > 1 && line[num_start] == b'0')
                && (j >= line.len()
                    || matches!(line[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'))
            {
                return Some(val);
            }
        }
    }
    None
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nibble_cover_matches_every_byte_and_refuses_gt8_rows() {
        for cls in [
            ByteClass::ascii_digit(),
            ByteClass::ascii_lower(),
            ByteClass::ascii_alnum(),
            ByteClass::from_bytes(b"{}[]:,\"\\\t\n\r "),
        ] {
            let (lo, hi) = compile_nibble_cover(&cls).expect("fits in <= 8 rows");
            for b in 0..=255u8 {
                assert_eq!(
                    (lo[(b & 0x0F) as usize] & hi[(b >> 4) as usize]) != 0,
                    cls.contains(b),
                    "byte {b:#04x}"
                );
            }
        }
        assert!(
            compile_nibble_cover(&(0..9u8).fold(ByteClass::empty(), |a, h| {
                a.union(&ByteClass::byte((h << 4) | h))
            }))
            .is_none()
        );
    }
    fn branch_from(pfx: &[u8], tail: &[ByteClass]) -> MaskBranch {
        let mut t: Vec<ByteClass> = pfx.iter().map(|&b| ByteClass::byte(b)).collect();
        t.extend_from_slice(tail);
        MaskBranch::from_classes(&t).unwrap()
    }
    #[test]
    fn json_mask_simd_agrees_with_scalar_across_lengths_and_classes() {
        let (d, lit) = (
            ByteClass::ascii_digit(),
            MaskBranch::literal(br#""status":"error""#).unwrap(),
        );
        let mask = JsonMask::from_branches(
            alloc::vec![lit, branch_from(br#""code":5"#, &[d, d])],
            false,
        )
        .unwrap();
        for pad in [0, 1, 7, 31, 63, 64, 65, 128, 250] {
            let mut buf = alloc::vec![b'x'; pad];
            let s = if pad > 10 {
                br#"{"code":503,"msg":"fail"}"#.as_slice()
            } else {
                br#"{"status":"error"}"#.as_slice()
            };
            buf.extend_from_slice(s);
            buf.extend_from_slice(&[b'y'; 40]);
            let exp: Vec<usize> = (0..=buf.len().saturating_sub(mask.min_width()))
                .filter(|&p| mask.eval_scalar_at(&buf, p))
                .collect();
            assert_eq!(
                (mask.find_first(&buf), mask.matches(&buf)),
                (exp.first().copied(), !exp.is_empty()),
                "pad={pad}"
            );
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if buf.len() >= 64 + mask.max_shift() {
                let chk = |nm: &str, w: u64| {
                    for l in 0..64 {
                        assert_eq!(
                            ((w >> l) & 1) != 0,
                            mask.eval_scalar_at(&buf, l),
                            "{nm} {l}"
                        );
                    }
                };
                if detect::avx512bw() {
                    chk("avx512", unsafe { mask.eval_block64_avx512(buf.as_ptr()) });
                }
                if detect::avx2() {
                    chk("avx2", unsafe { mask.eval_block64_avx2(buf.as_ptr()) });
                }
                if detect::ssse3() && detect::sse4_1() {
                    chk("sse42", unsafe { mask.eval_block64_sse42(buf.as_ptr()) });
                }
            }
        }
    }
    #[test]
    fn post_mask_line_cut_and_decides_deduplicate_lines() {
        let chk = |pat: &[u8], data: &[u8], want_ids: &[u64], want_cnt: usize| {
            let mask = JsonMask::literal(pat).unwrap();
            assert!(mask.decides());
            let mut ids = Vec::new();
            mask.for_each_matching_line(data, |l, _| {
                if let Some(id) = extract_u64_after_key(l, br#""id":"#) {
                    ids.push(id);
                }
            });
            assert_eq!(
                (ids.as_slice(), mask.count_decided_lines(data)),
                (want_ids, want_cnt)
            );
        };
        let nd = b"{\"id\":1,\"status\":\"ok\"}\n{\"id\":2,\"status\":\"error\",\"alt\":\"\\\"status\\\":\\\"error\\\"\"}\n{\"id\":3,\"msg\":\"\\\"status\\\":\\\"error\\\"\",\"status\":\"ok\"}\n{\"id\":4,\"status\":\"error\"}";
        chk(br#""status":"error""#, nd, &[2, 4], 2);
        chk(
            br#""status""#,
            b"{\"id\":1,\"msg\":\"\\\"status\"}\n{\"id\":2,\"status\":\"ok\"}\n",
            &[1, 2],
            1,
        );
    }
    #[test]
    fn hoisted_mask_paths_agree_with_scalar_across_block_edges() {
        let single = JsonMask::literal(br#""status":"error""#).unwrap();
        let multi = JsonMask::from_branches(
            alloc::vec![
                MaskBranch::literal(br#""status":"error""#).unwrap(),
                MaskBranch::literal(br#""incident":"sev1""#).unwrap(),
                branch_from(
                    br#""latency":"#,
                    &[ByteClass::range(b'8', b'9'), ByteClass::ascii_digit()]
                ),
            ],
            true,
        )
        .unwrap();
        for off in [62usize, 63, 64, 65, 126, 127, 128, 129, 255, 256, 257] {
            for (kind, payload) in [
                (0, br#"{"id":1,"status":"error"}"#.as_slice()),
                (1, br#"{"id":2,"incident":"sev1"}"#.as_slice()),
                (2, br#"{"id":3,"latency":95}"#.as_slice()),
            ] {
                let mut buf = alloc::vec![b' '; off + payload.len() + 96];
                buf[off..off + payload.len()].copy_from_slice(payload);
                buf[off - 1] = b'\n';
                buf[off + payload.len()] = b'\n';
                let want = (kind == 0).then_some(off + 8);
                assert_eq!(
                    (single.find_first(&buf), single.count_decided_lines(&buf)),
                    (want, usize::from(want.is_some()))
                );
                assert_eq!(
                    (multi.find_first(&buf), multi.count_decided_lines(&buf)),
                    (Some(off + 8), 1)
                );
            }
        }
    }
    #[test]
    fn to_query_sigs512_supports_mixed_branches_and_bails_on_short_branch() {
        use super::super::ngram::build_sig512;
        let b_lit = MaskBranch::literal(br#""status":"error""#).unwrap();
        let d = ByteClass::ascii_digit();
        let mixed = branch_from(br#""latency_us":89"#, &[d, d, ByteClass::from_bytes(b",}")]);
        let mask = JsonMask::from_branches(alloc::vec![b_lit.clone(), mixed], true).unwrap();
        let sigs = mask.to_query_sigs512().unwrap();
        assert_eq!(sigs.len(), 2);
        for s in [
            br#"{"id":1,"status":"error","latency_us":12}"#.as_slice(),
            br#"{"id":2,"status":"ok","latency_us":8942}"#.as_slice(),
            br#"{"id":3,"status":"ok","latency_us":8900,"x":1}"#.as_slice(),
        ] {
            assert!(mask.matches(s) && build_sig512(s).contains_any_query(&sigs));
        }
        let miss = br#"{"id":4,"status":"ok","latency_us":1200}"#;
        assert!(!mask.matches(miss) && !build_sig512(miss).contains_any_query(&sigs));
        let short = JsonMask::from_branches(
            alloc::vec![b_lit, MaskBranch::literal(b"err").unwrap()],
            true,
        )
        .unwrap();
        assert!(short.to_query_sigs512().is_none());
    }
    #[test]
    fn from_branches_validates_width_and_shifts_and_scalar_eval_avoids_overflow() {
        for (singles, width) in [
            (alloc::vec![(0, b'a')], 0),
            (alloc::vec![(0, b'a')], 257),
            (alloc::vec![(4, b'a')], 4),
        ] {
            let b = MaskBranch {
                singles,
                classes: Vec::new(),
                scalar_terms: Vec::new(),
                width,
            };
            assert!(JsonMask::from_branches(alloc::vec![b], true).is_none());
        }
        assert!(
            !MaskBranch::literal(b"abcd")
                .unwrap()
                .eval_scalar_at(b"abcd", usize::MAX)
        );
    }
    #[test]
    fn dispatch_hit_and_extract_u64_edge_cases() {
        let mut hits = 0usize;
        JsonMask::literal(b" ")
            .unwrap()
            .for_each_matching_line(b"  {\"a\":1}\r\n", |l, off| {
                hits += 1;
                assert!(off < l.len());
            });
        assert_eq!(hits, 0);
        for (doc, want) in [
            (br#"{"id":0123}"#.as_slice(), None),
            (br#"{"id":123abc}"#.as_slice(), None),
            (br#"{"id":0}"#.as_slice(), Some(0)),
            (br#"{"msg":"\"id\":bad","id":42}"#.as_slice(), Some(42)),
        ] {
            assert_eq!(extract_u64_after_key(doc, br#""id":"#), want);
        }
    }
}
