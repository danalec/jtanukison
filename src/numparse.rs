// SPDX-License-Identifier: Apache-2.0

//! Correctly-rounded decimal-to-`f64` and single-pass SWAR/Eisel-Lemire JSON number parser (`no_std`).
use crate::pow5_table::{LARGEST_POWER, POW5_TABLE, SMALLEST_POWER};
use crate::value::Number;
const SHIFT: usize = 1200;
const MAX_SCALE: i32 = 400;
const MAX_LIMBS: usize = 64;
#[rustfmt::skip]
pub(crate) const POW10_U64: [u64; 20] = [
    1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000,
    10_000_000_000, 100_000_000_000, 1_000_000_000_000, 10_000_000_000_000, 100_000_000_000_000,
    1_000_000_000_000_000, 10_000_000_000_000_000, 100_000_000_000_000_000,
    1_000_000_000_000_000_000, 10_000_000_000_000_000_000,
];
const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];
/// Fixed-capacity little-endian base-`2^32` bignum (stack-only, zero heap allocations).
#[derive(Clone, Copy)]
struct BigInt {
    limbs: [u32; MAX_LIMBS],
    len: usize,
}
impl BigInt {
    const ZERO: Self = Self {
        limbs: [0; MAX_LIMBS],
        len: 1,
    };
    #[inline]
    fn as_slice(&self) -> &[u32] {
        &self.limbs[..self.len]
    }
    fn trim(&mut self) {
        while self.len > 1 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
        if self.len == 0 {
            (self.limbs[0], self.len) = (0, 1);
        }
    }
    fn from_u128(mut v: u128) -> Self {
        let (mut b, mut n) = (Self::ZERO, 0usize);
        while v > 0 {
            b.limbs[n] = v as u32;
            v >>= 32;
            n += 1;
        }
        b.len = n.max(1);
        b
    }
    fn bit_len(&self) -> usize {
        (0..self.len)
            .rev()
            .find(|&i| self.limbs[i] != 0)
            .map_or(0, |i| {
                i * 32 + (32 - self.limbs[i].leading_zeros() as usize)
            })
    }
    fn bit_at(&self, i: usize) -> bool {
        let limb = i / 32;
        limb < self.len && ((self.limbs[limb] >> (i % 32)) & 1 == 1)
    }
    fn any_below(&self, below: usize) -> bool {
        let (full, rem) = (below / 32, below % 32);
        self.limbs[..full.min(self.len)].iter().any(|&l| l != 0)
            || (rem > 0 && full < self.len && (self.limbs[full] & ((1u32 << rem) - 1)) != 0)
    }
    fn mul_small_in_place(&mut self, m: u32) {
        let mut carry = 0u64;
        for i in 0..self.len {
            let p = self.limbs[i] as u64 * m as u64 + carry;
            self.limbs[i] = p as u32;
            carry = p >> 32;
        }
        if carry != 0 && self.len < MAX_LIMBS {
            self.limbs[self.len] = carry as u32;
            self.len += 1;
        }
        self.trim();
    }
    fn mul_small(&self, m: u32) -> Self {
        let mut out = *self;
        out.mul_small_in_place(m);
        out
    }
    fn mul(&self, b: &Self) -> Self {
        let mut out = Self {
            limbs: [0; MAX_LIMBS],
            len: (self.len + b.len).min(MAX_LIMBS),
        };
        for i in 0..self.len {
            let ai = self.limbs[i] as u64;
            if ai == 0 {
                continue;
            }
            let mut carry = 0u64;
            for j in 0..b.len {
                let p = out.limbs[i + j] as u64 + ai * b.limbs[j] as u64 + carry;
                out.limbs[i + j] = p as u32;
                carry = p >> 32;
            }
            let mut k = i + b.len;
            while carry != 0 && k < MAX_LIMBS {
                let p = out.limbs[k] as u64 + carry;
                out.limbs[k] = p as u32;
                carry = p >> 32;
                k += 1;
            }
        }
        out.trim();
        out
    }
    fn shl(&self, bits: usize) -> Self {
        let (limb_off, rem, mut out) = (bits / 32, bits % 32, Self::ZERO);
        let (mut carry, mut n) = (0u32, limb_off);
        for &l in self.as_slice() {
            if n < MAX_LIMBS {
                out.limbs[n] = (l << rem) | carry;
                n += 1;
            }
            carry = if rem > 0 { l >> (32 - rem) } else { 0 };
        }
        if carry != 0 && n < MAX_LIMBS {
            out.limbs[n] = carry;
            n += 1;
        }
        out.len = n.max(1);
        out.trim();
        out
    }
    fn pow10(mut k: u32) -> Self {
        let mut v = Self::ZERO;
        v.limbs[0] = 1;
        while k >= 9 {
            v.mul_small_in_place(1_000_000_000);
            k -= 9;
        }
        if k > 0 {
            v.mul_small_in_place(POW10_U64[k as usize] as u32);
        }
        v
    }
    fn cmp_limbs(&self, b: &Self) -> core::cmp::Ordering {
        self.len
            .cmp(&b.len)
            .then_with(|| self.as_slice().iter().rev().cmp(b.as_slice().iter().rev()))
    }
    fn sub_in_place(&mut self, b: &Self) {
        let mut borrow = 0i64;
        for i in 0..self.len {
            let d = self.limbs[i] as i64 - if i < b.len { b.limbs[i] as i64 } else { 0 } - borrow;
            (self.limbs[i], borrow) = if d < 0 {
                ((d + (1i64 << 32)) as u32, 1)
            } else {
                (d as u32, 0)
            };
        }
        self.trim();
    }
    fn shl32_add(&mut self, limb: u32) {
        for j in (0..self.len.min(MAX_LIMBS - 1)).rev() {
            self.limbs[j + 1] = self.limbs[j];
        }
        self.limbs[0] = limb;
        if self.len < MAX_LIMBS {
            self.len += 1;
        }
        self.trim();
    }
    fn divmod(&self, divisor: &Self) -> (Self, bool) {
        let (mut quotient, mut rem) = (
            Self {
                limbs: [0; MAX_LIMBS],
                len: self.len,
            },
            Self::ZERO,
        );
        for i in (0..self.len).rev() {
            rem.shl32_add(self.limbs[i]);
            let (mut lo, mut hi): (u64, u64) = (0, 0xFFFF_FFFF);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if divisor.mul_small(mid as u32).cmp_limbs(&rem) != core::cmp::Ordering::Greater {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            quotient.limbs[i] = lo as u32;
            rem.sub_in_place(&divisor.mul_small(lo as u32));
        }
        quotient.trim();
        (quotient, rem.len > 1 || rem.limbs[0] != 0)
    }
}
fn round_to_f64(n: &BigInt, shift: i32, sticky: bool) -> f64 {
    let bits = n.bit_len();
    if bits == 0 {
        return 0.0;
    }
    let exp = bits as i64 - 1 + shift as i64;
    if exp > 1023 {
        return f64::INFINITY;
    }
    let subnormal = exp < -1022;
    let keep = if subnormal {
        (exp + 1075).clamp(0, 52) as usize
    } else {
        53
    };
    if keep == 0 {
        return f64::from_bits(u64::from(
            exp + 1074 == -1 && (n.any_below(bits - 1) || sticky),
        ));
    }
    let drop = bits.saturating_sub(keep);
    let mut m = (bits - keep..bits)
        .rev()
        .fold(0u64, |acc, i| (acc << 1) | n.bit_at(i) as u64);
    if drop > 0 && n.bit_at(drop - 1) && (n.any_below(drop - 1) || sticky || (m & 1 == 1)) {
        m += 1;
    }
    if subnormal {
        return f64::from_bits(m);
    }
    let mut final_exp = exp;
    if m >= (1u64 << 53) {
        m >>= 1;
        final_exp += 1;
        if final_exp > 1023 {
            return f64::INFINITY;
        }
    }
    f64::from_bits((((final_exp + 1023) as u64) << 52) | (m & 0x000F_FFFF_FFFF_FFFF))
}
/// Exact fallback `mant * 10^scale` rounded once to `f64` (`no_std`, zero alloc).
pub fn scale_decimal(mant: u128, scale: i32, sticky: bool) -> f64 {
    let scale = scale.clamp(-MAX_SCALE, MAX_SCALE);
    if mant != 0 && mant <= (1u128 << 53) && scale.unsigned_abs() <= 22 {
        let m = mant as f64;
        return if scale >= 0 {
            m * POW10_F64[scale as usize]
        } else {
            m / POW10_F64[(-scale) as usize]
        };
    }
    let base = BigInt::from_u128(mant);
    if scale >= 0 {
        round_to_f64(&base.mul(&BigInt::pow10(scale as u32)), 0, sticky)
    } else {
        let (q, rem_nz) = base.shl(SHIFT).divmod(&BigInt::pow10((-scale) as u32));
        round_to_f64(&q, -(SHIFT as i32), rem_nz || sticky)
    }
}
/// `no_std` RFC 8259 decimal-to-`f64` parser.
#[allow(clippy::result_unit_err)]
pub(crate) fn parse_decimal(s: &str) -> Result<f64, ()> {
    let (b, mut i) = (s.as_bytes(), 0usize);
    let neg = i < b.len() && b[i] == b'-';
    if neg {
        i += 1;
    }
    let (mut mant, mut scale, mut dropped_nz, int_start) = (0u128, 0i32, false, i);
    let mut push_digit = |d: u8| -> bool {
        if mant <= (u128::MAX - u128::from(d)) / 10 {
            mant = mant * 10 + u128::from(d);
            true
        } else {
            dropped_nz |= d != 0;
            false
        }
    };
    while i < b.len() && b[i].is_ascii_digit() {
        if !push_digit(b[i] - b'0') {
            scale += 1;
        }
        i += 1;
    }
    if i == int_start || (b[int_start] == b'0' && i - int_start > 1) {
        return Err(());
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            if push_digit(b[i] - b'0') {
                scale -= 1;
            }
            i += 1;
        }
        if i == frac_start {
            return Err(());
        }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        let eneg = i < b.len() && (b[i] == b'-' || b[i] == b'+') && {
            let ne = b[i] == b'-';
            i += 1;
            ne
        };
        let (exp_start, mut exp) = (i, 0i32);
        while i < b.len() && b[i].is_ascii_digit() {
            exp = exp
                .saturating_mul(10)
                .saturating_add(i32::from(b[i] - b'0'));
            i += 1;
        }
        if i == exp_start {
            return Err(());
        }
        scale = scale.saturating_add(if eneg { -exp } else { exp });
    }
    if i != b.len() {
        return Err(());
    }
    if !dropped_nz
        && mant <= u64::MAX as u128
        && let Some(v) = try_eisel_lemire(mant as u64, scale, neg)
    {
        return Ok(v);
    }
    let value = scale_decimal(mant, scale, dropped_nz);
    Ok(if neg { -value } else { value })
}
// --- Eisel-Lemire + SWAR fast number parser --------------------------------
/// Eisel-Lemire conversion for up to 19-digit mantissas (`no_std`).
#[inline(always)]
fn signed_i64(i: u64, neg: bool) -> i64 {
    if neg {
        (i as i64).wrapping_neg()
    } else {
        i as i64
    }
}
#[inline(always)]
fn apply_sign(f: f64, neg: bool) -> f64 {
    f64::from_bits(f.to_bits() ^ (u64::from(neg) << 63))
}
#[inline(always)]
pub(crate) fn try_eisel_lemire(mant: u64, power: i32, negative: bool) -> Option<f64> {
    if mant == 0 {
        return Some(if negative { -0.0 } else { 0.0 });
    }
    if mant <= 9_007_199_254_740_991 && (-22..=22).contains(&power) {
        let d = mant as f64;
        let out = if power < 0 {
            d / POW10_F64[(-power) as usize]
        } else {
            d * POW10_F64[power as usize]
        };
        return Some(if negative { -out } else { out });
    }
    (SMALLEST_POWER..=LARGEST_POWER)
        .contains(&power)
        .then(|| try_eisel_lemire_core(mant, power, negative))
        .flatten()
}
#[cold]
#[inline(never)]
fn eisel_lemire_subnormal(mut mantissa: u64, real_exponent: i64, negative: bool) -> f64 {
    let shift = -real_exponent + 1;
    if shift >= 64 {
        return if negative { -0.0 } else { 0.0 };
    }
    mantissa >>= shift as u32;
    mantissa += mantissa & 1;
    mantissa >>= 1;
    let exp_bits = u64::from(mantissa >= (1u64 << 52));
    let bits = (mantissa & !(1u64 << 52)) | (exp_bits << 52) | (u64::from(negative) << 63);
    f64::from_bits(bits)
}
#[inline(always)]
fn try_eisel_lemire_core(mant: u64, power: i32, negative: bool) -> Option<f64> {
    let mut lz = mant.leading_zeros() as i64;
    let i = mant << lz;
    let exponent = (((152_170i64 + 65_536i64) * i64::from(power)) >> 16) + 1024 + 63;
    let idx = (power - SMALLEST_POWER) as usize;
    // SAFETY: caller verified `SMALLEST_POWER <= power <= LARGEST_POWER`.
    let p5_hi = unsafe { POW5_TABLE.get_unchecked(idx).0 };
    let prod1 = u128::from(i) * u128::from(p5_hi);
    let mut upper = (prod1 >> 64) as u64;
    let mut lower = prod1 as u64;
    if (upper & 0x1FF) == 0x1FF {
        // SAFETY: same index inside `POW5_TABLE`.
        let p5_lo = unsafe { POW5_TABLE.get_unchecked(idx).1 };
        let prod2_hi = ((u128::from(i) * u128::from(p5_lo)) >> 64) as u64;
        let (new_lo, carry) = lower.overflowing_add(prod2_hi);
        lower = new_lo;
        upper = upper.wrapping_add(u64::from(carry));
    }
    let upperbit = upper >> 63;
    let mut mantissa = upper >> (upperbit + 9);
    if lower <= 1
        && (-4..=23).contains(&power)
        && (mantissa & 3) == 1
        && (mantissa << (upperbit + 9)) == upper
    {
        mantissa &= !1;
    }
    lz += 1 ^ (upperbit as i64);
    let mut real_exponent = exponent - lz;
    if real_exponent <= 0 {
        return Some(eisel_lemire_subnormal(mantissa, real_exponent, negative));
    }
    mantissa += mantissa & 1;
    mantissa >>= 1;
    if mantissa >= (1u64 << 53) {
        mantissa = 1u64 << 52;
        real_exponent += 1;
    }
    if real_exponent > 2046 {
        return None;
    }
    Some(f64::from_bits(
        (mantissa & !(1u64 << 52)) | ((real_exponent as u64) << 52) | (u64::from(negative) << 63),
    ))
}
#[inline(always)]
fn parse_eight_digits_swar_u64(val: u64) -> u64 {
    let val = (val & 0x0F0F_0F0F_0F0F_0F0F).wrapping_mul(2561) >> 8;
    let val = (val & 0x00FF_00FF_00FF_00FF).wrapping_mul(6_553_601) >> 16;
    ((val & 0x0000_FFFF_0000_FFFF).wrapping_mul(42_949_672_960_001) >> 32) & 0xFFFF_FFFF
}
#[inline(always)]
fn mark_non_digits(val: u64) -> u64 {
    ((val.wrapping_add(0x4646_4646_4646_4646)) | (val.wrapping_sub(0x3030_3030_3030_3030)))
        & 0x8080_8080_8080_8080
}
const fn build_struct_or_ws_table() -> [bool; 256] {
    let mut t = [false; 256];
    let bytes = b" \t\n\r,:[]{}";
    let mut i = 0;
    while i < bytes.len() {
        t[bytes[i] as usize] = true;
        i += 1;
    }
    t
}
pub(crate) const IS_STRUCTURAL_OR_WS: [bool; 256] = build_struct_or_ws_table();
#[cold]
#[inline(never)]
fn parse_number_fallback_slice(slice: &[u8]) -> Result<Number, &'static str> {
    // SAFETY: syntax verified as ASCII digits/sign/dot/exponent prior to fallback.
    let s = unsafe { core::str::from_utf8_unchecked(slice) };
    let f: f64 = crate::NoStdFloat::parse(s).map_err(|_| "Invalid number format")?;
    if !f.is_finite() {
        return Err("Number out of range");
    }
    Ok(Number::F64(f))
}
#[inline]
unsafe fn digits_from_first_nonzero(mut p: *const u8, end: *const u8) -> usize {
    // SAFETY: `p <= end` within valid byte slice.
    unsafe {
        while p < end && (*p == b'0' || *p == b'.') {
            p = p.add(1);
        }
        let mut count = 0usize;
        while p < end {
            count += usize::from(*p != b'.');
            p = p.add(1);
        }
        count
    }
}
trait NumberSink: Sized {
    type Out;
    unsafe fn emit_i64(self, v: i64) -> Self::Out;
    unsafe fn emit_u64(self, v: u64) -> Self::Out;
    unsafe fn emit_f64(self, v: f64) -> Self::Out;
    #[inline(always)]
    unsafe fn emit_number(self, num: Number) -> Self::Out {
        match num {
            Number::I64(v) => unsafe { self.emit_i64(v) },
            Number::U64(v) => unsafe { self.emit_u64(v) },
            Number::F64(v) => unsafe { self.emit_f64(v) },
        }
    }
}
struct ReturnNumber;
impl NumberSink for ReturnNumber {
    type Out = Number;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> Number {
        Number::I64(v)
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> Number {
        Number::U64(v)
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> Number {
        Number::F64(v)
    }
}
struct TapeWordSink {
    wp: *mut u64,
}
impl TapeWordSink {
    #[inline(always)]
    unsafe fn write_ext(self, tag: u64, payload: u64) -> *mut u64 {
        unsafe {
            self.wp.write(tag << 60);
            self.wp.add(1).write(payload);
            self.wp.add(2)
        }
    }
}
impl NumberSink for TapeWordSink {
    type Out = *mut u64;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> *mut u64 {
        unsafe {
            if ((v << 4) >> 4) == v {
                self.wp
                    .write((3u64 << 60) | ((v as u64) & ((1u64 << 60) - 1)));
                self.wp.add(1)
            } else {
                self.write_ext(8, v as u64)
            }
        }
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> *mut u64 {
        unsafe {
            if v <= ((1u64 << 59) - 1) {
                self.wp.write((3u64 << 60) | v);
                self.wp.add(1)
            } else {
                self.write_ext(if v <= i64::MAX as u64 { 8 } else { 9 }, v)
            }
        }
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> *mut u64 {
        unsafe { self.write_ext(10, v.to_bits()) }
    }
}
#[inline(always)]
pub(crate) fn parse_number_ptr(bytes: &[u8], pos: usize) -> Result<Number, &'static str> {
    parse_number_ptr_sink::<false, false, _>(bytes, pos, ReturnNumber)
}
#[inline]
pub(crate) fn parse_number_ptr_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
) -> Result<Number, &'static str> {
    if end_bound + 8 <= bytes.len() {
        parse_number_ptr_sink::<true, false, _>(bytes, pos, ReturnNumber)
    } else {
        parse_number_ptr(bytes, pos)
    }
}
#[inline(always)]
pub(crate) unsafe fn parse_number_into_tape_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    wp: *mut u64,
) -> Result<*mut u64, &'static str> {
    if end_bound + 8 <= bytes.len() {
        parse_number_ptr_sink::<true, false, _>(bytes, pos, TapeWordSink { wp })
    } else {
        #[cold]
        #[inline(never)]
        unsafe fn fallback(
            bytes: &[u8],
            pos: usize,
            wp: *mut u64,
        ) -> Result<*mut u64, &'static str> {
            parse_number_ptr_sink::<false, false, _>(bytes, pos, TapeWordSink { wp })
        }
        unsafe { fallback(bytes, pos, wp) }
    }
}
#[inline(always)]
unsafe fn scan_digits_swar<const BOUNDED: bool>(
    mut p: *const u8,
    bytes_end: *const u8,
    safe_8: *const u8,
    i: &mut u64,
) -> *const u8 {
    // SAFETY: when `BOUNDED`, >= 8 readable bytes follow the delimiter; otherwise bounded by `safe_8`/`bytes_end`.
    unsafe {
        while BOUNDED || p <= safe_8 {
            let v8 = u64::from_le((p as *const u64).read_unaligned());
            let non = mark_non_digits(v8);
            if non == 0 {
                *i = (*i)
                    .wrapping_mul(100_000_000)
                    .wrapping_add(parse_eight_digits_swar_u64(v8));
                p = p.add(8);
            } else {
                let dc = (non.trailing_zeros() >> 3) as usize;
                if dc > 0 {
                    let tail = parse_eight_digits_swar_u64(v8 << (64 - 8 * dc));
                    let mul10 = *POW10_U64.get_unchecked(dc);
                    *i = (*i).wrapping_mul(mul10).wrapping_add(tail);
                    p = p.add(dc);
                }
                return p;
            }
        }
        while p < bytes_end {
            let d = (*p).wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            *i = (*i).wrapping_mul(10).wrapping_add(u64::from(d));
            p = p.add(1);
        }
        p
    }
}
#[inline(always)]
fn parse_number_ptr_sink<const BOUNDED: bool, const EXACT: bool, S: NumberSink>(
    bytes: &[u8],
    pos: usize,
    sink: S,
) -> Result<S::Out, &'static str> {
    let total_len = bytes.len();
    if EXACT && pos >= total_len {
        return Err("Incomplete number");
    }
    if !BOUNDED && !EXACT && pos + 24 > total_len {
        let mut end = pos + 1;
        while end < total_len && !IS_STRUCTURAL_OR_WS[bytes[end] as usize] {
            end += 1;
        }
        return parse_number_ptr_sink::<false, true, S>(&bytes[pos..end], 0, sink);
    }
    // SAFETY: `BOUNDED` guarantees delimiter + 8 slack bytes; `!BOUNDED && !EXACT` checked `pos + 24 <= total_len`;
    // when `EXACT`, `p < bytes_end` guards every byte read and `safe_8` guards SWAR reads.
    unsafe {
        let (mut i, base, bytes_end) = (0u64, bytes.as_ptr(), bytes.as_ptr().add(total_len));
        let src = base.add(pos);
        let safe_8 = if total_len >= 8 {
            bytes_end.sub(8)
        } else {
            base
        };
        let neg = *src == b'-';
        let mut p = src.add(usize::from(neg));
        if EXACT && p >= bytes_end {
            return Err("Incomplete number");
        }
        let start_digits = p;
        macro_rules! eat_digits_scalar {
            () => {
                while p < bytes_end {
                    let d = (*p).wrapping_sub(b'0');
                    if d > 9 {
                        break;
                    }
                    i = i.wrapping_mul(10).wrapping_add(u64::from(d));
                    p = p.add(1);
                }
            };
        }
        macro_rules! bail_fallback {
            () => {{
                let num_len = p.offset_from(src) as usize;
                return Ok(
                    sink.emit_number(parse_number_fallback_slice(&bytes[pos..pos + num_len])?)
                );
            }};
        }
        if BOUNDED || (p <= safe_8 && p < bytes_end) {
            let mut k = 0usize;
            while (BOUNDED || p < bytes_end) && k < 8 {
                let d = (*p).wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                i = i.wrapping_mul(10).wrapping_add(u64::from(d));
                p = p.add(1);
                k += 1;
            }
            if k == 8 {
                p = scan_digits_swar::<BOUNDED>(p, bytes_end, safe_8, &mut i);
            }
        } else {
            eat_digits_scalar!();
        }
        let int_digits = p.offset_from(start_digits) as usize;
        if int_digits == 0 || (*start_digits == b'0' && int_digits > 1) {
            return Err(if int_digits == 0 {
                "Invalid number"
            } else {
                "Leading zero not allowed"
            });
        }
        let (mut is_float, mut frac_digits) = (false, 0i64);
        if (BOUNDED || p < bytes_end) && *p == b'.' {
            is_float = true;
            p = p.add(1);
            let frac_start = p;
            if !BOUNDED && p > safe_8 {
                eat_digits_scalar!();
            } else {
                p = scan_digits_swar::<BOUNDED>(p, bytes_end, safe_8, &mut i);
            }
            if p == frac_start {
                return Err("Expected digits after decimal point");
            }
            frac_digits = p.offset_from(frac_start) as i64;
            if BOUNDED
                && IS_STRUCTURAL_OR_WS[*p as usize]
                && int_digits + (frac_digits as usize) <= 19
            {
                if i <= (1u64 << 53) {
                    return Ok(sink.emit_f64(apply_sign(
                        (i as f64) / *POW10_F64.get_unchecked(frac_digits as usize),
                        neg,
                    )));
                }
                if let Some(f) = try_eisel_lemire_core(i, -(frac_digits as i32), neg) {
                    return Ok(sink.emit_f64(f));
                }
            }
        }
        if BOUNDED && !is_float && IS_STRUCTURAL_OR_WS[*p as usize] && int_digits < 19 {
            return Ok(sink.emit_i64(signed_i64(i, neg)));
        }
        let (mant_end, mant_digits) = (p, int_digits + frac_digits as usize);
        let (mut exp_val, mut exp_clamped) = (0i64, false);
        if (BOUNDED || p < bytes_end) && (*p == b'e' || *p == b'E') {
            is_float = true;
            p = p.add(1);
            let exp_neg = (BOUNDED || p < bytes_end) && (*p == b'-' || *p == b'+') && {
                let n = *p == b'-';
                p = p.add(1);
                n
            };
            let exp_start = p;
            while BOUNDED || p < bytes_end {
                let d = (*p).wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                if exp_val < 10_000_000 {
                    exp_val = exp_val * 10 + i64::from(d);
                } else {
                    exp_clamped = true;
                }
                p = p.add(1);
            }
            if p == exp_start {
                return Err("Expected digits in exponent");
            }
            if exp_neg {
                exp_val = -exp_val;
            }
        }
        if if EXACT {
            p != bytes_end
        } else {
            (BOUNDED || p < bytes_end) && !IS_STRUCTURAL_OR_WS[*p as usize]
        } {
            return Err("Invalid number");
        }
        if !is_float {
            if int_digits < 19 {
                return Ok(sink.emit_i64(signed_i64(i, neg)));
            }
            if int_digits == 19 {
                if !neg {
                    return Ok(if i <= i64::MAX as u64 {
                        sink.emit_i64(i as i64)
                    } else {
                        sink.emit_u64(i)
                    });
                } else if i <= (i64::MAX as u64) + 1 {
                    return Ok(sink.emit_i64(i.wrapping_neg() as i64));
                }
            } else if int_digits == 20 && !neg && *start_digits == b'1' && i > i64::MAX as u64 {
                return Ok(sink.emit_u64(i));
            }
            bail_fallback!();
        }
        if exp_clamped
            || (mant_digits > 19 && digits_from_first_nonzero(start_digits, mant_end) > 19)
        {
            bail_fallback!();
        }
        let scale = exp_val.saturating_sub(frac_digits);
        if i <= (1u64 << 53) && (-22..=22).contains(&scale) {
            let m = i as f64;
            let f = if scale >= 0 {
                m * *POW10_F64.get_unchecked(scale as usize)
            } else {
                m / *POW10_F64.get_unchecked((-scale) as usize)
            };
            return Ok(sink.emit_f64(apply_sign(f, neg)));
        }
        if i == 0 {
            return Ok(sink.emit_f64(if neg { -0.0 } else { 0.0 }));
        }
        if (SMALLEST_POWER as i64..=LARGEST_POWER as i64).contains(&scale)
            && let Some(f) = try_eisel_lemire_core(i, scale as i32, neg)
        {
            return Ok(sink.emit_f64(f));
        }
        bail_fallback!();
    }
}
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use alloc::{
        format,
        string::{String, ToString},
        vec::Vec,
    };
    #[inline(always)]
    pub(crate) fn parse_number_fast(bytes: &[u8]) -> Result<Number, &'static str> {
        parse_number_ptr_sink::<false, true, _>(bytes, 0, ReturnNumber)
    }
    fn eq_std(s: &str) {
        assert_eq!(
            crate::parse_decimal(s).unwrap().to_bits(),
            s.parse::<f64>().unwrap().to_bits(),
            "{s}"
        );
    }
    #[test]
    fn pow10_bignum_and_division() {
        for (n, &v) in POW10_F64.iter().enumerate() {
            assert_eq!(v, 10u128.pow(n as u32) as f64, "10^{n}");
        }
        for a in [0u128, 1, 7, u64::MAX as u128] {
            for b in [1u128, 3, 10, 1_000_000_007] {
                assert_eq!(
                    BigInt::from_u128(a).mul(&BigInt::from_u128(b)).as_slice(),
                    BigInt::from_u128(a * b).as_slice()
                );
            }
        }
        for (a, b) in [(10u128, 5u128), (1000, 8), (7, 7), (1, 3)] {
            let (q, rem_nz) = BigInt::from_u128(a).divmod(&BigInt::from_u128(b));
            let qt = q
                .as_slice()
                .iter()
                .rev()
                .fold(0u128, |acc, &l| (acc << 32) | l as u128);
            assert_eq!((qt, rem_nz), (a / b, a % b != 0));
        }
    }
    #[test]
    fn scaling_extremes_and_truncated_ties() {
        #[rustfmt::skip]
        const CASES: &[&str] = &[
            "1", "0", "-0", "3.14159", "1e23", "1e22", "1e-22", "1e-23", "1.5e300", "1e-300",
            "2.2250738585072014e-308", "5e-324", "9.999999999999999e22", "1.7976931348623157e308", "4.9e-324",
        ];
        for s in CASES {
            eq_std(s);
        }
        assert_eq!(
            (
                scale_decimal(1, 308, false),
                scale_decimal(1, -324, false),
                scale_decimal(5, -324, false)
            ),
            (1e308, 0.0, 5e-324)
        );
        assert!(scale_decimal(1, 309, false).is_infinite());
        let mut odd = (1u128 << 53) + 1;
        while !odd.is_multiple_of(25) {
            odd += 2;
        }
        let mut p = odd.to_string();
        for _ in 0..77 {
            let (mut d, mut c, mut out) = (
                p.bytes().map(|b| b - b'0').collect::<Vec<_>>(),
                0u8,
                String::new(),
            );
            for x in d.iter_mut().rev() {
                let v = *x * 2 + c;
                (*x, c) = (v % 10, v / 10);
            }
            if c > 0 {
                out.push((b'0' + c) as char);
            }
            out.extend(d.into_iter().map(|x| (b'0' + x) as char));
            p = out;
        }
        assert!(p.len() == 40 && p.ends_with("00"));
        eq_std(&p);
        eq_std(&format!("{}1", &p[..p.len() - 1]));
    }
    #[test]
    fn agrees_with_std_over_a_wide_sweep() {
        let (mut state, mut checked) = (0x243F_6A88_85A3_08D3u64, 0u64);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let gen_mant = |next: &mut dyn FnMut() -> u64| -> u128 {
            (1..1 + (next() % 25) as usize).fold(u128::from(1 + (next() % 9) as u8), |m, _| {
                m * 10 + u128::from((next() % 10) as u8)
            })
        };
        for _ in 0..6_000 {
            let mant = gen_mant(&mut next);
            let mut exp = (next() % 640) as i64 - 320;
            if next() % 2 == 0 {
                exp = -exp;
            }
            let text = format!("{mant}e{exp}");
            for s in [text.clone(), format!("-{text}")] {
                eq_std(&s);
                checked += 1;
            }
        }
        for _ in 0..3_000 {
            eq_std(&format!(
                "{}.{}",
                gen_mant(&mut next),
                10u128.pow(1 + (next() % 25) as u32)
            ));
            checked += 1;
        }
        assert!(checked >= 15_000);
    }
    #[test]
    fn fast_and_ptr_parsers_match_std_and_edge_cases() {
        #[rustfmt::skip]
        const INTS: &[(&str, Number)] = &[
            ("0", Number::I64(0)), ("-0", Number::I64(0)), ("42", Number::I64(42)), ("-42", Number::I64(-42)),
            ("9223372036854775807", Number::I64(i64::MAX)), ("-9223372036854775808", Number::I64(i64::MIN)),
            ("9223372036854775808", Number::U64(9_223_372_036_854_775_808)), ("18446744073709551615", Number::U64(u64::MAX)),
            ("123456789012345678", Number::I64(123_456_789_012_345_678)),
            ("18446744073709551616", Number::F64(18_446_744_073_709_551_616.0)),
            ("-9223372036854775809", Number::F64(-9_223_372_036_854_775_809.0)),
        ];
        for (s, w) in INTS {
            assert_eq!(parse_number_fast(s.as_bytes()).unwrap(), *w, "{s}");
        }
        #[rustfmt::skip]
        const FLOATS: &[&str] = &[
            "0.0", "-0.0", "0.000000000123456789", "1.5", "-3.141592653589793",
            "2.2250738585072013e-308", "2.2250738585072014e-308", "5e-324", "2.47e-324", "1e-324",
            "1.7976931348623157e308", "7.2057594037927933e+16", "123456789.123456789e10", "0e99999999", "-0.0e99999999",
        ];
        for s in FLOATS {
            assert_eq!(
                parse_number_fast(s.as_bytes()).unwrap().as_f64().to_bits(),
                s.parse::<f64>().unwrap().to_bits(),
                "{s}"
            );
        }
        for bad in [
            "", "-", "01", "-01", "1.", ".1", "1e", "1e+", "1a", "1e400", "-1e400",
        ] {
            assert!(parse_number_fast(bad.as_bytes()).is_err(), "{bad}");
        }
        #[rustfmt::skip]
        const NUMS: &[&str] = &[
            "0", "-0", "42", "-9223372036854775808", "9223372036854775807", "9223372036854775808",
            "18446744073709551615", "18446744073709551616", "-9223372036854775809", "12345678901234567",
            "-73.63529100000001", "45.49850100000001", "0.0000000000000000000123456789",
            "3.1415926535897932384626433832795", "1e-324", "5e-324", "1.7976931348623157e308", "-0.0e99999999", "1e-400",
        ];
        let (mut buf, mut offsets) = (b"[".to_vec(), Vec::new());
        for (idx, s) in NUMS.iter().enumerate() {
            if idx > 0 {
                buf.push(b',');
            }
            offsets.push((buf.len(), *s));
            buf.extend_from_slice(s.as_bytes());
        }
        buf.extend_from_slice(b"]                                        ");
        for &(pos, s) in &offsets {
            assert_eq!(
                parse_number_ptr(&buf, pos).unwrap(),
                parse_number_fast(s.as_bytes()).unwrap()
            );
        }
        for s in NUMS {
            for pad in ["", ",", "]", "   "] {
                assert_eq!(
                    parse_number_ptr(format!("{s}{pad}").as_bytes(), 0).unwrap(),
                    parse_number_fast(s.as_bytes()).unwrap()
                );
            }
        }
        for bad in ["123abc", "1.2.3", "01,", "-,", "1e400,", "1e+,"] {
            assert!(
                parse_number_ptr(format!("{bad}                         ").as_bytes(), 0).is_err(),
                "{bad}"
            );
        }
        assert_eq!(parse_number_ptr(b"1e-10000000 ", 0).unwrap().as_f64(), 0.0);
        assert_eq!(
            parse_number_ptr(b"-0e10000000 ", 0)
                .unwrap()
                .as_f64()
                .to_bits(),
            (-0.0f64).to_bits()
        );
        assert!(parse_number_ptr(b"1e10000000 ", 0).is_err());
    }
}
