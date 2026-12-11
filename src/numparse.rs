// SPDX-License-Identifier: Apache-2.0

//! Correctly-rounded decimal-to-`f64`, without `std`.
//!
//! `f64::from_str` is std-only and `powi` with it, so a `no_std` build has no
//! correctly-rounded way to scale a mantissa by a power of ten. The
//! workaround used before here was repeated squaring, which is correct to
//! about a ULP for ordinary input and visibly wrong at the extremes:
//! `10^309` is not representable, so `1e308` came out as
//! 10000000000000006e290.
//!
//! This does it exactly instead. A decimal is a rational, `mant / 10^k`
//! for integer `mant` and `k`, so both sides are computed as integers and
//! rounded once, at the end. That is the only place a rounding decision can
//! be made, and it is the same decision the correctly-rounded parsers make.
//!
//! Limbs are little-endian base-2^32; the sizes here are small enough that
//! schoolbook algorithms are the right ones. A numerator is at most
//! `mant << SHIFT` bits and a denominator at most `10^400`, so nothing is
//! ever more than about 44 limbs.
//!
//! The fast path is Clinger's: when the mantissa is exact in `f64` and
//! `10^k` is too — `k <= 22`, which is where `10^22 = 5^22 * 2^22` still
//! fits 53 bits — one multiply or divide is already correctly rounded, and
//! almost every real JSON number takes it.

use alloc::vec::Vec;

/// Guard bits carried into the quotient before it is rounded.
///
/// The result's own binary exponent can be as low as -1074, so the quotient
/// needs at least `53 + 1074` bits before the bits that decide the rounding
/// are meaningful. 1200 leaves margin without cost: the bignum is a fixed
/// handful of limbs either way.
const SHIFT: usize = 1200;

/// Exponents past this cannot produce a finite `f64`, in either direction,
/// so they are clamped rather than carried into a hundred-limb denominator.
const MAX_SCALE: i32 = 400;

// --- bignum primitives, little-endian base-2^32 -----------------------------

fn trim(v: &mut Vec<u32>) {
    while v.len() > 1 && *v.last().unwrap() == 0 {
        v.pop();
    }
    if v.is_empty() {
        v.push(0);
    }
}

fn bit_len(v: &[u32]) -> usize {
    for (i, limb) in v.iter().enumerate().rev() {
        if *limb != 0 {
            return i * 32 + (32 - limb.leading_zeros() as usize);
        }
    }
    0
}

fn from_u128(mut v: u128) -> Vec<u32> {
    let mut out = Vec::with_capacity(4);
    while v > 0 {
        out.push((v & 0xFFFF_FFFF) as u32);
        v >>= 32;
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

/// `out = a * m`, reusing `out`'s allocation.
fn mul_small_into(a: &[u32], m: u32, out: &mut Vec<u32>) {
    out.clear();
    out.reserve(a.len() + 1);
    let mut carry: u64 = 0;
    for &limb in a {
        let p = limb as u64 * m as u64 + carry;
        out.push((p & 0xFFFF_FFFF) as u32);
        carry = p >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
}

/// `a *= m` in place.
fn mul_small_in_place(a: &mut Vec<u32>, m: u32) {
    let mut carry: u64 = 0;
    for limb in a.iter_mut() {
        let p = *limb as u64 * m as u64 + carry;
        *limb = (p & 0xFFFF_FFFF) as u32;
        carry = p >> 32;
    }
    if carry != 0 {
        a.push(carry as u32);
    }
}

fn mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = vec![0u32; a.len() + b.len()];
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        let mut carry: u64 = 0;
        for (j, &bj) in b.iter().enumerate() {
            let p = out[i + j] as u64 + ai as u64 * bj as u64 + carry;
            out[i + j] = (p & 0xFFFF_FFFF) as u32;
            carry = p >> 32;
        }
        let mut k = i + b.len();
        while carry != 0 {
            let p = out[k] as u64 + carry;
            out[k] = (p & 0xFFFF_FFFF) as u32;
            carry = p >> 32;
            k += 1;
        }
    }
    trim(&mut out);
    out
}

/// `a << bits`.
fn shl(a: &[u32], bits: usize) -> Vec<u32> {
    let limbs = bits / 32;
    let rem = bits % 32;
    let mut out = vec![0u32; limbs];
    if rem == 0 {
        out.extend_from_slice(a);
    } else {
        let mut carry = 0u32;
        for &limb in a {
            out.push((limb << rem) | carry);
            carry = limb >> (32 - rem);
        }
        if carry != 0 {
            out.push(carry);
        }
    }
    trim(&mut out);
    out
}

const POW10_U32: [u32; 10] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
];

/// `10^k`, exact, for `k <= MAX_SCALE`.
fn pow10(mut k: u32) -> Vec<u32> {
    let mut v = vec![1u32];
    while k >= 9 {
        mul_small_in_place(&mut v, 1_000_000_000);
        k -= 9;
    }
    if k > 0 {
        mul_small_in_place(&mut v, POW10_U32[k as usize]);
    }
    v
}

fn cmp(a: &[u32], b: &[u32]) -> core::cmp::Ordering {
    use core::cmp::Ordering;
    let la = {
        let mut n = a.len();
        while n > 0 && a[n - 1] == 0 {
            n -= 1;
        }
        n
    };
    let lb = {
        let mut n = b.len();
        while n > 0 && b[n - 1] == 0 {
            n -= 1;
        }
        n
    };
    if la != lb {
        return la.cmp(&lb);
    }
    for i in (0..la).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

/// `a - b`, assuming `a >= b`.
fn sub_in_place(a: &mut Vec<u32>, b: &[u32]) {
    let mut borrow: i64 = 0;
    for i in 0..a.len() {
        let bi = if i < b.len() { b[i] as i64 } else { 0 };
        let d = a[i] as i64 - bi - borrow;
        if d < 0 {
            a[i] = (d + (1i64 << 32)) as u32;
            borrow = 1;
        } else {
            a[i] = d as u32;
            borrow = 0;
        }
    }
    trim(a);
}

/// `rem = rem * 2^32 + limb`, keeping `rem < d` so it never grows unbounded.
fn shl32_add(rem: &mut Vec<u32>, limb: u32) {
    // rem = rem * 2^32 + limb, so the incoming digit lands at the BOTTOM.
    // The caller reduces it afterwards, once the digit is known; reducing it
    // here instead would corrupt the very value the search reads.
    rem.insert(0, limb);
}

/// Long division, digit at a time, each digit found by binary search.
///
/// `divisor` here is a power of ten, so the quotient is at most one limb
/// longer than `rem` could suggest and this is comfortably fast for the
/// 44-limb sizes above. The binary search is 32 steps of a limb multiply;
/// Knuth's algorithm would be quicker and is not worth the correctness risk
/// for a parser that sees a handful of floats per document.
fn divmod(dividend: &[u32], divisor: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut quotient = vec![0u32; dividend.len()];
    let mut rem: Vec<u32> = vec![0];
    let mut trial = Vec::with_capacity(divisor.len() + 1);
    for i in (0..dividend.len()).rev() {
        shl32_add(&mut rem, dividend[i]);
        let (mut lo, mut hi): (u64, u64) = (0, 0xFFFF_FFFF);
        // Invariant: lo*b <= rem < (hi+1)*b. Start hi at the max digit.
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            mul_small_into(divisor, mid as u32, &mut trial);
            if cmp(&trial, &rem) != core::cmp::Ordering::Greater {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        quotient[i] = lo as u32;
        mul_small_into(divisor, lo as u32, &mut trial);
        sub_in_place(&mut rem, &trial);
    }
    trim(&mut quotient);
    trim(&mut rem);
    (quotient, rem)
}

// --- rounding ---------------------------------------------------------------

/// Round `value = n * 2^shift` to the nearest `f64`, ties to even.
///
/// `sticky` says whether bits below `n` were dropped and were nonzero. The
/// whole point of carrying an exact integer here is that this is the only
/// rounding the result ever sees.
fn round_to_f64(n: &[u32], shift: i32, sticky: bool) -> f64 {
    let bits = bit_len(n);
    if bits == 0 {
        return 0.0;
    }
    // Exponent of the leading bit, in the value's own terms.
    let exp = bits as i64 - 1 + shift as i64;
    if exp > 1023 {
        return f64::INFINITY;
    }

    // How many bits of significand survive. A normal number keeps 53. Below
    // 2^-1022 the leading bits stop counting -- they are the implicit bit
    // that a subnormal does not have -- so the budget shrinks with the
    // exponent: `room` is where the leading bit sits above 2^-1074, and the
    // bit itself is part of the budget, hence the +1.
    let subnormal = exp < -1022;

    let keep: usize = if subnormal {
        // A subnormal's grid is 2^-1074 and its fraction field is 52 bits,
        // so the budget runs from "the whole value is below the grid" (0) to
        // "52 bits above the grid". It must be allowed to reach zero: a value
        // under half of 2^-1074 rounds to zero, and forcing one kept bit here
        // turned 1e-324 into the smallest subnormal.
        (exp + 1075).clamp(0, 52) as usize
    } else {
        53
    };

    // With nothing kept the value is below the subnormal grid, and the
    // rounding question is not "half an ULP" but "is it at least half of the
    // smallest subnormal". The leading bit sits exactly there when
    // exp + 1074 == -1; below that the answer is zero regardless, and at
    // exactly half with nothing underneath it is a tie, which goes to zero
    // because zero is even. Without this the general path read the leading
    // bit as a half-ULP marker and rounded 1e-324 up to 5e-324.
    if keep == 0 {
        let up = exp + 1074 == -1 && (any_below(n, bits - 1) || sticky);
        return f64::from_bits(up as u64);
    }

    let drop = bits.saturating_sub(keep);
    let mut m = top_bits(n, bits, keep);

    if drop > 0 {
        // Round to nearest, ties to even, using the bit below the kept ones
        // and whether anything at all lives under it.
        let half = bit_at(n, drop - 1);
        let low_set = any_below(n, drop - 1) || sticky;
        if half && (low_set || (m & 1 == 1)) {
            m += 1;
        }
    }

    if subnormal {
        // `m` is already the fraction field: it counts units of 2^-1074.
        // A carry out to 2^52 needs no special case -- that encoding IS the
        // smallest normal.
        return f64::from_bits(m);
    }

    if m >= (1u64 << 53) {
        // Rounding 1.111... up carried into the next binade.
        m >>= 1;
        if exp + 1 > 1023 {
            return f64::INFINITY;
        }
        return f64::from_bits((((exp + 1 + 1023) as u64) << 52) | (m & 0x000F_FFFF_FFFF_FFFF));
    }
    f64::from_bits((((exp + 1023) as u64) << 52) | (m & 0x000F_FFFF_FFFF_FFFF))
}

/// The `keep` most significant bits of a `bits`-bit integer, as a u64.
fn top_bits(n: &[u32], bits: usize, keep: usize) -> u64 {
    let mut m = 0u64;
    for i in (bits - keep..bits).rev() {
        m = (m << 1) | bit_at(n, i) as u64;
    }
    m
}

/// Bit `i`, counting from the least significant.
fn bit_at(n: &[u32], i: usize) -> bool {
    let limb = n.get(i / 32).copied().unwrap_or(0);
    (limb >> (i % 32)) & 1 == 1
}

/// Whether any bit strictly below index `below` is set.
fn any_below(n: &[u32], below: usize) -> bool {
    let full = below / 32;
    if n[..full.min(n.len())].iter().any(|l| *l != 0) {
        return true;
    }
    let rem = below % 32;
    rem > 0 && full < n.len() && n[full] & ((1u32 << rem) - 1) != 0
}

/// The digits of a decimal number, as they are read.
///
/// A `u64` holds 19 decimal digits and a `u128` holds 39, so the number a
/// JSON document usually carries never leaves the narrow accumulator. The
/// overflow check is a *counter*: the 128-bit division per digit that this
/// replaced was the parser's whole cost, and the parser is on the path of
/// every number in the document.
///
/// Past what the accumulator holds, a digit is refused: the caller drops it
/// and the scale absorbs it.
pub(crate) struct Mantissa {
    /// The digits, while there are fewer than 19 of them.
    narrow: u64,
    /// The digits, once there are 19 or more.
    wide: u128,
    /// How many digits the accumulator holds.
    digits: u32,
    /// Whether a refused digit was nonzero. The truncated mantissa alone
    /// cannot tell a value that lands exactly on a rounding tie from one
    /// that is past it: a 39-digit midpoint with `+1` truncated back onto
    /// the tie rounded to even, where the standard parser rounds up.
    dropped_nonzero: bool,
}

impl Mantissa {
    /// An empty accumulator.
    pub(crate) fn new() -> Self {
        Self {
            narrow: 0,
            wide: 0,
            digits: 0,
            dropped_nonzero: false,
        }
    }

    /// Add one digit. `false` means the digit did not fit.
    pub(crate) fn push(&mut self, d: u8) -> bool {
        if self.digits < 19 {
            // 19 digits fit in a `u64` exactly: 10^19 - 1 < u64::MAX.
            self.narrow = self.narrow * 10 + u64::from(d);
            self.digits += 1;
            true
        } else if self.digits == 19 {
            // The 20th digit moves the accumulator to the wide one.
            self.wide = u128::from(self.narrow) * 10 + u128::from(d);
            self.digits += 1;
            true
        } else if self.digits < 38 {
            // 38 digits fit in a `u128` exactly: 10^38 - 1 < u128::MAX.
            self.wide = self.wide * 10 + u128::from(d);
            self.digits += 1;
            true
        } else if self.wide <= (u128::MAX - u128::from(d)) / 10 {
            self.wide = self.wide * 10 + u128::from(d);
            self.digits += 1;
            true
        } else {
            if d != 0 {
                self.dropped_nonzero = true;
            }
            false
        }
    }

    /// The digits, as the integer they spell.
    pub(crate) fn value(&self) -> u128 {
        if self.digits <= 19 {
            u128::from(self.narrow)
        } else {
            self.wide
        }
    }

    /// Whether any refused digit was nonzero — the value is strictly
    /// greater than the one [`Mantissa::value`] spells.
    pub(crate) fn dropped_nonzero(&self) -> bool {
        self.dropped_nonzero
    }
}

/// `mant * 10^scale`, correctly rounded.
///
/// `sticky` says the true value is strictly greater than `mant * 10^scale`
/// by something under the last digit's place — digits the mantissa refused.
/// It only matters at an exact tie, and there it is the difference between
/// rounding to even and rounding up.
pub fn scale_decimal(mant: u128, scale: i32, sticky: bool) -> f64 {
    let scale = scale.clamp(-MAX_SCALE, MAX_SCALE);

    // Clinger's fast path: both operands exact in f64 means the single
    // operation rounds once, which is all a correctly-rounded result needs.
    if mant != 0 && mant <= (1u128 << 53) && scale.unsigned_abs() <= 22 {
        let m = mant as f64;
        return if scale >= 0 {
            m * exact_pow10(scale as u32)
        } else {
            m / exact_pow10((-scale) as u32)
        };
    }

    let base = from_u128(mant);
    if scale >= 0 {
        round_to_f64(&mul(&base, &pow10(scale as u32)), 0, sticky)
    } else {
        let k = (-scale) as u32;
        let (q, r) = divmod(&shl(&base, SHIFT), &pow10(k));
        round_to_f64(&q, -(SHIFT as i32), r != [0] || sticky)
    }
}

/// `10^n` for `n <= 22`, which is exact in `f64`.
#[inline]
fn exact_pow10(n: u32) -> f64 {
    const T: [f64; 23] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    ];
    T[n as usize]
}

// --- Eisel-Lemire + SWAR fast number parser --------------------------------

/// Eisel-Lemire decimal-to-`f64` for up to 19-digit mantissas (`no_std`, zero alloc).
///
/// Returns `None` on out-of-range exponents (overflow to infinity, or `< -342`)
/// so the caller can fall back to `scale_decimal` / `parse_decimal`.
#[inline]
pub(crate) fn try_eisel_lemire(mant: u64, power: i32, negative: bool) -> Option<f64> {
    if mant == 0 {
        return Some(if negative { -0.0 } else { 0.0 });
    }
    // Clinger fast path: both operands exact in f64 -> single hardware op.
    if mant <= 9_007_199_254_740_991 && (-22..=22).contains(&power) {
        let mut d = mant as f64;
        if power < 0 {
            d /= exact_pow10((-power) as u32);
        } else {
            d *= exact_pow10(power as u32);
        }
        return Some(if negative { -d } else { d });
    }
    if !(crate::pow5_table::SMALLEST_POWER..=crate::pow5_table::LARGEST_POWER).contains(&power) {
        return None;
    }
    try_eisel_lemire_core(mant, power, negative)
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
    let exp_bits: u64 = if mantissa < (1u64 << 52) { 0 } else { 1 };
    let bits = (mantissa & !(1u64 << 52)) | (exp_bits << 52) | (u64::from(negative) << 63);
    f64::from_bits(bits)
}

#[cold]
#[inline(never)]
fn try_eisel_lemire_core_cold(mant: u64, power: i32, negative: bool) -> Option<f64> {
    try_eisel_lemire_core(mant, power, negative)
}

#[inline(always)]
fn try_eisel_lemire_core(mant: u64, power: i32, negative: bool) -> Option<f64> {
    let mut lz = mant.leading_zeros() as i64;
    let i = mant << lz;
    let exponent: i64 = (((152_170i64 + 65_536i64) * i64::from(power)) >> 16) + 1024 + 63;

    let idx = (power - crate::pow5_table::SMALLEST_POWER) as usize;
    // SAFETY: all callers validate `SMALLEST_POWER <= power <= LARGEST_POWER`.
    let p5_hi = unsafe { crate::pow5_table::POW5_TABLE.get_unchecked(idx).0 };

    let prod1 = u128::from(i) * u128::from(p5_hi);
    let mut upper = (prod1 >> 64) as u64;
    let mut lower = prod1 as u64;

    if (upper & 0x1FF) == 0x1FF {
        // SAFETY: same `idx` within `POW5_TABLE`.
        let p5_lo = unsafe { crate::pow5_table::POW5_TABLE.get_unchecked(idx).1 };
        let prod2 = u128::from(i) * u128::from(p5_lo);
        let prod2_hi = (prod2 >> 64) as u64;
        let (new_lo, carry) = lower.overflowing_add(prod2_hi);
        lower = new_lo;
        if carry {
            upper = upper.wrapping_add(1);
        }
    }

    let upperbit = upper >> 63;
    let mut mantissa = upper >> (upperbit + 9);

    // Half-way tie guard for round-to-even; done before the subnormal check so
    // `upper`, `lower`, `upperbit`, and `power` die early (`power` >= -4 is never subnormal).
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
    let bits =
        (mantissa & !(1u64 << 52)) | ((real_exponent as u64) << 52) | (u64::from(negative) << 63);
    Some(f64::from_bits(bits))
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

const POW10_U64: [u64; 9] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
];

const fn build_struct_or_ws_table() -> [bool; 256] {
    let mut t = [false; 256];
    t[b' ' as usize] = true;
    t[b'\t' as usize] = true;
    t[b'\n' as usize] = true;
    t[b'\r' as usize] = true;
    t[b',' as usize] = true;
    t[b':' as usize] = true;
    t[b'[' as usize] = true;
    t[b']' as usize] = true;
    t[b'{' as usize] = true;
    t[b'}' as usize] = true;
    t
}

/// JSON structural or whitespace delimiter bytes allowed after a number.
pub(crate) const IS_STRUCTURAL_OR_WS: [bool; 256] = build_struct_or_ws_table();

#[inline(always)]
fn is_eight_digits(bytes: &[u8]) -> bool {
    let val = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    ((val & 0xF0F0_F0F0_F0F0_F0F0)
        | (((val.wrapping_add(0x0606_0606_0606_0606)) & 0xF0F0_F0F0_F0F0_F0F0) >> 4))
        == 0x3333_3333_3333_3333
}

#[inline(always)]
fn parse_eight_digits_swar(bytes: &[u8]) -> u64 {
    let val = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    parse_eight_digits_swar_u64(val)
}

#[cold]
#[inline(never)]
fn parse_number_fallback_slice(slice: &[u8]) -> Result<crate::value::Number, &'static str> {
    use crate::value::Number;
    // SAFETY: digits/exponent syntax was verified before calling the fallback.
    let s = unsafe { core::str::from_utf8_unchecked(slice) };
    let f: f64 = crate::NoStdFloat::parse(s).map_err(|_| "Invalid number format")?;
    if !f.is_finite() {
        return Err("Number out of range");
    }
    Ok(Number::F64(f))
}

#[inline]
unsafe fn digits_from_first_nonzero(start: *const u8, end: *const u8) -> usize {
    let mut p = start;
    // SAFETY: `start <= end` inside valid buffer.
    unsafe {
        while p < end && (*p == b'0' || *p == b'.') {
            p = p.add(1);
        }
        let mut count = 0usize;
        while p < end {
            if *p != b'.' {
                count += 1;
            }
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
    unsafe fn emit_number(self, num: crate::value::Number) -> Self::Out {
        use crate::value::Number;
        match num {
            Number::I64(v) => unsafe { self.emit_i64(v) },
            Number::U64(v) => unsafe { self.emit_u64(v) },
            Number::F64(v) => unsafe { self.emit_f64(v) },
        }
    }
}

struct ReturnNumber;

impl NumberSink for ReturnNumber {
    type Out = crate::value::Number;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> Self::Out {
        crate::value::Number::I64(v)
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> Self::Out {
        crate::value::Number::U64(v)
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> Self::Out {
        crate::value::Number::F64(v)
    }
}

struct TapeWordSink {
    wp: *mut u64,
}

impl NumberSink for TapeWordSink {
    type Out = *mut u64;
    #[inline(always)]
    unsafe fn emit_i64(self, v: i64) -> *mut u64 {
        // SAFETY: caller guarantees `self.wp` has space for at least 2 words.
        unsafe {
            if ((v << 4) >> 4) == v {
                self.wp
                    .write((3u64 << 60) | ((v as u64) & ((1u64 << 60) - 1)));
                self.wp.add(1)
            } else {
                self.wp.write(8u64 << 60);
                self.wp.add(1).write(v as u64);
                self.wp.add(2)
            }
        }
    }
    #[inline(always)]
    unsafe fn emit_u64(self, v: u64) -> *mut u64 {
        // SAFETY: caller guarantees `self.wp` has space for at least 2 words.
        unsafe {
            if v <= ((1u64 << 59) - 1) {
                self.wp.write((3u64 << 60) | v);
                self.wp.add(1)
            } else if v <= i64::MAX as u64 {
                self.wp.write(8u64 << 60);
                self.wp.add(1).write(v);
                self.wp.add(2)
            } else {
                self.wp.write(9u64 << 60);
                self.wp.add(1).write(v);
                self.wp.add(2)
            }
        }
    }
    #[inline(always)]
    unsafe fn emit_f64(self, v: f64) -> *mut u64 {
        // SAFETY: caller guarantees `self.wp` has space for at least 2 words.
        unsafe {
            self.wp.write(10u64 << 60);
            self.wp.add(1).write(v.to_bits());
            self.wp.add(2)
        }
    }
}

/// Single-pass pointer-based SWAR number parser directly over `bytes[pos..]`.
#[inline(always)]
pub(crate) fn parse_number_ptr(
    bytes: &[u8],
    pos: usize,
) -> Result<crate::value::Number, &'static str> {
    parse_number_ptr_sink::<false, _>(bytes, pos, ReturnNumber)
}

/// Bounded pointer-based SWAR number parser when a delimiter lies at or before
/// `end_bound` and `end_bound + 8 <= bytes.len()`.
#[inline]
pub(crate) fn parse_number_ptr_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
) -> Result<crate::value::Number, &'static str> {
    if end_bound + 8 <= bytes.len() {
        parse_number_ptr_sink::<true, _>(bytes, pos, ReturnNumber)
    } else {
        parse_number_ptr(bytes, pos)
    }
}

/// Bounded pointer-based SWAR number parser emitting directly into packed 8-byte tape words.
///
/// When `end_bound + 8 <= bytes.len()`, Stage 1 guarantees a non-digit terminator
/// at or before `end_bound` with at least 8 readable bytes following, eliminating
/// per-digit and per-chunk EOF bounds checks in the hot loop.
///
/// # Safety
///
/// Caller must ensure `wp` has at least 2 writable `u64` slots and `pos < end_bound <= bytes.len()`.
#[cold]
#[inline(never)]
unsafe fn parse_number_into_tape_unbounded(
    bytes: &[u8],
    pos: usize,
    wp: *mut u64,
) -> Result<*mut u64, &'static str> {
    parse_number_ptr_sink::<false, _>(bytes, pos, TapeWordSink { wp })
}

#[inline(always)]
pub(crate) unsafe fn parse_number_into_tape_bounded(
    bytes: &[u8],
    pos: usize,
    end_bound: usize,
    wp: *mut u64,
) -> Result<*mut u64, &'static str> {
    if end_bound + 8 <= bytes.len() {
        parse_number_ptr_sink::<true, _>(bytes, pos, TapeWordSink { wp })
    } else {
        // SAFETY: caller upholds `wp` capacity and `pos < end_bound <= bytes.len()`.
        unsafe { parse_number_into_tape_unbounded(bytes, pos, wp) }
    }
}

#[inline(always)]
fn parse_number_ptr_sink<const BOUNDED: bool, S: NumberSink>(
    bytes: &[u8],
    pos: usize,
    sink: S,
) -> Result<S::Out, &'static str> {
    let total_len = bytes.len();
    if !BOUNDED && pos + 24 > total_len {
        let mut end = pos + 1;
        while end < total_len && !IS_STRUCTURAL_OR_WS[bytes[end] as usize] {
            end += 1;
        }
        let num = parse_number_fast(&bytes[pos..end])?;
        return Ok(unsafe { sink.emit_number(num) });
    }

    // SAFETY: when `BOUNDED`, `end_bound + 8 <= total_len` and a delimiter exists at or
    // before `end_bound`; when `!BOUNDED`, `pos + 24 <= total_len` and every read is
    // guarded by `bytes_end` / `safe_8`.
    unsafe {
        let base = bytes.as_ptr();
        let src = base.add(pos);
        let bytes_end = base.add(total_len);
        let safe_8 = bytes_end.sub(8);

        let neg = *src == b'-';
        let mut p = src.add(usize::from(neg));
        let start_digits = p;

        let mut i: u64 = 0;
        while BOUNDED || p < bytes_end {
            let d = (*p).wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            i = i.wrapping_mul(10).wrapping_add(u64::from(d));
            p = p.add(1);
        }

        let int_digits = p.offset_from(start_digits) as usize;
        if int_digits == 0 || (*start_digits == b'0' && int_digits > 1) {
            return Err(if int_digits == 0 {
                "Invalid number"
            } else {
                "Leading zero not allowed"
            });
        }

        let mut is_float = false;
        let mut frac_digits: i64 = 0;

        if (BOUNDED || p < bytes_end) && *p == b'.' {
            is_float = true;
            p = p.add(1);
            let frac_start = p;
            if BOUNDED {
                loop {
                    let v8 = u64::from_le((p as *const u64).read_unaligned());
                    let non = mark_non_digits(v8);
                    if non == 0 {
                        i = i
                            .wrapping_mul(100_000_000)
                            .wrapping_add(parse_eight_digits_swar_u64(v8));
                        p = p.add(8);
                    } else {
                        let dc = (non.trailing_zeros() >> 3) as usize;
                        if dc > 0 {
                            let tail = parse_eight_digits_swar_u64(v8 << (64 - 8 * dc));
                            // SAFETY: `dc` is in `1..=7`.
                            let mul10 = *POW10_U64.get_unchecked(dc);
                            i = i.wrapping_mul(mul10).wrapping_add(tail);
                            p = p.add(dc);
                        }
                        break;
                    }
                }
                if p == frac_start {
                    return Err("Expected digits after decimal point");
                }
                frac_digits = p.offset_from(frac_start) as i64;
                if IS_STRUCTURAL_OR_WS[*p as usize] && int_digits + (frac_digits as usize) <= 19 {
                    if i <= (1u64 << 53) {
                        // SAFETY: `int_digits >= 1` and `frac_digits <= 18 < FAST_POW10.len()`.
                        let f = (i as f64) / *FAST_POW10.get_unchecked(frac_digits as usize);
                        return Ok(
                            sink.emit_f64(f64::from_bits(f.to_bits() ^ (u64::from(neg) << 63)))
                        );
                    }
                    if let Some(f) = try_eisel_lemire_core(i, -(frac_digits as i32), neg) {
                        return Ok(sink.emit_f64(f));
                    }
                }
            } else {
                'frac: {
                    while p <= safe_8 {
                        let v8 = u64::from_le((p as *const u64).read_unaligned());
                        let non = mark_non_digits(v8);
                        if non == 0 {
                            i = i
                                .wrapping_mul(100_000_000)
                                .wrapping_add(parse_eight_digits_swar_u64(v8));
                            p = p.add(8);
                        } else {
                            let dc = (non.trailing_zeros() >> 3) as usize;
                            if dc > 0 {
                                let tail = parse_eight_digits_swar_u64(v8 << (64 - 8 * dc));
                                // SAFETY: `dc` is in `1..=7`.
                                let mul10 = *POW10_U64.get_unchecked(dc);
                                i = i.wrapping_mul(mul10).wrapping_add(tail);
                                p = p.add(dc);
                            }
                            break 'frac;
                        }
                    }
                    while p < bytes_end {
                        let d = (*p).wrapping_sub(b'0');
                        if d > 9 {
                            break;
                        }
                        i = i.wrapping_mul(10).wrapping_add(u64::from(d));
                        p = p.add(1);
                    }
                }
                if p == frac_start {
                    return Err("Expected digits after decimal point");
                }
                frac_digits = p.offset_from(frac_start) as i64;
            }
        }

        if BOUNDED && !is_float && IS_STRUCTURAL_OR_WS[*p as usize] && int_digits < 19 {
            let signed = if neg {
                (i as i64).wrapping_neg()
            } else {
                i as i64
            };
            return Ok(sink.emit_i64(signed));
        }

        let mant_end = p;
        let mant_digits = int_digits + frac_digits as usize;

        let mut exp_val: i64 = 0;
        let mut exp_clamped = false;
        if (BOUNDED || p < bytes_end) && (*p == b'e' || *p == b'E') {
            is_float = true;
            p = p.add(1);
            let exp_neg = if (BOUNDED || p < bytes_end) && (*p == b'-' || *p == b'+') {
                let n = *p == b'-';
                p = p.add(1);
                n
            } else {
                false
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

        if (BOUNDED || p < bytes_end) && !IS_STRUCTURAL_OR_WS[*p as usize] {
            return Err("Invalid number");
        }

        if !is_float {
            if int_digits < 19 {
                let signed = if neg {
                    (i as i64).wrapping_neg()
                } else {
                    i as i64
                };
                return Ok(sink.emit_i64(signed));
            }
            if int_digits == 19 {
                if !neg {
                    if i <= i64::MAX as u64 {
                        return Ok(sink.emit_i64(i as i64));
                    }
                    return Ok(sink.emit_u64(i));
                } else if i <= (i64::MAX as u64) + 1 {
                    return Ok(sink.emit_i64(i.wrapping_neg() as i64));
                }
            } else if int_digits == 20 && !neg && *start_digits == b'1' && i > i64::MAX as u64 {
                return Ok(sink.emit_u64(i));
            }
            let num_len = p.offset_from(src) as usize;
            let num = parse_number_fallback_slice(&bytes[pos..pos + num_len])?;
            return Ok(sink.emit_number(num));
        }

        if exp_clamped
            || (mant_digits > 19 && digits_from_first_nonzero(start_digits, mant_end) > 19)
        {
            let num_len = p.offset_from(src) as usize;
            let num = parse_number_fallback_slice(&bytes[pos..pos + num_len])?;
            return Ok(sink.emit_number(num));
        }

        let scale = exp_val.saturating_sub(frac_digits);
        if i <= (1u64 << 53) && (-22..=22).contains(&scale) {
            let m = i as f64;
            let f = if scale >= 0 {
                // SAFETY: `0 <= scale <= 22 < FAST_POW10.len()`.
                m * *FAST_POW10.get_unchecked(scale as usize)
            } else {
                // SAFETY: `1 <= -scale <= 22 < FAST_POW10.len()`.
                m / *FAST_POW10.get_unchecked((-scale) as usize)
            };
            return Ok(sink.emit_f64(f64::from_bits(f.to_bits() ^ (u64::from(neg) << 63))));
        }
        if i == 0 {
            return Ok(sink.emit_f64(if neg { -0.0 } else { 0.0 }));
        }
        if (crate::pow5_table::SMALLEST_POWER as i64..=crate::pow5_table::LARGEST_POWER as i64)
            .contains(&scale)
            && let Some(f) = try_eisel_lemire_core_cold(i, scale as i32, neg)
        {
            return Ok(sink.emit_f64(f));
        }
        let num_len = p.offset_from(src) as usize;
        let num = parse_number_fallback_slice(&bytes[pos..pos + num_len])?;
        Ok(sink.emit_number(num))
    }
}

const FAST_POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Single-pass RFC 8259 JSON number validator and parser.
///
/// Uses a fast path for short integers and Clinger `f64` decimals, SWAR 8-digit
/// accumulation for long digit runs, and Eisel-Lemire for `f64` conversion,
/// falling back to [`crate::parse_decimal`] only for >19-digit mantissas or
/// extreme exponents.
#[inline]
pub(crate) fn parse_number_fast(bytes: &[u8]) -> Result<crate::value::Number, &'static str> {
    use crate::value::Number;

    let len = bytes.len();
    if len == 0 {
        return Err("Incomplete number");
    }

    let mut i = 0usize;
    let neg = bytes[0] == b'-';
    if neg {
        i = 1;
        if i >= len {
            return Err("Incomplete number");
        }
    }

    // Fast path for short integers and decimals without exponents (<= 16 chars after sign).
    let rem = len - i;
    if rem <= 16 {
        let first = bytes[i];
        if first == b'0' {
            if i + 1 == len {
                return Ok(Number::I64(0));
            }
            if bytes[i + 1] == b'.' && i + 2 < len {
                let frac_start = i + 2;
                let mut m = frac_start;
                let mut fast_mant: u64 = 0;
                while m < len && bytes[m].is_ascii_digit() {
                    fast_mant = fast_mant * 10 + u64::from(bytes[m] - b'0');
                    m += 1;
                }
                if m == len {
                    if fast_mant == 0 {
                        return Ok(Number::F64(if neg { -0.0 } else { 0.0 }));
                    }
                    let fexp = -((len - frac_start) as i32);
                    if fast_mant <= (1u64 << 53) {
                        let val = (fast_mant as f64) / FAST_POW10[(-fexp) as usize];
                        return Ok(Number::F64(if neg { -val } else { val }));
                    }
                    if let Some(val) = try_eisel_lemire(fast_mant, fexp, neg) {
                        return Ok(Number::F64(val));
                    }
                }
            }
        } else if first.is_ascii_digit() {
            let mut k = i + 1;
            let mut fast_mant = u64::from(first - b'0');
            while k < len && bytes[k].is_ascii_digit() {
                fast_mant = fast_mant * 10 + u64::from(bytes[k] - b'0');
                k += 1;
            }
            if k == len {
                let signed = if neg {
                    (fast_mant as i64).wrapping_neg()
                } else {
                    fast_mant as i64
                };
                return Ok(Number::I64(signed));
            }
            if bytes[k] == b'.' && k + 1 < len {
                let frac_start = k + 1;
                let mut m = frac_start;
                while m < len && bytes[m].is_ascii_digit() {
                    fast_mant = fast_mant * 10 + u64::from(bytes[m] - b'0');
                    m += 1;
                }
                if m == len {
                    let fexp = -((len - frac_start) as i32);
                    if fast_mant <= (1u64 << 53) && (-fexp) <= 22 {
                        let val = (fast_mant as f64) / FAST_POW10[(-fexp) as usize];
                        return Ok(Number::F64(if neg { -val } else { val }));
                    }
                    if let Some(val) = try_eisel_lemire(fast_mant, fexp, neg) {
                        return Ok(Number::F64(val));
                    }
                }
            }
        }
    }

    let mut mant: u64 = 0;
    let mut digits: u32 = 0;
    let mut extra_exp: i32 = 0;
    let mut overflow_19 = false;
    let mut dropped_nonzero = false;

    match bytes[i] {
        b'0' => {
            i += 1;
            if i < len && bytes[i].is_ascii_digit() {
                return Err("Leading zero not allowed");
            }
        }
        b'1'..=b'9' => {
            while i + 8 <= len && digits <= 11 && is_eight_digits(&bytes[i..i + 8]) {
                mant = mant * 100_000_000 + parse_eight_digits_swar(&bytes[i..i + 8]);
                digits += 8;
                i += 8;
            }
            while i < len && bytes[i].is_ascii_digit() {
                let d = bytes[i] - b'0';
                if digits < 19 {
                    mant = mant * 10 + u64::from(d);
                    digits += 1;
                } else {
                    overflow_19 = true;
                    if d != 0 {
                        dropped_nonzero = true;
                    }
                    extra_exp = extra_exp.saturating_add(1);
                }
                i += 1;
            }
        }
        _ => return Err("Invalid number"),
    }

    let mut has_dot = false;
    let mut frac_digits: i32 = 0;
    if i < len && bytes[i] == b'.' {
        has_dot = true;
        i += 1;
        let frac_start = i;
        if mant == 0 {
            while i < len && bytes[i] == b'0' {
                i += 1;
                frac_digits = frac_digits.saturating_add(1);
            }
        }
        while i + 8 <= len && digits <= 11 && is_eight_digits(&bytes[i..i + 8]) {
            let v8 = parse_eight_digits_swar(&bytes[i..i + 8]);
            mant = mant * 100_000_000 + v8;
            if mant != 0 {
                digits += 8;
            }
            frac_digits = frac_digits.saturating_add(8);
            i += 8;
        }
        while i < len && bytes[i].is_ascii_digit() {
            let d = bytes[i] - b'0';
            if digits < 19 {
                mant = mant * 10 + u64::from(d);
                if mant != 0 {
                    digits += 1;
                }
                frac_digits = frac_digits.saturating_add(1);
            } else {
                overflow_19 = true;
                if d != 0 {
                    dropped_nonzero = true;
                }
            }
            i += 1;
        }
        if i == frac_start {
            return Err("Expected digits after decimal point");
        }
    }

    let mut has_exp = false;
    let mut exp_val: i32 = 0;
    if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
        has_exp = true;
        i += 1;
        let mut exp_neg = false;
        if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
            exp_neg = bytes[i] == b'-';
            i += 1;
        }
        let exp_start = i;
        while i < len && bytes[i].is_ascii_digit() {
            exp_val = exp_val
                .saturating_mul(10)
                .saturating_add(i32::from(bytes[i] - b'0'));
            i += 1;
        }
        if i == exp_start {
            return Err("Expected digits in exponent");
        }
        if exp_neg {
            exp_val = -exp_val;
        }
    }

    if i != len {
        return Err("Invalid number");
    }

    // Integer fast path.
    if !has_dot && !has_exp {
        if !overflow_19 {
            if !neg {
                if mant <= i64::MAX as u64 {
                    return Ok(Number::I64(mant as i64));
                }
                return Ok(Number::U64(mant));
            } else if mant <= (i64::MAX as u64) + 1 {
                return Ok(Number::I64(mant.wrapping_neg() as i64));
            }
        } else if !neg && len == 20 {
            // Exactly 20 digits may still fit in u64 (up to 18446744073709551615).
            // SAFETY: every byte in `bytes` was verified ASCII digit above.
            let s = unsafe { core::str::from_utf8_unchecked(bytes) };
            if let Ok(u) = s.parse::<u64>() {
                return Ok(Number::U64(u));
            }
        }
    }

    // Float path.
    if mant == 0 {
        return Ok(Number::F64(if neg { -0.0 } else { 0.0 }));
    }

    let scale = exp_val
        .saturating_sub(frac_digits)
        .saturating_add(extra_exp);

    if !dropped_nonzero {
        if mant <= (1u64 << 53) && (-22..=22).contains(&scale) {
            let m = mant as f64;
            let f = if scale >= 0 {
                m * FAST_POW10[scale as usize]
            } else {
                m / FAST_POW10[(-scale) as usize]
            };
            return Ok(Number::F64(if neg { -f } else { f }));
        }
        if let Some(f) = try_eisel_lemire(mant, scale, neg) {
            return Ok(Number::F64(f));
        }
    }

    // SAFETY: every byte in `bytes` was verified valid ASCII number syntax above.
    let s = unsafe { core::str::from_utf8_unchecked(bytes) };
    let f: f64 = crate::NoStdFloat::parse(s).map_err(|_| "Invalid number format")?;
    if !f.is_finite() {
        return Err("Number out of range");
    }
    Ok(Number::F64(f))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::{String, ToString};
    use std::println;

    #[test]
    fn pow10_is_exact_to_22() {
        for n in 0..=22u32 {
            // 10^n is exact in f64 iff 10^n == (10^n as integer) exactly;
            // check by dividing back and comparing with the integer value.
            let v = exact_pow10(n);
            let mut expect = 1u128;
            for _ in 0..n {
                expect *= 10;
            }
            assert_eq!(v, expect as f64, "10^{n} must be exact");
        }
    }

    #[test]
    fn bignum_multiply_agrees_with_u128() {
        for a in [0u128, 1, 7, u64::MAX as u128] {
            for b in [1u128, 3, 10, 1_000_000_007] {
                let got = mul(&from_u128(a), &from_u128(b));
                let mut expect: Vec<u32> = Vec::new();
                let mut v = a * b;
                while v > 0 {
                    expect.push((v & 0xFFFF_FFFF) as u32);
                    v >>= 32;
                }
                if expect.is_empty() {
                    expect.push(0);
                }
                assert_eq!(got, expect, "{a} * {b}");
            }
        }
    }

    #[test]
    fn division_is_exact_on_whole_quotients() {
        for (a, b) in [(10u128, 5u128), (1000, 8), (7, 7), (1, 3)] {
            let (q, r) = divmod(&from_u128(a), &from_u128(b));
            let qt = q.iter().fold(0u128, |acc, l| (acc << 32) | *l as u128);
            let rt = r.iter().fold(0u128, |acc, l| (acc << 32) | *l as u128);
            assert_eq!(qt * b + rt, a, "{a} / {b}");
            assert!(rt < b, "remainder must be below the divisor");
        }
    }

    #[test]
    fn scaling_matches_the_standard_parser() {
        // Values chosen to cross the fast path, the subnormal edge, and the
        // point where 10^k stops being exactly representable.
        let cases = [
            "1",
            "0",
            "-0",
            "3.14159",
            "1e23",
            "1e22",
            "1e-22",
            "1e-23",
            "1.5e300",
            "1e-300",
            "2.2250738585072014e-308",
            "5e-324",
            "9.999999999999999e22",
            "1.7976931348623157e308",
            "4.9e-324",
        ];
        for s in cases {
            let want: f64 = s.parse().expect("std parses");
            // Reuse the crate's parser via the public entry point.
            let got = crate::parse_decimal(s).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "{s}");
        }
    }

    #[test]
    fn extremes_are_finite_and_right() {
        assert_eq!(scale_decimal(1, 308, false), 1e308);
        assert!(scale_decimal(1, 309, false).is_infinite());
        assert_eq!(scale_decimal(1, -324, false), 0.0);
        assert_eq!(scale_decimal(5, -324, false), 5e-324);
    }

    /// A 40-digit tie that truncation lands back on must still round up.
    ///
    /// The accumulator holds every number of 39 digits or fewer; refusal
    /// begins at the 40th digit. A midpoint whose last two decimal digits
    /// are `00` puts `midpoint + 1` one digit past the cut, and the
    /// truncated mantissa spells the midpoint itself. Without the sticky
    /// flag that tie rounded to even — down — where the standard parser,
    /// which sees the `+1`, rounds up.
    #[test]
    fn a_truncated_tie_rounds_up_when_the_dropped_digit_is_nonzero() {
        // A 40-digit midpoint cannot be built in a u128, so its decimal
        // form is doubled out one bit at a time. An odd 54-bit significand
        // on 2^77 is a midpoint in the 2^130 binade, and the first such
        // significand divisible by 25 puts two zeros at the end of it.
        let mut odd = (1u128 << 53) + 1;
        while !odd.is_multiple_of(25) {
            odd += 2;
        }
        let mut p = odd.to_string();
        for _ in 0..77 {
            p = double_the_digits(&p);
        }
        assert_eq!(p.len(), 40, "a 40-digit midpoint, got {p}");
        assert!(p.ends_with("00"), "the truncation drops onto the tie: {p}");

        let want: f64 = p.parse().unwrap();
        assert_eq!(
            crate::parse_decimal(&p).unwrap().to_bits(),
            want.to_bits(),
            "the tie itself still rounds to even"
        );

        let up = plus_one_digit(&p);
        let want: f64 = up.parse().unwrap();
        assert_eq!(
            crate::parse_decimal(&up).unwrap().to_bits(),
            want.to_bits(),
            "the dropped `01` is strictly past the tie: {up}"
        );
    }

    /// A decimal string doubled, by school arithmetic.
    fn double_the_digits(s: &str) -> String {
        let mut digits: Vec<u8> = s.bytes().map(|b| b - b'0').collect();
        let mut carry = 0u8;
        for d in digits.iter_mut().rev() {
            let v = *d * 2 + carry;
            *d = v % 10;
            carry = v / 10;
        }
        let mut out = String::new();
        if carry > 0 {
            out.push((b'0' + carry) as char);
        }
        out.extend(digits.iter().map(|d| (b'0' + d) as char));
        out
    }

    /// A decimal string plus one. The midpoint ends in `00`, so the carry
    /// never runs off the front.
    fn plus_one_digit(s: &str) -> String {
        let mut digits: Vec<u8> = s.bytes().map(|b| b - b'0').collect();
        let mut i = digits.len();
        loop {
            i -= 1;
            if digits[i] < 9 {
                digits[i] += 1;
                break;
            }
            digits[i] = 0;
        }
        digits.iter().map(|d| (b'0' + d) as char).collect()
    }
    #[test]
    fn dbg_below_grid() {
        let base = from_u128(1);
        let num = shl(&base, SHIFT);
        let den = pow10(324);
        let (q, r) = divmod(&num, &den);
        println!(
            "q limbs {} bitlen {} r_nonzero {}",
            q.len(),
            bit_len(&q),
            r != [0]
        );
        let bits = bit_len(&q);
        let exp = bits as i64 - 1 - SHIFT as i64;
        println!("bits={bits} exp={exp} keep={}", (exp + 1075).clamp(0, 52));
        println!("value = {:?}", round_to_f64(&q, -(SHIFT as i32), r != [0]));
        println!("std 1e-324 = {:?}", "1e-324".parse::<f64>().unwrap());
    }

    /// A wide sweep against the standard library's parser.
    ///
    /// The fixed case list above is where the design was argued out; this is
    /// where it is held. Values are generated across the whole exponent
    /// range and both signs, and every one must come back bit-identical --
    /// this parser's only contract is that it agrees with `f64::from_str`.
    #[test]
    fn agrees_with_std_over_a_wide_sweep() {
        // A xorshift so the corpus is fixed and this stays a normal test.
        let mut state: u64 = 0x243F_6A88_85A3_08D3;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut checked = 0u64;
        for _ in 0..6_000 {
            let digits = 1 + (next() % 25) as usize;
            // First digit nonzero: a leading zero is not a JSON number, and
            // neither parser should be asked about one here.
            let mut mant: u128 = u128::from(1 + (next() % 9) as u8);
            for _ in 1..digits {
                mant = mant * 10 + u128::from((next() % 10) as u8);
            }
            // `exp` already carries its own sign.
            let mut exp = (next() % 640) as i64 - 320;
            if next() % 2 == 0 {
                exp = -exp;
            }
            let text = format!("{mant}e{exp}");
            let want: f64 = text.parse().expect("std parses what we generate");
            let got = crate::parse_decimal(&text).unwrap_or_else(|_| panic!("rejected {text}"));
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{text}: no_std {got:?} vs std {want:?}"
            );
            checked += 1;

            let neg = format!("-{text}");
            let want: f64 = neg.parse().expect("std parses");
            let got = crate::parse_decimal(&neg).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "{neg}");
            checked += 1;
        }

        // Fractions, where the scale is implied rather than written.
        for _ in 0..3_000 {
            let digits = 1 + (next() % 25) as usize;
            let mut mant: u128 = u128::from(1 + (next() % 9) as u8);
            for _ in 1..digits {
                mant = mant * 10 + u128::from((next() % 10) as u8);
            }
            let frac = 1 + (next() % 25) as usize;
            let mut pow = 1u128;
            for _ in 0..frac {
                pow *= 10;
            }
            let text = format!("{}.{}", mant, pow);
            let want: f64 = text.parse().expect("std parses");
            let got = crate::parse_decimal(&text).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "{text}");
            checked += 1;
        }
        assert!(
            checked >= 15_000,
            "the sweep should be large, got {checked}"
        );
    }

    #[test]
    fn fast_number_parser_matches_std_and_edge_cases() {
        use crate::value::Number;
        let ints = [
            ("0", Number::I64(0)),
            ("-0", Number::I64(0)),
            ("42", Number::I64(42)),
            ("-42", Number::I64(-42)),
            ("9223372036854775807", Number::I64(i64::MAX)),
            ("-9223372036854775808", Number::I64(i64::MIN)),
            (
                "9223372036854775808",
                Number::U64(9_223_372_036_854_775_808),
            ),
            ("18446744073709551615", Number::U64(u64::MAX)),
            ("123456789012345678", Number::I64(123_456_789_012_345_678)),
        ];
        for (s, want) in ints {
            assert_eq!(parse_number_fast(s.as_bytes()).unwrap(), want, "{s}");
        }
        // > u64::MAX falls back to f64
        match parse_number_fast(b"18446744073709551616").unwrap() {
            Number::F64(v) => assert_eq!(v, 18_446_744_073_709_551_616.0),
            other => panic!("expected F64, got {other:?}"),
        }
        match parse_number_fast(b"-9223372036854775809").unwrap() {
            Number::F64(v) => assert_eq!(v, -9_223_372_036_854_775_809.0),
            other => panic!("expected F64, got {other:?}"),
        }
        // Edge floats & subnormals
        for s in [
            "0.0",
            "-0.0",
            "0.000000000123456789",
            "1.5",
            "-3.141592653589793",
            "2.2250738585072013e-308",
            "2.2250738585072014e-308",
            "5e-324",
            "2.47e-324",
            "1e-324",
            "1.7976931348623157e308",
            "7.2057594037927933e+16",
            "123456789.123456789e10",
            "0e99999999",
            "-0.0e99999999",
        ] {
            let want: f64 = s.parse().unwrap();
            let got = match parse_number_fast(s.as_bytes()).unwrap() {
                Number::F64(v) => v,
                other => panic!("expected F64 for {s}, got {other:?}"),
            };
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{s}: got {got:?} want {want:?}"
            );
        }
        for bad in [
            "", "-", "01", "-01", "1.", ".1", "1e", "1e+", "1a", "1e400", "-1e400",
        ] {
            assert!(parse_number_fast(bad.as_bytes()).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn parse_number_ptr_matches_std_and_handles_tail_offsets() {
        let mut buf = Vec::new();
        let nums = [
            "0",
            "-0",
            "42",
            "-9223372036854775808",
            "9223372036854775807",
            "9223372036854775808",
            "18446744073709551615",
            "18446744073709551616",
            "-9223372036854775809",
            "12345678901234567",
            "-73.63529100000001",
            "45.49850100000001",
            "0.0000000000000000000123456789",
            "3.1415926535897932384626433832795",
            "1e-324",
            "5e-324",
            "1.7976931348623157e308",
            "-0.0e99999999",
            "1e-400",
        ];
        // Build "[n0,n1,...,nK]" plus padding spaces in a large buffer, then test near EOF.
        buf.push(b'[');
        let mut offsets = Vec::new();
        for (idx, s) in nums.iter().enumerate() {
            if idx > 0 {
                buf.push(b',');
            }
            let pos = buf.len();
            buf.extend_from_slice(s.as_bytes());
            offsets.push((pos, s.len(), *s));
        }
        buf.extend_from_slice(b"]                                        ");
        for &(pos, len, s) in &offsets {
            let want = parse_number_fast(s.as_bytes()).unwrap();
            let got = parse_number_ptr(&buf, pos).unwrap();
            assert_eq!(got, want, "padded {s} (len {len})");
        }
        // Test right near EOF (< 24 bytes from end) as well as exactly 24+ bytes from end.
        for s in nums {
            for tail_pad in ["", ",", "]", "   "] {
                let mut exact = s.as_bytes().to_vec();
                exact.extend_from_slice(tail_pad.as_bytes());
                let got = parse_number_ptr(&exact, 0).unwrap();
                let want = parse_number_fast(s.as_bytes()).unwrap();
                assert_eq!(got, want, "tail '{s}{tail_pad}'");
            }
        }
        for bad in ["123abc", "1.2.3", "01,", "-,", "1e400,", "1e+,"] {
            let mut pad = bad.as_bytes().to_vec();
            pad.extend_from_slice(b"                         ");
            assert!(parse_number_ptr(&pad, 0).is_err(), "accepted '{bad}'");
        }

        // Clamped extreme exponents must go to exact fallback, never lose precision.
        let z_neg = parse_number_ptr(b"1e-10000000 ", 0).unwrap();
        assert_eq!(z_neg.as_f64(), 0.0);
        let z_zero = parse_number_ptr(b"-0e10000000 ", 0).unwrap();
        assert_eq!(z_zero.as_f64().to_bits(), (-0.0f64).to_bits());
        assert!(parse_number_ptr(b"1e10000000 ", 0).is_err());
    }
}
