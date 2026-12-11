// SPDX-License-Identifier: Apache-2.0

//! Fast `no_std` shortest-roundtrip IEEE-754 `f64` formatter matching Rust `{v:?}`.
use crate::numparse::POW10_U64;
use crate::pow5_table::{POW5_TABLE, SMALLEST_POWER};
/// Fixed-size stores (`16`-byte significand + exponent) require 40 writable bytes past `dst`.
pub(crate) const F64_BUF_SLACK: usize = 40;
const NUM_SIG_BITS: i32 = 52;
const EXP_OFFSET: i32 = 1023 + NUM_SIG_BITS;
const IMPLICIT_BIT: u64 = 1u64 << NUM_SIG_BITS;
const EXTRA_SHIFT: i32 = 9;
#[rustfmt::skip]
const DIGIT_OFFSETS: [u64; 16] = [
    0x0333_3333_3333_3333, 0, 0xf999_9999_9999_9999, 0xf000_0000_0000_0000,
    0xefff_ffff_ffff_ffff, 0xe666_6666_6666_6667, 0xe000_0000_0000_0000,
    0xdccc_cccc_cccc_cccd, 0xd333_3333_3333_3333, 0xd000_0000_0000_0000,
    0xc999_9999_9999_999a, 0xc000_0000_0000_0000, 0xc000_0000_0000_0000,
    0xb666_6666_6666_6666, 0xb000_0000_0000_0000, 0xaccc_cccc_cccc_cccc,
];
#[rustfmt::skip]
pub(crate) const DIGITS2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
#[inline(always)]
fn umul128_hi64(x: u64, y: u64) -> u64 {
    ((u128::from(x) * u128::from(y)) >> 64) as u64
}
#[inline(always)]
fn umul192_hi128(x_hi: u64, x_lo: u64, y: u64) -> (u64, u64) {
    let p = u128::from(x_hi) * u128::from(y);
    let lo = (p as u64).wrapping_add(umul128_hi64(x_lo, y));
    ((p >> 64) as u64 + u64::from(lo < (p as u64)), lo)
}
#[inline(always)]
const fn compute_dec_exp(bin_exp: i32, regular: bool) -> i32 {
    (bin_exp * 315_653 - if regular { 0 } else { 131_072 }) >> 20
}
#[inline(always)]
const fn compute_exp_shift(bin_exp: i32, dec_exp: i32) -> i32 {
    bin_exp + ((-dec_exp * 217_707) >> 16) + 1
}
/// Convert `x < 10^8` into 8 decimal digit bytes (values `0..=9`) in memory order.
#[inline(always)]
pub(crate) fn to_bcd8(x: u64) -> u64 {
    let mut y = x.wrapping_add(((1u64 << 32) - 10_000).wrapping_mul((x * 109_951_163) >> 40));
    y = y.wrapping_add(((1u64 << 16) - 100).wrapping_mul(((y * 5_243) >> 19) & 0x007f_0000_007f));
    y = y.wrapping_add(((1u64 << 8) - 10).wrapping_mul(((y * 103) >> 10) & 0x000f_000f_000f_000f));
    #[cfg(target_endian = "big")]
    {
        y
    }
    #[cfg(target_endian = "little")]
    {
        y.swap_bytes()
    }
}
#[inline(always)]
fn count_trailing_nonzeros(bcd: u64) -> usize {
    #[cfg(target_endian = "big")]
    {
        if bcd == 0 {
            0
        } else {
            8 - (bcd.trailing_zeros() as usize >> 3)
        }
    }
    #[cfg(target_endian = "little")]
    {
        (70 - ((bcd << 1) | 1).leading_zeros() as usize) >> 3
    }
}
struct Digits16 {
    hi: u64,
    lo: u64,
    trimmed_length: usize,
}
#[inline(always)]
fn to_digits16(value: u64) -> Digits16 {
    let hi = ((u128::from(value) * 0xabcc_7711_8461_cefdu128) >> 90) as u64;
    let lo = value - hi * 100_000_000;
    const ZEROS: u64 = 0x3030_3030_3030_3030;
    let hi_bcd = to_bcd8(hi);
    let (lo_bcd, trimmed_length) = if lo == 0 {
        (0, count_trailing_nonzeros(hi_bcd))
    } else {
        let b = to_bcd8(lo);
        (b, 8 + count_trailing_nonzeros(b))
    };
    Digits16 {
        hi: hi_bcd.wrapping_add(ZEROS),
        lo: lo_bcd.wrapping_add(ZEROS),
        trimmed_length,
    }
}
#[inline(always)]
unsafe fn store16(p: *mut u8, d: &Digits16) {
    // SAFETY: caller guarantees >= 16 writable bytes at `p`.
    unsafe {
        core::ptr::copy_nonoverlapping(&[d.hi, d.lo] as *const u64 as *const u8, p, 16);
    }
}
#[inline(always)]
unsafe fn store16_from(p: *mut u8, d: &Digits16, digit17: u8, offset: usize) {
    let (shift, last) = (8 * offset, u128::from(digit17));
    #[cfg(target_endian = "big")]
    let tail = (u128::from(d.hi) << 64 | u128::from(d.lo)) << shift | last << (shift - 8);
    #[cfg(target_endian = "little")]
    let tail = (u128::from(d.lo) << 64 | u128::from(d.hi)) >> shift | last << (128 - shift);
    // SAFETY: caller guarantees >= 16 writable bytes at `p`.
    unsafe {
        core::ptr::copy_nonoverlapping(&tail as *const u128 as *const u8, p, 16);
    }
}
struct ShortestDecimal {
    sig: u64,
    exp: i32,
    last_digit: u32,
    has_last_digit: bool,
}
#[cold]
#[inline(never)]
fn subnormal_decimal(bin_sig: u64) -> ShortestDecimal {
    let mut d = to_decimal(bin_sig, 1, true);
    let lz = (d.sig | 1).leading_zeros() as i32;
    let mut num_digits = compute_dec_exp(63 - lz, true) + i32::from(d.sig != 0);
    num_digits += i32::from(d.sig >= unsafe { *POW10_U64.get_unchecked(num_digits as usize) });
    let num_zeros = 17 - 3 - num_digits;
    if num_zeros >= 0 {
        let sig = d.sig * 10 + u64::from(d.last_digit);
        let pow = unsafe { *POW10_U64.get_unchecked(num_zeros as usize) };
        d = ShortestDecimal {
            sig: sig * pow,
            exp: d.exp - num_zeros - 1,
            last_digit: 0,
            has_last_digit: false,
        };
    }
    d
}
#[inline]
fn to_decimal(bin_sig: u64, raw_exp: i32, regular: bool) -> ShortestDecimal {
    let bin_exp = raw_exp - EXP_OFFSET;
    let dec_exp = compute_dec_exp(bin_exp, regular);
    let p5_idx = ((-dec_exp - 1) - SMALLEST_POWER) as usize;
    let (p5_hi, p5_lo) = unsafe { *POW5_TABLE.get_unchecked(p5_idx) };
    if !regular {
        let frac_shift = compute_exp_shift(bin_exp, dec_exp + 1) + NUM_SIG_BITS;
        let fractional = (p5_hi << frac_shift) | (p5_lo >> (64 - frac_shift));
        let half_ulp = p5_hi >> (1 - (frac_shift - NUM_SIG_BITS));
        let round_up = half_ulp > !fractional;
        let round_down = (half_ulp >> 1) > fractional;
        let p = u128::from(fractional) * 10 + u128::from((1u64 << 63) - 1);
        let digit =
            ((p >> 64) as u64).max(umul128_hi64(fractional.wrapping_sub(half_ulp >> 1), 10) + 1);
        let has_last_digit = !(round_up || round_down);
        return ShortestDecimal {
            sig: (half_ulp >> (63 - NUM_SIG_BITS)) + u64::from(round_up),
            exp: dec_exp,
            last_digit: if has_last_digit { digit as u32 } else { 0 },
            has_last_digit,
        };
    }
    let shift = compute_exp_shift(bin_exp, dec_exp + 1) + EXTRA_SHIFT;
    let (p_hi, p_lo) = umul192_hi128(p5_hi, p5_lo, bin_sig << shift);
    let fractional = (p_hi << (64 - EXTRA_SHIFT)) | (p_lo >> EXTRA_SHIFT);
    let half_ulp = (p5_hi >> (EXTRA_SHIFT + 1 - shift)) + (1 - (bin_sig & 1));
    let (round_up, round_down) = (
        fractional.wrapping_add(half_ulp) < fractional,
        half_ulp > fractional,
    );
    let cell = ((p_hi >> (EXTRA_SHIFT - 4)) as usize) & 15;
    let digit =
        (fractional.wrapping_add(unsafe { *DIGIT_OFFSETS.get_unchecked(cell) }) >> 60) as u32;
    let has_last_digit = !(round_up || round_down);
    ShortestDecimal {
        sig: (p_hi >> EXTRA_SHIFT) + u64::from(round_up),
        exp: dec_exp,
        last_digit: if has_last_digit { digit } else { 0 },
        has_last_digit,
    }
}
#[inline(always)]
unsafe fn write_rust_exponent(mut p: *mut u8, e: i32) -> *mut u8 {
    unsafe {
        *p = b'e';
        p = p.add(1);
        let k = if e < 0 {
            *p = b'-';
            p = p.add(1);
            (-e) as usize
        } else {
            e as usize
        };
        if k >= 100 {
            let h = k / 100;
            *p = b'0' + h as u8;
            core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add((k - h * 100) * 2), p.add(1), 2);
            p.add(3)
        } else if k >= 10 {
            core::ptr::copy_nonoverlapping(DIGITS2.as_ptr().add(k * 2), p, 2);
            p.add(2)
        } else {
            *p = b'0' + k as u8;
            p.add(1)
        }
    }
}
/// # Safety
/// `dst` must point to at least [`F64_BUF_SLACK`] (40) writable bytes.
#[inline]
pub(crate) unsafe fn write_f64_raw(mut dst: *mut u8, value: f64) -> *mut u8 {
    if !value.is_finite() {
        unsafe {
            core::ptr::copy_nonoverlapping(b"null".as_ptr(), dst, 4);
            return dst.add(4);
        }
    }
    let bits = value.to_bits();
    unsafe {
        *dst = b'-';
        dst = dst.add((bits >> 63) as usize);
    }
    let (bin_sig, raw_exp) = (
        bits & (IMPLICIT_BIT - 1),
        ((bits >> NUM_SIG_BITS) & 0x7FF) as i32,
    );
    let dec = if raw_exp == 0 {
        if bin_sig == 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(b"0.0".as_ptr(), dst, 3);
                return dst.add(3);
            }
        }
        subnormal_decimal(bin_sig)
    } else {
        to_decimal(
            bin_sig | IMPLICIT_BIT,
            raw_exp,
            bin_sig != 0 || raw_exp == 1,
        )
    };
    let has_extra_digit = dec.sig >= POW10_U64[15];
    let last_digit = dec.last_digit;
    let sig16 = if has_extra_digit {
        dec.sig
    } else {
        dec.sig * 10 + u64::from(last_digit)
    };
    let digit17 = b'0' + if has_extra_digit { last_digit as u8 } else { 0 };
    let lead_exp = dec.exp + 15 + i32::from(has_extra_digit);
    let digits = to_digits16(sig16);
    let num_digits = if dec.has_last_digit {
        16 + usize::from(has_extra_digit)
    } else {
        digits.trimmed_length
    };
    let point = lead_exp + 1;
    unsafe {
        if (1..=15).contains(&point) {
            let pu = point as usize;
            store16(dst, &digits);
            store16_from(dst.add(pu + 1), &digits, digit17, pu);
            *dst.add(pu) = b'.';
            return dst.add(1 + num_digits.max(pu + 1));
        }
        if point == 16 {
            store16(dst, &digits);
            *dst.add(16) = b'.';
            *dst.add(17) = if num_digits == 17 { digit17 } else { b'0' };
            return dst.add(18);
        }
        if (-3..=0).contains(&point) {
            core::ptr::copy_nonoverlapping(b"0.000000".as_ptr(), dst, 8);
            let p = dst.add((2 - point) as usize);
            store16(p, &digits);
            *p.add(16) = digit17;
            return p.add(num_digits);
        }
        store16(dst.add(1), &digits);
        *dst.add(17) = digit17;
        #[cfg(target_endian = "big")]
        {
            *dst = (digits.hi >> 56) as u8;
        }
        #[cfg(target_endian = "little")]
        {
            *dst = digits.hi as u8;
        }
        *dst.add(1) = b'.';
        write_rust_exponent(dst.add(num_digits + usize::from(num_digits > 1)), lead_exp)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{format, string::String};
    fn assert_roundtrip_shortest(v: f64, label: &str) {
        let mut buf = [0u8; F64_BUF_SLACK];
        let end = unsafe { write_f64_raw(buf.as_mut_ptr(), v) };
        let s = core::str::from_utf8(&buf[..((end as usize) - (buf.as_ptr() as usize))]).unwrap();
        if !v.is_finite() {
            assert_eq!(s, "null", "{label}");
            return;
        }
        let want = format!("{v:?}");
        if s != want {
            assert_eq!(
                s.parse::<f64>().unwrap().to_bits(),
                v.to_bits(),
                "{label}: {s} vs {want}"
            );
            assert_eq!(s.len(), want.len(), "{label}: {s} vs {want}");
        }
    }
    #[test]
    fn dtoa_matches_rust_debug_across_boundaries_powers_and_random() {
        #[rustfmt::skip]
        const SPECIALS: &[f64] = &[
            0.0, -0.0, 1.0, -1.0, 0.1, 0.2, 0.3, -0.1234567890123456, 123.45678901234567,
            1e-4, 9.999999999999999e-5, 1e-5, 1e14, 1e15, 1234567890123456.5, 1e16, 1e20,
            f64::MIN_POSITIVE, f64::from_bits(f64::MIN_POSITIVE.to_bits() - 1),
            f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1), 5e-324, f64::MAX, f64::MIN,
            f64::NAN, f64::INFINITY, f64::NEG_INFINITY,
        ];
        for &v in SPECIALS {
            let want = if v.is_finite() {
                format!("{v:?}")
            } else {
                String::from("null")
            };
            let mut buf = [0u8; F64_BUF_SLACK];
            let end = unsafe { write_f64_raw(buf.as_mut_ptr(), v) };
            let n = (end as usize) - (buf.as_ptr() as usize);
            assert_eq!(
                core::str::from_utf8(&buf[..n]).unwrap(),
                want,
                "special v={v:?}"
            );
        }
        for shift in -1074..=1023 {
            let bits = if shift < -1022 {
                1u64 << (1074 + shift)
            } else {
                ((shift + 1023) as u64) << 52
            };
            let v = f64::from_bits(bits);
            assert_roundtrip_shortest(v, "pow2");
            assert_roundtrip_shortest(-v, "neg pow2");
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..50_000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let v = f64::from_bits(rng);
            if v.is_finite() {
                assert_roundtrip_shortest(v, &format!("rand#{i} {rng:#018x}"));
            }
        }
    }
}
