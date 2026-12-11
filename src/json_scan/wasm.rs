// SPDX-License-Identifier: Apache-2.0

//! WebAssembly `simd128` vector path: four 16-byte loads folded into 64-byte blocks.

use core::arch::wasm32::*;

use super::{Builder, CompactIndex, block_with, prefix_xor};

const BLOCK: usize = 64;

const WS_TABLE: v128 = u8x16(
    b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
);

const OP_TABLE: v128 = u8x16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0);

#[inline(always)]
fn fold4(w0: u16, w1: u16, w2: u16, w3: u16) -> u64 {
    u64::from(w0) | (u64::from(w1) << 16) | (u64::from(w2) << 32) | (u64::from(w3) << 48)
}

#[inline(always)]
unsafe fn planes16(ptr: *const u8) -> (u16, u16, u16) {
    // SAFETY: caller guarantees 16 readable bytes at `ptr`.
    let v = unsafe { v128_load(ptr as *const v128) };
    let lo_nib = v128_and(v, u8x16_splat(0x0F));
    let ws = u8x16_eq(v, u8x16_swizzle(WS_TABLE, lo_nib));
    let curlified = v128_or(v, u8x16_splat(0x20));
    let lteq_1f = u8x16_le(v, u8x16_splat(0x1F));
    let op_curl = u8x16_eq(curlified, u8x16_swizzle(OP_TABLE, lo_nib));
    let op = v128_andnot(op_curl, lteq_1f);
    let structural = v128_or(ws, op);
    let quote = u8x16_eq(v, u8x16_splat(b'"'));
    let backslash = u8x16_eq(v, u8x16_splat(b'\\'));
    (
        u8x16_bitmask(structural),
        u8x16_bitmask(quote),
        u8x16_bitmask(backslash),
    )
}

#[inline(always)]
unsafe fn full16(ptr: *const u8) -> (u16, u16, u16, u16, u16, u16, u16, v128) {
    // SAFETY: caller guarantees 16 readable bytes at `ptr`.
    let v = unsafe { v128_load(ptr as *const v128) };
    let lo_nib = v128_and(v, u8x16_splat(0x0F));
    let ws = u8x16_eq(v, u8x16_swizzle(WS_TABLE, lo_nib));
    let curlified = v128_or(v, u8x16_splat(0x20));
    let lteq_1f = u8x16_le(v, u8x16_splat(0x1F));
    let op_curl = u8x16_eq(curlified, u8x16_swizzle(OP_TABLE, lo_nib));
    let op = v128_andnot(op_curl, lteq_1f);
    let quote = u8x16_eq(v, u8x16_splat(b'"'));
    let backslash = u8x16_eq(v, u8x16_splat(b'\\'));
    let open_raw = u8x16_eq(curlified, u8x16_splat(b'{'));
    let close_raw = u8x16_eq(curlified, u8x16_splat(b'}'));
    (
        u8x16_bitmask(ws),
        u8x16_bitmask(op),
        u8x16_bitmask(quote),
        u8x16_bitmask(backslash),
        u8x16_bitmask(lteq_1f),
        u8x16_bitmask(open_raw),
        u8x16_bitmask(close_raw),
        v,
    )
}

#[inline(always)]
unsafe fn write_indices_wasm_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
    if bits == 0 {
        return;
    }
    let cnt = bits.count_ones() as usize;
    // SAFETY: caller guarantees >= 64 writable `u32` slots starting at `*tail`.
    unsafe {
        let mut ptr = *tail;
        let next_tail = ptr.add(cnt);
        while bits != 0 {
            let v0 = bits.trailing_zeros();
            bits &= bits.wrapping_sub(1);
            let v1 = bits.trailing_zeros();
            bits &= bits.wrapping_sub(1);
            let v2 = bits.trailing_zeros();
            bits &= bits.wrapping_sub(1);
            let v3 = bits.trailing_zeros();
            bits &= bits.wrapping_sub(1);

            ptr.write(idx + v0);
            ptr.add(1).write(idx + v1);
            ptr.add(2).write(idx + v2);
            ptr.add(3).write(idx + v3);
            ptr = ptr.add(4);
        }
        *tail = next_tail;
    }
}

/// Scan `bytes` with WASM `simd128` into [`super::StructuralIndex`].
#[must_use]
pub fn scan_wasm(bytes: &[u8]) -> super::StructuralIndex {
    let mut builder = Builder::new(bytes.len());
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let (p0, p1, p2, p3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                planes16(base),
                planes16(base.add(16)),
                planes16(base.add(32)),
                planes16(base.add(48)),
            )
        };
        let structural_raw = fold4(p0.0, p1.0, p2.0, p3.0);
        let quote = fold4(p0.1, p1.1, p2.1, p3.1);
        let backslash = fold4(p0.2, p1.2, p2.2, p3.2);
        let (structural, quote_mask) = block_with(
            structural_raw,
            quote,
            backslash,
            &mut builder.carry,
            prefix_xor,
        );
        builder.push_word(structural, quote_mask);
        at += BLOCK;
    }

    while at < bytes.len() {
        builder.step(at, bytes[at]);
        at += 1;
    }
    builder.finish()
}

/// Scan `bytes` with WASM `simd128` into a reusable [`CompactIndex`].
pub fn scan_compact_wasm_into(bytes: &[u8], out: &mut CompactIndex) {
    scan_compact_wasm_mode::<true>(bytes, out);
}

/// Profile-specialized WASM `simd128` Stage-1 scan omitting `open_braces` and `close_braces`.
pub fn scan_compact_light_wasm_into(bytes: &[u8], out: &mut CompactIndex) {
    scan_compact_wasm_mode::<false>(bytes, out);
}

fn scan_compact_wasm_mode<const WITH_BRACES: bool>(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        if WITH_BRACES {
            super::scan_compact_scalar_into(bytes, out);
        } else {
            super::scan_compact_light_scalar_into(bytes, out);
        }
        return;
    }
    if WITH_BRACES {
        out.reset_for_len(bytes.len());
    } else {
        out.reset_light_for_len(bytes.len());
    }
    out.tokens.reserve(bytes.len() + 64);
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_acc = u8x16_splat(0);
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let (q0, q1, q2, q3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                full16(base),
                full16(base.add(16)),
                full16(base.add(32)),
                full16(base.add(48)),
            )
        };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);
        non_ascii_acc = v128_or(
            non_ascii_acc,
            v128_or(v128_or(q0.7, q1.7), v128_or(q2.7, q3.7)),
        );

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        if WITH_BRACES {
            let open_raw = fold4(q0.5, q1.5, q2.5, q3.5);
            let close_raw = fold4(q0.6, q1.6, q2.6, q3.6);
            let open_b = open_raw & !in_string;
            let close_b = close_raw & !in_string;
            out.push_word_masks(toggle, str_bs, ctrl, open_b, close_b);
        } else {
            out.push_light_word_masks(toggle, str_bs, ctrl);
        }

        // SAFETY: `tokens` pre-reserved `bytes.len() + 64`.
        unsafe { write_indices_wasm_ptr(&mut tok_tail, at as u32, tokens_mask) };
        at += BLOCK;
    }

    // SAFETY: `tok_tail` wrote within pre-reserved capacity.
    unsafe { out.tokens.set_len(tok_tail.offset_from(tok_base) as usize) };

    if u8x16_bitmask(non_ascii_acc) != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_compact_tail_mode(bytes, at, &mut carry, &mut prev_scalar, out, WITH_BRACES);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Bitmask-only WASM `simd128` Stage-1 scan into [`super::CompactBitmasks`].
pub fn scan_bitmasks_wasm_into(bytes: &[u8], out: &mut super::CompactBitmasks) {
    if bytes.len() < 64 {
        super::scan_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_acc = u8x16_splat(0);
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let (q0, q1, q2, q3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                full16(base),
                full16(base.add(16)),
                full16(base.add(32)),
                full16(base.add(48)),
            )
        };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);
        let open_raw = fold4(q0.5, q1.5, q2.5, q3.5);
        let close_raw = fold4(q0.6, q1.6, q2.6, q3.6);
        non_ascii_acc = v128_or(
            non_ascii_acc,
            v128_or(v128_or(q0.7, q1.7), v128_or(q2.7, q3.7)),
        );

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        let open_b = open_raw & !in_string;
        let close_b = close_raw & !in_string;

        out.push_word_masks(tokens_mask, toggle, str_bs, ctrl, open_b, close_b);
        at += BLOCK;
    }

    if u8x16_bitmask(non_ascii_acc) != 0 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Token-only WASM `simd128` Stage-1 scan into `out.tokens` without bitmask stores.
pub fn scan_tokens_only_wasm_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_tokens_only_scalar_into(bytes, out);
        return;
    }
    out.reset_tokens_only_for_len(bytes.len());
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let (q0, q1, q2, q3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                full16(base),
                full16(base.add(16)),
                full16(base.add(32)),
                full16(base.add(48)),
            )
        };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        ctrl_acc |= lteq_1f & str_body;
        let str_bs = backslash & str_body;
        if str_bs != 0 {
            bs_acc |= str_bs;
            out.push_bs_positions(at as u32, str_bs);
        }
        // SAFETY: `tokens` pre-reserved `bytes.len() + 66`.
        unsafe { write_indices_wasm_ptr(&mut tok_tail, at as u32, tokens_mask) };
        at += BLOCK;
    }

    // SAFETY: `tok_tail` wrote within pre-reserved capacity.
    unsafe { out.tokens.set_len(tok_tail.offset_from(tok_base) as usize) };

    out.has_backslash = bs_acc != 0;
    out.has_ctrl_error = ctrl_acc != 0;

    if at < bytes.len() {
        super::finish_tokens_only_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
        out.finish_bs_sentinel();
        out.write_token_sentinel(bytes.len() as u32);
    }
}

/// Slim interleaved bitmask WASM `simd128` Stage-1 scan into [`super::SlimBitmasks`].
pub fn scan_slim_bitmasks_wasm_into(bytes: &[u8], out: &mut super::SlimBitmasks) {
    if bytes.len() < 64 {
        super::scan_slim_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        let (q0, q1, q2, q3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                full16(base),
                full16(base.add(16)),
                full16(base.add(32)),
                full16(base.add(48)),
            )
        };

        let ws = fold4(q0.0, q1.0, q2.0, q3.0);
        let op = fold4(q0.1, q1.1, q2.1, q3.1);
        let quote = fold4(q0.2, q1.2, q2.2, q3.2);
        let backslash = fold4(q0.3, q1.3, q2.3, q3.3);
        let lteq_1f = fold4(q0.4, q1.4, q2.4, q3.4);
        let open_raw = fold4(q0.5, q1.5, q2.5, q3.5);
        let close_raw = fold4(q0.6, q1.6, q2.6, q3.6);

        let (toggle, in_string, str_body) =
            super::compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens = (op | (scalar & !follows)) & !string_tail;

        ctrl_acc |= lteq_1f & str_body;
        bs_acc |= backslash & str_body;
        out.blocks.push(super::BitBlock {
            tokens,
            open: open_raw & !in_string,
            close: close_raw & !in_string,
        });
        at += BLOCK;
    }

    out.has_backslash = bs_acc != 0;
    out.has_ctrl_error = ctrl_acc != 0;

    if at < bytes.len() {
        super::finish_slim_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}
