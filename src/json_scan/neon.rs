// SPDX-License-Identifier: Apache-2.0

//! ARM64 NEON vector path: deinterleaved `vld4q_u8` 64-byte block classification
//! with `vqtbl1q_u8` `curlify` lookup and shift-right-insert `neon_movemask_bulk`.

use core::arch::aarch64::*;

use super::{Builder, CompactIndex, block_with, prefix_xor};

const BLOCK: usize = 64;

const WS_SHUFTI: [u8; 16] = [
    b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
];

const OP_SHUFTI: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0];

/// Pack four deinterleaved `0x00`/`0xFF` masks (`vld4q_u8` order) into a `u64`.
#[inline(always)]
pub(crate) unsafe fn neon_movemask_bulk(
    p0: uint8x16_t,
    p1: uint8x16_t,
    p2: uint8x16_t,
    p3: uint8x16_t,
) -> u64 {
    // SAFETY: NEON intrinsics operate purely on vector values.
    unsafe {
        let t0 = vsriq_n_u8::<1>(p1, p0);
        let t1 = vsriq_n_u8::<1>(p3, p2);
        let t2 = vsriq_n_u8::<2>(t1, t0);
        let t3 = vsriq_n_u8::<4>(t2, t2);
        let t4 = vshrn_n_u16::<4>(vreinterpretq_u16_u8(t3));
        vget_lane_u64::<0>(vreinterpret_u64_u8(t4))
    }
}

struct TablesNeon {
    ws: uint8x16_t,
    op: uint8x16_t,
    nibble_mask: uint8x16_t,
    ctrl_limit: uint8x16_t,
    bit20: uint8x16_t,
    quote_ch: uint8x16_t,
    bs_ch: uint8x16_t,
    open_ch: uint8x16_t,
    close_ch: uint8x16_t,
}

impl TablesNeon {
    #[inline]
    unsafe fn new() -> Self {
        // SAFETY: tables are 16 bytes each.
        unsafe {
            Self {
                ws: vld1q_u8(WS_SHUFTI.as_ptr()),
                op: vld1q_u8(OP_SHUFTI.as_ptr()),
                nibble_mask: vdupq_n_u8(0x0F),
                ctrl_limit: vdupq_n_u8(0x1F),
                bit20: vdupq_n_u8(0x20),
                quote_ch: vdupq_n_u8(b'"'),
                bs_ch: vdupq_n_u8(b'\\'),
                open_ch: vdupq_n_u8(b'{'),
                close_ch: vdupq_n_u8(b'}'),
            }
        }
    }

    #[inline(always)]
    unsafe fn classify64_planes(&self, ptr: *const u8) -> (u64, u64, u64) {
        // SAFETY: caller guarantees 64 readable bytes at `ptr`.
        unsafe {
            let x = vld4q_u8(ptr);
            let lo0 = vandq_u8(x.0, self.nibble_mask);
            let lo1 = vandq_u8(x.1, self.nibble_mask);
            let lo2 = vandq_u8(x.2, self.nibble_mask);
            let lo3 = vandq_u8(x.3, self.nibble_mask);

            let ws0 = vceqq_u8(x.0, vqtbl1q_u8(self.ws, lo0));
            let ws1 = vceqq_u8(x.1, vqtbl1q_u8(self.ws, lo1));
            let ws2 = vceqq_u8(x.2, vqtbl1q_u8(self.ws, lo2));
            let ws3 = vceqq_u8(x.3, vqtbl1q_u8(self.ws, lo3));

            let c0 = vorrq_u8(x.0, self.bit20);
            let c1 = vorrq_u8(x.1, self.bit20);
            let c2 = vorrq_u8(x.2, self.bit20);
            let c3 = vorrq_u8(x.3, self.bit20);

            let op0 = vbicq_u8(
                vceqq_u8(c0, vqtbl1q_u8(self.op, lo0)),
                vcleq_u8(x.0, self.ctrl_limit),
            );
            let op1 = vbicq_u8(
                vceqq_u8(c1, vqtbl1q_u8(self.op, lo1)),
                vcleq_u8(x.1, self.ctrl_limit),
            );
            let op2 = vbicq_u8(
                vceqq_u8(c2, vqtbl1q_u8(self.op, lo2)),
                vcleq_u8(x.2, self.ctrl_limit),
            );
            let op3 = vbicq_u8(
                vceqq_u8(c3, vqtbl1q_u8(self.op, lo3)),
                vcleq_u8(x.3, self.ctrl_limit),
            );

            let s0 = vorrq_u8(ws0, op0);
            let s1 = vorrq_u8(ws1, op1);
            let s2 = vorrq_u8(ws2, op2);
            let s3 = vorrq_u8(ws3, op3);

            let q0 = vceqq_u8(x.0, self.quote_ch);
            let q1 = vceqq_u8(x.1, self.quote_ch);
            let q2 = vceqq_u8(x.2, self.quote_ch);
            let q3 = vceqq_u8(x.3, self.quote_ch);

            let b0 = vceqq_u8(x.0, self.bs_ch);
            let b1 = vceqq_u8(x.1, self.bs_ch);
            let b2 = vceqq_u8(x.2, self.bs_ch);
            let b3 = vceqq_u8(x.3, self.bs_ch);

            (
                neon_movemask_bulk(s0, s1, s2, s3),
                neon_movemask_bulk(q0, q1, q2, q3),
                neon_movemask_bulk(b0, b1, b2, b3),
            )
        }
    }
}

#[inline(always)]
unsafe fn write_indices_neon_ptr(tail: &mut *mut u32, idx: u32, mut bits: u64) {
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

/// Scan `bytes` with ARM64 NEON into [`super::StructuralIndex`].
#[must_use]
pub fn scan_neon(bytes: &[u8]) -> super::StructuralIndex {
    // SAFETY: ARM64 `neon` target feature is enabled at compile time.
    let tables = unsafe { TablesNeon::new() };
    let mut builder = Builder::new(bytes.len());
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        let (structural_raw, quote, backslash) =
            // SAFETY: `at + 64 <= bytes.len()`.
            unsafe { tables.classify64_planes(bytes.as_ptr().add(at)) };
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

/// Scan `bytes` with ARM64 NEON into a reusable [`CompactIndex`].
pub fn scan_compact_neon_into(bytes: &[u8], out: &mut CompactIndex) {
    scan_compact_neon_mode::<true>(bytes, out);
}

/// Profile-specialized ARM64 NEON Stage-1 scan omitting `open_braces` and `close_braces`.
pub fn scan_compact_light_neon_into(bytes: &[u8], out: &mut CompactIndex) {
    scan_compact_neon_mode::<false>(bytes, out);
}

fn scan_compact_neon_mode<const WITH_BRACES: bool>(bytes: &[u8], out: &mut CompactIndex) {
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

    // SAFETY: ARM64 `neon` feature is active.
    let tables = unsafe { TablesNeon::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    // SAFETY: `vdupq_n_u8` is safe on NEON.
    let mut non_ascii_v = unsafe { vdupq_n_u8(0) };
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let x = vld4q_u8(bytes.as_ptr().add(at));
            non_ascii_v = vorrq_u8(
                non_ascii_v,
                vorrq_u8(vorrq_u8(x.0, x.1), vorrq_u8(x.2, x.3)),
            );

            let lo0 = vandq_u8(x.0, tables.nibble_mask);
            let lo1 = vandq_u8(x.1, tables.nibble_mask);
            let lo2 = vandq_u8(x.2, tables.nibble_mask);
            let lo3 = vandq_u8(x.3, tables.nibble_mask);

            let ws_v0 = vceqq_u8(x.0, vqtbl1q_u8(tables.ws, lo0));
            let ws_v1 = vceqq_u8(x.1, vqtbl1q_u8(tables.ws, lo1));
            let ws_v2 = vceqq_u8(x.2, vqtbl1q_u8(tables.ws, lo2));
            let ws_v3 = vceqq_u8(x.3, vqtbl1q_u8(tables.ws, lo3));

            let c0 = vorrq_u8(x.0, tables.bit20);
            let c1 = vorrq_u8(x.1, tables.bit20);
            let c2 = vorrq_u8(x.2, tables.bit20);
            let c3 = vorrq_u8(x.3, tables.bit20);

            let le0 = vcleq_u8(x.0, tables.ctrl_limit);
            let le1 = vcleq_u8(x.1, tables.ctrl_limit);
            let le2 = vcleq_u8(x.2, tables.ctrl_limit);
            let le3 = vcleq_u8(x.3, tables.ctrl_limit);

            let op_v0 = vbicq_u8(vceqq_u8(c0, vqtbl1q_u8(tables.op, lo0)), le0);
            let op_v1 = vbicq_u8(vceqq_u8(c1, vqtbl1q_u8(tables.op, lo1)), le1);
            let op_v2 = vbicq_u8(vceqq_u8(c2, vqtbl1q_u8(tables.op, lo2)), le2);
            let op_v3 = vbicq_u8(vceqq_u8(c3, vqtbl1q_u8(tables.op, lo3)), le3);

            let ws = neon_movemask_bulk(ws_v0, ws_v1, ws_v2, ws_v3);
            let op = neon_movemask_bulk(op_v0, op_v1, op_v2, op_v3);
            let quote = neon_movemask_bulk(
                vceqq_u8(x.0, tables.quote_ch),
                vceqq_u8(x.1, tables.quote_ch),
                vceqq_u8(x.2, tables.quote_ch),
                vceqq_u8(x.3, tables.quote_ch),
            );
            let backslash = neon_movemask_bulk(
                vceqq_u8(x.0, tables.bs_ch),
                vceqq_u8(x.1, tables.bs_ch),
                vceqq_u8(x.2, tables.bs_ch),
                vceqq_u8(x.3, tables.bs_ch),
            );
            let lteq_1f = neon_movemask_bulk(le0, le1, le2, le3);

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
                let open_raw = neon_movemask_bulk(
                    vceqq_u8(c0, tables.open_ch),
                    vceqq_u8(c1, tables.open_ch),
                    vceqq_u8(c2, tables.open_ch),
                    vceqq_u8(c3, tables.open_ch),
                );
                let close_raw = neon_movemask_bulk(
                    vceqq_u8(c0, tables.close_ch),
                    vceqq_u8(c1, tables.close_ch),
                    vceqq_u8(c2, tables.close_ch),
                    vceqq_u8(c3, tables.close_ch),
                );
                let open_b = open_raw & !in_string;
                let close_b = close_raw & !in_string;
                out.push_word_masks(toggle, str_bs, ctrl, open_b, close_b);
            } else {
                out.push_light_word_masks(toggle, str_bs, ctrl);
            }
            // SAFETY: `tokens` pre-reserved `bytes.len() + 64` and inside `unsafe`.
            write_indices_neon_ptr(&mut tok_tail, at as u32, tokens_mask);
        }
        at += BLOCK;
    }

    // SAFETY: `tok_tail` wrote within pre-reserved capacity.
    unsafe { out.tokens.set_len(tok_tail.offset_from(tok_base) as usize) };

    // SAFETY: NEON `vmaxvq_u8` is safe.
    if unsafe { vmaxvq_u8(non_ascii_v) } >= 0x80 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_compact_tail_mode(bytes, at, &mut carry, &mut prev_scalar, out, WITH_BRACES);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Bitmask-only ARM64 NEON Stage-1 scan into [`super::CompactBitmasks`].
pub fn scan_bitmasks_neon_into(bytes: &[u8], out: &mut super::CompactBitmasks) {
    if bytes.len() < 64 {
        super::scan_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    // SAFETY: ARM64 `neon` feature is active.
    let tables = unsafe { TablesNeon::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut non_ascii_v = unsafe { vdupq_n_u8(0) };
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let x = vld4q_u8(bytes.as_ptr().add(at));
            non_ascii_v = vorrq_u8(
                non_ascii_v,
                vorrq_u8(vorrq_u8(x.0, x.1), vorrq_u8(x.2, x.3)),
            );

            let lo0 = vandq_u8(x.0, tables.nibble_mask);
            let lo1 = vandq_u8(x.1, tables.nibble_mask);
            let lo2 = vandq_u8(x.2, tables.nibble_mask);
            let lo3 = vandq_u8(x.3, tables.nibble_mask);

            let ws_v0 = vceqq_u8(x.0, vqtbl1q_u8(tables.ws, lo0));
            let ws_v1 = vceqq_u8(x.1, vqtbl1q_u8(tables.ws, lo1));
            let ws_v2 = vceqq_u8(x.2, vqtbl1q_u8(tables.ws, lo2));
            let ws_v3 = vceqq_u8(x.3, vqtbl1q_u8(tables.ws, lo3));

            let c0 = vorrq_u8(x.0, tables.bit20);
            let c1 = vorrq_u8(x.1, tables.bit20);
            let c2 = vorrq_u8(x.2, tables.bit20);
            let c3 = vorrq_u8(x.3, tables.bit20);

            let le0 = vcleq_u8(x.0, tables.ctrl_limit);
            let le1 = vcleq_u8(x.1, tables.ctrl_limit);
            let le2 = vcleq_u8(x.2, tables.ctrl_limit);
            let le3 = vcleq_u8(x.3, tables.ctrl_limit);

            let op_v0 = vbicq_u8(vceqq_u8(c0, vqtbl1q_u8(tables.op, lo0)), le0);
            let op_v1 = vbicq_u8(vceqq_u8(c1, vqtbl1q_u8(tables.op, lo1)), le1);
            let op_v2 = vbicq_u8(vceqq_u8(c2, vqtbl1q_u8(tables.op, lo2)), le2);
            let op_v3 = vbicq_u8(vceqq_u8(c3, vqtbl1q_u8(tables.op, lo3)), le3);

            let ws = neon_movemask_bulk(ws_v0, ws_v1, ws_v2, ws_v3);
            let op = neon_movemask_bulk(op_v0, op_v1, op_v2, op_v3);
            let quote = neon_movemask_bulk(
                vceqq_u8(x.0, tables.quote_ch),
                vceqq_u8(x.1, tables.quote_ch),
                vceqq_u8(x.2, tables.quote_ch),
                vceqq_u8(x.3, tables.quote_ch),
            );
            let backslash = neon_movemask_bulk(
                vceqq_u8(x.0, tables.bs_ch),
                vceqq_u8(x.1, tables.bs_ch),
                vceqq_u8(x.2, tables.bs_ch),
                vceqq_u8(x.3, tables.bs_ch),
            );
            let lteq_1f = neon_movemask_bulk(le0, le1, le2, le3);
            let open_raw = neon_movemask_bulk(
                vceqq_u8(c0, tables.open_ch),
                vceqq_u8(c1, tables.open_ch),
                vceqq_u8(c2, tables.open_ch),
                vceqq_u8(c3, tables.open_ch),
            );
            let close_raw = neon_movemask_bulk(
                vceqq_u8(c0, tables.close_ch),
                vceqq_u8(c1, tables.close_ch),
                vceqq_u8(c2, tables.close_ch),
                vceqq_u8(c3, tables.close_ch),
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
        }
        at += BLOCK;
    }

    if unsafe { vmaxvq_u8(non_ascii_v) } >= 0x80 {
        out.has_non_ascii = true;
    }

    if at < bytes.len() {
        super::finish_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Token-only ARM64 NEON Stage-1 scan into `out.tokens` without bitmask stores.
pub fn scan_tokens_only_neon_into(bytes: &[u8], out: &mut CompactIndex) {
    if bytes.len() < 64 {
        super::scan_tokens_only_scalar_into(bytes, out);
        return;
    }
    out.reset_tokens_only_for_len(bytes.len());
    let tok_base = out.tokens.as_mut_ptr();
    let mut tok_tail = tok_base;

    // SAFETY: ARM64 `neon` feature is active.
    let tables = unsafe { TablesNeon::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let x = vld4q_u8(bytes.as_ptr().add(at));

            let lo0 = vandq_u8(x.0, tables.nibble_mask);
            let lo1 = vandq_u8(x.1, tables.nibble_mask);
            let lo2 = vandq_u8(x.2, tables.nibble_mask);
            let lo3 = vandq_u8(x.3, tables.nibble_mask);

            let ws_v0 = vceqq_u8(x.0, vqtbl1q_u8(tables.ws, lo0));
            let ws_v1 = vceqq_u8(x.1, vqtbl1q_u8(tables.ws, lo1));
            let ws_v2 = vceqq_u8(x.2, vqtbl1q_u8(tables.ws, lo2));
            let ws_v3 = vceqq_u8(x.3, vqtbl1q_u8(tables.ws, lo3));

            let c0 = vorrq_u8(x.0, tables.bit20);
            let c1 = vorrq_u8(x.1, tables.bit20);
            let c2 = vorrq_u8(x.2, tables.bit20);
            let c3 = vorrq_u8(x.3, tables.bit20);

            let le0 = vcleq_u8(x.0, tables.ctrl_limit);
            let le1 = vcleq_u8(x.1, tables.ctrl_limit);
            let le2 = vcleq_u8(x.2, tables.ctrl_limit);
            let le3 = vcleq_u8(x.3, tables.ctrl_limit);

            let op_v0 = vbicq_u8(vceqq_u8(c0, vqtbl1q_u8(tables.op, lo0)), le0);
            let op_v1 = vbicq_u8(vceqq_u8(c1, vqtbl1q_u8(tables.op, lo1)), le1);
            let op_v2 = vbicq_u8(vceqq_u8(c2, vqtbl1q_u8(tables.op, lo2)), le2);
            let op_v3 = vbicq_u8(vceqq_u8(c3, vqtbl1q_u8(tables.op, lo3)), le3);

            let ws = neon_movemask_bulk(ws_v0, ws_v1, ws_v2, ws_v3);
            let op = neon_movemask_bulk(op_v0, op_v1, op_v2, op_v3);
            let quote = neon_movemask_bulk(
                vceqq_u8(x.0, tables.quote_ch),
                vceqq_u8(x.1, tables.quote_ch),
                vceqq_u8(x.2, tables.quote_ch),
                vceqq_u8(x.3, tables.quote_ch),
            );
            let backslash = neon_movemask_bulk(
                vceqq_u8(x.0, tables.bs_ch),
                vceqq_u8(x.1, tables.bs_ch),
                vceqq_u8(x.2, tables.bs_ch),
                vceqq_u8(x.3, tables.bs_ch),
            );
            let lteq_1f = neon_movemask_bulk(le0, le1, le2, le3);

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
            // SAFETY: `tokens` pre-reserved `bytes.len() + 66` and inside `unsafe`.
            write_indices_neon_ptr(&mut tok_tail, at as u32, tokens_mask);
        }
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

/// Slim interleaved bitmask ARM64 NEON Stage-1 scan into [`super::SlimBitmasks`].
pub fn scan_slim_bitmasks_neon_into(bytes: &[u8], out: &mut super::SlimBitmasks) {
    if bytes.len() < 64 {
        super::scan_slim_bitmasks_scalar_into(bytes, out);
        return;
    }
    out.reset_for_len(bytes.len());

    // SAFETY: ARM64 `neon` feature is active.
    let tables = unsafe { TablesNeon::new() };
    let mut carry = super::Carry::default();
    let mut prev_scalar: u64 = 0;
    let mut bs_acc: u64 = 0;
    let mut ctrl_acc: u64 = 0;
    let mut at = 0usize;

    while at + BLOCK <= bytes.len() {
        // SAFETY: `at + 64 <= bytes.len()`.
        unsafe {
            let x = vld4q_u8(bytes.as_ptr().add(at));

            let lo0 = vandq_u8(x.0, tables.nibble_mask);
            let lo1 = vandq_u8(x.1, tables.nibble_mask);
            let lo2 = vandq_u8(x.2, tables.nibble_mask);
            let lo3 = vandq_u8(x.3, tables.nibble_mask);

            let ws_v0 = vceqq_u8(x.0, vqtbl1q_u8(tables.ws, lo0));
            let ws_v1 = vceqq_u8(x.1, vqtbl1q_u8(tables.ws, lo1));
            let ws_v2 = vceqq_u8(x.2, vqtbl1q_u8(tables.ws, lo2));
            let ws_v3 = vceqq_u8(x.3, vqtbl1q_u8(tables.ws, lo3));

            let c0 = vorrq_u8(x.0, tables.bit20);
            let c1 = vorrq_u8(x.1, tables.bit20);
            let c2 = vorrq_u8(x.2, tables.bit20);
            let c3 = vorrq_u8(x.3, tables.bit20);

            let le0 = vcleq_u8(x.0, tables.ctrl_limit);
            let le1 = vcleq_u8(x.1, tables.ctrl_limit);
            let le2 = vcleq_u8(x.2, tables.ctrl_limit);
            let le3 = vcleq_u8(x.3, tables.ctrl_limit);

            let op_v0 = vbicq_u8(vceqq_u8(c0, vqtbl1q_u8(tables.op, lo0)), le0);
            let op_v1 = vbicq_u8(vceqq_u8(c1, vqtbl1q_u8(tables.op, lo1)), le1);
            let op_v2 = vbicq_u8(vceqq_u8(c2, vqtbl1q_u8(tables.op, lo2)), le2);
            let op_v3 = vbicq_u8(vceqq_u8(c3, vqtbl1q_u8(tables.op, lo3)), le3);

            let ws = neon_movemask_bulk(ws_v0, ws_v1, ws_v2, ws_v3);
            let op = neon_movemask_bulk(op_v0, op_v1, op_v2, op_v3);
            let quote = neon_movemask_bulk(
                vceqq_u8(x.0, tables.quote_ch),
                vceqq_u8(x.1, tables.quote_ch),
                vceqq_u8(x.2, tables.quote_ch),
                vceqq_u8(x.3, tables.quote_ch),
            );
            let backslash = neon_movemask_bulk(
                vceqq_u8(x.0, tables.bs_ch),
                vceqq_u8(x.1, tables.bs_ch),
                vceqq_u8(x.2, tables.bs_ch),
                vceqq_u8(x.3, tables.bs_ch),
            );
            let lteq_1f = neon_movemask_bulk(le0, le1, le2, le3);
            let open_raw = neon_movemask_bulk(
                vceqq_u8(c0, tables.open_ch),
                vceqq_u8(c1, tables.open_ch),
                vceqq_u8(c2, tables.open_ch),
                vceqq_u8(c3, tables.open_ch),
            );
            let close_raw = neon_movemask_bulk(
                vceqq_u8(c0, tables.close_ch),
                vceqq_u8(c1, tables.close_ch),
                vceqq_u8(c2, tables.close_ch),
                vceqq_u8(c3, tables.close_ch),
            );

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
        }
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
