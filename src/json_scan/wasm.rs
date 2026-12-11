// SPDX-License-Identifier: Apache-2.0

//! WebAssembly `simd128` Stage-1 JSON scanner (four 16-byte loads folded into 64-byte blocks).
use super::{
    ScanSink, StructuralIndex, StructuralSink, compute_and_emit, finish_tail, fold4_block,
    prefix_xor, write_indices_scalar_ptr,
};
use core::arch::wasm32::*;
const WS_TABLE: v128 = u8x16(
    b' ', 100, 100, 100, 17, 100, 113, 2, 100, b'\t', b'\n', 112, 100, b'\r', 100, 100,
);
const OP_TABLE: v128 = u8x16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b':', b'{', b',', b'}', 0, 0);
#[inline(always)]
unsafe fn classify16(ptr: *const u8, braces: bool, non_ascii: bool) -> ([u16; 7], v128) {
    let v = unsafe { v128_load(ptr as _) };
    let lo_nib = v128_and(v, u8x16_splat(0x0F));
    let ws = u8x16_eq(v, u8x16_swizzle(WS_TABLE, lo_nib));
    let curl = v128_or(v, u8x16_splat(0x20));
    let lteq_1f = u8x16_le(v, u8x16_splat(0x1F));
    let op = v128_andnot(u8x16_eq(curl, u8x16_swizzle(OP_TABLE, lo_nib)), lteq_1f);
    let (open_raw, close_raw) = if braces {
        (
            u8x16_bitmask(u8x16_eq(curl, u8x16_splat(b'{'))),
            u8x16_bitmask(u8x16_eq(curl, u8x16_splat(b'}'))),
        )
    } else {
        (0, 0)
    };
    (
        [
            u8x16_bitmask(ws),
            u8x16_bitmask(op),
            u8x16_bitmask(u8x16_eq(v, u8x16_splat(b'"'))),
            u8x16_bitmask(u8x16_eq(v, u8x16_splat(b'\\'))),
            u8x16_bitmask(lteq_1f),
            open_raw,
            close_raw,
        ],
        if non_ascii { v } else { u8x16_splat(0) },
    )
}
pub fn scan_wasm(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    scan_sink(bytes, StructuralSink::new(&mut out, bytes.len()));
    out.unwrap()
}
pub(crate) fn scan_sink<S: ScanSink>(bytes: &[u8], mut sink: S) {
    if bytes.len() < 64 {
        finish_tail(sink, bytes, 0, super::Carry::default(), 0);
        return;
    }
    let (mut carry, mut prev_scalar, mut at) = (super::Carry::default(), 0u64, 0usize);
    while at + 64 <= bytes.len() {
        let (q0, q1, q2, q3) = unsafe {
            let base = bytes.as_ptr().add(at);
            (
                classify16(base, S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                classify16(base.add(16), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                classify16(base.add(32), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
                classify16(base.add(48), S::NEEDS_BRACES, S::NEEDS_NON_ASCII),
            )
        };
        let na = S::NEEDS_NON_ASCII
            && u8x16_bitmask(v128_or(v128_or(q0.1, q1.1), v128_or(q2.1, q3.1))) != 0;
        compute_and_emit(
            &mut sink,
            at,
            fold4_block([q0.0, q1.0, q2.0, q3.0], na),
            !0u64,
            &mut carry,
            &mut prev_scalar,
            prefix_xor,
            |t, i, b| unsafe { write_indices_scalar_ptr(t, i, b) },
        );
        at += 64;
    }
    finish_tail(sink, bytes, at, carry, prev_scalar);
}
