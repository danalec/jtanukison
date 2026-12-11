// SPDX-License-Identifier: Apache-2.0

//! ARM64 NEON Stage-1 JSON scanner (`vld4q_u8` + `vqtbl1q_u8` + `neon_movemask_bulk`).
use super::{
    OP_SHUFTI, RawBlock, ScanSink, StructuralIndex, StructuralSink, WS_SHUFTI, compute_and_emit,
    finish_tail, prefix_xor, write_indices_scalar_ptr,
};
use core::arch::aarch64::*;
#[inline(always)]
pub(crate) unsafe fn neon_movemask_bulk(
    p0: uint8x16_t,
    p1: uint8x16_t,
    p2: uint8x16_t,
    p3: uint8x16_t,
) -> u64 {
    unsafe {
        let t0 = vsriq_n_u8::<1>(p1, p0);
        let t1 = vsriq_n_u8::<1>(p3, p2);
        let t2 = vsriq_n_u8::<2>(t1, t0);
        let t3 = vsriq_n_u8::<4>(t2, t2);
        vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
            t3,
        ))))
    }
}
struct TablesNeon {
    ws: uint8x16_t,
    op: uint8x16_t,
    nib: uint8x16_t,
    ctrl: uint8x16_t,
    bit20: uint8x16_t,
    q: uint8x16_t,
    bs: uint8x16_t,
    open: uint8x16_t,
    close: uint8x16_t,
}
impl TablesNeon {
    #[inline]
    unsafe fn new() -> Self {
        unsafe {
            Self {
                ws: vld1q_u8(WS_SHUFTI.as_ptr()),
                op: vld1q_u8(OP_SHUFTI.as_ptr()),
                nib: vdupq_n_u8(0x0F),
                ctrl: vdupq_n_u8(0x1F),
                bit20: vdupq_n_u8(0x20),
                q: vdupq_n_u8(b'"'),
                bs: vdupq_n_u8(b'\\'),
                open: vdupq_n_u8(b'{'),
                close: vdupq_n_u8(b'}'),
            }
        }
    }
    #[inline(always)]
    unsafe fn classify64(&self, ptr: *const u8, braces: bool, non_ascii: bool) -> RawBlock {
        unsafe {
            let x = vld4q_u8(ptr);
            let lo = (
                vandq_u8(x.0, self.nib),
                vandq_u8(x.1, self.nib),
                vandq_u8(x.2, self.nib),
                vandq_u8(x.3, self.nib),
            );
            let eq4 = |a: (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t), k: uint8x16_t| {
                neon_movemask_bulk(
                    vceqq_u8(a.0, k),
                    vceqq_u8(a.1, k),
                    vceqq_u8(a.2, k),
                    vceqq_u8(a.3, k),
                )
            };
            let ws = neon_movemask_bulk(
                vceqq_u8(x.0, vqtbl1q_u8(self.ws, lo.0)),
                vceqq_u8(x.1, vqtbl1q_u8(self.ws, lo.1)),
                vceqq_u8(x.2, vqtbl1q_u8(self.ws, lo.2)),
                vceqq_u8(x.3, vqtbl1q_u8(self.ws, lo.3)),
            );
            let c = (
                vorrq_u8(x.0, self.bit20),
                vorrq_u8(x.1, self.bit20),
                vorrq_u8(x.2, self.bit20),
                vorrq_u8(x.3, self.bit20),
            );
            let le = (
                vcleq_u8(x.0, self.ctrl),
                vcleq_u8(x.1, self.ctrl),
                vcleq_u8(x.2, self.ctrl),
                vcleq_u8(x.3, self.ctrl),
            );
            let op = neon_movemask_bulk(
                vbicq_u8(vceqq_u8(c.0, vqtbl1q_u8(self.op, lo.0)), le.0),
                vbicq_u8(vceqq_u8(c.1, vqtbl1q_u8(self.op, lo.1)), le.1),
                vbicq_u8(vceqq_u8(c.2, vqtbl1q_u8(self.op, lo.2)), le.2),
                vbicq_u8(vceqq_u8(c.3, vqtbl1q_u8(self.op, lo.3)), le.3),
            );
            let xs = (x.0, x.1, x.2, x.3);
            let na =
                non_ascii && vmaxvq_u8(vorrq_u8(vorrq_u8(x.0, x.1), vorrq_u8(x.2, x.3))) >= 0x80;
            (
                [
                    ws,
                    op,
                    eq4(xs, self.q),
                    eq4(xs, self.bs),
                    neon_movemask_bulk(le.0, le.1, le.2, le.3),
                    if braces { eq4(c, self.open) } else { 0 },
                    if braces { eq4(c, self.close) } else { 0 },
                ],
                na,
            )
        }
    }
}
pub fn scan_neon(bytes: &[u8]) -> StructuralIndex {
    let mut out = None;
    scan_sink(bytes, StructuralSink::new(&mut out, bytes.len()));
    out.unwrap()
}
pub(crate) fn scan_sink<S: ScanSink>(bytes: &[u8], mut sink: S) {
    if bytes.len() < 64 {
        finish_tail(sink, bytes, 0, super::Carry::default(), 0);
        return;
    }
    let (tables, mut carry, mut prev_scalar, mut at) = (
        unsafe { TablesNeon::new() },
        super::Carry::default(),
        0u64,
        0usize,
    );
    while at + 64 <= bytes.len() {
        let raw = unsafe {
            tables.classify64(bytes.as_ptr().add(at), S::NEEDS_BRACES, S::NEEDS_NON_ASCII)
        };
        compute_and_emit(
            &mut sink,
            at,
            raw,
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
