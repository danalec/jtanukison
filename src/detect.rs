// SPDX-License-Identifier: Apache-2.0

//! Runtime CPU feature probing via CPUID and XGETBV, cached in one atomic word (`no_std`).
/// One of the three x86_64 CPU tiers for runtime target selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuTier {
    Portable,
    Avx2,
    Znver4,
}
impl CpuTier {
    pub const ALL: [CpuTier; 3] = [CpuTier::Portable, CpuTier::Avx2, CpuTier::Znver4];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Znver4 => "znver4",
        }
    }
    pub fn parse(word: &str) -> Option<CpuTier> {
        Self::ALL
            .into_iter()
            .find(|&tier| word.eq_ignore_ascii_case(tier.name()))
    }
}
/// Decoded host CPU capabilities evaluated by [`decide_tier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuProfile {
    pub authentic_amd: bool,
    pub family: u32,
    pub v3: bool,
    pub zen_avx512: bool,
}
/// Select the fastest x86_64 build tier safe to run for `cpu`.
pub const fn decide_tier(cpu: CpuProfile) -> CpuTier {
    if !cpu.v3 {
        CpuTier::Portable
    } else if cpu.authentic_amd && cpu.family >= 0x19 && cpu.zen_avx512 {
        CpuTier::Znver4
    } else {
        CpuTier::Avx2
    }
}
/// Probe host CPU vendor/family/ISA capabilities and OS XCR0 state.
pub fn probe_profile() -> CpuProfile {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        x86::probe_profile()
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        CpuProfile::default()
    }
}
/// Query the running CPU and return its optimal release tier.
pub fn cpu_tier() -> CpuTier {
    decide_tier(probe_profile())
}
macro_rules! feature_fn {
    ($(#[doc = $doc:expr] $vis:vis fn $name:ident($arch:meta) => $bit:ident;)*) => {$(
        #[doc = $doc] #[inline]
        $vis fn $name() -> bool {
            #[cfg($arch)] { x86::has(x86::$bit) }
            #[cfg(not($arch))] { false }
        }
    )*};
}
feature_fn! {
    #[doc = "Whether this CPU can run the AVX2 path."] pub fn avx2(any(target_arch = "x86_64", target_arch = "x86")) => F_AVX2;
    #[doc = "Whether this CPU can run the AVX-512 byte-and-word path."] pub fn avx512bw(target_arch = "x86_64") => F_AVX512BW;
    #[doc = "Whether this CPU supports AVX-512 VBMI2 + BW + VL (with OS ZMM state)."] pub fn avx512vbmi2(target_arch = "x86_64") => F_AVX512VBMI2;
    #[doc = "Whether this CPU can run the carry-less multiply."] pub fn pclmulqdq(any(target_arch = "x86_64", target_arch = "x86")) => F_PCLMULQDQ;
    #[doc = "Whether this CPU can run the SHA-256 hardware path."] pub fn sha(any(target_arch = "x86_64", target_arch = "x86")) => F_SHA;
    #[doc = "Whether this CPU supports SSSE3 (`CPUID.(EAX=1):ECX[9]`)."] pub fn ssse3(any(target_arch = "x86_64", target_arch = "x86")) => F_SSSE3;
    #[doc = "Whether this CPU can run the SSE4.1 instructions."] pub fn sse4_1(any(target_arch = "x86_64", target_arch = "x86")) => F_SSE4_1;
    #[doc = "Whether this CPU supports SSE4.2 (`CPUID.(EAX=1):ECX[20]`)."] pub fn sse4_2(any(target_arch = "x86_64", target_arch = "x86")) => F_SSE4_2;
    #[doc = "Whether this CPU supports hardware `popcnt`, `bmi1`, `bmi2`, and `lzcnt`."] pub fn bmi2_popcnt(any(target_arch = "x86_64", target_arch = "x86")) => F_BMI2_POPCNT;
    #[doc = "Internal: AVX-512F + BW + DQ + VL with OS ZMM state."] pub(crate) fn avx512dq_vl(target_arch = "x86_64") => F_AVX512DQ_VL;
}
/// Whether this CPU can run the AVX-512 JSON scanner (`avx512vbmi2` + `pclmulqdq`).
pub fn avx512_json() -> bool {
    avx512vbmi2() && pclmulqdq()
}
/// Whether this CPU supports the full SSE4.2 JSON kernel (`ssse3` + `sse4.1` + `sse4.2`).
pub fn sse42_json() -> bool {
    ssse3() && sse4_1() && sse4_2()
}
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod x86 {
    use crate::x86_arch::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicU32, Ordering};
    const INIT: u32 = 1 << 0;
    pub(super) const F_AVX2: u32 = 1 << 1;
    pub(super) const F_AVX512BW: u32 = 1 << 2;
    pub(super) const F_AVX512VBMI2: u32 = 1 << 3;
    pub(super) const F_PCLMULQDQ: u32 = 1 << 4;
    pub(super) const F_SHA: u32 = 1 << 5;
    pub(super) const F_SSSE3: u32 = 1 << 6;
    pub(super) const F_SSE4_1: u32 = 1 << 7;
    pub(super) const F_SSE4_2: u32 = 1 << 8;
    pub(super) const F_BMI2_POPCNT: u32 = 1 << 9;
    pub(super) const F_AVX512DQ_VL: u32 = 1 << 10;
    static FEATURES: AtomicU32 = AtomicU32::new(0);
    #[target_feature(enable = "xsave")]
    unsafe fn xgetbv0() -> u64 {
        unsafe { _xgetbv(0) }
    }
    #[allow(unused_unsafe)]
    fn read_cpuid() -> (bool, u32, u32, u32, u32, u32, u32, bool, bool, bool) {
        let v = unsafe { __cpuid(0) };
        let amd = v.ebx == 0x6874_7541 && v.edx == 0x6974_6e65 && v.ecx == 0x444d_4163;
        let l1 = unsafe { __cpuid(1) };
        let (ymm, zmm) = if l1.ecx & (1 << 27) != 0 {
            let x = unsafe { xgetbv0() };
            ((x & 0b110) == 0b110, (x & 0b1110_0110) == 0b1110_0110)
        } else {
            (false, false)
        };
        let (e7_a, e7_b, e7_c) = if v.eax >= 7 {
            let r = unsafe { __cpuid_count(7, 0) };
            (r.eax, r.ebx, r.ecx)
        } else {
            (0, 0, 0)
        };
        let e7s1_a = if v.eax >= 7 && e7_a >= 1 {
            unsafe { __cpuid_count(7, 1) }.eax
        } else {
            0
        };
        let lzcnt = unsafe { __cpuid(0x8000_0000) }.eax >= 0x8000_0001
            && unsafe { __cpuid(0x8000_0001) }.ecx & (1 << 5) != 0;
        (
            amd, v.eax, l1.eax, l1.ecx, e7_b, e7_c, e7s1_a, lzcnt, ymm, zmm,
        )
    }
    #[cold]
    fn init_features() -> u32 {
        let (_, max_leaf, _, e1, e7_b, e7_c, _, lzcnt, ymm, zmm) = read_cpuid();
        let bit = |r: u32, b: u8| r & (1 << b) != 0;
        let (avx, bmi2_pop) = (
            bit(e1, 28),
            bit(e1, 23) && bit(e7_b, 3) && bit(e7_b, 8) && lzcnt,
        );
        let zmm_ok = max_leaf >= 7 && avx && zmm && bit(e7_b, 16) && bit(e7_b, 30);
        let mut bits = INIT;
        for (cond, flag) in [
            (bit(e1, 1), F_PCLMULQDQ),
            (bit(e1, 9), F_SSSE3),
            (bit(e1, 19), F_SSE4_1),
            (bit(e1, 20), F_SSE4_2),
            (max_leaf >= 7 && bit(e7_b, 29), F_SHA),
            (max_leaf >= 7 && avx && ymm && bit(e7_b, 5), F_AVX2),
            (max_leaf >= 7 && bmi2_pop, F_BMI2_POPCNT),
            (zmm_ok, F_AVX512BW),
            (
                zmm_ok && bmi2_pop && bit(e7_b, 31) && bit(e7_c, 6),
                F_AVX512VBMI2,
            ),
            (zmm_ok && bit(e7_b, 17) && bit(e7_b, 31), F_AVX512DQ_VL),
        ] {
            if cond {
                bits |= flag;
            }
        }
        FEATURES.store(bits, Ordering::Relaxed);
        bits
    }
    #[inline(always)]
    pub(super) fn has(bit: u32) -> bool {
        let mut f = FEATURES.load(Ordering::Relaxed);
        if (f & INIT) == 0 {
            f = init_features();
        }
        (f & bit) != 0
    }
    pub(super) fn probe_profile() -> super::CpuProfile {
        let (authentic_amd, _, l1_eax, e1, e7_b, e7_c, e7s1_a, lzcnt, ymm, zmm) = read_cpuid();
        let bf = (l1_eax >> 8) & 0xF;
        let family = if bf == 0xF {
            bf + ((l1_eax >> 20) & 0xFF)
        } else {
            bf
        };
        let all = |r: u32, bs: &[u8]| bs.iter().all(|&b| r & (1 << b) != 0);
        let v3 =
            all(e1, &[9, 19, 20, 23, 12, 22, 29, 26, 28]) && all(e7_b, &[3, 5, 8]) && lzcnt && ymm;
        let zen_avx512 = all(e7_b, &[16, 17, 28, 30, 31])
            && all(e7_c, &[1, 6, 8, 9, 10, 11, 12, 14])
            && (e7s1_a & (1 << 5) != 0)
            && zmm;
        super::CpuProfile {
            authentic_amd,
            family,
            v3,
            zen_avx512,
        }
    }
}
#[cfg(test)]
mod tests {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    #[test]
    fn the_probe_agrees_with_the_standard_library() {
        use std::is_x86_feature_detected as d;
        assert_eq!(super::avx2(), d!("avx2"));
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(super::avx512bw(), d!("avx512bw"));
            assert_eq!(
                super::avx512vbmi2(),
                d!("avx512vbmi2") && d!("avx512bw") && d!("avx512vl")
            );
            assert_eq!(
                super::avx512dq_vl(),
                d!("avx512dq") && d!("avx512bw") && d!("avx512vl")
            );
        }
        assert_eq!(super::pclmulqdq(), d!("pclmulqdq"));
        assert_eq!(super::sha(), d!("sha"));
        assert_eq!(super::ssse3(), d!("ssse3"));
        assert_eq!(super::sse4_1(), d!("sse4.1"));
        assert_eq!(super::sse4_2(), d!("sse4.2"));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    #[test]
    fn the_probe_agrees_with_the_standard_library() {
        #[rustfmt::skip]
        let fns: [fn() -> bool; 10] = [super::avx2, super::avx512bw, super::avx512vbmi2, super::avx512_json, super::pclmulqdq, super::sha, super::ssse3, super::sse4_1, super::sse4_2, super::sse42_json];
        for f in fns {
            assert!(!f());
        }
    }
    #[test]
    fn the_cached_answer_is_the_same_every_time() {
        #[rustfmt::skip]
        let fns: [fn() -> bool; 6] = [super::avx2, super::avx512bw, super::sha, super::ssse3, super::sse4_1, super::sse4_2];
        for f in fns {
            let first = f();
            for _ in 0..8 {
                assert_eq!(f(), first);
            }
        }
    }
    #[test]
    fn decide_tier_selects_znver4_avx2_or_portable() {
        use super::{CpuProfile, CpuTier, decide_tier};
        for (authentic_amd, family, v3, zen_avx512, want) in [
            (true, 0x19, true, true, CpuTier::Znver4),
            (false, 0x06, true, true, CpuTier::Avx2),
            (true, 0x19, false, true, CpuTier::Portable),
        ] {
            assert_eq!(
                decide_tier(CpuProfile {
                    authentic_amd,
                    family,
                    v3,
                    zen_avx512
                }),
                want
            );
        }
        assert_eq!(
            (CpuTier::parse("ZnVeR4"), CpuTier::parse("unknown")),
            (Some(CpuTier::Znver4), None)
        );
    }
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn probe_profile_v3_agrees_with_std() {
        use std::is_x86_feature_detected as d;
        assert_eq!(
            super::probe_profile().v3,
            d!("ssse3")
                && d!("sse4.1")
                && d!("sse4.2")
                && d!("popcnt")
                && d!("fma")
                && d!("movbe")
                && d!("f16c")
                && d!("xsave")
                && d!("avx")
                && d!("bmi1")
                && d!("avx2")
                && d!("bmi2")
                && d!("lzcnt")
        );
    }
}
