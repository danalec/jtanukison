// SPDX-License-Identifier: Apache-2.0

//! Open-addressed string interning hash index for `Arena` and `FlatArena` (`#![no_std]` + `alloc`).
use alloc::{string::String, vec::Vec};
use core::fmt;
#[derive(Clone, Copy)]
struct Slot {
    hash: u64,
    index: usize,
}
impl Slot {
    const FREE_INDEX: usize = usize::MAX;
    const FREE: Self = Self {
        hash: 0,
        index: Self::FREE_INDEX,
    };
}
/// Pre-hashed lookup key for repeated `object_get_known` / `FlatArena::get_known` queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownKey<'a> {
    pub(crate) key: &'a str,
    pub(crate) hash: u64,
}
impl<'a> KnownKey<'a> {
    pub fn new(key: &'a str) -> Self {
        Self {
            key,
            hash: hash_bytes(key.as_bytes()),
        }
    }
    pub fn as_str(&self) -> &'a str {
        self.key
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
}
impl<'a> From<&'a str> for KnownKey<'a> {
    fn from(key: &'a str) -> Self {
        Self::new(key)
    }
}
/// Open-addressed hash index from strings to arena indices (`slots.len()` is a power of two or `0`).
#[derive(Clone, Default)]
pub(crate) struct StringIndex {
    slots: Vec<Slot>,
    len: usize,
}
impl fmt::Debug for StringIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StringIndex")
            .field("len", &self.len)
            .field("slots", &self.slots.len())
            .finish()
    }
}
impl StringIndex {
    const MIN_SLOTS: usize = 8;
    #[inline]
    pub(crate) fn hash_of(&self, bytes: &[u8]) -> u64 {
        hash_bytes(bytes)
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub(crate) fn reset_with_cap(&mut self, expected_entries: usize) {
        let want = Self::slots_for(expected_entries);
        self.slots.clear();
        self.slots.resize(want, Slot::FREE);
        self.len = 0;
    }
    pub(crate) fn reserve(&mut self, n: usize) {
        let want = self.len.saturating_add(n);
        if want.saturating_mul(2) > self.slots.len() {
            self.rehash(Self::slots_for(want));
        }
    }
    fn slots_for(n: usize) -> usize {
        let mut s = Self::MIN_SLOTS;
        while s < n.saturating_mul(2) {
            s = s.saturating_mul(2);
        }
        s
    }
    fn rehash(&mut self, slots: usize) {
        let old = core::mem::replace(&mut self.slots, alloc::vec![Slot::FREE; slots]);
        self.len = 0;
        for s in old {
            if s.index != Slot::FREE_INDEX {
                self.place(s.hash, s.index);
            }
        }
    }
    #[inline(always)]
    fn mask(&self) -> usize {
        debug_assert!(!self.slots.is_empty());
        self.slots.len() - 1
    }
    #[inline]
    fn place(&mut self, hash: u64, index: usize) {
        let (mask, mut slot) = (self.mask(), (hash as usize) & self.mask());
        loop {
            if self.slots[slot].index == Slot::FREE_INDEX {
                self.slots[slot] = Slot { hash, index };
                self.len += 1;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }
    #[inline(always)]
    pub(crate) fn lookup_with<'a, F>(&self, hash: u64, probe: &[u8], get: F) -> Option<usize>
    where
        F: Fn(usize) -> &'a [u8],
    {
        if self.is_empty() {
            return None;
        }
        let (mask, mut slot) = (self.mask(), (hash as usize) & self.mask());
        loop {
            let entry = unsafe { *self.slots.get_unchecked(slot) };
            if entry.index == Slot::FREE_INDEX {
                return None;
            }
            if entry.hash == hash && get(entry.index) == probe {
                return Some(entry.index);
            }
            slot = (slot + 1) & mask;
        }
    }
    #[inline]
    pub(crate) fn lookup(&self, hash: u64, probe: &str, strings: &[String]) -> Option<usize> {
        self.lookup_with(hash, probe.as_bytes(), |i| strings[i].as_bytes())
    }
    #[inline]
    pub(crate) fn insert(&mut self, hash: u64, index: usize) {
        if (self.len + 1).saturating_mul(2) > self.slots.len() {
            self.rehash(Self::slots_for(self.len + 1));
        }
        self.place(hash, index);
    }
}
const MIX_A: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_B: u64 = 0xC2B2_AE3D_27D4_EB4F;
#[cfg(feature = "std")]
static PROCESS_SEEDS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
#[cfg(feature = "std")]
#[inline]
fn process_seeds() -> (u64, u64) {
    *PROCESS_SEEDS.get_or_init(|| {
        use core::hash::BuildHasher;
        let rs = std::collections::hash_map::RandomState::new();
        (rs.hash_one(MIX_A) | 1, rs.hash_one(MIX_B) | 1)
    })
}
#[cfg(not(feature = "std"))]
#[inline]
const fn process_seeds() -> (u64, u64) {
    (MIX_A, MIX_B)
}
#[inline(always)]
fn read_tail_u64(rest: &[u8]) -> u64 {
    let n = rest.len();
    unsafe {
        match n {
            0 => 0,
            1 => u64::from(*rest.get_unchecked(0)),
            2 => u64::from(u16::from_le_bytes([
                *rest.get_unchecked(0),
                *rest.get_unchecked(1),
            ])),
            3 => {
                u64::from(u16::from_le_bytes([
                    *rest.get_unchecked(0),
                    *rest.get_unchecked(1),
                ])) | (u64::from(*rest.get_unchecked(2)) << 16)
            }
            _ => {
                let lo = u32::from_le_bytes((rest.as_ptr() as *const [u8; 4]).read_unaligned());
                let hi = u32::from_le_bytes(
                    (rest.as_ptr().add(n - 4) as *const [u8; 4]).read_unaligned(),
                );
                u64::from(lo) | (u64::from(hi) << ((n - 4) * 8))
            }
        }
    }
}
/// Fast 128-bit multiply-xor-fold hash of `bytes` using process-wide seeds.
#[inline]
pub(crate) fn hash_bytes(bytes: &[u8]) -> u64 {
    let (seed_a, seed_b) = process_seeds();
    let (mut hash, mut p, mut rem) = (
        seed_a ^ (bytes.len() as u64).wrapping_mul(seed_b),
        bytes.as_ptr(),
        bytes.len(),
    );
    while rem >= 8 {
        let word = u64::from_le(unsafe { (p as *const u64).read_unaligned() });
        hash = mix(hash ^ word, seed_b);
        p = unsafe { p.add(8) };
        rem -= 8;
    }
    if rem != 0 {
        hash = mix(
            hash ^ read_tail_u64(unsafe { core::slice::from_raw_parts(p, rem) }),
            (rem as u64) ^ seed_a,
        );
    }
    finish(hash, seed_a, seed_b)
}
#[inline(always)]
fn mix(x: u64, y: u64) -> u64 {
    let full = (x as u128).wrapping_mul(y as u128);
    (full as u64) ^ ((full >> 64) as u64)
}
#[inline(always)]
fn finish(mut hash: u64, seed_a: u64, seed_b: u64) -> u64 {
    hash ^= hash >> 32;
    hash = hash.wrapping_mul(seed_a);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(seed_b);
    hash ^ (hash >> 32)
}
#[cfg(test)]
mod tests {
    use super::StringIndex;
    use alloc::{string::String, vec::Vec};
    use std::collections::{HashMap, HashSet};
    #[cfg(test)]
    impl StringIndex {
        fn new() -> Self {
            Self::default()
        }
        fn len(&self) -> usize {
            self.len
        }
        fn slots_len(&self) -> usize {
            self.slots.len()
        }
    }
    fn keys(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("key_{i:06}")).collect()
    }
    fn build(keys: &[String]) -> (StringIndex, Vec<String>) {
        let mut index = StringIndex::new();
        let strings: Vec<_> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| {
                index.insert(index.hash_of(k.as_bytes()), i);
                k.clone()
            })
            .collect();
        (index, strings)
    }
    #[test]
    fn lookup_growth_and_collisions() {
        for n in [1_000usize, 20_000] {
            let ks = keys(n);
            let (idx, ss) = build(&ks);
            assert_eq!(idx.len(), ks.len());
            for (i, k) in ks.iter().enumerate() {
                assert_eq!(idx.lookup(idx.hash_of(k.as_bytes()), k, &ss), Some(i));
            }
        }
        let (i64, s64) = build(&keys(64));
        for m in ["", "key", "key_000064", "KEY_000001", "key_000001 "] {
            assert_eq!(i64.lookup(i64.hash_of(m.as_bytes()), m, &s64), None);
        }
        let ks2k = keys(2_000);
        let o: HashMap<&str, usize> = ks2k
            .iter()
            .enumerate()
            .map(|(i, k)| (k.as_str(), i))
            .collect();
        let (i2k, s2k) = build(&ks2k);
        assert_eq!(i2k.len(), o.len());
        for (k, w) in &o {
            assert_eq!(i2k.lookup(i2k.hash_of(k.as_bytes()), k, &s2k), Some(*w));
        }
        let used: HashSet<u64> = keys(4096)
            .iter()
            .map(|k| i2k.hash_of(k.as_bytes()) & 0xFFF)
            .collect();
        assert!(used.len() > 2_000, "buckets={}", used.len());
    }
    #[test]
    fn hash_collisions_load_factor_and_cross_thread() {
        let (mut idx, mut ss) = (StringIndex::new(), Vec::new());
        let kw = [
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        ];
        for (i, k) in kw.iter().enumerate() {
            idx.insert(42, i);
            ss.push(String::from(*k));
            if i == 1 {
                assert_eq!(
                    (
                        idx.len(),
                        idx.lookup(42, "alpha", &ss),
                        idx.lookup(42, "beta", &ss),
                        idx.lookup(42, "gamma", &ss)
                    ),
                    (2, Some(0), Some(1), None)
                );
            }
        }
        assert!(
            idx.slots_len() > 8 && idx.len() == ss.len() && idx.lookup(42, "absent", &ss).is_none()
        );
        for (i, k) in ss.iter().enumerate() {
            assert_eq!(idx.lookup(42, k, &ss), Some(i));
        }
        let (mut half, mut hs) = (StringIndex::new(), Vec::new());
        for (i, k) in keys(500).into_iter().enumerate() {
            half.insert(half.hash_of(k.as_bytes()), i);
            hs.push(k);
            assert!(half.len() * 2 <= half.slots_len());
        }
        let mut res = StringIndex::new();
        res.reserve(1_000);
        assert!(res.slots_len() >= 2_000 && res.len() * 2 <= res.slots_len());
        let mut arena = crate::value::Arena::new();
        arena.intern(String::from("alpha"));
        arena.intern(String::from("beta"));
        let r = std::thread::spawn(move || {
            let b = arena.strings().len();
            let (f, s) = (
                arena.intern(String::from("alpha")),
                arena.intern(String::from("alpha")),
            );
            assert_eq!(f, s);
            (f, b, arena.strings().len())
        })
        .join()
        .unwrap();
        assert_eq!(r, (0, 2, 2));
    }
}
