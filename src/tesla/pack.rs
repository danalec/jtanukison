// SPDX-License-Identifier: Apache-2.0

//! `no_std` + `alloc` Tesla Valve JSON pack format and unit planner.
use super::ngram::JsonSig512;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
use crate::detect;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
pub const PACK_MAGIC: &[u8; 8] = b"JTKTVP01";
pub const MANIFEST_MAGIC: &[u8; 8] = b"JTKTVM01";
pub const FORMAT_VERSION: u32 = 1;
pub const DEFAULT_PACK_SIZE: u64 = 16 * 1024 * 1024;
pub const DEFAULT_BLOCK_BYTES: usize = 64 * 1024;
pub const UNIT_BYTES: u32 = 1 << 20;
pub const MAX_EXTENT_GAP: u32 = 64 * 1024;
const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let (mut c, mut j) = (i as u32, 0);
        while j < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            j += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut i = 0usize;
        while i < 256 {
            let prev = tables[t - 1][i];
            tables[t][i] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            i += 1;
        }
        t += 1;
    }
    tables
};
#[inline(always)]
fn crc32_slice_by_8_raw(mut crc: u32, bytes: &[u8]) -> u32 {
    let (chunks, rest) = bytes.as_chunks::<8>();
    for &c in chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in rest {
        crc = CRC32_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[target_feature(enable = "pclmulqdq,sse4.1")]
unsafe fn crc32_pclmul(bytes: &[u8]) -> u32 {
    use crate::x86_arch::*;
    unsafe {
        let (k12, k34) = (
            _mm_set_epi64x(0x1_C6E4_1596, 0x1_5444_2BD4),
            _mm_set_epi64x(0x0_CCAA_009E, 0x1_7519_97D0),
        );
        let (mut p, mut len) = (bytes.as_ptr(), bytes.len());
        let fold16 = |x: __m128i, y: __m128i, k: __m128i| -> __m128i {
            _mm_xor_si128(
                _mm_xor_si128(
                    _mm_clmulepi64_si128::<0x00>(x, k),
                    _mm_clmulepi64_si128::<0x11>(x, k),
                ),
                y,
            )
        };
        let mut x0 = _mm_xor_si128(_mm_loadu_si128(p as _), _mm_set_epi32(0, 0, 0, -1));
        let (mut x1, mut x2, mut x3) = (
            _mm_loadu_si128(p.add(16) as _),
            _mm_loadu_si128(p.add(32) as _),
            _mm_loadu_si128(p.add(48) as _),
        );
        p = p.add(64);
        len -= 64;
        while len >= 64 {
            x0 = fold16(x0, _mm_loadu_si128(p as _), k12);
            x1 = fold16(x1, _mm_loadu_si128(p.add(16) as _), k12);
            x2 = fold16(x2, _mm_loadu_si128(p.add(32) as _), k12);
            x3 = fold16(x3, _mm_loadu_si128(p.add(48) as _), k12);
            p = p.add(64);
            len -= 64;
        }
        x0 = fold16(fold16(fold16(x0, x1, k34), x2, k34), x3, k34);
        while len >= 16 {
            x0 = fold16(x0, _mm_loadu_si128(p as _), k34);
            p = p.add(16);
            len -= 16;
        }
        let mask32 = _mm_set_epi32(0, 0, 0, -1);
        let x = _mm_xor_si128(
            _mm_clmulepi64_si128::<0x10>(x0, k34),
            _mm_srli_si128::<8>(x0),
        );
        let x = _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(
                _mm_and_si128(x, mask32),
                _mm_set_epi64x(0, 0x1_63CD_6124),
            ),
            _mm_srli_si128::<4>(x),
        );
        let poly_mu = _mm_set_epi64x(0x1_DB71_0641, 0x1_F701_1641);
        let t1 = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(x, mask32), poly_mu);
        let t2 = _mm_clmulepi64_si128::<0x10>(_mm_and_si128(t1, mask32), poly_mu);
        let mut crc = _mm_extract_epi32::<1>(_mm_xor_si128(x, t2)) as u32;
        for i in 0..len {
            crc = CRC32_TABLES[0][((crc ^ u32::from(*p.add(i))) & 0xFF) as usize] ^ (crc >> 8);
        }
        !crc
    }
}
/// Compute IEEE 802.3 CRC32 over `bytes` using PCLMULQDQ or `#![no_std]` slice-by-8.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if bytes.len() >= 64 && detect::pclmulqdq() && detect::sse4_1() {
        return unsafe { crc32_pclmul(bytes) };
    }
    crc32_slice_by_8_raw(0xFFFF_FFFF, bytes)
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackHeader {
    pub pack_id: u32,
    pub doc_count: u32,
    pub content_len: u64,
    pub content_crc32: u32,
}
impl PackHeader {
    pub const SIZE: usize = 32;
    pub fn extend(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(PACK_MAGIC);
        for v in [FORMAT_VERSION, self.pack_id, self.doc_count] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.content_len.to_le_bytes());
        buf.extend_from_slice(&self.content_crc32.to_le_bytes());
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        let mut cur = Cursor(b);
        if cur.take(8, "pack header truncated")? != PACK_MAGIC {
            return Err("invalid pack magic");
        }
        if cur.u32("pack header truncated")? != FORMAT_VERSION {
            return Err("unsupported pack version");
        }
        Ok(Self {
            pack_id: cur.u32("pack header truncated")?,
            doc_count: cur.u32("pack header truncated")?,
            content_len: cur.u64("pack header truncated")?,
            content_crc32: cur.u32("pack header truncated")?,
        })
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackRecord {
    pub pack_id: u32,
    pub filename: String,
    pub doc_count: u32,
    pub content_len: u64,
    pub content_crc32: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocLoc {
    pub doc_id: u64,
    pub pack_id: u32,
    pub offset: u64,
    pub length: u64,
    pub flags: u8,
    pub ngram: [u64; 8],
}
macro_rules! docloc_flag_fn {
    ($($fn_name:ident => $flag:ident),* $(,)?) => {$(
        #[inline] pub fn $fn_name(&self) -> bool { (self.flags & Self::$flag) != 0 }
    )*};
}
impl DocLoc {
    pub const FLAG_EMPTY: u8 = 1 << 0;
    pub const FLAG_DELETED: u8 = 1 << 1;
    pub const FLAG_PURE_ASCII: u8 = 1 << 2;
    pub const FLAG_NO_ESCAPES: u8 = 1 << 3;
    pub const FLAG_IS_OBJECT: u8 = 1 << 4;
    pub const FLAG_NDJSON_BLOCK: u8 = 1 << 5;
    pub const FLAG_VALIDATED_JSON: u8 = 1 << 6;
    pub const ENCODED_SIZE: usize = 8 + 4 + 8 + 8 + 1 + 64;
    docloc_flag_fn!(
        is_empty => FLAG_EMPTY,
        is_deleted => FLAG_DELETED,
        is_pure_ascii => FLAG_PURE_ASCII,
        has_no_escapes => FLAG_NO_ESCAPES,
        is_ndjson_block => FLAG_NDJSON_BLOCK,
        is_validated_json => FLAG_VALIDATED_JSON,
    );
    pub fn sig(&self) -> JsonSig512 {
        JsonSig512::from_words(self.ngram)
    }
}
macro_rules! cur_read_le {
    ($($name:ident => $ty:ty, $n:expr),* $(,)?) => {$(
        fn $name(&mut self, msg: &'static str) -> Result<$ty, &'static str> {
            Ok(<$ty>::from_le_bytes(self.take($n, msg)?.try_into().unwrap()))
        }
    )*};
}
struct Cursor<'a>(&'a [u8]);
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize, msg: &'static str) -> Result<&'a [u8], &'static str> {
        let (h, t) = self.0.split_at_checked(n).ok_or(msg)?;
        self.0 = t;
        Ok(h)
    }
    cur_read_le!(u16 => u16, 2, u32 => u32, 4, u64 => u64, 8);
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub packs: Vec<PackRecord>,
    pub docs: Vec<DocLoc>,
}
impl Manifest {
    pub fn encode(&self) -> Vec<u8> {
        let packs_bytes: usize = self
            .packs
            .iter()
            .map(|p| 22 + p.filename.len().min(u16::MAX as usize))
            .sum();
        let mut out = Vec::with_capacity(
            MANIFEST_MAGIC.len() + 16 + packs_bytes + self.docs.len() * DocLoc::ENCODED_SIZE,
        );
        let p32 = |v: &mut Vec<u8>, x: u32| v.extend_from_slice(&x.to_le_bytes());
        let p64 = |v: &mut Vec<u8>, x: u64| v.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(MANIFEST_MAGIC);
        p32(&mut out, FORMAT_VERSION);
        p32(&mut out, self.packs.len() as u32);
        p64(&mut out, self.docs.len() as u64);
        for p in &self.packs {
            p32(&mut out, p.pack_id);
            p32(&mut out, p.doc_count);
            p64(&mut out, p.content_len);
            p32(&mut out, p.content_crc32);
            let nlen = p.filename.len().min(u16::MAX as usize) as u16;
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&p.filename.as_bytes()[..nlen as usize]);
        }
        for d in &self.docs {
            p64(&mut out, d.doc_id);
            p32(&mut out, d.pack_id);
            p64(&mut out, d.offset);
            p64(&mut out, d.length);
            out.push(d.flags);
            d.ngram.iter().for_each(|&w| p64(&mut out, w));
        }
        out
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        let (mut cur, trunc) = (Cursor(b), "manifest truncated");
        if cur.take(8, trunc)? != MANIFEST_MAGIC {
            return Err("invalid manifest magic");
        }
        if cur.u32(trunc)? != FORMAT_VERSION {
            return Err("unsupported manifest version");
        }
        let n_packs = cur.u32(trunc)? as usize;
        let n_docs = usize::try_from(cur.u64(trunc)?).map_err(|_| "manifest doc count overflow")?;
        if cur.0.len()
            < n_packs
                .checked_mul(22)
                .ok_or("manifest pack count overflow")?
        {
            return Err("manifest pack records truncated");
        }
        let mut packs = Vec::with_capacity(n_packs);
        for _ in 0..n_packs {
            let msg = "manifest pack record truncated";
            let (pack_id, doc_count, content_len, content_crc32, nlen) = (
                cur.u32(msg)?,
                cur.u32(msg)?,
                cur.u64(msg)?,
                cur.u32(msg)?,
                cur.u16(msg)? as usize,
            );
            let fname = core::str::from_utf8(cur.take(nlen, "manifest pack filename truncated")?)
                .map_err(|_| "invalid pack filename UTF-8")?;
            packs.push(PackRecord {
                pack_id,
                filename: String::from(fname),
                doc_count,
                content_len,
                content_crc32,
            });
        }
        let docs_bytes = n_docs
            .checked_mul(DocLoc::ENCODED_SIZE)
            .ok_or("manifest doc count overflow")?;
        let (doc_chunks, _) = cur
            .take(docs_bytes, "manifest doc records truncated")?
            .as_chunks::<{ DocLoc::ENCODED_SIZE }>();
        let docs = doc_chunks
            .iter()
            .map(|c| {
                let mut ngram = [0u64; 8];
                ngram
                    .iter_mut()
                    .zip(c[29..].as_chunks::<8>().0)
                    .for_each(|(s, w)| *s = u64_le(w));
                DocLoc {
                    doc_id: u64_le(&c[0..8]),
                    pack_id: u32_le(&c[8..12]),
                    offset: u64_le(&c[12..20]),
                    length: u64_le(&c[20..28]),
                    flags: c[28],
                    ngram,
                }
            })
            .collect();
        Ok(Self { packs, docs })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub pack: u32,
    pub first: u32,
    pub last: u32,
    pub start: u64,
    pub len: u64,
}
pub fn prune_by_ngram(
    active: Vec<u32>,
    locs: &[DocLoc],
    query: Option<&JsonSig512>,
) -> (Vec<u32>, usize) {
    match query {
        Some(q) => prune_by_ngram_any(active, locs, core::slice::from_ref(q)),
        None => (active, 0),
    }
}
pub fn prune_by_ngram_any(
    active: Vec<u32>,
    locs: &[DocLoc],
    queries: &[JsonSig512],
) -> (Vec<u32>, usize) {
    super::ngram::prune_active_sigs(active, queries, |i| &locs[i as usize].ngram)
}
pub fn cut_units(files: &[u32], bounds: &[u32], locs: &[DocLoc]) -> Vec<Unit> {
    let mut units = Vec::with_capacity(bounds.len());
    for (p, w) in bounds.windows(2).enumerate() {
        let (mut k, to) = (w[0] as usize, w[1] as usize);
        while k < to {
            let (first, start) = (k, locs[files[k] as usize].offset);
            let mut end = start;
            while k < to {
                let f = &locs[files[k] as usize];
                let f_end = f.offset.saturating_add(f.length);
                if k > first
                    && (f.offset < start
                        || f.offset.saturating_sub(end) >= u64::from(MAX_EXTENT_GAP)
                        || f_end.saturating_sub(start) > u64::from(UNIT_BYTES))
                {
                    break;
                }
                end = end.max(f_end);
                k += 1;
            }
            units.push(Unit {
                pack: p as u32,
                first: first as u32,
                last: k as u32,
                start,
                len: end.saturating_sub(start),
            });
        }
    }
    units.sort_by_key(|u| core::cmp::Reverse(u.len));
    units
}
pub struct PackPlan {
    pub files: Vec<u32>,
    pub bounds: Vec<u32>,
    pub units: Vec<Unit>,
}
impl PackPlan {
    pub fn build(manifest: &Manifest, active: &[u32]) -> Self {
        let np = manifest.packs.len();
        let dense = manifest
            .packs
            .iter()
            .enumerate()
            .all(|(i, p)| p.pack_id as usize == i);
        let map = (!dense).then(|| {
            manifest
                .packs
                .iter()
                .enumerate()
                .map(|(pos, p)| (p.pack_id, pos as u32))
                .collect::<BTreeMap<u32, u32>>()
        });
        let lookup = |pid: u32| {
            map.as_ref().map_or_else(
                || ((pid as usize) < np).then_some(pid as usize),
                |m| m.get(&pid).map(|&pos| pos as usize),
            )
        };
        let mut counts = alloc::vec![0u32; np];
        for &di in active {
            if let Some(pos) = lookup(manifest.docs[di as usize].pack_id) {
                counts[pos] += 1;
            }
        }
        let mut bounds = alloc::vec![0u32; np + 1];
        for i in 0..np {
            bounds[i + 1] = bounds[i] + counts[i];
        }
        let (mut files, mut fill) = (
            alloc::vec![0u32; bounds[np] as usize],
            bounds[..np].to_vec(),
        );
        for &di in active {
            if let Some(pos) = lookup(manifest.docs[di as usize].pack_id) {
                files[fill[pos] as usize] = di;
                fill[pos] += 1;
            }
        }
        for w in bounds.windows(2) {
            files[w[0] as usize..w[1] as usize]
                .sort_unstable_by_key(|&di| manifest.docs[di as usize].offset);
        }
        let units = cut_units(&files, &bounds, &manifest.docs);
        Self {
            files,
            bounds,
            units,
        }
    }
}
pub fn merge_buckets<K: Ord, T>(mut buckets: Vec<(K, Vec<T>)>) -> Vec<T> {
    buckets.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = Vec::with_capacity(buckets.iter().map(|(_, v)| v.len()).sum());
    for (_, mut b) in buckets {
        out.append(&mut b);
    }
    out
}
fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
#[cfg(test)]
mod tests {
    use super::super::ngram::{build_query512_any, build_sig512};
    use super::*;
    fn crc32_byte_ref(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc = CRC32_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
        }
        !crc
    }
    #[test]
    fn crc32_slice_by_8_matches_ieee_vector_and_reference() {
        assert_eq!(
            (crc32_ieee(b""), crc32_ieee(b"123456789")),
            (0, 0xCBF4_3926)
        );
        let mut buf = Vec::with_capacity(512);
        for len in 0..=512usize {
            buf.clear();
            buf.extend((0..len).map(|i| (i.wrapping_mul(37) ^ 0xA5) as u8));
            assert_eq!(crc32_ieee(&buf), crc32_byte_ref(&buf), "len={len}");
        }
    }
    fn mk_loc(doc_id: u64, offset: u64, text: &[u8]) -> DocLoc {
        DocLoc {
            doc_id,
            pack_id: 0,
            offset,
            length: text.len() as u64,
            flags: 0,
            ngram: build_sig512(text).into_words(),
        }
    }
    #[test]
    fn prune_by_ngram_any_keeps_union_and_empty_queries_stand_down() {
        let texts = [
            br#"{"id":0,"status":"ok"}"#.as_slice(),
            br#"{"id":1,"status":"error"}"#.as_slice(),
            br#"{"id":2,"incident":"sev1"}"#.as_slice(),
            br#"{"id":3,"status":"warn"}"#.as_slice(),
        ];
        let locs: Vec<_> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| mk_loc(i as u64, 0, t))
            .collect();
        let queries = build_query512_any(&[r#""status":"error""#, r#""incident":"sev1""#]).unwrap();
        assert_eq!(
            prune_by_ngram_any(alloc::vec![0, 1, 2, 3], &locs, &queries),
            (alloc::vec![1, 2], 2)
        );
        assert_eq!(
            prune_by_ngram_any(alloc::vec![0, 1, 2, 3], &locs, &[]),
            (alloc::vec![0, 1, 2, 3], 0)
        );
    }
    #[test]
    fn manifest_decode_rejects_corrupt_counts_and_cut_units_handles_unsorted() {
        for packs in [u32::MAX, 0u32] {
            let mut bad = Vec::from(*MANIFEST_MAGIC);
            [FORMAT_VERSION, packs]
                .iter()
                .for_each(|w| bad.extend_from_slice(&w.to_le_bytes()));
            bad.extend_from_slice(&u64::MAX.to_le_bytes());
            assert!(Manifest::decode(&bad).is_err());
        }
        let locs = [mk_loc(0, 100, b"0123456789"), mk_loc(1, 10, b"0123456789")];
        assert_eq!(cut_units(&[0, 1], &[0, 2], &locs).len(), 2);
    }
}
