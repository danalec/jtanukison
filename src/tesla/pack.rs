// SPDX-License-Identifier: Apache-2.0

//! `no_std` + `alloc` Tesla Valve JSON pack format and unit planner.
//!
//! Adapted from `rgx-core::tv::{format, plan}` for JSON/NDJSON document packs:
//! - Packs (`.tvj`) aggregate documents into contiguous 16 MiB blobs.
//! - `DocLoc` embeds each document's 512-bit [`JsonSig512`] and structural flags
//!   ([`DocLoc::ENCODED_SIZE`] = 93 bytes per entry).
//! - [`cut_units`] enforces the document boundary invariant and skips pruned
//!   gaps `>= MAX_EXTENT_GAP` (64 KiB) so workers never read or parse them.
//!
//! ## Pack Granularity Guidance
//!
//! - **Per-document indexing (`PackBuilder::add_document` / `add_ndjson`)** is
//!   designed for medium/large JSON documents (`>= 16 KiB` each), where 93
//!   bytes per `DocLoc` is `< 0.6%` manifest overhead and [`MAX_EXTENT_GAP`] can
//!   open skippable holes. On short NDJSON lines (`~100–256 B`), per-line
//!   manifests approach the payload size and decode slower than full parsing.
//! - **Block-packed NDJSON (`add_ndjson_blocks` / `add_ndjson_clustered`)**
//!   indexes ~64 KiB page blocks (`DEFAULT_BLOCK_BYTES`), shrinking `manifest.tvm`
//!   by ~500x. Prefer `add_ndjson_clustered` by a low-cardinality routing key
//!   when matches are uniformly scattered; otherwise 1 hit per 64 KiB block keeps
//!   every block active.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use super::ngram::JsonSig512;

/// Magic header for `.tvj` JSON pack files.
pub const PACK_MAGIC: &[u8; 8] = b"JTKTVP01";
/// Magic header for `manifest.tvm` catalog files.
pub const MANIFEST_MAGIC: &[u8; 8] = b"JTKTVM01";
/// Format version.
pub const FORMAT_VERSION: u32 = 1;
/// Default target pack size (16 MiB).
pub const DEFAULT_PACK_SIZE: u64 = 16 * 1024 * 1024;
/// Default block payload size (64 KiB) for block-level NDJSON `.tvj` packing.
pub const DEFAULT_BLOCK_BYTES: usize = 64 * 1024;
/// Target claim size per worker unit (1 MiB).
pub const UNIT_BYTES: u32 = 1 << 20;
/// Holes >= 64 KiB left by n-gram pruning end the unit and are never read.
pub const MAX_EXTENT_GAP: u32 = 64 * 1024;

// --- CRC32 (IEEE 802.3, slice-by-8) -----------------------------------------

const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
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

/// Compute IEEE 802.3 CRC32 over `bytes` using `#![no_std]` slice-by-8 lookup.
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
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

// --- PackHeader -------------------------------------------------------------

/// 32-byte header at the front of each `.tvj` pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackHeader {
    pub pack_id: u32,
    pub doc_count: u32,
    pub content_len: u64,
    pub content_crc32: u32,
}

impl PackHeader {
    pub const SIZE: usize = 32;

    /// Encode header into `buf` (appends 32 bytes).
    pub fn extend(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(PACK_MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&self.pack_id.to_le_bytes());
        buf.extend_from_slice(&self.doc_count.to_le_bytes());
        buf.extend_from_slice(&self.content_len.to_le_bytes());
        buf.extend_from_slice(&self.content_crc32.to_le_bytes());
    }

    /// Decode header from the first 32 bytes of a pack.
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() < Self::SIZE {
            return Err("pack header truncated");
        }
        if &b[..8] != PACK_MAGIC {
            return Err("invalid pack magic");
        }
        let version = u32_le(&b[8..12]);
        if version != FORMAT_VERSION {
            return Err("unsupported pack version");
        }
        Ok(Self {
            pack_id: u32_le(&b[12..16]),
            doc_count: u32_le(&b[16..20]),
            content_len: u64_le(&b[20..28]),
            content_crc32: u32_le(&b[28..32]),
        })
    }
}

/// Metadata for one `.tvj` pack inside a [`Manifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackRecord {
    pub pack_id: u32,
    pub filename: String,
    pub doc_count: u32,
    pub content_len: u64,
    pub content_crc32: u32,
}

/// Locator and precomputed 512-bit signature for one JSON document in a pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DocLoc {
    pub doc_id: u64,
    pub pack_id: u32,
    pub offset: u64,
    pub length: u64,
    pub flags: u8,
    pub ngram: [u64; 8],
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

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        (self.flags & Self::FLAG_EMPTY) != 0
    }

    #[inline]
    #[must_use]
    pub fn is_deleted(&self) -> bool {
        (self.flags & Self::FLAG_DELETED) != 0
    }

    #[inline]
    #[must_use]
    pub fn is_pure_ascii(&self) -> bool {
        (self.flags & Self::FLAG_PURE_ASCII) != 0
    }

    #[inline]
    #[must_use]
    pub fn has_no_escapes(&self) -> bool {
        (self.flags & Self::FLAG_NO_ESCAPES) != 0
    }

    #[inline]
    #[must_use]
    pub fn is_ndjson_block(&self) -> bool {
        (self.flags & Self::FLAG_NDJSON_BLOCK) != 0
    }

    #[inline]
    #[must_use]
    pub fn is_validated_json(&self) -> bool {
        (self.flags & Self::FLAG_VALIDATED_JSON) != 0
    }

    #[inline]
    #[must_use]
    pub fn sig(&self) -> JsonSig512 {
        JsonSig512::from_words(self.ngram)
    }
}

/// Decoded store manifest (`manifest.tvm`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub packs: Vec<PackRecord>,
    pub docs: Vec<DocLoc>,
}

impl Manifest {
    /// Encode manifest into bytes.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let packs_bytes: usize = self
            .packs
            .iter()
            .map(|p| 22 + p.filename.len().min(u16::MAX as usize))
            .sum();
        let mut out = Vec::with_capacity(
            MANIFEST_MAGIC.len()
                + core::mem::size_of_val(&FORMAT_VERSION)
                + 12
                + packs_bytes
                + self.docs.len() * DocLoc::ENCODED_SIZE,
        );
        out.extend_from_slice(MANIFEST_MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.packs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.docs.len() as u64).to_le_bytes());

        for p in &self.packs {
            out.extend_from_slice(&p.pack_id.to_le_bytes());
            out.extend_from_slice(&p.doc_count.to_le_bytes());
            out.extend_from_slice(&p.content_len.to_le_bytes());
            out.extend_from_slice(&p.content_crc32.to_le_bytes());
            let name = p.filename.as_bytes();
            let nlen = name.len().min(u16::MAX as usize) as u16;
            out.extend_from_slice(&nlen.to_le_bytes());
            out.extend_from_slice(&name[..nlen as usize]);
        }

        for d in &self.docs {
            out.extend_from_slice(&d.doc_id.to_le_bytes());
            out.extend_from_slice(&d.pack_id.to_le_bytes());
            out.extend_from_slice(&d.offset.to_le_bytes());
            out.extend_from_slice(&d.length.to_le_bytes());
            out.push(d.flags);
            for w in d.ngram {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Decode manifest from bytes.
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() < 24 {
            return Err("manifest truncated");
        }
        if &b[..8] != MANIFEST_MAGIC {
            return Err("invalid manifest magic");
        }
        let ver = u32_le(&b[8..12]);
        if ver != FORMAT_VERSION {
            return Err("unsupported manifest version");
        }
        let n_packs = u32_le(&b[12..16]) as usize;
        let n_docs_u64 = u64_le(&b[16..24]);
        let n_docs =
            usize::try_from(n_docs_u64).map_err(|_| "manifest doc count exceeds address space")?;
        let mut pos = 24usize;

        let min_pack_bytes = n_packs
            .checked_mul(22)
            .ok_or("manifest pack count overflow")?;
        if b.len() - pos < min_pack_bytes {
            return Err("manifest pack records truncated");
        }
        let mut packs = Vec::with_capacity(n_packs);
        for _ in 0..n_packs {
            if b.len() - pos < 22 {
                return Err("manifest pack record truncated");
            }
            let pack_id = u32_le(&b[pos..pos + 4]);
            let doc_count = u32_le(&b[pos + 4..pos + 8]);
            let content_len = u64_le(&b[pos + 8..pos + 16]);
            let content_crc32 = u32_le(&b[pos + 16..pos + 20]);
            let nlen = u16::from_le_bytes([b[pos + 20], b[pos + 21]]) as usize;
            pos += 22;
            if b.len() - pos < nlen {
                return Err("manifest pack filename truncated");
            }
            let filename = core::str::from_utf8(&b[pos..pos + nlen])
                .map_err(|_| "invalid pack filename UTF-8")?;
            pos += nlen;
            packs.push(PackRecord {
                pack_id,
                filename: String::from(filename),
                doc_count,
                content_len,
                content_crc32,
            });
        }

        let docs_bytes = n_docs
            .checked_mul(DocLoc::ENCODED_SIZE)
            .ok_or("manifest doc count overflow")?;
        if b.len() - pos < docs_bytes {
            return Err("manifest doc records truncated");
        }
        let mut docs = Vec::with_capacity(n_docs);
        let (doc_chunks, _) = b[pos..pos + docs_bytes].as_chunks::<{ DocLoc::ENCODED_SIZE }>();
        for chunk in doc_chunks {
            let (head, tail) = chunk.split_at(29);
            let mut ngram = [0u64; 8];
            let (word_chunks, _) = tail.as_chunks::<8>();
            for (slot, w) in ngram.iter_mut().zip(word_chunks) {
                *slot = u64_le(w);
            }
            docs.push(DocLoc {
                doc_id: u64_le(&head[0..8]),
                pack_id: u32_le(&head[8..12]),
                offset: u64_le(&head[12..20]),
                length: u64_le(&head[20..28]),
                flags: head[28],
                ngram,
            });
        }

        Ok(Self { packs, docs })
    }
}

// --- Planner: prune_by_ngram + cut_units + PackPlan + merge_buckets ---------

/// One claimable contiguous byte extent inside a pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    pub pack: u32,
    pub first: u32,
    pub last: u32,
    pub start: u64,
    pub len: u64,
}

/// Filter `active` document indices against `query` using 512-bit n-gram signatures.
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

/// Filter `active` document indices against a disjunction (`OR`) of 512-bit
/// query signatures.
///
/// Returns `(active, 0)` when `queries` is empty.
pub fn prune_by_ngram_any(
    active: Vec<u32>,
    locs: &[DocLoc],
    queries: &[JsonSig512],
) -> (Vec<u32>, usize) {
    super::ngram::prune_active_sigs(active, queries, |i| &locs[i as usize].ngram)
}

/// Cut surviving document runs into claimable [`Unit`]s up to [`UNIT_BYTES`],
/// ending a unit whenever a pruned hole reaches [`MAX_EXTENT_GAP`], sorted
/// longest-first for greedy load balancing.
pub fn cut_units(files: &[u32], bounds: &[u32], locs: &[DocLoc]) -> Vec<Unit> {
    let mut units = Vec::with_capacity(bounds.len());
    for p in 0..bounds.len().saturating_sub(1) {
        let (from, to) = (bounds[p] as usize, bounds[p + 1] as usize);
        let mut k = from;
        while k < to {
            let first = k;
            let start = locs[files[k] as usize].offset;
            let mut end = start;
            while k < to {
                let f = &locs[files[k] as usize];
                let f_end = f.offset.saturating_add(f.length);
                if k > first {
                    if f.offset < start {
                        break;
                    }
                    if f.offset.saturating_sub(end) >= u64::from(MAX_EXTENT_GAP) {
                        break;
                    }
                    if f_end.saturating_sub(start) > u64::from(UNIT_BYTES) {
                        break;
                    }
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

/// Complete execution plan over a [`Manifest`].
pub struct PackPlan {
    pub files: Vec<u32>,
    pub bounds: Vec<u32>,
    pub units: Vec<Unit>,
}

impl PackPlan {
    /// Build a [`PackPlan`] for `active` indices into `manifest.docs`.
    #[must_use]
    pub fn build(manifest: &Manifest, active: &[u32]) -> Self {
        let np = manifest.packs.len();
        let dense = manifest
            .packs
            .iter()
            .enumerate()
            .all(|(i, p)| p.pack_id as usize == i);
        let map = if dense {
            None
        } else {
            let mut m = BTreeMap::new();
            for (pos, p) in manifest.packs.iter().enumerate() {
                m.insert(p.pack_id, pos as u32);
            }
            Some(m)
        };
        let lookup = |pid: u32| -> Option<usize> {
            match &map {
                None => ((pid as usize) < np).then_some(pid as usize),
                Some(m) => m.get(&pid).map(|&pos| pos as usize),
            }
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
        let mut files = alloc::vec![0u32; bounds[np] as usize];
        let mut fill = bounds[..np].to_vec();
        for &di in active {
            if let Some(pos) = lookup(manifest.docs[di as usize].pack_id) {
                let w = &mut fill[pos];
                files[*w as usize] = di;
                *w += 1;
            }
        }
        for p in 0..np {
            let from = bounds[p] as usize;
            let to = bounds[p + 1] as usize;
            files[from..to].sort_unstable_by_key(|&di| manifest.docs[di as usize].offset);
        }
        let units = cut_units(&files, &bounds, &manifest.docs);
        Self {
            files,
            bounds,
            units,
        }
    }
}

/// Deterministically merge per-claim buckets in key order.
pub fn merge_buckets<K: Ord, T>(mut buckets: Vec<(K, Vec<T>)>) -> Vec<T> {
    buckets.sort_by(|a, b| a.0.cmp(&b.0));
    let total: usize = buckets.iter().map(|(_, v)| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for (_, mut b) in buckets {
        out.append(&mut b);
    }
    out
}

#[inline]
fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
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
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let mut buf = Vec::with_capacity(137);
        for len in 0..=137usize {
            buf.clear();
            for i in 0..len {
                buf.push((i.wrapping_mul(37) ^ 0xA5) as u8);
            }
            assert_eq!(crc32_ieee(&buf), crc32_byte_ref(&buf), "len={len}");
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
        let locs: Vec<DocLoc> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| DocLoc {
                doc_id: i as u64,
                pack_id: 0,
                offset: 0,
                length: t.len() as u64,
                flags: 0,
                ngram: build_sig512(t).into_words(),
            })
            .collect();
        let queries = build_query512_any(&[r#""status":"error""#, r#""incident":"sev1""#]).unwrap();
        let (kept, pruned) = prune_by_ngram_any(alloc::vec![0, 1, 2, 3], &locs, &queries);
        assert_eq!((kept.as_slice(), pruned), (&[1u32, 2u32][..], 2));

        let (kept_all, pruned_none) = prune_by_ngram_any(alloc::vec![0, 1, 2, 3], &locs, &[]);
        assert_eq!((kept_all.as_slice(), pruned_none), (&[0, 1, 2, 3][..], 0));
    }

    #[test]
    fn manifest_decode_rejects_corrupt_counts_and_cut_units_handles_unsorted() {
        // Construct truncated manifest claiming n_packs = u32::MAX, n_docs = u64::MAX
        let mut bad = Vec::new();
        bad.extend_from_slice(MANIFEST_MAGIC);
        bad.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bad.extend_from_slice(&u32::MAX.to_le_bytes());
        bad.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(Manifest::decode(&bad).is_err());

        let mut bad_docs = Vec::new();
        bad_docs.extend_from_slice(MANIFEST_MAGIC);
        bad_docs.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bad_docs.extend_from_slice(&0u32.to_le_bytes());
        bad_docs.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(Manifest::decode(&bad_docs).is_err());

        // Unsorted offsets passed directly to cut_units must not underflow/panic.
        let locs = alloc::vec![
            DocLoc {
                doc_id: 0,
                pack_id: 0,
                offset: 100,
                length: 10,
                flags: 0,
                ngram: [0; 8],
            },
            DocLoc {
                doc_id: 1,
                pack_id: 0,
                offset: 10,
                length: 10,
                flags: 0,
                ngram: [0; 8],
            },
        ];
        let units = cut_units(&[0, 1], &[0, 2], &locs);
        assert_eq!(units.len(), 2);
    }
}
