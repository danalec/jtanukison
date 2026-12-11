// SPDX-License-Identifier: Apache-2.0

//! `ParallelBuffered` NDJSON & Tesla Pack execution engine (`std`).
//!
//! Follows `rgx-tv`'s optimal `ParallelBuffered` architecture:
//! - Zero `mmap` (eliminating page-faults and kernel teardown overhead).
//! - Sequential chunked reads into reusable per-worker buffers.
//! - Atomic unit stealing (`Ordering::Relaxed`), longest-first unit order.
//! - Deterministic output via [`merge_buckets`].

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::vec::Vec;

use super::mask::JsonMask;
use super::ngram::{JsonSig512, build_sig512};
use super::pack::{
    DEFAULT_PACK_SIZE, DocLoc, MAX_EXTENT_GAP, Manifest, PackHeader, PackPlan, PackRecord,
    UNIT_BYTES, crc32_ieee, merge_buckets, prune_by_ngram_any,
};
use super::prefilter::{NibblePrefilter, is_pure_ascii_simd, memchr_newline};
use crate::index_parser::ParserScratch;

/// A line-aligned NDJSON unit for parallel processing.
#[derive(Clone, Copy, Debug)]
pub struct NdjsonUnit {
    pub claim_idx: usize,
    pub start: usize,
    pub end: usize,
}

/// Cut `bytes` into line-aligned units of ~`unit_bytes`, sorted longest-first
/// while retaining `claim_idx` for deterministic [`merge_buckets`].
#[must_use]
pub fn cut_ndjson_units(bytes: &[u8], unit_bytes: usize) -> Vec<NdjsonUnit> {
    let target = unit_bytes.max(1024);
    let mut units = Vec::new();
    let mut start = 0usize;
    let mut claim_idx = 0usize;

    while start < bytes.len() {
        let mut end = (start + target).min(bytes.len());
        if end < bytes.len() {
            if let Some(nl) = memchr_newline(&bytes[end..]) {
                end += nl + 1;
            } else {
                end = bytes.len();
            }
        }
        units.push(NdjsonUnit {
            claim_idx,
            start,
            end,
        });
        claim_idx += 1;
        start = end;
    }
    units.sort_by_key(|u| core::cmp::Reverse(u.end - u.start));
    units
}

#[inline]
fn trim_ndjson_line(mut line: &[u8]) -> &[u8] {
    if line.last() == Some(&b'\r') {
        line = &line[..line.len() - 1];
    }
    while let Some(&b) = line.first() {
        if matches!(b, b' ' | b'\t') {
            line = &line[1..];
        } else {
            break;
        }
    }
    line
}

#[inline]
fn process_ndjson_chunk<T, F>(
    chunk: &[u8],
    trusted_utf8: bool,
    prefilter: Option<&NibblePrefilter>,
    scratch: &mut ParserScratch,
    per_doc: &F,
    out: &mut Vec<T>,
) where
    F: Fn(&str, &mut ParserScratch) -> Option<T>,
{
    let mut pos = 0usize;
    while pos < chunk.len() {
        let line_len = memchr_newline(&chunk[pos..]).unwrap_or(chunk.len() - pos);
        let line = trim_ndjson_line(&chunk[pos..pos + line_len]);
        pos += line_len + usize::from(pos + line_len < chunk.len());
        if line.is_empty() {
            continue;
        }
        if let Some(pf) = prefilter
            && !pf.matches(line)
        {
            continue;
        }
        let text = if trusted_utf8 {
            // SAFETY: caller guarantees `chunk` came from `&str` and splits/trims are ASCII.
            Some(unsafe { core::str::from_utf8_unchecked(line) })
        } else {
            core::str::from_utf8(line).ok()
        };
        if let Some(s) = text
            && let Some(val) = per_doc(s, scratch)
        {
            out.push(val);
        }
    }
}

/// Shared worker-pool runner over 1 MiB line-aligned NDJSON units.
fn run_ndjson_units<T, F>(input: &str, threads: usize, process_unit: F) -> Vec<T>
where
    T: Send,
    F: Fn(&[u8], &mut ParserScratch, &mut Vec<T>) + Sync,
{
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Vec::new();
    }
    let n_threads = threads.max(1);
    if n_threads == 1 || bytes.len() < UNIT_BYTES as usize {
        let mut scratch = ParserScratch::with_capacity(4096);
        let mut out = Vec::new();
        process_unit(bytes, &mut scratch, &mut out);
        return out;
    }

    let units = cut_ndjson_units(bytes, UNIT_BYTES as usize);
    let next_unit = AtomicUsize::new(0);
    let buckets: Mutex<Vec<(usize, Vec<T>)>> = Mutex::new(Vec::with_capacity(units.len()));

    std::thread::scope(|s| {
        let n_workers = n_threads.min(units.len());
        for _ in 0..n_workers {
            s.spawn(|| {
                let mut scratch = ParserScratch::with_capacity(4096);
                let mut local = Vec::new();
                loop {
                    let idx = next_unit.fetch_add(1, Ordering::Relaxed);
                    if idx >= units.len() {
                        break;
                    }
                    let u = units[idx];
                    let mut chunk_out = Vec::new();
                    process_unit(&bytes[u.start..u.end], &mut scratch, &mut chunk_out);
                    if !chunk_out.is_empty() {
                        local.push((u.claim_idx, chunk_out));
                    }
                }
                if !local.is_empty() {
                    let mut guard = buckets.lock().expect("bucket lock");
                    guard.extend(local);
                }
            });
        }
    });

    merge_buckets(buckets.into_inner().expect("bucket lock"))
}

/// Process an in-memory NDJSON string in parallel using line-aligned 1 MiB
/// units, per-worker reusable [`ParserScratch`], optional [`NibblePrefilter`]
/// pre-filtering, and deterministic [`merge_buckets`] output.
pub fn parallel_ndjson_slice<T, F>(
    input: &str,
    threads: usize,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> Vec<T>
where
    T: Send,
    F: Fn(&str, &mut ParserScratch) -> Option<T> + Sync,
{
    run_ndjson_units(input, threads, |unit_bytes, scratch, out| {
        process_ndjson_chunk(unit_bytes, true, prefilter, scratch, &per_doc, out);
    })
}

/// Process an in-memory NDJSON string in parallel using **mask-first** filtering
/// ([`JsonMask::for_each_matching_line`]): the 64-byte SIMD OR-of-ANDs mask
/// scans the raw 1 MiB unit buffer *before* newline slicing, eliminating
/// per-line `memchr_newline` calls on rejected blocks.
pub fn parallel_ndjson_mask_slice<T, F>(
    input: &str,
    threads: usize,
    mask: &JsonMask,
    per_doc: F,
) -> Vec<T>
where
    T: Send,
    F: Fn(&str, usize, &mut ParserScratch) -> Option<T> + Sync,
{
    run_ndjson_units(input, threads, |unit_bytes, scratch, out| {
        mask.for_each_matching_line(unit_bytes, |line, hit_off| {
            // SAFETY: `unit_bytes` comes from `&str` and lines are cut strictly
            // on ASCII `\n` / `\r` / `' '` / `'\t'` boundaries, preserving UTF-8.
            let text = unsafe { core::str::from_utf8_unchecked(line) };
            if let Some(val) = per_doc(text, hit_off, scratch) {
                out.push(val);
            }
        });
    })
}

/// Count lines matching a deciding [`JsonMask`] in parallel without invoking
/// Stage 1 or Stage 2 (`decides` settlement, §4.4).
#[must_use]
pub fn parallel_ndjson_mask_count(input: &str, threads: usize, mask: &JsonMask) -> usize {
    let counts: Vec<usize> = run_ndjson_units(input, threads, |unit_bytes, _, out| {
        out.push(mask.count_decided_lines(unit_bytes));
    });
    counts.into_iter().sum()
}

/// Process an NDJSON file using `ParallelBuffered` 16 MiB sequential reads
/// (zero `mmap`), trimming at line boundaries and fanning out 1 MiB units
/// across `threads` workers.
pub fn parallel_ndjson_file<T, F>(
    path: &Path,
    threads: usize,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<Vec<T>>
where
    T: Send,
    F: Fn(&str, &mut ParserScratch) -> Option<T> + Sync,
{
    let mut file = File::open(path)?;
    let max_cap = DEFAULT_PACK_SIZE as usize;
    let chunk_cap = file.metadata().map_or(max_cap, |m| {
        usize::try_from(m.len())
            .unwrap_or(max_cap)
            .saturating_add(1)
            .clamp(4096, max_cap)
    });
    let mut buf = alloc::vec![0u8; chunk_cap];
    let mut valid_len = 0usize;
    let mut results = Vec::new();

    loop {
        if valid_len == buf.len() {
            let new_cap = buf.len().saturating_mul(2).max(valid_len + 65536);
            buf.resize(new_cap, 0);
        }
        let scan_from = valid_len;
        let mut eof = false;
        while valid_len < buf.len() {
            match file.read(&mut buf[valid_len..]) {
                Ok(0) => {
                    eof = true;
                    break;
                }
                Ok(n) => valid_len += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        if valid_len == 0 {
            break;
        }

        let process_end = if eof {
            valid_len
        } else if let Some(rel_nl) = buf[scan_from..valid_len].iter().rposition(|&b| b == b'\n') {
            scan_from + rel_nl + 1
        } else if let Some(prev_nl) = buf[..scan_from].iter().rposition(|&b| b == b'\n') {
            prev_nl + 1
        } else {
            // Single line exceeds current buffer capacity: grow geometrically next iteration.
            continue;
        };

        let text = core::str::from_utf8(&buf[..process_end])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 in NDJSON"))?;
        let mut batch = parallel_ndjson_slice(text, threads, prefilter, &per_doc);
        results.append(&mut batch);

        if eof {
            break;
        }
        let rem = valid_len - process_end;
        if rem > 0 {
            buf.copy_within(process_end..valid_len, 0);
        }
        valid_len = rem;
    }

    Ok(results)
}

// --- Tesla Pack Builder & ParallelBuffered Pack Query -----------------------

const BUILD_BATCH_BLOCKS: usize = 64;
const BUILD_BATCH_DOCS: usize = 4096;
const BUILD_BATCH_BYTES: usize = 32 * 1024 * 1024;

#[inline]
fn scan_ascii_and_backslash(bytes: &[u8]) -> (bool, bool) {
    const HI_BITS: u64 = 0x8080_8080_8080_8080;
    const BS_MASK: u64 = 0x5C5C_5C5C_5C5C_5C5C;
    const LO_ONES: u64 = 0x0101_0101_0101_0101;
    let mut non_ascii = 0u64;
    let mut has_bs = 0u64;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_ne_bytes(c);
        non_ascii |= w & HI_BITS;
        let x = w ^ BS_MASK;
        has_bs |= x.wrapping_sub(LO_ONES) & !x & HI_BITS;
    }
    for &b in rem {
        non_ascii |= u64::from(b & 0x80);
        has_bs |= u64::from(b == b'\\');
    }
    (non_ascii == 0, has_bs == 0)
}

#[inline]
fn prepare_doc_meta(bytes: &[u8], base_flags: u8, is_single_doc: bool) -> (u8, [u64; 8]) {
    let mut flags = base_flags;
    if is_single_doc && bytes.is_empty() {
        flags |= DocLoc::FLAG_EMPTY;
    }
    let (pure_ascii, no_escapes) = scan_ascii_and_backslash(bytes);
    if pure_ascii {
        flags |= DocLoc::FLAG_PURE_ASCII;
    }
    if no_escapes {
        flags |= DocLoc::FLAG_NO_ESCAPES;
    }
    if is_single_doc
        && bytes
            .iter()
            .find(|&&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            == Some(&b'{')
    {
        flags |= DocLoc::FLAG_IS_OBJECT;
    }
    let sig = build_sig512(bytes);
    (flags, sig.into_words())
}

fn sign_batch_parallel(
    slices: &[&[u8]],
    threads: usize,
    base_flags: u8,
    is_single_doc: bool,
) -> Vec<(u8, [u64; 8])> {
    if threads <= 1 || slices.len() <= 1 {
        return slices
            .iter()
            .map(|&s| prepare_doc_meta(s, base_flags, is_single_doc))
            .collect();
    }

    type SignedBatchEntry = (usize, (u8, [u64; 8]));
    let n_workers = threads.min(slices.len());
    let next = AtomicUsize::new(0);
    let gathered: Mutex<Vec<SignedBatchEntry>> = Mutex::new(Vec::with_capacity(slices.len()));

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= slices.len() {
                        break;
                    }
                    local.push((
                        idx,
                        prepare_doc_meta(slices[idx], base_flags, is_single_doc),
                    ));
                }
                if !local.is_empty() {
                    let mut guard = gathered.lock().expect("sign batch lock");
                    guard.extend(local);
                }
            });
        }
    });

    let mut out = alloc::vec![(0u8, [0u64; 8]); slices.len()];
    for (idx, meta) in gathered.into_inner().expect("sign batch lock") {
        out[idx] = meta;
    }
    out
}

/// Writes 16 MiB `.tvj` packs and `manifest.tvm` from JSON documents.
///
/// Defaults to sequential ingestion (`threads = 1`). Call [`PackBuilder::set_threads`]
/// to enable bounded multi-threaded batch signing (`build_sig512` + ASCII/escape
/// flags) while producing byte-for-byte identical `.tvj` and `manifest.tvm` output.
pub struct PackBuilder {
    dir: std::path::PathBuf,
    target_pack_size: u64,
    threads: usize,
    pack_id: u32,
    next_doc_id: u64,
    payload: Vec<u8>,
    pack_docs: u32,
    manifest: Manifest,
}

impl PackBuilder {
    /// Create a new pack builder targeting `dir` (created if needed).
    pub fn create(dir: &Path) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            target_pack_size: DEFAULT_PACK_SIZE,
            threads: 1,
            pack_id: 0,
            next_doc_id: 0,
            payload: Vec::with_capacity(DEFAULT_PACK_SIZE as usize),
            pack_docs: 0,
            manifest: Manifest::default(),
        })
    }

    /// Override target pack size (useful in tests or custom workloads).
    pub fn set_target_pack_size(&mut self, bytes: u64) {
        self.target_pack_size = bytes.max(4096);
    }

    /// Set the worker thread count for parallel signing/flagging (`1` = sequential, default).
    ///
    /// Parallel batches are bounded to 32 MiB and committed in input order, so
    /// output is byte-for-byte identical across any thread count.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    fn commit_prepared(&mut self, bytes: &[u8], flags: u8, ngram: [u64; 8]) -> io::Result<()> {
        if !self.payload.is_empty()
            && (self.payload.len() as u64).saturating_add(bytes.len() as u64)
                > self.target_pack_size
        {
            self.flush_pack()?;
        }
        let offset = self.payload.len() as u64;
        let length = bytes.len() as u64;
        self.payload.extend_from_slice(bytes);

        self.manifest.docs.push(DocLoc {
            doc_id: self.next_doc_id,
            pack_id: self.pack_id,
            offset,
            length,
            flags,
            ngram,
        });
        self.next_doc_id += 1;
        self.pack_docs += 1;
        Ok(())
    }

    /// Add one JSON document (need not have trailing newline) to the store.
    ///
    /// Intended for medium/large documents (`>= 16 KiB`); each call emits one
    /// 93-byte [`DocLoc`] in `manifest.tvm`.
    pub fn add_document(&mut self, doc: &[u8]) -> io::Result<()> {
        let (flags, ngram) = prepare_doc_meta(doc, 0, true);
        self.commit_prepared(doc, flags, ngram)
    }

    /// Add an NDJSON corpus partitioned into line-aligned page blocks (~64 KiB
    /// by default via `DEFAULT_BLOCK_BYTES`), shrinking `manifest.tvm` by ~500x
    /// vs per-line indexing.
    ///
    /// Note: if hits are uniformly scattered (< 64 KiB apart), unclustered
    /// blocks retain high signatures; prefer [`PackBuilder::add_ndjson_clustered`]
    /// when a low-cardinality routing key exists.
    pub fn add_ndjson_blocks(
        &mut self,
        ndjson: &[u8],
        target_block_bytes: usize,
    ) -> io::Result<()> {
        let target = target_block_bytes.max(4096);
        let mut pos = 0usize;
        let mut batch: Vec<&[u8]> = Vec::with_capacity(BUILD_BATCH_BLOCKS);
        let mut batch_bytes = 0usize;

        while pos < ndjson.len() {
            let mut end = (pos + target).min(ndjson.len());
            if end < ndjson.len() {
                if let Some(nl) = memchr_newline(&ndjson[end..]) {
                    end += nl + 1;
                } else {
                    end = ndjson.len();
                }
            }
            let block = &ndjson[pos..end];
            pos = end;
            if block.is_empty() {
                continue;
            }
            batch_bytes += block.len();
            batch.push(block);

            if batch.len() >= BUILD_BATCH_BLOCKS || batch_bytes >= BUILD_BATCH_BYTES {
                self.flush_signed_batch(&batch, DocLoc::FLAG_NDJSON_BLOCK, false)?;
                batch.clear();
                batch_bytes = 0;
            }
        }
        if !batch.is_empty() {
            self.flush_signed_batch(&batch, DocLoc::FLAG_NDJSON_BLOCK, false)?;
        }
        Ok(())
    }

    fn flush_signed_batch(
        &mut self,
        slices: &[&[u8]],
        base_flags: u8,
        is_single_doc: bool,
    ) -> io::Result<()> {
        let metas = sign_batch_parallel(slices, self.threads, base_flags, is_single_doc);
        for (&slice, (flags, ngram)) in slices.iter().zip(metas) {
            self.commit_prepared(slice, flags, ngram)?;
        }
        Ok(())
    }

    fn flush_clustered_flat_batch(
        &mut self,
        buf: &[u8],
        ranges: &[(usize, usize)],
    ) -> io::Result<()> {
        let refs: Vec<&[u8]> = ranges.iter().map(|&(s, e)| &buf[s..e]).collect();
        self.flush_signed_batch(&refs, DocLoc::FLAG_NDJSON_BLOCK, false)
    }

    /// Add an NDJSON corpus **clustered by routing key** into line-aligned page
    /// blocks (`DEFAULT_BLOCK_BYTES`). Co-locating records with matching low-
    /// cardinality values turns uniform scattered matches into contiguous runs so
    /// [`prune_by_ngram_any`] + [`super::pack::cut_units`] skips `>= 98%` of pack I/O.
    pub fn add_ndjson_clustered<K, F>(
        &mut self,
        ndjson: &[u8],
        target_block_bytes: usize,
        route_key: F,
    ) -> io::Result<()>
    where
        K: Ord,
        F: Fn(&[u8]) -> K,
    {
        let target = target_block_bytes.max(4096);
        let mut groups: BTreeMap<K, Vec<&[u8]>> = BTreeMap::new();
        let mut pos = 0usize;
        while pos < ndjson.len() {
            let line_len = memchr_newline(&ndjson[pos..]).unwrap_or(ndjson.len() - pos);
            let mut line = &ndjson[pos..pos + line_len];
            pos += line_len + usize::from(pos + line_len < ndjson.len());
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if line.is_empty() {
                continue;
            }
            let key = route_key(line);
            groups.entry(key).or_default().push(line);
        }

        let mut batch_buf: Vec<u8> = Vec::with_capacity(
            BUILD_BATCH_BLOCKS
                .saturating_mul(target)
                .min(BUILD_BATCH_BYTES)
                .max(target + 4096),
        );
        let mut batch_ranges: Vec<(usize, usize)> = Vec::with_capacity(BUILD_BATCH_BLOCKS);

        for (_, lines) in groups {
            let mut block_start = batch_buf.len();
            for line in lines {
                if batch_buf.len() > block_start
                    && (batch_buf.len() - block_start) + line.len() + 1 > target
                {
                    batch_ranges.push((block_start, batch_buf.len()));
                    if batch_ranges.len() >= BUILD_BATCH_BLOCKS
                        || batch_buf.len() >= BUILD_BATCH_BYTES
                    {
                        self.flush_clustered_flat_batch(&batch_buf, &batch_ranges)?;
                        batch_buf.clear();
                        batch_ranges.clear();
                    }
                    block_start = batch_buf.len();
                }
                batch_buf.extend_from_slice(line);
                batch_buf.push(b'\n');
            }
            if batch_buf.len() > block_start {
                batch_ranges.push((block_start, batch_buf.len()));
                if batch_ranges.len() >= BUILD_BATCH_BLOCKS || batch_buf.len() >= BUILD_BATCH_BYTES
                {
                    self.flush_clustered_flat_batch(&batch_buf, &batch_ranges)?;
                    batch_buf.clear();
                    batch_ranges.clear();
                }
            }
        }
        if !batch_ranges.is_empty() {
            self.flush_clustered_flat_batch(&batch_buf, &batch_ranges)?;
        }
        Ok(())
    }

    /// Add every non-empty line from an NDJSON slice as an individual [`DocLoc`].
    ///
    /// Prefer [`PackBuilder::add_ndjson_blocks`] or [`PackBuilder::add_ndjson_clustered`]
    /// for short NDJSON lines (`< 1 KiB`), where per-line 93-byte [`DocLoc`]
    /// records bloat `manifest.tvm`.
    pub fn add_ndjson(&mut self, ndjson: &[u8]) -> io::Result<()> {
        let mut pos = 0usize;
        let mut batch: Vec<&[u8]> = Vec::with_capacity(BUILD_BATCH_DOCS);
        let mut batch_bytes = 0usize;

        while pos < ndjson.len() {
            let line_len = memchr_newline(&ndjson[pos..]).unwrap_or(ndjson.len() - pos);
            let mut line = &ndjson[pos..pos + line_len];
            pos += line_len + usize::from(pos + line_len < ndjson.len());
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if line.is_empty() {
                continue;
            }
            batch_bytes += line.len();
            batch.push(line);
            if batch.len() >= BUILD_BATCH_DOCS || batch_bytes >= BUILD_BATCH_BYTES {
                self.flush_signed_batch(&batch, 0, true)?;
                batch.clear();
                batch_bytes = 0;
            }
        }
        if !batch.is_empty() {
            self.flush_signed_batch(&batch, 0, true)?;
        }
        Ok(())
    }

    fn flush_pack(&mut self) -> io::Result<()> {
        if self.payload.is_empty() && self.pack_docs == 0 {
            return Ok(());
        }
        let filename = std::format!("pack_{:05}.tvj", self.pack_id);
        let path = self.dir.join(&filename);
        let crc = crc32_ieee(&self.payload);
        let header = PackHeader {
            pack_id: self.pack_id,
            doc_count: self.pack_docs,
            content_len: self.payload.len() as u64,
            content_crc32: crc,
        };
        let mut hdr_bytes = Vec::with_capacity(PackHeader::SIZE);
        header.extend(&mut hdr_bytes);

        let mut f = File::create(&path)?;
        f.write_all(&hdr_bytes)?;
        f.write_all(&self.payload)?;
        f.flush()?;

        self.manifest.packs.push(PackRecord {
            pack_id: self.pack_id,
            filename,
            doc_count: self.pack_docs,
            content_len: self.payload.len() as u64,
            content_crc32: crc,
        });

        self.pack_id += 1;
        self.pack_docs = 0;
        self.payload.clear();
        Ok(())
    }

    /// Flush remaining pack data and write `manifest.tvm` atomically.
    pub fn finish(mut self) -> io::Result<Manifest> {
        self.flush_pack()?;
        let encoded = self.manifest.encode();
        let tmp_path = self.dir.join("manifest.tvm.tmp");
        let final_path = self.dir.join("manifest.tvm");
        fs::write(&tmp_path, &encoded)?;
        fs::rename(&tmp_path, &final_path)?;
        Ok(self.manifest)
    }
}

/// Telemetry returned by [`parallel_pack_query`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackQueryStats {
    pub total_docs: usize,
    pub pruned_docs: usize,
    pub surviving_docs: usize,
    pub total_pack_bytes: u64,
    pub bytes_read: u64,
    pub units_issued: usize,
}

/// Query a `.tvj` pack store using `ParallelBuffered` extent I/O:
/// 1. Loads `manifest.tvm` once.
/// 2. Delegates to [`parallel_pack_query_manifest_any`].
pub fn parallel_pack_query<T, F>(
    store_dir: &Path,
    threads: usize,
    query_sig: Option<&JsonSig512>,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
{
    let sigs = query_sig.map_or(&[][..], core::slice::from_ref);
    parallel_pack_query_any(store_dir, threads, sigs, prefilter, per_doc)
}

/// Disjunction (`OR`) variant of [`parallel_pack_query`]: loads `manifest.tvm`
/// once and prunes packs against any branch in `query_sigs` (empty = no pruning).
pub fn parallel_pack_query_any<T, F>(
    store_dir: &Path,
    threads: usize,
    query_sigs: &[JsonSig512],
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
{
    let manifest_bytes = fs::read(store_dir.join("manifest.tvm"))?;
    let manifest = Manifest::decode(&manifest_bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    parallel_pack_query_manifest_any(
        store_dir, &manifest, threads, query_sigs, prefilter, per_doc,
    )
}

/// Decode slice bytes as `&str`, bypassing UTF-8 validation only when `loc`
/// carries [`DocLoc::FLAG_PURE_ASCII`] and SIMD byte check confirms every byte `< 0x80`.
#[inline]
fn decode_doc_str<'a>(slice: &'a [u8], loc: &DocLoc) -> Option<&'a str> {
    if loc.is_pure_ascii() && is_pure_ascii_simd(slice) {
        // SAFETY: `is_pure_ascii_simd(slice)` just verified every byte is `< 0x80`, hence valid UTF-8.
        Some(unsafe { core::str::from_utf8_unchecked(slice) })
    } else {
        core::str::from_utf8(slice).ok()
    }
}

fn validate_pack_filename(name: &str) -> io::Result<()> {
    if name.is_empty() || name.contains('/') || name.contains('\\') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid pack filename",
        ));
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid pack filename",
        )),
    }
}

/// Shared worker-pool executor for `.tvj` pack store queries.
fn execute_pack_plan<T, F>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sigs: &[JsonSig512],
    process_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&[u8], &DocLoc, &mut ParserScratch, &mut Vec<T>) + Sync,
{
    for p in &manifest.packs {
        validate_pack_filename(&p.filename)?;
    }
    let total_pack_bytes: u64 = manifest
        .packs
        .iter()
        .fold(0u64, |acc, p| acc.saturating_add(p.content_len));
    let total_docs = manifest.docs.len();

    let active: Vec<u32> = manifest
        .docs
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.is_deleted() && !d.is_empty())
        .map(|(i, _)| i as u32)
        .collect();

    let (kept, pruned_docs) = prune_by_ngram_any(active, &manifest.docs, query_sigs);
    let surviving_docs = kept.len();
    if kept.is_empty() {
        return Ok((
            Vec::new(),
            PackQueryStats {
                total_docs,
                pruned_docs,
                surviving_docs: 0,
                total_pack_bytes,
                bytes_read: 0,
                units_issued: 0,
            },
        ));
    }

    let plan = PackPlan::build(manifest, &kept);
    let bytes_read: u64 = plan
        .units
        .iter()
        .fold(0u64, |acc, u| acc.saturating_add(u.len));
    let units_issued = plan.units.len();
    let stats = PackQueryStats {
        total_docs,
        pruned_docs,
        surviving_docs,
        total_pack_bytes,
        bytes_read,
        units_issued,
    };

    type UnitBucket<U> = ((u32, u32), Vec<U>);
    let n_workers = threads.max(1).min(plan.units.len().max(1));
    let next_unit = AtomicUsize::new(0);
    let buckets: Mutex<Vec<UnitBucket<T>>> = Mutex::new(Vec::with_capacity(units_issued));

    #[cfg(unix)]
    let pack_files: Vec<Option<File>> = {
        let mut files: Vec<Option<File>> = (0..manifest.packs.len()).map(|_| None).collect();
        for u in &plan.units {
            let p_idx = u.pack as usize;
            if let Some(slot) = files.get_mut(p_idx)
                && slot.is_none()
            {
                *slot = Some(File::open(store_dir.join(&manifest.packs[p_idx].filename))?);
            }
        }
        files
    };
    #[cfg(not(unix))]
    let pack_paths: Vec<std::path::PathBuf> = manifest
        .packs
        .iter()
        .map(|p| store_dir.join(&p.filename))
        .collect();

    std::thread::scope(|s| -> io::Result<()> {
        let mut handles = Vec::with_capacity(n_workers);
        #[cfg(unix)]
        let pack_files_ref = &pack_files;
        #[cfg(not(unix))]
        let pack_paths_ref = &pack_paths;
        for _ in 0..n_workers {
            handles.push(s.spawn(|| -> io::Result<()> {
                let mut read_buf =
                    Vec::with_capacity(UNIT_BYTES as usize + MAX_EXTENT_GAP as usize);
                let mut scratch = ParserScratch::with_capacity(4096);
                #[cfg(not(unix))]
                let mut open_files: Vec<Option<File>> =
                    (0..pack_paths_ref.len()).map(|_| None).collect();
                let mut local: Vec<UnitBucket<T>> = Vec::new();

                loop {
                    let ui = next_unit.fetch_add(1, Ordering::Relaxed);
                    if ui >= plan.units.len() {
                        break;
                    }
                    let u = plan.units[ui];
                    let p_idx = u.pack as usize;
                    let pack = manifest.packs.get(p_idx).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid pack index in plan")
                    })?;
                    if u.start
                        .checked_add(u.len)
                        .is_none_or(|end| end > pack.content_len)
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "pack unit exceeds declared content_len",
                        ));
                    }
                    let seek_off =
                        (PackHeader::SIZE as u64)
                            .checked_add(u.start)
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "pack unit offset overflow",
                                )
                            })?;
                    let len = usize::try_from(u.len).map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "pack unit exceeds address space",
                        )
                    })?;
                    read_buf.resize(len, 0);
                    #[cfg(unix)]
                    {
                        let file = pack_files_ref[p_idx].as_ref().expect("opened above");
                        file.read_exact_at(&mut read_buf[..len], seek_off)?;
                    }
                    #[cfg(not(unix))]
                    {
                        if open_files[p_idx].is_none() {
                            open_files[p_idx] = Some(File::open(&pack_paths_ref[p_idx])?);
                        }
                        let file = open_files[p_idx].as_mut().expect("opened above");
                        file.seek(SeekFrom::Start(seek_off))?;
                        file.read_exact(&mut read_buf[..len])?;
                    }

                    let mut unit_out = Vec::new();
                    for &di in &plan.files[u.first as usize..u.last as usize] {
                        let loc = &manifest.docs[di as usize];
                        let rel_start_u64 = loc.offset.checked_sub(u.start).ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "doc offset precedes unit start",
                            )
                        })?;
                        let rel_start = usize::try_from(rel_start_u64).map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "doc offset exceeds address space",
                            )
                        })?;
                        let doc_len = usize::try_from(loc.length).map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "doc length exceeds address space",
                            )
                        })?;
                        let rel_end = rel_start.checked_add(doc_len).ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "doc extent overflow")
                        })?;
                        let slice = read_buf.get(rel_start..rel_end).ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                "doc extent out of unit bounds",
                            )
                        })?;
                        process_doc(slice, loc, &mut scratch, &mut unit_out);
                    }
                    if !unit_out.is_empty() {
                        local.push(((u.pack, u.first), unit_out));
                    }
                }

                if !local.is_empty() {
                    let mut guard = buckets.lock().expect("bucket lock");
                    guard.extend(local);
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().expect("worker panicked")?;
        }
        Ok(())
    })?;

    Ok((
        merge_buckets(buckets.into_inner().expect("bucket lock")),
        stats,
    ))
}

/// Query a `.tvj` pack store against an already-decoded [`Manifest`]:
/// 1. Prunes non-matching documents via [`prune_by_ngram_any`] (0 bytes read!).
/// 2. Cuts surviving extents via [`super::pack::cut_units`] (skipping holes `>= MAX_EXTENT_GAP`).
/// 3. Workers steal units atomically, read only surviving extents into a reusable
///    thread-local buffer, optionally run `prefilter`, bypass `from_utf8` under
///    `FLAG_PURE_ASCII`, and call `per_doc`.
/// 4. Merges buckets deterministically by `(pack, first)`.
pub fn parallel_pack_query_manifest<T, F>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sig: Option<&JsonSig512>,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
{
    let sigs = query_sig.map_or(&[][..], core::slice::from_ref);
    parallel_pack_query_manifest_any(store_dir, manifest, threads, sigs, prefilter, per_doc)
}

/// Disjunction (`OR`) variant of [`parallel_pack_query_manifest`].
///
/// Prunes documents that fail every signature in `query_sigs` (empty = no pruning).
pub fn parallel_pack_query_manifest_any<T, F>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sigs: &[JsonSig512],
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
{
    execute_pack_plan(
        store_dir,
        manifest,
        threads,
        query_sigs,
        |slice, loc, scratch, unit_out| {
            if let Some(pf) = prefilter
                && !pf.matches(slice)
            {
                return;
            }
            if let Some(text) = decode_doc_str(slice, loc)
                && let Some(v) = per_doc(text, loc, scratch)
            {
                unit_out.push(v);
            }
        },
    )
}

/// Query a block-packed `.tvj` store (`add_ndjson_blocks` / `add_ndjson_clustered`):
/// prunes 64 KiB page blocks via `query_sig`, reads surviving extents into reused
/// worker buffers, and runs mask-first line dispatch ([`JsonMask::for_each_matching_line`])
/// or full line iteration when `mask` is `None`.
pub fn parallel_pack_block_query<T, F>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sig: Option<&JsonSig512>,
    mask: Option<&JsonMask>,
    per_line: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&str, usize, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
{
    let sigs = query_sig.map_or(&[][..], core::slice::from_ref);
    parallel_pack_block_query_any(store_dir, manifest, threads, sigs, mask, per_line)
}

/// Disjunction (`OR`) variant of [`parallel_pack_block_query`]: prunes 64 KiB
/// page blocks against any signature in `query_sigs` (such as
/// [`JsonMask::to_query_sigs512`]) before running `mask`.
pub fn parallel_pack_block_query_any<T, F>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sigs: &[JsonSig512],
    mask: Option<&JsonMask>,
    per_line: F,
) -> io::Result<(Vec<T>, PackQueryStats)>
where
    T: Send,
    F: Fn(&str, usize, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
{
    execute_pack_plan(
        store_dir,
        manifest,
        threads,
        query_sigs,
        |slice, loc, scratch, unit_out| {
            if let Some(m) = mask {
                m.for_each_matching_line(slice, |line, hit_off| {
                    if let Some(text) = decode_doc_str(line, loc)
                        && let Some(v) = per_line(text, hit_off, loc, scratch)
                    {
                        unit_out.push(v);
                    }
                });
            } else {
                let Some(block_str) = decode_doc_str(slice, loc) else {
                    return;
                };
                let block_bytes = block_str.as_bytes();
                let mut pos = 0usize;
                while pos < block_bytes.len() {
                    let line_len =
                        memchr_newline(&block_bytes[pos..]).unwrap_or(block_bytes.len() - pos);
                    let line = trim_ndjson_line(&block_bytes[pos..pos + line_len]);
                    pos += line_len + usize::from(pos + line_len < block_bytes.len());
                    if line.is_empty() {
                        continue;
                    }
                    // SAFETY: `block_str` is valid UTF-8 and trimmed on ASCII whitespace.
                    let text = unsafe { core::str::from_utf8_unchecked(line) };
                    if let Some(v) = per_line(text, 0, loc, scratch) {
                        unit_out.push(v);
                    }
                }
            }
        },
    )
}
