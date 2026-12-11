// SPDX-License-Identifier: Apache-2.0

//! `ParallelBuffered` NDJSON & Tesla Pack execution engine (`std`).
use super::mask::JsonMask;
use super::ngram::{JsonSig512, build_sig512_with_flags};
use super::pack::{
    DEFAULT_PACK_SIZE, DocLoc, MAX_EXTENT_GAP, Manifest, PackHeader, PackPlan, PackRecord,
    UNIT_BYTES, crc32_ieee, merge_buckets, prune_by_ngram_any,
};
use super::prefilter::{NibblePrefilter, is_pure_ascii_simd, memchr_newline};
use crate::index_parser::ParserScratch;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, Read, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    vec::Vec,
};
#[derive(Clone, Copy, Debug)]
pub struct NdjsonUnit {
    pub claim_idx: usize,
    pub start: usize,
    pub end: usize,
}
#[inline]
fn split_after_newline(bytes: &[u8], start: usize, step: usize) -> usize {
    let end = (start + step).min(bytes.len());
    if end < bytes.len() {
        memchr_newline(&bytes[end..]).map_or(bytes.len(), |nl| end + nl + 1)
    } else {
        end
    }
}
pub fn cut_ndjson_units(bytes: &[u8], unit_bytes: usize) -> Vec<NdjsonUnit> {
    let (target, mut units, mut start, mut claim_idx) =
        (unit_bytes.max(1024), Vec::new(), 0usize, 0usize);
    while start < bytes.len() {
        let end = split_after_newline(bytes, start, target);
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
fn trim_ndjson_line(line: &[u8]) -> &[u8] {
    let mut s = line.strip_suffix(b"\r").unwrap_or(line);
    while let Some(&b) = s.first()
        && matches!(b, b' ' | b'\t')
    {
        s = &s[1..];
    }
    s
}
#[inline]
fn next_line<'a>(buf: &mut &'a [u8]) -> Option<&'a [u8]> {
    while !buf.is_empty() {
        let len = memchr_newline(buf).unwrap_or(buf.len());
        let line = buf[..len].strip_suffix(b"\r").unwrap_or(&buf[..len]);
        *buf = &buf[len + usize::from(len < buf.len())..];
        if !line.is_empty() {
            return Some(line);
        }
    }
    None
}
fn run_ndjson_units<T: Send, F: Fn(&[u8], &mut ParserScratch, &mut Vec<T>) + Sync>(
    input: &str,
    threads: usize,
    process_unit: F,
) -> Vec<T> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Vec::new();
    }
    let n_threads = threads.max(1);
    if n_threads == 1 || bytes.len() < UNIT_BYTES as usize {
        let (mut scratch, mut out) = (ParserScratch::with_capacity(4096), Vec::new());
        process_unit(bytes, &mut scratch, &mut out);
        return out;
    }
    let units = cut_ndjson_units(bytes, UNIT_BYTES as usize);
    let (next_unit, n_workers) = (AtomicUsize::new(0), n_threads.min(units.len()));
    let mut all_buckets = Vec::with_capacity(units.len());
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..n_workers)
            .map(|_| {
                s.spawn(|| {
                    let (mut scratch, mut local) = (ParserScratch::with_capacity(4096), Vec::new());
                    loop {
                        let idx = next_unit.fetch_add(1, Ordering::Relaxed);
                        if idx >= units.len() {
                            break;
                        }
                        let (u, mut chunk_out) = (units[idx], Vec::new());
                        process_unit(&bytes[u.start..u.end], &mut scratch, &mut chunk_out);
                        if !chunk_out.is_empty() {
                            local.push((u.claim_idx, chunk_out));
                        }
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            all_buckets.extend(h.join().expect("worker panicked"));
        }
    });
    merge_buckets(all_buckets)
}
#[inline(always)]
fn for_each_trimmed_line(mut rem: &[u8], mut f: impl FnMut(&str)) {
    while let Some(raw) = next_line(&mut rem) {
        let line = trim_ndjson_line(raw);
        if !line.is_empty() {
            f(unsafe { core::str::from_utf8_unchecked(line) });
        }
    }
}
pub fn parallel_ndjson_slice<T: Send, F: Fn(&str, &mut ParserScratch) -> Option<T> + Sync>(
    input: &str,
    threads: usize,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> Vec<T> {
    run_ndjson_units(input, threads, |rem, scratch, out| {
        for_each_trimmed_line(rem, |line| {
            if prefilter.is_none_or(|pf| pf.matches(line.as_bytes()))
                && let Some(v) = per_doc(line, scratch)
            {
                out.push(v);
            }
        });
    })
}
pub fn parallel_ndjson_mask_slice<
    T: Send,
    F: Fn(&str, usize, &mut ParserScratch) -> Option<T> + Sync,
>(
    input: &str,
    threads: usize,
    mask: &JsonMask,
    per_doc: F,
) -> Vec<T> {
    run_ndjson_units(input, threads, |unit_bytes, scratch, out| {
        mask.for_each_matching_line(unit_bytes, |line, hit| {
            if let Some(v) = per_doc(
                unsafe { core::str::from_utf8_unchecked(line) },
                hit,
                scratch,
            ) {
                out.push(v);
            }
        });
    })
}
pub fn parallel_ndjson_mask_count(input: &str, threads: usize, mask: &JsonMask) -> usize {
    let (bytes, n_threads) = (input.as_bytes(), threads.max(1));
    if bytes.is_empty() {
        return 0;
    }
    if n_threads == 1 || bytes.len() < UNIT_BYTES as usize {
        return mask.count_decided_lines(bytes);
    }
    let (step, mut start) = ((bytes.len() / n_threads).max(1024), 0usize);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        while start < bytes.len() {
            let end = split_after_newline(bytes, start, step);
            let chunk = &bytes[start..end];
            handles.push(s.spawn(move || mask.count_decided_lines(chunk)));
            start = end;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .sum()
    })
}
pub fn parallel_ndjson_file<T: Send, F: Fn(&str, &mut ParserScratch) -> Option<T> + Sync>(
    path: &Path,
    threads: usize,
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<Vec<T>> {
    let (mut file, max_cap) = (File::open(path)?, DEFAULT_PACK_SIZE as usize);
    let chunk_cap = file.metadata().map_or(max_cap, |m| {
        usize::try_from(m.len())
            .unwrap_or(max_cap)
            .saturating_add(1)
            .clamp(4096, max_cap)
    });
    let (mut buf, mut valid_len, mut results) = (alloc::vec![0u8; chunk_cap], 0usize, Vec::new());
    loop {
        if valid_len == buf.len() {
            buf.resize(buf.len().saturating_mul(2).max(valid_len + 65536), 0);
        }
        let (scan_from, mut eof) = (valid_len, false);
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
        } else if let Some(rel) = buf[scan_from..valid_len].iter().rposition(|&b| b == b'\n') {
            scan_from + rel + 1
        } else if let Some(prev) = buf[..scan_from].iter().rposition(|&b| b == b'\n') {
            prev + 1
        } else {
            continue;
        };
        let text = core::str::from_utf8(&buf[..process_end])
            .map_err(|_| invalid_data("invalid UTF-8 in NDJSON"))?;
        results.append(&mut parallel_ndjson_slice(
            text, threads, prefilter, &per_doc,
        ));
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
const BUILD_BATCH_BLOCKS: usize = 512;
const BUILD_BATCH_DOCS: usize = 4096;
const BUILD_BATCH_BYTES: usize = 32 * 1024 * 1024;
fn prepare_doc_meta(bytes: &[u8], base_flags: u8, is_single_doc: bool) -> (u8, [u64; 8]) {
    let (sig, pure_ascii, no_escapes) = build_sig512_with_flags(bytes);
    let mut flags = base_flags
        | if is_single_doc && bytes.is_empty() {
            DocLoc::FLAG_EMPTY
        } else {
            0
        }
        | if pure_ascii {
            DocLoc::FLAG_PURE_ASCII
        } else {
            0
        }
        | if no_escapes {
            DocLoc::FLAG_NO_ESCAPES
        } else {
            0
        };
    if is_single_doc
        && bytes
            .iter()
            .find(|&&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            == Some(&b'{')
    {
        flags |= DocLoc::FLAG_IS_OBJECT;
    }
    (flags, sig.into_words())
}
fn sign_batch_parallel(
    slices: &[&[u8]],
    threads: usize,
    base_flags: u8,
    single: bool,
) -> Vec<(u8, [u64; 8])> {
    if threads <= 1 || slices.len() <= 1 {
        return slices
            .iter()
            .map(|&s| prepare_doc_meta(s, base_flags, single))
            .collect();
    }
    let chunk_size = slices.len().div_ceil(threads.min(slices.len()));
    let mut out = alloc::vec![(0u8, [0u64; 8]); slices.len()];
    std::thread::scope(|s| {
        for (ic, oc) in slices.chunks(chunk_size).zip(out.chunks_mut(chunk_size)) {
            s.spawn(move || {
                ic.iter()
                    .zip(oc)
                    .for_each(|(&sl, dst)| *dst = prepare_doc_meta(sl, base_flags, single))
            });
        }
    });
    out
}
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
    pub fn set_target_pack_size(&mut self, bytes: u64) {
        self.target_pack_size = bytes.max(4096);
    }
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
        self.payload.extend_from_slice(bytes);
        self.manifest.docs.push(DocLoc {
            doc_id: self.next_doc_id,
            pack_id: self.pack_id,
            offset,
            length: bytes.len() as u64,
            flags,
            ngram,
        });
        self.next_doc_id += 1;
        self.pack_docs += 1;
        Ok(())
    }
    pub fn add_document(&mut self, doc: &[u8]) -> io::Result<()> {
        let (flags, ngram) = prepare_doc_meta(doc, 0, true);
        self.commit_prepared(doc, flags, ngram)
    }
    fn flush_signed_batch(
        &mut self,
        slices: &[&[u8]],
        base_flags: u8,
        single: bool,
    ) -> io::Result<()> {
        for (&slice, (flags, ngram)) in slices.iter().zip(sign_batch_parallel(
            slices,
            self.threads,
            base_flags,
            single,
        )) {
            self.commit_prepared(slice, flags, ngram)?;
        }
        Ok(())
    }
    fn ingest_slices<'a>(
        &mut self,
        max_docs: usize,
        base_flags: u8,
        single: bool,
        iter: impl Iterator<Item = &'a [u8]>,
    ) -> io::Result<()> {
        let (mut batch, mut batch_bytes) = (Vec::with_capacity(max_docs), 0usize);
        for slice in iter {
            batch_bytes += slice.len();
            batch.push(slice);
            if batch.len() >= max_docs || batch_bytes >= BUILD_BATCH_BYTES {
                self.flush_signed_batch(&batch, base_flags, single)?;
                batch.clear();
                batch_bytes = 0;
            }
        }
        if !batch.is_empty() {
            self.flush_signed_batch(&batch, base_flags, single)?;
        }
        Ok(())
    }
    fn flush_clustered_if_full(
        &mut self,
        buf: &mut Vec<u8>,
        ranges: &mut Vec<(usize, usize)>,
        force: bool,
    ) -> io::Result<()> {
        if !ranges.is_empty()
            && (force || ranges.len() >= BUILD_BATCH_BLOCKS || buf.len() >= BUILD_BATCH_BYTES)
        {
            let refs: Vec<&[u8]> = ranges.iter().map(|&(s, e)| &buf[s..e]).collect();
            self.flush_signed_batch(&refs, DocLoc::FLAG_NDJSON_BLOCK, false)?;
            buf.clear();
            ranges.clear();
        }
        Ok(())
    }
    pub fn add_ndjson_clustered<K: Ord, F: Fn(&[u8]) -> K>(
        &mut self,
        ndjson: &[u8],
        target_block_bytes: usize,
        route_key: F,
    ) -> io::Result<()> {
        let (target, mut rem) = (target_block_bytes.max(4096), ndjson);
        let mut cache: Vec<(K, Vec<&[u8]>)> = Vec::with_capacity(16);
        let mut overflow: Option<BTreeMap<K, Vec<&[u8]>>> = None;
        while let Some(line) = next_line(&mut rem) {
            let key = route_key(line);
            if let Some(map) = &mut overflow {
                map.entry(key).or_default().push(line);
            } else if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
                cache[pos].1.push(line);
                if pos != 0 {
                    cache.swap(0, pos);
                }
            } else if cache.len() < 16 {
                cache.push((key, alloc::vec![line]));
            } else {
                let mut map: BTreeMap<K, Vec<&[u8]>> = cache.drain(..).collect();
                map.entry(key).or_default().push(line);
                overflow = Some(map);
            }
        }
        let ordered = overflow.map_or_else(
            || {
                cache.sort_by(|a, b| a.0.cmp(&b.0));
                cache
            },
            |m| m.into_iter().collect(),
        );
        let cap = BUILD_BATCH_BLOCKS
            .saturating_mul(target)
            .min(BUILD_BATCH_BYTES)
            .max(target + 4096);
        let (mut buf, mut ranges) = (
            Vec::with_capacity(cap),
            Vec::with_capacity(BUILD_BATCH_BLOCKS),
        );
        for (_, lines) in ordered {
            let mut bstart = buf.len();
            for line in lines {
                if buf.len() > bstart && (buf.len() - bstart) + line.len() + 1 > target {
                    ranges.push((bstart, buf.len()));
                    self.flush_clustered_if_full(&mut buf, &mut ranges, false)?;
                    bstart = buf.len();
                }
                buf.extend_from_slice(line);
                buf.push(b'\n');
            }
            if buf.len() > bstart {
                ranges.push((bstart, buf.len()));
                self.flush_clustered_if_full(&mut buf, &mut ranges, false)?;
            }
        }
        self.flush_clustered_if_full(&mut buf, &mut ranges, true)
    }
    pub fn add_ndjson_blocks(
        &mut self,
        ndjson: &[u8],
        target_block_bytes: usize,
    ) -> io::Result<()> {
        let (target, mut pos) = (target_block_bytes.max(4096), 0usize);
        self.ingest_slices(
            BUILD_BATCH_BLOCKS,
            DocLoc::FLAG_NDJSON_BLOCK,
            false,
            core::iter::from_fn(|| {
                while pos < ndjson.len() {
                    let end = split_after_newline(ndjson, pos, target);
                    let block = &ndjson[pos..end];
                    pos = end;
                    if !block.is_empty() {
                        return Some(block);
                    }
                }
                None
            }),
        )
    }
    pub fn add_ndjson(&mut self, mut ndjson: &[u8]) -> io::Result<()> {
        self.ingest_slices(
            BUILD_BATCH_DOCS,
            0,
            true,
            core::iter::from_fn(|| next_line(&mut ndjson)),
        )
    }
    fn flush_pack(&mut self) -> io::Result<()> {
        if self.payload.is_empty() && self.pack_docs == 0 {
            return Ok(());
        }
        let (filename, crc, clen) = (
            std::format!("pack_{:05}.tvj", self.pack_id),
            crc32_ieee(&self.payload),
            self.payload.len() as u64,
        );
        let mut hdr = Vec::with_capacity(PackHeader::SIZE);
        PackHeader {
            pack_id: self.pack_id,
            doc_count: self.pack_docs,
            content_len: clen,
            content_crc32: crc,
        }
        .extend(&mut hdr);
        let mut f = File::create(self.dir.join(&filename))?;
        f.write_all(&hdr)?;
        f.write_all(&self.payload)?;
        f.flush()?;
        self.manifest.packs.push(PackRecord {
            pack_id: self.pack_id,
            filename,
            doc_count: self.pack_docs,
            content_len: clen,
            content_crc32: crc,
        });
        self.pack_id += 1;
        self.pack_docs = 0;
        self.payload.clear();
        Ok(())
    }
    pub fn finish(mut self) -> io::Result<Manifest> {
        self.flush_pack()?;
        let tmp = self.dir.join("manifest.tvm.tmp");
        fs::write(&tmp, self.manifest.encode())?;
        fs::rename(&tmp, self.dir.join("manifest.tvm"))?;
        Ok(self.manifest)
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackQueryStats {
    pub total_docs: usize,
    pub pruned_docs: usize,
    pub surviving_docs: usize,
    pub total_pack_bytes: u64,
    pub bytes_read: u64,
    pub units_issued: usize,
}
#[inline]
fn decode_doc_str<'a>(slice: &'a [u8], loc: &DocLoc) -> Option<&'a str> {
    if loc.is_pure_ascii() && is_pure_ascii_simd(slice) {
        Some(unsafe { core::str::from_utf8_unchecked(slice) })
    } else {
        core::str::from_utf8(slice).ok()
    }
}
fn validate_pack_filename(name: &str) -> io::Result<()> {
    let ok = !name.is_empty()
        && !name.contains(['/', '\\'])
        && matches!(
            (
                Path::new(name).components().next(),
                Path::new(name).components().nth(1)
            ),
            (Some(std::path::Component::Normal(_)), None)
        );
    req(ok.then_some(()), "invalid pack filename")
}
fn invalid_data(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn req<T>(o: Option<T>, msg: &'static str) -> io::Result<T> {
    o.ok_or_else(|| invalid_data(msg))
}
fn try_u(v: u64, msg: &'static str) -> io::Result<usize> {
    usize::try_from(v).map_err(|_| invalid_data(msg))
}
fn execute_pack_plan<T: Send, F: Fn(&[u8], &DocLoc, &mut ParserScratch, &mut Vec<T>) + Sync>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sigs: &[JsonSig512],
    process_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)> {
    for p in &manifest.packs {
        validate_pack_filename(&p.filename)?;
    }
    let total_pack_bytes = manifest
        .packs
        .iter()
        .fold(0u64, |a, p| a.saturating_add(p.content_len));
    let total_docs = manifest.docs.len();
    let active: Vec<u32> = manifest
        .docs
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.is_deleted() && !d.is_empty())
        .map(|(i, _)| i as u32)
        .collect();
    let (kept, pruned_docs) = prune_by_ngram_any(active, &manifest.docs, query_sigs);
    if kept.is_empty() {
        return Ok((
            Vec::new(),
            PackQueryStats {
                total_docs,
                pruned_docs,
                total_pack_bytes,
                ..PackQueryStats::default()
            },
        ));
    }
    let plan = PackPlan::build(manifest, &kept);
    let stats = PackQueryStats {
        total_docs,
        pruned_docs,
        surviving_docs: kept.len(),
        total_pack_bytes,
        bytes_read: plan.units.iter().fold(0u64, |a, u| a.saturating_add(u.len)),
        units_issued: plan.units.len(),
    };
    let (n_workers, next_unit) = (
        threads.max(1).min(plan.units.len().max(1)),
        AtomicUsize::new(0),
    );
    #[cfg(unix)]
    let pack_files: Vec<Option<File>> = {
        let mut files: Vec<Option<File>> = (0..manifest.packs.len()).map(|_| None).collect();
        for u in &plan.units {
            if let Some(slot) = files.get_mut(u.pack as usize)
                && slot.is_none()
            {
                *slot = Some(File::open(
                    store_dir.join(&manifest.packs[u.pack as usize].filename),
                )?);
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
    type UnitBuckets<U> = Vec<((u32, u32), Vec<U>)>;
    let mut all_buckets = Vec::with_capacity(plan.units.len());
    std::thread::scope(|s| -> io::Result<()> {
        let handles: Vec<_> = (0..n_workers)
            .map(|_| {
                s.spawn(|| -> io::Result<UnitBuckets<T>> {
                    let (mut read_buf, mut scratch, mut local) = (
                        alloc::vec![0u8; UNIT_BYTES as usize + MAX_EXTENT_GAP as usize],
                        ParserScratch::with_capacity(4096),
                        Vec::new(),
                    );
                    #[cfg(not(unix))]
                    let mut open_files: Vec<Option<File>> =
                        (0..pack_paths.len()).map(|_| None).collect();
                    loop {
                        let ui = next_unit.fetch_add(1, Ordering::Relaxed);
                        if ui >= plan.units.len() {
                            break;
                        }
                        let (u, p_idx) = (plan.units[ui], plan.units[ui].pack as usize);
                        let pack = req(manifest.packs.get(p_idx), "invalid pack index in plan")?;
                        req(
                            u.start
                                .checked_add(u.len)
                                .filter(|&e| e <= pack.content_len),
                            "pack unit exceeds content_len",
                        )?;
                        let seek_off = req(
                            (PackHeader::SIZE as u64).checked_add(u.start),
                            "pack unit offset overflow",
                        )?;
                        let len = try_u(u.len, "pack unit exceeds address space")?;
                        if len > read_buf.len() {
                            read_buf.resize(len, 0);
                        }
                        #[cfg(unix)]
                        pack_files[p_idx]
                            .as_ref()
                            .expect("opened")
                            .read_exact_at(&mut read_buf[..len], seek_off)?;
                        #[cfg(not(unix))]
                        {
                            if open_files[p_idx].is_none() {
                                open_files[p_idx] = Some(File::open(&pack_paths[p_idx])?);
                            }
                            let f = open_files[p_idx].as_mut().expect("opened");
                            f.seek(SeekFrom::Start(seek_off))?;
                            f.read_exact(&mut read_buf[..len])?;
                        }
                        let mut unit_out = Vec::new();
                        for &di in &plan.files[u.first as usize..u.last as usize] {
                            let loc = &manifest.docs[di as usize];
                            let rel = try_u(
                                req(
                                    loc.offset.checked_sub(u.start),
                                    "invalid doc offset in unit",
                                )?,
                                "doc offset overflow",
                            )?;
                            let dlen = try_u(loc.length, "doc length exceeds address space")?;
                            let slice = req(
                                rel.checked_add(dlen)
                                    .and_then(|e| read_buf[..len].get(rel..e)),
                                "doc extent out of bounds",
                            )?;
                            process_doc(slice, loc, &mut scratch, &mut unit_out);
                        }
                        if !unit_out.is_empty() {
                            local.push(((u.pack, u.first), unit_out));
                        }
                    }
                    Ok(local)
                })
            })
            .collect();
        for h in handles {
            all_buckets.extend(h.join().expect("worker panicked")?);
        }
        Ok(())
    })?;
    Ok((merge_buckets(all_buckets), stats))
}
macro_rules! def_single_sig_query {
    ($fn_name:ident => $any:ident ($($a:ident: $at:ty),+ ; $opt:ident: $ot:ty, $cb:ident ; $($bound:tt)+)) => {
        pub fn $fn_name<T: Send, F: $($bound)+>(
            $($a: $at,)+ query_sig: Option<&JsonSig512>, $opt: Option<&$ot>, $cb: F,
        ) -> io::Result<(Vec<T>, PackQueryStats)> {
            $any($($a,)+ query_sig.map_or(&[][..], core::slice::from_ref), $opt, $cb)
        }
    };
}
def_single_sig_query!(parallel_pack_query => parallel_pack_query_any(store_dir: &Path, threads: usize ; prefilter: NibblePrefilter, per_doc ; Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync));
pub fn parallel_pack_query_any<
    T: Send,
    F: Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
>(
    store_dir: &Path,
    threads: usize,
    query_sigs: &[JsonSig512],
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)> {
    let manifest =
        Manifest::decode(&fs::read(store_dir.join("manifest.tvm"))?).map_err(invalid_data)?;
    parallel_pack_query_manifest_any(
        store_dir, &manifest, threads, query_sigs, prefilter, per_doc,
    )
}
def_single_sig_query!(parallel_pack_query_manifest => parallel_pack_query_manifest_any(store_dir: &Path, manifest: &Manifest, threads: usize ; prefilter: NibblePrefilter, per_doc ; Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync));
pub fn parallel_pack_query_manifest_any<
    T: Send,
    F: Fn(&str, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sigs: &[JsonSig512],
    prefilter: Option<&NibblePrefilter>,
    per_doc: F,
) -> io::Result<(Vec<T>, PackQueryStats)> {
    execute_pack_plan(
        store_dir,
        manifest,
        threads,
        query_sigs,
        |slice, loc, scratch, out| {
            if prefilter.is_none_or(|pf| pf.matches(slice))
                && let Some(text) = decode_doc_str(slice, loc)
                && let Some(v) = per_doc(text, loc, scratch)
            {
                out.push(v);
            }
        },
    )
}
def_single_sig_query!(parallel_pack_block_query => parallel_pack_block_query_any(store_dir: &Path, manifest: &Manifest, threads: usize ; mask: JsonMask, per_line ; Fn(&str, usize, &DocLoc, &mut ParserScratch) -> Option<T> + Sync));
pub fn parallel_pack_block_query_any<
    T: Send,
    F: Fn(&str, usize, &DocLoc, &mut ParserScratch) -> Option<T> + Sync,
>(
    store_dir: &Path,
    manifest: &Manifest,
    threads: usize,
    query_sigs: &[JsonSig512],
    mask: Option<&JsonMask>,
    per_line: F,
) -> io::Result<(Vec<T>, PackQueryStats)> {
    execute_pack_plan(
        store_dir,
        manifest,
        threads,
        query_sigs,
        |slice, loc, scratch, out| {
            if let Some(m) = mask {
                m.for_each_matching_line(slice, |line, hit| {
                    if let Some(text) = decode_doc_str(line, loc)
                        && let Some(v) = per_line(text, hit, loc, scratch)
                    {
                        out.push(v);
                    }
                });
            } else if let Some(block_str) = decode_doc_str(slice, loc) {
                for_each_trimmed_line(block_str.as_bytes(), |line| {
                    if let Some(v) = per_line(line, 0, loc, scratch) {
                        out.push(v);
                    }
                });
            }
        },
    )
}
