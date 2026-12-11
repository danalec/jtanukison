// SPDX-License-Identifier: Apache-2.0

//! Tesla Valve (diodic) JSON acceleration layer (`#![no_std]` + `alloc`).
//!
//! ## Tesla Valve Architecture
//!
//! Named after Nikola Tesla's 1920 valvular conduit as described in
//! [`rgx-paper`](https://github.com/danalec/rgx-paper), this layer behaves as a
//! software **diode with zero moving parts**:
//! - **Diodicity (asymmetric cost):** non-matching NDJSON lines or `.tvj`
//!   blocks are rejected on the low-resistance forward path using fixed
//!   bit/SIMD geometry — 512-bit 4-gram signatures ([`JsonSig512`]), rare-pair
//!   SIMD prefilters ([`NibblePrefilter`]), and OR-of-ANDs nibble-cover bitmasks
//!   ([`JsonMask`]) — with **zero false negatives** and **zero Stage-1/Stage-2
//!   parsing**.
//! - **One-way settlement & amortization:** only surviving candidates pay for
//!   full RFC 8259 parsing or JSONPath extraction, while one-time `.tvj` pack
//!   ingestion amortizes across repeated queries via hole-skipping extent reads
//!   ([`cut_units`], [`MAX_EXTENT_GAP`]).
//!
//! ## Submodules
//!
//! - [`mask`]: nibble-cover [`JsonMask`] decision filter with compile-time bitmask evaluation.
//! - [`ngram`]: 512-bit forward/reverse 4-gram signatures ([`JsonSig512`]) for
//!   zero-parse document pruning.
//! - [`prefilter`]: rare-pair SIMD prefiltering ([`NibblePrefilter`]) and SIMD
//!   [`memchr_newline`].
//! - [`pack`]: `no_std` + `alloc` 16 MiB `.tvj` pack format & hole-skipping extent
//!   planner ([`cut_units`], [`MAX_EXTENT_GAP`]).
//! - `parallel` (`std` only): multi-threaded NDJSON and pack query engine.
//!
//! ## Choosing the Right Layer
//!
//! | Workload | Recommended API | Why |
//! |---|---|---|
//! | Selective NDJSON (`< 10%` hits), 1-shot or streaming | [`JsonMask`] / [`NibblePrefilter`] (`parallel_ndjson_mask_*`) | Zero build time, zero manifest, raw SIMD line filtering (`46–59 GB/s`). |
//! | Repeated selective queries on cold NDJSON, low-cardinality routing key | `PackBuilder::add_ndjson_clustered` + `parallel_pack_block_query_any` | ~73 KB manifests, `> 98%` block pruning, `~200x` I/O reduction. |
//! | Large JSON docs (`>= 16 KiB` each), repeated sparse queries | `PackBuilder::add_document` + `parallel_pack_query_any` | 93-byte `DocLoc` overhead is `< 0.6%`; `MAX_EXTENT_GAP` skips cold runs. |
//! | Single JSON doc, dense hits (`> 15–25%`), pretty-printed/escaped JSON | `LazyOndemand`, `parse_tape_into`, `parse` | Avoids prefilter overhead and raw-byte formatting false negatives. |
//!
//! Note: `JsonMask`, `NibblePrefilter`, and `JsonSig512` match raw UTF-8 bytes
//! without normalizing whitespace or `\uXXXX` escapes; verify candidates with
//! `Ondemand` or `Tape` when inputs are not canonical compact JSON.
//!
//! ```rust
//! use jtanukison::tesla::{build_query512, build_sig512, JsonMask, NibblePrefilter};
//!
//! let doc = br#"{"id":2,"status":"error","msg":"timeout"}"#;
//!
//! // 512-bit 4-gram zero-parse signature check
//! let q = build_query512(r#""status":"error""#).unwrap();
//! assert!(build_sig512(doc).contains_query(&q));
//!
//! // Rare-pair SIMD prefilter & nibble-cover mask
//! let pf = NibblePrefilter::new(br#""status":"error""#).unwrap();
//! let mask = JsonMask::literal(br#""status":"error""#).unwrap();
//! assert!(pf.matches(doc));
//! assert_eq!(mask.count_decided_lines(doc), 1);
//! ```

pub mod mask;
pub mod ngram;
pub mod pack;
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub mod parallel;
pub mod prefilter;

pub use mask::{ByteClass, JsonMask, MaskBranch, compile_nibble_cover, extract_u64_after_key};
pub use ngram::{JsonSig512, build_query512, build_query512_any, build_sig512};
pub use pack::{
    DEFAULT_BLOCK_BYTES, DEFAULT_PACK_SIZE, DocLoc, MAX_EXTENT_GAP, Manifest, PackHeader, PackPlan,
    PackRecord, UNIT_BYTES, Unit, cut_units, merge_buckets, prune_by_ngram, prune_by_ngram_any,
};
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub use parallel::{
    NdjsonUnit, PackBuilder, PackQueryStats, cut_ndjson_units, parallel_ndjson_file,
    parallel_ndjson_mask_count, parallel_ndjson_mask_slice, parallel_ndjson_slice,
    parallel_pack_block_query, parallel_pack_block_query_any, parallel_pack_query,
    parallel_pack_query_any, parallel_pack_query_manifest, parallel_pack_query_manifest_any,
};
pub use prefilter::{NibblePrefilter, is_pure_ascii_simd, memchr_newline};

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "std")]
    use alloc::string::String;
    use alloc::vec::Vec;

    #[test]
    fn ngram_and_prefilter_zero_false_negatives() {
        let docs = [
            r#"{"id":1,"status":"ok","msg":"all good"}"#,
            r#"{"id":2,"status":"error","msg":"disk timeout on nvme0"}"#,
            r#"{"id":3,"status":"warn","msg":"retrying"}"#,
            r#"{"id":4,"status":"error","msg":"checksum mismatch"}"#,
        ];
        let q_sig = build_query512(r#""status":"error""#).unwrap();
        let pf = NibblePrefilter::new(br#""status":"error""#).unwrap();

        let mut sig_hits = Vec::new();
        let mut pf_hits = Vec::new();
        for (i, d) in docs.iter().enumerate() {
            let sig = build_sig512(d.as_bytes());
            if sig.contains_query(&q_sig) {
                sig_hits.push(i);
            }
            if pf.matches(d.as_bytes()) {
                pf_hits.push(i);
            }
        }
        assert!(sig_hits.contains(&1) && sig_hits.contains(&3));
        assert!(!sig_hits.contains(&0) && !sig_hits.contains(&2));
        assert_eq!(pf_hits, alloc::vec![1, 3]);
    }

    #[test]
    fn memchr_newline_matches_scalar_across_lengths() {
        for len in [0, 1, 15, 31, 32, 33, 63, 64, 65, 130] {
            let mut buf = alloc::vec![b'a'; len];
            assert_eq!(memchr_newline(&buf), None);
            if len > 0 {
                let pos = len - 1;
                buf[pos] = b'\n';
                assert_eq!(memchr_newline(&buf), Some(pos));
                let mid = len / 2;
                buf[mid] = b'\n';
                assert_eq!(memchr_newline(&buf), Some(mid));
            }
        }
    }

    #[test]
    fn pack_prune_and_cut_units_skips_holes_above_threshold() {
        let q = build_query512("needle").unwrap();
        let mut locs = Vec::new();
        let mut add = |id: u64, off: u64, len: u64, text: &[u8]| {
            locs.push(DocLoc {
                doc_id: id,
                pack_id: 0,
                offset: off,
                length: len,
                flags: 0,
                ngram: build_sig512(text).into_words(),
            });
        };
        add(0, 0, 100, br#"{"v":"needle_0"}"#);
        add(1, 100, 70_000, br#"{"v":"nothing relevant here"}"#);
        add(2, 70_100, 100, br#"{"v":"needle_2"}"#);

        let (kept, pruned) = prune_by_ngram(alloc::vec![0, 1, 2], &locs, Some(&q));
        assert_eq!((kept.as_slice(), pruned), (&[0u32, 2u32][..], 1));
        let units = cut_units(&kept, &[0, 2], &locs);
        assert_eq!(units.len(), 2);
        let read: u64 = units.iter().map(|u| u.len).sum();
        assert_eq!(read, 200);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_ndjson_and_pack_query_roundtrip() {
        use std::fmt::Write as _;
        let mut ndjson = String::new();
        let mut expected_ids = Vec::new();
        for i in 0..5_000u64 {
            if i % 50 == 7 {
                expected_ids.push(i);
                let _ = writeln!(ndjson, "{{\"id\":{i},\"status\":\"error\",\"val\":{i}}}");
            } else {
                let _ = writeln!(ndjson, "{{\"id\":{i},\"status\":\"ok\",\"val\":{i}}}");
            }
        }

        let pf = NibblePrefilter::new(br#""status":"error""#).unwrap();
        let got_slice = parallel_ndjson_slice(&ndjson, 4, Some(&pf), |line, scratch| {
            let mut od = crate::ondemand::Ondemand::from_scratch(line, scratch).ok()?;
            let mut id = None;
            let choker = crate::KeyChoker::new(&["id"]);
            let _ = od
                .root_lazy()
                .ok()?
                .object_entries_choked(&choker, |_, _, v| {
                    id = v.as_u64()?;
                    Ok(false)
                });
            od.into_scratch(scratch);
            id
        });
        assert_eq!(got_slice, expected_ids);

        // Pack builder + parallel_pack_query test in a unique temp subdir.
        let dir =
            std::env::temp_dir().join(std::format!("jtanukison_tv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let mut pb = PackBuilder::create(&dir).unwrap();
            pb.set_target_pack_size(64 * 1024);
            pb.add_ndjson(ndjson.as_bytes()).unwrap();
            pb.finish().unwrap();
        }
        let q_sig = build_query512(r#""status":"error""#).unwrap();
        let (got_pack, stats) =
            parallel_pack_query(&dir, 4, Some(&q_sig), Some(&pf), |line, _loc, scratch| {
                let mut tape = crate::Tape::new();
                crate::parse_tape_into(line, scratch, &mut tape).ok()?;
                tape.root().get("id").and_then(|v| v.as_u64())
            })
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(got_pack, expected_ids);
        assert!(stats.pruned_docs > 4_000);
    }

    #[cfg(feature = "std")]
    #[test]
    fn json_mask_and_clustered_blocks_match_naive_parse() {
        use std::fmt::Write as _;
        let mut ndjson = String::new();
        let mut expected_err = Vec::new();
        let mut expected_alt = Vec::new();

        for i in 0..4_000u64 {
            let status = if i % 200 == 17 { "error" } else { "ok" };
            let code = if i % 500 == 3 { 503 } else { 200 };
            if status == "error" {
                expected_err.push(i);
            }
            if status == "error" || (500..=599).contains(&code) {
                expected_alt.push(i);
            }
            let _ = writeln!(
                ndjson,
                "{{\"id\":{i},\"status\":\"{status}\",\"code\":{code},\"msg\":\"plain\"}}"
            );
        }

        assert!(is_pure_ascii_simd(ndjson.as_bytes()));
        let mut non_ascii = ndjson.as_bytes()[..128].to_vec();
        non_ascii[40] = 0xC3;
        assert!(!is_pure_ascii_simd(&non_ascii));

        let mask_err = JsonMask::literal(br#""status":"error""#).unwrap();
        assert_eq!(
            parallel_ndjson_mask_count(&ndjson, 4, &mask_err),
            expected_err.len()
        );
        let got_mask_ids = parallel_ndjson_mask_slice(&ndjson, 4, &mask_err, |line, _, _| {
            extract_u64_after_key(line.as_bytes(), br#""id":"#)
        });
        assert_eq!(got_mask_ids, expected_err);

        // Multi-branch class + literal mask: `"status":"error"` OR `"code":5[0-9][0-9]`.
        let b0 = MaskBranch::literal(br#""status":"error""#).unwrap();
        let mut b1_terms: Vec<ByteClass> =
            br#""code":5"#.iter().map(|&b| ByteClass::byte(b)).collect();
        b1_terms.push(ByteClass::ascii_digit());
        b1_terms.push(ByteClass::ascii_digit());
        let b1 = MaskBranch::from_classes(&b1_terms).unwrap();
        let mask_alt = JsonMask::from_branches(alloc::vec![b0, b1], true).unwrap();
        let got_alt_ids = parallel_ndjson_mask_slice(&ndjson, 4, &mask_alt, |line, _, _| {
            extract_u64_after_key(line.as_bytes(), br#""id":"#)
        });
        assert_eq!(got_alt_ids, expected_alt);

        // Clustered 16 KiB block `.tvj` pack store must prune cold `ok` blocks & preserve exact IDs.
        let dir =
            std::env::temp_dir().join(std::format!("jtanukison_tv_blk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = {
            let mut pb = PackBuilder::create(&dir).unwrap();
            pb.add_ndjson_clustered(ndjson.as_bytes(), 16 * 1024, |line| {
                memchr_find_status(line)
            })
            .unwrap();
            pb.finish().unwrap()
        };
        let q_sig = build_query512(r#""status":"error""#).unwrap();
        let (mut got_blk_ids, stats) = parallel_pack_block_query(
            &dir,
            &manifest,
            4,
            Some(&q_sig),
            Some(&mask_err),
            |line, _, loc, scratch| {
                assert!(loc.is_pure_ascii() && loc.is_ndjson_block());
                let mut tape = crate::Tape::with_capacity(8, 32);
                crate::parse_tape_into(line, scratch, &mut tape).ok()?;
                tape.root().get("id").and_then(|v| v.as_u64())
            },
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        got_blk_ids.sort_unstable();
        assert_eq!(got_blk_ids, expected_err);
        assert!(stats.bytes_read < stats.total_pack_bytes / 10);
    }

    #[cfg(feature = "std")]
    fn memchr_find_status(line: &[u8]) -> u8 {
        if NibblePrefilter::new(br#""status":"error""#)
            .unwrap()
            .matches(line)
        {
            1
        } else {
            0
        }
    }

    #[cfg(feature = "std")]
    fn dir_bytes(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
        let mut entries: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        entries.sort();
        entries
            .into_iter()
            .map(|name| {
                let bytes = std::fs::read(dir.join(&name)).unwrap();
                (name, bytes)
            })
            .collect()
    }

    #[cfg(feature = "std")]
    #[test]
    fn pack_builder_parallel_is_byte_for_byte_deterministic() {
        use std::fmt::Write as _;

        let mut ndjson = String::new();
        for i in 0..3_000u64 {
            let status = if i % 40 == 3 { "error" } else { "ok" };
            let _ = writeln!(
                ndjson,
                "{{\"id\":{i},\"status\":\"{status}\",\"service\":\"edge-{}\",\"latency\":{}}}",
                i % 8,
                (i * 19) % 1000
            );
        }

        let base = std::env::temp_dir().join(format!("jtanukison_det_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);

        for mode in ["perdoc", "blocks", "clustered"] {
            let d1 = base.join(format!("{mode}_1t"));
            let d4 = base.join(format!("{mode}_4t"));
            for (threads, dir) in [(1usize, &d1), (4usize, &d4)] {
                let mut pb = PackBuilder::create(dir).unwrap();
                pb.set_target_pack_size(64 * 1024);
                pb.set_threads(threads);
                match mode {
                    "perdoc" => pb.add_ndjson(ndjson.as_bytes()).unwrap(),
                    "blocks" => pb.add_ndjson_blocks(ndjson.as_bytes(), 8 * 1024).unwrap(),
                    _ => pb
                        .add_ndjson_clustered(ndjson.as_bytes(), 8 * 1024, |line| {
                            memchr_find_status(line)
                        })
                        .unwrap(),
                }
                pb.finish().unwrap();
            }
            assert_eq!(
                dir_bytes(&d1),
                dir_bytes(&d4),
                "parallel PackBuilder diverged in mode {mode}"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_pack_block_query_any_matches_unpruned_and_prunes_blocks() {
        use std::fmt::Write as _;

        let mut ndjson = String::new();
        let mut expected = Vec::new();
        for i in 0..4_000u64 {
            let status = if i % 250 == 11 { "error" } else { "ok" };
            let incident = if (1200..1240).contains(&i) {
                "sev1-nvme"
            } else {
                "none"
            };
            let is_eu = i % 333 == 5;
            let region = if is_eu { "eu-west-1" } else { "us-east-1" };
            if status == "error" || incident == "sev1-nvme" || is_eu {
                expected.push(i);
            }
            let _ = writeln!(
                ndjson,
                "{{\"id\":{i},\"status\":\"{status}\",\"incident\":\"{incident}\",\"region\":\"{region}\"}}"
            );
        }

        let b_err = MaskBranch::literal(br#""status":"error""#).unwrap();
        let b_sev = MaskBranch::literal(br#""incident":"sev1-nvme""#).unwrap();
        let mut b_reg_terms: Vec<ByteClass> =
            br#""region":"eu-west-"#.iter().map(|&b| ByteClass::byte(b)).collect();
        b_reg_terms.push(ByteClass::ascii_digit());
        b_reg_terms.push(ByteClass::byte(b'"'));
        let b_reg = MaskBranch::from_classes(&b_reg_terms).unwrap();
        let mask_alt = JsonMask::from_branches(alloc::vec![b_err, b_sev, b_reg], true).unwrap();
        let sigs = mask_alt.to_query_sigs512().unwrap();

        let dir = std::env::temp_dir().join(format!("jtanukison_any_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = {
            let mut pb = PackBuilder::create(&dir).unwrap();
            pb.set_threads(4);
            pb.add_ndjson_clustered(ndjson.as_bytes(), 8 * 1024, |line| {
                u8::from(mask_alt.matches(line))
            })
            .unwrap();
            pb.finish().unwrap()
        };

        let (mut got_pruned, stats_pruned) = parallel_pack_block_query_any(
            &dir,
            &manifest,
            4,
            &sigs,
            Some(&mask_alt),
            |line, _, _, _| extract_u64_after_key(line.as_bytes(), br#""id":"#),
        )
        .unwrap();
        let (mut got_unpruned, _) = parallel_pack_block_query_any(
            &dir,
            &manifest,
            4,
            &[],
            Some(&mask_alt),
            |line, _, _, _| extract_u64_after_key(line.as_bytes(), br#""id":"#),
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        got_pruned.sort_unstable();
        got_unpruned.sort_unstable();
        assert_eq!(got_pruned, expected);
        assert_eq!(got_unpruned, expected);
        assert!(stats_pruned.pruned_docs > 0);
        assert!(stats_pruned.bytes_read < stats_pruned.total_pack_bytes / 2);
    }

    #[cfg(feature = "std")]
    #[test]
    fn parallel_pack_rejects_path_traversal_and_forged_ascii_flag() {
        let dir = std::env::temp_dir().join(format!("jtanukison_sec_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let bad_manifest = Manifest {
            packs: alloc::vec![PackRecord {
                pack_id: 0,
                filename: String::from("../escape.tvj"),
                doc_count: 1,
                content_len: 16,
                content_crc32: 0,
            }],
            docs: alloc::vec![DocLoc {
                doc_id: 0,
                pack_id: 0,
                offset: 0,
                length: 9,
                flags: DocLoc::FLAG_PURE_ASCII,
                ngram: build_sig512(br#"{"id":1}"#).into_words(),
            }],
        };
        let err =
            parallel_pack_query_manifest(&dir, &bad_manifest, 1, None, None, |_, _, _| Some(()))
                .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        // Forged FLAG_PURE_ASCII on non-UTF8 bytes must not yield invalid &str.
        let pack_file = dir.join("pack_0000.tvj");
        let mut pack_bytes = Vec::new();
        let hdr = PackHeader {
            pack_id: 0,
            doc_count: 1,
            content_len: 4,
            content_crc32: 0,
        };
        hdr.extend(&mut pack_bytes);
        pack_bytes.extend_from_slice(&[0xFF, 0xFE, b'a', b'b']);
        std::fs::write(&pack_file, &pack_bytes).unwrap();

        let forged_manifest = Manifest {
            packs: alloc::vec![PackRecord {
                pack_id: 0,
                filename: String::from("pack_0000.tvj"),
                doc_count: 1,
                content_len: 4,
                content_crc32: 0,
            }],
            docs: alloc::vec![DocLoc {
                doc_id: 0,
                pack_id: 0,
                offset: 0,
                length: 4,
                flags: DocLoc::FLAG_PURE_ASCII,
                ngram: [u64::MAX; 8],
            }],
        };
        let (hits, _) =
            parallel_pack_query_manifest(&dir, &forged_manifest, 1, None, None, |s, _, _| {
                Some(String::from(s))
            })
            .unwrap();
        assert!(hits.is_empty(), "invalid UTF-8 must be rejected");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
