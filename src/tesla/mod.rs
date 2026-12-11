// SPDX-License-Identifier: Apache-2.0

//! Tesla Valve (diodic) JSON acceleration layer (`#![no_std]` + `alloc`).
//!
//! ```rust
//! use jtanukison::tesla::{build_query512, build_sig512, JsonMask, NibblePrefilter};
//!
//! let doc = br#"{"id":2,"status":"error","msg":"timeout"}"#;
//! let q = build_query512(r#""status":"error""#).unwrap();
//! assert!(build_sig512(doc).contains_query(&q));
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
    use alloc::vec::Vec;
    #[test]
    fn ngram_and_prefilter_zero_false_negatives() {
        let docs = [
            r#"{"id":1,"status":"ok","msg":"all good"}"#,
            r#"{"id":2,"status":"error","msg":"disk timeout on nvme0"}"#,
            r#"{"id":3,"status":"warn","msg":"retrying"}"#,
            r#"{"id":4,"status":"error","msg":"checksum mismatch"}"#,
        ];
        let (q, pf) = (
            build_query512(r#""status":"error""#).unwrap(),
            NibblePrefilter::new(br#""status":"error""#).unwrap(),
        );
        let hits = |f: &dyn Fn(&[u8]) -> bool| -> Vec<usize> {
            docs.iter()
                .enumerate()
                .filter(|(_, d)| f(d.as_bytes()))
                .map(|(i, _)| i)
                .collect()
        };
        assert_eq!(hits(&|d| build_sig512(d).contains_query(&q)), [1, 3]);
        assert_eq!(hits(&|d| pf.matches(d)), [1, 3]);
    }
    #[test]
    fn memchr_newline_matches_scalar_across_lengths() {
        for len in [0, 1, 15, 31, 32, 33, 63, 64, 65, 130] {
            let mut buf = alloc::vec![b'a'; len];
            assert_eq!(memchr_newline(&buf), None);
            if len > 0 {
                buf[len - 1] = b'\n';
                assert_eq!(memchr_newline(&buf), Some(len - 1));
                buf[len / 2] = b'\n';
                assert_eq!(memchr_newline(&buf), Some(len / 2));
            }
        }
    }
    #[test]
    fn pack_prune_and_cut_units_skips_holes_above_threshold() {
        let q = build_query512("needle").unwrap();
        let mk = |doc_id, offset, length, text: &[u8]| DocLoc {
            doc_id,
            pack_id: 0,
            offset,
            length,
            flags: 0,
            ngram: build_sig512(text).into_words(),
        };
        let locs = alloc::vec![
            mk(0, 0, 100, br#"{"v":"needle_0"}"#),
            mk(1, 100, 70_000, br#"{"v":"nothing relevant here"}"#),
            mk(2, 70_100, 100, br#"{"v":"needle_2"}"#),
        ];
        let (kept, pruned) = prune_by_ngram(alloc::vec![0, 1, 2], &locs, Some(&q));
        assert_eq!((kept.as_slice(), pruned), (&[0u32, 2u32][..], 1));
        let units = cut_units(&kept, &[0, 2], &locs);
        assert_eq!(
            (units.len(), units.iter().map(|u| u.len).sum::<u64>()),
            (2, 200)
        );
    }
    #[cfg(feature = "std")]
    mod std_tests {
        use super::*;
        use alloc::string::String;
        use std::fmt::Write as _;
        struct TempDir(std::path::PathBuf);
        impl TempDir {
            fn new(t: &str) -> Self {
                let p = std::env::temp_dir()
                    .join(std::format!("jtanukison_{t}_{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&p);
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        fn lit(s: &[u8]) -> MaskBranch {
            MaskBranch::literal(s).unwrap()
        }
        fn cls(pfx: &[u8], tail: &[ByteClass]) -> MaskBranch {
            let mut t: Vec<ByteClass> = pfx.iter().map(|&b| ByteClass::byte(b)).collect();
            t.extend_from_slice(tail);
            MaskBranch::from_classes(&t).unwrap()
        }
        fn alt_mask() -> JsonMask {
            let b = [ByteClass::ascii_digit(), ByteClass::byte(b'"')];
            let br = alloc::vec![
                lit(br#""status":"error""#),
                lit(br#""incident":"sev1-nvme""#),
                cls(br#""region":"eu-west-"#, &b)
            ];
            JsonMask::from_branches(br, true).unwrap()
        }
        fn tape_id(line: &str, sc: &mut crate::ParserScratch) -> Option<u64> {
            let mut tp = crate::Tape::with_capacity(8, 32);
            crate::parse_tape_into(line, sc, &mut tp).ok()?;
            tp.root().get("id").and_then(|v| v.as_u64())
        }
        fn is_err_line(l: &[u8]) -> u8 {
            u8::from(
                NibblePrefilter::new(br#""status":"error""#)
                    .unwrap()
                    .matches(l),
            )
        }
        fn is_alt_line(l: &[u8]) -> u8 {
            u8::from(alt_mask().matches(l))
        }
        fn bpack(
            dir: &std::path::Path,
            nd: &[u8],
            m: &str,
            t: usize,
            blk: usize,
            cf: fn(&[u8]) -> u8,
        ) -> Manifest {
            let mut pb = PackBuilder::create(dir).unwrap();
            pb.set_target_pack_size(64 * 1024);
            pb.set_threads(t);
            match m {
                "perdoc" => pb.add_ndjson(nd).unwrap(),
                "blocks" => pb.add_ndjson_blocks(nd, blk).unwrap(),
                _ => pb.add_ndjson_clustered(nd, blk, cf).unwrap(),
            }
            pb.finish().unwrap()
        }
        #[test]
        fn parallel_ndjson_and_pack_query_roundtrip() {
            let (mut nd, mut exp) = (String::new(), Vec::new());
            for i in 0..5_000u64 {
                let st = if i % 50 == 7 {
                    exp.push(i);
                    "error"
                } else {
                    "ok"
                };
                let _ = writeln!(nd, "{{\"id\":{i},\"status\":\"{st}\",\"val\":{i}}}");
            }
            let pf = NibblePrefilter::new(br#""status":"error""#).unwrap();
            let ch = crate::KeyChoker::new(&["id"]);
            let got = parallel_ndjson_slice(&nd, 4, Some(&pf), |line, sc| {
                let mut od = crate::ondemand::Ondemand::from_scratch(line, sc).ok()?;
                let mut id = None;
                let _ = od.root_lazy().ok()?.object_entries_choked(&ch, |_, _, v| {
                    id = v.as_u64()?;
                    Ok(false)
                });
                od.into_scratch(sc);
                id
            });
            assert_eq!(got, exp);
            let dir = TempDir::new("tv_test");
            bpack(&dir.0, nd.as_bytes(), "perdoc", 1, 0, is_err_line);
            let q = build_query512(r#""status":"error""#).unwrap();
            let (gp, st) =
                parallel_pack_query(&dir.0, 4, Some(&q), Some(&pf), |l, _, sc| tape_id(l, sc))
                    .unwrap();
            assert!(gp == exp && st.pruned_docs > 4_000);
        }
        #[test]
        fn json_mask_and_clustered_blocks_match_naive_parse() {
            let (mut nd, mut exp_e, mut exp_a) = (String::new(), Vec::new(), Vec::new());
            for i in 0..4_000u64 {
                let (err, code) = (i % 200 == 17, if i % 500 == 3 { 503 } else { 200 });
                if err {
                    exp_e.push(i);
                }
                if err || (500..=599).contains(&code) {
                    exp_a.push(i);
                }
                let st = if err { "error" } else { "ok" };
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{st}\",\"code\":{code},\"msg\":\"plain\"}}"
                );
            }
            assert!(is_pure_ascii_simd(nd.as_bytes()));
            let mut non = nd.as_bytes()[..128].to_vec();
            non[40] = 0xC3;
            assert!(!is_pure_ascii_simd(&non));
            let m_err = JsonMask::literal(br#""status":"error""#).unwrap();
            let sid = |m: &JsonMask| {
                parallel_ndjson_mask_slice(&nd, 4, m, |l, _, _| {
                    extract_u64_after_key(l.as_bytes(), br#""id":"#)
                })
            };
            assert_eq!(parallel_ndjson_mask_count(&nd, 4, &m_err), exp_e.len());
            assert_eq!(sid(&m_err), exp_e);
            let d = ByteClass::ascii_digit();
            let m_alt = JsonMask::from_branches(
                alloc::vec![lit(br#""status":"error""#), cls(br#""code":5"#, &[d, d])],
                true,
            )
            .unwrap();
            assert_eq!(sid(&m_alt), exp_a);
            let dir = TempDir::new("tv_blk");
            let man = bpack(
                &dir.0,
                nd.as_bytes(),
                "clustered",
                1,
                16 * 1024,
                is_err_line,
            );
            let q = build_query512(r#""status":"error""#).unwrap();
            let (mut gb, st) = parallel_pack_block_query(
                &dir.0,
                &man,
                4,
                Some(&q),
                Some(&m_err),
                |l, _, loc, sc| {
                    assert!(loc.is_pure_ascii() && loc.is_ndjson_block());
                    tape_id(l, sc)
                },
            )
            .unwrap();
            gb.sort_unstable();
            assert!(gb == exp_e && st.bytes_read < st.total_pack_bytes / 10);
        }
        fn dir_bytes(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
            let mut e: Vec<String> = std::fs::read_dir(dir)
                .unwrap()
                .map(|x| x.unwrap().file_name().into_string().unwrap())
                .collect();
            e.sort();
            e.into_iter()
                .map(|n| (n.clone(), std::fs::read(dir.join(&n)).unwrap()))
                .collect()
        }
        #[test]
        fn pack_builder_parallel_is_byte_for_byte_deterministic() {
            let mut nd = String::new();
            for i in 0..3_000u64 {
                let st = if i % 40 == 3 { "error" } else { "ok" };
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{st}\",\"service\":\"edge-{}\",\"latency\":{}}}",
                    i % 8,
                    (i * 19) % 1000
                );
            }
            let base = TempDir::new("det");
            for m in ["perdoc", "blocks", "clustered"] {
                let (d1, d4) = (
                    base.0.join(format!("{m}_1t")),
                    base.0.join(format!("{m}_4t")),
                );
                bpack(&d1, nd.as_bytes(), m, 1, 8 * 1024, is_err_line);
                bpack(&d4, nd.as_bytes(), m, 4, 8 * 1024, is_err_line);
                assert_eq!(dir_bytes(&d1), dir_bytes(&d4), "diverged in mode {m}");
            }
        }
        #[test]
        fn parallel_pack_block_query_any_matches_unpruned_and_prunes_blocks() {
            let (mut nd, mut exp) = (String::new(), Vec::new());
            for i in 0..4_000u64 {
                let st = if i % 250 == 11 { "error" } else { "ok" };
                let inc = if (1200..1240).contains(&i) {
                    "sev1-nvme"
                } else {
                    "none"
                };
                let eu = i % 333 == 5;
                if st == "error" || inc == "sev1-nvme" || eu {
                    exp.push(i);
                }
                let reg = if eu { "eu-west-1" } else { "us-east-1" };
                let _ = writeln!(
                    nd,
                    "{{\"id\":{i},\"status\":\"{st}\",\"incident\":\"{inc}\",\"region\":\"{reg}\"}}"
                );
            }
            let (ma, dir) = (alt_mask(), TempDir::new("any"));
            let sigs = ma.to_query_sigs512().unwrap();
            let man = bpack(&dir.0, nd.as_bytes(), "clustered", 4, 8 * 1024, is_alt_line);
            let run = |s: &[_]| {
                let (mut ids, st) =
                    parallel_pack_block_query_any(&dir.0, &man, 4, s, Some(&ma), |l, _, _, _| {
                        extract_u64_after_key(l.as_bytes(), br#""id":"#)
                    })
                    .unwrap();
                ids.sort_unstable();
                (ids, st)
            };
            let ((gp, st), (gu, _)) = (run(&sigs), run(&[]));
            assert_eq!((&gp, &gu), (&exp, &exp));
            assert!(st.pruned_docs > 0 && st.bytes_read < st.total_pack_bytes / 2);
        }
        #[test]
        fn parallel_pack_rejects_path_traversal_and_forged_ascii_flag() {
            let dir = TempDir::new("sec");
            let mk = |f: &str, cl, length, ngram| Manifest {
                packs: alloc::vec![PackRecord {
                    pack_id: 0,
                    filename: String::from(f),
                    doc_count: 1,
                    content_len: cl,
                    content_crc32: 0
                }],
                docs: alloc::vec![DocLoc {
                    doc_id: 0,
                    pack_id: 0,
                    offset: 0,
                    length,
                    flags: DocLoc::FLAG_PURE_ASCII,
                    ngram
                }],
            };
            let bad = build_sig512(br#"{"id":1}"#).into_words();
            let e = parallel_pack_query_manifest(
                &dir.0,
                &mk("../escape.tvj", 16, 9, bad),
                1,
                None,
                None,
                |_, _, _| Some(()),
            )
            .unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidData);
            let mut pb = Vec::new();
            PackHeader {
                pack_id: 0,
                doc_count: 1,
                content_len: 4,
                content_crc32: 0,
            }
            .extend(&mut pb);
            pb.extend_from_slice(&[0xFF, 0xFE, b'a', b'b']);
            std::fs::write(dir.0.join("pack_0000.tvj"), &pb).unwrap();
            let (hits, _) = parallel_pack_query_manifest(
                &dir.0,
                &mk("pack_0000.tvj", 4, 4, [u64::MAX; 8]),
                1,
                None,
                None,
                |s, _, _| Some(String::from(s)),
            )
            .unwrap();
            assert!(hits.is_empty());
        }
    }
}
