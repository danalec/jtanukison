// SPDX-License-Identifier: Apache-2.0

//! Differential oracle tests: Ondemand / LazyOndemand parity against Arena.
use super::{KeyChoker, LazyOndemand, Ondemand};
use crate::ParserScratch;
use crate::parser::{parse, to_string};
use crate::value::Value as ArenaValue;
use alloc::{
    format,
    string::{String, ToString},
    vec::Vec,
};
fn lazy_accepts(doc: &str) -> bool {
    Ondemand::new(doc)
        .is_ok_and(|mut od| od.root().is_ok_and(|r| r.skip().is_ok()) && od.finish().is_ok())
}
fn arena_keys_in_order(doc: &str) -> Vec<String> {
    let arena = parse(doc).unwrap();
    let ArenaValue::Object(idx) = arena.root() else {
        panic!("not object")
    };
    arena
        .object_iter(idx)
        .map(|(k, _)| arena.get_string(k).to_string())
        .collect()
}
fn lazy_keys_in_arena_order(doc: &str) -> Vec<String> {
    let mut od = Ondemand::new(doc).unwrap();
    let mut collected = Vec::<String>::new();
    od.root()
        .unwrap()
        .object_entries(|k, v| {
            v.skip()?;
            let name = k.into_owned();
            if !collected.contains(&name) {
                collected.push(name);
            }
            Ok(true)
        })
        .unwrap();
    let keys: Vec<&str> = collected.iter().map(String::as_str).collect();
    let ranks = od.first_string_positions(&keys);
    let mut order: Vec<usize> = (0..collected.len()).collect();
    order.sort_by_key(|&i| ranks[i]);
    order.into_iter().map(|i| collected[i].clone()).collect()
}
fn lazy_compact(doc: &str) -> String {
    let mut od = Ondemand::new(doc).unwrap();
    let s = od.root().unwrap().to_compact_string().unwrap();
    od.finish().unwrap();
    s
}
fn lazy_find_compact(doc: &str, key: &str) -> Option<String> {
    let mut od = Ondemand::new(doc).unwrap();
    let mut out = None;
    let found = od
        .root()
        .unwrap()
        .find_key(key, |v| {
            out = Some(v.to_compact_string()?);
            Ok(())
        })
        .unwrap();
    found.then_some(out).flatten()
}
#[test]
fn the_two_walks_reject_the_same_documents() {
    #[rustfmt::skip]
    const BAD: &[&str] = &[
        "", "   ", "{", "[", "{\"a\"", "{\"a\":}", "{\"a\" 1}", "{\"a\": 1 \"b\": 2}",
        "{\"a\": 1,}", "[1,]", "[1 2]", "[1,,2]", "\"unterminated", "{\"a\": \"bad \\q escape\"}",
        "{\"a\": \"dangling \\", "{\"a\": \"\\u12\"}", "{\"a\": \"\\uD800\"}", "{\"a\": \"\\uD800x\"}",
        "{\"a\": \"\\uDC00\"}", "{\"a\": 01}", "{\"a\": 1.}", "{\"a\": .1}", "{\"a\": +1}",
        "{\"a\": 1e}", "{\"a\": True}", "{\"a\": Null}", "{\"a\": tru}", "{\"a\": nul}",
        "{\"a\": nulll}", "tru", "nulll", "{} {}", "[] []", "12 34", "\"ok\" \"extra\"", "01", "1.", "1e999",
    ];
    for doc in BAD {
        assert!(!parse(doc).is_ok() && !lazy_accepts(doc), "{doc:?}");
    }
    #[rustfmt::skip]
    const GOOD: &[&str] = &[
        "null", "true", "false", "0", "-0", "-0.0", "[]", "{}",
        "  {\"a\": [1, 2, {\"b\": \"c\"}]}  ", "{\"\\u0041\": \"\\ud83d\\ude00\"}", "[[[[[[[[[[1]]]]]]]]]]",
    ];
    for doc in GOOD {
        assert!(parse(doc).is_ok() && lazy_accepts(doc), "{doc:?}");
    }
}
#[test]
fn raw_control_characters_in_strings_are_rejected_by_both() {
    let doc = "{\"a\": \"tab\there\"}";
    assert!(parse(doc).is_err() && !lazy_accepts(doc));
}
#[test]
fn nesting_depth_agrees_at_the_boundary() {
    let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
    assert!(parse(&deep(128)).is_ok() && lazy_accepts(&deep(128)));
    assert!(parse(&deep(129)).is_err() && !lazy_accepts(&deep(129)));
}
#[test]
fn the_walk_validates_values_the_consumer_never_reads() {
    let doc = "{\"a\": 1, \"b\": 01}";
    assert!(parse(doc).is_err() && Ondemand::new(doc).unwrap().root().is_err());
}
#[test]
fn scalar_values_round_trip_identically() {
    #[rustfmt::skip]
    const DOCS: &[&str] = &[
        "null", "true", "false", "0", "-0", "3.5", "1e3", "1E-2", "12345678901234567890",
        "\"\"", "\"plain\"", "\"with \\\"quotes\\\"\"", "\"escapes \\\" \\\\ \\/ \\b \\f \\n \\r \\t\"",
        "\"unicode \\u0041\\u00e9\\u20ac\"", "\"emoji \\ud83d\\ude00 surrogate pair\"",
        "\"héllo wörld\"", "[]", "{}", "[1, [2, [3]]]", "{\"a\": {\"b\": {\"c\": [1, 2, 3]}}}",
    ];
    for doc in DOCS {
        let arena = parse(doc).unwrap();
        assert_eq!(
            lazy_compact(doc),
            to_string(arena.root(), &arena),
            "{doc:?}"
        );
    }
}
#[test]
fn find_key_returns_the_last_duplicate_like_object_get() {
    let (dup, esc_dup, esc_key) = (
        "{\"k\": {\"v\": 1}, \"x\": 9, \"k\": {\"v\": 2}}",
        "{\"a\": 1, \"\\u0061\": 2}",
        "{\"a\\u0062\": 7}",
    );
    for (doc, key, want) in [
        (dup, "k", Some("{\"v\":2}")),
        (esc_dup, "a", Some("2")),
        (esc_key, "ab", Some("7")),
        (esc_key, "zz", None),
        ("[1, 2]", "a", None),
        ("42", "a", None),
    ] {
        let arena = parse(doc).unwrap();
        assert_eq!(lazy_find_compact(doc, key).as_deref(), want);
        assert_eq!(
            lazy_find_compact(doc, key),
            arena.root().get(&arena, key).map(|v| to_string(v, &arena))
        );
    }
}
#[test]
fn lookup_type_mismatches_are_none_not_errors() {
    let mut od =
        Ondemand::new("{\"s\": \"text\", \"n\": 1, \"b\": true, \"o\": {}, \"arr\": []}").unwrap();
    let mut kinds = Vec::new();
    od.root()
        .unwrap()
        .object_entries(|k, v| {
            kinds.push(format!("{}:{}", k, v.as_str()?.is_some()));
            Ok(true)
        })
        .unwrap();
    assert_eq!(
        kinds,
        ["s:true", "n:false", "b:false", "o:false", "arr:false"]
    );
    let mut od2 = Ondemand::new("{\"a\": [1, \"x\", 2.5, true, 3]}").unwrap();
    let mut nums = Vec::new();
    od2.root()
        .unwrap()
        .find_key("a", |arr| {
            arr.array_items(|_, it| {
                nums.push(it.as_u64()?);
                Ok(true)
            })
        })
        .unwrap();
    assert_eq!(nums, [Some(1), None, None, None, Some(3)]);
}
#[test]
fn array_items_agree_with_the_arena() {
    let doc = "{\"shape\": [4096, 1024, 0, 17], \"other\": 1}";
    let arena = parse(doc).unwrap();
    let want: Vec<_> = arena
        .root()
        .get(&arena, "shape")
        .unwrap()
        .as_array(&arena)
        .unwrap()
        .iter()
        .map(|v| v.as_u64())
        .collect();
    let mut od = Ondemand::new(doc).unwrap();
    let mut got = Vec::new();
    od.root()
        .unwrap()
        .find_key("shape", |arr| {
            arr.array_items(|_, it| {
                got.push(it.as_u64()?);
                Ok(true)
            })
        })
        .unwrap();
    assert_eq!(got, want);
}
#[test]
fn raw_returns_the_exact_source_bytes() {
    let mut od = Ondemand::new("{ \"a\" :  [1, 2] , \"b\": \"x\" }").unwrap();
    let mut raws = Vec::new();
    od.root()
        .unwrap()
        .object_entries(|_, v| {
            raws.push(String::from(v.raw()?));
            Ok(true)
        })
        .unwrap();
    assert_eq!(raws, ["[1, 2]", "\"x\""]);
}
#[test]
fn key_order_is_intern_rank_not_source_order() {
    for (doc, want) in [
        ("{\"b\": {\"x\": 1}, \"a\": 2, \"x\": 3}", ["b", "x", "a"]),
        ("{\"m\": {\"k\": 1}, \"j\": 2, \"k\": 3}", ["m", "k", "j"]),
        (
            "{\"one\": 1, \"two\": 2, \"three\": 3}",
            ["one", "two", "three"],
        ),
    ] {
        assert_eq!(arena_keys_in_order(doc), want);
        assert_eq!(lazy_keys_in_arena_order(doc), want);
    }
}
#[test]
fn compact_serialisation_reproduces_rank_order_and_dedupe() {
    for (doc, exact) in [
        (
            "{\"b\": {\"x\": 1}, \"a\": 2, \"x\": 3}",
            Some("{\"b\":{\"x\":1},\"x\":3,\"a\":2}"),
        ),
        ("{\"z\": 1, \"a\": 2, \"z\": 3}", None),
        (
            "{\"o\": {\"inner\": 1, \"x\": 2, \"inner\": 3}, \"a\": 0}",
            None,
        ),
    ] {
        let arena = parse(doc).unwrap();
        let want = to_string(arena.root(), &arena);
        if let Some(ex) = exact {
            assert_eq!(want, ex);
        }
        assert_eq!(lazy_compact(doc), want);
    }
}
#[cfg(feature = "std")]
#[test]
fn the_lazy_walk_never_panics_on_mutation() {
    let corpus = alloc::vec![
        (
            "valid-object",
            b"{\"a\": [1, \"two\", {\"b\": null}], \"c\": 3.5}".to_vec()
        ),
        (
            "valid-string",
            b"\"esc \\u0041 \\ud83d\\ude00 \\\" \\\\\"".to_vec()
        ),
        ("valid-num", b"-12.5e+7".to_vec()),
        ("truncated", b"{\"a\": [1, 2".to_vec()),
        ("garbage", b"\x00\x01\x02{\"a\"".to_vec()),
    ];
    crate::fuzzkit::assert_never_panics(corpus, 1500, "ondemand", |data| {
        if let Ok(text) = core::str::from_utf8(data)
            && let Ok(mut od) = Ondemand::new(text)
        {
            if let Ok(root) = od.root() {
                let _ = root.to_compact_string();
            }
            let _ = od.finish();
        }
    });
}
fn run_choked_extract(doc: &str) -> (Option<String>, Vec<u64>, Option<String>, Option<String>) {
    let choker = KeyChoker::new(&["wanted", "asset", "also_wanted!"]);
    let mut sc = ParserScratch::new();
    let mut od = LazyOndemand::from_scratch(doc, &mut sc).unwrap();
    let (mut dtype, mut dims, mut asset, mut also) = (None, Vec::new(), None, None);
    let sub = KeyChoker::new(&["dtype", "shape"]);
    od.root()
        .unwrap()
        .object_entries_choked(&choker, |slot, _, v| {
            match slot {
                0 => v.object_entries_choked(&sub, |ss, _, mut sv| {
                    if ss == 0 {
                        dtype = sv.as_str()?.map(|c| c.into_owned());
                    } else if sv.is_array()? {
                        sv.array_items(|_, it| {
                            if let Some(u) = it.as_u64()? {
                                dims.push(u);
                            }
                            Ok(true)
                        })?;
                    }
                    Ok(true)
                })?,
                1 => asset = Some(v.to_compact_string()?),
                2 => also = v.as_str()?.map(|c| c.into_owned()),
                _ => {}
            }
            Ok(true)
        })
        .unwrap();
    od.finish().unwrap();
    od.into_scratch(&mut sc);
    (dtype, dims, asset, also)
}
#[test]
fn root_lazy_and_key_choker_skip_unvisited_subtrees() {
    let doc = r#"{"ignored":{"a":01,"deep":[1,2,3]},"wanted":{"dtype":"F32","shape":[4,8],"skip":[9,9]},"extra":123,"also_wanted\u0021":"ok"}"#;
    let choker = KeyChoker::new(&["wanted", "also_wanted!"]);
    let mut sc = ParserScratch::new();
    let mut od = Ondemand::from_scratch(doc, &mut sc).unwrap();
    let (mut got_dtype, mut got_also, sub) = (None, None, KeyChoker::new(&["dtype", "shape"]));
    od.root_lazy()
        .unwrap()
        .object_entries_choked(&choker, |slot, _, v| {
            if slot == 0 {
                v.object_entries_choked(&sub, |ss, _, sv| {
                    if ss == 0 {
                        got_dtype = sv.as_str()?.map(|c| c.into_owned());
                    }
                    Ok(true)
                })?;
            } else if slot == 1 {
                got_also = v.as_str()?.map(|c| c.into_owned());
            }
            Ok(true)
        })
        .unwrap();
    od.finish().unwrap();
    od.into_scratch(&mut sc);
    assert_eq!(
        (got_dtype.as_deref(), got_also.as_deref()),
        (Some("F32"), Some("ok"))
    );
}
#[test]
fn lazy_find_field_with_and_early_exit_keep_array_cursor_aligned() {
    let doc = r#"{"items":[{"skip":[1,2,{"z":3}],"id":"a","rest":{"deep":9}},{"id":"b","tail":true},{"other":1}]}"#;
    let mut sc = ParserScratch::new();
    let mut od = LazyOndemand::from_scratch(doc, &mut sc).unwrap();
    let mut ids = Vec::new();
    od.root()
        .unwrap()
        .find_field_with("items", |arr| {
            arr.array_items(|_, item| {
                ids.push(
                    item.find_field_with("id", |v| v.as_str().map(|o| o.map(|c| c.into_owned())))?
                        .flatten(),
                );
                Ok(true)
            })
        })
        .unwrap();
    od.finish().unwrap();
    assert_eq!(
        ids,
        [Some(String::from("a")), Some(String::from("b")), None]
    );
}
#[test]
fn lazy_bitmask_cursor_matches_ondemand_and_skips_subtrees() {
    let doc = r#"{"ignored":{"a":01,"deep":[1,2,{"x":9}]},"wanted":{"dtype":"F32","shape":[4,8],"skip":[9,9]},"extra":123,"asset":{"version":"2.0","name":"test"},"also_wanted\u0021":"ok"}"#;
    let (dtype, dims, asset, also) = run_choked_extract(doc);
    assert_eq!(
        (
            dtype.as_deref(),
            dims.as_slice(),
            asset.as_deref(),
            also.as_deref()
        ),
        (
            Some("F32"),
            &[4, 8][..],
            Some(r#"{"version":"2.0","name":"test"}"#),
            Some("ok")
        ),
    );
}
#[test]
fn lazy_key_lookup_handles_escapes_and_literal_backslash_targets() {
    let doc = r#"{"a":1,"ab":2,"a\\b":3,"k\"z":4,"esc\nkey":"hit","other":"ignore\\me"}"#;
    let mut od = LazyOndemand::new(doc).unwrap();
    let got = od
        .root()
        .unwrap()
        .find_field_with("esc\nkey", |v| {
            v.as_str().map(|c| c.map(|s| s.into_owned()))
        })
        .unwrap()
        .flatten();
    assert_eq!(got.as_deref(), Some("hit"));
    for (k, want) in [("a\\\\b", None), ("a\\b", Some(Some(3)))] {
        let mut lz = LazyOndemand::new(doc).unwrap();
        assert_eq!(
            lz.root()
                .unwrap()
                .find_field_with(k, |v| v.as_i64())
                .unwrap(),
            want
        );
    }
}
#[test]
fn to_compact_string_rejects_malformed_and_deep_nesting_without_panic() {
    let deep = "[".repeat(130) + &"]".repeat(130);
    for bad in ["foo", "{\"a\":foo}", "True", "False", "Null", deep.as_str()] {
        assert!(
            Ondemand::new(bad)
                .and_then(|mut o| o.root()?.to_compact_string())
                .is_err(),
            "{bad}"
        );
        assert!(
            LazyOndemand::new(bad)
                .and_then(|mut l| l.root()?.to_compact_string())
                .is_err(),
            "{bad}"
        );
    }
}
