// SPDX-License-Identifier: Apache-2.0

//! JSON parser & serializer entry points (RFC 8259 compliant, `#![no_std]` + `alloc`).
//!
//! Parsing delegates to [`super::index_parser`]; serialization uses the internal `serialize` engine.
use super::index_parser::parse_indexed;
use super::value::{Arena, Value};
use alloc::{string::String, vec::Vec};
use core::fmt;
/// Syntax or validation error produced by the JSON parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonParseError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}
impl fmt::Display for JsonParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "JSON parse error at line {} col {}: {}",
            self.line, self.col, self.message
        )
    }
}
#[cfg(feature = "std")]
impl std::error::Error for JsonParseError {}
/// Parse `input` into an owned [`Arena`].
pub fn parse(input: &str) -> Result<Arena, JsonParseError> {
    parse_indexed(input)
}
macro_rules! serialize_entry {
    ($fn_str:ident, $fn_into:ident, $pretty:literal) => {
        pub fn $fn_str(v: Value, arena: &Arena) -> String {
            let mut out = Vec::new();
            $fn_into(v, arena, &mut out);
            // SAFETY: every byte appended is ASCII JSON syntax or valid UTF-8 from `arena`.
            unsafe { String::from_utf8_unchecked(out) }
        }
        pub fn $fn_into(v: Value, arena: &Arena, out: &mut Vec<u8>) {
            out.clear();
            crate::serialize::serialize_arena_into::<$pretty>(v, arena, out);
        }
    };
}
serialize_entry!(to_string, to_string_into, false);
serialize_entry!(to_string_pretty, to_string_pretty_into, true);
#[cfg(test)]
mod tests {
    use super::super::value::{Number, Value};
    use super::*;
    use alloc::string::ToString;
    fn ok(s: &str) -> Arena {
        parse(s).unwrap()
    }
    #[test]
    fn test_null() {
        assert_eq!(ok("null").root(), Value::Null);
    }
    #[test]
    fn test_bool() {
        assert_eq!(
            (ok("true").root(), ok("false").root()),
            (Value::Bool(true), Value::Bool(false))
        );
    }
    #[test]
    fn test_number() {
        #[allow(clippy::approx_constant)]
        let pi = 3.14;
        for (src, want) in [
            ("42", Value::Number(Number::I64(42))),
            ("-42", Value::Number(Number::I64(-42))),
            ("3.14", Value::num(pi)),
            ("1e10", Value::num(1e10)),
            ("1.5e-3", Value::num(1.5e-3)),
        ] {
            assert_eq!(ok(src).root(), want);
        }
    }
    #[test]
    fn test_string() {
        for (doc, want) in [
            ("\"hello\"", "hello"),
            ("\"hello\\nworld\"", "hello\nworld"),
            ("\"\\u0041\"", "A"),
        ] {
            let a = ok(doc);
            assert_eq!(a.root().as_str(&a), Some(want));
        }
    }
    #[test]
    fn test_array() {
        let (a, b) = (ok("[1, 2, 3]"), ok("[1, \"two\", true, null]"));
        assert_eq!((a.root().len(&a), b.root().len(&b)), (3, 4));
    }
    #[test]
    fn test_object() {
        let (a, b) = (ok("{\"name\": \"Alice\"}"), ok("{\"a\": 1, \"b\": 2}"));
        assert_eq!(
            a.root().get(&a, "name").and_then(|v| v.as_str(&a)),
            Some("Alice")
        );
        assert_eq!(
            (
                b.root().get(&b, "a").and_then(|v| v.as_number()),
                b.root().get(&b, "b").and_then(|v| v.as_number())
            ),
            (Some(1.0), Some(2.0))
        );
    }
    #[test]
    fn test_nested() {
        let a = ok("{\"arr\": [1, 2, {\"x\": 3}]}");
        assert_eq!(
            a.root()
                .get(&a, "arr")
                .and_then(|v| v.as_array(&a))
                .unwrap()[2]
                .get(&a, "x")
                .and_then(|v| v.as_number()),
            Some(3.0)
        );
    }
    #[test]
    fn test_errors() {
        for bad in ["", "nul", "{\"a\":}", "[1,]", "01"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn test_serialize() {
        let a = ok("{\"name\":\"Alice\",\"age\":30}");
        assert_eq!(ok(&to_string(a.root(), &a)).root(), a.root());
    }
    #[test]
    fn unicode_survives_as_a_value_and_through_a_round_trip() {
        #[rustfmt::skip]
        const CASES: &[(&str, &str)] = &[
            ("latin accents", "café naïve"), ("cjk", "日本語テキスト"), ("astral emoji", "\u{1F3AF} target"),
            ("zwj sequence", "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}"), ("skin tone modifier", "\u{1F44D}\u{1F3FD}"),
            ("combining acute", "e\u{0301}cole"), ("mixed script", "Ω≈ç√ ∑ ≪ 汉字 café"), ("bmp above ascii", "Ⱥ\u{FFFF}"),
            ("escaped astral", "\u{1F3AF}"), ("tilde over n", "\u{0303}n"), ("rtl text", "مرحبا שלום"), ("supplementary plane edge", "\u{10FFFF}"),
        ];
        for &(name, want) in CASES {
            let a =
                parse(&alloc::format!("[\"{want}\"]")).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                a.root().as_array(&a).unwrap()[0].as_str(&a),
                Some(want),
                "{name}"
            );
            assert_eq!(ok(&to_string(a.root(), &a)).root(), a.root(), "{name}");
        }
        let wk = ok("{\"\u{1F3AF}\":\"Ⱥ\"}");
        assert_eq!(
            wk.root().get(&wk, "\u{1F3AF}").and_then(|v| v.as_str(&wk)),
            Some("Ⱥ")
        );
        for (doc, want) in [
            ("[\"café \\u65e5\\u672c \u{1F3AF}\"]", "café 日本 \u{1F3AF}"),
            ("[\"\\uD83C\\uDFAF\"]", "\u{1F3AF}"),
        ] {
            let a = ok(doc);
            assert_eq!(a.root().as_array(&a).unwrap()[0].as_str(&a), Some(want));
        }
    }
    #[test]
    fn pretty_objects_reparse() {
        let a = ok("{\"version\":8,\"nested\":{\"x\":1}}");
        let s = to_string_pretty(a.root(), &a);
        assert!(ok(&s).root() == a.root() && s.contains("\"version\": 8"));
    }
    #[test]
    fn test_serialize_pretty() {
        let a = ok("[1, 2, 3]");
        assert!(to_string_pretty(a.root(), &a).contains('\n'));
    }
    #[test]
    fn test_roundtrip() {
        #[rustfmt::skip]
        const INPUTS: &[&str] = &["null", "true", "false", "42", "-3.14", "\"hello\"", "[1, 2, 3]", "{\"a\": 1}", "{\"arr\": [1, 2], \"obj\": {\"x\": 1}}"];
        for input in INPUTS {
            let p = ok(input);
            assert_eq!(p.root(), ok(&to_string(p.root(), &p)).root());
        }
    }
    #[test]
    fn test_unicode_surrogate() {
        let a = ok("\"\\uD83D\\uDE00\"");
        assert_eq!(a.root().as_str(&a), Some("\u{1F600}"));
    }
    #[test]
    fn legacy_parser_still_works() {
        let a = ok("{\"a\":1,\"b\":[true,null]}");
        assert_eq!(a.strings(), &["a".to_string(), "b".to_string()]);
        assert_eq!(
            (a.get_object(0).len(), a.object_get(0, "a")),
            (2, Some(Value::Number(Number::I64(1))))
        );
        assert_eq!(
            a.object_get(0, "b").unwrap().as_array(&a).unwrap(),
            &[Value::Bool(true), Value::Null]
        );
    }
    #[test]
    fn duplicate_key_keeps_last_value() {
        let a = ok(r#"{"a":1,"a":2}"#);
        assert_eq!(
            (a.root().get(&a, "a").unwrap().as_number(), a.strings()),
            (Some(2.0), &["a".to_string()][..])
        );
    }
}
