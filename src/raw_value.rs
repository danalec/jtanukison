// SPDX-License-Identifier: Apache-2.0

//! An owned handle to a JSON fragment, kept as raw UTF-8 bytes (`Rc<str>`).
//!
//! ```
//! use jtanukison::RawValue;
//!
//! let raw = RawValue::from_str(r#"{"a": 1}"#).unwrap();
//! assert_eq!(raw.get(), r#"{"a": 1}"#);
//! ```
/// Owned handle (`Rc<str>`) to a single JSON value preserved verbatim without decoding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RawValue {
    json: alloc::rc::Rc<str>,
}
impl RawValue {
    /// Wrap a string as a `RawValue` without validation (shared storage across clones).
    pub fn new(s: &str) -> Self {
        Self {
            json: alloc::rc::Rc::from(s),
        }
    }
    /// Return the raw JSON fragment.
    pub fn get(&self) -> &str {
        &self.json
    }
    /// Capture the first complete JSON value in `s` (trimming leading/trailing whitespace).
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        let i = super::byte_scan::skip_ws(bytes, 0);
        if i >= bytes.len() {
            return None;
        }
        let end = super::byte_scan::skip_one_value(bytes, i)?;
        let s = core::str::from_utf8(&bytes[i..end]).ok()?;
        Some(Self {
            json: alloc::rc::Rc::from(s),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::super::{parse, to_string as arena_to_string};
    use super::RawValue;
    #[test]
    fn from_str_valid_variants_and_whitespace() {
        #[rustfmt::skip]
        const CASES: &[(&str, &str)] = &[
            (r#"{"a": 1, "b": [1, 2, 3]}"#, r#"{"a": 1, "b": [1, 2, 3]}"#), ("[1, 2, 3]", "[1, 2, 3]"), ("42", "42"),
            ("true", "true"), ("null", "null"), (r#""hello""#, r#""hello""#), ("   \n\t{\"a\":1}", r#"{"a":1}"#),
            ("{\"a\":1}   \n\t", r#"{"a":1}"#), (r#"{"key\"with\"escape": 1}"#, r#"{"key\"with\"escape": 1}"#),
            ("{ \"a\" :  1 ,\n                       \"b\" : 2 }", "{ \"a\" :  1 ,\n                       \"b\" : 2 }"),
        ];
        for &(input, want) in CASES {
            assert_eq!(RawValue::from_str(input).expect(input).get(), want);
        }
        let parsed = parse(
            RawValue::from_str(r#"{"a": [1, 2], "b": "c"}"#)
                .unwrap()
                .get(),
        )
        .unwrap();
        assert_eq!(
            arena_to_string(parsed.root(), &parsed),
            r#"{"a":[1,2],"b":"c"}"#
        );
    }
    #[test]
    fn from_str_invalid_returns_none() {
        for bad in ["{", "", "   ", r#""unterminated"#, "[1, 2,", "xyz"] {
            assert!(RawValue::from_str(bad).is_none(), "{bad}");
        }
    }
    #[test]
    fn clone_debug_eq_hash_and_rc_sharing() {
        let a = RawValue::from_str("42").unwrap();
        let copy = a.clone();
        let moved = a;
        assert!(
            copy == moved
                && format!("{copy:?}").contains("RawValue")
                && format!("{copy:?}").contains("42")
        );
        let _ = RawValue::new(&alloc::string::String::from_utf8_lossy(&[0xffu8, 0xfe]));
        let (b, c, mut seen) = (
            RawValue::from_str("43").unwrap(),
            RawValue::from_str("42").unwrap(),
            alloc::vec::Vec::new(),
        );
        for v in [copy, b, c] {
            if !seen.contains(&v) {
                seen.push(v);
            }
        }
        assert_eq!(seen.len(), 2);
        let r1 = RawValue::from_str("{\"a\":1}").unwrap();
        let (r2, r3) = (r1.clone(), r1.clone());
        assert!(
            alloc::rc::Rc::strong_count(&r1.json) == 3
                && r1.get() == r2.get()
                && r1.get() == r3.get()
        );
        let (n1, n2) = (RawValue::new("{\"a\":1}"), RawValue::new("{\"a\":1}"));
        assert!(
            n1 == n2
                && alloc::rc::Rc::strong_count(&n1.json) == 1
                && alloc::rc::Rc::strong_count(&n2.json) == 1
        );
    }
}
