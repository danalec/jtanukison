// SPDX-License-Identifier: Apache-2.0

//! Owned JSON [`Value`] handles and [`Arena`] storage (`#![no_std]` + `alloc`).
use super::intern::{KnownKey, StringIndex};
use alloc::{borrow::Cow, collections::BTreeMap, string::String, vec::Vec};
use core::fmt;
/// A JSON number preserving exact `i64`/`u64` integers vs IEEE-754 `f64` floats.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Number {
    I64(i64),
    U64(u64),
    F64(f64),
}
const I64_LIMIT: f64 = 9_223_372_036_854_775_808.0;
const U64_LIMIT: f64 = 18_446_744_073_709_551_616.0;
#[inline(always)]
fn is_integral(v: f64) -> bool {
    v.abs() >= I64_LIMIT || v - (v as i64 as f64) == 0.0
}
impl Number {
    /// Lossy numeric view.
    #[inline]
    pub fn as_f64(&self) -> f64 {
        match *self {
            Number::I64(i) => i as f64,
            Number::U64(u) => u as f64,
            Number::F64(f) => f,
        }
    }
    /// Exact signed 64-bit integer view if in `[i64::MIN, i64::MAX]`.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Number::I64(i) => Some(i),
            Number::U64(u) => i64::try_from(u).ok(),
            Number::F64(f) if is_integral(f) && f >= i64::MIN as f64 && f < I64_LIMIT => {
                Some(f as i64)
            }
            Number::F64(_) => None,
        }
    }
    /// Exact unsigned 64-bit integer view if in `[0, u64::MAX]`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Number::I64(i) => u64::try_from(i).ok(),
            Number::U64(u) => Some(u),
            Number::F64(f) if is_integral(f) && (0.0..U64_LIMIT).contains(&f) => Some(f as u64),
            Number::F64(_) => None,
        }
    }
    /// Returns `true` when represented as an exact integer (`I64` or `U64`).
    #[inline]
    pub fn is_integer(&self) -> bool {
        !matches!(self, Number::F64(_))
    }
}
impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Number::I64(i) => write!(f, "{i}"),
            Number::U64(u) => write!(f, "{u}"),
            Number::F64(v) if !v.is_finite() => f.write_str("null"),
            Number::F64(v) => write!(f, "{v:?}"),
        }
    }
}
/// A parsed JSON value: a `Copy` handle into an [`Arena`].
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Number(Number),
    String(usize),
    Array(usize),
    Object(usize),
}
/// Owned arena storing all interned strings, arrays, and objects of a JSON document.
#[derive(Clone, Default)]
pub struct Arena {
    strings: Vec<String>,
    index: StringIndex,
    arrays: Vec<Vec<Value>>,
    objects: Vec<BTreeMap<usize, Value>>,
    root: Value,
    approx_bytes: usize,
    source_hint: usize,
}
impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("strings", &self.strings)
            .field("index", &self.index)
            .field("arrays", &self.arrays)
            .field("objects", &self.objects)
            .field("root", &self.root)
            .finish()
    }
}
macro_rules! arena_getter {
    ($fn_one:ident($idx:ty) -> $one:ty, $fn_all:ident -> $all:ty, $field:ident) => {
        pub fn $fn_one(&self, idx: usize) -> $one {
            &self.$field[idx]
        }
        pub fn $fn_all(&self) -> $all {
            &self.$field
        }
    };
}
impl Arena {
    crate::impl_methods!(
        /// An empty arena.
        pub fn new() -> Self => Self::default();
        pub fn root(&self) -> Value => self.root;
        pub(crate) fn set_root(&mut self, v: Value) => self.root = v;
        pub(crate) fn set_source_hint(&mut self, len: usize) => self.source_hint = len;
        pub(crate) fn size_hint(&self) -> usize => self.source_hint.max(self.approx_bytes);
        /// Intern an owned `String` without duplicating on cache hit.
        pub fn intern(&mut self, s: String) -> usize => self.intern_cow(Cow::Owned(s));
        /// Intern a string slice without allocating on cache hit.
        pub fn intern_str(&mut self, s: &str) -> usize => self.intern_cow(Cow::Borrowed(s));
        pub fn object_iter(&self, obj_idx: usize) -> impl Iterator<Item = (usize, Value)> + '_ => self.objects[obj_idx].iter().map(|(k, v)| (*k, *v));
    );
    /// An arena pre-sized for expected counts.
    pub fn with_capacity(n_strings: usize, n_arrays: usize, n_objects: usize) -> Self {
        let mut a = Self::default();
        a.strings.reserve(n_strings);
        a.arrays.reserve(n_arrays);
        a.objects.reserve(n_objects);
        a.index.reserve(n_strings);
        a
    }
    arena_getter!(get_string(usize) -> &str, strings -> &[String], strings);
    arena_getter!(get_array(usize) -> &[Value], arrays -> &[Vec<Value>], arrays);
    arena_getter!(get_object(usize) -> &BTreeMap<usize, Value>, objects -> &[BTreeMap<usize, Value>], objects);
    #[inline]
    fn intern_cow(&mut self, s: Cow<'_, str>) -> usize {
        let hash = self.index.hash_of(s.as_bytes());
        if let Some(index) = self.index.lookup(hash, s.as_ref(), &self.strings) {
            return index;
        }
        self.approx_bytes += s.len() + 2;
        let index = self.strings.len();
        self.strings.push(s.into_owned());
        self.index.insert(hash, index);
        index
    }
    pub(crate) fn push_array_vec(&mut self, arr: Vec<Value>) -> usize {
        self.approx_bytes += arr.len() * 12;
        let idx = self.arrays.len();
        self.arrays.push(arr);
        idx
    }
    pub(crate) fn push_object_map(&mut self, map: BTreeMap<usize, Value>) -> usize {
        self.approx_bytes += map.len() * 20;
        let idx = self.objects.len();
        self.objects.push(map);
        idx
    }
    pub fn object_get(&self, obj_idx: usize, key: &str) -> Option<Value> {
        let key_idx = self
            .index
            .lookup(self.index.hash_of(key.as_bytes()), key, &self.strings)?;
        self.objects[obj_idx].get(&key_idx).copied()
    }
    pub fn object_get_known(&self, obj_idx: usize, key: &KnownKey<'_>) -> Option<Value> {
        let key_idx = self.index.lookup(key.hash(), key.as_str(), &self.strings)?;
        self.objects[obj_idx].get(&key_idx).copied()
    }
}
macro_rules! value_is_variant {
    ($($name:ident => $pat:pat),* $(,)?) => {$(
        pub fn $name(&self) -> bool { matches!(self, $pat) }
    )*};
}
macro_rules! value_get_fn {
    ($($fn_name:ident($($arg:ident: $aty:ty),*) -> $ret:ty => $pat:pat => $out:expr),* $(,)?) => {$(
        pub fn $fn_name(&self, $($arg: $aty),*) -> $ret {
            match *self { $pat => Some($out), _ => None }
        }
    )*};
}
impl Value {
    value_is_variant! {
        is_null => Value::Null, is_bool => Value::Bool(_), is_number => Value::Number(_),
        is_string => Value::String(_), is_array => Value::Array(_), is_object => Value::Object(_),
    }
    value_get_fn!(
        as_bool() -> Option<bool> => Value::Bool(b) => b,
        as_number() -> Option<f64> => Value::Number(n) => n.as_f64(),
        as_i64() -> Option<i64> => Value::Number(n) => n.as_i64()?,
        as_u64() -> Option<u64> => Value::Number(n) => n.as_u64()?,
        get(arena: &Arena, key: &str) -> Option<Value> => Value::Object(i) => arena.object_get(i, key)?,
        get_index(arena: &Arena, index: usize) -> Option<Value> => Value::Array(i) => *arena.get_array(i).get(index)?,
    );
    crate::impl_methods!(
        pub fn num(v: f64) -> Self => Value::Number(Number::F64(v));
        pub fn as_f64(&self) -> Option<f64> => self.as_number();
        pub fn is_empty(&self, arena: &Arena) -> bool => self.len(arena) == 0;
        pub fn get_path(&self, arena: &Arena, path: &str) -> Option<Value> => path.split('.').try_fold(*self, |cur, k| cur.get(arena, k));
        pub fn contains_key(&self, arena: &Arena, key: &str) -> bool => self.get(arena, key).is_some();
    );
    pub fn as_number_ref(&self) -> Option<&Number> {
        match self {
            Value::Number(n) => Some(n),
            _ => None,
        }
    }
    pub fn as_str<'a>(&self, arena: &'a Arena) -> Option<&'a str> {
        match *self {
            Value::String(i) => Some(arena.get_string(i)),
            _ => None,
        }
    }
    pub fn as_array<'a>(&self, arena: &'a Arena) -> Option<&'a [Value]> {
        match *self {
            Value::Array(i) => Some(arena.get_array(i)),
            _ => None,
        }
    }
    pub fn as_object<'a>(&self, arena: &'a Arena) -> Option<&'a BTreeMap<usize, Value>> {
        match *self {
            Value::Object(i) => Some(arena.get_object(i)),
            _ => None,
        }
    }
    pub fn len(&self, arena: &Arena) -> usize {
        match *self {
            Value::Array(i) => arena.get_array(i).len(),
            Value::Object(i) => arena.get_object(i).len(),
            _ => 0,
        }
    }
    pub fn keys<'a>(&self, arena: &'a Arena) -> Vec<&'a str> {
        match *self {
            Value::Object(i) => arena
                .get_object(i)
                .keys()
                .map(|k| arena.get_string(*k))
                .collect(),
            _ => Vec::new(),
        }
    }
    pub fn values(&self, arena: &Arena) -> Vec<Value> {
        match *self {
            Value::Object(i) => arena.get_object(i).values().copied().collect(),
            _ => Vec::new(),
        }
    }
}
macro_rules! impl_value_from {
    ($($t:ty => |$v:ident| $e:expr),* $(,)?) => {$(
        impl From<$t> for Value { fn from($v: $t) -> Self { $e } }
    )*};
}
impl_value_from! {
    bool => |b| Value::Bool(b),
    f64 => |n| Value::num(n),
    f32 => |n| Value::num(n as f64),
    i64 => |n| Value::Number(Number::I64(n)),
    i32 => |n| Value::Number(Number::I64(i64::from(n))),
    u32 => |n| Value::Number(Number::I64(i64::from(n))),
    u64 => |n| Value::Number(i64::try_from(n).map_or(Number::U64(n), Number::I64)),
    usize => |n| Value::from(n as u64),
    String => |_s| panic!("Value::from(String) needs an arena; use arena.intern(value) and Value::String(idx)"),
}
impl fmt::Display for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&crate::parser::to_string(self.root(), self))
    }
}
pub fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let _ = write_escaped(&mut out, s);
    out
}
/// Append `s` to `out` with JSON string escaping applied, allocating nothing.
pub fn write_escaped<W: core::fmt::Write>(out: &mut W, s: &str) -> core::fmt::Result {
    let (bytes, mut start, mut esc_buf) = (s.as_bytes(), 0usize, [0u8; 6]);
    while let Some(rel) = crate::serialize::find_next_escape(&bytes[start..]) {
        let i = start + rel;
        if i > start {
            out.write_str(&s[start..i])?;
        }
        let esc = crate::serialize::escape_seq(bytes[i], &mut esc_buf);
        out.write_str(unsafe { core::str::from_utf8_unchecked(esc) })?;
        start = i + 1;
    }
    if start < bytes.len() {
        out.write_str(&s[start..])?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse, to_string, to_string_pretty};
    #[test]
    fn integer_and_range_views_agree_with_exact_bounds() {
        #[rustfmt::skip]
        const CASES: &[(f64, Option<i64>, Option<u64>)] = &[
            (0.0, Some(0), Some(0)), (-0.0, Some(0), Some(0)), (1.0, Some(1), Some(1)), (-1.0, Some(-1), None),
            (1.5, None, None), (-1.5, None, None), (0.5, None, None),
            (9007199254740992.0, Some(9007199254740992), Some(9007199254740992)),
            (I64_LIMIT, None, Some(9_223_372_036_854_775_808)), (-I64_LIMIT, Some(i64::MIN), None),
            (1e19, None, Some(10_000_000_000_000_000_000)), (1.5e19, None, Some(15_000_000_000_000_000_000)),
            (18_446_744_073_709_549_568.0, None, Some(18_446_744_073_709_549_568)),
            (U64_LIMIT, None, None), (1e308, None, None), (f64::INFINITY, None, None), (f64::NEG_INFINITY, None, None), (f64::NAN, None, None),
        ];
        for &(v, i, u) in CASES {
            assert_eq!(
                (Number::F64(v).as_i64(), Number::F64(v).as_u64()),
                (i, u),
                "v={v}"
            );
        }
    }
    #[test]
    fn floats_overflow_and_integer_forms() {
        #[rustfmt::skip]
        const FMT_CASES: &[(f64, &str)] = &[
            (f64::MAX, "1.7976931348623157e308"), (5e-324, "5e-324"), (1.7976931348623157e308, "1.7976931348623157e308"),
            (1.0, "1.0"), (0.1, "0.1"), (100.0, "100.0"), (f64::NAN, "null"), (f64::INFINITY, "null"),
        ];
        for &(v, want) in FMT_CASES {
            let mut a = Arena::new();
            a.set_root(Value::num(v));
            assert_eq!(to_string(a.root(), &a), want);
        }
        for src in ["1e400", "-1e400", "1e999999", "[1e400]"] {
            assert!(
                parse(src).expect_err(src).message.contains("out of range"),
                "{src}"
            );
        }
        #[rustfmt::skip]
        const INTS: &[&str] = &["9007199254740993", "-9007199254740993", "18446744073709551615", "-9223372036854775808", "9223372036854775807", "0", "-0", "42"];
        let p = |s| parse(s).unwrap();
        for &src in INTS {
            let a = p(src);
            assert!(
                a.root() == parse(&to_string(a.root(), &a)).unwrap().root()
                    && a.root().as_number_ref().unwrap().is_integer(),
                "{src}"
            );
        }
        assert_eq!(
            (
                p("9007199254740993").root().as_i64(),
                p("18446744073709551615").root().as_u64()
            ),
            (Some(9007199254740993), Some(u64::MAX))
        );
        assert_eq!(
            (p("1.5").root().as_f64(), p("1e3").root().as_f64()),
            (Some(1.5), Some(1000.0))
        );
        assert!(!p("1000.0").root().as_number_ref().unwrap().is_integer());
        assert_eq!(
            (
                to_string(p("1.5").root(), &p("1.5")),
                to_string(p("42").root(), &p("42"))
            ),
            (String::from("1.5"), String::from("42"))
        );
    }
    #[test]
    fn object_keys_interning_depth_and_from() {
        #[rustfmt::skip]
        const KEYS: &[&str] = &["plain", "has \"quote\"", "has \\ backslash", "has\nnewline", "has\ttab", "has\u{1}control", "emoji \u{1F3AF}", ""];
        for key in KEYS {
            let mut raw = String::new();
            let _ = write_escaped(&mut raw, key);
            let arena = parse(&alloc::format!("{{\"{raw}\":1}}")).unwrap();
            for text in [
                to_string(arena.root(), &arena),
                to_string_pretty(arena.root(), &arena),
            ] {
                assert!(
                    parse(&text).unwrap().root().contains_key(&arena, key),
                    "{key:?}: {text}"
                );
            }
        }
        assert!(parse(&("[".repeat(200) + &"]".repeat(200))).is_err());
        assert!(parse(&("[".repeat(100) + &"]".repeat(100))).is_ok());
        assert!(parse(&("{\"a\":".repeat(200) + "1" + &"}".repeat(200))).is_err());
        let a = parse(r#"{"a":"a","a":"a"}"#).unwrap();
        assert_eq!(
            (
                a.strings().iter().filter(|s| *s == "a").count(),
                a.strings().len()
            ),
            (1, 1)
        );
        assert_eq!(
            (
                Value::from(i64::MAX).as_i64(),
                Value::from(i64::MIN).as_i64()
            ),
            (Some(i64::MAX), Some(i64::MIN))
        );
        assert_eq!(
            (
                Value::from(u64::MAX).as_u64(),
                Value::from(u64::MAX).as_i64()
            ),
            (Some(u64::MAX), None)
        );
        assert_eq!(
            (
                Value::from(i32::MIN).as_i64(),
                Value::from(u32::MAX).as_u64(),
                Value::from(usize::MAX).as_u64()
            ),
            (
                Some(i64::from(i32::MIN)),
                Some(u64::from(u32::MAX)),
                Some(usize::MAX as u64)
            )
        );
    }
}
