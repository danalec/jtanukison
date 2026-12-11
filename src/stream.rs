// SPDX-License-Identifier: Apache-2.0

//! Streaming and NDJSON layer: [`StreamParser`], [`ndjson`], [`NdJsonIter`], and `from_reader` (`#![no_std]` + `alloc`).
use super::byte_scan::{find_document_end, find_document_end_finish};
use super::index_parser::{ParserScratch, parse_with_scratch};
use super::parser::JsonParseError;
use super::value::Arena;
#[cfg(feature = "std")]
use alloc::format;
use alloc::{string::String, vec::Vec};
use core::str;
/// Incremental carry-over stream parser yielding one [`Arena`] per complete top-level JSON document.
#[derive(Default)]
pub struct StreamParser {
    buf: Vec<u8>,
    pos: usize,
    scratch: ParserScratch,
}
impl StreamParser {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn feed(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    fn parse_slice(&mut self, start: usize, end: usize) -> Result<Arena, JsonParseError> {
        let res = match str::from_utf8(&self.buf[start..end]) {
            Ok(s) => parse_with_scratch(s, &mut self.scratch),
            Err(_) => Err(JsonParseError {
                message: String::from("Invalid UTF-8 in stream input"),
                line: 1,
                col: 1,
            }),
        };
        if self.pos >= self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        }
        res
    }
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<Arena>, JsonParseError> {
        if self.pos > 64 * 1024 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        loop {
            let Some(end) = find_document_end(&self.buf[self.pos..]) else {
                return Ok(None);
            };
            if end == 0 {
                self.pos += 1;
                continue;
            }
            let start = self.pos;
            self.pos += end;
            return self.parse_slice(start, start + end).map(Some);
        }
    }
    /// Flush any trailing bytes at end-of-stream (e.g. a bare number without delimiter).
    pub fn finish(&mut self) -> Option<Result<Arena, JsonParseError>> {
        while self.pos < self.buf.len()
            && matches!(self.buf[self.pos], b' ' | b'\t' | b'\n' | b'\r')
        {
            self.pos += 1;
        }
        if self.pos >= self.buf.len() {
            self.buf.clear();
            self.pos = 0;
            return None;
        }
        let end =
            find_document_end_finish(&self.buf[self.pos..]).unwrap_or(self.buf.len() - self.pos);
        let start = self.pos;
        self.pos += end;
        Some(self.parse_slice(start, start + end))
    }
    pub fn into_inner(self) -> Vec<u8> {
        self.buf
    }
}
impl core::fmt::Debug for StreamParser {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamParser")
            .field("buf_len", &self.buf.len())
            .field("pos", &self.pos)
            .finish()
    }
}
/// Iterator over NDJSON (newline-delimited JSON) input.
pub struct NdJsonIter<'a> {
    input: &'a str,
    pos: usize,
    scratch: ParserScratch,
}
impl<'a> Iterator for NdJsonIter<'a> {
    type Item = Result<Arena, JsonParseError>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            while self.pos < self.input.len()
                && matches!(self.input.as_bytes()[self.pos], b' ' | b'\t' | b'\r')
            {
                self.pos += 1;
            }
            if self.pos >= self.input.len() {
                return None;
            }
            let rest = &self.input[self.pos..];
            let line_end =
                crate::tesla::prefilter::memchr_newline(rest.as_bytes()).unwrap_or(rest.len());
            let line = rest[..line_end]
                .strip_suffix('\r')
                .unwrap_or(&rest[..line_end]);
            self.pos += line_end + usize::from(line_end < rest.len());
            if !line.is_empty() {
                return Some(parse_with_scratch(line, &mut self.scratch));
            }
        }
    }
}
/// Split `&str` on newlines and lazily yield each non-empty line as an [`Arena`].
pub fn ndjson(input: &str) -> NdJsonIter<'_> {
    NdJsonIter {
        input,
        pos: 0,
        scratch: ParserScratch::new(),
    }
}
/// Drive a [`StreamParser`] from any [`std::io::Read`] source using 64 KiB heap chunks.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn from_reader<R: std::io::Read>(
    mut reader: R,
) -> impl Iterator<Item = Result<Arena, JsonParseError>> {
    let (mut parser, mut chunk, mut eof) =
        (StreamParser::new(), alloc::vec![0u8; 64 * 1024], false);
    std::iter::from_fn(move || {
        loop {
            match parser.next() {
                Ok(Some(arena)) => return Some(Ok(arena)),
                Ok(None) if eof => return parser.finish(),
                Ok(None) => match reader.read(&mut chunk) {
                    Ok(0) => {
                        eof = true;
                        return parser.finish();
                    }
                    Ok(n) => parser.feed(&chunk[..n]),
                    Err(e) => {
                        return Some(Err(JsonParseError {
                            message: format!("IO error reading JSON stream: {e}"),
                            line: 1,
                            col: 1,
                        }));
                    }
                },
                Err(e) => return Some(Err(e)),
            }
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Value;
    fn nd_ok(s: &str) -> Vec<Arena> {
        ndjson(s).collect::<Result<_, _>>().unwrap()
    }
    fn gi(a: &Arena, k: &str) -> Option<i64> {
        a.root().get(a, k).and_then(|v| v.as_i64())
    }
    #[test]
    fn ndjson_lines_crlf_escapes_errors_and_blank_skip() {
        let a = nd_ok("{\"a\":1}\n{\"b\":2}\n{\"c\":3}\n");
        assert_eq!(
            (a.len(), gi(&a[0], "a"), gi(&a[1], "b"), gi(&a[2], "c")),
            (3, Some(1), Some(2), Some(3))
        );
        assert_eq!(nd_ok("\n\n   \n{\"a\":1}\n\n\n{\"b\":2}\n\n").len(), 2);
        let res: Vec<_> = ndjson("{\"a\":1}\n{bad}\n{\"c\":3}\n").collect();
        assert!(res.len() == 3 && res[0].is_ok() && res[1].is_err() && res[2].is_ok());
        let crlf = nd_ok("{\"a\":1}\r\n{\"b\":2}\r\n");
        assert_eq!((crlf.len(), gi(&crlf[1], "b")), (2, Some(2)));
        let esc = nd_ok("[\"line1\\nline2\"]\n[1,2,3]\n");
        assert_eq!(
            (
                esc.len(),
                esc[0].root().as_array(&esc[0]).unwrap()[0].as_str(&esc[0])
            ),
            (2, Some("line1\nline2"))
        );
        let mut many = "\n".repeat(50_000);
        many.push_str(r#"{"ok":true}"#);
        assert_eq!(nd_ok(&many).len(), 1);
    }
    #[test]
    fn stream_parser_chunks_documents_and_finish() {
        let mut p = StreamParser::new();
        p.feed(b"{\"a\":");
        assert!(p.next().unwrap().is_none());
        p.feed(b"1}");
        let a = p.next().unwrap().unwrap();
        assert!(gi(&a, "a") == Some(1) && p.next().unwrap().is_none());
        let mut pm = StreamParser::new();
        pm.feed(b"[1,2,3] [4,5,6] [7,8,9]");
        for _ in 0..3 {
            let x = pm.next().unwrap().unwrap();
            assert_eq!(x.root().len(&x), 3);
        }
        assert!(pm.next().unwrap().is_none());
        type Case<'a> = (&'a [&'a [u8]], &'a str, Option<&'a str>);
        #[rustfmt::skip]
        const CASES: &[Case<'_>] = &[
            (&[b"   \n\t  {\"a\":1}"], "a", None), (&[br#"{"a":"}"}"#], "a", Some("}")),
            (&[br#"{"a": "hello"#, br#" world"}"#], "a", Some("hello world")), (&[br#"{"a":"he said \"hi\""}"#], "a", Some("he said \"hi\"")),
        ];
        for &(chunks, key, want) in CASES {
            let mut sp = StreamParser::new();
            for c in chunks {
                sp.feed(c);
            }
            let doc = sp.next().unwrap().unwrap();
            let v = doc.root().get(&doc, key);
            if let Some(w) = want {
                assert_eq!(v.and_then(|x| x.as_str(&doc)), Some(w));
            } else {
                assert_eq!(gi(&doc, key), Some(1));
            }
            assert!(sp.next().unwrap().is_none());
        }
        let mut sc = StreamParser::new();
        sc.feed(b"true 42 null \"x\"");
        assert_eq!(sc.next().unwrap().unwrap().root(), Value::Bool(true));
        assert_eq!(sc.next().unwrap().unwrap().root().as_i64(), Some(42));
        assert_eq!(sc.next().unwrap().unwrap().root(), Value::Null);
        let a4 = sc.next().unwrap().unwrap();
        assert!(a4.root().as_str(&a4) == Some("x") && sc.next().unwrap().is_none());
        let (mut ws, mut sp3, mut inv, mut ii, mut num) = (
            StreamParser::new(),
            StreamParser::new(),
            StreamParser::new(),
            StreamParser::new(),
            StreamParser::new(),
        );
        for chunk in [b"   \n\t  ".as_slice(), b"   \n"] {
            ws.feed(chunk);
            assert!(ws.next().unwrap().is_none());
        }
        for c in [b"[1,".as_slice(), b"2,", b"3]"] {
            sp3.feed(c);
        }
        let d3 = sp3.next().unwrap().unwrap();
        assert_eq!(d3.root().as_array(&d3).unwrap().len(), 3);
        inv.feed(b"x {\"a\":1}");
        assert!(inv.next().unwrap().is_none());
        ii.feed(b"{\"a\":1} leftover");
        let _ = ii.next().unwrap();
        assert_eq!(&ii.into_inner(), b"{\"a\":1} leftover");
        for c in [b"123".as_slice(), b"45"] {
            num.feed(c);
            assert!(num.next().unwrap().is_none());
        }
        assert!(
            num.finish().unwrap().unwrap().root().as_i64() == Some(12345) && num.finish().is_none()
        );
    }
    #[cfg(feature = "std")]
    #[test]
    fn from_reader_cases() {
        use std::{io::Cursor, string::ToString};
        let rd = |b: &[u8]| {
            from_reader(Cursor::new(b))
                .collect::<Result<Vec<Arena>, _>>()
                .unwrap()
        };
        let a = rd(b"{\"a\":1}\n{\"b\":2}\n");
        assert_eq!(a.len(), 2);
        assert_eq!(
            a[0].root().get(&a[0], "a").and_then(|v| v.as_i64()),
            Some(1)
        );
        assert_eq!(
            a[1].root().get(&a[1], "b").and_then(|v| v.as_i64()),
            Some(2)
        );
        assert!(rd(b"").is_empty());
        let mut big = String::from("[");
        for i in 0..5000i32 {
            if i > 0 {
                big.push(',');
            }
            big.push_str(&i.to_string());
        }
        big.push(']');
        let big_a = rd(big.as_bytes());
        assert!(big_a.len() == 1 && big_a[0].root().as_array(&big_a[0]).unwrap().len() == 5000);
        let trail = rd(b"42");
        assert!(trail.len() == 1 && trail[0].root().as_i64() == Some(42));
    }
}
