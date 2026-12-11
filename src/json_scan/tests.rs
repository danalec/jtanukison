// SPDX-License-Identifier: Apache-2.0

//! Tests for the structural scanner: oracle parity across scalar, SWAR, AVX2, SSE4.2, and AVX-512.
use super::*;
use crate::fuzzkit::Rng;
use alloc::{format, string::String, vec, vec::Vec};
fn is_punctuation_or_space(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b'\n' | b'\r' | b'{' | b'}' | b'[' | b']' | b':' | b','
    )
}
impl BitSet {
    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1u64 << (i % 64);
        self.any = true;
    }
}
fn oracle(bytes: &[u8]) -> StructuralIndex {
    let (mut structural, mut quote) =
        (BitSet::with_len(bytes.len()), BitSet::with_len(bytes.len()));
    let (mut in_string, mut run) = (false, 0usize);
    for (i, &b) in bytes.iter().enumerate() {
        let escaped = run % 2 == 1;
        match b {
            b'"' => {
                run = 0;
                if !escaped {
                    quote.set(i);
                    structural.set(i);
                    in_string = !in_string;
                }
            }
            b'\\' => run += 1,
            _ => {
                run = 0;
                if !in_string && is_punctuation_or_space(b) {
                    structural.set(i);
                }
            }
        }
    }
    StructuralIndex {
        structural,
        quote,
        len: bytes.len(),
        end_in_string: in_string,
    }
}
#[test]
fn cpuid_detection_matches_the_std_macro() {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        use std::is_x86_feature_detected as det;
        assert_eq!(
            (has_avx2(), crate::detect::avx2()),
            (det!("avx2"), det!("avx2"))
        );
        assert_eq!(crate::detect::pclmulqdq(), det!("pclmulqdq"));
        assert_eq!(has_avx2_pclmulqdq(), det!("avx2") && det!("pclmulqdq"));
    }
    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(
            has_avx2_pclmulqdq()
                .then(|| unsafe { avx2::scan_avx2(b"{}") })
                .is_some(),
            has_avx2_pclmulqdq()
        );
        assert_eq!(
            has_avx2_pclmulqdq(),
            crate::detect::avx2() && crate::detect::pclmulqdq()
        );
    }
}
fn first_difference(want: &StructuralIndex, got: &StructuralIndex) -> Option<usize> {
    (0..want.len).find(|&i| {
        want.structural.contains(i) != got.structural.contains(i)
            || want.quote.contains(i) != got.quote.contains(i)
    })
}
fn sketch(input: &[u8]) -> String {
    let mut s = String::new();
    for &b in input.iter().take(48) {
        match b {
            b' '..=b'~' => s.push(b as char),
            b'\n' => s.push_str("\\n"),
            b'\r' => s.push_str("\\r"),
            b'\t' => s.push_str("\\t"),
            _ => s.push_str(&format!("\\x{b:02x}")),
        }
    }
    let tail = if input.len() > 48 { "..." } else { "" };
    format!("len {} [{s}{tail}]", input.len())
}
fn assert_same(name: &str, got: &StructuralIndex, want: &StructuralIndex, input: &[u8]) {
    assert!(
        got == want,
        "{name} disagrees at {:?} ({} vs {}) on {}",
        first_difference(want, got),
        want.end_in_string,
        got.end_in_string,
        sketch(input)
    );
}
fn assert_agree(input: &[u8]) {
    let want = oracle(input);
    for (name, got) in [
        ("scan_scalar", scan_scalar(input)),
        ("scan_swar", scan_swar(input)),
        ("scan", scan(input)),
    ] {
        assert_same(name, &got, &want, input);
    }
    let mut c_scalar = CompactIndex::new();
    scan_compact_scalar_into(input, &mut c_scalar);
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! check_x86 {
            ($cond:expr, $sfn:expr, $c_fn:expr, $nm:literal) => {
                if $cond {
                    assert_same($nm, &unsafe { $sfn(input) }, &want, input);
                    let mut cx = CompactIndex::new();
                    unsafe { $c_fn(input, CompactSink::<true, true>::new(&mut cx, input.len())) };
                    assert_eq!(cx, c_scalar, "compact {} on {}", $nm, sketch(input));
                }
            };
        }
        check_x86!(
            has_avx2_pclmulqdq(),
            avx2::scan_avx2,
            avx2::scan_sink,
            "scan_avx2"
        );
        check_x86!(
            has_avx512_json(),
            avx512::scan_avx512,
            avx512::scan_sink,
            "scan_avx512"
        );
    }
    let (quotes, mut j): (Vec<usize>, usize) = (want.quote_positions().collect(), 0);
    for i in want.structural_positions() {
        while j + 1 < quotes.len() && quotes[j + 1] < i {
            j += 2;
        }
        assert!(
            !(j + 1 < quotes.len() && quotes[j] < i && i < quotes[j + 1]),
            "byte {i} inside [{}..{}]: {}",
            quotes[j],
            quotes[j + 1],
            sketch(input)
        );
    }
}
#[test]
fn tables_and_classify16_invariants() {
    for b in 0..=255u8 {
        let exp = match b {
            b'"' => CLASS_QUOTE,
            b'\\' => CLASS_BACKSLASH,
            _ if is_punctuation_or_space(b) => CLASS_STRUCTURAL,
            _ => CLASS_OTHER,
        };
        assert_eq!(
            (CLASS_TABLE[b as usize], class_of(b)),
            (exp, exp),
            "byte {b:#04x}"
        );
        assert_eq!(
            is_whitespace(b),
            matches!(b, b' ' | b'\t' | b'\n' | b'\r'),
            "ws {b:#04x}"
        );
    }
    #[allow(clippy::type_complexity)]
    #[rustfmt::skip]
    const RECTS: [(&str, ([u8; 16], [u8; 16]), &[u8]); 6] = [
        ("space", RECT_SPACE, &[0x20]), ("ctrl-ws", RECT_CTRL_WS, &[0x09, 0x0A, 0x0D]), ("comma", RECT_COMMA, &[0x2C]),
        ("colon", RECT_COLON, &[0x3A]), ("bracket", RECT_BRACKET, &[0x5B, 0x5D, 0x7B, 0x7D]), ("quote", RECT_QUOTE, &[0x22]),
    ];
    for (name, r, exp) in RECTS {
        let mut want = [0u8; 256];
        for &b in exp {
            want[b as usize] = 0xFF;
        }
        assert_eq!(rect_bytes(r), want, "rectangle {name}");
        assert!(
            r.1[8..].iter().all(|&v| v == 0)
                && (0x80..=0xFFu8).all(|b| rect_bytes(r)[b as usize] == 0)
        );
    }
    let mut st = [0u8; 256];
    for r in [
        RECT_SPACE,
        RECT_CTRL_WS,
        RECT_COMMA,
        RECT_COLON,
        RECT_BRACKET,
    ] {
        for (s, x) in st.iter_mut().zip(rect_bytes(r)) {
            *s |= x;
        }
    }
    let q = rect_bytes(RECT_QUOTE);
    for b in 0..=255u8 {
        let c = CLASS_TABLE[b as usize];
        assert_eq!(
            (st[b as usize] != 0, q[b as usize] != 0),
            (c == CLASS_STRUCTURAL, c == CLASS_QUOTE)
        );
        if c == CLASS_BACKSLASH {
            assert_eq!((b, st[b as usize] | q[b as usize]), (b'\\', 0));
        } else {
            assert!(c <= 2);
        }
    }
    assert_eq!(
        (
            CLASS_BACKSLASH & CLASS_STRUCTURAL,
            CLASS_BACKSLASH & CLASS_QUOTE
        ),
        (0b01, 0b10)
    );
    #[rustfmt::skip]
    let w: [u8; 16] = [b'{', b'"', b'a', b'\\', b'"', b'b', b':', 0x20, 0x09, 0x0A, 0x0D, 0x2C, 0x5B, 0x5D, 0xC3, 0xA9];
    let g = classify16(&w);
    for (i, &b) in w.iter().enumerate() {
        let got = (
            ((g.code >> (2 * i)) & 0b11) as u8,
            (g.whitespace >> i) & 1 == 1,
            (g.backslash >> i) & 1 == 1,
        );
        assert_eq!(got, (CLASS_TABLE[b as usize], is_whitespace(b), b == b'\\'));
    }
    assert_eq!(g.code >> 30, 0);
}
#[cfg(target_arch = "x86_64")]
#[test]
fn classify16_avx2_and_clmul_match_reference() {
    for off in 0..16usize {
        for val in 0..=255u8 {
            let mut w = [b'.'; 16];
            w[off] = val;
            assert_eq!(classify16_avx2(&w), classify16(&w));
        }
    }
    for base in (0..=240u16).step_by(16) {
        let w: [u8; 16] = core::array::from_fn(|i| (base as u8).wrapping_add(i as u8));
        assert_eq!(classify16_avx2(&w), classify16(&w));
    }
    if has_avx2_pclmulqdq() {
        let mut rng = Rng::new(0xC1E5_5EED_0000_0001);
        for _ in 0..5000 {
            let x = rng.next_u64();
            assert_eq!(unsafe { avx2::prefix_xor_clmul(x) }, prefix_xor(x));
        }
        for x in [
            0,
            1,
            u64::MAX,
            1 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
        ] {
            assert_eq!(unsafe { avx2::prefix_xor_clmul(x) }, prefix_xor(x));
        }
    }
}
#[test]
fn prefix_xor_is_an_inclusive_prefix_parity() {
    let mut rng = Rng::new(0x5EED_1234_ABCD_0001);
    for _ in 0..2000 {
        let x = rng.next_u64();
        let g = prefix_xor(x);
        for i in 0..64usize {
            assert_eq!(
                (g >> i) & 1,
                (x & u64::MAX >> (63 - i)).count_ones() as u64 & 1
            );
        }
    }
    assert_eq!(
        (prefix_xor(0), prefix_xor(1), prefix_xor(1 << 63)),
        (0, u64::MAX, 0x8000_0000_0000_0000)
    );
}
#[test]
fn core_documents_escapes_and_utf8() {
    let sc = |b: &[u8]| {
        assert_agree(b);
        scan_scalar(b)
    };
    let sp = |g: &StructuralIndex| g.structural_positions().collect::<Vec<_>>();
    let qp = |g: &StructuralIndex| g.quote_positions().collect::<Vec<_>>();
    #[rustfmt::skip]
    const CASES: &[&[u8]] = &[
        b"", b"null", b"{}", b"[]", b"1", b"  \t\r\n ", b"{\"a\":1}",
        b"{\"a\":[1,2,3],\"b\":{\"c\":null}}", b"[[[[[[]]]]]]", b"\"\"", b"\"\"\"\"",
        b"\"a\"\"b\"", b"[1,2,3]", b"-1.5e+10", b"{\"k\":\"v\"}", b"\"\\\"",
        b"\"\\\\\"", b"\"a\\\\\"", b"\"a\\\"", b"{\"\":\"\"}", br#"{"": "v", "": [""  ,  ""]}"#,
    ];
    for case in CASES {
        assert_agree(case);
    }
    let small = scan_scalar(br#"{"a":"b"}"#);
    assert_eq!(
        (sp(&small), qp(&small), small.end_in_string),
        (vec![0, 1, 3, 4, 5, 7, 8], vec![1, 3, 5, 7], false)
    );
    assert_eq!(
        (scan(br#"{"a":"b"}"#), scan_swar(br#"{"a":"b"}"#)),
        (small.clone(), small)
    );
    for (input, st, q) in [
        (&b"\\\" "[..], &[2][..], &[][..]),
        (b"\\\"\"", &[2], &[2]),
        (b"\\\"{}", &[2, 3], &[]),
        (b"{}\\\"", &[0, 1], &[]),
    ] {
        let got = sc(input);
        assert_eq!((sp(&got).as_slice(), qp(&got).as_slice()), (st, q));
    }
    let bs = sc(b"\\\\\"");
    assert_eq!((qp(&bs), bs.end_in_string), (vec![2], true));
    for run in 0..=17usize {
        let mut inp = vec![b'"'];
        inp.extend(core::iter::repeat_n(b'\\', run));
        inp.extend_from_slice(b"\",}");
        let got = sc(&inp);
        assert_eq!(
            (got.end_in_string, got.quote.count_ones()),
            (run % 2 == 1, 1 + usize::from(run % 2 == 0))
        );
        let mut bare: Vec<u8> = core::iter::repeat_n(b'\\', run).collect();
        assert!(sc(&bare).structural.is_empty());
        bare.push(b'"');
        assert_eq!(sc(&bare).quote.count_ones(), usize::from(run % 2 == 0));
    }
    #[rustfmt::skip]
    const IN_STR: &[&[u8]] = &[b"\"", b"{\"a", b"{\"a\":\"bc", b"{\"a\":\"bc\\", b"[\"x", b"\"\\", b"{\"a\":1,\"b", b"\"a\\\"b", b"\"\\\""];
    for inp in IN_STR {
        assert!(sc(inp).end_in_string);
    }
    #[rustfmt::skip]
    const OUT_STR: &[&[u8]] = &[b"{", b"\\", b"\\\\\\[\\\\", b"", b"{}", b"{\"a\":1,\"b\":", br#"{"a":"b"}"#];
    for inp in OUT_STR {
        assert!(!sc(inp).end_in_string);
    }
    let u = "{\"k\":\"héllo€😀\",\"é\":1}".as_bytes();
    let ug = sc(u);
    assert!(
        u.iter()
            .enumerate()
            .all(|(i, &b)| b < 0x80 || !ug.structural.contains(i))
    );
    assert_eq!(sp(&sc("{€:1}".as_bytes())), [0, 4, 6]);
    for b in 0x80..=0xFFu8 {
        assert_agree(&[b]);
        assert_agree(&[b'"', b, b'"']);
        assert_agree(&[b'"', b'\\', b, b'"']);
    }
    let br = sc(br#"{"key":"{[}][]:,\"a\""}"#);
    assert_eq!(
        (
            br.quote_positions().collect::<Vec<_>>(),
            br.structural_positions().collect::<Vec<_>>()
        ),
        (vec![1, 5, 7, 21], vec![0, 1, 5, 6, 7, 21, 22])
    );
    for n in 0..=9usize {
        let g = sc(&vec![b'"'; n]);
        assert_eq!((g.quote.count_ones(), g.end_in_string), (n, n % 2 == 1));
    }
}
const INTERESTING: &[u8] = &[
    b'"', b'\\', b'{', b'}', b'[', b']', b':', b',', b' ', b'\t', b'\n', b'\r', 0x21, 0x2A, 0x23,
    0x7E, 0x80, 0xC3, 0xA9, 0xFF, 0x00, 0x1F, 0x30, 0x40,
];
#[test]
fn boundaries_utf8_split_and_long_strings() {
    let mut long = Vec::from(&b"{\"key\":\""[..]);
    long.resize(long.len() + 5000, b'x');
    long.extend_from_slice(b"\",\"k2\":[1,2,{\"a\":\"b\"}]}");
    assert_agree(&long);
    let gl = scan_scalar(&long);
    assert!(
        !gl.end_in_string
            && (8..5008).all(|i| !gl.structural.contains(i))
            && gl.structural.contains(7)
            && gl.structural.contains(5008)
    );
    let mut esc = Vec::from(&b"["[..]);
    for _ in 0..600 {
        esc.extend_from_slice(b"\\\"");
    }
    esc.push(b']');
    assert_agree(&esc);
    let eg = scan_scalar(&esc);
    assert!(!eg.end_in_string && eg.structural_positions().collect::<Vec<_>>() == [0, 1201]);
    let mut input = vec![b'x'; 192];
    for off in 0..192usize {
        for &b in INTERESTING {
            for mode in 0..3 {
                input.fill(b'x');
                if mode == 1 {
                    input[0] = b'"';
                } else if mode == 2 && off >= 1 {
                    input[0] = b'"';
                    input[off - 1] = b'"';
                }
                input[off] = b;
                assert_agree(&input);
            }
        }
        for run in 0..=5usize {
            if off + run >= 190 {
                continue;
            }
            let mut b1 = vec![b'x'; 192];
            b1[off..off + run].fill(b'\\');
            b1[off + run] = b'"';
            assert_agree(&b1);
            if off + run > 0 {
                b1[0] = b'"';
                b1[191] = b'"';
                assert_agree(&b1);
            }
        }
        if off < 190 {
            let (mut qp, mut e2) = (vec![b'x'; 192], vec![b'x'; 192]);
            qp[off] = b'"';
            qp[off + 1] = b'"';
            assert_agree(&qp);
            e2[off.saturating_sub(3)..off.saturating_sub(3) + 3].fill(b'\\');
            e2[off] = b'"';
            assert_agree(&e2);
        }
    }
    for len in [0usize, 1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193] {
        for pat in [&b"{"[..], b"\"", b"\\", b"\"a\\\\\"", b"{\"a\":\"b\\\"c\"}"] {
            let inp: Vec<u8> = pat.iter().copied().cycle().take(len).collect();
            assert_agree(&inp);
            let got = scan_scalar(&inp);
            assert_eq!(
                (got.len, got.structural.len(), got.quote.len()),
                (len, len, len)
            );
            assert!(
                (len..len + 64).all(|i| !got.structural.contains(i) && !got.quote.contains(i))
                    && got.structural.words().len() >= len.div_ceil(64)
            );
        }
    }
    let mut sp = vec![b'"'; 61];
    sp.extend_from_slice("é€".as_bytes());
    sp.extend_from_slice(b"\",}");
    assert_agree(&sp);
    let sg = scan_scalar(&sp);
    assert!((61..66).all(|i| !sg.structural.contains(i)) && !sg.end_in_string);
    assert_eq!(
        sg.quote_positions().collect::<Vec<_>>(),
        (0..=60).chain([66]).collect::<Vec<_>>()
    );
}
#[test]
fn byte_sweep_and_randomized_oracle_checks() {
    assert_agree(&(0..=255u8).collect::<Vec<u8>>());
    for b in 0..=255u8 {
        for ctx in [
            vec![b],
            vec![b, b],
            vec![b'"', b, b'"'],
            vec![b'"', b'\\', b, b'"'],
            vec![b'"', b'\\', b'\\', b, b'"'],
            vec![b'{', b, b':', b, b',', b, b'}'],
            vec![b'"', b'\\', b'\\', b'\\', b, b'"', b'"'],
        ] {
            assert_agree(&ctx);
        }
    }
    let rand_vec = |r: &mut Rng, len: usize| (0..len).map(|_| r.byte()).collect::<Vec<_>>();
    let mut r1 = Rng::new(0x0A11_CE0F_1CE5_EED0);
    for len in 0..200usize {
        assert_agree(&rand_vec(&mut r1, len));
    }
    for _ in 0..300 {
        let l = 200 + r1.below(2000);
        assert_agree(&rand_vec(&mut r1, l));
    }
    let mut r2 = Rng::new(0x00B0_A75E_ED5E_ED02);
    for _ in 0..3000 {
        let l = r2.below(200);
        assert_agree(
            &(0..l)
                .map(|_| INTERESTING[r2.below(INTERESTING.len())])
                .collect::<Vec<_>>(),
        );
    }
    #[rustfmt::skip]
    const TOKENS: &[&str] = &["{", "}", "[", "]", ",", ":", " ", "\t", "\n", "\r", "\"", "\\", "\\\"", "\\\\", "a", "1", "true", "null", "é", "€", "😀", "\"a\\\"b\"", "\"\\\\\\\\\"", "0.5e-1"];
    let mut r3 = Rng::new(0xC0FF_EE5E_ED5E_ED03);
    for _ in 0..3000 {
        let mut inp = Vec::new();
        for _ in 0..r3.below(40) {
            inp.extend_from_slice(TOKENS[r3.below(TOKENS.len())].as_bytes());
        }
        assert_agree(&inp);
    }
    let mut r4 = Rng::new(0x00D0_0D5E_ED5E_ED04);
    for _ in 0..2000 {
        let mut inp = vec![b'"'];
        while inp.len() < 300 {
            match r4.below(4) {
                0 => inp.extend(core::iter::repeat_n(b'\\', 1 + r4.below(6))),
                1 => inp.push(b'"'),
                2 => inp.push(r4.byte()),
                _ => inp.extend_from_slice("é€😀".as_bytes()),
            }
        }
        assert_agree(&inp);
    }
}
#[test]
fn bitset_empty_repetition_and_compact_helpers() {
    let e = BitSet::with_len(0);
    assert!(e.is_empty() && e.count_ones() == 0 && !e.contains(0) && e.words().is_empty());
    assert_eq!(e.len(), 0);
    let (mut s, exp) = (
        BitSet::with_len(200),
        [0usize, 1, 63, 64, 65, 127, 128, 199],
    );
    for i in exp {
        s.set(i);
    }
    assert!(!s.is_empty() && s.len() == 200 && s.words().len() == 4 && s.count_ones() == 8);
    assert_eq!(s.iter_set().collect::<Vec<_>>(), exp);
    for i in 0..200 {
        assert_eq!(s.contains(i), exp.contains(&i));
    }
    assert!(!s.contains(200) && !s.contains(usize::MAX));
    for g in [scan_scalar(b""), scan_swar(b""), scan(b"")] {
        assert!(g.len == 0 && g.structural.is_empty() && g.quote.is_empty() && !g.end_in_string);
        assert_eq!(g.structural_positions().count(), 0);
    }
    let (input, long) = (br#"{"a":"b\\c"}"#, vec![b'"'; 300]);
    let first = scan(input);
    for _ in 0..100 {
        assert_eq!(
            (scan(input), scan_scalar(input)),
            (first.clone(), first.clone())
        );
    }
    assert_eq!((scan(input), scan(&long)), (first, scan_scalar(&long)));
    let mut raw =
        br#"{"a":"plain","b":"with\\escape","c":"ctrl\x01","d":{"nested":[1,2,3]},"e":42}"#
            .to_vec();
    let p_ctrl = raw.windows(4).position(|w| w == b"\\x01").unwrap();
    raw[p_ctrl] = 0x01;
    let mut idx = CompactIndex::new();
    scan_compact_into(&raw, &mut idx);
    let (oa, es) = (
        raw.windows(3).position(|w| w == br#""a""#).unwrap(),
        raw.windows(4).position(|w| w == b"with").unwrap(),
    );
    assert_eq!(idx.next_quote_after(oa), Some(oa + 2));
    assert!(!idx.span_has_backslash(oa + 1, oa + 2) && idx.span_has_backslash(es, es + 12));
    assert!(
        idx.has_ctrl_error
            && !idx.has_non_ascii
            && idx.span_first_ctrl(p_ctrl - 2, p_ctrl + 2) == Some(p_ctrl)
    );
    let db = raw.windows(9).position(|w| w == br#"{"nested""#).unwrap();
    let ti = idx.tokens.iter().position(|&t| t as usize == db).unwrap();
    let (close_pos, next_tok) = idx.skip_container_span(ti).expect("closes");
    assert_eq!(
        (raw[close_pos], raw[idx.tokens[next_tok] as usize]),
        (b'}', b',')
    );
}
fn sample_json_and_ctrl() -> (Vec<u8>, Vec<u8>) {
    let mut sample = Vec::new();
    for i in 0..8usize {
        sample.extend_from_slice(format!("{{\"id\":{i},\"text\":\"esc \\\" \\\\\\\\ {i} café\",\"arr\":[1,2,{{\"k\":{i}}},true,null]}},").as_bytes());
    }
    let mut with_ctrl = sample.clone();
    with_ctrl[15] = 0x07;
    (sample, with_ctrl)
}
fn assert_all_scan_modes(slice: &[u8]) {
    let (mut sc_full, mut light, mut light_only) = (
        CompactIndex::new(),
        CompactIndex::new(),
        CompactIndex::new(),
    );
    scan_compact_scalar_into(slice, &mut sc_full);
    scan_compact_into(slice, &mut light);
    scan_compact_light_into(slice, &mut light_only);
    fn lv(c: &CompactIndex) -> (&[u32], &[u64], &[u64], &[u64]) {
        (
            &c.tokens,
            &c.quote_words,
            &c.string_backslashes,
            &c.ctrl_words,
        )
    }
    assert_eq!(light, sc_full);
    assert_eq!(lv(&light_only), lv(&sc_full));
    assert!(light_only.open_braces.is_empty() && light_only.close_braces.is_empty());
    let (mut bm_sc, mut bm_disp) = (CompactBitmasks::new(), CompactBitmasks::new());
    scan_bitmasks_scalar_into(slice, &mut bm_sc);
    scan_bitmasks_into(slice, &mut bm_disp);
    assert_eq!(bm_disp, bm_sc);
    let (mut rebuilt, mut cur) = (Vec::new(), bm_disp.first_token());
    while let Some(pos) = cur {
        rebuilt.push(pos as u32);
        cur = bm_disp.next_token_after(pos);
    }
    assert_eq!(rebuilt, sc_full.tokens);
    fn tm(c: &CompactIndex) -> (&[u32], bool, bool, bool, usize) {
        (
            &c.tokens,
            c.has_backslash,
            c.has_ctrl_error,
            c.end_in_string,
            c.len,
        )
    }
    let check_tok = |tok: &CompactIndex| {
        assert_eq!(tm(tok), tm(&sc_full));
        assert_eq!(
            unsafe { *tok.tokens.as_ptr().add(tok.tokens.len()) },
            slice.len() as u32
        );
    };
    for scalar in [true, false] {
        let mut tok = CompactIndex::new();
        if scalar {
            scan_tokens_only_scalar_into(slice, &mut tok);
        } else {
            scan_tokens_only_into(slice, &mut tok);
        }
        check_tok(&tok);
    }
    let (mut slim_sc, mut sd) = (SlimBitmasks::new(), SlimBitmasks::new());
    scan_slim_bitmasks_scalar_into(slice, &mut slim_sc);
    scan_slim_bitmasks_into(slice, &mut sd);
    assert_eq!((&sd, sd.blocks.len()), (&slim_sc, bm_sc.tokens_words.len()));
    for (wi, b) in sd.blocks.iter().enumerate() {
        assert_eq!(
            (b.tokens, b.open, b.close),
            (
                bm_sc.tokens_words[wi],
                bm_sc.open_braces[wi],
                bm_sc.close_braces[wi]
            )
        );
    }
    assert_eq!(
        (sd.has_backslash, sd.has_ctrl_error, sd.end_in_string),
        (
            bm_sc.has_backslash,
            bm_sc.has_ctrl_error,
            bm_sc.end_in_string
        )
    );
    for &p32 in &sc_full.tokens {
        let p = p32 as usize;
        if matches!(slice[p], b'{' | b'[') {
            assert_eq!(sd.matching_close_byte(p), bm_sc.matching_close_byte(p));
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    unsafe {
        let scalar_idx = scan_scalar(slice);
        macro_rules! check_backend {
            ($run:ident $(::<$($c:tt),+>)?, $check_st:expr, $check_full:expr) => {{
                let (mut l, mut b, mut t, mut s) = (CompactIndex::new(), CompactBitmasks::new(), CompactIndex::new(), SlimBitmasks::new());
                if $check_st {
                    let mut st = None;
                    $run $(::<$($c),+>)?(slice, StructuralSink::new(&mut st, slice.len()));
                    assert_eq!(first_difference(&scalar_idx, st.as_ref().unwrap()), None);
                }
                if $check_full {
                    let mut c = CompactIndex::new();
                    $run $(::<$($c),+>)?(slice, CompactSink::<true, true>::new(&mut c, slice.len()));
                    assert_eq!(c, sc_full);
                }
                $run $(::<$($c),+>)?(slice, CompactSink::<true, false>::new(&mut l, slice.len()));
                $run $(::<$($c),+>)?(slice, BitmasksSink::new(&mut b, slice.len()));
                $run $(::<$($c),+>)?(slice, CompactSink::<false, false>::new(&mut t, slice.len()));
                $run $(::<$($c),+>)?(slice, SlimSink::new(&mut s, slice.len()));
                assert_eq!((&l.tokens, l.open_braces.is_empty(), &b, &s), (&sc_full.tokens, true, &bm_sc, &slim_sc));
                check_tok(&t);
            }};
        }
        if has_avx2_pclmulqdq() {
            use avx2::scan_sink as avx2_sink;
            check_backend!(avx2_sink, false, false);
        }
        if has_sse42() {
            use sse42::scan_sink_mode as sse42_mode;
            check_backend!(sse42_mode::<false, _>, true, true);
            if crate::detect::pclmulqdq() {
                check_backend!(sse42_mode::<true, _>, true, true);
            }
        }
    }
}
#[test]
fn scan_modes_agree_across_backends_and_lengths() {
    #[rustfmt::skip]
    const LENS: &[usize] = &[0, 1, 2, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257];
    let (sample, with_ctrl) = sample_json_and_ctrl();
    for data in [&sample, &with_ctrl] {
        for &len in LENS {
            assert_all_scan_modes(&data[..len]);
        }
        assert_all_scan_modes(data);
    }
}
#[cfg(feature = "std")]
#[test]
#[ignore = "a measurement, not a check"]
fn throughput_probe() {
    const CAP: usize = 4 << 20;
    let (mut input, mut rng) = (Vec::with_capacity(CAP), Rng::new(0x007E_375E_ED5E_ED05));
    while input.len() < CAP - 64 {
        input.extend_from_slice(
            [&b"{"[..], b"\"", b"key", b":", b","]
                .get(rng.below(8))
                .copied()
                .unwrap_or(b"value"),
        );
    }
    let mb = input.len() as f64 / (1024.0 * 1024.0);
    let measure = |name: &str, f: &dyn Fn(&[u8]) -> usize| {
        let (mut rounds, mut sink, start) = (0u64, 0usize, std::time::Instant::now());
        while start.elapsed().as_secs_f64() < 0.5 {
            sink ^= f(&input);
            rounds += 1;
        }
        std::eprintln!(
            "  {name:14} {:8.1} MB/s  ({rounds}x, sink {sink})",
            mb * rounds as f64 / start.elapsed().as_secs_f64()
        );
    };
    measure("scan_scalar", &|b| scan_scalar(b).structural.count_ones());
    measure("scan_swar", &|b| scan_swar(b).structural.count_ones());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_pclmulqdq() {
        measure("scan_avx2", &|b| {
            unsafe { avx2::scan_avx2(b) }.structural.count_ones()
        });
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx512_json() {
        measure("scan_avx512", &|b| {
            unsafe { avx512::scan_avx512(b) }.structural.count_ones()
        });
    }
}
