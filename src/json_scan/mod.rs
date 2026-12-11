// SPDX-License-Identifier: Apache-2.0

//! Structural JSON scanner: stage 1 of a two-stage parser.
//!
//! It answers one question about a byte slice and nothing else — **which bytes
//! are structural, and which are string delimiters** — as one bit per byte for
//! each. A stage-2 parser walks those two bitsets and never looks at the
//! document again. Nothing in this module interprets JSON syntax, parses a
//! value, or allocates anything except the two bitsets.
//!
//! | bit | set when |
//! |-----|----------|
//! | `structural` | the byte is `{ } [ ] : ,` or whitespace **and** is not inside a string, **or** it is a quote that opens or closes a string |
//! | `quote` | the byte is a quote that opens or closes a string |
//!
//! ## The predicate
//!
//! For byte `b` at offset `i`, with `in_string` the state *before* `b`:
//!
//! ```text
//! escaped(i)    = (the run of backslashes ending at i-1 has odd length)
//! boundary(i)   = b is '"' and not escaped(i)
//! structural(i) = boundary(i) or (b is ws or punctuation and not in_string)
//! quote(i)      = boundary(i)
//! ```
//!
//! and the state advances by `in_string ^= boundary(i)` plus the backslash-run
//! bookkeeping. [`scan_scalar`] is that, one byte at a time, in the clearest
//! form there is. [`scan_swar`] and `scan_avx2` are faster spellings of the
//! same predicate over 64-byte blocks, and `tests` holds all three — plus an
//! oracle transcribed from RFC 8259 without looking at any of them — against
//! each other on a corpus chosen to break each of the ways this can go wrong.
//!
//! The escaped quote is the reason the module exists. The quote that delimits a
//! string and the quote a `\` makes literal are the same byte, and only the run
//! of backslashes in front of them tells them apart. Note also that an
//! unescaped quote outside a string still *opens* one, so the state is a
//! toggle and not a flag: a lone `"` at offset 0 sets both bits.
//!
//! ## Why a union of rectangles and not one shuffle pair
//!
//! The `pshufb` classification trick — one 16-byte table per nibble, ANDed —
//! selects exactly `{b : b & 0x0F ∈ L, b >> 4 ∈ H}`, which is one rectangle of
//! the high-nibble × low-nibble grid. One AND per plane instead of a chain, but
//! **for this byte set no single rectangle is the structural set**: `,` (0x2C)
//! and `:` (0x3A) are both structural, so one rectangle holding both must light
//! low nibbles `C` and `A` and select rows 2 and 3 — and row 2 then drags in
//! `0x2A` (`#`), which is content. The two bits cannot be a 4-class code
//! either: that is the same obstruction from the other side, since row 2's
//! other members `"` and `0x2A` would have to come out as their own codes out
//! of an AND.
//!
//! A *union* of rectangles has no such problem, so this uses six: the five
//! structural groups and the quote on its own. Each is a byte set this module
//! can name, generate from a nibble mask, and test exhaustively, which a single
//! fused pair is not. Still one pass, still six `pshufb` pairs.
//!
//! ## Bytes >= 0x80
//!
//! No rectangle lights a row above `7`, so UTF-8 lead and continuation bytes
//! are OTHER by construction. That is not a runtime check — it is a property of
//! the tables, and `tests::hi_nibble_rows_above_7_are_inert` is what pins it.
//! It is also the answer to the `pshufb` high-bit rule: the instruction zeroes
//! any lane whose index has bit 7 set, which is what keeps a hand-rolled
//! nibble table in bounds when a byte's high nibble is `8`.
//!
//! ## The class codes are compared, never masked
//!
//! [`CLASS_BACKSLASH`] is `0b11`. Every use of a code in this module is an
//! equality test, and a single `class & CLASS_STRUCTURAL` would classify every
//! backslash in the document as structural *and* as a quote, which turns a lone
//! `\` into a string delimiter.
//! `tests::class_codes_are_compared_not_masked` is what keeps that true.
//!
//! ## Dispatch
//!
//! [`scan`] checks AVX2 and PCLMULQDQ at runtime and calls the vector path;
//! everything else lands in [`scan_scalar`]. The check is [`crate::detect`]'s
//! -- the crate's own CPUID and XGETBV read, shared by every caller and by
//! both configurations of the crate, so a `std` build and a `no_std` build
//! reach the same kernel on the same machine -- and
//! `tests::cpuid_detection_matches_the_std_macro` holds it to the standard
//! library's answer. All `unsafe` is confined to the `#[target_feature]`
//! functions in the private `avx2` module, each of which documents the
//! check that guards it.

use alloc::vec::Vec;

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
pub(crate) mod avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
mod sse42;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
pub use avx2::scan_avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use avx512::scan_avx512;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use neon::scan_neon;
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
pub use sse42::scan_sse42;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use wasm::scan_wasm;

#[cfg(test)]
mod tests;

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

/// A byte that carries no meaning for the grammar.
pub const CLASS_OTHER: u8 = 0;
/// `{ } [ ] : ,` or one of the four JSON whitespace bytes.
pub const CLASS_STRUCTURAL: u8 = 1;
/// `"`.
pub const CLASS_QUOTE: u8 = 2;
/// `\`, as `0b11`.
///
/// Two bits have no room for a fifth class, and the backslash is the one that
/// does not fit: it is neither plane, and it is needed per byte to resolve the
/// escape parity. [`Classified16::code`] carries all four together so a caller
/// reads one number instead of three masks. **Nothing may read it as bit
/// flags** — see the module header.
pub const CLASS_BACKSLASH: u8 = 3;

/// The 256-entry lookup the scalar paths classify through.
///
/// Every use of a code is equality. See [`CLASS_BACKSLASH`] for why a mask is
/// not an option here.
pub const CLASS_TABLE: [u8; 256] = build_class_table();

/// The classification code for one byte.
#[must_use]
pub const fn class_of(b: u8) -> u8 {
    match b {
        b' ' | b'\t' | b'\n' | b'\r' => CLASS_STRUCTURAL,
        b'{' | b'}' | b'[' | b']' | b':' | b',' => CLASS_STRUCTURAL,
        b'"' => CLASS_QUOTE,
        b'\\' => CLASS_BACKSLASH,
        _ => CLASS_OTHER,
    }
}

/// Whether `b` is one of RFC 8259's four whitespace bytes.
#[must_use]
pub const fn is_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

const fn build_class_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = class_of(i as u8);
        i += 1;
    }
    table
}

/// One 16-byte window, classified three ways at once.
///
/// The packed code exists because two bits cannot carry five classes; the
/// whitespace and backslash planes come beside it because those are the two
/// the code cannot distinguish.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Classified16 {
    /// Two bits per byte, byte `i` at bits `2i..2i+2`: [`CLASS_OTHER`],
    /// [`CLASS_STRUCTURAL`], [`CLASS_QUOTE`] or [`CLASS_BACKSLASH`].
    pub code: u32,
    /// Bit `i` set when byte `i` is whitespace.
    pub whitespace: u16,
    /// Bit `i` set when byte `i` is a backslash.
    pub backslash: u16,
}

/// Classify 16 bytes, two bits per byte.
///
/// The portable reference for the vector path; `tests` compares the two window
/// by window over all 256 byte values at all 16 offsets.
#[must_use]
pub fn classify16(bytes: &[u8; 16]) -> Classified16 {
    let mut out = Classified16::default();
    for (i, &b) in bytes.iter().enumerate() {
        // Matched, never masked: a backslash packs as 0b11, whose low two
        // bits would read as "structural and quote" to any bitwise test.
        let packed = match CLASS_TABLE[b as usize] {
            CLASS_BACKSLASH => u32::from(CLASS_BACKSLASH),
            CLASS_QUOTE => u32::from(CLASS_QUOTE),
            CLASS_STRUCTURAL => u32::from(CLASS_STRUCTURAL),
            _ => 0,
        };
        out.code |= packed << (2 * i);
        if is_whitespace(b) {
            out.whitespace |= 1 << i;
        }
        if b == b'\\' {
            out.backslash |= 1 << i;
        }
    }
    out
}

// --- the pshufb rectangles -------------------------------------------------

// The rectangles are the vector path's tables: the AVX2 module reads them,
// and the tests read them to pin what each one selects. A target with no
// vector path has no use for them, and code nobody calls is an error under
// the gate's `-D warnings` -- which is how a tree that only ever ran on
// x86_64 stopped at the first warning of an arm64 build.

/// Build the (low-table, high-table) pair for one rectangle of the
/// high-nibble × low-nibble grid, from a bitmask of nibbles for each.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
const fn rect(lo_set: u16, hi_set: u16) -> ([u8; 16], [u8; 16]) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    let mut i = 0usize;
    while i < 16 {
        lo[i] = if (lo_set >> i) & 1 == 1 { 0xFF } else { 0x00 };
        hi[i] = if (hi_set >> i) & 1 == 1 { 0xFF } else { 0x00 };
        i += 1;
    }
    (lo, hi)
}

/// `0x20`, the space.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
pub(crate) const RECT_SPACE: ([u8; 16], [u8; 16]) = rect(1 << 0x0, 1 << 0x2);
/// `0x09 0x0A 0x0D` — tab, line feed, carriage return.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
pub(crate) const RECT_CTRL_WS: ([u8; 16], [u8; 16]) =
    rect((1 << 0x9) | (1 << 0xA) | (1 << 0xD), 1 << 0x0);
/// `0x2C`, the comma.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
pub(crate) const RECT_COMMA: ([u8; 16], [u8; 16]) = rect(1 << 0xC, 1 << 0x2);
/// `0x3A`, the colon.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
pub(crate) const RECT_COLON: ([u8; 16], [u8; 16]) = rect(1 << 0xA, 1 << 0x3);
/// `0x5B 0x5D 0x7B 0x7D` — `[ ] { }`.
///
/// The bracket set is why the union exists: `0x5B` and `0x7B` differ in their
/// *high* nibble, so one rectangle holding both spans two rows, and row 5 then
/// admits `0x5C` (the backslash) unless row 5 is only lit on low nibbles `B`
/// and `D`. The low-table half is what pins that down.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
pub(crate) const RECT_BRACKET: ([u8; 16], [u8; 16]) =
    rect((1 << 0xB) | (1 << 0xD), (1 << 0x5) | (1 << 0x7));
/// `0x22`, the quote.
#[cfg(any(
    all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ),
    test
))]
pub(crate) const RECT_QUOTE: ([u8; 16], [u8; 16]) = rect(1 << 0x2, 1 << 0x2);

/// Every rectangle with the byte values it is required to select.
///
/// `tests::each_rectangle_selects_exactly_the_bytes_it_documents` and
/// `tests::the_planes_reconstruct_the_class_table` read this table, so a
/// rectangle edited without its row here fails on the class plane rather than
/// silently drifting.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) const RECTANGLES: [(&str, ([u8; 16], [u8; 16]), &[u8]); 6] = [
    ("space", RECT_SPACE, &[0x20]),
    ("ctrl-ws", RECT_CTRL_WS, &[0x09, 0x0A, 0x0D]),
    ("comma", RECT_COMMA, &[0x2C]),
    ("colon", RECT_COLON, &[0x3A]),
    ("bracket", RECT_BRACKET, &[0x5B, 0x5D, 0x7B, 0x7D]),
    ("quote", RECT_QUOTE, &[0x22]),
];

/// The 256 bytes one (low-table, high-table) pair selects, computed the way
/// `pshufb` computes it: `low[b & 0x0F] & high[b >> 4]`.
///
/// The high-nibble index is `b >> 4`, at most 15 for every `u8`. That bound is
/// why the tables have no row above `7`, and why bytes `>= 0x80` are safe here
/// at all.
#[must_use]
pub const fn rect_bytes((lo, hi): ([u8; 16], [u8; 16])) -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let byte = b as u8;
        out[b] = lo[(byte & 0x0F) as usize] & hi[(byte >> 4) as usize];
        b += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// A dense bit set over a known byte range: bit `i` of word `i / 64` describes
/// byte `i`.
///
/// **The word layout is the input's, not a re-packing.** A 64-byte block of
/// input is one word of output, so the block loops never shift between the two
/// and `set_word` writes straight into place. Bits past [`BitSet::len`] are
/// zero, which `tests::lengths_around_the_block_size` pins.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
    len: usize,
    any: bool,
}

impl BitSet {
    /// An all-zero set over `len` bytes.
    #[must_use]
    pub fn with_len(len: usize) -> Self {
        Self {
            words: alloc::vec![0u64; len.div_ceil(64)],
            len,
            any: false,
        }
    }

    /// The number of bytes this set describes.
    ///
    /// This is the *range*, not the population: a set over 100 bytes with
    /// nothing in it has `len() == 100` and `is_empty() == true`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no byte is in the set.
    ///
    /// "Empty" means no bits set, as for any other collection — *not*
    /// "describes no bytes", which is [`BitSet::len`] being zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.any
    }

    /// Whether byte `i` is in the set. `false` past the end, and `false` for
    /// `usize::MAX` without overflowing on the division.
    #[must_use]
    pub fn contains(&self, i: usize) -> bool {
        if i >= self.len {
            return false;
        }
        self.words[i / 64] & (1u64 << (i % 64)) != 0
    }

    /// How many bytes are in the set.
    #[must_use]
    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The backing words, low word first.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The byte positions in the set, ascending.
    pub fn iter_set(&self) -> BitSetIter<'_> {
        let mut iter = BitSetIter {
            words: &self.words,
            word_idx: 0,
            current: 0,
        };
        if let Some(&first) = iter.words.first() {
            iter.current = first;
        }
        iter
    }

    fn set(&mut self, i: usize) {
        self.words[i / 64] |= 1u64 << (i % 64);
        self.any = true;
    }

    /// Store a whole 64-byte word. Word `k` covers exactly bytes
    /// `64k..64k + 64`, so the block loops need no shifting.
    fn set_word(&mut self, word: usize, w: u64) {
        self.words[word] = w;
        self.any |= w != 0;
    }
}

/// Fast bitset iterator using `trailing_zeros` and `w & (w - 1)` (`tzcnt`/`blsr`).
pub struct BitSetIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current: u64,
}

impl Iterator for BitSetIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current = self.words[self.word_idx];
        }
        let tz = self.current.trailing_zeros() as usize;
        self.current &= self.current.wrapping_sub(1);
        Some(self.word_idx * 64 + tz)
    }
}

/// The stage-1 output: where the structural bytes are, where the string
/// delimiters are, and whether the input ended inside a string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralIndex {
    /// Structural bytes, delimiters included.
    pub structural: BitSet,
    /// The quotes that open and close strings, and only those — an escaped
    /// quote is neither a delimiter nor structural.
    pub quote: BitSet,
    /// The length of the scanned input.
    pub len: usize,
    /// Whether a string was still open at the end of the input. Stage 2 reads
    /// this as a truncated document rather than reaching a terminal.
    pub end_in_string: bool,
}

impl StructuralIndex {
    /// The structural byte positions, ascending.
    pub fn structural_positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.structural.iter_set()
    }

    /// The string-delimiter positions, ascending.
    pub fn quote_positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.quote.iter_set()
    }
}

// ---------------------------------------------------------------------------
// The block algebra
// ---------------------------------------------------------------------------

/// The state that crosses a 64-byte block boundary.
///
/// "Process 64 bytes independently" is false and these three bits are the
/// reason: a quote's meaning depends on a backslash run that can start in one
/// block and end in another, and the string flag can be set by a quote in the
/// last byte of a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Carry {
    /// The input was inside a string when this block starts.
    pub in_string: bool,
    /// The last byte of the previous block was a backslash, so a run is open.
    pub run: bool,
    /// That open run's length so far is odd.
    pub parity: bool,
}

/// The whole 64-byte predicate, in masks.
///
/// `structural_raw` is the structural plane (`ws | punctuation`), `quote` the
/// quote plane, `backslash` the backslash plane — one bit per byte, bit `i`
/// being byte `i`. The return is one word of structural output and one of
/// delimiters.
///
/// `prefix` supplies the inclusive prefix-XOR. The vector path passes a
/// carry-less multiply and [`scan_swar`] passes [`prefix_xor`]. It is a
/// parameter rather than a `cfg` so both spellings are monomorphised into the
/// identical algebra and the tests can run the same code around either.
///
/// ## Escape parity
///
/// `odd` ends up with bit `i` set exactly when byte `i` is a backslash and the
/// run ending at `i` has odd length. A quote at `i+1` is then escaped exactly
/// when `odd` is set at `i` — no lookahead, and no need to know where the run
/// ends, which is the property that makes a block-at-a-time scanner possible at
/// all.
///
/// The recurrence is `odd[i] = start[i] | (b[i] & b[i-1] & odd[i-2])`: a run's
/// odd/even alternates with distance from its start, so a position two back is
/// what decides this one. A stride-2 chain is not a global prefix-XOR and
/// cannot be done with one of those, so it is unrolled by doubling instead —
/// each step extends the runs reachable through a gate twice as long, and five
/// steps cover every even distance from 0 to 62, which is every one a 64-byte
/// block has.
const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;

/// Compute `(toggle, in_string, str_body)` for one 64-byte block and advance `carry`.
///
/// Uses the `backslash == 0` short-circuit and the 4-instruction `ODD_BITS`
/// subtraction parity trick from simdjson's `json_escape_scanner`.
#[inline(always)]
pub(crate) fn compact_string_masks<F>(
    quote: u64,
    backslash: u64,
    carry: &mut Carry,
    prefix: F,
) -> (u64, u64, u64)
where
    F: Fn(u64) -> u64,
{
    let first_is_escaped = u64::from(carry.run && carry.parity);
    let escaped = if backslash == 0 {
        carry.run = false;
        carry.parity = false;
        first_is_escaped & quote
    } else {
        let potential_escape = backslash & !first_is_escaped;
        let maybe_escaped_and_odd = (potential_escape << 1) | ODD_BITS;
        let escape_and_terminal = maybe_escaped_and_odd.wrapping_sub(potential_escape) ^ ODD_BITS;
        let escaped_all = escape_and_terminal ^ (backslash | first_is_escaped);
        let escape = escape_and_terminal & backslash;
        carry.run = (backslash >> 63) == 1;
        carry.parity = (escape >> 63) == 1;
        escaped_all & quote
    };

    let toggle = quote & !escaped;
    let in_string = prefix(toggle) ^ 0u64.wrapping_sub(u64::from(carry.in_string));
    carry.in_string = (in_string >> 63) == 1;
    // Bytes strictly inside `"..."`, excluding both opening and closing quotes.
    let str_body = in_string & !toggle;
    (toggle, in_string, str_body)
}

#[inline]
pub(crate) fn block_with<F>(
    structural_raw: u64,
    quote: u64,
    backslash: u64,
    carry: &mut Carry,
    prefix: F,
) -> (u64, u64)
where
    F: Fn(u64) -> u64,
{
    let (toggle, in_string, _) = compact_string_masks(quote, backslash, carry, prefix);
    let structural = (structural_raw & !in_string) | toggle;
    (structural, toggle)
}

/// Inclusive prefix-XOR: bit `i` of the result is the XOR of bits `0..=i`.
///
/// The carry-less multiply in `avx2` computes the same function in one
/// instruction. This is the portable spelling, and
/// `tests::clmul_prefix_xor_agrees_with_the_shift_chain` holds the two to each
/// other word for word — a carry-less multiply with the wrong operand, or
/// reading the wrong half of its result, is otherwise a silent
/// one-bit-per-block corruption.
#[must_use]
pub fn prefix_xor(x: u64) -> u64 {
    let mut x = x;
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x ^= x << 32;
    x
}

// ---------------------------------------------------------------------------
// Scanning
// ---------------------------------------------------------------------------

/// Collects output words and carries the boundary state between blocks.
///
/// One builder serves all three paths: the scalar paths call [`Builder::step`]
/// per byte and the block paths call [`Builder::push_word`]. Nothing here is
/// cleared between calls, so a `Builder` is single-use — which is also what
/// `tests::the_scan_agrees_with_itself_across_repetition` would catch.
pub(crate) struct Builder {
    structural: BitSet,
    quote: BitSet,
    carry: Carry,
    next_word: usize,
}

impl Builder {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            structural: BitSet::with_len(len),
            quote: BitSet::with_len(len),
            carry: Carry::default(),
            next_word: 0,
        }
    }

    /// Store one 64-byte block of output. Word `k` is exactly the byte range
    /// `64k..64k + 64`, so no shifting is involved.
    pub(crate) fn push_word(&mut self, structural: u64, quote: u64) {
        self.structural.set_word(self.next_word, structural);
        self.quote.set_word(self.next_word, quote);
        self.next_word += 1;
    }

    /// The predicate for one byte, in the clearest form there is.
    ///
    /// This is [`scan_scalar`]'s body and the tail of every other path, for
    /// the bytes past the last whole block.
    pub(crate) fn step(&mut self, at: usize, b: u8) {
        let escaped = self.carry.run && self.carry.parity;
        let class = CLASS_TABLE[b as usize];
        let boundary = class == CLASS_QUOTE && !escaped;
        let structural = boundary || (class == CLASS_STRUCTURAL && !self.carry.in_string);

        if class == CLASS_BACKSLASH {
            self.carry.run = true;
            self.carry.parity = !self.carry.parity;
        } else {
            self.carry.run = false;
            self.carry.parity = false;
        }
        if boundary {
            self.carry.in_string = !self.carry.in_string;
        }

        if structural {
            self.structural.set(at);
        }
        if boundary {
            self.quote.set(at);
        }
    }

    pub(crate) fn finish(self) -> StructuralIndex {
        let len = self.structural.len;
        StructuralIndex {
            structural: self.structural,
            quote: self.quote,
            len,
            end_in_string: self.carry.in_string,
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Whether this CPU can run the AVX2 path.
///
/// The answer comes from [`crate::detect`], the hand-written CPUID/XGETBV
/// read: `is_x86_feature_detected!` lives in `std`, and this crate is
/// `no_std` + `alloc`, and a build that dispatched on one answer and a build
/// that dispatched on the other would not be comparable. The probe is tested
/// against the standard library's answer rather than trusted.
#[must_use]
pub fn has_avx2() -> bool {
    crate::detect::avx2()
}

/// Whether this CPU can run the block path: AVX2 *and* PCLMULQDQ, the latter
/// because the string state is carried across blocks by a carry-less multiply.
#[must_use]
pub fn has_avx2_pclmulqdq() -> bool {
    crate::detect::avx2() && crate::detect::pclmulqdq()
}

/// Whether this CPU can run the AVX-512 JSON path (AVX512VBMI2 + BW + VL + PCLMULQDQ).
#[must_use]
pub fn has_avx512_json() -> bool {
    crate::detect::avx512_json()
}

/// Whether this CPU can run the SSE4.2 JSON path (`ssse3` + `sse4.1` + `sse4.2`).
#[must_use]
pub fn has_sse42() -> bool {
    crate::detect::sse42_json()
}

/// Scan `bytes` with the best implementation this CPU admits to.
///
/// Prefers AVX-512 VBMI2, then AVX2+PCLMULQDQ, then SSE4.2, NEON, WASM `simd128`, or [`scan_scalar`].
#[must_use]
pub fn scan(bytes: &[u8]) -> StructuralIndex {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx512_json() {
            // SAFETY: `has_avx512_json` established AVX512F/BW/VL/VBMI2 + PCLMULQDQ.
            return unsafe { avx512::scan_avx512(bytes) };
        }
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` just reported both features, which is
            // the precondition of `scan_avx2`; see its documentation.
            return unsafe { avx2::scan_avx2(bytes) };
        }
        if has_sse42() {
            // SAFETY: `has_sse42` verified SSSE3/SSE4.1/SSE4.2.
            return unsafe { sse42::scan_sse42(bytes) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return neon::scan_neon(bytes);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::scan_wasm(bytes);
    }
    #[allow(unreachable_code)]
    scan_scalar(bytes)
}

// ---------------------------------------------------------------------------
// CompactIndex: reusable pseudo-structural u32 index + O(1) bitmasks
// ---------------------------------------------------------------------------

/// Reusable Stage-1 compact structural index.
///
/// Unlike [`StructuralIndex`], this omits whitespace and closing quotes from
/// `tokens` (`Vec<u32>`) and preserves 64-byte bitmasks for quotes, in-string
/// backslashes, C0 control characters, and brace positions so Stage 2 and
/// On-Demand can jump over clean strings and unvisited subtrees without
/// byte-by-byte re-scanning.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactIndex {
    /// Pseudo-structural byte offsets: `{ } [ ] : ,`, opening `"`, and scalar starts.
    pub tokens: Vec<u32>,
    /// Byte offsets of backslashes strictly inside string bodies, terminated by `u32::MAX`.
    pub bs_positions: Vec<u32>,
    /// 1 bit per byte for unescaped delimiter quotes (`toggle`).
    pub quote_words: Vec<u64>,
    /// 1 bit per byte for backslashes strictly inside strings.
    pub string_backslashes: Vec<u64>,
    /// 1 bit per byte for raw bytes `<= 0x1F` strictly inside strings.
    pub ctrl_words: Vec<u64>,
    /// 1 bit per byte for `{` or `[` outside strings.
    pub open_braces: Vec<u64>,
    /// 1 bit per byte for `}` or `]` outside strings.
    pub close_braces: Vec<u64>,
    /// True if any byte `<= 0x1F` appeared strictly inside a string.
    pub has_ctrl_error: bool,
    /// True if any backslash appeared strictly inside a string.
    pub has_backslash: bool,
    /// True if any byte `>= 0x80` appeared anywhere in the input.
    pub has_non_ascii: bool,
    /// True if the input ended inside an unclosed string.
    pub end_in_string: bool,
    /// Total byte length of the scanned input.
    pub len: usize,
}

impl CompactIndex {
    /// Create an empty `CompactIndex`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a `CompactIndex` sized for `bytes_len` input bytes.
    #[must_use]
    pub fn with_capacity(bytes_len: usize) -> Self {
        let words = bytes_len.div_ceil(64);
        Self {
            tokens: Vec::with_capacity(bytes_len.saturating_add(66)),
            bs_positions: Vec::new(),
            quote_words: Vec::with_capacity(words),
            string_backslashes: Vec::with_capacity(words),
            ctrl_words: Vec::with_capacity(words),
            open_braces: Vec::with_capacity(words),
            close_braces: Vec::with_capacity(words),
            has_ctrl_error: false,
            has_backslash: false,
            has_non_ascii: false,
            end_in_string: false,
            len: 0,
        }
    }

    /// Reset lengths and flags while preserving heap capacities for reuse.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.bs_positions.clear();
        self.quote_words.clear();
        self.string_backslashes.clear();
        self.ctrl_words.clear();
        self.open_braces.clear();
        self.close_braces.clear();
        self.has_ctrl_error = false;
        self.has_backslash = false;
        self.has_non_ascii = false;
        self.end_in_string = false;
        self.len = 0;
    }

    #[inline]
    pub(crate) fn reset_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        let words = len.div_ceil(64);
        self.quote_words.reserve(words);
        self.string_backslashes.reserve(words);
        self.ctrl_words.reserve(words);
        self.open_braces.reserve(words);
        self.close_braces.reserve(words);
    }

    #[inline]
    pub(crate) fn reset_light_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        let words = len.div_ceil(64);
        self.quote_words.reserve(words);
        self.string_backslashes.reserve(words);
        self.ctrl_words.reserve(words);
    }

    #[inline]
    pub(crate) fn reset_tokens_only_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        self.tokens.reserve(len.saturating_add(66));
    }

    /// Record backslash byte offsets strictly inside string bodies from `mask`.
    #[cold]
    #[inline(never)]
    pub(crate) fn push_bs_positions(&mut self, base: u32, mut mask: u64) {
        while mask != 0 {
            let tz = mask.trailing_zeros();
            self.bs_positions.push(base + tz);
            mask &= mask.wrapping_sub(1);
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn reserve_bs_positions(&mut self, extra: usize) {
        self.bs_positions.reserve(extra);
    }

    /// Append the `u32::MAX` sentinel terminating `bs_positions`.
    #[inline(always)]
    pub(crate) fn finish_bs_sentinel(&mut self) {
        self.bs_positions.push(u32::MAX);
    }

    /// Write `len as u32` into two sentinel slots immediately after `tokens[..len]`.
    #[inline]
    pub(crate) fn write_token_sentinel(&mut self, sentinel: u32) {
        let n = self.tokens.len();
        if self.tokens.capacity().saturating_sub(n) < 2 {
            self.tokens.reserve(2);
        }
        // SAFETY: `capacity() >= n + 2`, so slots `n` and `n + 1` are within allocated spare capacity.
        unsafe {
            let p = self.tokens.as_mut_ptr().add(n);
            p.write(sentinel);
            p.add(1).write(sentinel);
        }
    }

    #[inline(always)]
    pub(crate) fn push_word_masks(
        &mut self,
        quote: u64,
        str_bs: u64,
        ctrl: u64,
        open_b: u64,
        close_b: u64,
    ) {
        self.quote_words.push(quote);
        self.string_backslashes.push(str_bs);
        self.ctrl_words.push(ctrl);
        self.open_braces.push(open_b);
        self.close_braces.push(close_b);
        self.has_backslash |= str_bs != 0;
        self.has_ctrl_error |= ctrl != 0;
    }

    #[inline(always)]
    pub(crate) fn push_light_word_masks(&mut self, quote: u64, str_bs: u64, ctrl: u64) {
        self.quote_words.push(quote);
        self.string_backslashes.push(str_bs);
        self.ctrl_words.push(ctrl);
        self.has_backslash |= str_bs != 0;
        self.has_ctrl_error |= ctrl != 0;
    }

    /// Return the byte offset of the next delimiter quote strictly after `open`.
    #[inline]
    #[must_use]
    pub fn next_quote_after(&self, open: usize) -> Option<usize> {
        next_set_in_words(&self.quote_words, self.len, open.saturating_add(1))
    }

    /// True if any word in `[start, end)` has a bit set in `words`.
    #[inline]
    fn words_any_in_range(words: &[u64], start: usize, end: usize) -> bool {
        let end = end.min(words.len().saturating_mul(64));
        if start >= end || words.is_empty() {
            return false;
        }
        let first_w = start / 64;
        let last_w = (end - 1) / 64;
        let lo_mask = !0u64 << (start % 64);
        let hi_mask = !0u64 >> (63 - ((end - 1) % 64));
        if first_w == last_w {
            return (words[first_w] & lo_mask & hi_mask) != 0;
        }
        if (words[first_w] & lo_mask) != 0 {
            return true;
        }
        for &w in &words[first_w + 1..last_w] {
            if w != 0 {
                return true;
            }
        }
        (words[last_w] & hi_mask) != 0
    }

    /// True if any backslash appears inside `[start, end)` of a string body.
    #[inline]
    #[must_use]
    pub fn span_has_backslash(&self, start: usize, end: usize) -> bool {
        if !self.has_backslash {
            return false;
        }
        Self::words_any_in_range(&self.string_backslashes, start, end)
    }

    /// Byte offset of the first unescaped byte `<= 0x1F` inside `[start, end)`.
    #[inline]
    #[must_use]
    pub fn span_first_ctrl(&self, start: usize, end: usize) -> Option<usize> {
        if !self.has_ctrl_error {
            return None;
        }
        first_set_in_range(&self.ctrl_words, start, end)
    }

    /// Skip the container starting at `open_tok_idx` (`{` or `[`) using the
    /// brace bitmasks and a galloping search over `tokens`.
    ///
    /// Returns `Some((close_byte_pos, next_tok_idx))` if closed, or `None` if
    /// unclosed.
    #[inline]
    #[must_use]
    pub fn skip_container_span(&self, open_tok_idx: usize) -> Option<(usize, usize)> {
        let open_pos = *self.tokens.get(open_tok_idx)? as usize;
        let cpos =
            find_matching_close_byte(&self.open_braces, &self.close_braces, self.len, open_pos)?;
        let target = cpos as u32;
        let rest = &self.tokens[open_tok_idx + 1..];
        let mut step = 1usize;
        let mut lo = 0usize;
        while step < rest.len() && rest[step] <= target {
            lo = step;
            step = step.saturating_mul(2);
        }
        let hi = step.min(rest.len());
        let rel = lo + rest[lo..hi].partition_point(|&t| t <= target);
        Some((cpos, open_tok_idx + 1 + rel))
    }

    /// Skip the container starting at `open_tok_idx` and return the token index
    /// immediately following the closing brace/bracket.
    #[inline]
    #[must_use]
    pub fn skip_container_from(&self, open_tok_idx: usize, _bytes: &[u8]) -> Option<usize> {
        self.skip_container_span(open_tok_idx).map(|(_, next)| next)
    }
}

#[inline]
fn next_set_in_words(words: &[u64], total_len: usize, pos: usize) -> Option<usize> {
    if pos >= total_len {
        return None;
    }
    let mut w_idx = pos / 64;
    if w_idx >= words.len() {
        return None;
    }
    let w = words[w_idx] & (!0u64 << (pos % 64));
    if w != 0 {
        return Some(w_idx * 64 + w.trailing_zeros() as usize);
    }
    w_idx += 1;
    while w_idx < words.len() {
        let w = words[w_idx];
        if w != 0 {
            return Some(w_idx * 64 + w.trailing_zeros() as usize);
        }
        w_idx += 1;
    }
    None
}

#[inline]
fn first_set_in_range(words: &[u64], start: usize, end: usize) -> Option<usize> {
    let end = end.min(words.len().saturating_mul(64));
    if start >= end || words.is_empty() {
        return None;
    }
    let first_w = start / 64;
    let last_w = (end - 1) / 64;
    let lo_mask = !0u64 << (start % 64);
    let hi_mask = !0u64 >> (63 - ((end - 1) % 64));
    if first_w == last_w {
        let m = words[first_w] & lo_mask & hi_mask;
        return (m != 0).then(|| first_w * 64 + m.trailing_zeros() as usize);
    }
    let m0 = words[first_w] & lo_mask;
    if m0 != 0 {
        return Some(first_w * 64 + m0.trailing_zeros() as usize);
    }
    for (wi, &w) in words[first_w + 1..last_w].iter().enumerate() {
        if w != 0 {
            return Some((first_w + 1 + wi) * 64 + w.trailing_zeros() as usize);
        }
    }
    let m1 = words[last_w] & hi_mask;
    (m1 != 0).then(|| last_w * 64 + m1.trailing_zeros() as usize)
}

#[inline]
fn find_matching_close_byte(
    open_braces: &[u64],
    close_braces: &[u64],
    total_len: usize,
    open_pos: usize,
) -> Option<usize> {
    let start = open_pos.saturating_add(1);
    if start >= total_len {
        return None;
    }
    let mut w_idx = start / 64;
    let mut lo_mask = !0u64 << (start % 64);
    let mut depth: usize = 1;
    let n_words = open_braces.len().min(close_braces.len());

    while w_idx < n_words {
        let o = open_braces[w_idx] & lo_mask;
        let c = close_braces[w_idx] & lo_mask;
        lo_mask = !0u64;
        let c_cnt = c.count_ones() as usize;
        if depth > c_cnt {
            depth = depth + o.count_ones() as usize - c_cnt;
            w_idx += 1;
            continue;
        }
        let mut merged = o | c;
        while merged != 0 {
            let b = merged.trailing_zeros();
            merged &= merged.wrapping_sub(1);
            let bit = 1u64 << b;
            if (o & bit) != 0 {
                depth += 1;
            } else {
                depth -= 1;
                if depth == 0 {
                    return Some(w_idx * 64 + b as usize);
                }
            }
        }
        w_idx += 1;
    }
    None
}

/// Bitmask-only Stage-1 output with zero `Vec<u32>` token index extraction.
///
/// Designed for [`crate::ondemand::LazyOndemand`] when subtrees are heavily
/// skipped: tokens are queried on demand via `trailing_zeros` and skipped
/// subtrees pay zero index-compression work.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactBitmasks {
    /// 1 bit per pseudo-structural token start (`{ } [ ] : ,`, opening `"`, scalar start).
    pub tokens_words: Vec<u64>,
    /// 1 bit per byte for unescaped delimiter quotes (`toggle`).
    pub quote_words: Vec<u64>,
    /// 1 bit per byte for backslashes strictly inside strings.
    pub string_backslashes: Vec<u64>,
    /// 1 bit per byte for raw bytes `<= 0x1F` strictly inside strings.
    pub ctrl_words: Vec<u64>,
    /// 1 bit per byte for `{` or `[` outside strings.
    pub open_braces: Vec<u64>,
    /// 1 bit per byte for `}` or `]` outside strings.
    pub close_braces: Vec<u64>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub has_non_ascii: bool,
    pub end_in_string: bool,
    pub len: usize,
}

impl CompactBitmasks {
    /// Create an empty `CompactBitmasks`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Preallocate word vectors for `bytes_len` bytes.
    #[must_use]
    pub fn with_capacity(bytes_len: usize) -> Self {
        let words = bytes_len.div_ceil(64);
        Self {
            tokens_words: Vec::with_capacity(words),
            quote_words: Vec::with_capacity(words),
            string_backslashes: Vec::with_capacity(words),
            ctrl_words: Vec::with_capacity(words),
            open_braces: Vec::with_capacity(words),
            close_braces: Vec::with_capacity(words),
            has_ctrl_error: false,
            has_backslash: false,
            has_non_ascii: false,
            end_in_string: false,
            len: 0,
        }
    }

    /// Clear lengths and flags while keeping heap capacities.
    pub fn clear(&mut self) {
        self.tokens_words.clear();
        self.quote_words.clear();
        self.string_backslashes.clear();
        self.ctrl_words.clear();
        self.open_braces.clear();
        self.close_braces.clear();
        self.has_ctrl_error = false;
        self.has_backslash = false;
        self.has_non_ascii = false;
        self.end_in_string = false;
        self.len = 0;
    }

    #[inline]
    pub(crate) fn reset_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        let words = len.div_ceil(64);
        self.tokens_words.reserve(words);
        self.quote_words.reserve(words);
        self.string_backslashes.reserve(words);
        self.ctrl_words.reserve(words);
        self.open_braces.reserve(words);
        self.close_braces.reserve(words);
    }

    #[inline(always)]
    pub(crate) fn push_word_masks(
        &mut self,
        tokens: u64,
        quote: u64,
        str_bs: u64,
        ctrl: u64,
        open_b: u64,
        close_b: u64,
    ) {
        self.tokens_words.push(tokens);
        self.quote_words.push(quote);
        self.string_backslashes.push(str_bs);
        self.ctrl_words.push(ctrl);
        self.open_braces.push(open_b);
        self.close_braces.push(close_b);
        self.has_backslash |= str_bs != 0;
        self.has_ctrl_error |= ctrl != 0;
    }

    /// Byte offset of the first token in the document.
    #[inline]
    #[must_use]
    pub fn first_token(&self) -> Option<usize> {
        next_set_in_words(&self.tokens_words, self.len, 0)
    }

    /// Byte offset of the next token strictly after `pos`.
    #[inline]
    #[must_use]
    pub fn next_token_after(&self, pos: usize) -> Option<usize> {
        next_set_in_words(&self.tokens_words, self.len, pos.saturating_add(1))
    }

    /// Byte offset of the next delimiter quote strictly after `open`.
    #[inline]
    #[must_use]
    pub fn next_quote_after(&self, open: usize) -> Option<usize> {
        next_set_in_words(&self.quote_words, self.len, open.saturating_add(1))
    }

    /// True if any backslash appears inside `[start, end)` of a string body.
    #[inline]
    #[must_use]
    pub fn span_has_backslash(&self, start: usize, end: usize) -> bool {
        self.has_backslash && CompactIndex::words_any_in_range(&self.string_backslashes, start, end)
    }

    /// Byte offset of the first unescaped byte `<= 0x1F` inside `[start, end)`.
    #[inline]
    #[must_use]
    pub fn span_first_ctrl(&self, start: usize, end: usize) -> Option<usize> {
        if !self.has_ctrl_error {
            return None;
        }
        first_set_in_range(&self.ctrl_words, start, end)
    }

    /// Byte offset of the matching closing `}` or `]` for the container opened at `open_pos`.
    #[inline]
    #[must_use]
    pub fn matching_close_byte(&self, open_pos: usize) -> Option<usize> {
        find_matching_close_byte(&self.open_braces, &self.close_braces, self.len, open_pos)
    }
}

// ---------------------------------------------------------------------------
// SlimBitmasks: single interleaved Vec<BitBlock> (24B / 64B input)
// ---------------------------------------------------------------------------

/// Interleaved 64-byte structural bitmasks for ultra-fast lazy On-Demand traversal.
///
/// Packs `tokens`, `open`, and `close` masks for each 64-byte chunk into a
/// single cache-line-friendly 24-byte struct (50% less memory bandwidth than
/// [`CompactBitmasks`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitBlock {
    pub tokens: u64,
    pub open: u64,
    pub close: u64,
}

/// Slim Stage-1 bitmask output for [`crate::ondemand::LazyOndemand`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlimBitmasks {
    pub blocks: Vec<BitBlock>,
    pub has_ctrl_error: bool,
    pub has_backslash: bool,
    pub end_in_string: bool,
    pub len: usize,
}

impl SlimBitmasks {
    /// Create an empty `SlimBitmasks`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Preallocate block vector for `bytes_len` input bytes.
    #[must_use]
    pub fn with_capacity(bytes_len: usize) -> Self {
        Self {
            blocks: Vec::with_capacity(bytes_len.div_ceil(64)),
            has_ctrl_error: false,
            has_backslash: false,
            end_in_string: false,
            len: 0,
        }
    }

    /// Clear lengths and flags while preserving heap capacity.
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.has_ctrl_error = false;
        self.has_backslash = false;
        self.end_in_string = false;
        self.len = 0;
    }

    #[inline]
    pub(crate) fn reset_for_len(&mut self, len: usize) {
        self.clear();
        self.len = len;
        self.blocks.reserve(len.div_ceil(64));
    }

    #[inline(always)]
    pub(crate) fn push_block(&mut self, tokens: u64, open: u64, close: u64) {
        self.blocks.push(BitBlock {
            tokens,
            open,
            close,
        });
    }

    /// Byte offset of the matching closing `}` or `]` for the container opened at `open_pos`.
    #[inline]
    #[must_use]
    pub fn matching_close_byte(&self, open_pos: usize) -> Option<usize> {
        #[cfg(target_arch = "x86_64")]
        if crate::detect::bmi2_popcnt() {
            // SAFETY: `bmi2_popcnt` verified hardware POPCNT and BMI1.
            return unsafe { matching_close_byte_bmi(self, open_pos) };
        }
        matching_close_byte_generic(self, open_pos)
    }

    /// Byte offset of the first token in the document.
    #[inline]
    #[must_use]
    pub fn first_token(&self) -> Option<usize> {
        self.next_token_from(0)
    }

    /// Byte offset of the next token at or after `pos`.
    #[inline]
    #[must_use]
    pub fn next_token_from(&self, pos: usize) -> Option<usize> {
        if pos >= self.len || self.blocks.is_empty() {
            return None;
        }
        let mut w_idx = pos >> 6;
        if w_idx >= self.blocks.len() {
            return None;
        }
        let w = self.blocks[w_idx].tokens & (!0u64 << (pos & 63));
        if w != 0 {
            return Some((w_idx << 6) + w.trailing_zeros() as usize);
        }
        w_idx += 1;
        while w_idx < self.blocks.len() {
            let w = self.blocks[w_idx].tokens;
            if w != 0 {
                return Some((w_idx << 6) + w.trailing_zeros() as usize);
            }
            w_idx += 1;
        }
        None
    }
}

#[inline(always)]
fn matching_close_byte_core(slim: &SlimBitmasks, open_pos: usize) -> Option<usize> {
    let start = open_pos.saturating_add(1);
    if start >= slim.len {
        return None;
    }
    let mut w_idx = start >> 6;
    let n_words = slim.blocks.len();
    if w_idx >= n_words {
        return None;
    }
    let lo_mask = !0u64 << (start & 63);
    // SAFETY: `w_idx < n_words`.
    let first = unsafe { *slim.blocks.get_unchecked(w_idx) };
    let o0 = first.open & lo_mask;
    let c0 = first.close & lo_mask;
    if c0 != 0 && c0.trailing_zeros() < o0.trailing_zeros() {
        return Some((w_idx << 6) + c0.trailing_zeros() as usize);
    }

    let mut depth: usize = 1;
    let mut o = o0;
    let mut c = c0;
    loop {
        let c_cnt = c.count_ones() as usize;
        if depth > c_cnt {
            depth = depth + o.count_ones() as usize - c_cnt;
        } else {
            let mut merged = o | c;
            while merged != 0 {
                let b = merged.trailing_zeros();
                merged &= merged.wrapping_sub(1);
                let bit = 1u64 << b;
                if (o & bit) != 0 {
                    depth += 1;
                } else {
                    depth -= 1;
                    if depth == 0 {
                        return Some((w_idx << 6) + b as usize);
                    }
                }
            }
        }
        w_idx += 1;
        if w_idx >= n_words {
            return None;
        }
        // SAFETY: `w_idx < n_words`.
        let blk = unsafe { *slim.blocks.get_unchecked(w_idx) };
        o = blk.open;
        c = blk.close;
    }
}

#[inline(never)]
fn matching_close_byte_generic(slim: &SlimBitmasks, open_pos: usize) -> Option<usize> {
    matching_close_byte_core(slim, open_pos)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt,bmi1")]
unsafe fn matching_close_byte_bmi(slim: &SlimBitmasks, open_pos: usize) -> Option<usize> {
    matching_close_byte_core(slim, open_pos)
}

#[inline(always)]
#[allow(clippy::absurd_extreme_comparisons, dead_code)]
const fn len_fits_u32(len: usize) -> bool {
    len < u32::MAX as usize
}

/// Scan `bytes` with AVX-512 / AVX2 / SSE4.2 / NEON / WASM `simd128` into [`CompactIndex`].
pub fn scan_compact_into(bytes: &[u8], out: &mut CompactIndex) {
    assert!(
        len_fits_u32(bytes.len()),
        "input length must be < u32::MAX for u32 token offsets"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if len_fits_u32(bytes.len()) && has_avx512_json() {
        // SAFETY: `has_avx512_json` established AVX512F/BW/VL/VBMI2 + PCLMULQDQ.
        unsafe { avx512::scan_compact_avx512_into(bytes, out) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if len_fits_u32(bytes.len()) {
        if has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` established AVX2 + PCLMULQDQ.
            unsafe { avx2::scan_compact_avx2_into(bytes, out) };
            return;
        }
        if has_sse42() {
            // SAFETY: `has_sse42` established SSSE3 + SSE4.1 + SSE4.2.
            unsafe { sse42::scan_compact_sse42_into(bytes, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len_fits_u32(bytes.len()) {
            neon::scan_compact_neon_into(bytes, out);
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if len_fits_u32(bytes.len()) {
            wasm::scan_compact_wasm_into(bytes, out);
            return;
        }
    }
    scan_compact_scalar_into(bytes, out);
}

/// Profile-specialized Stage-1 scan for [`Tape`](crate::Tape), [`FlatArena`](crate::FlatArena),
/// and [`Arena`](crate::Arena): omits `open_braces` and `close_braces` masks
/// that full parsers never read.
pub fn scan_compact_light_into(bytes: &[u8], out: &mut CompactIndex) {
    assert!(
        len_fits_u32(bytes.len()),
        "input length must be < u32::MAX for u32 token offsets"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if len_fits_u32(bytes.len()) && has_avx512_json() {
        // SAFETY: `has_avx512_json` established AVX512F/BW/VL/VBMI2 + PCLMULQDQ.
        unsafe { avx512::scan_compact_light_avx512_into(bytes, out) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if len_fits_u32(bytes.len()) {
        if has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` established AVX2 + PCLMULQDQ.
            unsafe { avx2::scan_compact_light_avx2_into(bytes, out) };
            return;
        }
        if has_sse42() {
            // SAFETY: `has_sse42` established SSSE3 + SSE4.1 + SSE4.2.
            unsafe { sse42::scan_compact_light_sse42_into(bytes, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len_fits_u32(bytes.len()) {
            neon::scan_compact_light_neon_into(bytes, out);
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if len_fits_u32(bytes.len()) {
            wasm::scan_compact_light_wasm_into(bytes, out);
            return;
        }
    }
    scan_compact_light_scalar_into(bytes, out);
}

/// Bitmask-only Stage-1 scan into [`CompactBitmasks`] with zero `u32` token
/// index extraction.
pub fn scan_bitmasks_into(bytes: &[u8], out: &mut CompactBitmasks) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if has_avx512_json() {
        // SAFETY: `has_avx512_json` established AVX512F/BW/VL/VBMI2 + PCLMULQDQ.
        unsafe { avx512::scan_bitmasks_avx512_into(bytes, out) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` established AVX2 + PCLMULQDQ.
            unsafe { avx2::scan_bitmasks_avx2_into(bytes, out) };
            return;
        }
        if has_sse42() {
            // SAFETY: `has_sse42` established SSSE3 + SSE4.1 + SSE4.2.
            unsafe { sse42::scan_bitmasks_sse42_into(bytes, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::scan_bitmasks_neon_into(bytes, out);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::scan_bitmasks_wasm_into(bytes, out);
        return;
    }
    #[allow(unreachable_code)]
    scan_bitmasks_scalar_into(bytes, out);
}

/// Token-only Stage-1 scan into `out.tokens` (`Vec<u32>`) with zero bitmask vector stores.
///
/// Populates `out.tokens` (plus a `bytes.len() as u32` sentinel in spare capacity)
/// along with `has_backslash`, `has_ctrl_error`, `end_in_string`, and `len`.
pub fn scan_tokens_only_into(bytes: &[u8], out: &mut CompactIndex) {
    assert!(
        len_fits_u32(bytes.len()),
        "input length must be < u32::MAX for u32 token offsets"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if len_fits_u32(bytes.len()) && has_avx512_json() {
        // SAFETY: `has_avx512_json` established AVX512F/BW/VL/VBMI2 + PCLMULQDQ.
        unsafe { avx512::scan_tokens_only_avx512_into(bytes, out) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    if len_fits_u32(bytes.len()) {
        if has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` established AVX2 + PCLMULQDQ.
            unsafe { avx2::scan_tokens_only_avx2_into(bytes, out) };
            return;
        }
        if has_sse42() {
            // SAFETY: `has_sse42` established SSSE3 + SSE4.1 + SSE4.2.
            unsafe { sse42::scan_tokens_only_sse42_into(bytes, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if len_fits_u32(bytes.len()) {
            neon::scan_tokens_only_neon_into(bytes, out);
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if len_fits_u32(bytes.len()) {
            wasm::scan_tokens_only_wasm_into(bytes, out);
            return;
        }
    }
    scan_tokens_only_scalar_into(bytes, out);
}

/// Slim interleaved bitmask Stage-1 scan into [`SlimBitmasks`].
pub fn scan_slim_bitmasks_into(bytes: &[u8], out: &mut SlimBitmasks) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if has_avx512_json() {
        // SAFETY: `has_avx512_json` established AVX512F/BW/VL/VBMI2 + PCLMULQDQ.
        unsafe { avx512::scan_slim_bitmasks_avx512_into(bytes, out) };
        return;
    }
    #[cfg(all(
        any(target_arch = "x86_64", target_arch = "x86"),
        target_feature = "sse2"
    ))]
    {
        if has_avx2_pclmulqdq() {
            // SAFETY: `has_avx2_pclmulqdq` established AVX2 + PCLMULQDQ.
            unsafe { avx2::scan_slim_bitmasks_avx2_into(bytes, out) };
            return;
        }
        if has_sse42() {
            // SAFETY: `has_sse42` established SSSE3 + SSE4.1 + SSE4.2.
            unsafe { sse42::scan_slim_bitmasks_sse42_into(bytes, out) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::scan_slim_bitmasks_neon_into(bytes, out);
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::scan_slim_bitmasks_wasm_into(bytes, out);
        return;
    }
    #[allow(unreachable_code)]
    scan_slim_bitmasks_scalar_into(bytes, out);
}

#[inline]
fn classify_block_scalar(chunk: &[u8]) -> (u64, u64, u64, u64, u64, u64, u64, bool) {
    let mut ws = 0u64;
    let mut op = 0u64;
    let mut quote = 0u64;
    let mut backslash = 0u64;
    let mut lteq_1f = 0u64;
    let mut open_raw = 0u64;
    let mut close_raw = 0u64;
    let mut non_ascii = false;

    for (lane, &b) in chunk.iter().enumerate() {
        let bit = 1u64 << lane;
        if b >= 0x80 {
            non_ascii = true;
        }
        if b <= 0x1F {
            lteq_1f |= bit;
        }
        match b {
            b' ' | b'\t' | b'\n' | b'\r' => ws |= bit,
            b'{' | b'[' => {
                op |= bit;
                open_raw |= bit;
            }
            b'}' | b']' => {
                op |= bit;
                close_raw |= bit;
            }
            b':' | b',' => op |= bit,
            b'"' => quote |= bit,
            b'\\' => backslash |= bit,
            _ => {}
        }
    }
    (
        ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii,
    )
}

#[inline]
fn emit_scalar_indices(out: &mut Vec<u32>, base: usize, mut bits: u64) {
    while bits != 0 {
        let tz = bits.trailing_zeros() as usize;
        bits &= bits.wrapping_sub(1);
        out.push((base + tz) as u32);
    }
}

/// Finish the `< 64`-byte tail of a compact scan and push the final word masks.
pub(crate) fn finish_compact_tail_mode(
    bytes: &[u8],
    at: usize,
    carry: &mut Carry,
    prev_scalar: &mut u64,
    out: &mut CompactIndex,
    with_braces: bool,
) {
    let tail = &bytes[at..];
    let rem = tail.len();
    debug_assert!(rem > 0 && rem < 64);
    let valid_mask = (1u64 << rem) - 1;
    let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii) =
        classify_block_scalar(tail);
    if non_ascii {
        out.has_non_ascii = true;
    }

    let (toggle, in_string, str_body) = compact_string_masks(quote, backslash, carry, prefix_xor);

    let scalar = !(ws | op) & valid_mask;
    let nonquote_scalar = scalar & !toggle;
    let follows = (nonquote_scalar << 1) | *prev_scalar;
    *prev_scalar = 0;

    let string_tail = in_string ^ toggle;
    let tokens_mask = (op | (scalar & !follows)) & !string_tail & valid_mask;

    let ctrl = lteq_1f & str_body;
    let str_bs = backslash & str_body;
    if with_braces {
        let open_b = open_raw & !in_string;
        let close_b = close_raw & !in_string;
        out.push_word_masks(toggle, str_bs, ctrl, open_b, close_b);
    } else {
        out.push_light_word_masks(toggle, str_bs, ctrl);
    }
    emit_scalar_indices(&mut out.tokens, at, tokens_mask);
    out.end_in_string = carry.in_string;
}

/// Finish the `< 64`-byte tail of a bitmask-only scan.
pub(crate) fn finish_bitmasks_tail(
    bytes: &[u8],
    at: usize,
    carry: &mut Carry,
    prev_scalar: &mut u64,
    out: &mut CompactBitmasks,
) {
    let tail = &bytes[at..];
    let rem = tail.len();
    debug_assert!(rem > 0 && rem < 64);
    let valid_mask = (1u64 << rem) - 1;
    let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii) =
        classify_block_scalar(tail);
    if non_ascii {
        out.has_non_ascii = true;
    }

    let (toggle, in_string, str_body) = compact_string_masks(quote, backslash, carry, prefix_xor);

    let scalar = !(ws | op) & valid_mask;
    let nonquote_scalar = scalar & !toggle;
    let follows = (nonquote_scalar << 1) | *prev_scalar;
    *prev_scalar = 0;

    let string_tail = in_string ^ toggle;
    let tokens_mask = (op | (scalar & !follows)) & !string_tail & valid_mask;

    let ctrl = lteq_1f & str_body;
    let str_bs = backslash & str_body;
    let open_b = open_raw & !in_string;
    let close_b = close_raw & !in_string;

    out.push_word_masks(tokens_mask, toggle, str_bs, ctrl, open_b, close_b);
    out.end_in_string = carry.in_string;
}

/// Finish the `< 64`-byte tail of a token-only scan and write the sentinel slot.
pub(crate) fn finish_tokens_only_tail(
    bytes: &[u8],
    at: usize,
    carry: &mut Carry,
    prev_scalar: &mut u64,
    out: &mut CompactIndex,
) {
    let tail = &bytes[at..];
    let rem = tail.len();
    debug_assert!(rem > 0 && rem < 64);
    let valid_mask = (1u64 << rem) - 1;
    let (ws, op, quote, backslash, lteq_1f, _, _, _) = classify_block_scalar(tail);

    let (toggle, in_string, str_body) = compact_string_masks(quote, backslash, carry, prefix_xor);

    let scalar = !(ws | op) & valid_mask;
    let nonquote_scalar = scalar & !toggle;
    let follows = (nonquote_scalar << 1) | *prev_scalar;
    *prev_scalar = 0;

    let string_tail = in_string ^ toggle;
    let tokens_mask = (op | (scalar & !follows)) & !string_tail & valid_mask;

    let ctrl = lteq_1f & str_body;
    let str_bs = backslash & str_body;
    out.has_ctrl_error |= ctrl != 0;
    if str_bs != 0 {
        out.has_backslash = true;
        out.push_bs_positions(at as u32, str_bs);
    }
    emit_scalar_indices(&mut out.tokens, at, tokens_mask);
    out.end_in_string = carry.in_string;
    out.finish_bs_sentinel();
    out.write_token_sentinel(bytes.len() as u32);
}

/// Finish the `< 64`-byte tail of a slim-bitmask scan.
pub(crate) fn finish_slim_bitmasks_tail(
    bytes: &[u8],
    at: usize,
    carry: &mut Carry,
    prev_scalar: &mut u64,
    out: &mut SlimBitmasks,
) {
    let tail = &bytes[at..];
    let rem = tail.len();
    debug_assert!(rem > 0 && rem < 64);
    let valid_mask = (1u64 << rem) - 1;
    let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw, _) = classify_block_scalar(tail);

    let (toggle, in_string, str_body) = compact_string_masks(quote, backslash, carry, prefix_xor);

    let scalar = !(ws | op) & valid_mask;
    let nonquote_scalar = scalar & !toggle;
    let follows = (nonquote_scalar << 1) | *prev_scalar;
    *prev_scalar = 0;

    let string_tail = in_string ^ toggle;
    let tokens_mask = (op | (scalar & !follows)) & !string_tail & valid_mask;

    let ctrl = lteq_1f & str_body;
    let str_bs = backslash & str_body;
    let open_b = open_raw & !in_string;
    let close_b = close_raw & !in_string;
    out.has_ctrl_error |= ctrl != 0;
    out.has_backslash |= str_bs != 0;
    out.push_block(tokens_mask, open_b, close_b);
    out.end_in_string = carry.in_string;
}

/// Portable scalar reference implementation of [`scan_compact_into`].
pub fn scan_compact_scalar_into(bytes: &[u8], out: &mut CompactIndex) {
    scan_compact_scalar_mode(bytes, out, true);
}

/// Portable scalar reference implementation of [`scan_compact_light_into`].
pub fn scan_compact_light_scalar_into(bytes: &[u8], out: &mut CompactIndex) {
    scan_compact_scalar_mode(bytes, out, false);
}

fn scan_compact_scalar_mode(bytes: &[u8], out: &mut CompactIndex, with_braces: bool) {
    assert!(
        len_fits_u32(bytes.len()),
        "input length must be < u32::MAX for u32 token offsets"
    );
    if with_braces {
        out.reset_for_len(bytes.len());
    } else {
        out.reset_light_for_len(bytes.len());
    }
    if bytes.is_empty() {
        return;
    }

    let mut carry = Carry::default();
    let mut prev_scalar = 0u64;
    let mut at = 0usize;

    while at + 64 <= bytes.len() {
        let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii) =
            classify_block_scalar(&bytes[at..at + 64]);
        if non_ascii {
            out.has_non_ascii = true;
        }
        let (toggle, in_string, str_body) =
            compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        if with_braces {
            let open_b = open_raw & !in_string;
            let close_b = close_raw & !in_string;
            out.push_word_masks(toggle, str_bs, ctrl, open_b, close_b);
        } else {
            out.push_light_word_masks(toggle, str_bs, ctrl);
        }
        emit_scalar_indices(&mut out.tokens, at, tokens_mask);
        at += 64;
    }

    if at < bytes.len() {
        finish_compact_tail_mode(bytes, at, &mut carry, &mut prev_scalar, out, with_braces);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Portable scalar reference implementation of [`scan_bitmasks_into`].
pub fn scan_bitmasks_scalar_into(bytes: &[u8], out: &mut CompactBitmasks) {
    out.reset_for_len(bytes.len());
    if bytes.is_empty() {
        return;
    }

    let mut carry = Carry::default();
    let mut prev_scalar = 0u64;
    let mut at = 0usize;

    while at + 64 <= bytes.len() {
        let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw, non_ascii) =
            classify_block_scalar(&bytes[at..at + 64]);
        if non_ascii {
            out.has_non_ascii = true;
        }
        let (toggle, in_string, str_body) =
            compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        let ctrl = lteq_1f & str_body;
        let str_bs = backslash & str_body;
        let open_b = open_raw & !in_string;
        let close_b = close_raw & !in_string;

        out.push_word_masks(tokens_mask, toggle, str_bs, ctrl, open_b, close_b);
        at += 64;
    }

    if at < bytes.len() {
        finish_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// Portable scalar reference implementation of [`scan_tokens_only_into`].
pub fn scan_tokens_only_scalar_into(bytes: &[u8], out: &mut CompactIndex) {
    assert!(
        len_fits_u32(bytes.len()),
        "input length must be < u32::MAX for u32 token offsets"
    );
    out.reset_tokens_only_for_len(bytes.len());
    if bytes.is_empty() {
        out.finish_bs_sentinel();
        out.write_token_sentinel(0);
        return;
    }

    let mut carry = Carry::default();
    let mut prev_scalar = 0u64;
    let mut at = 0usize;

    while at + 64 <= bytes.len() {
        let (ws, op, quote, backslash, lteq_1f, _, _, _) =
            classify_block_scalar(&bytes[at..at + 64]);
        let (toggle, in_string, str_body) =
            compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        out.has_ctrl_error |= (lteq_1f & str_body) != 0;
        let str_bs = backslash & str_body;
        if str_bs != 0 {
            out.has_backslash = true;
            out.push_bs_positions(at as u32, str_bs);
        }
        emit_scalar_indices(&mut out.tokens, at, tokens_mask);
        at += 64;
    }

    if at < bytes.len() {
        finish_tokens_only_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
        out.finish_bs_sentinel();
        out.write_token_sentinel(bytes.len() as u32);
    }
}

/// Portable scalar reference implementation of [`scan_slim_bitmasks_into`].
pub fn scan_slim_bitmasks_scalar_into(bytes: &[u8], out: &mut SlimBitmasks) {
    out.reset_for_len(bytes.len());
    if bytes.is_empty() {
        return;
    }

    let mut carry = Carry::default();
    let mut prev_scalar = 0u64;
    let mut at = 0usize;

    while at + 64 <= bytes.len() {
        let (ws, op, quote, backslash, lteq_1f, open_raw, close_raw, _) =
            classify_block_scalar(&bytes[at..at + 64]);
        let (toggle, in_string, str_body) =
            compact_string_masks(quote, backslash, &mut carry, prefix_xor);

        let scalar = !(ws | op);
        let nonquote_scalar = scalar & !toggle;
        let follows = (nonquote_scalar << 1) | prev_scalar;
        prev_scalar = nonquote_scalar >> 63;

        let string_tail = in_string ^ toggle;
        let tokens_mask = (op | (scalar & !follows)) & !string_tail;

        out.has_ctrl_error |= (lteq_1f & str_body) != 0;
        out.has_backslash |= (backslash & str_body) != 0;
        out.push_block(tokens_mask, open_raw & !in_string, close_raw & !in_string);
        at += 64;
    }

    if at < bytes.len() {
        finish_slim_bitmasks_tail(bytes, at, &mut carry, &mut prev_scalar, out);
    } else {
        out.end_in_string = carry.in_string;
    }
}

/// The reference: the predicate, one byte at a time.
///
/// The fallback for CPUs without AVX2, and the oracle the other two paths are
/// held to.
#[must_use]
pub fn scan_scalar(bytes: &[u8]) -> StructuralIndex {
    let mut builder = Builder::new(bytes.len());
    for (at, &b) in bytes.iter().enumerate() {
        builder.step(at, b);
    }
    builder.finish()
}

/// The block algebra in portable scalar code: the same 64-byte pipeline as the
/// vector path, with [`prefix_xor`] where that path has a carry-less multiply.
///
/// **It is not a fast path, deliberately.** Its classification still runs one
/// byte at a time, so all it saves is the per-byte state machine. That is the
/// point: it is how the two prefix-XOR implementations are compared, and how
/// the mask algebra is read on a machine with no AVX2.
#[must_use]
pub fn scan_swar(bytes: &[u8]) -> StructuralIndex {
    let mut builder = Builder::new(bytes.len());
    let mut at = 0usize;
    while at + 64 <= bytes.len() {
        let mut structural_raw = 0u64;
        let mut quote = 0u64;
        let mut backslash = 0u64;
        for (lane, &b) in bytes[at..at + 64].iter().enumerate() {
            // Equality, never a mask: `CLASS_BACKSLASH` is 0b11 and would
            // land in two planes at once. See the module header.
            match CLASS_TABLE[b as usize] {
                CLASS_STRUCTURAL => structural_raw |= 1u64 << lane,
                CLASS_QUOTE => quote |= 1u64 << lane,
                CLASS_BACKSLASH => backslash |= 1u64 << lane,
                _ => {}
            }
        }
        let (structural, quote_mask) = block_with(
            structural_raw,
            quote,
            backslash,
            &mut builder.carry,
            prefix_xor,
        );
        builder.push_word(structural, quote_mask);
        at += 64;
    }
    while at < bytes.len() {
        builder.step(at, bytes[at]);
        at += 1;
    }
    builder.finish()
}

/// Classify 16 bytes with `pshufb`, falling back to [`classify16`] on a CPU
/// without AVX2.
///
/// The vector counterpart of [`classify16`], present so the rectangle tables
/// can be held against the 256-entry table on a real CPU.
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "x86"),
    target_feature = "sse2"
))]
#[must_use]
pub fn classify16_avx2(bytes: &[u8; 16]) -> Classified16 {
    if has_avx2() {
        // SAFETY: `has_avx2` just reported AVX2, which is the precondition of
        // `classify16_avx2_inner`; `bytes` is a `&[u8; 16]`, so the 16-byte
        // load is in bounds by the type.
        return unsafe { avx2::classify16_avx2_inner(bytes) };
    }
    classify16(bytes)
}
