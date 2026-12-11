# Tesla Valve Architecture (`tesla`)

Borrowing the physical intuition of Nikola Tesla's 1920 valvular conduit as formalized in [`rgx-paper`](https://github.com/danalec/rgx-paper), `tesla` implements an asymmetric **diodic** query path with zero moving parts: fixed bit/SIMD geometry (`JsonSig512` 4-gram signatures, `NibblePrefilter`, and OR-of-ANDs `JsonMask` nibble-cover bitmasks) settles and discards non-matching NDJSON records or `.tvj` blocks at memory bandwidth with **zero false negatives** and **zero Stage-1/Stage-2 parsing**.

Surviving candidates pay for RFC 8259 parsing only after pruning, while one-time `.tvj` pack indexing (`cut_units`, `MAX_EXTENT_GAP` hole-skipping) amortizes across repeated queries.

## When to Use Which Layer

- **Stateless `JsonMask` / `NibblePrefilter` (`parallel_ndjson_mask_*`)**: zero build cost and zero manifest; ideal for selective 1-shot or streaming NDJSON (`< 10%` hits).
- **Clustered 64 KiB `.tvj` (`PackBuilder::add_ndjson_clustered` + `parallel_pack_block_query_any`)**: best for cold-disk NDJSON with repeated queries on low-cardinality fields (`~73 KB` manifest, `> 98%` block pruning).
- **Per-doc `.tvj` (`PackBuilder::add_document` / `add_ndjson`)**: reserve for larger documents (`>= 16 KiB` each), as each `DocLoc` adds `93` bytes to `manifest.tvm`.
- **Direct parsing (`LazyOndemand`, `parse_tape_into`, `parse`)**: use for single JSON documents, dense scans (`> 15–25%` hits), or pretty-printed / escape-heavy payloads (`tesla` filters operate on raw UTF-8 bytes without whitespace normalization).

## Example

```rust
use jtanukison::tesla::JsonMask;

let logs = "{\"id\":1,\"status\":\"ok\"}\n{\"id\":2,\"status\":\"error\"}\n";
let mask = JsonMask::literal(br#""status":"error""#).unwrap();
assert_eq!(mask.count_decided_lines(logs.as_bytes()), 1);
```

See [benchmarks.md](benchmarks.md) for measured throughput and pruning results.
