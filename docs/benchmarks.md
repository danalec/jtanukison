# Benchmarks & Comparative Suite

## External Comparative Suite

For full per-corpus tables, C++20/Rust harnesses, and 1-command reproduction against `simdjson v5.4.1` (`icelake` AVX-512), `serde_json`, and the original VLDB 2019 Skylake baseline, see the companion repository:

- [jtanukison_vs_simdjson_experiments_vldb2019](https://github.com/danalec/jtanukison_vs_simdjson_experiments_vldb2019)

### VLDB 2019 Head-to-Head Summary (Ryzen 9 7950X3D, Runtime-Dispatched AVX-512)

| Workload | `jtanukison` | `simdjson v5.4.1` (`icelake`) | `serde_json` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Full DOM Parse (14-corpus geomean) | **`3.36 GB/s`** (`Tape`) | `3.76 GB/s` | `0.57 GB/s` | Beats `simdjson` on `random` (`4.61` vs `3.84`) & `marine_ik` (`1.88` vs `1.77`); `1.93x` VLDB19 Skylake (`1.74`) |
| SIMD Minify (14-corpus geomean) | **`33.27 GB/s`** | `29.94 GB/s` | `—` | `1.11x` geomean; peaks at `47.53 GB/s` (`canada`) & `44.39 GB/s` (`mesh`, `1.61x`) |
| Compact Serialize (14/14 sweep) | **`2.73 GB/s`** | `1.94 GB/s` | `1.22 GB/s` | **`1.41x`** vs `simdjson` (up to `2.31x`), **`2.24x`** vs `serde_json` (peak `10.18 GB/s`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | **`8.74 GB/s`** (`Lazy+Choker`) | `9.26 GB/s` (`ondemand`) | `0.50 GB/s` | Beats `simdjson` DOM (`5.63 GB/s`, `1.55x`) & `serde_json` (`17.3x`) |
| JSON Pointer (`twitter` / `citm`) | **`17.41` / `20.62 GB/s`** | `10.78` / `19.67 GB/s` | `—` | `LazyOndemand::at_pointer` leads `ondemand::at_pointer` (`1.62x` / `1.05x`) |
| JSONPath `$.statuses[*].user.id_str` | **`13.20 GB/s`** (`Lazy`) | `—` | `—` | Built-in compiled RFC 9535 query (`5.00 GB/s` on `Tape`) |
| 16T NDJSON (`400k` docs, stateless) | **`39.18` / `47.10 GB/s`** | `14.64 GB/s` (`iterate_many`) | `0.39 GB/s` (1T) | `JsonMask+extract` (`2.68x`) & `JsonMask::decides` (`3.22x`) vs 16T `simdjson` |
| 16T NDJSON (`.tvj` Clustered-64K) | **`198.17 GB/s`** | `14.64 GB/s` | `—` | **`13.54x`** vs 16T `simdjson`; prunes `780/785` blocks (`0.26 MB` read on `ext4`) |

## Environment & Reproducibility

- **CPU:** `AMD Ryzen 9 7950X3D 16-Core Processor` (`16` logical CPUs, runtime-dispatched x86_64 AVX-512BW/VBMI2)
- **Toolchain:** `rustc 1.99.0 (b940084d7 2026-09-28)`, `release` profile (`lto = "thin"`, `codegen-units = 1`)
- **Source Footprint (`src/**/*.rs`, formatted):** `12,990` production LOC, `3,582` test LOC (`16,572` total)
- **Commands:**
  ```bash
  cargo run --release --example json_bench
  cargo run --release --example tesla_bench   # JTANUKISON_ABLATE_{NGRAM,MASK,CLUSTER}=1
  ```

## Standard Corpora Reference

Measured on x86_64 AVX-512BW/VBMI2 (runtime-dispatched):

| Operation | Measured Throughput | Scope |
| :--- | :--- | :--- |
| `parse_tape_into` (DOM) | `6.34 GB/s` (`twitter`), `8.28 GB/s` (`gsoc-2018`), `1.99 GB/s` (`marine_ik`) | 1T Stage 1 + 8B/word tape build |
| `TapeValue::to_json_string` | `7.51 GB/s` (`twitter`), `8.94 GB/s` (`citm_catalog`), `12.59 GB/s` (`gsoc-2018`) | Zero-scan borrowed strings + `dtoa` + `to_bcd8` |
| `minify_into` | `33.0–47.3 GB/s` across standard corpora | Raw-to-raw `VPCOMPRESSB` whitespace removal |
| `LazyOndemand::at_pointer` | `17.8–19.8 GB/s` (`twitter` / `citm_catalog`) | Slim bitmask seek + JSON Pointer |
| `tesla` (`16T`, `400k` docs / `51.21 MB`) | `52.49 GB/s` (`JsonMask::count_decided_lines`), `202.69 GB/s` (clustered `.tvj`) | Mask-first settlement / 64 KiB pruned blocks |

## In-Repo `json_bench`

| Corpus | Size | `scan` (Stage 1) | `scan_bitmasks` | `tape` (reused) | `flat` (reused) | `to_string` | `lazy-bm+choker` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gltf` | `1,120,866 B` | `26.04 GB/s` (`0.04 ms`) | `17.13 GB/s` (`0.07 ms`) | `1.73 GB/s` (`0.65 ms`) | `0.57 GB/s` (`1.96 ms`) | `1.14 GB/s` (`0.98 ms`) | `5.46 GB/s` (`0.21 ms`) |
| `safetensors` | `2,435,097 B` | `26.65 GB/s` (`0.09 ms`) | `17.49 GB/s` (`0.14 ms`) | `2.59 GB/s` (`0.94 ms`) | `0.73 GB/s` (`3.35 ms`) | `2.51 GB/s` (`0.97 ms`) | `2.47 GB/s` (`0.99 ms`) |
| `tokenizer` | `1,507,611 B` | `26.70 GB/s` (`0.06 ms`) | `17.76 GB/s` (`0.08 ms`) | `2.76 GB/s` (`0.55 ms`) | `0.57 GB/s` (`2.64 ms`) | `2.33 GB/s` (`0.65 ms`) | `17.62 GB/s` (`0.09 ms`) |
| `config` | `23,784 B` | `22.40 GB/s` (`0.00 ms`) | `16.38 GB/s` (`0.00 ms`) | `3.41 GB/s` (`0.01 ms`) | `0.81 GB/s` (`0.03 ms`) | `2.06 GB/s` (`0.01 ms`) | `—` |

Additional `json_bench` stages (`arena` / `ondemand` / `to_string_pretty` / `scan_compact*`):
- `gltf`: `scan_compact` `13.24 GB/s`, `scan_compact_light` `14.54 GB/s`, `parse (arena)` `0.39 GB/s`, `to_string_pretty` `0.82 GB/s`, `ondemand skip` `1.02 GB/s`, `ondemand threed` `0.91 GB/s`, `ondemand lazy+choker` `4.34 GB/s`.
- `safetensors`: `scan_compact` `14.33 GB/s`, `scan_compact_light` `15.76 GB/s`, `parse (arena)` `0.41 GB/s`, `to_string_pretty` `1.56 GB/s`, `ondemand skip` `1.60 GB/s`, `ondemand safetensors` `1.09 GB/s`, `ondemand lazy+choker` `1.99 GB/s`.
- `tokenizer`: `scan_compact` `14.79 GB/s`, `scan_compact_light` `16.73 GB/s`, `parse (arena)` `0.26 GB/s`, `to_string_pretty` `1.96 GB/s`, `ondemand skip` `1.58 GB/s`, `ondemand safetensors` `1.57 GB/s`, `ondemand lazy+choker` `13.11 GB/s`.
- `config`: `scan_compact` `12.63 GB/s`, `scan_compact_light` `14.13 GB/s`, `parse (arena)` `0.53 GB/s`, `to_string_pretty` `1.56 GB/s`, `ondemand skip` `1.52 GB/s`.

## In-Repo `tesla_bench` (`400,000` docs, `51.21 MB`, `16` threads)

| Benchmark | Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| `1T NDJSON Tape full parse` | `48.54 ms` | `1.06 GB/s` | Single-thread baseline |
| `16T Parallel NDJSON Tape parse` | `7.53 ms` | `6.80 GB/s` | 16-thread baseline |
| `16T NibblePrefilter (line-first)` | `1.66 ms` | `30.89 GB/s` | `Di = 200.0x`, `hits = 2000` |
| `16T JsonMask (mask-first) + Choker` | `1.13 ms` | `45.28 GB/s` | `hits = 2000` |
| `16T JsonMask + anchored id` | `1.21 ms` | `42.20 GB/s` | `hits = 2000` |
| `16T JsonMask decides (count only)` | `0.98 ms` | `52.49 GB/s` | `hits = 2000` |
| `16T JsonMask alt+class decides` | `1.22 ms` | `42.03 GB/s` | `hits = 8368` |
| `16T PerDoc Pruned (uniform 1/200)` | `3.76 ms` | `13.63 GB/s` | `398000/400000` pruned, `49.57 MB` read, `hits = 2000` |
| `16T PerDoc Pruned (clustered burst)` | `1.82 ms` | `28.08 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `16T Block-64K Query (uniform)` | `1.58 ms` | `32.34 GB/s` | `1/782` pruned, `51.20 MB` read, `hits = 2000` |
| `16T Clustered-64K Query (uniform)` | `0.25 ms` | `202.69 GB/s` | `780/785` pruned, `0.26 MB` read, `hits = 2000` |
| `16T Clustered-64K OR Query (alt)` | `0.45 ms` | `112.60 GB/s` | `773/785` pruned, `0.68 MB` read, `hits = 5180` |

**Manifest Scaling:** per-doc `37.20 MB` (`400,000` locs, `14.16 ms` decode, `311.8 ms` build) -> block `72.9 KB` (`782` locs, `0.002 ms` decode, `1T 257.6 ms` / `16T 41.1 ms` build); clustered block build `1T 356.5 ms` / `16T 144.0 ms` (`785` locs).

## Pre- vs Post-Refactor Baseline Delta

| Metric | Pre-Refactor Baseline (`GB/s`) | Current (`GB/s`) | Delta |
| :--- | ---: | ---: | ---: |
| `gltf` `scan` | `25.96` | `26.04` | `+0.3%` |
| `gltf` `tape` | `1.80` | `1.73` | `-3.9%` |
| `gltf` `flat` | `0.57` | `0.57` | `0.0%` |
| `gltf` `lazy-bm+choker` | `4.46` | `5.46` | `+22.4%` |
| `safetensors` `scan` | `25.20` | `26.65` | `+5.8%` |
| `safetensors` `tape` | `2.57` | `2.59` | `+0.8%` |
| `safetensors` `flat` | `0.69` | `0.73` | `+5.8%` |
| `safetensors` `lazy-bm+choker` | `2.12` | `2.47` | `+16.5%` |
| `tokenizer` `scan` | `25.04` | `26.70` | `+6.6%` |
| `tokenizer` `tape` | `2.89` | `2.76` | `-4.5%` |
| `tokenizer` `flat` | `0.55` | `0.57` | `+3.6%` |
| `tokenizer` `lazy-bm+choker` | `17.10` | `17.62` | `+3.0%` |
| `config` `tape` | `3.48` | `3.41` | `-2.0%` |
| `config` `flat` | `0.81` | `0.81` | `0.0%` |
| `config` `to_string` | `2.02` | `2.06` | `+2.0%` |
| `tesla_bench` `JsonMask+Choker` | `41.15` | `45.28` | `+10.0%` |
| `tesla_bench` `JsonMask decides` | `48.42` | `52.49` | `+8.4%` |
| `tesla_bench` `Clustered-64K` | `199.85` | `202.69` | `+1.4%` |
