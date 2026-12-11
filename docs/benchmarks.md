# Benchmarks & Comparative Suite

## External Comparative Suite

For full per-corpus tables, C++20/Rust harnesses, and 1-command reproduction against `simdjson v5.4.1` (`icelake` AVX-512), `serde_json`, and the original VLDB 2019 Skylake baseline, see the companion repository:

- [jtanukison_vs_simdjson_experiments_vldb2019](https://github.com/danalec/jtanukison_vs_simdjson_experiments_vldb2019)

### VLDB 2019 Head-to-Head Summary (CachyOS, AMD Ryzen 7 255, 10 Threads, Runtime-Dispatched AVX-512)

| Workload | `jtanukison` | `simdjson v5.4.1` (`icelake`) | `serde_json` | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Full DOM Parse (14-corpus geomean) | **`2.88 GB/s`** (`Tape`) | `2.68 GB/s` | `0.53 GB/s` | **`1.07x`** geomean (wins `8/14`; peaks `6.67` `gsoc-2018`, `6.37` `github_events` `2.24x`); **`1.66x`** VLDB19 Skylake (`1.74`) |
| SIMD Minify (14-corpus geomean) | **`26.76 GB/s`** | `19.76 GB/s` | `—` | **`1.35x`** geomean (wins `11/14`; peaks `44.60 GB/s` `canada`, `37.85` `mesh`) |
| Compact Serialize (14-corpus geomean) | **`2.38 GB/s`** | `1.41 GB/s` | `1.05 GB/s` | **`1.69x`** vs `simdjson` (wins `11/14`, up to `3.46x`), **`2.27x`** vs `serde_json` (`14/14`, peak `10.12 GB/s`) |
| `distinct_user_id` (`twitter.json`, 115 IDs) | **`8.26 GB/s`** (`Lazy+Choker`) | `8.92 GB/s` (`ondemand`) | `0.57 GB/s` | Beats `simdjson` DOM (`4.92 GB/s`, `1.68x`) & `serde_json` (`14.5x`) |
| JSON Pointer (`twitter` / `citm`) | **`15.90` / `19.43 GB/s`** | `10.02` / `15.62 GB/s` | `—` | `LazyOndemand::at_pointer` leads `ondemand::at_pointer` (`1.59x` / `1.24x`) |
| JSONPath `$.statuses[*].user.id_str` | **`12.26 GB/s`** (`Lazy`) | `—` | `—` | Built-in compiled RFC 9535 query (`4.81 GB/s` on `Tape`) |
| 10T NDJSON (`400k` docs, stateless) | **`46.95` / `44.34 GB/s`** | `10.26 GB/s` (`iterate_many`) | `0.37 GB/s` (1T) | `JsonMask+extract` (`4.58x`) & `JsonMask::decides` (`4.32x`) vs 10T `simdjson` |
| 10T NDJSON (`.tvj` Clustered-64K) | **`250.22 GB/s`** | `10.26 GB/s` | `—` | **`24.39x`** vs 10T `simdjson`; prunes `780/785` blocks (`0.26 MB` read on `tmpfs`) |

## Environment & Reproducibility

- **OS / CPU:** `CachyOS` (`Linux 7.3.8-1-cachyos x86_64`, KVM), `AMD Ryzen 7 255 w/ Radeon 780M Graphics` (`5` cores / `10` logical CPUs, runtime-dispatched x86_64 AVX-512BW/VBMI2/VPCLMULQDQ, `tmpfs` `/tmp`)
- **Toolchain:** `rustc 1.100.1 (20ddd0171 2026-11-25)`, `release` profile (`lto = "thin"`, `codegen-units = 1`)
- **Source Footprint (`src/**/*.rs`, formatted):** `12,990` production LOC, `3,582` test LOC (`16,572` total)
- **Commands:**
  ```bash
  cargo run --release --example json_bench
  cargo run --release --example tesla_bench   # JTANUKISON_ABLATE_{NGRAM,MASK,CLUSTER}=1
  ```

## Standard Corpora Reference

Measured on CachyOS (`AMD Ryzen 7 255`, x86_64 AVX-512BW/VBMI2, runtime-dispatched):

| Operation | Measured Throughput | Scope |
| :--- | :--- | :--- |
| `parse_tape_into` (DOM) | `6.67 GB/s` (`gsoc-2018`), `6.37 GB/s` (`github_events`), `1.80 GB/s` (`marine_ik`) | 1T Stage 1 + 8B/word tape build |
| `TapeValue::to_json_string` | `10.12 GB/s` (`gsoc-2018`), `5.66 GB/s` (`github_events`), `4.46 GB/s` (`twitter`) | Zero-scan borrowed strings + `dtoa` + `to_bcd8` |
| `minify_into` | `44.60 GB/s` (`canada`), `37.85 GB/s` (`mesh`), `26.76 GB/s` (14-corpus geomean) | Raw-to-raw `VPCOMPRESSB` whitespace removal |
| `LazyOndemand::at_pointer` | `15.90` / `19.43 GB/s` (`twitter` / `citm_catalog`) | Slim bitmask seek + JSON Pointer |
| `tesla` (`10T`, `400k` docs / `51.21 MB`) | `46.95 GB/s` (`JsonMask + extract`), `250.22 GB/s` (clustered `.tvj`) | Mask-first settlement / 64 KiB pruned blocks |

## In-Repo `json_bench`

| Corpus | Size | `scan` (Stage 1) | `scan_bitmasks` | `tape` (reused) | `flat` (reused) | `to_string` | `lazy-bm+choker` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gltf` | `1,120,866 B` | `25.16 GB/s` (`0.04 ms`) | `16.05 GB/s` (`0.07 ms`) | `1.62 GB/s` (`0.69 ms`) | `0.54 GB/s` (`2.06 ms`) | `1.08 GB/s` (`1.04 ms`) | `5.04 GB/s` (`0.22 ms`) |
| `safetensors` | `2,435,097 B` | `25.00 GB/s` (`0.10 ms`) | `15.90 GB/s` (`0.15 ms`) | `2.39 GB/s` (`1.02 ms`) | `0.67 GB/s` (`3.61 ms`) | `1.91 GB/s` (`1.28 ms`) | `2.30 GB/s` (`1.06 ms`) |
| `tokenizer` | `1,507,611 B` | `25.05 GB/s` (`0.06 ms`) | `15.93 GB/s` (`0.09 ms`) | `2.46 GB/s` (`0.61 ms`) | `0.50 GB/s` (`3.04 ms`) | `1.85 GB/s` (`0.82 ms`) | `16.11 GB/s` (`0.09 ms`) |
| `config` | `23,784 B` | `21.98 GB/s` (`0.00 ms`) | `15.72 GB/s` (`0.00 ms`) | `3.17 GB/s` (`0.01 ms`) | `0.80 GB/s` (`0.03 ms`) | `2.01 GB/s` (`0.01 ms`) | `—` |

Additional `json_bench` stages (`arena` / `ondemand` / `to_string_pretty` / `scan_compact*`):
- `gltf`: `scan_compact` `12.51 GB/s`, `scan_compact_light` `13.63 GB/s`, `parse (arena)` `0.37 GB/s`, `to_string_pretty` `0.79 GB/s`, `ondemand skip` `0.98 GB/s`, `ondemand threed` `0.84 GB/s`, `ondemand lazy+choker` `3.99 GB/s`.
- `safetensors`: `scan_compact` `13.04 GB/s`, `scan_compact_light` `14.53 GB/s`, `parse (arena)` `0.29 GB/s`, `to_string_pretty` `1.22 GB/s`, `ondemand skip` `1.52 GB/s`, `ondemand safetensors` `1.03 GB/s`, `ondemand lazy+choker` `1.86 GB/s`.
- `tokenizer`: `scan_compact` `13.80 GB/s`, `scan_compact_light` `15.08 GB/s`, `parse (arena)` `0.23 GB/s`, `to_string_pretty` `1.50 GB/s`, `ondemand skip` `1.44 GB/s`, `ondemand safetensors` `1.44 GB/s`, `ondemand lazy+choker` `12.05 GB/s`.
- `config`: `scan_compact` `12.76 GB/s`, `scan_compact_light` `13.88 GB/s`, `parse (arena)` `0.52 GB/s`, `to_string_pretty` `1.63 GB/s`, `ondemand skip` `1.43 GB/s`.

## In-Repo `tesla_bench` (`400,000` docs, `51.21 MB`, `10` threads)

| Benchmark | Time | Throughput | Notes |
| :--- | ---: | ---: | :--- |
| `1T NDJSON Tape full parse` | `69.71 ms` | `0.73 GB/s` | Single-thread baseline |
| `10T Parallel NDJSON Tape parse` | `16.17 ms` | `3.17 GB/s` | 10-thread baseline |
| `10T NibblePrefilter (line-first)` | `3.23 ms` | `15.87 GB/s` | `Di = 200.0x`, `hits = 2000` |
| `10T JsonMask (mask-first) + Choker` | `1.59 ms` | `32.15 GB/s` | `hits = 2000` |
| `10T JsonMask + anchored id` | `1.39 ms` | `36.78 GB/s` | `hits = 2000` |
| `10T JsonMask decides (count only)` | `1.30 ms` | `39.34 GB/s` | `hits = 2000` |
| `10T JsonMask alt+class decides` | `2.21 ms` | `23.21 GB/s` | `hits = 8368` |
| `10T PerDoc Pruned (uniform 1/200)` | `6.02 ms` | `8.50 GB/s` | `398000/400000` pruned, `49.57 MB` read, `hits = 2000` |
| `10T PerDoc Pruned (clustered burst)` | `3.09 ms` | `16.59 GB/s` | `398000/400000` pruned, `0.26 MB` read, `hits = 2000` |
| `10T Block-64K Query (uniform)` | `2.63 ms` | `19.45 GB/s` | `1/782` pruned, `51.20 MB` read, `hits = 2000` |
| `10T Clustered-64K Query (uniform)` | `0.28 ms` | `183.98 GB/s` | `780/785` pruned, `0.26 MB` read, `hits = 2000` |
| `10T Clustered-64K OR Query (alt)` | `0.50 ms` | `101.82 GB/s` | `773/785` pruned, `0.68 MB` read, `hits = 5180` |

**Manifest Scaling:** per-doc `37.20 MB` (`400,000` locs, `4.71 ms` decode, `426.0 ms` build) -> block `72.9 KB` (`782` locs, `0.010 ms` decode, `1T 374.2 ms` / `10T 110.2 ms` build); clustered block build `1T 614.8 ms` / `10T 238.7 ms` (`785` locs).

## Pre- vs Post-Refactor Baseline Delta (Historical Reference: Ryzen 9 7950X3D)

| Metric | Pre-Refactor Baseline (`GB/s`) | Post-Refactor on Same Host (`GB/s`) | Delta |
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
