# jtanukison (Deprecated — Renamed to `tanukijson`)

> **This crate has been renamed to [`tanukijson`](https://crates.io/crates/tanukijson).**
>
> Development has moved to **[github.com/danalec/tanukijson](https://github.com/danalec/tanukijson)**.

`jtanukison 0.2.3` is a `#![no_std]` deprecated compatibility shim that re-exports everything from `tanukijson = "0.2.3"`.

## Migration

Update your `Cargo.toml`:

```toml
# Before
# jtanukison = "0.2.2"

# After
tanukijson = "0.2.3"
```

And replace `jtanukison::` imports with `tanukijson::`:

```rust
use tanukijson::{minify, parse_tape, LazyOndemand};
```

## Links

- Repository: <https://github.com/danalec/tanukijson>
- Crate: <https://crates.io/crates/tanukijson>
- Docs: <https://docs.rs/tanukijson>

## License

Copyright 2026 Dan Alec. Licensed under `Apache-2.0`; see [LICENSE](LICENSE), [LICENSE-APACHE](LICENSE-APACHE), [COPYING](COPYING), and [NOTICE](NOTICE).
