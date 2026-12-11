// SPDX-License-Identifier: Apache-2.0

//! **Deprecated:** `jtanukison` has been renamed to [`tanukijson`](https://crates.io/crates/tanukijson).
//!
//! Please switch your dependency from `jtanukison` to `tanukijson`:
//!
//! ```toml
//! [dependencies]
//! tanukijson = "0.2.3"
//! ```
#![no_std]
#![deprecated(
    since = "0.2.3",
    note = "jtanukison has been renamed to `tanukijson`. Please switch your dependency from `jtanukison` to `tanukijson`."
)]

pub use tanukijson::*;
