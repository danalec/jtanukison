// SPDX-License-Identifier: Apache-2.0

//! Deterministic, dependency-free structural fuzzer with hung-thread watchdog for `cargo test`.
use alloc::string::String;
use alloc::vec::Vec;
/// xorshift64* PRNG for deterministic test fuzzing.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
    pub fn byte(&mut self) -> u8 {
        self.next_u64() as u8
    }
}
pub fn mutate(rng: &mut Rng, base: &[u8]) -> Vec<u8> {
    let mut v = base.to_vec();
    match rng.below(8) {
        0 | 1 => v.truncate(rng.below(v.len() + 1)),
        2 | 3 => {
            for _ in 0..=rng.below(4) {
                if !v.is_empty() {
                    let i = rng.below(v.len());
                    v[i] ^= rng.byte() | 1;
                }
            }
        }
        fill @ (4 | 5) if !v.is_empty() => {
            let (len, i) = (v.len(), rng.below(v.len()));
            v[i..(i + 1 + rng.below(len)).min(len)].fill(if fill == 4 { 0 } else { 0xFF });
        }
        6 => {
            let n = rng.below(64);
            let junk: Vec<u8> = (0..n).map(|_| rng.byte()).collect();
            if rng.below(2) == 0 {
                v.splice(0..0, junk);
            } else {
                v.extend_from_slice(&junk);
            }
        }
        4 | 5 => {}
        _ => v = (0..v.len()).map(|_| rng.byte()).collect(),
    }
    v
}
#[cfg(feature = "std")]
pub const ROUND_BUDGET: std::time::Duration = std::time::Duration::from_secs(10);
#[cfg(feature = "std")]
pub const HANG_EXIT_CODE: i32 = 101;
#[cfg(feature = "std")]
pub fn assert_never_panics(
    corpus: Vec<(&'static str, Vec<u8>)>,
    rounds: usize,
    name: &str,
    f: impl Fn(&[u8]) + Send + Sync + 'static,
) {
    assert_never_panics_within(corpus, rounds, name, ROUND_BUDGET, f)
}
#[cfg(feature = "std")]
pub fn assert_never_panics_within(
    corpus: Vec<(&'static str, Vec<u8>)>,
    rounds: usize,
    name: &str,
    budget: std::time::Duration,
    f: impl Fn(&[u8]) + Send + Sync + 'static,
) {
    if rounds == 0 || corpus.is_empty() {
        return;
    }
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15);
    let f = std::sync::Arc::new(f);
    let (req_tx, req_rx) = std::sync::mpsc::channel::<std::sync::Arc<[u8]>>();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let handle = std::thread::spawn(move || {
        while let Ok(work) = req_rx.recv() {
            f(&work);
            if done_tx.send(()).is_err() {
                break;
            }
        }
    });
    for (seed_name, data) in &corpus {
        for round in 0..rounds {
            let work: std::sync::Arc<[u8]> = std::sync::Arc::from(mutate(&mut rng, data));
            let fail = |h: std::thread::JoinHandle<()>, w: &[u8]| -> ! {
                let _ = h.join();
                panic!(
                    "{name}: panicked on round {round} (seed '{seed_name}')\nrepro hex: {}\n",
                    repro_hex(w)
                );
            };
            if req_tx.send(std::sync::Arc::clone(&work)).is_err() {
                fail(handle, &work);
            }
            match done_rx.recv_timeout(budget) {
                Ok(()) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => fail(handle, &work),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    std::eprintln!(
                        "{name}: hung on round {round} (seed '{seed_name}')\nrepro hex: {}\n",
                        repro_hex(&work)
                    );
                    std::process::exit(HANG_EXIT_CODE);
                }
            }
        }
    }
    drop(req_tx);
    let _ = handle.join();
}
/// Compact hex dump (first 256 bytes) for panic/hang failure messages.
pub fn repro_hex(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len().min(256) * 2 + 32);
    use core::fmt::Write as _;
    for (i, b) in data.iter().take(256).enumerate() {
        if i > 0 && i % 32 == 0 {
            s.push('\n');
        }
        let _ = write!(s, "{b:02x}");
    }
    if data.len() > 256 {
        let _ = write!(s, "… ({} bytes total)", data.len());
    }
    s
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mutations_are_deterministic_and_empty_is_safe() {
        let (mut a, mut b) = (Rng::new(42), Rng::new(42));
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let (mut r1, mut r2) = (Rng::new(7), Rng::new(7));
        assert_eq!(
            mutate(&mut r1, b"hello world"),
            mutate(&mut r2, b"hello world")
        );
        for _ in 0..64 {
            let _ = mutate(&mut r1, b"");
        }
    }
    #[cfg(feature = "std")]
    #[test]
    fn parallel_runner_completes() {
        assert_never_panics(vec![("seed", b"abc".to_vec())], 4, "t", |_| {});
    }
    #[cfg(feature = "std")]
    #[test]
    fn a_hung_round_leaves_no_thread_running() {
        use std::sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        };
        use std::time::Duration;
        const STILL: i32 = 43;
        const CHILD: &str = "RGX_FUZZKIT_HANG_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let ctr = Arc::new(AtomicU64::new(0));
            let c2 = Arc::clone(&ctr);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                assert_never_panics_within(
                    vec![("hang", alloc::vec![1, 2, 3])],
                    1,
                    "hang",
                    Duration::from_millis(200),
                    move |_| loop {
                        c2.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(5));
                    },
                );
            }));
            let before = ctr.load(Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(300));
            std::process::exit(if ctr.load(Ordering::SeqCst) > before {
                STILL
            } else {
                0
            });
        }
        let exe = std::env::current_exe().expect("test bin");
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "fuzzkit::tests::a_hung_round_leaves_no_thread_running",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .expect("child runs");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "the child did not fail");
        assert_ne!(
            out.status.code(),
            Some(STILL),
            "worker still running:\n{err}"
        );
        assert!(
            err.contains("hung on round 0") && err.contains("repro hex:"),
            "missing:\n{err}"
        );
    }
}
