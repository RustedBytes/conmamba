//! Debugging aid: times every top-level statement of an *instrumented* copy of the
//! generated model on the flex (CPU) backend and prints where the time goes.
//!
//! ```sh
//! python3 crates/conmamba-devtools/instrument_probes.py \
//!     crates/conmamba/src/generated/conmamba.rs /tmp/conmamba_probed.rs
//! CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs \
//!     cargo run --release -p conmamba-devtools --features backend-diff --bin op_profile -- \
//!     conmamba.bpk audio.wav [runs, default 2]
//! ```
//!
//! flex runs operations eagerly, so the time between two probes is the time of the
//! statements between them. The first run is a warm-up and is not reported.

use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};

use burn::tensor::{DType, Device, Int, Tensor, TensorData};

#[derive(Default)]
struct Timer {
    last: Option<Instant>,
    by_name: HashMap<&'static str, Duration>,
}

thread_local! {
    static TIMER: RefCell<Timer> = RefCell::new(Timer::default());
}

fn probe(name: &'static str) {
    let now = Instant::now();
    TIMER.with(|t| {
        let mut t = t.borrow_mut();
        if let Some(last) = t.last {
            *t.by_name.entry(name).or_default() += now - last;
        }
        t.last = Some(now);
    });
}

macro_rules! probe {
    ($name:ident) => {{
        let _ = &$name;
        crate::probe(stringify!($name))
    }};
}

#[allow(
    clippy::all,
    unused,
    non_snake_case,
    unreachable_pub,
    rust_2018_idioms,
    reason = "instrumented copy of generated code"
)]
mod model {
    include!(env!("CONMAMBA_PROBED_RS"));
}

/// `einsum3_out1` -> `einsum`, `layernormalization12_out1` -> `layernormalization`.
fn kind(name: &str) -> String {
    let base = name
        .strip_suffix(|c: char| c.is_ascii_digit())
        .unwrap_or(name);
    let base = base.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
    let base = base.strip_suffix("_out").unwrap_or(base);
    base.trim_end_matches(|c: char| c.is_ascii_digit())
        .to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let device = Device::flex();
    let model = model::Model::from_file(&args[1], &device);
    let wav = conmamba::audio::read_wav(&args[2]).expect("cannot read the WAV file");
    let runs: usize = args.get(3).map_or(2, |s| s.parse().unwrap());
    let n = wav.len();

    let mut total = Duration::ZERO;
    for run in 0..runs {
        TIMER.with(|t| *t.borrow_mut() = Timer::default());
        let x = Tensor::<2>::from_data(TensorData::new(wav.clone(), [1, n]), &device);
        let len = Tensor::<1, Int>::from_data(
            TensorData::new(vec![n as i64], [1]),
            (&device, DType::I64),
        );
        let started = Instant::now();
        let (out, _) = model.forward(x, len);
        let _ = out.into_data();
        let took = started.elapsed();
        eprintln!("run {run}: {took:.2?}");
        if run > 0 || runs == 1 {
            total = took;
        }
    }
    let by_name = TIMER.with(|t| std::mem::take(&mut t.borrow_mut().by_name));
    let measured: Duration = by_name.values().sum();

    let mut by_kind: HashMap<String, (Duration, usize)> = HashMap::new();
    for (name, d) in &by_name {
        let e = by_kind.entry(kind(name)).or_default();
        e.0 += *d;
        e.1 += 1;
    }
    let mut kinds: Vec<_> = by_kind.into_iter().collect();
    kinds.sort_by_key(|&(_, (d, _))| std::cmp::Reverse(d));
    let secs = n as f64 / 16_000.0;
    println!(
        "audio {secs:.1} s, forward {total:.2?} (RTF {:.3}), probed {measured:.2?}",
        total.as_secs_f64() / secs
    );
    println!("\n{:<28} {:>9} {:>6} {:>5}", "op kind", "ms", "%", "n");
    for (k, (d, count)) in kinds.iter().take(25) {
        let pct = 100.0 * d.as_secs_f64() / total.as_secs_f64();
        println!(
            "{k:<28} {:>9.1} {pct:>6.1} {count:>5}",
            d.as_secs_f64() * 1e3
        );
    }
    let mut names: Vec<_> = by_name.into_iter().collect();
    names.sort_by_key(|&(_, d)| std::cmp::Reverse(d));
    println!("\nslowest statements:");
    for (name, d) in names.iter().take(25) {
        println!("{name:<28} {:>9.1} ms", d.as_secs_f64() * 1e3);
    }
}
