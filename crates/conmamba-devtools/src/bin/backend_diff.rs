//! Debugging aid: runs an *instrumented* copy of the generated model on two devices and
//! reports the first intermediate tensors whose values differ.
//!
//! The instrumented copy has `probe!(name);` after each top-level `let` of every `forward`:
//!
//! ```sh
//! python3 crates/conmamba-devtools/instrument_probes.py \
//!     crates/conmamba/src/generated/conmamba.rs /tmp/conmamba_probed.rs
//! CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs \
//!     cargo run --release -p conmamba-devtools --features backend-diff --bin backend_diff -- \
//!     conmamba.bpk audio.wav [relative-threshold, default 1e-3]
//! ```
//!
//! The flex run is recorded first (as f32) and its model dropped; the Metal run is compared
//! against it tensor by tensor as it goes, so only one trace is held in memory.

use std::cell::RefCell;

use burn::tensor::kind::Basic;
use burn::tensor::{DType, Device, Int, Tensor, TensorData};

struct Record {
    name: &'static str,
    dims: Vec<usize>,
    values: Vec<f32>,
}

/// Recording the reference run, or comparing the second run against it on the fly
/// (so only one trace is ever held in memory).
enum Mode {
    Idle,
    Record(Vec<Record>),
    Compare {
        reference: Vec<Record>,
        next: usize,
        threshold: f64,
        reports: Vec<String>,
    },
}

thread_local! {
    static MODE: RefCell<Mode> = const { RefCell::new(Mode::Idle) };
}

trait Probe {
    fn probe(&self, _name: &'static str) {}
}

impl<const D: usize, K: Basic> Probe for Tensor<D, K> {
    fn probe(&self, name: &'static str) {
        let data = self.clone().into_data();
        let Ok(values) = data.convert::<f32>().try_to_vec::<f32>() else {
            return; // bool tensors etc.
        };
        let dims = self.dims().to_vec();
        MODE.with(|m| match &mut *m.borrow_mut() {
            Mode::Idle => {}
            Mode::Record(trace) => trace.push(Record { name, dims, values }),
            Mode::Compare {
                reference,
                next,
                threshold,
                reports,
            } => {
                let i = *next;
                *next += 1;
                let Some(r) = reference.get(i) else { return };
                assert_eq!(r.name, name, "trace order differs at #{i}");
                if let Some(line) = compare(i, r, &dims, &values, *threshold) {
                    reports.push(line);
                }
                reference[i].values = Vec::new(); // free as we go
            }
        });
    }
}

fn compare(i: usize, r: &Record, dims: &[usize], values: &[f32], threshold: f64) -> Option<String> {
    if r.dims != dims {
        return Some(format!("#{i} {}: shape {:?} vs {:?}", r.name, r.dims, dims));
    }
    let scale = r
        .values
        .iter()
        .filter(|v| v.is_finite())
        .fold(0f64, |m, &v| m.max(f64::from(v).abs()))
        .max(1e-6);
    let (mut max_abs, mut n_bad) = (0f64, 0usize);
    for (&p, &q) in r.values.iter().zip(values) {
        let d = if p == q || (p.is_nan() && q.is_nan()) {
            0.0
        } else {
            (f64::from(p) - f64::from(q)).abs()
        };
        if d.is_nan() || d > threshold * scale {
            n_bad += 1;
        }
        if d > max_abs || d.is_nan() {
            max_abs = d;
        }
    }
    (n_bad > 0).then(|| {
        format!(
            "#{i} {} {:?}: max|d| {max_abs:.3e} (scale {scale:.3e}), {n_bad}/{} elements off",
            r.name,
            r.dims,
            r.values.len()
        )
    })
}

impl Probe for i64 {}
impl Probe for TensorData {}
impl Probe for &[i64] {}
impl Probe for Vec<i64> {}
impl Probe for Vec<usize> {}
impl<T> Probe for Vec<Tensor<3, T>> where T: Basic {}
impl Probe for f32 {}
impl Probe for f64 {}
impl Probe for bool {}
impl Probe for usize {}
impl<const N: usize> Probe for [i64; N] {}
impl<const N: usize> Probe for [usize; N] {}

macro_rules! probe {
    ($name:ident) => {
        crate::Probe::probe(&$name, stringify!($name))
    };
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

fn run(device: &Device, weights: &str, wav: &[f32]) {
    let model = model::Model::from_file(weights, device);
    let n = wav.len();
    let x = Tensor::<2>::from_data(TensorData::new(wav.to_vec(), [1, n]), device);
    let len =
        Tensor::<1, Int>::from_data(TensorData::new(vec![n as i64], [1]), (device, DType::I64));
    let _ = model.forward(x, len);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let weights = &args[1];
    let wav = conmamba::audio::read_wav(&args[2]).expect("cannot read the WAV file");
    let threshold: f64 = args.get(3).map_or(1e-3, |s| s.parse().unwrap());

    MODE.with(|m| *m.borrow_mut() = Mode::Record(Vec::new()));
    run(&Device::flex(), weights, &wav); // model dropped before the second run
    let reference = MODE.with(
        |m| match std::mem::replace(&mut *m.borrow_mut(), Mode::Idle) {
            Mode::Record(t) => t,
            _ => unreachable!(),
        },
    );
    let total = reference.len();
    MODE.with(|m| {
        *m.borrow_mut() = Mode::Compare {
            reference,
            next: 0,
            threshold,
            reports: Vec::new(),
        }
    });
    run(&Device::metal(), weights, &wav);
    let (seen, reports) =
        MODE.with(
            |m| match std::mem::replace(&mut *m.borrow_mut(), Mode::Idle) {
                Mode::Compare { next, reports, .. } => (next, reports),
                _ => unreachable!(),
            },
        );

    println!("{seen} / {total} probed tensors compared (flex reference, metal)");
    for line in reports.iter().take(15) {
        println!("{line}");
    }
    if reports.is_empty() {
        println!("no differences above {threshold} relative");
    } else {
        println!("{} tensors differ", reports.len());
    }
}
