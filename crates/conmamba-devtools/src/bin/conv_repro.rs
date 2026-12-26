//! Repro of a Burn Metal bug (<https://github.com/tracel-ai/burn/issues/7034>), present from
//! 0.22.1 to 0.23.0-pre.4 and fixed on Burn's `main` (which this workspace now builds with):
//! `conv1d` with an *expanded* (stride-0) bias gives wrong results (only output channel 0
//! gets the right bias), while a dense bias, or no bias, matches the flex backend.
//!
//! Uses the model's layer shape (input `[2, 1664, 64]`, weight `[4992, 1, 4]`, groups 1664).
//! At this shape the result depends on what ran first: `none expanded` and `expanded`
//! alone fail, `dense expanded` passes. With the fix, every order passes.
//!
//! `cargo run --release -p conmamba-devtools --bin conv_repro -- [none|dense|expanded]...`

use burn::prelude::s;
use burn::tensor::module::conv1d;
use burn::tensor::ops::{ConvOptions, PadMode};
use burn::tensor::{Device, Distribution, Tensor};

#[derive(Clone, Copy, Debug)]
enum Bias {
    None,
    Dense,
    Expanded, // a 1-element tensor expanded to [out_channels] (stride-0 view)
}

fn build(
    dev: &Device,
    x_wide: &Tensor<3>,
    w: &Tensor<3>,
    sliced: bool,
    permuted: bool,
    bias: Bias,
    out: usize,
) -> Vec<f32> {
    // x_wide is [B, T, 3224] like the model's Linear output; channels 1536..3200 feed the conv.
    let x_wide = Tensor::<3>::from_data(x_wide.to_data(), dev);
    let x_tc = if sliced {
        x_wide.slice(s![.., .., 1536..3200])
    } else {
        Tensor::<3>::from_data(x_wide.slice(s![.., .., 1536..3200]).to_data(), dev)
    };
    let w = Tensor::<3>::from_data(w.to_data(), dev);
    let x = if permuted {
        x_tc.permute([0, 2, 1])
    } else {
        Tensor::<3>::from_data(x_tc.permute([0, 2, 1]).to_data(), dev) // contiguous copy
    }
    .pad([(0, 0), (0, 0), (3, 0)], PadMode::Constant(0.0));
    let b = match bias {
        Bias::None => None,
        Bias::Dense => Some(Tensor::<1>::full([out], 1.0, dev)),
        Bias::Expanded => Some(Tensor::<1>::full([1], 1.0, dev).expand([out as i64])),
    };
    let channels = w.dims()[0] / 3;
    conv1d(x, w, b, ConvOptions::new([1], [0], [1], channels))
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()
}

fn main() {
    let (batch, len, channels, mult, kernel) = (2, 61, 1664, 3, 4);
    let flex = Device::flex();
    let metal = Device::metal();
    let dist = Distribution::Uniform(-1.0, 1.0);
    let x = Tensor::<3>::random([batch, len, 3224], dist, &flex);
    let w = Tensor::<3>::random([channels * mult, 1, kernel], dist, &flex);
    // Bias kinds to run, in order, from the command line (default: the failing order).
    // The Metal result for an expanded bias depends on which conv ran before it in the process.
    let order: Vec<Bias> = std::env::args()
        .skip(1)
        .map(|a| match a.as_str() {
            "none" => Bias::None,
            "dense" => Bias::Dense,
            "expanded" => Bias::Expanded,
            other => panic!("unknown bias kind {other} (none, dense, expanded)"),
        })
        .collect();
    let order = if order.is_empty() {
        vec![Bias::None, Bias::Expanded]
    } else {
        order
    };
    for bias in order {
        let a = build(&flex, &x, &w, true, true, bias, channels * mult);
        let b = build(&metal, &x, &w, true, true, bias, channels * mult);
        let max = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max);
        let bad = a
            .iter()
            .zip(&b)
            .filter(|(p, q)| (*p - *q).abs() > 1e-4)
            .count();
        println!(
            "bias {bias:9?}: max|d| {max:.3e}, {bad}/{} outputs differ from flex",
            a.len()
        );
    }
}
