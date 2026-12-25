//! ONNX graph rewrites that run before burn-onnx sees the model.
//!
//! The ConMamba-uk ONNX exports contain two things burn-onnx 0.22 cannot import:
//!
//! 1. `com.microsoft::MatMulNBits`: ONNX Runtime's block-quantised linear layer
//!    (`model.int8w32.onnx`: 8-bit weights in blocks of 32, float activations).
//!    It is rewritten to a standard `MatMul` (plus `Add` for a bias) on the exactly
//!    dequantised float weights `W[k, n] = (q[n, k] - zero_point[n, k / block]) * scale[n, k / block]`.
//!    Only the storage format changes; the maths is the same as the reference
//!    implementation with `accuracy_level` 0 (ORT's level 4 additionally rounds the
//!    activations to int8 per block, so ORT outputs differ slightly from both).
//!
//! 2. `SplitToSequence` whose chunk size is a runtime value, read back with `SequenceAt`.
//!    The bidirectional mixer runs once on `concat([x, reverse(x)], batch)` and splits the
//!    result back into its two halves by the batch size. burn-onnx rewrites a constant
//!    split itself, but not this one. With chunk size `B` on an axis of length `n * B`,
//!    the sequence is exactly `n` equal chunks, so `SplitToSequence` + `SequenceAt(i)` is
//!    `Split(num_outputs = n)` output `i`. `n` is taken from the largest `SequenceAt` index.
//!    That rests on the chunk size dividing the axis evenly into `n` parts, which holds for
//!    this model (the axis is `[forward; backward]`, the chunk is the batch size); the
//!    rewrite logs every node it touches and the inference output can be checked against
//!    ONNX Runtime.
//!
//! 3. `DFT` whose `dft_length` is computed as `Squeeze(Shape(signal)[axis])`, the length of
//!    the transformed axis, which is also the operator's default. burn-onnx needs it to be a
//!    compile-time constant, so the input is dropped; this is exactly equivalent.
//!
//! 4. `Clip` with an infinite constant bound (`clamp(min=0)` exports `max = inf`). burn-onnx
//!    writes bounds as float literals and cannot write infinity; an infinite bound is the same
//!    as no bound, so the input is dropped.
//!
//! 5. `Conv` whose bias is a zero scalar broadcast to the channel count
//!    (`Expand(Cast(0), [C])`, how PyTorch exports a convolution without bias). Adding zero
//!    changes nothing, so the bias input is dropped. Besides saving work, this avoids a
//!    Burn Metal (0.22.1) bug: its convolution reads an *expanded* (stride-0) bias as if it
//!    were dense, so all channels but the first get the wrong (out-of-bounds) bias values.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail, ensure};
use onnx_ir::{AttributeProto, AttributeType, GraphProto, ModelProto, NodeProto, TensorProto};

const DT_FLOAT: i32 = 1;
const DT_UINT8: i32 = 2;
const DT_INT64: i32 = 7;

#[derive(Debug, Default)]
pub(crate) struct Report {
    pub(crate) matmul_nbits: usize,
    pub(crate) split_to_sequence: usize,
    pub(crate) dft_length: usize,
    pub(crate) clip_bounds: usize,
    pub(crate) zero_conv_bias: usize,
}

pub(crate) fn rewrite(model: &mut ModelProto) -> Result<Report> {
    let graph = model.graph.as_mut().context("model has no graph")?;
    let report = Report {
        matmul_nbits: rewrite_matmul_nbits(graph)?,
        split_to_sequence: rewrite_dynamic_split_to_sequence(graph)?,
        dft_length: drop_redundant_dft_length(graph),
        clip_bounds: drop_infinite_clip_bounds(graph),
        zero_conv_bias: drop_zero_conv_bias(graph),
    };
    drop_unused_initializers(graph);
    Ok(report)
}

// ---------------------------------------------------------------------------------------------
// MatMulNBits
// ---------------------------------------------------------------------------------------------

fn rewrite_matmul_nbits(graph: &mut GraphProto) -> Result<usize> {
    let mut inits: HashMap<String, usize> = graph
        .initializer
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();
    let mut new_nodes = Vec::with_capacity(graph.node.len());
    let mut count = 0;

    for node in std::mem::take(&mut graph.node) {
        let is_nbits = node.op_type == "MatMulNBits" && node.domain == "com.microsoft";
        if !is_nbits {
            new_nodes.push(node);
            continue;
        }
        let weight_name = format!("{}__dequantized", node.input[1]);
        if !inits.contains_key(&weight_name) {
            let weight = dequantize_nbits(&node, graph, &inits)
                .with_context(|| format!("MatMulNBits node '{}'", node.name))?;
            let mut t = weight;
            t.name = weight_name.clone();
            inits.insert(weight_name.clone(), graph.initializer.len());
            graph.initializer.push(t);
        }

        let out = node.output[0].clone();
        let bias = node.input.get(5).filter(|s| !s.is_empty()).cloned();
        let matmul_out = if bias.is_some() {
            format!("{out}__nobias")
        } else {
            out.clone()
        };
        new_nodes.push(simple_node(
            &format!("{}__matmul", node.name),
            "MatMul",
            vec![node.input[0].clone(), weight_name],
            vec![matmul_out.clone()],
        ));
        if let Some(bias) = bias {
            new_nodes.push(simple_node(
                &format!("{}__bias", node.name),
                "Add",
                vec![matmul_out, bias],
                vec![out],
            ));
        }
        count += 1;
    }
    graph.node = new_nodes;
    Ok(count)
}

/// Returns the float weight as a `[K, N]` tensor (right operand of `MatMul`).
fn dequantize_nbits(
    node: &NodeProto,
    graph: &GraphProto,
    inits: &HashMap<String, usize>,
) -> Result<TensorProto> {
    let attr_i = |name: &str| node.attribute.iter().find(|a| a.name == name).map(|a| a.i);
    let k = usize::try_from(attr_i("K").context("missing attribute K")?)?;
    let n = usize::try_from(attr_i("N").context("missing attribute N")?)?;
    let bits = usize::try_from(attr_i("bits").unwrap_or(4))?;
    let block = usize::try_from(attr_i("block_size").context("missing attribute block_size")?)?;
    ensure!(matches!(bits, 2 | 4 | 8), "unsupported bits = {bits}");
    ensure!(
        block >= 16 && block.is_power_of_two(),
        "unsupported block_size = {block}"
    );
    if node.input.get(4).is_some_and(|s| !s.is_empty()) {
        bail!("g_idx input (act-order) is not supported");
    }

    let init = |idx: usize| -> Result<&TensorProto> {
        let name = &node.input[idx];
        let i = inits
            .get(name)
            .with_context(|| format!("input '{name}' is not a constant initializer"))?;
        Ok(&graph.initializer[*i])
    };

    let n_blocks = k.div_ceil(block);
    let blob = block * bits / 8;
    let per_byte = 8 / bits;
    let mask = (1u16 << bits) - 1;

    let q = init(1)?;
    ensure!(q.data_type == DT_UINT8, "quantized weight must be uint8");
    let q = raw(q)?;
    ensure!(
        q.len() == n * n_blocks * blob,
        "weight has {} bytes, expected {}",
        q.len(),
        n * n_blocks * blob
    );

    let scales_t = init(2)?;
    ensure!(
        scales_t.data_type == DT_FLOAT,
        "only float scales are supported"
    );
    let scales = f32s(scales_t)?;
    ensure!(
        scales.len() == n * n_blocks,
        "scales have {} values, expected {}",
        scales.len(),
        n * n_blocks
    );

    // zero_points: absent -> 2^(bits-1); uint8 packed like the weights (rows padded to whole bytes);
    // or float, one per block.
    let default_zp = f32::from(1u16 << (bits - 1));
    let zp: Box<dyn Fn(usize, usize) -> f32> = match node.input.get(3).filter(|s| !s.is_empty()) {
        None => Box::new(move |_, _| default_zp),
        Some(_) => {
            let t = init(3)?;
            match t.data_type {
                DT_UINT8 => {
                    let bytes = raw(t)?.to_vec();
                    let row = (n_blocks * bits).div_ceil(8);
                    ensure!(
                        bytes.len() == n * row,
                        "zero_points have {} bytes, expected {}",
                        bytes.len(),
                        n * row
                    );
                    Box::new(move |col, b| {
                        let byte = bytes[col * row + b / per_byte];
                        f32::from((u16::from(byte) >> (bits * (b % per_byte))) & mask)
                    })
                }
                DT_FLOAT => {
                    let v = f32s(t)?;
                    ensure!(
                        v.len() == n * n_blocks,
                        "float zero_points have {} values",
                        v.len()
                    );
                    Box::new(move |col, b| v[col * n_blocks + b])
                }
                other => bail!("unsupported zero_points type {other}"),
            }
        }
    };

    let mut w = vec![0f32; k * n];
    for col in 0..n {
        for b in 0..n_blocks {
            let scale = scales[col * n_blocks + b];
            let z = zp(col, b);
            let base = (col * n_blocks + b) * blob;
            for j in 0..block {
                let row = b * block + j;
                if row >= k {
                    break; // K is padded up to whole blocks
                }
                let byte = q[base + j / per_byte];
                let v = (u16::from(byte) >> (bits * (j % per_byte))) & mask;
                w[row * n + col] = (f32::from(v) - z) * scale;
            }
        }
    }

    let mut t = TensorProto::new();
    t.data_type = DT_FLOAT;
    t.dims = vec![k as i64, n as i64];
    t.raw_data = w
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<u8>>()
        .into();
    Ok(t)
}

// ---------------------------------------------------------------------------------------------
// SplitToSequence with a runtime chunk size
// ---------------------------------------------------------------------------------------------

fn rewrite_dynamic_split_to_sequence(graph: &mut GraphProto) -> Result<usize> {
    let graph_outputs: HashSet<String> = graph.output.iter().map(|o| o.name.clone()).collect();
    let constants = constant_values(graph);
    let mut readers: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, n) in graph.node.iter().enumerate() {
        for input in &n.input {
            readers.entry(input.clone()).or_default().push(i);
        }
    }

    let mut remove: HashSet<usize> = HashSet::new();
    let mut replace: HashMap<usize, Vec<NodeProto>> = HashMap::new();

    for (si, node) in graph.node.iter().enumerate() {
        if node.op_type != "SplitToSequence" || !node.domain.is_empty() {
            continue;
        }
        let Some(split) = node.input.get(1).filter(|s| !s.is_empty()) else {
            continue;
        };
        if constants.contains_key(split) {
            continue; // constant split sizes are handled by burn-onnx itself
        }
        let seq = &node.output[0];
        if graph_outputs.contains(seq) {
            bail!(
                "SplitToSequence '{}': sequence is a graph output",
                node.name
            );
        }
        let mut picks = Vec::new(); // (reader node index, position)
        for &ri in readers.get(seq).map(Vec::as_slice).unwrap_or_default() {
            let r = &graph.node[ri];
            ensure!(
                r.op_type == "SequenceAt",
                "SplitToSequence '{}': read by {} (only SequenceAt is supported)",
                node.name,
                r.op_type
            );
            let pos = r
                .input
                .get(1)
                .and_then(|p| constants.get(p))
                .copied()
                .flatten()
                .with_context(|| format!("SequenceAt '{}': position is not a constant", r.name))?;
            ensure!(
                pos >= 0,
                "SequenceAt '{}': negative position {pos} with a runtime chunk size",
                r.name
            );
            picks.push((ri, pos as usize));
        }
        let Some(chunks) = picks.iter().map(|(_, p)| p + 1).max() else {
            continue;
        };
        let axis = node
            .attribute
            .iter()
            .find(|a| a.name == "axis")
            .map_or(0, |a| a.i);

        let mut outputs: Vec<String> = (0..chunks)
            .map(|i| format!("{}__chunk{i}", node.name))
            .collect();
        let mut extra = Vec::new();
        let mut claimed = vec![false; chunks];
        for &(ri, pos) in &picks {
            let reader_out = graph.node[ri].output[0].clone();
            if !claimed[pos] {
                claimed[pos] = true;
                outputs[pos] = reader_out;
            } else {
                extra.push(simple_node(
                    &format!("{}__alias", graph.node[ri].name),
                    "Identity",
                    vec![outputs[pos].clone()],
                    vec![reader_out],
                ));
            }
            remove.insert(ri);
        }

        let mut split_node = simple_node(
            &format!("{}__split", node.name),
            "Split",
            vec![node.input[0].clone()],
            outputs,
        );
        split_node.attribute.push(int_attr("axis", axis));
        split_node
            .attribute
            .push(int_attr("num_outputs", chunks as i64));
        eprintln!(
            "  rewrite: {} (runtime chunk size '{split}') -> Split into {chunks} equal parts",
            node.name
        );
        let mut nodes = vec![split_node];
        nodes.extend(extra);
        replace.insert(si, nodes);
    }

    let count = replace.len();
    let old = std::mem::take(&mut graph.node);
    for (i, n) in old.into_iter().enumerate() {
        if let Some(nodes) = replace.remove(&i) {
            graph.node.extend(nodes);
        } else if !remove.contains(&i) {
            graph.node.push(n);
        }
    }
    Ok(count)
}

/// Every constant value in the graph (initializers and `Constant` outputs), with its value
/// when it is an int64 scalar.
fn constant_values(graph: &GraphProto) -> HashMap<String, Option<i64>> {
    let scalar = |t: &TensorProto| -> Option<i64> {
        if t.data_type != DT_INT64 || t.dims.iter().product::<i64>() != 1 {
            return None;
        }
        t.int64_data.first().copied().or_else(|| {
            let b = t.raw_data.get(..8)?;
            Some(i64::from_le_bytes(b.try_into().ok()?))
        })
    };
    let mut out: HashMap<String, Option<i64>> = graph
        .initializer
        .iter()
        .map(|t| (t.name.clone(), scalar(t)))
        .collect();
    for n in graph.node.iter().filter(|n| n.op_type == "Constant") {
        let v = n
            .attribute
            .iter()
            .find(|a| a.name == "value")
            .and_then(|a| a.t.as_ref())
            .and_then(scalar);
        out.insert(n.output[0].clone(), v);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// DFT with dft_length = signal length
// ---------------------------------------------------------------------------------------------

fn drop_redundant_dft_length(graph: &mut GraphProto) -> usize {
    let producer: HashMap<String, usize> = graph
        .node
        .iter()
        .enumerate()
        .flat_map(|(i, n)| n.output.iter().map(move |o| (o.clone(), i)))
        .collect();
    let constants = constant_values(graph);
    let int_attr_of =
        |n: &NodeProto, name: &str| n.attribute.iter().find(|a| a.name == name).map(|a| a.i);

    let mut targets = Vec::new();
    for (i, dft) in graph.node.iter().enumerate() {
        if dft.op_type != "DFT" || !dft.domain.is_empty() {
            continue;
        }
        let Some(len) = dft.input.get(1).filter(|s| !s.is_empty()) else {
            continue;
        };
        // Opset >= 20 takes the axis as input 2; earlier opsets as an attribute (default 1).
        let axis = match dft.input.get(2).filter(|s| !s.is_empty()) {
            Some(a) => match constants.get(a).copied().flatten() {
                Some(v) => v,
                None => continue,
            },
            None => int_attr_of(dft, "axis").unwrap_or(1),
        };
        let Some(squeeze) = producer.get(len).map(|&p| &graph.node[p]) else {
            continue;
        };
        if squeeze.op_type != "Squeeze" {
            continue;
        }
        let Some(shape) = producer.get(&squeeze.input[0]).map(|&p| &graph.node[p]) else {
            continue;
        };
        let start = int_attr_of(shape, "start").unwrap_or(0);
        let end = int_attr_of(shape, "end");
        let same_axis = axis >= 0 && start == axis && end == Some(axis + 1);
        if shape.op_type == "Shape" && shape.input[0] == dft.input[0] && same_axis {
            targets.push(i);
        }
    }
    for &i in &targets {
        let dft = &mut graph.node[i];
        dft.input[1] = String::new(); // optional input left empty: defaults to the axis length
        while dft.input.last().is_some_and(String::is_empty) {
            dft.input.pop();
        }
        eprintln!(
            "  rewrite: {} dft_length = signal length along axis -> default",
            dft.name
        );
    }
    targets.len()
}

// ---------------------------------------------------------------------------------------------
// Clip with infinite bounds
// ---------------------------------------------------------------------------------------------

fn drop_infinite_clip_bounds(graph: &mut GraphProto) -> usize {
    let edits: Vec<(usize, bool, bool)> = {
        let g: &GraphProto = graph;
        let producer: HashMap<&str, &NodeProto> = g
            .node
            .iter()
            .flat_map(|n| n.output.iter().map(move |o| (o.as_str(), n)))
            .collect();
        let inits: HashMap<&str, &TensorProto> =
            g.initializer.iter().map(|t| (t.name.as_str(), t)).collect();
        let bound = |n: &NodeProto, i: usize| {
            n.input
                .get(i)
                .filter(|s| !s.is_empty())
                .and_then(|s| float_scalar(s, &producer, &inits))
        };
        g.node
            .iter()
            .enumerate()
            .filter(|(_, n)| n.op_type == "Clip" && n.domain.is_empty())
            .map(|(i, n)| {
                (
                    i,
                    bound(n, 1) == Some(f32::NEG_INFINITY),
                    bound(n, 2) == Some(f32::INFINITY),
                )
            })
            .filter(|&(_, lo, hi)| lo || hi)
            .collect()
    };
    for &(i, min_inf, max_inf) in &edits {
        let n = &mut graph.node[i];
        if min_inf {
            n.input[1] = String::new();
        }
        if max_inf {
            n.input[2] = String::new();
        }
        while n.input.last().is_some_and(String::is_empty) {
            n.input.pop();
        }
    }
    edits.len()
}

fn drop_zero_conv_bias(graph: &mut GraphProto) -> usize {
    let targets: Vec<usize> = {
        let g: &GraphProto = graph;
        let producer: HashMap<&str, &NodeProto> = g
            .node
            .iter()
            .flat_map(|n| n.output.iter().map(move |o| (o.as_str(), n)))
            .collect();
        let inits: HashMap<&str, &TensorProto> =
            g.initializer.iter().map(|t| (t.name.as_str(), t)).collect();
        let is_zero = |name: &str| -> bool {
            // A broadcast scalar: Expand(scalar, shape); otherwise a plain constant scalar.
            let scalar = match producer.get(name) {
                Some(n) if n.op_type == "Expand" => n.input[0].as_str(),
                _ => name,
            };
            float_scalar(scalar, &producer, &inits) == Some(0.0)
        };
        g.node
            .iter()
            .enumerate()
            .filter(|(_, n)| n.op_type == "Conv" && n.domain.is_empty())
            .filter(|(_, n)| n.input.get(2).is_some_and(|b| !b.is_empty() && is_zero(b)))
            .map(|(i, _)| i)
            .collect()
    };
    for &i in &targets {
        graph.node[i].input.truncate(2);
    }
    targets.len()
}

/// Value of a float scalar constant, looking through float -> float `Cast`s.
fn float_scalar(
    name: &str,
    producer: &HashMap<&str, &NodeProto>,
    inits: &HashMap<&str, &TensorProto>,
) -> Option<f32> {
    let mut name = name;
    for _ in 0..8 {
        let t = match producer.get(name) {
            None => *inits.get(name)?,
            Some(n) if n.op_type == "Constant" => n
                .attribute
                .iter()
                .find(|a| a.name == "value")
                .and_then(|a| a.t.as_ref())?,
            Some(n)
                if n.op_type == "Cast"
                    && n.attribute
                        .iter()
                        .any(|a| a.name == "to" && a.i == i64::from(DT_FLOAT)) =>
            {
                name = &n.input[0];
                continue;
            }
            Some(_) => return None,
        };
        if t.data_type != DT_FLOAT || t.dims.iter().product::<i64>() != 1 {
            return None;
        }
        return f32s(t).ok()?.first().copied();
    }
    None
}

// ---------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------

fn drop_unused_initializers(graph: &mut GraphProto) {
    let used: HashSet<&str> = graph
        .node
        .iter()
        .flat_map(|n| n.input.iter().map(String::as_str))
        .chain(graph.output.iter().map(|o| o.name.as_str()))
        .collect();
    let keep: Vec<bool> = graph
        .initializer
        .iter()
        .map(|t| used.contains(t.name.as_str()))
        .collect();
    let mut i = 0;
    graph.initializer.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

fn simple_node(name: &str, op: &str, inputs: Vec<String>, outputs: Vec<String>) -> NodeProto {
    let mut n = NodeProto::new();
    n.name = name.to_string();
    n.op_type = op.to_string();
    n.input = inputs;
    n.output = outputs;
    n
}

fn int_attr(name: &str, v: i64) -> AttributeProto {
    let mut a = AttributeProto::new();
    a.name = name.to_string();
    a.type_ = AttributeType::INT.into();
    a.i = v;
    a
}

fn raw(t: &TensorProto) -> Result<&[u8]> {
    ensure!(
        t.external_data.is_empty(),
        "tensor '{}' uses external data",
        t.name
    );
    if !t.raw_data.is_empty() {
        return Ok(&t.raw_data);
    }
    // uint8 values may also be stored widened in int32_data; not produced by ORT's quantizer.
    bail!("tensor '{}' has no raw_data", t.name)
}

fn f32s(t: &TensorProto) -> Result<Vec<f32>> {
    if !t.float_data.is_empty() {
        return Ok(t.float_data.clone());
    }
    let b = raw(t)?;
    ensure!(b.len() % 4 == 0, "tensor '{}' has a partial float", t.name);
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, dt: i32, dims: &[i64], raw: Vec<u8>) -> TensorProto {
        let mut t = TensorProto::new();
        t.name = name.into();
        t.data_type = dt;
        t.dims = dims.to_vec();
        t.raw_data = raw.into();
        t
    }

    fn nbits_node(bits: i64, k: i64, n: i64, block: i64, zp: bool) -> NodeProto {
        let mut inputs = vec!["a".into(), "q".into(), "s".into()];
        if zp {
            inputs.push("zp".into());
        }
        let mut node = simple_node("mm", "MatMulNBits", inputs, vec!["y".into()]);
        node.domain = "com.microsoft".into();
        for (k_, v) in [("K", k), ("N", n), ("bits", bits), ("block_size", block)] {
            node.attribute.push(int_attr(k_, v));
        }
        node
    }

    fn weights(t: &TensorProto) -> Vec<f32> {
        f32s(t).unwrap()
    }

    #[test]
    fn dequantizes_8bit_with_default_zero_point_and_padding() {
        // K = 20 is padded to one block of 32; N = 2.
        let (k, n, block) = (20usize, 2usize, 32usize);
        let mut q = vec![0u8; n * block];
        for col in 0..n {
            for j in 0..block {
                q[col * block + j] = (128 + j as i32 - col as i32 * 3) as u8;
            }
        }
        let scales = [0.5f32, 2.0];
        let mut g = GraphProto::new();
        g.initializer
            .push(tensor("q", DT_UINT8, &[n as i64, 1, block as i64], q));
        g.initializer.push(tensor(
            "s",
            DT_FLOAT,
            &[n as i64, 1],
            scales.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        let inits = g
            .initializer
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let w = dequantize_nbits(
            &nbits_node(8, k as i64, n as i64, block as i64, false),
            &g,
            &inits,
        )
        .unwrap();
        assert_eq!(w.dims, vec![k as i64, n as i64]);
        let w = weights(&w);
        for row in 0..k {
            assert_eq!(w[row * n], row as f32 * 0.5);
            assert_eq!(w[row * n + 1], (row as f32 - 3.0) * 2.0);
        }
    }

    #[test]
    fn dequantizes_4bit_with_packed_zero_points() {
        // K = 32 (two blocks of 16), N = 1; values 0..15 twice; zero points 3 and 9.
        let q: Vec<u8> = (0..16u8)
            .map(|i| (((2 * i + 1) % 16) << 4) | ((2 * i) % 16))
            .collect();
        let mut g = GraphProto::new();
        g.initializer.push(tensor("q", DT_UINT8, &[1, 2, 8], q));
        g.initializer.push(tensor(
            "s",
            DT_FLOAT,
            &[1, 2],
            [1f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        g.initializer
            .push(tensor("zp", DT_UINT8, &[1, 1], vec![9 << 4 | 3]));
        let inits = g
            .initializer
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        let w = weights(&dequantize_nbits(&nbits_node(4, 32, 1, 16, true), &g, &inits).unwrap());
        for (k, &v) in w.iter().enumerate() {
            let zp = if k < 16 { 3.0 } else { 9.0 };
            assert_eq!(v, (k % 16) as f32 - zp, "k = {k}");
        }
    }

    #[test]
    fn drops_expanded_zero_conv_bias_only() {
        let mut g = GraphProto::new();
        g.initializer
            .push(tensor("zero", DT_FLOAT, &[], 0f32.to_le_bytes().to_vec()));
        g.initializer
            .push(tensor("one", DT_FLOAT, &[], 1f32.to_le_bytes().to_vec()));
        g.initializer
            .push(tensor("shape", DT_INT64, &[1], 4i64.to_le_bytes().to_vec()));
        g.node.push(simple_node(
            "e0",
            "Expand",
            vec!["zero".into(), "shape".into()],
            vec!["b0".into()],
        ));
        g.node.push(simple_node(
            "e1",
            "Expand",
            vec!["one".into(), "shape".into()],
            vec!["b1".into()],
        ));
        g.node.push(simple_node(
            "c0",
            "Conv",
            vec!["x".into(), "w".into(), "b0".into()],
            vec!["y0".into()],
        ));
        g.node.push(simple_node(
            "c1",
            "Conv",
            vec!["x".into(), "w".into(), "b1".into()],
            vec!["y1".into()],
        ));
        assert_eq!(drop_zero_conv_bias(&mut g), 1);
        assert_eq!(g.node[2].input.len(), 2);
        assert_eq!(g.node[3].input.len(), 3);
    }

    #[test]
    fn rewrites_dynamic_split_to_sequence() {
        let mut g = GraphProto::new();
        let mut s = simple_node(
            "sts",
            "SplitToSequence",
            vec!["x".into(), "b".into()],
            vec!["seq".into()],
        );
        s.attribute.push(int_attr("axis", 0));
        g.node.push(s);
        g.initializer
            .push(tensor("one", DT_INT64, &[], 1i64.to_le_bytes().to_vec()));
        g.initializer
            .push(tensor("zero", DT_INT64, &[], 0i64.to_le_bytes().to_vec()));
        g.node.push(simple_node(
            "at1",
            "SequenceAt",
            vec!["seq".into(), "one".into()],
            vec!["bwd".into()],
        ));
        g.node.push(simple_node(
            "at0",
            "SequenceAt",
            vec!["seq".into(), "zero".into()],
            vec!["fwd".into()],
        ));
        assert_eq!(rewrite_dynamic_split_to_sequence(&mut g).unwrap(), 1);
        assert_eq!(g.node.len(), 1);
        let split = &g.node[0];
        assert_eq!(split.op_type, "Split");
        assert_eq!(split.output, vec!["fwd".to_string(), "bwd".to_string()]);
        assert!(
            split
                .attribute
                .iter()
                .any(|a| a.name == "num_outputs" && a.i == 2)
        );
    }
}
