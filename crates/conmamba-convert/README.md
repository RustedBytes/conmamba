# conmamba-convert

Converts the ConMamba-uk ONNX export (`onnx/model.int8w32.onnx` of
[Yehor/conmamba-uk-107m-long](https://huggingface.co/Yehor/conmamba-uk-107m-long)) into Rust code and Burnpack
weights for [Burn](https://burn.dev), with [`burn-onnx`](https://crates.io/crates/burn-onnx). Its output is what
the [`conmamba`](https://crates.io/crates/conmamba) crate ships (`src/generated/conmamba.rs`) and loads
(`conmamba.bpk`).

**You only need this tool to regenerate those files**, for example after changing a rewrite or upgrading Burn. To
transcribe audio, use the `conmamba` crate or the `conmamba-cli` program with the
[published weights](https://huggingface.co/Yehor/conmamba-uk-107m-long-burn).

```mermaid
flowchart LR
    A["model.int8w32.onnx"] --> B["graph rewrites"] --> C["burn-onnx"] --> D["code rewrite"] --> E["conmamba.rs"]
    C --> F["conmamba.bpk"]
```

## Usage

```sh
cargo install --git https://github.com/RustedBytes/conmamba-rust conmamba-convert   # not yet on crates.io

# The source model repository is private: set HF_TOKEN to a token with access.
hf download Yehor/conmamba-uk-107m-long onnx/model.int8w32.onnx --local-dir .
conmamba-convert onnx/model.int8w32.onnx --out-dir model   # model/conmamba.rs, model/conmamba.bpk (430 MB)
```

In a checkout of the repository, copy `model/conmamba.rs` to `crates/conmamba/src/generated/conmamba.rs`. The
weights and the code must come from the same run: `ConMamba::from_file` rejects weights that do not fit the code.

| Option | |
|---|---|
| `--out-dir DIR` | output directory (default `model`) |
| `--embed-weights` | embed the weights in the generated code instead of writing `conmamba.bpk` |
| `--save-rewritten FILE` | also save the rewritten ONNX (standard operators only, float weights), e.g. to compare with ONNX Runtime |
| `--debug-graph`, `--no-simplify`, `-v` / `-vv` | burn-onnx debugging: dump the graph, skip simplification, log more |

## Graph rewrites

burn-onnx (as of 0.22) cannot import four constructs of this export, and a fifth used to trip a Burn Metal bug, so
the ONNX graph is rewritten before conversion (`src/rewrite.rs`). All rewrites are exact:

| Construct | Rewrite |
|---|---|
| 50 × `com.microsoft::MatMulNBits` (8-bit weights, blocks of 32) | `MatMul` on dequantised float weights `(q - zero_point) * scale`, plus `Add` for a bias; burn-onnx fuses them into `Linear` layers |
| 6 × `SplitToSequence` with a runtime chunk size, read by `SequenceAt` | `Split(num_outputs = 2)` |
| `DFT` with `dft_length = Shape(signal)[axis]` | input dropped (that is the default) |
| 6 × `Clip(min = 0, max = inf)` | infinite bound dropped (burn-onnx cannot write `inf` literals) |
| 12 × `Conv` with bias `Expand(0, [C])`: PyTorch's export of a convolution without bias | bias dropped; saves an add and avoids [burn#7034](https://github.com/tracel-ai/burn/issues/7034) on Metal before Burn's fix |

Because the weights are dequantised, `conmamba.bpk` holds float32 weights (430 MB, against 138 MB for the int8
ONNX). The maths equals ONNX Runtime's `MatMulNBits` at `accuracy_level` 0: the converted model matches ONNX
Runtime on that setting to within 7e-5 in log-probability.

## Code rewrite

The export computes each Mamba-2 layer's scan in quadratic form: a `T × T` decay matrix and a `C Bᵀ` product for
each of the 24 heads, though B and C are shared by all heads. After burn-onnx has generated the code, the converter
replaces this, in all 6 layers, with a call to `ssd_chunked` (`src/ssd_chunked.rs`). That is Mamba-2's chunked
"SSD" algorithm: dense blocks inside chunks of 64 steps, a state carried between chunks, and `C Bᵀ` computed once.
Cost becomes linear in the length; on the CPU, 30 s pieces became about 20% faster. The output matches the quadratic
form to within 1.3e-4, with the same best class on every frame.

The pass (`src/ssd.rs`) works on the generated statements: it follows their dataflow from the scan's einsums back
to its inputs, checks every link, deletes the code that becomes dead, and stops with an error rather than guess if
the code does not have the expected shape. In one layer the scan straddles two generated submodules; there the
first submodule returns the per-head decay rate instead of the `T × T` matrix.

## License

The code is Apache-2.0. The model it converts, and the converted weights, are licensed for **research use only**;
see the [model card](https://huggingface.co/Yehor/conmamba-uk-107m-long).
