# conmamba-convert

Converts the ConMamba-uk ONNX export (`onnx/model.int8w32.onnx` of
[Yehor/conmamba-uk-107m-long](https://huggingface.co/Yehor/conmamba-uk-107m-long)) to Burn code and Burnpack weights
with [`burn-onnx`](https://crates.io/crates/burn-onnx). Its output is what the
[`conmamba`](https://crates.io/crates/conmamba) crate ships (`src/generated/conmamba.rs`) and loads
(`conmamba.bpk`); you only need it to regenerate them.

```sh
cargo install conmamba-convert
conmamba-convert model.int8w32.onnx --out-dir model     # model/conmamba.rs, model/conmamba.bpk (430 MB)
```

## Graph rewrites

burn-onnx 0.22 cannot import four constructs of this export, and a fifth trips a Burn Metal bug, so the graph is
rewritten before conversion. All rewrites are exact:

| Construct | Rewrite |
|---|---|
| 50 × `com.microsoft::MatMulNBits` (8-bit weights, blocks of 32) | `MatMul` on dequantised float weights, plus `Add` for a bias (fused into `Linear` by burn-onnx) |
| 6 × `SplitToSequence` with a runtime chunk size, read by `SequenceAt` | `Split(num_outputs = 2)` |
| `DFT` with `dft_length = Shape(signal)[axis]` | input dropped (that is the default) |
| 6 × `Clip(min = 0, max = inf)` | infinite bound dropped (burn-onnx cannot write `inf` literals) |
| 12 × `Conv` with bias `Expand(0, [C])` | bias dropped; avoids [burn#7034](https://github.com/tracel-ai/burn/issues/7034) on Metal |

Because the weights are dequantised, `conmamba.bpk` holds float32 weights (430 MB, against 138 MB for the int8 ONNX).

## Code rewrite

The export computes each Mamba-2 layer's scan in quadratic form (a `T × T` decay matrix per head). After burn-onnx
has generated the code, the converter replaces it, in all 6 layers, by a call to `ssd_chunked`. This is the chunked
"SSD" algorithm of Mamba-2: dense blocks inside chunks of 64 steps and a state carried between chunks. Cost becomes
linear in the length, about 20% faster for 30 s on CPU. The output matches the quadratic form to within 1e-4.
`--quadratic-ssd` keeps the original; `--patch-code FILE.rs` applies the rewrite to generated code without
converting.

| Option | |
|---|---|
| `--out-dir DIR` | output directory (default `model`) |
| `--embed-weights` | embed the weights in the generated code |
| `--save-rewritten FILE` | also save the rewritten, standard-ops ONNX (e.g. to compare with ONNX Runtime) |
| `--quadratic-ssd` | keep the exported quadratic Mamba scan |
| `--patch-code FILE.rs` | only apply the chunked-scan rewrite to already generated code, in place |
| `--debug-graph`, `--no-simplify`, `-v`/`-vv` | burn-onnx debugging |

License: Apache-2.0. The model it converts is licensed for research use only.
