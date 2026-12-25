# conmamba-rust

Run [ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long) (Ukrainian/Russian/English
CTC speech recognition) in pure Rust with [Burn](https://burn.dev), no ONNX Runtime.

| Crate | Binary | What it does |
|---|---|---|
| `converter/` | `conmamba-convert` | `onnx/model.int8w32.onnx` → `model/conmamba.rs` (Burn code) + `model/conmamba.bpk` (weights), with `burn-onnx` |
| `inference/` | `conmamba-infer` | compiles in the generated model; WAV in, greedy CTC transcript with `<uk>`/`<ru>`/`<en>` tags out |

## Usage

```sh
# 1. Model and tokenizer (the repository is private: set HF_TOKEN)
hf download Yehor/conmamba-uk-107m-long onnx/model.int8w32.onnx tokenizer.model --local-dir .

# 2. Convert (writes model/conmamba.rs and model/conmamba.bpk, ~430 MB)
cargo run --release -p conmamba-convert -- onnx/model.int8w32.onnx --out-dir model

# 3. Build and transcribe 16 kHz WAV files
cargo run --release -p conmamba-infer -- audio.wav --tokenizer tokenizer.model --verbose
```

```
audio.wav	<uk> Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

The inference crate's `build.rs` includes `model/conmamba.rs` (or `$CONMAMBA_MODEL_DIR/conmamba.rs`), so run the
converter before building it.

### Options

`conmamba-infer`:
- `--weights model/conmamba.bpk`, `--tokenizer tokenizer.model`
- `--device flex|cpu|metal|wgpu|cuda`: backends are cargo features of `conmamba-infer` (`flex`, the pure-Rust CPU
  backend, is the default). Example: `cargo run --release -p conmamba-infer --features metal -- --device metal ...`
- `--max-seconds 30`: the exported graph computes the Mamba scan in quadratic form (memory grows with the square of
  the length), so longer recordings are cut into pieces at the quietest 50 ms of the last 5 s before the limit.
  `0` feeds whole files. For best accuracy cut at pauses yourself (e.g. with a VAD) so each piece gets its own
  language tag.
- `--dump-log-probs DIR`: write the raw log-probabilities (frames x 1804 float32) for comparison with ONNX Runtime.

Audio must be 16 kHz WAV (int or float samples; channels are averaged). Resample with
`ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.

`conmamba-convert`: `--out-dir`, `--embed-weights` (weights inside the generated code), `--save-rewritten FILE`
(the standard-ops ONNX handed to burn-onnx), `--debug-graph`, `--no-simplify`, `-v`/`-vv`.

## What the converter rewrites

burn-onnx 0.22 cannot import four constructs of this export, and a fifth trips a Burn Metal bug, so the converter
rewrites the ONNX graph first (`converter/src/rewrite.rs`). All rewrites are exact:

| Construct | Rewrite |
|---|---|
| 50 × `com.microsoft::MatMulNBits` (8-bit weights, blocks of 32) | `MatMul` on dequantised float weights `(q - zero_point) * scale`, plus `Add` for a bias. burn-onnx then fuses them into `Linear` layers. |
| 6 × `SplitToSequence` with a runtime chunk size (the bidirectional mixer splits `[forward; backward]` by batch size) + `SequenceAt` | `Split(num_outputs = 2)` |
| `DFT` with `dft_length = Shape(signal)[axis]` (the log-mel front end) | input dropped: that is the default |
| 6 × `Clip(min = 0, max = inf)` | infinite bound dropped (burn-onnx cannot emit `inf` literals) |
| 12 × `Conv` with bias `Expand(0, [C])` (PyTorch's export of a convolution without bias) | bias dropped. Besides saving an add, this avoids a Burn 0.22.1 Metal bug (below) |

Because the weights are dequantised, `conmamba.bpk` holds float32 weights (430 MB, against 138 MB for the int8
ONNX). The maths is the same as ONNX Runtime's `MatMulNBits` with `accuracy_level` 0; the exported model asks for
level 4, which also rounds activations to int8 per block.

## Verification

On three synthetic clips (uk, ru, en; 2.5-5.4 s), log-probabilities from `conmamba-infer` (flex backend) against
ONNX Runtime 1.32.0 on CPU:

| Reference | max abs diff | mean abs diff | argmax agreement |
|---|---:|---:|---:|
| ORT, original `model.int8w32.onnx`, `accuracy_level` 0 | ≤ 7.3e-5 | ≤ 8.5e-6 | 100% |
| ORT, rewritten ONNX (`--save-rewritten`) | ≤ 6.9e-5 | ≤ 8.7e-6 | 100% |
| ORT, original `model.int8w32.onnx`, as shipped (level 4) | ≤ 0.56 | ≤ 0.052 | 99.3-100% |

## Backends and speed

Apple M2 (8 cores, 8 GB), release build, clips of 5, 10 and 30 s (30 s is the default `--max-seconds` piece), one
warm-up run then 3 timed runs in the same process; median real-time factor (processing time / audio length):

| Backend | 5 s | 10 s | 30 s | Peak RSS | Matches flex |
|---|---:|---:|---:|---:|---|
| `flex` (pure-Rust CPU, default) | 0.271 | 0.280 | 0.318 | 0.6 / 0.75 / 1.17 GB | reference |
| `metal` (GPU) | 0.099 | 0.167 | 0.227 | 0.39 GB (GPU memory not counted) | max abs diff ≤ 1.6e-4, same argmax on every frame |
| `cpu` (CubeCL) | | | | | does not build |

- Metal's first call compiles its kernels (warm-up RTF 0.3-0.5): run one throwaway utterance first in a service.
  Its run-to-run spread is wider (30 s: 0.19-0.31).
- `cpu` fails to compile with burn 0.22.1: `cubecl-llvm` 0.11.4 enables `llvm-sys`'s `disable-alltargets-init`, which
  removes functions `pliron-llvm` 0.19.0 calls (also with Homebrew `llvm@23` via `LLVM_SYS_231_PREFIX`).

### The Metal convolution bug

Burn 0.22.1's Metal `conv1d` with an *expanded* (stride-0) bias, e.g. `Tensor::full([1], b).expand([C])`, gives wrong
results: only output channel 0 gets the right bias, the others read past the 1-element buffer. It happens when that
conv runs before any dense-bias conv of the same shape in the process (a dense-bias conv first makes it come out
right), which points at the kernel cache. Before rewrite 5, every Attentive Mamba layer's local-attention conv hit
it and Metal transcripts were wrong ("The Q Bwn Fox"); flex was not affected.

Repro: `cargo run --release -p conmamba-infer --features flex,metal --example conv_repro -- none expanded`.

### Comparing backends layer by layer

`inference/examples/backend_diff.rs` runs an instrumented copy of the generated model on flex and Metal and lists
the first intermediate tensors that differ (this is how the conv bug was found):

```sh
python3 tools/instrument_probes.py model/conmamba.rs /tmp/conmamba_probed.rs
CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs \
  cargo run --release -p conmamba-infer --features flex,metal --example backend_diff -- model/conmamba.bpk audio.wav
```

It holds one trace (as f32) at a time; peak memory is about 0.65 GB for 2.5 s of audio and 1.8 GB for 5.4 s.

## Tests

```sh
cargo test --release   # needs model/conmamba.rs to exist (the inference crate includes it)
```
