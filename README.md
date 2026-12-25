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

burn-onnx 0.22 cannot import four constructs of this export, so the converter rewrites the ONNX graph first
(`converter/src/rewrite.rs`). All rewrites are exact:

| Construct | Rewrite |
|---|---|
| 50 × `com.microsoft::MatMulNBits` (8-bit weights, blocks of 32) | `MatMul` on dequantised float weights `(q - zero_point) * scale`, plus `Add` for a bias. burn-onnx then fuses them into `Linear` layers. |
| 6 × `SplitToSequence` with a runtime chunk size (the bidirectional mixer splits `[forward; backward]` by batch size) + `SequenceAt` | `Split(num_outputs = 2)` |
| `DFT` with `dft_length = Shape(signal)[axis]` (the log-mel front end) | input dropped: that is the default |
| 6 × `Clip(min = 0, max = inf)` | infinite bound dropped (burn-onnx cannot emit `inf` literals) |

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

Speed (Apple Silicon, `flex` backend, release build, one measurement per clip): real-time factor about 0.3
(0.28-0.39 on the short clips, 0.32 on a 66 s file cut into three pieces). Other backends were not measured.

## Tests

```sh
cargo test --release   # needs model/conmamba.rs to exist (the inference crate includes it)
```
