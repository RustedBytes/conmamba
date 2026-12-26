# conmamba-rust

Run [ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long) (Ukrainian/Russian/English
CTC speech recognition) in pure Rust with [Burn](https://burn.dev), no ONNX Runtime or Python.

| Crate | Kind | What it does |
|---|---|---|
| [`conmamba`](crates/conmamba) | library | the model, audio helpers, tokenizer and CTC decoding: `Transcriber::transcribe(&[f32]) -> Transcript` |
| [`conmamba-cli`](crates/conmamba-cli) | binary `conmamba` | WAV files in; text, per-language segments with times, or JSON Lines out |
| [`conmamba-convert`](crates/conmamba-convert) | binary | `onnx/model.int8w32.onnx` → Burn code + `conmamba.bpk` weights, with `burn-onnx` |
| `conmamba-devtools` | binaries, not published | `op_profile` (time per operation), `backend_diff` (layer-by-layer backend comparison), `conv_repro` (Metal bug repro) |

The generated network code is checked in (`crates/conmamba/src/generated/conmamba.rs`), so the library builds
without the converter. The weights (430 MB) are downloaded separately.

**License:** the code is Apache-2.0. The model weights are licensed for **research use only** (see the
[model card](https://huggingface.co/Yehor/conmamba-uk-107m-long)).

## Use the library

```toml
[dependencies]
conmamba = { git = "https://github.com/RustedBytes/conmamba-rust" }   # or "0.1" from crates.io
```

```rust
use conmamba::{ConMamba, Device, Tokenizer, Transcriber};

let model = ConMamba::from_file("conmamba.bpk", &Device::default())?;
let transcriber = Transcriber::new(model, Tokenizer::embedded()?)?;
let transcript = transcriber.transcribe(&samples)?; // 16 kHz mono f32
for s in &transcript.segments {
    println!("[{:.2}-{:.2}] {:?} {}", s.start, s.end, s.language, s.text);
}
```

Burn is pinned to the pre-release `=0.23.0-pre.4` (faster CPU backend than 0.22; see [Backends and speed](#backends-and-speed)).
Cargo features: `flex` (pure-Rust CPU, default), `apple-amx` (flex on the Apple Silicon matrix coprocessor, about 2×
faster), `metal`, `wgpu`, `cuda`, `wav` (default), `embedded-tokenizer`
(default), `serde`. See [crates/conmamba/README.md](crates/conmamba/README.md).

## Use the command line

```sh
hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .
cargo run --release -p conmamba-cli -- audio.wav                       # CPU
cargo run --release -p conmamba-cli --features apple-amx -- audio.wav  # CPU, faster on Apple Silicon
cargo run --release -p conmamba-cli --features metal -- -d metal -f segments audio.wav
```

```
audio.wav	<uk> Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

Audio must be 16 kHz WAV (int or float samples; channels are averaged): `ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.
`--max-seconds 30` sets the longest piece fed to the model at once; longer recordings are cut at the quietest 50 ms
of the last 5 s before the limit. Time and memory grow linearly with the piece length. For best accuracy cut at
pauses yourself (e.g. with a VAD) so each piece gets its own language tag. All options: [crates/conmamba-cli/README.md](crates/conmamba-cli/README.md).

## Regenerate the model code and weights

```sh
# The source repository is private: set HF_TOKEN
hf download Yehor/conmamba-uk-107m-long onnx/model.int8w32.onnx --local-dir .
cargo run --release -p conmamba-convert -- onnx/model.int8w32.onnx --out-dir model
cp model/conmamba.rs crates/conmamba/src/generated/conmamba.rs   # model/conmamba.bpk is the weights file
# or only re-apply the code rewrite (below) to generated code: conmamba-convert --patch-code FILE.rs
```

## What the converter rewrites

burn-onnx 0.22 cannot import four constructs of this export, and a fifth trips a Burn Metal bug, so the converter
rewrites the ONNX graph first (`crates/conmamba-convert/src/rewrite.rs`). All rewrites are exact:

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

### Chunked Mamba scan

The export computes each Mamba-2 layer's scan in quadratic form: a `[2, T, T, 24]` decay matrix and a `C Bᵀ` product
per head (B and C are in fact shared by all heads), then `y = (C Bᵀ ∘ L ∘ Δ) x`. After burn-onnx has generated the
code, the converter replaces that, in all 6 layers, by a call to `ssd_chunked`
(`crates/conmamba-convert/src/ssd_chunked.rs`). This is the chunked "SSD" algorithm of Mamba-2, as in
[mamba-ssd-pyptx](https://github.com/PositiveLoss/mamba-ssd-pyptx)'s reference: dense `64 × 64` blocks inside each
chunk, a `P × N` state per head carried between chunks, and `C Bᵀ` computed once for all heads. Cost becomes
linear in the length. The pass (`crates/conmamba-convert/src/ssd.rs`) follows the generated statements' dataflow,
checks every link, and deletes the code that becomes dead. In one layer the scan straddles two generated
submodules; there the first one returns the decay rate instead of the `T × T` matrix. `--quadratic-ssd` keeps the
original form.

Against the quadratic form the log-probabilities differ by ≤ 1e-4 on flex (same argmax on every frame of the 2.5-30 s
test clips); a unit test checks `ssd_chunked` against the step-by-step recurrence.

## Verification

On three synthetic clips (uk, ru, en; 2.5-5.4 s), log-probabilities from the library (flex backend, quadratic scan;
`conmamba --dump-log-probs`) against ONNX Runtime 1.32.0 on CPU (the chunked scan adds ≤ 1e-4, see above):

| Reference | max abs diff | mean abs diff | argmax agreement |
|---|---:|---:|---:|
| ORT, original `model.int8w32.onnx`, `accuracy_level` 0 | ≤ 7.3e-5 | ≤ 8.5e-6 | 100% |
| ORT, rewritten ONNX (`--save-rewritten`) | ≤ 6.9e-5 | ≤ 8.7e-6 | 100% |
| ORT, original `model.int8w32.onnx`, as shipped (level 4) | ≤ 0.56 | ≤ 0.052 | 99.3-100% |

## Backends and speed

Apple M2 (8 cores, 8 GB), Burn 0.23.0-pre.4, release build, whole clips, one process per run (so each run includes
first-call costs); median of 3 runs of the real-time factor (processing time / audio length, lower is faster). CPU
runs with `RAYON_NUM_THREADS=4`; all numbers on this machine and in one session, as they vary between sessions:

| Backend | 10 s | 30 s | Peak RSS (30 s) | Matches the quadratic flex reference |
|---|---:|---:|---:|---|
| `flex` (pure-Rust CPU, default) | 0.061 | 0.054 | 0.84 GB | max abs diff ≤ 1.3e-4, same argmax on every frame |
| `flex` + `apple-amx` | 0.044 | 0.036 | 0.83 GB | max abs diff ≤ 2.9e-4, same argmax |
| `metal` (GPU) | 0.11 | 0.23-0.41 | (GPU memory not counted) | max abs diff ≤ 1e-3, same argmax |
| `cpu` (CubeCL) | | | | does not build |

How we got there (30 s piece; each step measured against the previous one in the same session):

| Change | `flex` | `flex` + `apple-amx` |
|---|---:|---:|
| Quadratic scan, Burn 0.22.1, single-threaded | 0.342 | |
| Chunked Mamba scan (`ssd_chunked`) | 0.273 | 0.122 |
| Burn 0.23.0-pre.4 | 0.258 | 0.098 |
| flex `simd` + `rayon` features on (before: 0.149 / 0.060 in that session) | 0.054 | 0.036 |

- **Enable flex's `simd` and `rayon`.** `burn` with `default-features = false` leaves them off, and then flex runs
  single-threaded with scalar element-wise kernels. The `conmamba` crate's `flex` feature turns them on. Numbers in
  this README before that change were single-threaded, whatever `RAYON_NUM_THREADS` said.
- In one process after a warm-up run, the 30 s forward pass takes 1.73 s (RTF 0.058) single-threaded with
  `apple-amx`, against 2.4 s for the first call: services should transcribe a short clip at startup.
- `apple-amx` uses gemm's *experimental* support for the undocumented Apple Silicon AMX instructions, so it is
  opt-in; tested on an M2 only.
- Where the time goes (30 s, `op_profile`, single-threaded `apple-amx`): the front-end convolution (768 → 768
  channels, 3 × 3, stride 2, about 150 GFLOP) 23%, linear layers 21%, sigmoid 13%, depthwise conv1d 11%, the chunked
  scan 7%.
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

Reported as [tracel-ai/burn#7034](https://github.com/tracel-ai/burn/issues/7034). Still reproduces on 0.23.0-pre.4 at this
shape (`expanded` alone: 608,902 of 609,024 outputs wrong; `dense expanded`: correct). Repro:
`cargo run --release -p conmamba-devtools --bin conv_repro -- none expanded`.

### Profiling

`op_profile` times every top-level statement of an instrumented copy of the generated model on flex:

```sh
python3 crates/conmamba-devtools/instrument_probes.py crates/conmamba/src/generated/conmamba.rs /tmp/conmamba_probed.rs
CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs \
  cargo run --release -p conmamba-devtools --features backend-diff --bin op_profile -- conmamba.bpk audio.wav
```

### Comparing backends layer by layer

`crates/conmamba-devtools/src/bin/backend_diff.rs` runs an instrumented copy of the generated model on flex and
Metal and lists the first intermediate tensors that differ (this is how the conv bug was found):

```sh
python3 crates/conmamba-devtools/instrument_probes.py crates/conmamba/src/generated/conmamba.rs /tmp/conmamba_probed.rs
CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs \
  cargo run --release -p conmamba-devtools --features backend-diff --bin backend_diff -- conmamba.bpk audio.wav
```

It holds one trace (as f32) at a time; peak memory is about 0.65 GB for 2.5 s of audio and 1.8 GB for 5.4 s.

## Tests

```sh
cargo test --release                       # unit tests and doctests, no weights needed
CONMAMBA_WEIGHTS=conmamba.bpk CONMAMBA_TEST_WAV=speech.wav \
  cargo test --release -p conmamba --test model -- --ignored   # runs the real model
```
