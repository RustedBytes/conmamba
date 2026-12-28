# conmamba

**Ukrainian, Russian and English speech recognition in pure Rust.**
[ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long) on [Burn](https://burn.dev): no
Python, no ONNX Runtime, no C++ libraries. Runs on the CPU or on a GPU (Metal, wgpu, CUDA).

![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)
![Model: research only](https://img.shields.io/badge/weights-research%20use%20only-orange)
![Rust 1.101+](https://img.shields.io/badge/rust-1.101%2B-informational)
![Burn main](https://img.shields.io/badge/burn-main%20(696b17b)-informational)

```text
$ conmamba speech.wav
speech.wav	<uk> Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

- **Three languages, one model.** Every run of speech gets a language tag (`uk`, `ru`, `en`) and start and end
  times, so code-switched audio comes out as per-language segments.
- **Fast on a laptop CPU.** 30 s of audio in about 1.6 s on an Apple M2 with 4 threads (1.1 s with the optional
  `apple-amx` feature). Cost grows linearly with length.
- **A library first.** `Transcriber::transcribe(&[f32]) -> Transcript` for your own Rust program, plus raw CTC
  log-probabilities for custom decoding. The command-line tool is a thin layer over it.
- **Checked against the reference.** Log-probabilities match ONNX Runtime on the original model to within 7e-5,
  with the same best token on every frame of the test clips; the faster chunked scan adds at most 1.3e-4.

> [!IMPORTANT]
> The code is Apache-2.0, but the **model weights are licensed for research use only** (see the
> [model card](https://huggingface.co/Yehor/conmamba-uk-107m-long)). The weights are not in this repository; they
> are a separate 430 MB download.

## Contents

- [Quick start](#quick-start)
- [Use it as a library](#use-it-as-a-library)
- [Performance](#performance)
- [How it works](#how-it-works)
- [Accuracy](#accuracy)
- [Development](#development)
- [Known issues](#known-issues)
- [Citation](#citation)
- [License and credits](#license-and-credits)

## Quick start

You need Rust 1.101 or newer and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) (`hf`).

```sh
cargo install conmamba-cli

# Model weights (research use only)
hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .

# Transcribe a 16 kHz WAV file on the CPU
conmamba audio.wav
```

```text
audio.wav	<uk> Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

Other backends and formats:

```sh
cargo install conmamba-cli --features apple-amx   # faster CPU on Apple Silicon
cargo install conmamba-cli --features metal       # then: conmamba -d metal -f json audio.wav
```

In a checkout of this repository, `cargo run --release -p conmamba-cli -- audio.wav` does the same.

Audio must be 16 kHz WAV (any sample format; channels are averaged). Convert other files with
`ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`. Recordings longer than `--max-seconds` (default 30) are cut at the
quietest point of the last 5 s before the limit. For the best results, cut at pauses yourself (for example with a
VAD; the library's `Transcriber::transcribe_ranges` takes its speech regions), so that each piece gets its own
language tag. All options are in the
[CLI README](crates/conmamba-cli/README.md).

## Use it as a library

```toml
[dependencies]
conmamba = "0.4"
```

```rust
use conmamba::{ConMamba, Device, Tokenizer, Transcriber};

fn main() -> conmamba::Result<()> {
    let model = ConMamba::from_file("conmamba.bpk", &Device::default())?;
    let transcriber = Transcriber::new(model, Tokenizer::embedded()?)?;

    // Or `transcriber.transcribe(&samples)` with 16 kHz mono f32 samples in [-1, 1].
    let transcript = transcriber.transcribe_file("audio.wav")?;
    for s in &transcript.segments {
        println!("[{:.2}-{:.2}] {:?} {}", s.start, s.end, s.language, s.text);
    }
    println!("{transcript}"); // <uk> Добрий день ...
    Ok(())
}
```

All the public types (`ConMamba`, `Transcriber`, `Transcript`, ...) are `Send + Sync`. For your own decoding,
`ConMamba::log_probs` returns the per-frame CTC log-probabilities and `ConMamba::best_path` the greedy path.

| Cargo feature | Default | What it gives |
|---|:---:|---|
| `flex` | yes | Burn's pure-Rust CPU backend, with SIMD and multithreading |
| `apple-amx` | | `flex` with matrix products on the Apple Silicon AMX coprocessor: about 1.5× faster on an M2. Experimental: undocumented instructions; tested on an M2 only |
| `metal` / `wgpu` / `cuda` | | GPU backends (`Device::metal()` etc.); only Metal has been tested |
| `wav` | yes | `audio::read_wav` and `Transcriber::transcribe_file` |
| `embedded-tokenizer` | yes | `Tokenizer::embedded()`: the SentencePiece model (272 KB) inside the crate |
| `serde` | | `Serialize` for transcripts, segments and languages |

Library details: [crates/conmamba/README.md](crates/conmamba/README.md).

## Performance

Real-time factor (processing time / audio length, lower is faster). Apple M2 with 8 GB, Burn 0.23.0-pre.4,
`RAYON_NUM_THREADS=4`, median of 3 runs, each a fresh process (so first-call costs are included):

| Backend | 10 s clip | 30 s clip | Peak memory (30 s) |
|---|---:|---:|---:|
| `flex` (CPU, default) | 0.061 | 0.054 | 0.84 GB |
| `flex` + `apple-amx` | 0.044 | 0.036 | 0.83 GB |
| `metal` (GPU) | 0.11 | 0.23-0.41 | GPU memory not counted |

<details>
<summary>How it got there: about 6× faster than the first port</summary>

30 s clip, each step measured against the previous one in the same session:

| Change | `flex` | `flex` + `apple-amx` |
|---|---:|---:|
| First port: quadratic Mamba scan, Burn 0.22.1, single-threaded | 0.342 | |
| Chunked Mamba scan (see [How it works](#how-it-works)) | 0.273 | 0.122 |
| Burn 0.23.0-pre.4 | 0.258 | 0.098 |
| flex's `simd` and `rayon` features turned on (before: 0.149 / 0.060 in that session) | 0.054 | 0.036 |

- `burn` with `default-features = false` also turns off flex's own defaults, `simd` and `rayon`. flex then runs
  single-threaded with scalar kernels, whatever `RAYON_NUM_THREADS` says. The `conmamba` crate's `flex` feature turns
  them back on.
- A process's first transcription is slower than the rest: in one test, single-threaded with `apple-amx`, 2.4 s
  against 1.73 s for 30 s of audio. A service should transcribe a short clip at startup. Metal also compiles its
  kernels on the first call.
- Where the time goes (30 s, `op_profile`, single-threaded with `apple-amx`): the second front-end convolution (768 →
  768 channels, 3 × 3, stride 2, about 150 GFLOP) 23%, linear layers 21%, sigmoid 13%, depthwise convolutions 11%,
  the chunked scan 7%.
- Metal's timings for 30 s varied widely between runs on this 8 GB machine.

</details>

## How it works

```mermaid
flowchart LR
    A["model.int8w32.onnx<br/>(int8 weights, 138 MB)"] --> B["ONNX graph rewrites<br/>(5, all exact)"]
    B --> C["burn-onnx<br/>code generation"]
    C --> D["Rust code rewrite<br/>(chunked Mamba scan)"]
    D --> E["crates/conmamba/src/generated/<br/>conmamba.rs (checked in)"]
    C --> F["conmamba.bpk<br/>(float32 weights, 430 MB)"]
    E --> G["conmamba library"]
    F --> G
    G --> H["conmamba CLI"]
```

`conmamba-convert` turns the ONNX export into Burn code and weights. The generated code is checked in, so the
library builds without the converter or the ONNX file.

**ONNX graph rewrites.** burn-onnx 0.22 cannot import four constructs of this export, and a fifth trips a Burn Metal
bug, so the graph is rewritten first (`crates/conmamba-convert/src/rewrite.rs`). All rewrites are exact:

| Construct | Rewrite |
|---|---|
| 50 × `com.microsoft::MatMulNBits` (8-bit weights, blocks of 32) | `MatMul` on dequantised float weights `(q - zero_point) * scale`, plus `Add` for a bias; burn-onnx fuses them into `Linear` layers |
| 6 × `SplitToSequence` with a runtime chunk size + `SequenceAt` (the bidirectional mixer splits `[forward; backward]`) | `Split(num_outputs = 2)` |
| `DFT` with `dft_length = Shape(signal)[axis]` (the log-mel front end) | input dropped: that is the default |
| 6 × `Clip(min = 0, max = inf)` | infinite bound dropped (burn-onnx cannot write `inf` literals) |
| 12 × `Conv` with bias `Expand(0, [C])` (PyTorch's export of a convolution without bias) | bias dropped; this also avoids the [Metal bug](#known-issues) |

Because the weights are dequantised, `conmamba.bpk` holds float32 weights (430 MB, against 138 MB for the int8
ONNX). The maths equals ONNX Runtime's `MatMulNBits` at `accuracy_level` 0.

**Chunked Mamba scan.** The export computes each Mamba-2 layer's scan in quadratic form. It builds a `[2, T, T, 24]`
decay matrix and a `C Bᵀ` product for each head, though B and C are shared by all heads, and then computes
`y = (C Bᵀ ∘ L ∘ Δ) x`. After code generation, the converter replaces this in all 6 layers with `ssd_chunked`
(`crates/conmamba-convert/src/ssd_chunked.rs`). That is Mamba-2's chunked "SSD" algorithm, as in
[mamba-ssd-pyptx](https://github.com/PositiveLoss/mamba-ssd-pyptx)'s reference: dense 64 × 64 blocks inside each
chunk, a per-head state carried between chunks, and `C Bᵀ` computed once. Cost becomes linear in the length.

The pass (`crates/conmamba-convert/src/ssd.rs`) follows the generated statements' dataflow, checks every link,
deletes the code that becomes dead, and fails rather than guess. In one layer the scan straddles two generated
submodules; there the first submodule returns the per-head decay rate instead of the `T × T` matrix. The chunked
form is the only one the converter produces.

To regenerate the code and weights (the source model repository is private, so set `HF_TOKEN`):

```sh
hf download Yehor/conmamba-uk-107m-long onnx/model.int8w32.onnx --local-dir .
cargo run --release -p conmamba-convert -- onnx/model.int8w32.onnx --out-dir model
cp model/conmamba.rs crates/conmamba/src/generated/conmamba.rs   # model/conmamba.bpk: the weights
```

## Accuracy

Log-probabilities on three synthetic clips (uk, ru, en; 2.5-5.4 s) from the library (flex backend, quadratic scan,
`conmamba --dump-log-probs`), against ONNX Runtime 1.32.0 on the CPU:

| Reference | Max abs diff | Mean abs diff | Same best token |
|---|---:|---:|---:|
| ORT, original `model.int8w32.onnx`, `accuracy_level` 0 | ≤ 7.3e-5 | ≤ 8.5e-6 | 100% of frames |
| ORT, rewritten ONNX (`--save-rewritten`) | ≤ 6.9e-5 | ≤ 8.7e-6 | 100% |
| ORT, original model as shipped (`accuracy_level` 4: int8 activations) | ≤ 0.56 | ≤ 0.052 | 99.3-100% |

Every later change was checked against that quadratic flex output on the same clips plus a 30 s one:

| Change | Max abs diff | Same best token |
|---|---:|---:|
| chunked scan, `flex` | ≤ 1.3e-4 | 100% |
| chunked scan, `flex` + `apple-amx` | ≤ 2.9e-4 | 100% |
| chunked scan, `metal` | ≤ 1e-3 | 100% |

A unit test also checks `ssd_chunked` against the step-by-step recurrence.

The model card reports FLEURS test word error rates (greedy decoding) of 14.62 / 18.02 / 25.60 % for uk / ru / en
with these weights; this port has not been evaluated on FLEURS itself.

## Development

| Crate | Kind | Contents |
|---|---|---|
| [`conmamba`](crates/conmamba) | library | the model, audio helpers, tokenizer, CTC decoding, `Transcriber` |
| [`conmamba-cli`](crates/conmamba-cli) | binary `conmamba` | WAV files in; text, segments with times, or JSON Lines out |
| [`conmamba-jni`](crates/conmamba-jni) | `cdylib` + Java | JNI bindings for Android apps; the release workflow attaches `libconmamba_jni.so` for arm64-v8a and x86_64 |
| [`conmamba-convert`](crates/conmamba-convert) | binary | ONNX → Burn code and weights, graph and code rewrites |
| `conmamba-devtools` | binaries, not published | `op_profile`, `backend_diff`, `conv_repro` |

```sh
cargo test --release                                   # unit tests and doctests, no weights needed
# Runs the real model. Use absolute paths: tests run in the crate's directory.
CONMAMBA_WEIGHTS=$PWD/conmamba.bpk CONMAMBA_TEST_WAV=$PWD/speech.wav \
  cargo test --release -p conmamba --test model -- --ignored
cargo build --profile profiling -p conmamba-cli        # release code with line tables, for profilers
```

Release builds use Cargo's `trim-paths = "object"`, so binaries do not contain absolute build paths.

<details>
<summary>Profiling and comparing backends</summary>

Both tools run an instrumented copy of the generated model with a probe after every top-level statement:

```sh
python3 crates/conmamba-devtools/instrument_probes.py \
  crates/conmamba/src/generated/conmamba.rs /tmp/conmamba_probed.rs

# Time per operation on flex (add `,apple-amx` to the features to profile that)
CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs cargo run --release -p conmamba-devtools \
  --features backend-diff --bin op_profile -- conmamba.bpk audio.wav

# First intermediate tensors that differ between flex and Metal
CONMAMBA_PROBED_RS=/tmp/conmamba_probed.rs cargo run --release -p conmamba-devtools \
  --features backend-diff --bin backend_diff -- conmamba.bpk audio.wav
```

`backend_diff` holds one trace (as f32) at a time: about 0.65 GB of memory for 2.5 s of audio and 1.8 GB for 5.4 s.
It is how the Metal convolution bug below was found.

</details>

## Known issues

- **Burn Metal convolution bug ([tracel-ai/burn#7034](https://github.com/tracel-ai/burn/issues/7034)).** With an
  *expanded* (stride-0) bias, Metal's `conv1d` gives wrong results unless a dense-bias convolution of the same shape
  ran first in the process. Before the bias rewrite, Metal transcripts of this model were garbled ("The Q Bwn
  Fox"). The bug reproduces on 0.23.0-pre.4 (608,902 of 609,024 outputs wrong) and is fixed on Burn's `main`,
  which this workspace now builds with (see below). The model was safe on pre.4 too, since the converter drops its
  zero biases. Repro:
  `cargo run --release -p conmamba-devtools --bin conv_repro -- none expanded`.
- **The workspace builds with Burn's `main`** (git rev 696b17b52, through `[patch.crates-io]` in `Cargo.toml`), for
  the Metal fix. The crates still declare `=0.23.0-pre.4`, which is what crates published from here would use; the
  patch goes once the next Burn pre-release is out. Burn pre-releases can break between versions.
- **`apple-amx` is experimental.** It relies on gemm's support for undocumented AMX instructions, so it is opt-in.
- **Burn's `cpu` backend (CubeCL/LLVM) did not build** with Burn 0.22.1 (`cubecl-llvm` 0.11.4 enables `llvm-sys`'s
  `disable-alltargets-init`, which removes functions `pliron-llvm` 0.19.0 calls). It has not been retried on 0.23.

## Citation

If you use this software in research, please cite it:

```bibtex
@software{smoliakov_conmamba_2026,
  author  = {Smoliakov, Yehor},
  title   = {conmamba: Ukrainian, Russian and English speech recognition in pure Rust},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/RustedBytes/conmamba},
  license = {Apache-2.0}
}
```

Please also cite the model itself as its [model card](https://huggingface.co/Yehor/conmamba-uk-107m-long) asks.
GitHub's "Cite this repository" button gives the same reference from [`CITATION.cff`](CITATION.cff).

## License and credits

The code is licensed under [Apache-2.0](LICENSE). The model weights are **research use only**.

- Model: [Yehor/conmamba-uk-107m-long](https://huggingface.co/Yehor/conmamba-uk-107m-long); Burn weights:
  [Yehor/conmamba-uk-107m-long-burn](https://huggingface.co/Yehor/conmamba-uk-107m-long-burn).
- Tokenizer: [speech-uk/w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6) (Apache-2.0), bundled.
- [Burn](https://github.com/tracel-ai/burn) and [burn-onnx](https://crates.io/crates/burn-onnx).
- The chunked scan follows Mamba-2's SSD algorithm, as implemented in
  [mamba-ssd-pyptx](https://github.com/PositiveLoss/mamba-ssd-pyptx).
