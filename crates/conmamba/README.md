# conmamba

[![crates.io](https://img.shields.io/crates/v/conmamba.svg)](https://crates.io/crates/conmamba)
[![docs.rs](https://img.shields.io/docsrs/conmamba)](https://docs.rs/conmamba)
[![license](https://img.shields.io/badge/code-Apache--2.0-blue)](https://github.com/RustedBytes/conmamba/blob/main/LICENSE)
[![weights](https://img.shields.io/badge/weights-research%20use%20only-orange)](https://huggingface.co/Yehor/conmamba-uk-107m-long)

Ukrainian, Russian and English speech recognition in pure Rust: the
[ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long) CTC model on
[Burn](https://burn.dev), with no ONNX Runtime, Python or C++ libraries. Runs on the CPU (`flex`, pure Rust) or a
GPU (`metal`, `wgpu`, `cuda`).

- **Three languages, one model.** Every run of speech gets a language tag (`uk`, `ru`, `en`) and start and end
  times, so code-switched audio comes out as per-language segments.
- **Long recordings** are cut at pauses and decoded piece by piece; time and memory grow linearly with the piece
  length.
- **Low-level access:** raw CTC log-probabilities for your own beam search or language model.
- **Fast on a laptop CPU:** 30 s of audio in about 1.6 s on an Apple M2 with 4 threads.

> [!IMPORTANT]
> This crate's code is Apache-2.0, but the **model weights are licensed for research use only**. See
> [License](#license).

## Quick start

```toml
[dependencies]
conmamba = "0.2"
```

```sh
hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .   # weights, 430 MB
```

```rust,no_run
use conmamba::{ConMamba, Device, Tokenizer, Transcriber};

fn main() -> conmamba::Result<()> {
    let model = ConMamba::from_file("conmamba.bpk", &Device::default())?;
    let transcriber = Transcriber::new(model, Tokenizer::embedded()?)?;

    let transcript = transcriber.transcribe_file("audio.wav")?; // 16 kHz WAV
    for s in &transcript.segments {
        println!("[{:.2}-{:.2}] {:?} {}", s.start, s.end, s.language, s.text);
    }
    println!("{transcript}"); // <uk> Добрий день сьогодні ...
    Ok(())
}
```

```text
[0.00-5.32] Some(Ukrainian) Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
<uk> Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

Samples from elsewhere (a microphone, a decoder) go to `Transcriber::transcribe(&[f32])`: 16 kHz, mono, in
`[-1, 1]`, at least 0.1 s (`MIN_SAMPLES`).

## Guide

### Weights

The network code ships with the crate, for two models; the weights (`conmamba.bpk`, float32) are a separate
download. `ConMamba::from_file` reads which model a file holds (`ConMamba::variant`, or `Variant::from_file`
without loading it):

| `Variant` | Model | Weights |
|---|---|---|
| `M107` | [ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long), width 768 | [Yehor/conmamba-uk-107m-long-burn](https://huggingface.co/Yehor/conmamba-uk-107m-long-burn), 430 MB |
| `M37` | [ConMamba-uk-37M + radiofree](https://huggingface.co/Yehor/conmamba-uk-37m-radiofree) version 3, width 448 | [Yehor/conmamba-uk-37m-radiofree-burn](https://huggingface.co/Yehor/conmamba-uk-37m-radiofree-burn), 148 MB |

Both share the tokenizer, the language tags and the 40 ms frames. The weights must come from the same conversion as
the crate's code: `ConMamba::from_file` checks every tensor and rejects anything else. To ship them inside your
binary, use `ConMamba::from_bytes`.

### Long recordings

`Transcriber` feeds the model pieces of at most 30 s, cut at the quietest 50 ms of the last 5 s before the limit
(`audio::split_at_pauses`). Change the limit with `with_max_piece_seconds`; peak memory grows with it (about
0.85 GB for 30 s on `flex`, weights included). Segment times are always relative to the start of the whole input.

For the best accuracy, find the speech with a voice-activity detector (VAD) and pass its regions, as sample ranges,
to `Transcriber::transcribe_ranges`. Every region then starts with its own language tag, silence is skipped, and
segment times stay relative to the start of the whole input. Ranges are clamped to the input, sorted and merged,
so a VAD's padded segments can be passed as they are. With
[marblenet-vad](https://crates.io/crates/marblenet-vad) 2.1 or newer, for example:

```rust,ignore
use marblenet_vad::{FRAME_LENGTH_IN_SEC, MarbleNetVad, PostprocessingConfig, speech_segments};

let vad = MarbleNetVad::bundled();
let probs = vad.frame_probs(&samples)?;
let speech = speech_segments(&probs, FRAME_LENGTH_IN_SEC, &PostprocessingConfig::default());
let transcript = transcriber.transcribe_ranges(&samples, speech.iter().map(|s| s.sample_range(samples.len())))?;
```

### Sharing between threads

`ConMamba`, `Transcriber` and `Transcript` are `Send + Sync`, and `transcribe` takes `&self`: put one
`Transcriber` in an `Arc` and call it from any thread. On `flex`, each call already uses all of Rayon's threads
(`RAYON_NUM_THREADS`).

The first call in a process is slower (about 1.4× on `flex`; Metal also compiles its kernels then), so a
service should transcribe a short clip at startup.

### Your own decoding

```rust,no_run
use conmamba::{ConMamba, Device, Tokenizer, VOCAB_SIZE, ctc};

fn main() -> conmamba::Result<()> {
    let model = ConMamba::from_file("conmamba.bpk", &Device::default())?;
    let tokenizer = Tokenizer::embedded()?;
    let samples = conmamba::audio::read_wav("audio.wav")?;

    let log_probs = model.log_probs(&samples)?; // one row of VOCAB_SIZE values per 40 ms frame
    assert_eq!(log_probs.frame(0).len(), VOCAB_SIZE);
    let path = log_probs.best_path(); // greedy CTC path; or run your own beam search here
    for segment in ctc::greedy_decode(&path, &tokenizer) {
        println!("{:?}: {}", segment.language, segment.text);
    }
    Ok(())
}
```

`ConMamba::log_probs` takes one piece of audio; `Transcriber::pieces` gives the ranges `Transcriber` would use.
Class 0 is the CTC blank; the last three classes are the language tags `<uk>`, `<ru>`, `<en>`.

### Errors

Everything returns `conmamba::Result`, with one `Error` enum: unreadable files, wrong weights, a tokenizer that
does not fit the model, audio that is not 16 kHz, too short or not finite, and undecodable WAV files.

## Features

| Feature | Default | |
|---|:---:|---|
| `flex` | yes | Burn's pure-Rust CPU backend, with SIMD and multithreading (Rayon) |
| `apple-amx` | | `flex` with matrix products on the Apple Silicon AMX coprocessor: about 1.5× faster on an M2. Uses gemm's experimental support for undocumented instructions; macOS only |
| `metal` / `wgpu` / `cuda` | | GPU backends; create the device with `Device::metal()` etc. Only Metal has been tested |
| `wav` | yes | `audio::read_wav`, `Transcriber::transcribe_file` (via `hound`) |
| `embedded-tokenizer` | yes | `Tokenizer::embedded()` (272 KB SentencePiece model) |
| `serde` | | `Serialize` for `Transcript`, `Segment`, `Language` |

For a GPU-only build:
`conmamba = { version = "0.2", default-features = false, features = ["metal", "wav", "embedded-tokenizer"] }`.

The crate re-exports `burn` and `burn::tensor::Device`, so you do not need your own Burn dependency.
Minimum Rust version: 1.101.

## Performance

Real-time factor (processing time / audio length, lower is faster). Apple M2, Burn 0.23, `RAYON_NUM_THREADS=4`,
median of 3 runs, each a fresh process (first-call costs included):

| Backend | 10 s | 30 s |
|---|---:|---:|
| `flex` | 0.061 | 0.054 |
| `flex` + `apple-amx` | 0.044 | 0.036 |
| `metal` | 0.11 | 0.23-0.41 |

The model's Mamba-2 scan runs in chunked ("SSD") form, so cost is linear in the piece length.

## Accuracy

On the test clips, the CTC log-probabilities match ONNX Runtime running the original `model.int8w32.onnx` to within
7e-5, with the same best class on every frame; the faster chunked scan adds at most 1.3e-4 (`flex`). The model card
reports FLEURS test word error rates (greedy decoding) of 14.62 / 18.02 / 25.60 % for uk / ru / en with these
weights; this crate has not been evaluated on FLEURS itself.

## License

The code in this crate is Apache-2.0. **The model weights are not**: ConMamba-uk-107M-long
([Yehor/conmamba-uk-107m-long](https://huggingface.co/Yehor/conmamba-uk-107m-long)) is licensed for **research
use only**, and so is its Burn conversion (`conmamba.bpk`). Check the model card before using the weights. The
bundled tokenizer is w2v-bert-v6's SentencePiece model
([speech-uk/w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6), Apache-2.0).
