# conmamba

[![crates.io](https://img.shields.io/crates/v/conmamba.svg)](https://crates.io/crates/conmamba)
[![docs.rs](https://img.shields.io/docsrs/conmamba)](https://docs.rs/conmamba)
[![license](https://img.shields.io/crates/l/conmamba.svg)](https://github.com/RustedBytes/conmamba-rust/blob/main/LICENSE)

Ukrainian, Russian and English speech recognition in pure Rust: the
[ConMamba-uk-107M-long](https://huggingface.co/Yehor/conmamba-uk-107m-long) CTC model on
[Burn](https://burn.dev), with no ONNX Runtime or Python. Runs on the CPU (`flex`, pure Rust) or a GPU
(`metal`, `wgpu`, `cuda`).

- Cased and punctuated text, with a language tag (`uk`, `ru`, `en`) and start/end times for each run of speech,
  so code-switched audio comes out as per-language segments.
- Long recordings are cut at pauses and decoded piece by piece.
- Raw CTC log-probabilities are available for your own beam search or language model.

## Usage

```toml
[dependencies]
conmamba = "0.1"
```

```rust,no_run
use conmamba::{ConMamba, Device, Tokenizer, Transcriber};

fn main() -> conmamba::Result<()> {
    let device = Device::default();
    let model = ConMamba::from_file("conmamba.bpk", &device)?;
    let transcriber = Transcriber::new(model, Tokenizer::embedded()?)?;

    let transcript = transcriber.transcribe_file("audio.wav")?; // 16 kHz WAV
    for s in &transcript.segments {
        println!("[{:.2}-{:.2}] {:?} {}", s.start, s.end, s.language, s.text);
    }
    println!("{transcript}"); // <uk> Добрий день, ...
    Ok(())
}
```

Samples from elsewhere (a microphone, a decoder) go to `Transcriber::transcribe(&[f32])`: 16 kHz mono in
`[-1, 1]`.

### Weights

The network code ships with the crate; the weights (`conmamba.bpk`, 430 MB, float32, **research use only**, see
[License](#license)) are a separate download from
[Yehor/conmamba-uk-107m-long-burn](https://huggingface.co/Yehor/conmamba-uk-107m-long-burn):

```sh
hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .
```

They must come from the same conversion as the crate's code; `ConMamba::from_file` rejects anything else.

## Features

| Feature | Default | |
|---|:---:|---|
| `flex` | yes | Pure-Rust CPU backend |
| `apple-amx` | | `flex` with matrix products on the Apple Silicon AMX coprocessor: about 2× faster on an M2. Uses gemm's experimental support for undocumented instructions; macOS only |
| `metal` / `wgpu` / `cuda` | | GPU backends; create the device with `Device::metal(Default::default())` etc. |
| `wav` | yes | `audio::read_wav`, `Transcriber::transcribe_file` (via `hound`) |
| `embedded-tokenizer` | yes | `Tokenizer::embedded()` (272 KB SentencePiece model) |
| `serde` | | `Serialize` for `Transcript`, `Segment`, `Language` |

For a GPU-only build: `conmamba = { version = "0.1", default-features = false, features = ["metal", "wav", "embedded-tokenizer"] }`.

## Performance

Apple M2, real-time factor (processing time / audio length; lower is faster), median of 3 runs, CPU
backends limited to 4 threads:

| Backend | 10 s | 30 s |
|---|---:|---:|
| `flex` | 0.26 | 0.26 |
| `flex` + `apple-amx` | 0.11 | 0.10 |

Burn 0.23 (pinned to `=0.23.0-pre.4`). On Burn 0.22.1 the same build ran at 0.28 / 0.30 (`flex`) and 0.13 / 0.12
(`apple-amx`), and `metal` at 0.21 / 0.21.

Time and memory grow linearly with the piece length: the Mamba scan runs in chunked form (Mamba-2 "SSD").
Peak memory on `flex` is about 1.0 GB for a 30 s piece and 1.3 GB for 60 s, weights included.
`Transcriber::with_max_piece_seconds` sets the piece length (default 30 s).

## Accuracy

On short test clips the CTC log-probabilities match ONNX Runtime running the original
`model.int8w32.onnx` to within 7e-5 (same greedy path on every frame). The model card reports FLEURS test WER
(greedy) of 14.62 / 18.02 / 25.60 % for uk / ru / en with these weights; this crate has not been evaluated on
FLEURS itself.

## License

The code in this crate is Apache-2.0. **The model weights are not**: ConMamba-uk-107M-long
([Yehor/conmamba-uk-107m-long](https://huggingface.co/Yehor/conmamba-uk-107m-long)) is licensed for **research
use only**, and so is its Burn conversion (`conmamba.bpk`). Check the model card before using the weights. The
bundled tokenizer is w2v-bert-v6's SentencePiece model
([speech-uk/w2v-bert-v6](https://huggingface.co/speech-uk/w2v-bert-v6), Apache-2.0).
