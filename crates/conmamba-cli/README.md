# conmamba-cli

Command-line speech recognition for Ukrainian, Russian and English: the `conmamba` program, built on the
[`conmamba`](https://crates.io/crates/conmamba) crate (ConMamba-uk-107M-long on [Burn](https://burn.dev), pure
Rust, no Python or ONNX Runtime).

```text
$ conmamba -f segments uk.wav en.wav ru.wav
uk.wav	0.00	5.32	uk	Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
en.wav	0.00	2.44	en	The quick brown Fox jumps over the lasy dog.
ru.wav	0.00	3.04	ru	Привет, Как дела? сегодня хорошая погода?
```

(Real output on three synthetic test clips, mistakes included.)

## Install

```sh
# From the repository (not yet on crates.io)
cargo install --git https://github.com/RustedBytes/conmamba-rust conmamba-cli                       # CPU
cargo install --git https://github.com/RustedBytes/conmamba-rust conmamba-cli --features apple-amx  # CPU, Apple Silicon
cargo install --git https://github.com/RustedBytes/conmamba-rust conmamba-cli --features metal      # + Apple GPU

# Model weights, 430 MB, research use only
hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .
```

| Feature | |
|---|---|
| `flex` (default) | Burn's pure-Rust CPU backend, multithreaded |
| `apple-amx` | `flex` with matrix products on the Apple Silicon AMX coprocessor: about 1.5× faster on an M2; experimental |
| `metal`, `wgpu`, `cuda` | GPU backends, chosen with `-d` (only Metal has been tested) |

## Usage

```sh
conmamba audio.wav                       # one line per file
conmamba -f segments *.wav               # one line per language segment, with times
conmamba -f json -d metal talk.wav       # JSON Lines, on the GPU
conmamba -v audio.wav                    # also print load time and real-time factor
```

A file that cannot be read or transcribed is reported on stderr and the others go on; the exit status is non-zero if
any file failed.

Input is 16 kHz WAV, with integer or float samples; channels are averaged. Convert anything else with
`ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`.

| Option | |
|---|---|
| `-w, --weights FILE` | weights; default `conmamba.bpk`, or `$CONMAMBA_WEIGHTS` |
| `-d, --device flex\|metal\|wgpu\|cuda` | compute device (each is a Cargo feature); default: the first built in |
| `-f, --format text\|segments\|json` | output format, see below |
| `--max-seconds 30` | longest piece fed to the model at once; `0` feeds whole files |
| `--tokenizer FILE` | a SentencePiece model instead of the bundled one |
| `-v, --verbose` | load time and real-time factor on stderr |
| `--dump-log-probs DIR` | debugging: raw log-probabilities per piece (little-endian float32, frames × 1804) |

## Output formats

**`text`** (default): the file name, a tab, then the transcript with a language tag before each segment.

```text
uk.wav	<uk> Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

**`segments`**: one line per segment, tab-separated: file, start and end in seconds, language code (`-` if none),
text.

**`json`**: one JSON object per file (JSON Lines); `duration` is in seconds.

```json
{"file":"uk.wav","segments":[{"language":"uk","text":"Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою.","start":0.0,"end":5.32}],"duration":5.40475,"text":"Добрий день сьогодні ми перевіряємо розпізнавання мовлення українською мовою."}
```

## Long recordings

Files longer than `--max-seconds` are cut at the quietest 50 ms of the last 5 s before the limit, and each piece is
transcribed separately; times stay relative to the start of the file. Time and memory grow linearly with the piece
length: about 0.85 GB for 30 s pieces on the CPU, weights included. For the best results, cut at pauses yourself
(for example with a voice-activity detector), so that each piece gets its own language tag.

## Speed

Apple M2, `RAYON_NUM_THREADS=4`, real-time factor for a 30 s file (lower is faster): `flex` 0.054 (1.6 s),
`apple-amx` 0.036 (1.1 s), `metal` 0.23-0.41. That is the time `-v` reports: transcription only, not model
loading, but including the slower first call of a process.

## License

The code is Apache-2.0. The model weights are licensed for **research use only**; see the
[model card](https://huggingface.co/Yehor/conmamba-uk-107m-long).
