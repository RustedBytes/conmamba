# conmamba-cli

Command-line speech recognition for Ukrainian, Russian and English with the
[`conmamba`](https://crates.io/crates/conmamba) crate (ConMamba-uk-107M-long on Burn, pure Rust).

```sh
cargo install conmamba-cli                        # CPU (flex backend)
cargo install conmamba-cli --features apple-amx   # CPU, about 2x faster on Apple Silicon (experimental)
cargo install conmamba-cli --features metal       # + Apple GPU

hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .   # weights, research use only
conmamba audio.wav
```

```
audio.wav	<uk> Добрий день, сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
```

Input: 16 kHz WAV, any channel count (`ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`).

| Option | |
|---|---|
| `-w, --weights FILE` | weights, default `conmamba.bpk` or `$CONMAMBA_WEIGHTS` |
| `-d, --device flex\|metal\|wgpu\|cuda` | compute device (backends are cargo features) |
| `-f, --format text\|segments\|json` | one line per file; one line per language segment with start/end times; JSON Lines |
| `--max-seconds 30` | longest piece fed to the model at once (memory grows with it); `0` = whole files |
| `--tokenizer FILE` | SentencePiece model instead of the bundled one |
| `-v, --verbose` | load time and real-time factor on stderr |
| `--dump-log-probs DIR` | write raw log-probabilities (float32, frames x 1804) per piece |

```sh
$ conmamba -f segments mixed.wav
mixed.wav	0.00	5.32	uk	Добрий день, сьогодні ми перевіряємо розпізнавання мовлення українською мовою.
mixed.wav	5.64	8.68	ru	Привет, как дела? Сегодня хорошая погода.
```

License: Apache-2.0 (the model weights are research use only; see the
[`conmamba`](https://crates.io/crates/conmamba) README).
