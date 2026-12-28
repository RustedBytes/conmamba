# conmamba-jni

JNI bindings for the [`conmamba`](https://crates.io/crates/conmamba) speech recogniser (Ukrainian, Russian and
English, ConMamba-uk-107M-long on [Burn](https://burn.dev)): a shared library, `libconmamba_jni.so`, and a small Java
wrapper, for Android apps or any JVM.

## Get it

Each [GitHub release](https://github.com/RustedBytes/conmamba/releases) has `conmamba-jni-android-<version>.zip`:

```text
jniLibs/arm64-v8a/libconmamba_jni.so
jniLibs/x86_64/libconmamba_jni.so          # emulator
java/io/github/rustedbytes/conmamba/*.java
```

Copy `jniLibs/` to `app/src/main/jniLibs/` and the `java/` sources to `app/src/main/java/`. If R8 minifies the app,
keep the wrapper: `-keep class io.github.rustedbytes.conmamba.** { *; }`.

Or build it yourself with [cargo-ndk](https://github.com/bbqsrc/cargo-ndk) and the Android NDK:

```sh
cargo ndk -t arm64-v8a -t x86_64 -P 24 -o app/src/main/jniLibs build --release -p conmamba-jni
```

| Feature | |
|---|---|
| `flex` (default) | CPU: Burn's pure-Rust backend, multithreaded (`ConMamba.DEVICE_CPU`) |
| `wgpu` | GPU through wgpu, Vulkan on Android (`ConMamba.DEVICE_GPU`); untested on phones |

## Weights

The weights (`conmamba.bpk`, 430 MB, research use only) are not in the library. Download them at run time, or ship
them and copy them out of the APK once: `ConMamba.load` needs a file path, not an asset.

```sh
hf download Yehor/conmamba-uk-107m-long-burn conmamba.bpk --local-dir .
```

## Use

```java
import io.github.rustedbytes.conmamba.ConMamba;

// Off the main thread: loading and transcribing take seconds.
try (ConMamba model = ConMamba.load(new File(context.getFilesDir(), "conmamba.bpk").getPath())) {
    String text = model.transcribe(pcm16);      // short[], 16 kHz mono: "<uk> Добрий день ..."
    String json = model.transcribeJson(pcm16);  // {"segments":[{"language":"uk","text":"...","start":0.0,"end":1.2}],"duration":1.5}
}
```

- Input: 16 kHz mono, as `short[]` (`AudioRecord` with `ENCODING_PCM_16BIT`) or `float[]` in `[-1, 1]`, at least 0.1 s.
- `ConMamba.load(weights, tokenizer, device, maxPieceSeconds)`: `tokenizer` `null` for the bundled one; recordings
  longer than `maxPieceSeconds` (default 30) are cut at quiet points; `0` feeds whole inputs.
- Errors (missing file, too-short audio, a device not built in) throw `ConMambaException`.
- Calls on one instance run one at a time; `close()` frees the native model.

### Raw CTC output (for a language model)

```java
float[] logProbs = model.logProbs(pcm16);  // ConMamba.VOCAB_SIZE (1804) natural logs per 40 ms frame
String[] labels = model.labels();          // "<pad>" (blank, index 0), SentencePiece pieces, "<uk>", "<ru>", "<en>"
int frames = logProbs.length / labels.length;
```

`logProbs` is row-major (`frame0_label0, frame0_label1, ..., frame1_label0, ...`), in the order of `labels`, for a
CTC beam search with a language model such as KenLM. Long recordings are cut into the same pieces as for `transcribe`
and their frames are concatenated; the array takes about 180 KB per second of audio. The labels are SentencePiece
pieces, not letters: `▁` (U+2581) at the start of a piece starts a new word, so the decoder must treat it as a word
boundary.
