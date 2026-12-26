//! Runs the real model. Needs the weights, so it is ignored by default. Give absolute paths:
//! tests run in the crate's directory.
//!
//! ```sh
//! CONMAMBA_WEIGHTS=$PWD/conmamba.bpk CONMAMBA_TEST_WAV=$PWD/speech.wav \
//!     cargo test --release -p conmamba --test model -- --ignored
//! ```

#![cfg(all(feature = "flex", feature = "wav", feature = "embedded-tokenizer"))]

use conmamba::{ConMamba, Device, Error, MIN_SAMPLES, Tokenizer, Transcriber, VOCAB_SIZE};

fn transcriber() -> Transcriber {
    let weights = std::env::var("CONMAMBA_WEIGHTS").expect("set CONMAMBA_WEIGHTS to conmamba.bpk");
    let model = ConMamba::from_file(weights, &Device::flex()).expect("weights load");
    Transcriber::new(model, Tokenizer::embedded().unwrap()).unwrap()
}

#[test]
#[ignore = "needs CONMAMBA_WEIGHTS and CONMAMBA_TEST_WAV"]
fn transcribes_speech() {
    let t = transcriber();
    let wav =
        std::env::var("CONMAMBA_TEST_WAV").expect("set CONMAMBA_TEST_WAV to a 16 kHz speech file");
    let samples = conmamba::audio::read_wav(wav).unwrap();

    let lp = t.model().log_probs(&samples).unwrap();
    assert_eq!(lp.as_slice().len(), lp.frames() * VOCAB_SIZE);
    // 40 ms frames: about 25 per second of audio.
    let expected = samples.len() / 640;
    assert!(
        lp.frames().abs_diff(expected) <= 2,
        "{} frames for {} samples",
        lp.frames(),
        samples.len()
    );
    // Rows are log-probabilities: they sum to 1 after exp.
    let sum: f32 = lp.frame(0).iter().map(|v| v.exp()).sum();
    assert!((sum - 1.0).abs() < 1e-3, "row sums to {sum}");
    // The device-side argmax agrees with the host-side one.
    assert_eq!(t.model().best_path(&samples).unwrap(), lp.best_path());

    let transcript = t.transcribe(&samples).unwrap();
    assert!(!transcript.text().trim().is_empty(), "empty transcript");
    assert!(
        transcript
            .segments
            .iter()
            .all(|s| s.start <= s.end && s.end <= transcript.duration + 0.05)
    );
}

#[test]
#[ignore = "needs CONMAMBA_WEIGHTS"]
fn rejects_bad_audio() {
    let t = transcriber();
    assert!(matches!(
        t.transcribe(&[0.0; 100]),
        Err(Error::TooShort { .. })
    ));
    let mut samples = vec![0.0; MIN_SAMPLES * 4];
    samples[10] = f32::NAN;
    assert!(matches!(
        t.model().log_probs(&samples),
        Err(Error::NonFiniteAudio)
    ));
}
